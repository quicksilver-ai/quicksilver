//! Headless + TSan unit tests of the residency hold lists, `llm.Step` and the KV leases of `KvPool` (#528, #225, #635).
//! The core half is src/residency_hold_tests.zig; the test numbers in the section comments run through both files.

const std = @import("std");
const qs = @import("quicksilver");
const quickllm = @import("quickllm");
const quickcache = @import("quickcache");
const quickweights = @import("quickweights");
const hal = qs.backend;
const Error = qs.Error;

extern "c" fn usleep(usec: c_uint) c_int;

const fake_backend = @import("fake_backend");
const FakeCb = fake_backend.FakeCb;
const FakeBackend = fake_backend.FakeBackend;
const createFakeHc = fake_backend.createFakeHc;
const createQueueHc = fake_backend.createQueueHc;
const sharedFakeFacts = fake_backend.sharedFakeFacts;
const StepKvTestEnv = fake_backend.StepKvTestEnv;

/// For the pools with one layer, two heads of 16 values and pages of 4 tokens.
const ONE_LAYER_PAGE_BYTES: u64 = quickllm.kv_pool.KvPool.bytesPerPage(.{ .num_layers = 1, .num_kv_heads = 2, .head_dim = 16 }, 4) catch unreachable;

// ── Test 16: llm.Step checked Busy refusal (no silent mark leak) ─────────────

test "residency #528: llm.Step.begin and Step.finish refuse Busy without leaking arena mark" {
    FakeBackend.reset();
    const hc = try createFakeHc();
    defer hc.destroy();
    var ctx: qs.Context = .{
        .allocator = std.testing.allocator,
        .dev = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() },
        .queue = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) },
        .pipelines = qs.PipelineCache.init(std.testing.allocator),
        .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc),
        .hold_ctx = hc,
    };
    defer {
        ctx.wraps.deinit();
        ctx.pipelines.deinit();
    }

    var scratch = try ctx.createArena(4096);
    defer scratch.deinit();
    const base_t = try scratch.allocTensor(&.{8}, .float32);
    const base_used = scratch.used();

    // 1. Another open CB holding `scratch` causes Step.begin to fail with Error.Busy.
    {
        var other_cb = try ctx.beginCommandBuffer(false);
        const raw_other = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_other);
        var other_enc = try other_cb.beginCompute();
        try other_enc.setTensor(base_t, 0);
        other_enc.end();
        try std.testing.expectError(Error.Busy, quickllm.llm.Step.begin(&ctx, &scratch));
        other_cb.release();
    }

    // 2. Step.finish refuses Error.Busy (preserving scratch.used() and step.mark) if a second
    //    uncommitted CB grabs `scratch`, and succeeds once that second CB is released.
    {
        var step = try quickllm.llm.Step.begin(&ctx, &scratch);
        const extra_t = try scratch.allocTensor(&.{8}, .float32);
        try std.testing.expect(scratch.used() > base_used);

        var other_cb = try ctx.beginCommandBuffer(false);
        const raw_other = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_other);
        var other_enc = try other_cb.beginCompute();
        try other_enc.setTensor(extra_t, 0);
        other_enc.end();

        try std.testing.expectError(Error.Busy, step.finish());
        try std.testing.expect(step.mark != null);
        try std.testing.expect(scratch.used() > base_used);

        other_cb.release();
        try step.finish();
        try std.testing.expect(step.mark == null);
        try std.testing.expectEqual(base_used, scratch.used());
    }
}

// ── Test 17: WrapCache.wrapExternal OOM ref balance & faulted error reporting ─

test "residency #528: WrapCache.wrapExternal releases HoldContext ref on map.put OOM and faulted reset reports execution failure" {
    // 1. WrapCache.wrapExternal OOM on map.put must release BOTH the wrapped buffer AND the
    //    HoldContext ref taken by Hold.init (zero HoldContext ref leak).
    {
        FakeBackend.reset();
        const hc = try createFakeHc();
        defer hc.destroy();
        try std.testing.expectEqual(@as(u32, 1), hc.refs.load(.acquire));

        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
        var wraps = qs.WrapCache.initWithVTableAndHoldContext(failing.allocator(), &FakeBackend.vt_with_handler, hc);
        defer wraps.deinit();

        const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
        var data: [16]f32 align(64) = @splat(1.0);
        try std.testing.expectError(Error.OutOfMemory, wraps.wrapExternal(dev, &data, @sizeOf(@TypeOf(data))));
        try std.testing.expectEqual(@as(u32, 1), FakeBackend.g_buf_releases.load(.acquire));
        try std.testing.expectEqual(@as(u32, 1), hc.refs.load(.acquire));
    }

    // 2. After a NOT_TERMINAL completion leaves `arena` held with `hc` faulted (`gpu_holds > 0`, `hc.isFaulted`),
    //    `llm.Step.finish()` returns `Error.CommandBufferExecutionFailed` (preserving `step.mark`).
    {
        FakeBackend.reset();
        FakeBackend.g_handler_status.store(hal.CMD_STATUS_NOT_TERMINAL, .release);
        const th = try FakeBackend.startWorker();
        defer FakeBackend.stopWorker(th);

        const hc = try createFakeHc();
        defer hc.destroy();
        var ctx: qs.Context = .{
            .allocator = std.testing.allocator,
            .dev = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() },
            .queue = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) },
            .pipelines = qs.PipelineCache.init(std.testing.allocator),
            .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc),
            .hold_ctx = hc,
        };
        defer {
            ctx.wraps.deinit();
            ctx.pipelines.deinit();
        }

        var arena = try ctx.createArena(4096);
        defer arena.deinit();
        var step = try quickllm.llm.Step.begin(&ctx, &arena);
        const t = try arena.allocTensor(&.{8}, .float32);

        // Bind `arena` into a CB whose completion reports NOT_TERMINAL: hold stays at gpu_holds=1 and hc faults.
        var bad_cb = try ctx.beginCommandBuffer(false);
        const raw_bad = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_bad);
        var enc = try bad_cb.beginCompute();
        try enc.setTensor(t, 0);
        enc.end();
        try std.testing.expectError(Error.CommandBufferExecutionFailed, bad_cb.commitAndWait());
        hc.waitForInflightHandlers();

        try std.testing.expectError(Error.CommandBufferExecutionFailed, step.finish());
        try std.testing.expect(step.mark != null);
        // Best-effort teardown on a lost context: `Step.deinit()` must swallow
        // `CommandBufferExecutionFailed` without panicking even in safety builds.
        step.deinit();
    }
}

// ── Test 27 (T2 / G015, V-P05): foreign CBs (session, llm.Step, foreign Context) block timeline reuse ──

test "residency rev3.0 T2 (G015, V-P05): foreign session CB, llm.Step, and foreign Context CB block timeline reuse" {
    FakeBackend.reset();
    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream_a: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    const hc_a = try createFakeHc();
    defer hc_a.destroy();
    var pool = try qs.pool.MemPool.initWithHoldContext(std.testing.allocator, dev, stream_a, hc_a);
    defer pool.deinit();

    // Variant (a): foreign session CB binds X and stays open; CPU returns X -> timeline acquire MUST NOT return X.
    {
        const pb_x = try pool.acquireForGpuTimeline(4096);
        const x_raw = pb_x.buf.raw;
        const t_x = try pb_x.buf.asTensor(&.{16}, .float32);

        var cb_sess = try qs.CommandBuffer.beginWithHoldContext(stream_a, false, hc_a);
        const raw_sess = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_sess);
        var enc = try cb_sess.beginCompute();
        try enc.setTensor(t_x, 0);
        pool.release(pb_x);

        try std.testing.expectEqual(@as(u32, 1), pb_x.buf.ownerHold().?.foreignCount());
        const pb_other = try pool.acquireForGpuTimeline(4096);
        try std.testing.expect(pb_other.buf.raw != x_raw);
        pool.release(pb_other);

        // Commit & complete session CB -> foreign_holds drops to 0 and X becomes reusable again.
        enc.end();
        try cb_sess.commitAsync();
        defer {
            FakeBackend.fireCb(raw_sess, 0);
            cb_sess.release();
        }
        const pb_still_inflight = try pool.acquireForGpuTimeline(4096);
        try std.testing.expect(pb_still_inflight.buf.raw != x_raw);
        pool.release(pb_still_inflight);

        FakeBackend.fireCb(raw_sess, 0);
        try std.testing.expectEqual(@as(u32, 0), pb_x.buf.ownerHold().?.foreignCount());

        // Drain newer slab `pb_other` out or clear cache? Simply acquire twice: one of the 2 is X!
        const a1 = try pool.acquireForGpuTimeline(4096);
        const a2 = try pool.acquireForGpuTimeline(4096);
        try std.testing.expect(a1.buf.raw == x_raw or a2.buf.raw == x_raw);
        pool.release(a1);
        pool.release(a2);
    }

    // Variant (b): `llm.Step` binds X (begin, bind, submit later) -> timeline acquire MUST NOT return X until finish.
    {
        var ctx_step: qs.Context = .{
            .allocator = std.testing.allocator,
            .dev = dev,
            .queue = stream_a,
            .pipelines = qs.PipelineCache.init(std.testing.allocator),
            .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc_a),
            .hold_ctx = hc_a,
        };
        defer {
            // `hc_a`, `dev`, and `stream_a` are owned by the enclosing test; only free local caches.
            ctx_step.wraps.deinit();
            ctx_step.pipelines.deinit();
        }
        var step_arena = try ctx_step.createArena(4096);
        defer step_arena.deinit();

        pool.clearCache();
        const pb_x = try pool.acquireForGpuTimeline(4096);
        const x_raw = pb_x.buf.raw;
        const t_x = try pb_x.buf.asTensor(&.{16}, .float32);

        var step = try quickllm.llm.Step.begin(&ctx_step, &step_arena);
        const raw_step_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_step_cb);
        try step.enc.setTensor(t_x, 0);
        pool.release(pb_x);

        try std.testing.expectEqual(@as(u32, 1), pb_x.buf.ownerHold().?.foreignCount());
        const pb_other = try pool.acquireForGpuTimeline(4096);
        try std.testing.expect(pb_other.buf.raw != x_raw);
        pool.release(pb_other);

        // Start completion worker so `step.finish()` waits and fires handler.
        const worker = try FakeBackend.startWorker();
        defer FakeBackend.stopWorker(worker);
        try step.finish();
        try std.testing.expectEqual(@as(u32, 0), pb_x.buf.ownerHold().?.foreignCount());
    }

    // Variant (c) (V-P05): foreign Context B on a second queue binds Context A's MemPool slab X.
    {
        pool.clearCache();
        const stream_b: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2008) };
        const hc_b = try createQueueHc(stream_b);
        defer hc_b.destroy();

        const pb_x = try pool.acquireForGpuTimeline(4096);
        const x_raw = pb_x.buf.raw;
        const t_x = try pb_x.buf.asTensor(&.{16}, .float32);

        var cb_b = try qs.CommandBuffer.beginWithHoldContext(stream_b, false, hc_b);
        const raw_cb_b = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb_b);
        {
            var enc_b = try cb_b.beginCompute();
            try enc_b.setTensor(t_x, 0);
            enc_b.end();
        }
        try cb_b.commitAsync();
        defer {
            FakeBackend.fireCb(raw_cb_b, 0);
            cb_b.release();
        }
        pool.release(pb_x);

        try std.testing.expectEqual(@as(u32, 1), pb_x.buf.ownerHold().?.foreignCount());
        const pb_other = try pool.acquireForGpuTimeline(4096);
        defer pool.release(pb_other);
        try std.testing.expect(pb_other.buf.raw != x_raw);

        FakeBackend.fireCb(raw_cb_b, 0);
        try std.testing.expectEqual(@as(u32, 0), pb_x.buf.ownerHold().?.foreignCount());
    }
}

// ── Test 48 (#635): per-Context recovery for AlignedWeightArena, Arena, and DoubleBufferedScheduler ──

test "residency #635: NOT_TERMINAL on Context A AlignedWeightArena, Arena, and DoubleBufferedScheduler leaves fallback and Context B healthy" {
    FakeBackend.reset();
    const fallback = qs.lifecycle.hold.fallbackContext();
    try std.testing.expect(!fallback.isFaulted());

    const dev: qs.Device = .{
        .vt = &FakeBackend.vt_with_handler,
        .raw = @ptrFromInt(0x1000),
        .info = .{ .backend = .metal, .has_unified_memory = true },
        .env = try qs.config.snapshot(),
        .facts = try sharedFakeFacts(),
    };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    // 1. Context A allocates via Context-scoped constructors, binds all into a CB, and suffers NOT_TERMINAL.
    const hc_a = try createFakeHc();
    var ctx_a: qs.Context = .{
        .allocator = std.testing.allocator,
        .dev = dev,
        .queue = stream,
        .pipelines = qs.PipelineCache.init(std.testing.allocator),
        .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc_a),
        .hold_ctx = hc_a,
    };

    var aligned_a = quickweights.AlignedWeightArena.initWithContext(std.testing.allocator, &ctx_a);
    var src_bytes: [64]u8 = @splat(0x3C);
    const t_aligned_a = try aligned_a.copyAligned(&src_bytes, &.{16}, .float32);

    var arena_a = try ctx_a.createArena(16384);
    const t_arena_a = try arena_a.allocTensor(&.{16}, .float32);

    var sched_a = try qs.ext.DoubleBufferedScheduler(quickllm.llm.Step).initWithContext(&ctx_a, 16384);
    const t_sched_a0 = try sched_a.arenas[0].allocTensor(&.{16}, .float32);
    const t_sched_a1 = try sched_a.arenas[1].allocTensor(&.{16}, .float32);

    try std.testing.expectEqual(hc_a, t_aligned_a.owner.?.ctx);
    try std.testing.expectEqual(hc_a, arena_a.ownerHold().?.ctx);
    try std.testing.expectEqual(hc_a, sched_a.arenas[0].ownerHold().?.ctx);
    try std.testing.expectEqual(hc_a, sched_a.arenas[1].ownerHold().?.ctx);

    var cb_a = try ctx_a.beginCommandBuffer(false);
    const raw_cb_a = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb_a);
    {
        var enc_a = try cb_a.beginCompute();
        try enc_a.setTensor(t_aligned_a, 0);
        try enc_a.setTensor(t_arena_a, 1);
        try enc_a.setTensor(t_sched_a0, 2);
        try enc_a.setTensor(t_sched_a1, 3);
        enc_a.end();
    }
    try cb_a.commitAsync();
    FakeBackend.fireCb(raw_cb_a, hal.CMD_STATUS_NOT_TERMINAL);

    // Context A is faulted, while the process-wide fallback context stays completely clean.
    try std.testing.expect(hc_a.isFaulted());
    try std.testing.expect(!fallback.isFaulted());
    try std.testing.expectError(Error.CommandBufferExecutionFailed, t_aligned_a.owner.?.waitForReuse());
    try std.testing.expectError(Error.CommandBufferExecutionFailed, arena_a.reset());
    try std.testing.expectError(Error.CommandBufferExecutionFailed, sched_a.arenas[0].reset());
    try std.testing.expectError(Error.CommandBufferExecutionFailed, sched_a.arenas[1].reset());

    cb_a.release();
    sched_a.deinit();
    arena_a.deinit();
    aligned_a.deinit();
    ctx_a.deinit();

    // 2. Recreated Context B is healthy across all three owners.
    const hc_b = try createFakeHc();
    var ctx_b: qs.Context = .{
        .allocator = std.testing.allocator,
        .dev = dev,
        .queue = stream,
        .pipelines = qs.PipelineCache.init(std.testing.allocator),
        .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc_b),
        .hold_ctx = hc_b,
    };
    defer ctx_b.deinit();

    var aligned_b = quickweights.AlignedWeightArena.initWithContext(std.testing.allocator, &ctx_b);
    defer aligned_b.deinit();
    const t_aligned_b = try aligned_b.copyAligned(&src_bytes, &.{16}, .float32);

    var arena_b = try ctx_b.createArena(16384);
    defer arena_b.deinit();
    const t_arena_b = try arena_b.allocTensor(&.{16}, .float32);

    var sched_b = try qs.ext.DoubleBufferedScheduler(quickllm.llm.Step).initWithContext(&ctx_b, 16384);
    defer sched_b.deinit();
    const t_sched_b0 = try sched_b.arenas[0].allocTensor(&.{16}, .float32);
    const t_sched_b1 = try sched_b.arenas[1].allocTensor(&.{16}, .float32);

    try std.testing.expect(!hc_b.isFaulted());
    try std.testing.expect(!fallback.isFaulted());

    var cb_b = try ctx_b.beginCommandBuffer(false);
    const raw_cb_b = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb_b);
    {
        var enc_b = try cb_b.beginCompute();
        try enc_b.setTensor(t_aligned_b, 0);
        try enc_b.setTensor(t_arena_b, 1);
        try enc_b.setTensor(t_sched_b0, 2);
        try enc_b.setTensor(t_sched_b1, 3);
        enc_b.end();
    }
    try cb_b.commitAsync();
    FakeBackend.fireCb(raw_cb_b, 0);
    cb_b.release();

    try std.testing.expect(!hc_b.isFaulted());
    try std.testing.expect(!fallback.isFaulted());
    try t_aligned_b.owner.?.waitForReuse();
    try arena_b.reset();
    try sched_b.arenas[0].reset();
    try sched_b.arenas[1].reset();
    try sched_b.drainAll();
}

test "encoder: commitAsync post-promotion failure retires CmdState so phase is not committed and Step.finish never waits" {
    const hc = try createFakeHc();
    defer hc.destroy();

    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    const FailSite = enum { register_id, add_handler, commit_async };
    inline for (.{ FailSite.register_id, FailSite.add_handler, FailSite.commit_async }) |site| {
        FakeBackend.reset();
        qs.encoder.setTestFailRegisterIdForTest(site == .register_id);
        defer qs.encoder.setTestFailRegisterIdForTest(false);
        if (site == .add_handler) {
            FakeBackend.g_fail_hook.store(true, .release);
        } else if (site == .commit_async) {
            FakeBackend.g_fail_commit.store(true, .release);
        }
        const slots_before = qs.encoder.cmdStatesLiveCountForTest();
        var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        defer cb.release();

        const want_err: Error = switch (site) {
            .register_id => Error.OutOfMemory,
            .add_handler => Error.UnsupportedOperation,
            .commit_async => Error.CommandBufferCommitFailed,
        };
        try std.testing.expectError(want_err, cb.commitAsync());
        // Post-promotion failure must retire CmdState immediately: never stays .committed,
        // wait() fails without calling backend cmdWait, and slot count returns to baseline.
        try std.testing.expectEqual(@as(?qs.encoder.Phase, null), cb.phase());
        try std.testing.expectEqual(slots_before, qs.encoder.cmdStatesLiveCountForTest());
        try std.testing.expectError(Error.UnsupportedOperation, cb.wait());
        try std.testing.expectEqual(@as(u32, 0), FakeBackend.g_cmd_waits.load(.acquire));
        try std.testing.expectEqual(@as(u32, 0), hc.inflightHandlers());
    }

    // Step.submit() failing in cmdCommitAsync must NOT cause Step.finish() to call cmd.wait().
    {
        FakeBackend.reset();
        FakeBackend.g_fail_commit.store(true, .release);
        var dev_vt = FakeBackend.vt_with_handler;
        const DevMock = struct {
            var fake_buf_mem: [16384]u8 align(16) = @splat(0);
            fn devInit(_: hal.BackendConfig, out_info: *hal.DeviceInfo) Error!*anyopaque {
                out_info.* = .{
                    .max_buffer_bytes = 64 * 1024 * 1024,
                    .recommended_working_set_bytes = 64 * 1024 * 1024,
                    .has_unified_memory = true,
                };
                return @ptrFromInt(0x3000);
            }
            fn devRelease(_: *anyopaque) void {}
            fn streamCreate(_: *anyopaque) Error!*anyopaque {
                return @ptrFromInt(0x3100);
            }
            fn streamRelease(_: *anyopaque) void {}
            fn bufAlloc(_: *anyopaque, len: usize, domain: hal.MemoryDomain) Error!hal.RawBuffer {
                if (len > fake_buf_mem.len) return Error.OutOfMemory;
                return .{ .raw = @ptrCast(&fake_buf_mem[0]), .host_ptr = &fake_buf_mem, .len = len, .domain = domain };
            }
            fn bufRelease(_: *anyopaque) void {}
        };
        dev_vt.deviceInitDefault = DevMock.devInit;
        dev_vt.deviceRelease = DevMock.devRelease;
        dev_vt.streamCreate = DevMock.streamCreate;
        dev_vt.streamRelease = DevMock.streamRelease;
        dev_vt.bufferAlloc = DevMock.bufAlloc;
        dev_vt.bufferRelease = DevMock.bufRelease;

        var prof: qs.quickdevice.DeviceProfile = .{};
        defer prof.deinit(std.testing.allocator);
        try prof.setField(std.testing.allocator, .os, .macos, .host);
        try prof.setField(std.testing.allocator, .unified_memory, true, .host);
        try prof.setField(std.testing.allocator, .page_size, 16384, .host);
        try prof.setField(std.testing.allocator, .max_buffer_bytes, 64 * 1024 * 1024, .host);
        try prof.setField(std.testing.allocator, .total_memory_bytes, 64 * 1024 * 1024, .host);
        try prof.setField(std.testing.allocator, .recommended_working_set_bytes, 64 * 1024 * 1024, .host);
        const facts = try qs.device_facts.initForTest(&prof);
        defer qs.device_facts.deinitForTest(facts);
        var ctx = try qs.Context.initForTest(std.testing.allocator, &dev_vt, facts);
        defer ctx.deinit();
        var arena = try ctx.createArena(16384);
        defer arena.deinit();

        var step = try quickllm.llm.Step.begin(&ctx, &arena);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);

        try std.testing.expectError(Error.CommandBufferCommitFailed, step.submit());
        try std.testing.expectEqual(@as(?qs.encoder.Phase, null), step.phase());
        try step.finish();
        try std.testing.expectEqual(@as(u32, 0), FakeBackend.g_cmd_waits.load(.acquire));
    }
}

test "#225 Part 3: Step KV lease normal submit+wait, finish-without-wait, duplicate bind, and queue mismatch" {
    const alloc = std.testing.allocator;
    FakeBackend.reset();

    var env1: StepKvTestEnv = undefined;
    try env1.initInPlace(alloc);
    defer env1.deinit(alloc);
    var arena1 = try env1.ctx.createArena(16384);
    defer arena1.deinit();

    var env2: StepKvTestEnv = undefined;
    try env2.initInPlace(alloc);
    defer env2.deinit(alloc);
    var arena2 = try env2.ctx.createArena(16384);
    defer arena2.deinit();

    var ledger = try quickcache.Ledger.init(alloc, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer ledger.deinit();

    var pool = try quickllm.kv_pool.KvPool.init(alloc, &env1.ctx, &ledger, .{
        .num_layers = 2,
        .num_kv_heads = 2,
        .head_dim = 16,
    });
    defer pool.deinit();

    // A second KvPool on a different Context/queue MUST fail closed at init with WrongQueue.
    try std.testing.expectError(quickcache.Error.WrongQueue, quickllm.kv_pool.KvPool.init(alloc, &env2.ctx, &ledger, .{
        .num_layers = 2,
        .num_kv_heads = 2,
        .head_dim = 16,
    }));

    const seq = try pool.open();
    const toks_a = [_]i32{ 10, 11, 12 };
    const toks_b = [_]i32{ 13, 14 };

    // Row 1: normal bindKv -> submit -> wait completes .ok, advances len, clears kv_lease.
    {
        var step = try quickllm.llm.Step.begin(&env1.ctx, &arena1);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        defer step.deinit();

        const lease = try step.bindKv(&pool, &.{.{ .seq = seq, .append = 3, .tokens = &toks_a }}, .{});
        try std.testing.expect(step.hasKvLease());
        try std.testing.expect(step.kvLeaseView() != null);
        try std.testing.expectEqual(@as(i32, 3), lease.view.seq_lens[0]);
        try std.testing.expectEqual(@as(u32, 1), ledger.stats().active_leases);
        try std.testing.expectEqual(@as(u32, 1), ledger.stats().pinned_pages);

        // Duplicate bind on same Step refuses with ActiveLease.
        try std.testing.expectError(quickcache.Error.ActiveLease, step.bindKv(&pool, &.{.{ .seq = seq, .append = 1 }}, .{}));

        // Second Context with a distinct queueId refuses with WrongQueue.
        {
            var other_step = try quickllm.llm.Step.begin(&env2.ctx, &arena2);
            const raw_cb2 = FakeBackend.g_last_cb.load(.acquire).?;
            defer std.heap.c_allocator.destroy(raw_cb2);
            defer other_step.deinit();
            try std.testing.expectError(quickcache.Error.WrongQueue, other_step.bindKv(&pool, &.{.{ .seq = seq, .append = 1 }}, .{}));
        }

        try step.submit();
        FakeBackend.fireCb(raw_cb, 0);
        _ = try step.wait();

        try std.testing.expect(!step.hasKvLease());
        try std.testing.expectEqual(@as(?quickcache.LeaseView, null), step.kvLeaseView());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().pinned_pages);
        try std.testing.expectEqual(@as(u32, 3), try ledger.seqLen(seq));

        // Subsequent finish() is a clean no-op.
        try step.finish();
        try std.testing.expectEqual(@as(u32, 3), try ledger.seqLen(seq));
    }

    // Row 2 (Ok via finish without wait): submit -> finish waits and completes .ok.
    {
        var step = try quickllm.llm.Step.begin(&env1.ctx, &arena1);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);

        _ = try step.bindKv(&pool, &.{.{ .seq = seq, .append = 2, .tokens = &toks_b }}, .{});
        try step.submit();
        FakeBackend.fireCb(raw_cb, 0);
        try step.finish();

        try std.testing.expect(!step.hasKvLease());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().pinned_pages);
        try std.testing.expectEqual(@as(u32, 5), try ledger.seqLen(seq));
    }

    _ = try pool.end(seq, 0, null);
    try pool.close();
    try ledger.close();
}

test "#225 Part 3: Step KV lease cancel on unsubmitted finish, failed submit (B1), abortRecording, and stray wait" {
    const alloc = std.testing.allocator;
    FakeBackend.reset();

    var env: StepKvTestEnv = undefined;
    try env.initInPlace(alloc);
    defer env.deinit(alloc);
    var arena = try env.ctx.createArena(16384);
    defer arena.deinit();

    var ledger = try quickcache.Ledger.init(alloc, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer ledger.deinit();

    var pool = try quickllm.kv_pool.KvPool.init(alloc, &env.ctx, &ledger, .{
        .num_layers = 2,
        .num_kv_heads = 2,
        .head_dim = 16,
    });
    defer pool.deinit();

    // Seed a shared partial prefix page via radix donation + attachPrefix + rewind so COW is exercised on cancel.
    const seq_a = try pool.open();
    const pfx = [_]i32{ 1, 2, 3, 4 };
    const t4 = [_]i32{ 21, 22, 23, 24 };
    const t3 = [_]i32{ 31, 32, 33 };
    const t2 = [_]i32{ 41, 42 };
    const t1 = [_]i32{51};
    {
        var s0 = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const raw_cb0 = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb0);
        defer s0.deinit();
        _ = try s0.bindKv(&pool, &.{.{ .seq = seq_a, .append = 4, .tokens = &pfx }}, .{});
        try s0.submit();
        FakeBackend.fireCb(raw_cb0, 0);
        _ = try s0.wait();
    }
    var donated: [1]u32 = undefined;
    const end_a = try pool.end(seq_a, 4, &donated);
    try std.testing.expectEqual(@as(u32, 1), end_a.donated_pages);
    const pfx_pid = donated[0];

    const seq_b = try pool.open();
    try std.testing.expectEqual(@as(u32, 4), try pool.attachPrefix(seq_b, &.{pfx_pid}, &pfx));
    _ = try pool.rewind(seq_b, 2);
    const free_before = ledger.stats().free_pages;

    // Row 3a: Unsubmitted finish rolls back COW + tail pages and keeps seq_b live at len=2.
    {
        var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);

        const lease = try step.bindKv(&pool, &.{.{ .seq = seq_b, .append = 4, .tokens = &t4 }}, .{});
        try std.testing.expectEqual(@as(usize, 1), lease.view.cow_copies.len);
        try std.testing.expect(ledger.stats().free_pages < free_before);

        try step.finish();
        try std.testing.expect(!step.hasKvLease());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try std.testing.expectEqual(free_before, ledger.stats().free_pages);
        try std.testing.expectEqual(quickcache.SeqState.live, try ledger.seqState(seq_b));
        try std.testing.expectEqual(@as(u32, 2), try ledger.seqLen(seq_b));
    }

    // Row 4: Failed submit (cmd_commit_async failure; B1 guarantees phase != .committed) -> finish cancels cleanly.
    {
        FakeBackend.g_fail_commit.store(true, .release);
        defer FakeBackend.g_fail_commit.store(false, .release);

        var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);

        _ = try step.bindKv(&pool, &.{.{ .seq = seq_b, .append = 4, .tokens = &t4 }}, .{});
        try std.testing.expectError(Error.CommandBufferCommitFailed, step.submit());
        try std.testing.expectEqual(@as(?qs.encoder.Phase, null), step.phase());

        try step.finish();
        try std.testing.expect(!step.hasKvLease());
        try std.testing.expectEqual(free_before, ledger.stats().free_pages);
        try std.testing.expectEqual(quickcache.SeqState.live, try ledger.seqState(seq_b));
        try std.testing.expectEqual(@as(u32, 2), try ledger.seqLen(seq_b));
    }

    // Row 3b: abortRecording mid-step cancels lease immediately BEFORE deinit so a new Step can bind right away.
    {
        var step1 = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const raw_cb1 = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb1);
        defer step1.deinit();

        _ = try step1.bindKv(&pool, &.{.{ .seq = seq_b, .append = 3, .tokens = &t3 }}, .{});
        try std.testing.expect(step1.hasKvLease());

        // Trigger an op failure inside Step AFTER validation so `errdefer self.abortRecording()` runs:
        // temporarily fail `kernelCompile` during `step1.rmsNorm`.
        const FailCompile = struct {
            fn compile(_: *anyopaque, _: hal.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) Error!hal.CompiledKernel {
                return Error.PipelineCompileFailed;
            }
        };
        const saved_compile = env.vt.kernelCompile;
        env.vt.kernelCompile = FailCompile.compile;
        defer env.vt.kernelCompile = saved_compile;

        const x = try arena.allocTensor(&.{ 1, 4 }, .bfloat16);
        const w = try arena.allocTensor(&.{4}, .bfloat16);
        try std.testing.expectError(Error.PipelineCompileFailed, step1.rmsNorm(x, w, 1e-5));

        // Lease MUST already be cancelled before step1.deinit() runs!
        try std.testing.expect(!step1.hasKvLease());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try std.testing.expectEqual(free_before, ledger.stats().free_pages);
        try std.testing.expectEqual(quickcache.SeqState.live, try ledger.seqState(seq_b));

        // A second Step binding seq_b BEFORE step1.deinit() runs sees clean len=2 and commits cleanly.
        var step2 = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const raw_cb2 = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb2);
        defer step2.deinit();

        const lease2 = try step2.bindKv(&pool, &.{.{ .seq = seq_b, .append = 1, .tokens = &t1 }}, .{});
        try std.testing.expectEqual(@as(u32, 2), lease2.view.entries[0].start_pos);
        try step2.submit();
        FakeBackend.fireCb(raw_cb2, 0);
        _ = try step2.wait();
        try std.testing.expectEqual(@as(u32, 3), try ledger.seqLen(seq_b));
    }

    // Row 5: Stray pre-submit wait() while .encoding returns CommandBufferExecutionFailed and preserves kv_lease.
    {
        var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        defer step.deinit();

        _ = try step.bindKv(&pool, &.{.{ .seq = seq_b, .append = 2, .tokens = &t2 }}, .{});
        try std.testing.expectError(Error.CommandBufferExecutionFailed, step.wait());
        try std.testing.expect(step.hasKvLease());
        try std.testing.expectEqual(@as(u32, 1), ledger.stats().active_leases);
        try std.testing.expect(ledger.stats().pinned_pages > 0);

        // Subsequent submit -> wait still succeeds and advances len from 3 to 5.
        try step.submit();
        FakeBackend.fireCb(raw_cb, 0);
        _ = try step.wait();
        try std.testing.expect(!step.hasKvLease());
        try std.testing.expectEqual(@as(u32, 5), try ledger.seqLen(seq_b));
    }

    _ = try pool.end(seq_b, 0, null);
    try ledger.releaseRadixPage(pfx_pid);
    try pool.close();
    try ledger.close();
}

test "#225 Part 3: Step KV lease terminal GPU error (!isFaulted) vs Case B delayed -2 fault (waitForInflightHandlers)" {
    const alloc = std.testing.allocator;

    // Row 6: Terminal GPU error (!isFaulted) -> complete(.failed), sequence fails, pages unpin, ledger stays healthy.
    {
        FakeBackend.reset();
        var env: StepKvTestEnv = undefined;
        try env.initInPlace(alloc);
        defer env.deinit(alloc);
        var arena = try env.ctx.createArena(16384);
        defer arena.deinit();

        var ledger = try quickcache.Ledger.init(alloc, .{
            .max_slots = 4,
            .num_pages = 8,
            .page_size = 4,
            .bytes_per_page = 1024,
            .state_kinds = .attention_only,
            .enforce_owner_thread = true,
        });
        defer ledger.deinit();

        var pool = try quickllm.kv_pool.KvPool.init(alloc, &env.ctx, &ledger, .{
            .num_layers = 2,
            .num_kv_heads = 2,
            .head_dim = 16,
        });
        defer pool.deinit();

        const seq = try pool.open();
        var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        defer step.deinit();

        const t3 = [_]i32{ 1, 2, 3 };
        _ = try step.bindKv(&pool, &.{.{ .seq = seq, .append = 3, .tokens = &t3 }}, .{});
        try step.submit();
        FakeBackend.g_fail_wait.store(true, .release);
        FakeBackend.fireCb(raw_cb, 1); // Terminal GPU error (status != -2), HoldContext is NOT faulted.

        try std.testing.expectError(Error.CommandBufferExecutionFailed, step.wait());
        try std.testing.expect(!step.hasKvLease());
        try std.testing.expect(!env.ctx.holdContext().isFaulted());
        try std.testing.expect(!ledger.isFaulted());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().pinned_pages);
        try std.testing.expectEqual(quickcache.SeqState.failed, try ledger.seqState(seq));

        _ = try pool.end(seq, 0, null);
        try std.testing.expectEqual(@as(u32, 8), ledger.stats().free_pages);
        try pool.close();
        try ledger.close();
    }

    // Row 7: Case B (-2 CMD_STATUS_NOT_TERMINAL) with delayed handler race:
    // cmd.wait() returns error BEFORE background thread fires handler(-2); Step.wait() MUST drain
    // via waitForInflightHandlers(), observe isFaulted()==true, and call ledger.abandonFaulted().
    {
        FakeBackend.reset();
        var env: StepKvTestEnv = undefined;
        try env.initInPlace(alloc);
        defer env.deinit(alloc);
        var arena1 = try env.ctx.createArena(16384);
        defer arena1.deinit();
        var arena2 = try env.ctx.createArena(16384);
        defer arena2.deinit();

        var ledger = try quickcache.Ledger.init(alloc, .{
            .max_slots = 4,
            .num_pages = 8,
            .page_size = 4,
            .bytes_per_page = 1024,
            .state_kinds = .attention_only,
            .enforce_owner_thread = true,
        });
        defer ledger.deinit();

        var pool = try quickllm.kv_pool.KvPool.init(alloc, &env.ctx, &ledger, .{
            .num_layers = 2,
            .num_kv_heads = 2,
            .head_dim = 16,
        });
        defer pool.deinit();

        const seq1 = try pool.open();
        const seq2 = try pool.open();

        const t4a = [_]i32{ 1, 2, 3, 4 };
        const t4b = [_]i32{ 5, 6, 7, 8 };
        var step1 = try quickllm.llm.Step.begin(&env.ctx, &arena1);
        const cb1 = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb1);
        defer step1.deinit();
        _ = try step1.bindKv(&pool, &.{.{ .seq = seq1, .append = 4, .tokens = &t4a }}, .{});
        try step1.submit();

        var step2 = try quickllm.llm.Step.begin(&env.ctx, &arena2);
        const cb2 = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb2);
        defer step2.deinit();
        _ = try step2.bindKv(&pool, &.{.{ .seq = seq2, .append = 4, .tokens = &t4b }}, .{});
        try step2.submit();

        const free_while_pinned = ledger.stats().free_pages;
        try std.testing.expectEqual(@as(u32, 6), free_while_pinned);
        try std.testing.expectEqual(@as(u32, 2), ledger.stats().active_leases);

        // Background thread sleeps 20 ms then fires cb1 with -2 (CMD_STATUS_NOT_TERMINAL) and cb2 with 0.
        const DelayedFault = struct {
            fn run(c1: *FakeCb, c2: *FakeCb) void {
                _ = usleep(20_000);
                FakeBackend.fireCb(c1, -2);
                FakeBackend.fireCb(c2, 0);
            }
        };
        FakeBackend.g_fail_wait.store(true, .release);
        var bg = try std.Thread.spawn(.{}, DelayedFault.run, .{ cb1, cb2 });
        defer bg.join();

        // step1.wait() fails cmdWait immediately, MUST wait for inflight handlers, see fault, and abandonFaulted().
        try std.testing.expectError(Error.CommandBufferExecutionFailed, step1.wait());
        try std.testing.expect(!step1.hasKvLease());
        try std.testing.expect(env.ctx.holdContext().isFaulted());
        try std.testing.expect(ledger.isFaulted());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try std.testing.expectEqual(free_while_pinned, ledger.stats().free_pages); // Pinned pages quarantined!
        try std.testing.expectEqual(quickcache.SeqState.failed, try ledger.seqState(seq1));
        try std.testing.expectEqual(quickcache.SeqState.failed, try ledger.seqState(seq2));

        // step2's cmd.wait() returning Ok on the already-faulted ledger must clear kv_lease cleanly (idempotent no-op).
        FakeBackend.g_fail_wait.store(false, .release);
        _ = try step2.wait();
        try std.testing.expect(!step2.hasKvLease());

        // Close & deinit succeed cleanly without tripping active_leases assertion.
        try pool.close();
        try ledger.close();
    }

    // Row 2 fault path: Step dropped via finish() without wait() after Case B -2 fault calls abandonFaulted().
    {
        FakeBackend.reset();
        var env: StepKvTestEnv = undefined;
        try env.initInPlace(alloc);
        defer env.deinit(alloc);
        var arena = try env.ctx.createArena(16384);
        defer arena.deinit();

        var ledger = try quickcache.Ledger.init(alloc, .{
            .max_slots = 4,
            .num_pages = 8,
            .page_size = 4,
            .bytes_per_page = 1024,
            .state_kinds = .attention_only,
            .enforce_owner_thread = true,
        });
        defer ledger.deinit();

        var pool = try quickllm.kv_pool.KvPool.init(alloc, &env.ctx, &ledger, .{
            .num_layers = 2,
            .num_kv_heads = 2,
            .head_dim = 16,
        });
        defer pool.deinit();

        const seq = try pool.open();
        var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb);

        const t4 = [_]i32{ 1, 2, 3, 4 };
        _ = try step.bindKv(&pool, &.{.{ .seq = seq, .append = 4, .tokens = &t4 }}, .{});
        try step.submit();
        FakeBackend.g_fail_wait.store(true, .release);
        FakeBackend.fireCb(cb, -2);

        try std.testing.expectError(Error.CommandBufferExecutionFailed, step.finish());
        try std.testing.expect(!step.hasKvLease());
        try std.testing.expect(ledger.isFaulted());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try std.testing.expectEqual(@as(u32, 7), ledger.stats().free_pages); // Quarantined!
        try pool.close();
        try ledger.close();
    }
}

test "Step.finish and DoubleBufferedScheduler.finish report a failed command buffer that nobody waited for" {
    const alloc = std.testing.allocator;
    FakeBackend.reset();
    defer FakeBackend.reset();
    var env: StepKvTestEnv = undefined;
    try env.initInPlace(alloc);
    defer env.deinit(alloc);

    // The teardown is complete although it reports the error.
    {
        var arena = try env.ctx.createArena(16384);
        defer arena.deinit();
        var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb);
        _ = try arena.allocTensor(&.{8}, .float32);
        try step.submit();
        FakeBackend.g_fail_wait.store(true, .release);
        FakeBackend.fireCb(cb, 5);

        try std.testing.expectError(Error.CommandBufferExecutionFailed, step.finish());
        try std.testing.expect(!env.ctx.holdContext().isFaulted());
        try std.testing.expect(step.mark == null);
        try std.testing.expectEqual(@as(usize, 0), arena.used());
        try step.finish();
    }

    // wait() has reported the error already, so finish() does not report it again.
    {
        FakeBackend.reset();
        var arena = try env.ctx.createArena(16384);
        defer arena.deinit();
        var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb);
        try step.submit();
        FakeBackend.g_fail_wait.store(true, .release);
        FakeBackend.fireCb(cb, 5);
        try std.testing.expectError(Error.CommandBufferExecutionFailed, step.wait());
        try step.finish();
    }

    {
        FakeBackend.reset();
        var sched = try qs.ext.DoubleBufferedScheduler(quickllm.llm.Step).initWithContext(&env.ctx, 16384);
        defer sched.deinit();
        const round = try sched.beginRound();
        var step = try quickllm.llm.Step.begin(&env.ctx, round.arena);
        const cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb);
        defer step.deinit();
        try sched.submitAsync(round, &step);
        FakeBackend.g_fail_wait.store(true, .release);
        FakeBackend.fireCb(cb, 5);

        try std.testing.expectError(Error.CommandBufferExecutionFailed, sched.finish());
        try std.testing.expect(sched.deinited);
        try sched.finish();
    }
}

test "#225 Part 3: off-owner-thread Step.wait() and Step.finish() return Busy and preserve kv_lease" {
    const alloc = std.testing.allocator;
    FakeBackend.reset();

    var env: StepKvTestEnv = undefined;
    try env.initInPlace(alloc);
    defer env.deinit(alloc);
    var arena = try env.ctx.createArena(16384);
    defer arena.deinit();

    var ledger = try quickcache.Ledger.init(alloc, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer ledger.deinit();

    var pool = try quickllm.kv_pool.KvPool.init(alloc, &env.ctx, &ledger, .{
        .num_layers = 2,
        .num_kv_heads = 2,
        .head_dim = 16,
    });
    defer pool.deinit();

    const seq = try pool.open();
    var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
    const cb = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(cb);
    defer step.deinit();

    const t2 = [_]i32{ 1, 2 };
    _ = try step.bindKv(&pool, &.{.{ .seq = seq, .append = 2, .tokens = &t2 }}, .{});
    try step.submit();

    const WrongThreadState = struct {
        step: *quickllm.llm.Step,
        wait_was_busy: bool = false,
        finish_was_busy: bool = false,

        fn run(st: *@This()) void {
            if (st.step.wait()) |_| {} else |err| {
                st.wait_was_busy = (err == Error.Busy);
            }
            if (st.step.finish()) |_| {} else |err| {
                st.finish_was_busy = (err == Error.Busy);
            }
        }
    };
    var wt: WrongThreadState = .{ .step = &step };
    var th = try std.Thread.spawn(.{}, WrongThreadState.run, .{&wt});
    th.join();

    try std.testing.expect(wt.wait_was_busy);
    try std.testing.expect(wt.finish_was_busy);
    // Neither call cleared kv_lease or retired the command buffer!
    try std.testing.expect(step.hasKvLease());
    try std.testing.expectEqual(@as(?qs.encoder.Phase, .committed), step.phase());
    try std.testing.expectEqual(@as(u32, 1), ledger.stats().active_leases);

    // Owner thread completes cleanly afterward.
    FakeBackend.fireCb(cb, 0);
    _ = try step.wait();
    try std.testing.expect(!step.hasKvLease());
    try std.testing.expectEqual(@as(u32, 2), try ledger.seqLen(seq));
    try step.finish();

    _ = try pool.end(seq, 0, null);
    try pool.close();
    try ledger.close();
}

test "#225 Lane A: KvPool close (P08), Phase 1 table-alloc rollback, Phase 2 CoW failure abort, and lease validation" {
    const alloc = std.testing.allocator;
    FakeBackend.reset();

    var env: StepKvTestEnv = undefined;
    try env.initInPlace(alloc);
    defer env.deinit(alloc);
    var arena = try env.ctx.createArena(65536);
    defer arena.deinit();

    var ledger = try quickcache.Ledger.init(alloc, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = try quickllm.kv_pool.KvPool.bytesPerPage(.{
            .num_layers = 2,
            .num_kv_heads = 2,
            .head_dim = 16,
        }, 4),
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer ledger.deinit();

    var pool = try quickllm.kv_pool.KvPool.init(alloc, &env.ctx, &ledger, .{
        .num_layers = 2,
        .num_kv_heads = 2,
        .head_dim = 16,
    });
    defer pool.deinit();

    // Seed shared page for CoW testing.
    const seq_a = try pool.open();
    const pfx = [_]i32{ 10, 20, 30, 40 };
    {
        var s0 = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const cb0 = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb0);
        defer s0.deinit();
        const l0 = try s0.bindKv(&pool, &.{.{ .seq = seq_a, .append = 4, .tokens = &pfx }}, .{});
        // P08: pool.close() MUST refuse while a lease is active.
        try std.testing.expectError(quickcache.Error.ActiveLease, pool.close());
        // Out-of-range layer, mismatched lease id, and mismatched pool pointer MUST fail closed.
        const k_in = try arena.allocTensor(&.{ 4, 2, 16 }, .bfloat16);
        const v_in = try arena.allocTensor(&.{ 4, 2, 16 }, .bfloat16);
        try std.testing.expectError(Error.InvalidShape, s0.pagedAppend(l0, 2, k_in, v_in));
        var bad_lease = l0;
        bad_lease.id = l0.id + 99;
        try std.testing.expectError(Error.InvalidShape, s0.pagedAppend(bad_lease, 0, k_in, v_in));
        {
            var other_ledger = try quickcache.Ledger.init(alloc, .{
                .max_slots = 2,
                .num_pages = 4,
                .page_size = 4,
                .bytes_per_page = 1024,
                .state_kinds = .attention_only,
                .enforce_owner_thread = true,
            });
            defer other_ledger.deinit();
            var other_pool = try quickllm.kv_pool.KvPool.init(alloc, &env.ctx, &other_ledger, .{
                .num_layers = 2,
                .num_kv_heads = 2,
                .head_dim = 16,
            });
            defer other_pool.deinit();
            var wrong_pool_lease = l0;
            wrong_pool_lease.pool = &other_pool;
            try std.testing.expectError(Error.InvalidShape, s0.pagedAppend(wrong_pool_lease, 0, k_in, v_in));
            try other_pool.close();
            try other_ledger.close();
        }
        // Valid layer append + attention encode cleanly through KvPool.
        try s0.pagedAppend(l0, 0, k_in, v_in);
        const q_in = try arena.allocTensor(&.{ 1, 1, 4, 16 }, .bfloat16);
        _ = try s0.pagedAttention(l0, 0, q_in, .{ .scale = 0.25 });
        try s0.submit();
        FakeBackend.fireCb(cb0, 0);
        _ = try s0.wait();
    }
    var donated: [1]u32 = undefined;
    _ = try pool.end(seq_a, 4, &donated);
    const pfx_pid = donated[0];

    const seq_b = try pool.open();
    try std.testing.expectEqual(@as(u32, 4), try pool.attachPrefix(seq_b, &.{pfx_pid}, &pfx));
    _ = try pool.rewind(seq_b, 2);
    const free_before = ledger.stats().free_pages;

    // Phase 1 rollback: table buffer allocation failure rolls back ledger lease cleanly & leaves Step .encoding.
    {
        var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb);
        defer step.deinit();

        FakeBackend.g_fail_alloc.store(true, .release);
        defer FakeBackend.g_fail_alloc.store(false, .release);

        const t2 = [_]i32{ 50, 60 };
        try std.testing.expectError(Error.OutOfMemory, step.bindKv(&pool, &.{.{ .seq = seq_b, .append = 2, .tokens = &t2 }}, .{}));
        try std.testing.expect(!step.hasKvLease());
        try std.testing.expectEqual(@as(?qs.encoder.Phase, .encoding), step.phase());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try std.testing.expectEqual(free_before, ledger.stats().free_pages);
    }

    // Phase 2 failure: CoW kernel compile failure aborts Step (phase == null) & rolls back COW + tail pages.
    {
        const FailCompile = struct {
            fn compile(_: *anyopaque, _: hal.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) Error!hal.CompiledKernel {
                return Error.PipelineCompileFailed;
            }
        };
        const saved_compile = env.vt.kernelCompile;
        env.vt.kernelCompile = FailCompile.compile;
        defer env.vt.kernelCompile = saved_compile;

        var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb);
        defer step.deinit();

        const t3 = [_]i32{ 70, 80, 90 };
        try std.testing.expectError(Error.PipelineCompileFailed, step.bindKv(&pool, &.{.{ .seq = seq_b, .append = 3, .tokens = &t3 }}, .{}));
        try std.testing.expect(!step.hasKvLease());
        try std.testing.expectEqual(@as(?qs.encoder.Phase, null), step.phase());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try std.testing.expectEqual(free_before, ledger.stats().free_pages);
        try std.testing.expectEqual(quickcache.SeqState.live, try ledger.seqState(seq_b));
        try std.testing.expectEqual(@as(u32, 2), try ledger.seqLen(seq_b));
    }

    // Read-only lease refuses pagedAppend with M > 0.
    {
        var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb);
        defer step.deinit();

        const ro_lease = try step.bindKv(&pool, &.{.{ .seq = seq_b, .append = 0 }}, .{});
        const k_one = try arena.allocTensor(&.{ 1, 2, 16 }, .bfloat16);
        const v_one = try arena.allocTensor(&.{ 1, 2, 16 }, .bfloat16);
        try std.testing.expectError(Error.InvalidShape, step.pagedAppend(ro_lease, 0, k_one, v_one));
        try step.finish();
    }

    // Closed KvPool refuses open() and bindKv().
    _ = try pool.end(seq_b, 0, null);
    try ledger.releaseRadixPage(pfx_pid);
    try pool.close();
    try std.testing.expectError(quickcache.Error.InvalidState, pool.open());
    {
        var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb);
        defer step.deinit();
        try std.testing.expectError(quickcache.Error.InvalidState, step.bindKv(&pool, &.{}, .{}));
    }
    try ledger.close();
}

test "#225 Lane A (D01): DoubleBufferedScheduler.submitAsync(*Step) completes KV leases on waitSlot (ok, failed, off-thread Busy)" {
    const alloc = std.testing.allocator;
    FakeBackend.reset();

    var env: StepKvTestEnv = undefined;
    try env.initInPlace(alloc);
    defer env.deinit(alloc);

    var sched = try qs.ext.DoubleBufferedScheduler(quickllm.llm.Step).initWithContext(&env.ctx, 32768);
    defer sched.deinit();

    var ledger = try quickcache.Ledger.init(alloc, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = ONE_LAYER_PAGE_BYTES,
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer ledger.deinit();

    var pool = try quickllm.kv_pool.KvPool.init(alloc, &env.ctx, &ledger, .{
        .num_layers = 1,
        .num_kv_heads = 2,
        .head_dim = 16,
    });
    defer pool.deinit();

    const seq0 = try pool.open();
    const seq1 = try pool.open();

    // 1. Overlapped ping-pong submitAsync(*Step) on two sequences; caller defer step.deinit() is a no-op;
    //    waitSlot completes each Step's KV lease cleanly.
    const t0 = try sched.beginRound();
    var step0 = try quickllm.llm.Step.begin(&env.ctx, t0.arena);
    const cb0 = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(cb0);
    defer step0.deinit();
    const toks0 = [_]i32{ 1, 2, 3 };
    _ = try step0.bindKv(&pool, &.{.{ .seq = seq0, .append = 3, .tokens = &toks0 }}, .{});
    try sched.submitAsync(t0, &step0);
    try std.testing.expect(!step0.hasKvLease());
    try std.testing.expectEqual(@as(?qs.encoder.Phase, null), step0.phase());
    try std.testing.expectEqual(@as(u32, 1), ledger.stats().active_leases);

    const t1 = try sched.beginRound();
    var step1 = try quickllm.llm.Step.beginWithWait(&env.ctx, t1.arena, t1.event, t1.wait_value);
    const cb1 = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(cb1);
    defer step1.deinit();
    const toks1 = [_]i32{ 10, 11 };
    _ = try step1.bindKv(&pool, &.{.{ .seq = seq1, .append = 2, .tokens = &toks1 }}, .{});
    try sched.submitAsync(t1, &step1);
    try std.testing.expectEqual(@as(u32, 2), ledger.stats().active_leases);

    // Off-owner-thread waitSlot(0) AND finish() MUST return Busy without popping inflight[0]
    // or freeing arenas/event under a live command buffer.
    const OffThread = struct {
        sched: *qs.ext.DoubleBufferedScheduler(quickllm.llm.Step),
        wait_busy: bool = false,
        finish_busy: bool = false,
        fn run(st: *@This()) void {
            if (st.sched.waitSlot(0)) |_| {} else |err| {
                st.wait_busy = (err == Error.Busy);
            }
            if (st.sched.finish()) |_| {} else |err| {
                st.finish_busy = (err == Error.Busy);
            }
        }
    };
    var ot: OffThread = .{ .sched = &sched };
    var th = try std.Thread.spawn(.{}, OffThread.run, .{&ot});
    th.join();
    try std.testing.expect(ot.wait_busy);
    try std.testing.expect(ot.finish_busy);
    try std.testing.expect(!sched.deinited);
    try std.testing.expect(sched.inflight[0] != null);
    try std.testing.expect(sched.inflight[1] != null);
    try std.testing.expectEqual(@as(u32, 2), ledger.stats().active_leases);

    // Owner thread completes slot 0 (.ok) and slot 1 (.failed), then finish() drains & frees cleanly.
    FakeBackend.fireCb(cb0, 0);
    _ = try sched.waitSlot(0);
    try std.testing.expectEqual(@as(u32, 3), try ledger.seqLen(seq0));
    try std.testing.expectEqual(@as(u32, 1), ledger.stats().active_leases);

    FakeBackend.g_fail_wait.store(true, .release);
    defer FakeBackend.g_fail_wait.store(false, .release);
    FakeBackend.fireCb(cb1, 1);
    try std.testing.expectError(Error.CommandBufferExecutionFailed, sched.waitSlot(1));
    try std.testing.expect(sched.poisoned);
    try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
    try std.testing.expectEqual(quickcache.SeqState.failed, try ledger.seqState(seq1));
    try sched.finish();
    try std.testing.expect(sched.deinited);

    _ = try pool.end(seq0, 0, null);
    _ = try pool.end(seq1, 0, null);

    // KvPool.readLayerKv: refuses ActiveLease while a Step holds a lease, WrongThread off-owner,
    // InvalidShape on bad layer/size, succeeds when idle, and refuses InvalidState after close.
    {
        const layer_bytes: usize = 8 * 4 * 2 * 16 * @sizeOf(u16);
        const kd = try alloc.alloc(u8, layer_bytes);
        defer alloc.free(kd);
        const vd = try alloc.alloc(u8, layer_bytes);
        defer alloc.free(vd);

        try pool.readLayerKv(0, kd, vd);
        try std.testing.expectError(Error.InvalidShape, pool.readLayerKv(1, kd, vd));
        try std.testing.expectError(Error.InvalidShape, pool.readLayerKv(0, kd[0 .. layer_bytes - 1], vd));

        var rb_arena = try env.ctx.createArena(4096);
        defer rb_arena.deinit();
        const s_rb = try pool.open();
        var st_rb = try quickllm.llm.Step.begin(&env.ctx, &rb_arena);
        defer st_rb.deinit();
        _ = try st_rb.bindKv(&pool, &.{.{ .seq = s_rb, .append = 1, .tokens = &.{9} }}, .{});
        try std.testing.expectError(quickcache.Error.ActiveLease, pool.readLayerKv(0, kd, vd));
        try st_rb.finish();

        const OffRead = struct {
            p: *const quickllm.kv_pool.KvPool,
            kd: []u8,
            vd: []u8,
            wrong_thread: bool = false,
            fn run(self: *@This()) void {
                if (self.p.readLayerKv(0, self.kd, self.vd)) |_| {} else |err| {
                    self.wrong_thread = (err == quickcache.Error.WrongThread);
                }
            }
        };
        var or_st: OffRead = .{ .p = &pool, .kd = kd, .vd = vd };
        var or_th = try std.Thread.spawn(.{}, OffRead.run, .{&or_st});
        or_th.join();
        try std.testing.expect(or_st.wrong_thread);

        _ = try pool.end(s_rb, 0, null);
        try pool.close();
        try std.testing.expectError(quickcache.Error.InvalidState, pool.readLayerKv(0, kd, vd));
    }
    try ledger.close();
}

test "#225 Lane B (R01/R02/R04): Step.beginCapture, KvPool.replay padding/CoW/refusals, and compactGraphArena patch preservation" {
    const alloc = std.testing.allocator;
    FakeBackend.reset();

    var env: StepKvTestEnv = undefined;
    try env.initInPlace(alloc);
    defer env.deinit(alloc);

    var ledger = try quickcache.Ledger.init(alloc, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = ONE_LAYER_PAGE_BYTES,
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer ledger.deinit();

    var pool = try quickllm.kv_pool.KvPool.init(alloc, &env.ctx, &ledger, .{
        .num_layers = 1,
        .num_kv_heads = 2,
        .head_dim = 16,
    });
    defer pool.deinit();

    var ledger_other = try quickcache.Ledger.init(alloc, .{
        .max_slots = 2,
        .num_pages = 4,
        .page_size = 4,
        .bytes_per_page = ONE_LAYER_PAGE_BYTES,
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer ledger_other.deinit();

    var pool_other = try quickllm.kv_pool.KvPool.init(alloc, &env.ctx, &ledger_other, .{
        .num_layers = 1,
        .num_kv_heads = 2,
        .head_dim = 16,
    });
    defer pool_other.deinit();

    const HQ: u32 = 4;
    const HKV: u32 = 2;
    const D: u32 = 16;
    const CAP_B: u32 = 2;
    const CAP_S: u32 = 2;
    const CAP_MAX_PAGES: u32 = 2;
    const rcfg: quickllm.kv_pool.RopeAppendConfig = .{ .hq = HQ, .rope_dims = 8 };
    const acfg: quickllm.kv_pool.PagedAttentionConfig = .{ .scale = 0.25, .is_causal = true };

    var cap_arena = try env.ctx.createArena(65536);
    defer cap_arena.deinit();
    var exec_arena = try env.ctx.createArena(65536);
    defer exec_arena.deinit();
    var live_arena = try env.ctx.createArena(65536);
    defer live_arena.deinit();

    // Allocate caller patch inputs in cap_arena so we also prove compactGraphArena skips patch tensors.
    const qkv_cap_raw = try cap_arena.allocTensor(&.{ CAP_S, (HQ + 2 * HKV) * D }, .bfloat16);
    const pos_cap_raw = try cap_arena.allocTensor(&.{CAP_S}, .int32);
    const qkv_patch = try qkv_cap_raw.withPatch(0);
    const pos_patch = try pos_cap_raw.withPatch(1);

    var graph = qs.ReplayGraph.init(alloc);
    defer graph.deinit();

    var o_cap: qs.Tensor = undefined;
    var q_rot_off: usize = 0;
    var q_rot_size: usize = 0;
    var o_cap_off: usize = 0;
    var o_cap_size: usize = 0;
    {
        var cap_step = try quickllm.llm.Step.beginCapture(&env.ctx, &cap_arena, &graph);
        defer cap_step.deinit();
        try std.testing.expect(cap_step.isCapture());
        try std.testing.expectEqual(@as(?qs.encoder.Phase, .encoding), cap_step.phase());
        try std.testing.expectError(Error.UnsupportedOperation, cap_step.submit());
        try std.testing.expectError(Error.UnsupportedOperation, cap_step.wait());
        try std.testing.expectError(Error.UnsupportedOperation, cap_step.bindKv(&pool, &.{}, .{}));

        const cap_lease = try cap_step.bindKvForCapture(&pool, .{
            .batch_size = CAP_B,
            .slot_mapping_len = CAP_S,
            .max_pages = CAP_MAX_PAGES,
            .reserved_patch_base = 2,
        });
        try std.testing.expect(!cap_step.hasKvLease());
        try std.testing.expectEqual(@as(?quickcache.LeaseView, null), cap_step.kvLeaseView());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);

        const q_rot = try cap_step.ropePagedAppend(cap_lease, 0, qkv_patch, null, null, pos_patch, rcfg);
        q_rot_off = q_rot.byteOffset();
        q_rot_size = cap_arena.used() - q_rot_off;

        const q_4d = try cap_step.view(q_rot, &.{ CAP_B, 1, HQ, D });
        o_cap = try cap_step.pagedAttention(cap_lease, 0, q_4d, acfg);
        o_cap_off = o_cap.byteOffset();
        o_cap_size = cap_arena.used() - o_cap_off;

        try cap_step.finish();
        try std.testing.expectEqual(@as(?qs.encoder.Phase, null), cap_step.phase());
    }

    // Capture recorded exact KvCaptureMeta and did NOT mutate the ledger.
    try std.testing.expect(graph.isKvGraph());
    try std.testing.expectEqual(@as(usize, 2), graph.cmdCount());
    const meta = graph.kvCaptureMeta() orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(pool.id, meta.pool_id);
    try std.testing.expectEqual(CAP_B, meta.batch_size);
    try std.testing.expectEqual(CAP_S, meta.slot_mapping_len);
    try std.testing.expectEqual(CAP_MAX_PAGES, meta.max_pages);
    try std.testing.expectEqual(@as(u16, 2), meta.block_tables_patch_id);
    try std.testing.expectEqual(@as(u16, 3), meta.slot_mapping_patch_id);
    try std.testing.expectEqual(@as(u16, 4), meta.seq_lens_patch_id);
    try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);

    // R04: compactGraphArena MUST NOT move or allocate target_arena space for patch tensors
    // in `out_specs` (fails on main when a `.buffer_patch` tensor backed by `cap_arena` is passed).
    {
        var allocs = [_]qs.replay.ArenaAlloc{
            .{ .old_off = qkv_cap_raw.byteOffset(), .size = pos_cap_raw.byteOffset() - qkv_cap_raw.byteOffset() },
            .{ .old_off = pos_cap_raw.byteOffset(), .size = q_rot_off - pos_cap_raw.byteOffset() },
            .{ .old_off = q_rot_off, .size = q_rot_size },
            .{ .old_off = o_cap_off, .size = o_cap_size },
        };
        const waves = [_]u32{ 0, 1 };
        var out_specs = [_]qs.Tensor{ qkv_patch, o_cap };
        const hw = try graph.compactGraphArena(&out_specs, &allocs, &waves, cap_arena.buf.raw, &exec_arena);
        // Patch tensor `out_specs[0]` MUST stay untouched (still patch_id=0 on cap_arena, NOT marked used).
        try std.testing.expect(!allocs[0].used);
        try std.testing.expect(!allocs[1].used);
        try std.testing.expectEqual(@as(?u16, 0), out_specs[0].patchId());
        try std.testing.expectEqual(cap_arena.buf.raw, out_specs[0].mtlBuf().?);
        // Real output `out_specs[1]` was relocated into `exec_arena` and compacted_hw covers only real intermediates.
        try std.testing.expect(allocs[2].used);
        try std.testing.expect(allocs[3].used);
        try std.testing.expectEqual(exec_arena.buf.raw, out_specs[1].mtlBuf().?);
        try std.testing.expect(hw <= q_rot_size + o_cap_size);
    }

    // Live inputs for replay calls.
    var live_qkv_buf = try env.ctx.allocBuffer(CAP_S * (HQ + 2 * HKV) * D * 2);
    defer live_qkv_buf.deinit();
    var live_pos_buf = try env.ctx.allocBuffer(CAP_S * 4);
    defer live_pos_buf.deinit();
    const live_qkv = try live_qkv_buf.asTensor(&.{ CAP_S, (HQ + 2 * HKV) * D }, .bfloat16);
    const live_pos = try live_pos_buf.asTensor(&.{CAP_S}, .int32);
    const live_patches = [_]qs.Tensor{ live_qkv, live_pos };

    const seq0 = try pool.open();
    const seq1 = try pool.open();
    const seq2 = try pool.open();
    const seq_other = try pool_other.open();

    // Direct ReplayGraph.replay MUST still refuse the captured KV graph.
    {
        var cb = try env.ctx.beginCommandBuffer(true);
        const cb_rec = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb_rec);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();
        try std.testing.expectError(Error.UnsupportedOperation, graph.replay(&enc, &live_patches));
    }

    // Refusal matrix on KvPool.replay (zero leaked leases on every refusal).
    {
        var empty_graph = qs.ReplayGraph.init(alloc);
        defer empty_graph.deinit();

        var st = try quickllm.llm.Step.begin(&env.ctx, &live_arena);
        const cb_rec = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb_rec);
        defer st.deinit();

        // Uncaptured graph refused.
        try std.testing.expectError(
            Error.UnsupportedOperation,
            pool.replay(&st, &empty_graph, &.{.{ .seq = seq0, .append = 1, .tokens = &.{1} }}, &live_patches),
        );
        // Wrong pool refused (pool_other cannot replay pool's captured graph).
        try std.testing.expectError(
            Error.UnsupportedOperation,
            pool_other.replay(&st, &graph, &.{.{ .seq = seq_other, .append = 1, .tokens = &.{1} }}, &live_patches),
        );
        // Wrong caller patch count refused.
        try std.testing.expectError(
            Error.InvalidShape,
            pool.replay(&st, &graph, &.{.{ .seq = seq0, .append = 1, .tokens = &.{1} }}, live_patches[0..1]),
        );
        // Batch overflow (`items.len > CAP_B`) refused.
        try std.testing.expectError(
            Error.InvalidShape,
            pool.replay(&st, &graph, &.{
                .{ .seq = seq0, .append = 0 },
                .{ .seq = seq1, .append = 0 },
                .{ .seq = seq2, .append = 0 },
            }, &live_patches),
        );
        // Total appends overflow (`total_appends > CAP_S`) refused.
        try std.testing.expectError(
            Error.InvalidShape,
            pool.replay(&st, &graph, &.{.{ .seq = seq0, .append = 3, .tokens = &.{ 1, 2, 3 } }}, &live_patches),
        );
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try std.testing.expect(!st.hasKvLease());
        try st.finish();
    }

    // Sequence exceeding captured `max_pages` (2 pages * 4 = 8 tokens -> 9th token refused with SequenceTooLong).
    {
        // Pre-populate seq0 with 8 tokens (2 pages) via normal eager bindKv.
        var st_fill = try quickllm.llm.Step.begin(&env.ctx, &live_arena);
        const cb_fill = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb_fill);
        defer st_fill.deinit();
        const toks8 = [_]i32{ 10, 11, 12, 13, 14, 15, 16, 17 };
        _ = try st_fill.bindKv(&pool, &.{.{ .seq = seq0, .append = 8, .tokens = &toks8 }}, .{});
        try st_fill.submit();
        FakeBackend.fireCb(cb_fill, 0);
        _ = try st_fill.wait();
        try std.testing.expectEqual(@as(u32, 8), try ledger.seqLen(seq0));

        var st_ovf = try quickllm.llm.Step.begin(&env.ctx, &live_arena);
        const cb_ovf = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb_ovf);
        defer st_ovf.deinit();
        try std.testing.expectError(
            quickcache.Error.SequenceTooLong,
            pool.replay(&st_ovf, &graph, &.{.{ .seq = seq0, .append = 1, .tokens = &.{18} }}, &live_patches),
        );
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try st_ovf.finish();
    }

    // Underfilled batch (`actual_B = 1 < CAP_B = 2`, `actual_S = 1 < CAP_S = 2`) succeeds via KvPool.replay,
    // binds a fresh lease, and completes cleanly on `step.wait()`.
    {
        var st = try quickllm.llm.Step.begin(&env.ctx, &live_arena);
        const cb_rec = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb_rec);
        defer st.deinit();
        if (exec_arena.ownerHold()) |own| try st.addGraphHold(own);
        try pool.replay(&st, &graph, &.{.{ .seq = seq1, .append = 1, .tokens = &.{42} }}, &live_patches);
        try std.testing.expect(st.hasKvLease());
        try std.testing.expectEqual(@as(u32, 1), ledger.stats().active_leases);
        try st.submit();
        FakeBackend.fireCb(cb_rec, 0);
        _ = try st.wait();
        try std.testing.expectEqual(@as(u32, 1), try ledger.seqLen(seq1));
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try st.finish();
    }

    // Live CoW during KvPool.replay: donate seq0's page 0 (`keep_len = 4` -> radix ref),
    // attach onto seq2 (`refs == 2`), rewind seq2 to 2 (mid-page boundary), and replay an append -> CoW copy!
    {
        var donated: [2]u32 = undefined;
        const er = try pool.end(seq0, 4, &donated);
        try std.testing.expectEqual(@as(u32, 1), er.donated_pages);
        const p0 = donated[0];
        defer ledger.releaseRadixPage(p0) catch {};

        const pref = [_]i32{ 10, 11, 12, 13 };
        const attached = try pool.attachPrefix(seq2, &.{p0}, &pref);
        try std.testing.expectEqual(@as(u32, 4), attached);
        _ = try pool.rewind(seq2, 2);
        try std.testing.expectEqual(@as(u32, 2), (try ledger.pageRefs(p0)));

        var st_cow = try quickllm.llm.Step.begin(&env.ctx, &live_arena);
        const cb_cow = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb_cow);
        defer st_cow.deinit();
        if (exec_arena.ownerHold()) |own| try st_cow.addGraphHold(own);
        try pool.replay(&st_cow, &graph, &.{.{ .seq = seq2, .append = 1, .tokens = &.{99} }}, &live_patches);
        const lv = st_cow.kvLeaseView().?;
        try std.testing.expectEqual(@as(usize, 1), lv.cow_copies.len);
        try std.testing.expectEqual(p0, lv.cow_copies[0].src_page);
        try std.testing.expectEqual(@as(u32, 2), lv.cow_copies[0].copy_tokens);
        try st_cow.submit();
        FakeBackend.fireCb(cb_cow, 0);
        _ = try st_cow.wait();
        try std.testing.expectEqual(@as(u32, 3), try ledger.seqLen(seq2));
        try std.testing.expect((try ledger.seqPages(seq2))[0] != p0);
        try st_cow.finish();
    }

    // Reserved KV patch-ID collision enforcement (blocking review finding on #1388):
    // 1. Capture with `reserved_patch_base = 1` while caller `pos_patch` uses ID 1 MUST fail,
    //    wipe `kv_capture` so the graph cannot be replayed, and leave 0 active leases.
    {
        var bad_graph = qs.ReplayGraph.init(alloc);
        defer bad_graph.deinit();
        var cap_bad = try quickllm.llm.Step.beginCapture(&env.ctx, &cap_arena, &bad_graph);
        defer cap_bad.deinit();
        const cap_lease = try cap_bad.bindKvForCapture(&pool, .{
            .batch_size = CAP_B,
            .slot_mapping_len = CAP_S,
            .max_pages = CAP_MAX_PAGES,
            .reserved_patch_base = 1,
        });
        const q_rot = try cap_bad.ropePagedAppend(cap_lease, 0, qkv_patch, null, null, pos_patch, rcfg);
        const q_4d = try cap_bad.view(q_rot, &.{ CAP_B, 1, HQ, D });
        _ = try cap_bad.pagedAttention(cap_lease, 0, q_4d, acfg);
        try std.testing.expectError(Error.InvalidShape, cap_bad.finish());
        try std.testing.expectEqual(@as(?qs.replay.KvCaptureMeta, null), bad_graph.kvCaptureMeta());
        try std.testing.expectEqual(@as(usize, 0), bad_graph.cmdCount());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);

        var st_bad = try quickllm.llm.Step.begin(&env.ctx, &live_arena);
        const cb_bad = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb_bad);
        defer st_bad.deinit();
        try std.testing.expectError(
            Error.UnsupportedOperation,
            pool.replay(&st_bad, &bad_graph, &.{.{ .seq = seq1, .append = 1, .tokens = &.{7} }}, live_patches[0..1]),
        );
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try st_bad.finish();
    }

    // 2. Pre-bind collision: a caller op using patch ID 1 recorded BEFORE `bindKvForCapture`
    //    with `reserved_patch_base = 1` is refused immediately at `bindKvForCapture`.
    {
        var pre_graph = qs.ReplayGraph.init(alloc);
        defer pre_graph.deinit();
        var cap_pre = try quickllm.llm.Step.beginCapture(&env.ctx, &cap_arena, &pre_graph);
        defer cap_pre.deinit();
        const a_patch = try (try cap_arena.allocTensor(&.{4}, .bfloat16)).withPatch(1);
        const b_raw = try cap_arena.allocTensor(&.{4}, .bfloat16);
        _ = try cap_pre.add(a_patch, b_raw);
        try std.testing.expectError(Error.InvalidShape, cap_pre.bindKvForCapture(&pool, .{
            .batch_size = CAP_B,
            .slot_mapping_len = CAP_S,
            .max_pages = CAP_MAX_PAGES,
            .reserved_patch_base = 1,
        }));
        try std.testing.expectEqual(@as(?qs.replay.KvCaptureMeta, null), pre_graph.kvCaptureMeta());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
    }

    // 3. Post-capture collision (e.g. converting an output/caller slot via `toPatch` into a
    //    reserved patch ID `[base, base+3)` or `>= base+3`): `KvPool.replay` refuses BEFORE
    //    binding any lease (0 active leases).
    {
        var post_graph = qs.ReplayGraph.init(alloc);
        defer post_graph.deinit();
        var cap_post = try quickllm.llm.Step.beginCapture(&env.ctx, &cap_arena, &post_graph);
        defer cap_post.deinit();
        const cap_lease = try cap_post.bindKvForCapture(&pool, .{
            .batch_size = CAP_B,
            .slot_mapping_len = CAP_S,
            .max_pages = CAP_MAX_PAGES,
            .reserved_patch_base = 2,
        });
        const q_rot = try cap_post.ropePagedAppend(cap_lease, 0, qkv_patch, null, null, pos_patch, rcfg);
        const q_4d = try cap_post.view(q_rot, &.{ CAP_B, 1, HQ, D });
        _ = try cap_post.pagedAttention(cap_lease, 0, q_4d, acfg);
        try cap_post.finish();

        // Find the caller `positions` patch binding (ID 1) and retarget it into reserved ID 2,
        // then above-reserved ID 5; both MUST be refused by `KvPool.replay` with 0 active leases.
        var pos_bind: ?*qs.replay.SlotBinding = null;
        for (post_graph.bindingsMutForTest()) |*b| {
            if (b.kind == .patch_tensor and b.patch_id == 1) {
                pos_bind = b;
                break;
            }
        }
        const pb = pos_bind orelse return error.TestUnexpectedResult;

        var st_post = try quickllm.llm.Step.begin(&env.ctx, &live_arena);
        const cb_post = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb_post);
        defer st_post.deinit();

        pb.patch_id = 2; // collides with reserved block_tables slot
        try std.testing.expectError(
            Error.InvalidShape,
            pool.replay(&st_post, &post_graph, &.{.{ .seq = seq1, .append = 1, .tokens = &.{8} }}, &live_patches),
        );
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);

        pb.patch_id = 5; // sits above reserved [2, 5)
        try std.testing.expectError(
            Error.InvalidShape,
            pool.replay(&st_post, &post_graph, &.{.{ .seq = seq1, .append = 1, .tokens = &.{8} }}, &live_patches),
        );
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try st_post.finish();
    }

    // 4. Aborted capture (`abortRecording` on failed dispatch) clears `kv_capture` and commands
    //    so a partially recorded graph can never be replayed.
    {
        var abort_graph = qs.ReplayGraph.init(alloc);
        defer abort_graph.deinit();
        var cap_ab = try quickllm.llm.Step.beginCapture(&env.ctx, &cap_arena, &abort_graph);
        defer cap_ab.deinit();
        const cap_lease = try cap_ab.bindKvForCapture(&pool, .{
            .batch_size = CAP_B,
            .slot_mapping_len = CAP_S,
            .max_pages = CAP_MAX_PAGES,
            .reserved_patch_base = 2,
        });
        const q_rot = try cap_ab.ropePagedAppend(cap_lease, 0, qkv_patch, null, null, pos_patch, rcfg);
        const q_4d = try cap_ab.view(q_rot, &.{ CAP_B, 1, HQ, D });
        // Invalid negative softcap fails inside `encodePagedAttention` and triggers `abortRecording`.
        try std.testing.expectError(Error.InvalidShape, cap_ab.pagedAttention(cap_lease, 0, q_4d, .{
            .scale = 0.25,
            .is_causal = true,
            .softcap = -1.0,
        }));
        try std.testing.expectEqual(@as(?qs.replay.KvCaptureMeta, null), abort_graph.kvCaptureMeta());
        try std.testing.expectEqual(@as(usize, 0), abort_graph.cmdCount());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
    }

    _ = try pool.end(seq1, 0, null);
    _ = try pool.end(seq2, 0, null);
    _ = try pool_other.end(seq_other, 0, null);
    try pool.close();
    try pool_other.close();
    try ledger.close();
    try ledger_other.close();
}
