//! Buffer pools, Metal residency (#528, rev3.0) and teardown r3 lifetime tests.
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const quickmlx = @import("quickmlx");
const test_operands = @import("qs_test_support").test_operands;
const fsopen = @import("fsopen");
const quickweights = @import("quickweights");
const common = @import("qs_test_support").gpu_common;
const requireResidencySets = common.requireResidencySets;

/// Fail-closed residency membership assertion (#392, #528):
/// - When the device supports Metal 3 `MTLResidencySet` (all Apple Silicon macOS 15+ hardware),
///   `residencyContainsForTest` MUST return a non-null bool equal to `want` (never silently pass).
/// - When the device does not support residency sets (e.g. paravirtual CI VM or dynamic Metal
///   plugin without internal test probes), `residencyContainsForTest` MUST return `null`.
fn expectResidencyContains(dev_raw: *anyopaque, queue_raw: *anyopaque, buf_raw: *anyopaque, want: bool) !void {
    if (qs.backend.metal.supportsResidencySetsForTest(dev_raw)) {
        const is_res = qs.backend.metal.residencyContainsForTest(queue_raw, buf_raw) orelse
            return error.TestUnexpectedResult;
        try std.testing.expectEqual(want, is_res);
    } else {
        try std.testing.expectEqual(@as(?bool, null), qs.backend.metal.residencyContainsForTest(queue_raw, buf_raw));
    }
}

fn verifyWarmedClasses(pool: *qs.MemPool, classes: []const usize) !void {
    var held: [16]qs.PooledBuf = undefined;
    std.debug.assert(classes.len <= held.len);
    var held_n: usize = 0;
    defer {
        for (held[0..held_n]) |pb| pool.release(pb);
    }

    for (classes, 0..) |sz, i| {
        const pb = if ((i & 1) == 0) try pool.acquire(sz) else try pool.acquireForGpu(sz);
        held[held_n] = pb;
        held_n += 1;
        try std.testing.expect(pb.from_pool);
        try std.testing.expectEqual(sz, pb.capacity);
        if (pb.buf.ptr) |p| {
            // Pages were pre-faulted and zero-initialized on unified memory.
            try std.testing.expectEqual(@as(u8, 0), p[0]);
            try std.testing.expectEqual(@as(u8, 0), p[pb.buf.len - 1]);
        }
    }
}

test "gpu: MemPool warmBufferPool (16 MiB), budget=0 no-op, and immediate from_pool hits" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var pool = try qs.MemPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer pool.deinit();

    // budget == 0 is a strict no-op.
    try std.testing.expectEqual(@as(usize, 0), pool.warmBufferPool(0));
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());

    const budget: usize = 16 * 1024 * 1024;
    const warmed = pool.warmBufferPool(budget);
    try std.testing.expect(warmed > 0);
    try std.testing.expect(warmed <= budget);
    try std.testing.expectEqual(warmed, pool.pooledBytes());

    // Every warmed class in the 16 MiB ladder (64 KiB .. 4 MiB) must hit `from_pool == true` immediately.
    const warmed_classes = [_]usize{
        64 * 1024,
        128 * 1024,
        256 * 1024,
        512 * 1024,
        1 * 1024 * 1024,
        2 * 1024 * 1024,
        4 * 1024 * 1024,
    };
    try verifyWarmedClasses(&pool, &warmed_classes);
    try std.testing.expectEqual(warmed, pool.pooledBytes());

    pool.clearCache();
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());
}

test "gpu: #962 MemPool warmBufferPool helper releases acquired buffer on assertion error" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var pool = try qs.MemPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer pool.deinit();

    const budget: usize = 16 * 1024 * 1024;
    const warmed = pool.warmBufferPool(budget);
    try std.testing.expectEqual(warmed, pool.pooledBytes());

    // Dirty one 64 KiB warmed buffer so `verifyWarmedClasses` fails its zero-page assertion
    // on the second iteration (after already holding the 128 KiB buffer).
    const poisoned = try pool.acquire(64 * 1024);
    try std.testing.expect(poisoned.from_pool);
    poisoned.buf.ptr.?[0] = 0xAA;
    pool.release(poisoned);
    try std.testing.expectEqual(warmed, pool.pooledBytes());

    const failing_classes = [_]usize{ 128 * 1024, 64 * 1024 };
    try std.testing.expectError(error.TestExpectedEqual, verifyWarmedClasses(&pool, &failing_classes));
    // Both the already-held 128 KiB buffer AND the in-flight 64 KiB buffer must be released back.
    try std.testing.expectEqual(warmed, pool.pooledBytes());

    pool.clearCache();
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());
}

test "gpu: MemPool custom warmSpecs respects counts, budget, and cache limit" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var pool = try qs.MemPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer pool.deinit();

    const specs = [_]qs.MemPool.WarmSpec{
        .{ .bytes = 256 * 1024, .count = 3 },
        .{ .bytes = 2 * 1024 * 1024, .count = 2 },
        .{ .bytes = 0, .count = 2 }, // ignored
        .{ .bytes = 512 * 1024, .count = 0 }, // ignored
    };
    try std.testing.expectEqual(@as(usize, 0), pool.warmSpecs(&specs, 0));
    try std.testing.expectEqual(@as(usize, 0), pool.warmSpecs(&.{}, 8 * 1024 * 1024));

    const expected = 3 * (256 * 1024) + 2 * (2 * 1024 * 1024);
    const warmed = pool.warmSpecs(&specs, 16 * 1024 * 1024);
    try std.testing.expectEqual(expected, warmed);
    try std.testing.expectEqual(expected, pool.pooledBytes());

    // 3x 256 KiB slabs hit the pool; a 4th simultaneous acquire misses (`from_pool == false`).
    const a0 = try pool.acquire(256 * 1024);
    defer pool.release(a0);
    const a1 = try pool.acquire(256 * 1024);
    defer pool.release(a1);
    const a2 = try pool.acquire(256 * 1024);
    defer pool.release(a2);
    const a3 = try pool.acquire(256 * 1024);
    defer pool.release(a3);
    try std.testing.expect(a0.from_pool);
    try std.testing.expect(a1.from_pool);
    try std.testing.expect(a2.from_pool);
    try std.testing.expect(!a3.from_pool);

    // 2x 2 MiB slabs hit the pool immediately.
    const b0 = try pool.acquireForGpu(2 * 1024 * 1024);
    defer pool.release(b0);
    const b1 = try pool.acquireForGpu(2 * 1024 * 1024);
    defer pool.release(b1);
    try std.testing.expect(b0.from_pool);
    try std.testing.expect(b1.from_pool);

    // Verify `max_pool_bytes` cap is strictly respected even when `budget_bytes` is larger.
    var capped = try qs.MemPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer capped.deinit();
    _ = capped.setCacheLimit(3 * 1024 * 1024);
    const cap_specs = [_]qs.MemPool.WarmSpec{
        .{ .bytes = 1 * 1024 * 1024, .count = 5 },
    };
    const cap_warmed = capped.warmSpecs(&cap_specs, 8 * 1024 * 1024);
    try std.testing.expectEqual(@as(usize, 3 * 1024 * 1024), cap_warmed);
    try std.testing.expectEqual(@as(usize, 3 * 1024 * 1024), capped.pooledBytes());
}

test "gpu: mlx prewarmPool, prewarmPoolSpecs, and qs_mlx_prewarm_pool C-ABI entrypoint" {
    const m = quickmlx.mlx;

    // budget == 0 / empty specs are strict no-ops.
    try std.testing.expectEqual(@as(usize, 0), try m.qs_mlx_prewarm_pool(0));
    try std.testing.expectEqual(@as(usize, 0), m.prewarmPool(0));
    try std.testing.expectEqual(@as(usize, 0), m.prewarmPoolSpecs(&.{}, 4 * 1024 * 1024));

    // Reset cache so we verify exact bytes warmed through C-ABI + Zig spec helpers.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_clear_cache());

    const c_warmed = try m.qs_mlx_prewarm_pool(8 * 1024 * 1024);
    try std.testing.expect(c_warmed > 0);
    try std.testing.expect(c_warmed <= 8 * 1024 * 1024);

    var cache_after_c: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_cache_memory(&cache_after_c));
    try std.testing.expect(cache_after_c >= c_warmed);

    const spec_warmed = m.prewarmPoolSpecs(&.{
        .{ .bytes = 512 * 1024, .count = 2 },
    }, 2 * 1024 * 1024);
    try std.testing.expectEqual(@as(usize, 1024 * 1024), spec_warmed);

    var cache_after_spec: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_cache_memory(&cache_after_spec));
    try std.testing.expectEqual(cache_after_c + spec_warmed, cache_after_spec);
}

test "gpu: Wave 20 MemPool purge-on-evict, hold-based backpressure, and residency commit" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var pool = try qs.MemPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer pool.deinit();

    const MiB: usize = 1024 * 1024;
    // Cap pool at 32 MiB so 3x 16 MiB slabs trigger eviction + purgeBuffer cleanly.
    _ = pool.setCacheLimit(32 * MiB);

    const s1 = try pool.acquireForGpu(16 * MiB);
    const s2 = try pool.acquireForGpu(16 * MiB);
    const s3 = try pool.acquireForGpu(16 * MiB);

    pool.release(s1); // enters bucket (live=16 MiB)
    pool.release(s2); // enters bucket (live=32 MiB)
    pool.release(s3); // evicts oldest 16 MiB slab immediately (live=32 MiB)
    try std.testing.expectEqual(@as(usize, 32 * MiB), pool.pooledBytes());

    // Hold-based backpressure: simulate an in-flight CB holding a 24 MiB slab while
    // `active_bytes + 24 MiB > mem_limit`. `acquireForGpu(24 MiB)` must flush/wait on
    // `ctx.hold_ctx` until the simulated completion handler drops the slab back into the pool,
    // then reuse that exact slab (`from_pool == true`)!
    const s_held = try pool.acquireForGpu(24 * MiB);
    var active_bytes: std.atomic.Value(usize) = .init(24 * MiB);
    var mem_limit: std.atomic.Value(usize) = .init(32 * MiB);

    const BackpressureSim = struct {
        extern "c" fn usleep(usec: c_uint) c_int;
        pool: *qs.MemPool,
        hc: *qs.HoldContext,
        active: *std.atomic.Value(usize),
        slab: qs.PooledBuf,
        flushed: std.atomic.Value(bool) = .init(false),
        worker: ?std.Thread = null,

        fn onFlush(raw: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (self.flushed.swap(true, .acq_rel)) return;
            _ = self.hc.beginHandler();
            self.worker = std.Thread.spawn(.{}, runHandler, .{self}) catch {
                self.hc.endHandler();
                return;
            };
        }

        fn runHandler(self: *@This()) void {
            _ = usleep(10_000);
            self.pool.release(self.slab);
            _ = self.active.fetchSub(self.slab.capacity, .acq_rel);
            self.hc.notifyDrops();
            self.hc.endHandler();
        }
    };

    var sim = BackpressureSim{
        .pool = &pool,
        .hc = ctx.hold_ctx,
        .active = &active_bytes,
        .slab = s_held,
    };
    pool.setBackpressure(&active_bytes, &mem_limit, &sim, &BackpressureSim.onFlush);
    defer {
        pool.setBackpressure(null, null, null, null);
        if (sim.worker) |w| w.join();
    }

    const s4 = try pool.acquireForGpu(24 * MiB);
    defer pool.release(s4);
    try std.testing.expect(sim.flushed.load(.acquire));
    try std.testing.expect(pool.backpressureWaitCount() >= 1);
    try std.testing.expect(s4.from_pool);
    try std.testing.expectEqual(s_held.buf.raw, s4.buf.raw);

    // Verify `topUpSpecs` sums colliding same-class specs minus initial existing slabs.
    var topup = try qs.MemPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer topup.deinit();
    _ = topup.warmSpecs(&.{.{ .bytes = 1 * MiB, .count = 1 }}, 8 * MiB);
    // Both 900 KiB and 1 MiB round to the 1 MiB class; total target = 2 + 3 = 5, existing = 1 -> need 4.
    const st = topup.topUpSpecs(&.{
        .{ .bytes = 900 * 1024, .count = 2 },
        .{ .bytes = 1 * MiB, .count = 3 },
    }, 8 * MiB);
    try std.testing.expectEqual(@as(usize, 4), st.slabs);
    try std.testing.expectEqual(@as(usize, 4 * MiB), st.bytes);
    try std.testing.expectEqual(@as(usize, 5 * MiB), topup.pooledBytes());

    // Public residency helpers (`makeArrayResident` + `commitResidency` + C-ABI `qs_mlx_commit_residency`)
    // must be safe on null, empty, and real arrays.
    const m = quickmlx.mlx;
    m.makeArrayResident(.{ .ctx = null });
    var arr = m.mlx_array_new();
    defer _ = m.mlx_array_free(arr);
    m.makeArrayResident(arr); // empty ArrayBox
    const sh = [_]c_int{64};
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&arr, &sh, 1, .bfloat16, m.gpuStream()));
    m.makeArrayResident(arr);
    m.commitResidency();
    m.qs_mlx_commit_residency();
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(m.gpuStream()));
}

test "gpu 34: Wave 21 huge-first pool eviction, mlx_empty, 128-way concat & CB dispatch tuning" {
    const MiB: usize = 1024 * 1024;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // 1. Huge-first eviction: an older 1 MiB small slab MUST survive when a newer 64 MiB huge
    //    slab is evicted to satisfy a 32 MiB cache limit.
    var pool = try qs.MemPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer pool.deinit();
    _ = pool.setCacheLimit(96 * MiB);

    const small_s = try pool.acquireForGpu(1 * MiB);
    pool.release(small_s); // older lru_seq (1 MiB)
    const huge_s = try pool.acquireForGpu(64 * MiB);
    pool.release(huge_s); // newer lru_seq (64 MiB)
    try std.testing.expectEqual(@as(usize, 65 * MiB), pool.pooledBytes());

    _ = pool.setCacheLimit(32 * MiB);
    // Huge 64 MiB slab must be evicted first, leaving the older 1 MiB slab intact!
    try std.testing.expectEqual(@as(usize, 1 * MiB), pool.pooledBytes());
    const small_reuse = try pool.acquireForGpu(1 * MiB);
    defer pool.release(small_reuse);
    try std.testing.expectEqual(small_s.buf.raw, small_reuse.buf.raw);

    // 2. `mlx_empty` + `mlx_slice_update_inplace` (`qs_slice_update_vec16`) roundtrip with non-zero starts
    //    on every axis (including 16B-aligned last-axis start `s3 = 4`) and padded 16B-aligned update strides.
    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_1101 });
        defer case.deinit();

        const d = try case.dims(.{ .B = 4, .H = 5, .CAP = 11, .D = 12, .UB = 2, .UH = 3, .US = 6, .UD = 8 });
        const s0: i32 = try case.offset("s0", 1, d.B - d.UB + 1);
        const s1: i32 = try case.offset("s1", 1, d.H - d.UH + 1);
        const s2: i32 = try case.offset("s2", 1, d.CAP - d.US + 1);
        const s3: i32 = 4; // 16B-aligned non-zero last-axis start (`4 * 4B = 16B`) for `qs_slice_update_vec16`.

        var dst = m.mlx_array_new();
        defer _ = m.mlx_array_free(dst);
        const dst_sh = [_]c_int{ @intCast(d.B), @intCast(d.H), @intCast(d.CAP), @intCast(d.D) };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_empty(&dst, &dst_sh, 4, .float32, gs));

        const bg = try case.mlxInput("bg", .float32, &.{ d.B, d.H, d.CAP, d.D }, .{
            .layout = test_operands.LayoutSpec.default_inner_unit,
            .stride_align = 4,
        });
        const src = try case.mlxInput("src", .float32, &.{ d.UB, d.UH, d.US, d.UD }, .{
            .layout = test_operands.LayoutSpec.default_inner_unit,
            .stride_align = 4,
        });
        const st_all = [_]c_int{ 0, 0, 0, 0 };
        const sp_all = dst_sh;
        const sr4 = [_]c_int{ 1, 1, 1, 1 };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(dst, bg.mlx_arr.?, &st_all, 4, &sp_all, 4, &sr4, 4, gs));

        const st_sub = [_]c_int{ @intCast(s0), @intCast(s1), @intCast(s2), @intCast(s3) };
        const sp_sub = [_]c_int{ @intCast(s0 + d.UB), @intCast(s1 + d.UH), @intCast(s2 + d.US), @intCast(s3 + d.UD) };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(dst, src.mlx_arr.?, &st_sub, 4, &sp_sub, 4, &sr4, 4, gs));

        // Verify both the sliced sub-view AND the entire `dst` tensor (inside == src, outside == bg).
        var view = m.mlx_array_new();
        defer _ = m.mlx_array_free(view);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&view, dst, &st_sub, 4, &sp_sub, 4, &sr4, 4, gs));
        var contig = m.mlx_array_new();
        defer _ = m.mlx_array_free(contig);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&contig, view, false, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));

        const src_log = try src.logical(f32);
        const bg_log = try bg.logical(f32);
        const got_sub = m.mlx_array_data_float32(contig).?;
        for (src_log, 0..) |exp, i| {
            try std.testing.expectEqual(@as(u32, @bitCast(exp)), @as(u32, @bitCast(got_sub[i])));
        }
        const got_all = m.mlx_array_data_float32(dst).?;
        const b_u: usize = @intCast(d.B);
        const h_u: usize = @intCast(d.H);
        const cap_u: usize = @intCast(d.CAP);
        const d_u: usize = @intCast(d.D);
        const s0_u: usize = @intCast(s0);
        const s1_u: usize = @intCast(s1);
        const s2_u: usize = @intCast(s2);
        const s3_u: usize = @intCast(s3);
        const ub_u: usize = @intCast(d.UB);
        const uh_u: usize = @intCast(d.UH);
        const us_u: usize = @intCast(d.US);
        const ud_u: usize = @intCast(d.UD);
        for (0..b_u) |bi| {
            for (0..h_u) |hi| {
                for (0..cap_u) |ci| {
                    for (0..d_u) |di| {
                        const dst_idx = ((bi * h_u + hi) * cap_u + ci) * d_u + di;
                        const in_sub = (bi >= s0_u and bi < s0_u + ub_u) and
                            (hi >= s1_u and hi < s1_u + uh_u) and
                            (ci >= s2_u and ci < s2_u + us_u) and
                            (di >= s3_u and di < s3_u + ud_u);
                        const want = if (in_sub)
                            src_log[(((bi - s0_u) * uh_u + (hi - s1_u)) * us_u + (ci - s2_u)) * ud_u + (di - s3_u)]
                        else
                            bg_log[dst_idx];
                        try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got_all[dst_idx])));
                    }
                }
            }
        }
        try case.finish();
    }

    // 2b. `mlx_empty` boundary cases: scalar (`shape_num=0`) & zero-element `[1, 0, 4]`.
    var empty_scalar = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty_scalar);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_empty(&empty_scalar, null, 0, .float32, gs));
    try std.testing.expectEqual(@as(usize, 0), m.mlx_array_ndim(empty_scalar));

    var empty_zero = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty_zero);
    const zero_sh = [_]c_int{ 1, 0, 4 };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_empty(&empty_zero, &zero_sh, 3, .bfloat16, gs));
    try std.testing.expectEqual(@as(usize, 0), m.mlx_array_size(empty_zero));

    // 3. `mlx_concatenate_axis` boundary cases: B=256 contiguous fast path, B=256 strided fast path, and B=257 fallback.
    var parts257: [257]m.mlx_array = undefined;
    for (0..257) |i| {
        var row: [4]f32 = .{ @floatFromInt(i), @floatFromInt(i + 1), @floatFromInt(i + 2), @floatFromInt(i + 3) };
        const rsh = [_]c_int{ 1, 4 };
        parts257[i] = m.mlx_array_new_data(&row, &rsh, 2, .float32);
    }
    defer for (parts257) |p| {
        _ = m.mlx_array_free(p);
    };
    const vec256 = m.mlx_vector_array_new_data(&parts257, 256);
    defer _ = m.mlx_vector_array_free(vec256);
    var cat256 = m.mlx_array_new();
    defer _ = m.mlx_array_free(cat256);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&cat256, vec256, 0, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const cat256_ptr = m.mlx_array_data_float32(cat256).?;
    for (0..256) |i| {
        for (0..4) |j| {
            try std.testing.expectEqual(@as(f32, @floatFromInt(i + j)), cat256_ptr[i * 4 + j]);
        }
    }

    // B=256 truly non-contiguous strided fast path (transposed 4x2 -> 2x4, strides [1, 4]).
    var strided_src: [256]m.mlx_array = undefined;
    var strided_t: [256]m.mlx_array = undefined;
    const perm_t = [_]c_int{ 1, 0 };
    for (0..256) |i| {
        const fi: f32 = @floatFromInt(i);
        var mat: [8]f32 = .{
            fi * 100.0 + 1.0,  fi * 100.0 + 2.0,
            fi * 100.0 + 11.0, fi * 100.0 + 12.0,
            fi * 100.0 + 21.0, fi * 100.0 + 22.0,
            fi * 100.0 + 31.0, fi * 100.0 + 32.0,
        };
        const csh = [_]c_int{ 4, 2 };
        strided_src[i] = m.mlx_array_new_data(&mat, &csh, 2, .float32);
        strided_t[i] = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&strided_t[i], strided_src[i], &perm_t, 2, gs));
    }
    defer for (0..256) |i| {
        _ = m.mlx_array_free(strided_t[i]);
        _ = m.mlx_array_free(strided_src[i]);
    };
    const vec256_s = m.mlx_vector_array_new_data(&strided_t, 256);
    defer _ = m.mlx_vector_array_free(vec256_s);
    var cat256_s = m.mlx_array_new();
    defer _ = m.mlx_array_free(cat256_s);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&cat256_s, vec256_s, 0, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const cat256_s_ptr = m.mlx_array_data_float32(cat256_s).?;
    for (0..256) |i| {
        const fi: f32 = @floatFromInt(i);
        for (0..2) |r| {
            for (0..4) |c| {
                const want_v = fi * 100.0 + @as(f32, @floatFromInt(c * 10 + r + 1));
                try std.testing.expectEqual(want_v, cat256_s_ptr[(i * 2 + r) * 4 + c]);
            }
        }
    }

    // B=257 fallback path (> CONCAT_FAST_MAX): verify every element across all 257 parts.
    const vec257 = m.mlx_vector_array_new_data(&parts257, 257);
    defer _ = m.mlx_vector_array_free(vec257);
    var cat257 = m.mlx_array_new();
    defer _ = m.mlx_array_free(cat257);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&cat257, vec257, 0, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const cat257_ptr = m.mlx_array_data_float32(cat257).?;
    for (0..257) |i| {
        for (0..4) |j| {
            try std.testing.expectEqual(@as(f32, @floatFromInt(i + j)), cat257_ptr[i * 4 + j]);
        }
    }

    // 4. `setStreamCbDispatches` / `qs_mlx_set_stream_cb_dispatches` tune, clamp & restore.
    const prev0 = m.setStreamCbDispatches(512);
    const prev1 = try m.qs_mlx_set_stream_cb_dispatches(99999);
    try std.testing.expectEqual(@as(u32, 512), prev1);
    const prev_clamped = try m.qs_mlx_set_stream_cb_dispatches(0);
    try std.testing.expectEqual(@as(u32, 8192), prev_clamped);
    const prev2 = m.setStreamCbDispatches(prev0);
    try std.testing.expectEqual(prev0, prev2);
}

test "gpu: residency #528 non-blocking free of in-flight Buffer, Arena, managed_payload, and NativeGraph weight" {
    const m = quickmlx.mlx;
    const gs = m.gpuStream();

    // 1. NativeGraph capturing a `.managed_payload` weight whose CPU handle is dropped BEFORE replay:
    //    GraphResources must retain the weight box so replay AND immediate `ng.deinit()` stay live
    //    until the Metal completion handler drops the graph hold.
    const WeightPayload = struct {
        data: []align(16384) f32,
        dtor_count: *std.atomic.Value(u32),

        fn dtor(raw: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(raw orelse return));
            _ = self.dtor_count.fetchAdd(1, .acq_rel);
            std.heap.page_allocator.free(self.data);
            std.heap.c_allocator.destroy(self);
        }
    };

    var weight_dtor_count: std.atomic.Value(u32) = .init(0);
    const w_buf = try std.heap.page_allocator.alignedAlloc(f32, .fromByteUnits(16384), 4096);
    for (w_buf) |*v| v.* = 3.0;
    const w_payload = try std.heap.c_allocator.create(WeightPayload);
    w_payload.* = .{ .data = w_buf, .dtor_count = &weight_dtor_count };

    const sh = [_]c_int{64};
    var w_arr = m.mlx_array_new_data_managed_payload(
        @ptrCast(w_buf.ptr),
        &sh,
        1,
        .float32,
        @ptrCast(w_payload),
        WeightPayload.dtor,
    );
    try std.testing.expect(w_arr.ctx != null);

    var x_data: [64]f32 = undefined;
    for (&x_data, 0..) |*v, i| v.* = @floatFromInt(i + 1);
    const x_arr = m.mlx_array_new_data(@ptrCast(&x_data), &sh, 1, .float32);
    defer _ = m.mlx_array_free(x_arr);

    var ng = m.NativeGraph.init(std.testing.allocator);
    try ng.beginCapture(1024 * 1024, 64 * 1024);
    const dyn_x = try ng.bindDynamic(x_arr);
    defer _ = m.mlx_array_free(dyn_x);
    var cap_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(cap_out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&cap_out, dyn_x, w_arr, gs));
    try ng.finalizeCapture(&.{cap_out});

    // Drop the caller's weight reference BEFORE replay: weight MUST remain alive inside `GraphResources`!
    _ = m.mlx_array_free(w_arr);
    w_arr = .{ .ctx = null };
    try std.testing.expectEqual(@as(u32, 0), weight_dtor_count.load(.acquire));

    // Replay asynchronously, then IMMEDIATELY deinit `ng` without waiting on the GPU!
    var out_arrs = [_]m.mlx_array{m.mlx_array_new()};
    defer _ = m.mlx_array_free(out_arrs[0]);
    _ = try ng.replayIntoOpenStreamAndFlush(&.{x_arr}, &out_arrs);
    ng.deinit();

    // Synchronize stream and verify output bit-for-bit AND that weight dtor fired via handler.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const got = m.mlx_array_data_float32(out_arrs[0]).?;
    for (0..64) |i| {
        try std.testing.expectEqual(@as(f32, @floatFromInt(i + 1)) + 3.0, got[i]);
    }
    try std.testing.expectEqual(@as(u32, 1), weight_dtor_count.load(.acquire));

    // 2. Non-blocking free of in-flight Buffer + Arena while Metal CB is gated on a shared event.
    var ctx = try qs.Context.initBackend(std.testing.allocator, .metal);
    defer ctx.deinit();
    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void hold_copy_k(const device uint* src [[buffer(0)]], device uint* dst [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
        \\    if (tid < 64u) dst[tid] = src[tid] + 10u;
        \\}
    ;
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, msl, "hold_copy_k", .precise);
    var gate_ev = try ctx.dev.createSharedEvent();
    defer gate_ev.deinit();

    var src_arena = try ctx.createArena(64 * 1024);
    const src_t = try src_arena.allocTensor(&.{64}, .uint32);
    const src_u32: [*]u32 = @ptrCast(@alignCast(src_t.hostPtr().?));
    for (0..64) |i| src_u32[i] = @intCast(i * 3);

    var dst_buf = try ctx.allocBuffer(4096);
    defer dst_buf.deinit();
    const dst_t = try dst_buf.asTensor(&.{64}, .uint32);
    const dst_u32: [*]u32 = @ptrCast(@alignCast(dst_t.hostPtr().?));
    @memset(dst_u32[0..64], 0);

    const tt = qs.op_contract.mintTestTicket();
    var cb = try ctx.beginCommandBuffer(false);
    try cb.waitSharedEvent(gate_ev, 1);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(tt, pso);
    try enc.setTensorReadOnly(src_t, 0);
    try enc.setTensor(dst_t, 1);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 64, 1, 1 });
    enc.end();
    try cb.commitAsync();

    // Free `src_arena` while the Metal CB is still blocked on `gate_ev`: must NOT block or UAF!
    src_arena.deinit();
    gate_ev.signalCpu(1);
    _ = try cb.wait();
    ctx.waitForInflightHandlers();
    for (0..64) |i| {
        try std.testing.expectEqual(@as(u32, @intCast(i * 3 + 10)), dst_u32[i]);
    }
}

test "gpu: residency #528 host write gate mlx_array_data_raw and Arena reset" {
    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    const sh = [_]c_int{64};

    var x_vals: [64]f32 = undefined;
    for (&x_vals, 0..) |*v, i| v.* = @floatFromInt(i);
    const x = m.mlx_array_new_data(@ptrCast(&x_vals), &sh, 1, .float32);
    defer _ = m.mlx_array_free(x);
    const one = m.mlx_array_new_float(1.0);
    defer _ = m.mlx_array_free(one);

    // Inside an open NativeDirectSession reading `x`, `x` has `open_holds > 0`:
    // - mutable `mlx_array_data_raw(x)` MUST refuse (return null) to prevent WAR / self-deadlock;
    // - read-only `mlx_array_data_float32(x)` MUST still succeed;
    // - `arena.reset()` MUST return `Error.Busy`.
    const ctx = try m.getContext();
    var sess_arena = try ctx.createArena(256 * 1024);
    defer sess_arena.deinit();

    var ds = m.NativeDirectSession.init();
    try ds.begin(&sess_arena);
    var y = m.mlx_array_new();
    defer _ = m.mlx_array_free(y);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&y, x, one, gs));

    try std.testing.expect(m.mlx_array_data_raw(x) == null);
    try std.testing.expect(m.mlx_array_data_float32(x) != null);
    try std.testing.expectError(qs.Error.Busy, sess_arena.reset());

    _ = try ds.commitAsync();

    // After commitAsync: `mlx_array_data_raw(x)` and `sess_arena.reset()` wait for the
    // committed GPU CB's handler to drop holds and then succeed cleanly!
    const raw_mut = m.mlx_array_data_raw(x);
    try std.testing.expect(raw_mut != null);
    try sess_arena.reset();
    try std.testing.expectEqual(@as(usize, 0), sess_arena.used());
}

test "gpu: residency #528 Metal handler runs on queue-released CB with residency eviction and verify_graph catches unheld setBuffer" {
    const builtin = @import("builtin");
    var dev = try qs.Device.initBackend(.metal);
    defer dev.deinit();

    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void probe_write_k(device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
        \\    if (tid == 0u) out[0] = 0x5280BEEFu;
        \\}
    ;
    var pipes = qs.PipelineCache.init(std.testing.allocator);
    defer pipes.deinit();
    const pso = try pipes.getOrCompile(dev, msl, "probe_write_k", .precise);

    const tt = qs.op_contract.mintTestTicket();
    // 1. Debug verify_graph: raw unheld setBuffer is refused at commit on Metal.
    if (comptime builtin.mode == .debug) {
        var q_v = try dev.createStream();
        defer q_v.deinit();
        var tmp = try qs.Buffer.allocWithHoldContext(dev, 4096, qs.lifecycle.hold.fallbackContext());
        defer tmp.deinit();
        var cb_v = try qs.CommandBuffer.begin(q_v, false);
        defer cb_v.release();
        var enc_v = try cb_v.beginCompute();
        try enc_v.bindPipeline(tt, pso);
        try enc_v.setBuffer(tmp.raw, 0, 0);
        try enc_v.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        enc_v.end();
        try std.testing.expectError(qs.Error.UnsupportedOperation, cb_v.commitAsync());
    }

    // 2. Box probe: queue released while CB is in flight still delivers Metal completed handler,
    //    which safely evicts residency and releases the MTLBuffer inside Metal's handler thread.
    const ProbeHold = struct {
        hold: qs.Hold,
        buf: qs.Buffer,
        q_res: qs.Stream,
        ran: *std.atomic.Value(bool),

        fn onDrop(h: *qs.Hold) void {
            const self: *@This() = @fieldParentPtr("hold", h);
            _ = self.buf.evict();
            self.q_res.commitResidency();
            self.buf.deinit();
            self.ran.store(true, .release);
            std.heap.c_allocator.destroy(self);
        }
    };

    // Primary queue holds the residency set alive until after handler drain; CB queue
    // is released BEFORE the CB finishes.
    var q_primary = try dev.createStream();
    defer q_primary.deinit();
    const hc_primary = try qs.HoldContext.createForQueue(q_primary.raw, q_primary.vt.residencyAdd, q_primary.vt.residencyRemove, q_primary.vt.residencyCommit, try dev.ledger());
    defer hc_primary.destroy();
    var q_cb = try dev.createStream();

    const hc = try qs.HoldContext.createForQueue(q_cb.raw, q_cb.vt.residencyAdd, q_cb.vt.residencyRemove, q_cb.vt.residencyCommit, try dev.ledger());
    defer hc.destroy();

    var buf = try qs.Buffer.allocWithHoldContext(dev, 4096, hc_primary);
    _ = buf.wire();

    var handler_ran: std.atomic.Value(bool) = .init(false);
    const ph = try std.heap.c_allocator.create(ProbeHold);
    ph.* = .{
        .hold = qs.Hold.init(ProbeHold.onDrop, hc),
        .buf = buf,
        .q_res = q_primary,
        .ran = &handler_ran,
    };

    var cb = try qs.CommandBuffer.beginWithHoldContext(q_cb, false, hc);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(tt, pso);
    try enc.setBufferHeld(buf.raw, &ph.hold, 0, 0);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
    enc.end();
    try cb.commitAsync();

    // Drop CPU ref on `ph`, release CB handle, close `hc`'s owner gate (S1/T01 order), AND release
    // `q_cb` while CB is in flight!
    ph.hold.release();
    cb.release();
    hc.closeOwner();
    q_cb.deinit();

    // `hc.waitForInflightHandlers()` waits until Metal delivers the completed handler and drops `ph`.
    hc.waitForInflightHandlers();
    try std.testing.expect(handler_ran.load(.acquire));
}

// ══════════════════════════════════════════════════════════════════════════════
// Residency rev 3.0 (Option v) live Metal GPU tests: T0, T1b, T2/Rule 2, T5, T13, T1
// ══════════════════════════════════════════════════════════════════════════════

test "gpu: residency rev3.0 T0 (V10): MemPool Metal slabs are hazard-tracked and not heap-allocated" {
    const builtin = @import("builtin");
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;

    var ctx = try qs.Context.initBackend(std.testing.allocator, .metal);
    defer ctx.deinit();

    var pool = try qs.pool.MemPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer pool.deinit();

    const pb = try pool.acquireForGpu(16 * 1024);
    defer pool.release(pb);

    const info = qs.backend.metal.bufferTrackingInfoForTest(pb.buf.raw) orelse return error.MissingTrackingProbe;
    try std.testing.expect(!info.is_untracked);
    try std.testing.expect(!info.has_heap);
}

test "gpu: residency rev3.0 T1b (B1) and T2/Rule 2 (G015): mlx_empty stays idle, timeline reuses immediately at CPU 0, foreign CB blocks reuse" {
    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    // Use a distinctive 64 KiB shape (`16384 * f32`) so no unrelated bucket collides.
    const sh = [_]c_int{16384};

    var a_vals: [16384]f32 = undefined;
    var b_vals: [16384]f32 = undefined;
    for (&a_vals, &b_vals, 0..) |*av, *bv, i| {
        av.* = @floatFromInt(i % 97);
        bv.* = 3.0;
    }
    const a = m.mlx_array_new_data(@ptrCast(&a_vals), &sh, 1, .float32);
    defer _ = m.mlx_array_free(a);
    const b = m.mlx_array_new_data(@ptrCast(&b_vals), &sh, 1, .float32);
    defer _ = m.mlx_array_free(b);

    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    m.clearPoolCacheForTest();

    // 1. T1b (B1): timeline CB `e` produces `x` and reads `x` -> `mlx_array_free(x)` returns slab X to MemPool
    //    while `e` is still open. `mlx_empty` MUST return a DIFFERENT slab (`!= X`) so a foreign CB writing it
    //    cannot corrupt `e`!
    {
        var x = m.mlx_array_new();
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);

        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&x, a, b, gs));
        const x_raw = m.arrayTensorForTest(x).?.mtlBuf().?;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&y, x, b, gs));
        // Drop CPU ref on `x` while stream 0's timeline CB `e` still holds `x`'s slab!
        _ = m.mlx_array_free(x);

        var emp = m.mlx_array_new();
        defer _ = m.mlx_array_free(emp);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_empty(&emp, &sh, 1, .float32, gs));
        const emp_raw = m.arrayTensorForTest(emp).?.mtlBuf().?;
        try std.testing.expect(emp_raw != x_raw);

        // Overwrite `emp` from a foreign Context CB and commit BEFORE `e` flushes: `y` MUST remain uncorrupted!
        var ctx_f = try qs.Context.initBackend(std.testing.allocator, .metal);
        defer ctx_f.deinit();
        const emp_t = m.arrayTensorForTest(emp).?;
        var cb_f = try ctx_f.beginCommandBuffer(false);
        {
            var enc_f = try cb_f.beginCompute();
            try qs.ops.fillAny(ctx_f.dev, &ctx_f.pipelines, &enc_f, emp_t, -999.0);
            enc_f.end();
        }
        _ = try cb_f.commitAndWait();
        cb_f.release();

        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const yp = m.mlx_array_data_float32(y).?;
        try std.testing.expectApproxEqAbs(@as(f32, 6.0), yp[0], 1e-4);
        try std.testing.expectApproxEqAbs(@as(f32, 16.0), yp[10], 1e-4);
    }

    // 1b. T1b (B1) in-flight CB variant (open CB avoid list is EMPTY because CB `e` is already
    //     committed in flight on GPU): `mlx_empty` MUST STILL return a DIFFERENT slab (`!= X`),
    //     killing Mutant M2b where `allocFreshPooledBox` uses `.timeline`!
    {
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        m.clearPoolCacheForTest();

        const in_names = m.mlx_vector_string_new_data(&.{"x"}, 1);
        defer _ = m.mlx_vector_string_free(in_names);
        const out_names = m.mlx_vector_string_new_data(&.{"y"}, 1);
        defer _ = m.mlx_vector_string_free(out_names);
        const slow_k = m.mlx_fast_metal_kernel_new(
            "rev3_t1b_slow_read",
            in_names,
            out_names,
            \\uint i = thread_position_in_grid.x;
            \\if (i < 16384u) {
            \\    float acc = x[i];
            \\    for (uint r = 0u; r < 2048u; ++r) { acc = acc * 1.0000001f + 0.0f; }
            \\    y[i] = x[i] + (acc - acc);
            \\}
        ,
            "",
            true,
            false,
        );
        defer _ = m.mlx_fast_metal_kernel_free(slow_k);
        const cfg = m.mlx_fast_metal_kernel_config_new();
        defer _ = m.mlx_fast_metal_kernel_config_free(cfg);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sh, 1, .float32));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(cfg, 16384, 1, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));

        var x = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&x, a, b, gs));
        const x_raw = m.arrayTensorForTest(x).?.mtlBuf().?;
        const x_hold = m.arrayTensorForTest(x).?.owner.?;

        var in_v = m.mlx_vector_array_new_value(x);
        defer if (in_v.ctx != null) {
            _ = m.mlx_vector_array_free(in_v);
        };
        var outs_y = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(outs_y);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&outs_y, slow_k, in_v, cfg, gs));
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&y, outs_y, 0));

        // Commit CB `e` asynchronously so `avoid_dirty`/`avoid_reads` are EMPTY while `e` runs on GPU.
        const ev = m.mlx_vector_array_new_value(y);
        defer _ = m.mlx_vector_array_free(ev);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_async_eval(ev));

        // Release all CPU refs on `x` while CB `e` is in flight on GPU.
        _ = m.mlx_vector_array_free(in_v);
        in_v.ctx = null;
        _ = m.mlx_array_free(x);

        // If `e` is still in flight on GPU (`gpuCount() > 0`), `mlx_empty` MUST NOT return `x_raw`!
        const still_inflight = (x_hold.gpuCount() > 0);
        var emp = m.mlx_array_new();
        defer _ = m.mlx_array_free(emp);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_empty(&emp, &sh, 1, .float32, gs));
        const emp_raw = m.arrayTensorForTest(emp).?.mtlBuf().?;
        try std.testing.expect(still_inflight);
        try std.testing.expect(emp_raw != x_raw);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    }

    // 2. Rule 2 (`tensor.owner = pb.buf.ownerHold()`): CPU-free returns `.pooled_buf` immediately while
    //    an open/in-flight timeline CB still binds it, so the next timeline op reuses X FIFO (kills Mutant #8!).
    {
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        m.clearPoolCacheForTest();

        var x = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&x, a, b, gs));
        const x_raw = m.arrayTensorForTest(x).?.mtlBuf().?;
        const x_hold = m.arrayTensorForTest(x).?.owner.?;
        // Flush `x`'s CB asynchronously (stays in flight briefly, or at least held before free)
        // and ALSO bind `x` into a fresh open timeline CB so `open_holds >= 1` when `mlx_array_free(x)` runs!
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&y, x, b, gs));
        try std.testing.expect(x_hold.openCount() >= 1 or x_hold.gpuCount() >= 1);
        // Drop CPU ref on `x` while timeline CB still holds `x_hold` -> X returns to MemPool immediately!
        _ = m.mlx_array_free(x);
        // Flush CB 1 asynchronously so `x_raw` is no longer in the open CB's avoid list, while still in flight
        // or completed on timeline; next timeline op (`mlx_add`) MUST pop X from the empty bucket (reusing `x_raw`)!
        const v = m.mlx_vector_array_new_value(y);
        defer _ = m.mlx_vector_array_free(v);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_async_eval(v));

        var z = m.mlx_array_new();
        defer _ = m.mlx_array_free(z);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&z, a, b, gs));
        const z_raw = m.arrayTensorForTest(z).?.mtlBuf().?;
        try std.testing.expectEqual(x_raw, z_raw);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    }

    // 3. T2 (G015 live Metal): foreign Context CB binds X and stays open; CPU frees X ->
    //    timeline `mlx_add` MUST NOT reuse X until the foreign CB completes!
    {
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        m.clearPoolCacheForTest();

        var x = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&x, a, b, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const x_t = m.arrayTensorForTest(x).?;
        const x_raw = x_t.mtlBuf().?;

        var ctx_f = try qs.Context.initBackend(std.testing.allocator, .metal);
        defer ctx_f.deinit();
        var cb_f = try ctx_f.beginCommandBuffer(false);
        var enc_f = try cb_f.beginCompute();
        try enc_f.setTensorReadOnly(x_t, 0);

        // Drop CPU ref on `x` while foreign CB holds `x_t.owner` (`foreign_holds == 1`)!
        _ = m.mlx_array_free(x);
        try std.testing.expectEqual(@as(u32, 1), x_t.owner.?.foreignCount());

        var z = m.mlx_array_new();
        defer _ = m.mlx_array_free(z);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&z, a, b, gs));
        const z_raw = m.arrayTensorForTest(z).?.mtlBuf().?;
        try std.testing.expect(z_raw != x_raw);

        enc_f.end();
        cb_f.release();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    }
}

test "gpu: residency rev3.0 T5 (G020, G021, G023): managed_payload dtor and tiny_const stay pinned until timeline CB completes" {
    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    const sh = [_]c_int{256};

    const DtorProbe = struct {
        var g_freed: std.atomic.Value(bool) = .init(false);
        fn dtor(ptr: ?*anyopaque) callconv(.c) void {
            g_freed.store(true, .release);
            if (ptr) |p| {
                const slice: [*]f32 = @ptrCast(@alignCast(p));
                std.heap.c_allocator.free(slice[0..256]);
            }
        }
    };
    DtorProbe.g_freed.store(false, .release);

    const backing = try std.heap.c_allocator.alloc(f32, 256);
    for (backing, 0..) |*v, i| v.* = @floatFromInt(i);
    const managed_arr = m.mlx_array_new_data_managed(@ptrCast(backing.ptr), &sh, 1, .float32, DtorProbe.dtor);
    try std.testing.expect(managed_arr.ctx != null);

    // Also create a `tiny_const` scalar (uses `TinyConstRing`, must stay pinned until CB completes).
    const scalar_arr = m.mlx_array_new_float(2.5);
    try std.testing.expect(scalar_arr.ctx != null);
    const scalar_slot = m.tinyConstSlotIdxForTest(scalar_arr) orelse return error.MissingTinyConstSlot;
    try std.testing.expect(m.isTinyConstSlotInUseForTest(scalar_slot));

    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));

    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&out, managed_arr, scalar_arr, gs));

    // Free BOTH CPU arrays while the timeline CB is still open (unflushed)!
    _ = m.mlx_array_free(managed_arr);
    _ = m.mlx_array_free(scalar_arr);

    // Neither `managed_payload` destructor nor `tiny_const` slot may be released while CB is open!
    try std.testing.expect(!DtorProbe.g_freed.load(.acquire));
    try std.testing.expect(m.isTinyConstSlotInUseForTest(scalar_slot));

    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    try std.testing.expect(DtorProbe.g_freed.load(.acquire));
    try std.testing.expect(!m.isTinyConstSlotInUseForTest(scalar_slot));
    const p = m.mlx_array_data_float32(out).?;
    try std.testing.expectApproxEqAbs(@as(f32, 12.5), p[10], 1e-4);
}

test "gpu: residency rev3.0 T13 (#668): failed NativeGraph.finalizeCapture evicts exec_arena from Metal residency set" {
    try requireResidencySets("residency rev3.0 T13 (#668)");

    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    const sh = [_]c_int{256};

    var a_vals: [256]f32 = undefined;
    var b_vals: [256]f32 = undefined;
    for (&a_vals, &b_vals, 0..) |*av, *bv, i| {
        av.* = @floatFromInt(i);
        bv.* = 1.0;
    }
    const a = m.mlx_array_new_data(@ptrCast(&a_vals), &sh, 1, .float32);
    defer _ = m.mlx_array_free(a);
    const b = m.mlx_array_new_data(@ptrCast(&b_vals), &sh, 1, .float32);
    defer _ = m.mlx_array_free(b);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));

    const q_stream = m.runtimeQueueForTest() orelse return error.MissingRuntimeQueue;
    const q_raw = q_stream.raw;

    // 1. Direct membership probe sanity check (`residencyContainsForTest`): add -> true, evict -> false.
    {
        var dev = try qs.Device.initBackend(.metal);
        defer dev.deinit();
        const hc_probe = try qs.HoldContext.createForQueue(q_stream.raw, q_stream.vt.residencyAdd, q_stream.vt.residencyRemove, q_stream.vt.residencyCommit, try dev.ledger());
        defer hc_probe.destroy();
        var buf = try qs.Buffer.allocWithHoldContext(dev, 4096, hc_probe);
        defer buf.deinit();
        try std.testing.expect(buf.wire());
        q_stream.commitResidency();
        const contains_after_add = qs.backend.metal.residencyContainsForTest(q_raw, buf.raw) orelse return error.MissingResidencyProbe;
        try std.testing.expect(contains_after_add);
        try std.testing.expect(buf.evict().safe_to_purge);
        q_stream.commitResidency();
        const contains_after_evict = qs.backend.metal.residencyContainsForTest(q_raw, buf.raw) orelse return error.MissingResidencyProbe;
        try std.testing.expect(!contains_after_evict);
    }

    // 2. Capture a 2-op chain (`tmp = a + b; out = tmp + b`) so `compacted_hw > 0` (exec_arena allocated
    //    and registered resident) AND `cs.retained` is non-empty (`b` is retained). Inject OOM via
    //    `FailingAllocator` on the exact allocation right AFTER `exec_arena` is created & made resident!
    var triggered_oom_after_exec_arena = false;
    var fail_idx: usize = 0;
    while (fail_idx < 64) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = std.math.maxInt(usize) });
        var ng = m.NativeGraph.init(fa.allocator());
        var ng_deinited = false;
        defer if (!ng_deinited) ng.deinit();

        try ng.beginCapture(1024 * 1024, 64 * 1024);
        const dyn_a = try ng.bindDynamic(a);
        defer _ = m.mlx_array_free(dyn_a);
        var tmp = m.mlx_array_new();
        defer _ = m.mlx_array_free(tmp);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&tmp, dyn_a, b, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&out, tmp, b, gs));

        // Arm `FailingAllocator` to fail on `fail_idx`-th allocation inside `finalizeCapture`.
        fa.fail_index = fa.alloc_index + fail_idx;
        const fin_res = ng.finalizeCapture(&.{out});
        fa.fail_index = std.math.maxInt(usize);

        if (fin_res) |_| {
            // Reached clean success; verify `exec_arena` IS resident while finalized and leaves
            // the residency set on `ng.deinit()`.
            if (ng.last_exec_arena_raw_for_test) |exec_raw| {
                const resident_while_live = qs.backend.metal.residencyContainsForTest(q_raw, exec_raw) orelse return error.MissingResidencyProbe;
                try std.testing.expect(resident_while_live);
                ng.deinit();
                ng_deinited = true;
                const resident_after_deinit = qs.backend.metal.residencyContainsForTest(q_raw, exec_raw) orelse return error.MissingResidencyProbe;
                try std.testing.expect(!resident_after_deinit);
            }
            break;
        } else |err| {
            try std.testing.expectEqual(qs.Error.OutOfMemory, err);
            if (ng.last_exec_arena_raw_for_test) |exec_raw| {
                triggered_oom_after_exec_arena = true;
                // Critical (#668): `exec_arena` MUST be evicted from `MTLResidencySet` on failure!
                const still_resident = qs.backend.metal.residencyContainsForTest(q_raw, exec_raw) orelse return error.MissingResidencyProbe;
                try std.testing.expect(!still_resident);
            }
        }
    }
    try std.testing.expect(triggered_oom_after_exec_arena);
}

test "gpu: residency rev3.0 T1 (G035 characterization probe): 1000 rounds of FIFO timeline slab reuse across async CBs" {
    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    const N: c_int = 4096;
    const sh = [_]c_int{N};

    const in_names_write = m.mlx_vector_string_new_data(&.{"seed"}, 1);
    defer _ = m.mlx_vector_string_free(in_names_write);
    const out_names_write = m.mlx_vector_string_new_data(&.{"x"}, 1);
    defer _ = m.mlx_vector_string_free(out_names_write);
    // Slow writer kernel so CB 1 stays busy on GPU while CPU frees X and submits CB 2 reusing X!
    const write_k = m.mlx_fast_metal_kernel_new(
        "rev3_t1_slow_write",
        in_names_write,
        out_names_write,
        \\uint i = thread_position_in_grid.x;
        \\if (i < 4096u) {
        \\    uint v = seed[0] ^ (i * 2654435761u);
        \\    for (uint r = 0u; r < 64u; ++r) { v = v * 1664525u + 1013904223u; }
        \\    x[i] = seed[0] + i;
        \\}
    ,
        "",
        true,
        false,
    );
    defer _ = m.mlx_fast_metal_kernel_free(write_k);

    const in_names_copy = m.mlx_vector_string_new_data(&.{"x"}, 1);
    defer _ = m.mlx_vector_string_free(in_names_copy);
    const out_names_copy = m.mlx_vector_string_new_data(&.{"y"}, 1);
    defer _ = m.mlx_vector_string_free(out_names_copy);
    const copy_k = m.mlx_fast_metal_kernel_new(
        "rev3_t1_copy",
        in_names_copy,
        out_names_copy,
        \\uint i = thread_position_in_grid.x;
        \\if (i < 4096u) {
        \\    uint v = x[i];
        \\    for (uint r = 0u; r < 64u; ++r) { v = v * 1664525u + 1013904223u; }
        \\    y[i] = x[i];
        \\}
    ,
        "",
        true,
        false,
    );
    defer _ = m.mlx_fast_metal_kernel_free(copy_k);

    const cfg = m.mlx_fast_metal_kernel_config_new();
    defer _ = m.mlx_fast_metal_kernel_config_free(cfg);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sh, 1, .uint32));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(cfg, @intCast(N), 1, 1));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));

    const sh1 = [_]c_int{1};
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    m.clearPoolCacheForTest();

    var reuse_hits: usize = 0;
    const ROUNDS: usize = 1000;
    for (0..ROUNDS) |round| {
        const pat_a: u32 = @intCast(0x1000_0000 + round * 13);
        const pat_b: u32 = @intCast(0x9000_0000 + round * 29);

        const seed_a = m.mlx_array_new_data(@ptrCast(&pat_a), &sh1, 1, .uint32);
        defer _ = m.mlx_array_free(seed_a);
        const seed_b = m.mlx_array_new_data(@ptrCast(&pat_b), &sh1, 1, .uint32);
        defer _ = m.mlx_array_free(seed_b);

        // CB 1: write pattern A into X, copy X into Y, then flush CB 1 async (still running on GPU!).
        const in_a = m.mlx_vector_array_new_value(seed_a);
        defer _ = m.mlx_vector_array_free(in_a);
        var outs_x = m.mlx_vector_array_new();
        defer if (outs_x.ctx != null) {
            _ = m.mlx_vector_array_free(outs_x);
        };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&outs_x, write_k, in_a, cfg, gs));
        var x = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&x, outs_x, 0));
        const x_raw = m.arrayTensorForTest(x).?.mtlBuf().?;

        var in_x = m.mlx_vector_array_new_value(x);
        defer if (in_x.ctx != null) {
            _ = m.mlx_vector_array_free(in_x);
        };
        var outs_y = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(outs_y);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&outs_y, copy_k, in_x, cfg, gs));
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&y, outs_y, 0));

        // Flush CB 1 asynchronously (ZERO host wait).
        const eval_vec = m.mlx_vector_array_new_value(y);
        defer _ = m.mlx_vector_array_free(eval_vec);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_async_eval(eval_vec));

        // Free X immediately on CPU while CB 1 is in flight on GPU!
        // Note: `outs_x` and `in_x` also hold refs on `x`, so free them before releasing `x`!
        _ = m.mlx_vector_array_free(in_x);
        in_x.ctx = null;
        _ = m.mlx_vector_array_free(outs_x);
        outs_x.ctx = null;
        _ = m.mlx_array_free(x);

        // CB 2: eager timeline op allocates X's class FIFO and overwrites it with pattern B!
        const in_b = m.mlx_vector_array_new_value(seed_b);
        defer _ = m.mlx_vector_array_free(in_b);
        var outs_x2 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(outs_x2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&outs_x2, write_k, in_b, cfg, gs));
        var x2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(x2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&x2, outs_x2, 0));
        if (m.arrayTensorForTest(x2).?.mtlBuf().? == x_raw) {
            reuse_hits += 1;
        }

        // Synchronize and assert Y equals pattern A (NOT overwritten by CB 2's pattern B!).
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const yp = m.mlx_array_data_uint32(y).?;
        try std.testing.expectEqual(pat_a, yp[0]);
        try std.testing.expectEqual(pat_a + 1024, yp[1024]);
        try std.testing.expectEqual(pat_a + 4095, yp[4095]);
    }
    // Verify FIFO slab reuse actually exercised the cross-CB hazard path!
    try std.testing.expect(reuse_hits >= ROUNDS / 2);
}

// ══════════════════════════════════════════════════════════════════════════════
// Teardown Design r3 live Metal GPU tests: G1 through G5 (run with MallocScribble=1)
// ══════════════════════════════════════════════════════════════════════════════

test "gpu: teardown r3 G1 (P07): tiny-const array in foreign CB and CPU free survive mlx.shutdown" {
    const m = quickmlx.mlx;
    const tt = qs.op_contract.mintTestTicket();
    defer m.shutdown();

    const copy_src =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void copy_f32_g1(
        \\    const device float* inp [[buffer(0)]],
        \\    device float* out [[buffer(1)]],
        \\    uint gid [[thread_position_in_grid]])
        \\{
        \\    if (gid == 0) out[0] = inp[0];
        \\}
    ;

    // Variant 1: tiny-const array bound in a foreign standalone Context CB, CPU freed,
    // `mlx.shutdown()` destroys and poisons Runtime + closes ConstRing, THEN foreign CB runs!
    {
        const a = m.mlx_array_new_float(42.5);
        try std.testing.expect(m.tinyConstSlotIdxForTest(a) != null);
        const a_tensor = m.arrayTensorForTest(a) orelse return error.TestUnexpectedResult;

        var ctx_b = try qs.Context.initBackend(std.testing.allocator, .metal);
        defer ctx_b.deinit();
        var pso = try ctx_b.dev.compileKernel(.msl, copy_src, "copy_f32_g1", .fast);
        defer pso.deinit();
        var out_buf = try ctx_b.allocBuffer(16);
        defer out_buf.deinit();
        out_buf.sliceAs(f32, 4).?[0] = -1.0;

        var cb_b = try ctx_b.beginCommandBuffer(false);
        {
            var enc = try cb_b.beginCompute();
            try enc.bindPipeline(tt, pso);
            try enc.setTensor(a_tensor, 0);
            try enc.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 1);
            try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
            enc.end();
        }

        // Drop CPU ref on `a` (foreign CB holds the last ref!) and shut down the mlx Runtime.
        _ = m.mlx_array_free(a);
        m.shutdown();

        // Now execute the foreign CB on Metal and drain its handler.
        _ = try cb_b.commitAndWait();
        ctx_b.waitForInflightHandlers();
        try std.testing.expectApproxEqAbs(@as(f32, 42.5), out_buf.sliceAs(f32, 4).?[0], 1e-5);
    }

    // Variant 2: CPU free of a tiny-const array AFTER `mlx.shutdown()`.
    {
        const a2 = m.mlx_array_new_float(7.25);
        try std.testing.expect(m.tinyConstSlotIdxForTest(a2) != null);
        m.shutdown();
        _ = m.mlx_array_free(a2);
    }
}

test "gpu: teardown r3 G2 (P17): ConstRing buffer free ordered strictly after foreign unretained CB completion" {
    const m = quickmlx.mlx;
    const tt = qs.op_contract.mintTestTicket();
    defer m.shutdown();

    const Probe = struct {
        var ring_destroyed: std.atomic.Value(bool) = .init(false);
        fn onRingDestroy() void {
            ring_destroyed.store(true, .release);
        }
    };
    Probe.ring_destroyed.store(false, .release);
    m.setTestConstRingDestroyHookForTest(Probe.onRingDestroy);
    defer m.setTestConstRingDestroyHookForTest(null);

    const copy_src =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void copy_f32_g2(
        \\    const device float* inp [[buffer(0)]],
        \\    device float* out [[buffer(1)]],
        \\    uint gid [[thread_position_in_grid]])
        \\{
        \\    if (gid == 0) out[0] = inp[0];
        \\}
    ;

    const a = m.mlx_array_new_float(3.25);
    try std.testing.expect(m.tinyConstSlotIdxForTest(a) != null);
    const a_tensor = m.arrayTensorForTest(a) orelse return error.TestUnexpectedResult;

    var ctx_b = try qs.Context.initBackend(std.testing.allocator, .metal);
    defer ctx_b.deinit();
    var pso = try ctx_b.dev.compileKernel(.msl, copy_src, "copy_f32_g2", .fast);
    defer pso.deinit();
    var out_buf = try ctx_b.allocBuffer(16);
    defer out_buf.deinit();
    out_buf.sliceAs(f32, 4).?[0] = -9.0;

    // Unretained CB (exercises P17: Metal does NOT retain the ring MTLBuffer; only ConstRingCore does!).
    var cb_b = try ctx_b.beginCommandBuffer(true);
    {
        var enc = try cb_b.beginCompute();
        try enc.bindPipeline(tt, pso);
        try enc.setTensor(a_tensor, 0);
        try enc.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 1);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        enc.end();
    }

    // Drop CPU ref on `a` and shut down Runtime: ConstRingCore MUST NOT destroy its buffer yet!
    _ = m.mlx_array_free(a);
    // Reset `ring_destroyed`? Note: `med_ring` had 0 live slots so `med_ring` destroyed during shutdown;
    // keep a live med_ring array too OR count destroys? Better: hold one tier-1 (med) array across
    // shutdown or count `destroy_count`! Let's hold a tier-0 array AND check `a`'s buffer stays valid!
    const med_pin = blk: {
        var buf: [128]f32 = @splat(1.0);
        const sh = [_]c_int{128};
        break :blk m.mlx_array_new_data(&buf, &sh, 1, .float32);
    };
    defer _ = m.mlx_array_free(med_pin);

    Probe.ring_destroyed.store(false, .release);
    m.shutdown();
    // Neither `tiny_ring` (pinned by foreign CB) nor `med_ring` (pinned by `med_pin`) may be freed yet!
    try std.testing.expect(!Probe.ring_destroyed.load(.acquire));

    // Commit and complete foreign unretained CB -> reads valid ring buffer AND triggers `tiny_ring` destroy!
    _ = try cb_b.commitAndWait();
    ctx_b.waitForInflightHandlers();
    try std.testing.expectApproxEqAbs(@as(f32, 3.25), out_buf.sliceAs(f32, 4).?[0], 1e-5);
    try std.testing.expect(Probe.ring_destroyed.load(.acquire));
}

test "gpu: teardown r3 G3 (P08, P11): pooled array, view, and graph-retained pooled array freed after mlx.shutdown" {
    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    const sh = [_]c_int{1024};
    var data_a: [1024]f32 = @splat(1.5);
    var data_b: [1024]f32 = @splat(2.5);

    // Variant 1: pooled array + view (`P08` / `P11`) freed on CPU after `mlx.shutdown()`.
    {
        const a = m.mlx_array_new_data(&data_a, &sh, 1, .float32);
        const b = m.mlx_array_new_data(&data_b, &sh, 1, .float32);
        var p = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&p, a, b, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));

        // Probe residency membership while Runtime is alive.
        if (m.runtimeDeviceForTest()) |r_dev| {
            if (m.runtimeQueueForTest()) |q_stream| {
                if (m.arrayTensorForTest(p)) |pt| {
                    if (pt.mtlBuf()) |raw| {
                        try expectResidencyContains(r_dev.raw, q_stream.raw, raw, true);
                    }
                }
            }
        }

        // Create view `v` of `p`, drop `p`/`a`/`b`, shut down Runtime, then free `v`!
        var v = m.mlx_array_new();
        const vsh = [_]c_int{ 32, 32 };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&v, p, &vsh, 2, gs));
        _ = m.mlx_array_free(p);
        _ = m.mlx_array_free(a);
        _ = m.mlx_array_free(b);

        m.shutdown();
        _ = m.mlx_array_free(v);
    }

    // Variant 2: graph-retained pooled array freed via `NativeGraph.deinit()` after `mlx.shutdown()`.
    {
        const a = m.mlx_array_new_data(&data_a, &sh, 1, .float32);
        defer _ = m.mlx_array_free(a);
        const b = m.mlx_array_new_data(&data_b, &sh, 1, .float32);
        var p2 = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&p2, a, b, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        _ = m.mlx_array_free(b);

        var ng = m.NativeGraph.init(std.testing.allocator);
        try ng.beginCapture(1024 * 1024, 64 * 1024);
        const dyn_a = try ng.bindDynamic(a);
        defer _ = m.mlx_array_free(dyn_a);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&out, dyn_a, p2, gs));
        try ng.finalizeCapture(&.{out});
        _ = m.mlx_array_free(p2); // Graph holds the last ref on pooled `p2`!

        m.shutdown();
        ng.deinit(); // Cascades `GraphResources.dropHold` -> `p2.release()` -> closed MemPool core!
    }
}

test "gpu: teardown r3 G4 (P09, P18): resident managed-payload array survives qs_ext_shutdown, initBackend swap, and cross-Runtime use" {
    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    const DtorProbe = struct {
        var calls: std.atomic.Value(u32) = .init(0);
        fn onDtor(_: ?*anyopaque) callconv(.c) void {
            _ = calls.fetchAdd(1, .acq_rel);
        }
    };
    const sh = [_]c_int{4096};
    const backing = try std.testing.allocator.alignedAlloc(f32, .fromByteUnits(qs.types.APPLE_PAGE_SIZE), 4096);
    defer std.testing.allocator.free(backing);
    @memset(backing, 3.0);

    // Variant 1 (L5): `mlx_array_free` after `qs_ext_shutdown()` (via `shutdownWithGlobalRegistry`).
    {
        DtorProbe.calls.store(0, .release);
        const w1 = m.mlx_array_new_data_managed_payload(backing.ptr, &sh, 1, .float32, null, DtorProbe.onDtor);
        try std.testing.expect(w1.ctx != null);
        m.makeArrayResident(w1);
        m.commitResidency();
        if (m.runtimeDeviceForTest()) |r_dev| {
            if (m.runtimeQueueForTest()) |q_stream| {
                if (m.arrayTensorForTest(w1)) |wt| {
                    try expectResidencyContains(r_dev.raw, q_stream.raw, wt.mtlBuf().?, true);
                }
            }
        }
        try m.shutdownWithGlobalRegistry();
        qs.ext.resetGlobalRegistryForTest();
        _ = m.mlx_array_free(w1);
        try std.testing.expectEqual(@as(u32, 1), DtorProbe.calls.load(.acquire));
    }

    // Variant 2: `mlx_array_free` after `initBackend(.metal)` Runtime swap (destroys & poisons old Runtime).
    {
        DtorProbe.calls.store(0, .release);
        const w2 = m.mlx_array_new_data_managed_payload(backing.ptr, &sh, 1, .float32, null, DtorProbe.onDtor);
        try std.testing.expect(w2.ctx != null);
        m.makeArrayResident(w2);
        m.commitResidency();
        try m.initBackend(.metal);
        _ = m.mlx_array_free(w2);
        try std.testing.expectEqual(@as(u32, 1), DtorProbe.calls.load(.acquire));
    }

    // Variant 3 (P18): managed-payload created on old Runtime (NOT yet resident):
    // (a) after `mlx.shutdown()` (old queue freed & scribbled), `makeArrayResident(w3)` skips
    //     the closed gate without touching the dead queue and leaves `resident == false`;
    // (b) after `initBackend(.metal)` swaps to a new Runtime, using `w3` in a GPU op on the new
    //     Runtime skips adding to the closed old queue, leaves `resident == false`, and computes
    //     the exact output.
    {
        DtorProbe.calls.store(0, .release);
        const w3 = m.mlx_array_new_data_managed_payload(backing.ptr, &sh, 1, .float32, null, DtorProbe.onDtor);
        try std.testing.expect(w3.ctx != null);
        try std.testing.expect(!m.arrayIsResidentForTest(w3));
        m.shutdown();
        m.makeArrayResident(w3);
        try std.testing.expect(!m.arrayIsResidentForTest(w3));

        try m.initBackend(.metal);

        const ones = m.mlx_array_new_float(1.0);
        defer _ = m.mlx_array_free(ones);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&out, w3, ones, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        try std.testing.expect(!m.arrayIsResidentForTest(w3));
        const op = m.mlx_array_data_float32(out).?;
        try std.testing.expectApproxEqAbs(@as(f32, 4.0), op[0], 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 4.0), op[4095], 1e-5);

        _ = m.mlx_array_free(w3);
        try std.testing.expectEqual(@as(u32, 1), DtorProbe.calls.load(.acquire));
    }
}

test "gpu: teardown r3 G5 (P12, P13): graph capture, abort, finalize, and deinit after mlx.shutdown with residency probe" {
    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    const sh = [_]c_int{256};
    var data_a: [256]f32 = @splat(1.0);
    var data_b: [256]f32 = @splat(2.0);
    const a = m.mlx_array_new_data(&data_a, &sh, 1, .float32);
    defer _ = m.mlx_array_free(a);
    const b = m.mlx_array_new_data(&data_b, &sh, 1, .float32);
    defer _ = m.mlx_array_free(b);

    const dev_raw = (m.runtimeDeviceForTest() orelse return error.TestUnexpectedResult).raw;
    const q_raw = (m.runtimeQueueForTest() orelse return error.TestUnexpectedResult).raw;

    // 1. Live capture + finalize -> `exec_arena` enters residency set, then leaves on `deinit()`.
    {
        var ng = m.NativeGraph.init(std.testing.allocator);
        try ng.beginCapture(1024 * 1024, 64 * 1024);
        const dyn_a = try ng.bindDynamic(a);
        defer _ = m.mlx_array_free(dyn_a);
        var tmp = m.mlx_array_new();
        defer _ = m.mlx_array_free(tmp);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&tmp, dyn_a, b, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&out, tmp, b, gs));
        try ng.finalizeCapture(&.{out});
        const exec_raw = ng.last_exec_arena_raw_for_test orelse return error.TestUnexpectedResult;
        try expectResidencyContains(dev_raw, q_raw, exec_raw, true);
        ng.deinit();
        try expectResidencyContains(dev_raw, q_raw, exec_raw, false);
    }

    // 2. Capture + abort while Runtime is alive -> clean eviction, zero leak.
    {
        var ng = m.NativeGraph.init(std.testing.allocator);
        defer ng.deinit();
        try ng.beginCapture(1024 * 1024, 64 * 1024);
        const dyn_a = try ng.bindDynamic(a);
        defer _ = m.mlx_array_free(dyn_a);
        var tmp = m.mlx_array_new();
        defer _ = m.mlx_array_free(tmp);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&tmp, dyn_a, b, gs));
        ng.abortCapture();
    }

    // 3. Finalized graph deinited AFTER `mlx.shutdown()` (P13 -> SAFE via `withOwner` gate).
    {
        var ng2 = m.NativeGraph.init(std.testing.allocator);
        try ng2.beginCapture(1024 * 1024, 64 * 1024);
        const dyn_a = try ng2.bindDynamic(a);
        defer _ = m.mlx_array_free(dyn_a);
        var tmp = m.mlx_array_new();
        defer _ = m.mlx_array_free(tmp);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&tmp, dyn_a, b, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&out, tmp, b, gs));
        try ng2.finalizeCapture(&.{out});

        // Also start an unfinalized capture `ng3` (record_only session, not `.external`), then shut down!
        var ng3 = m.NativeGraph.init(std.testing.allocator);
        try ng3.beginCapture(512 * 1024, 64 * 1024);

        m.shutdown();
        ng3.deinit(); // Exercises `abortCapture` after shutdown via `withOwner`!
        ng2.deinit(); // Exercises `GraphResources.dropHold` after shutdown via `withOwner`!
    }
}

test "gpu: teardown r3.1: mlx_split(x, 40000) creates 40,000 live views without refcount overflow panic" {
    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    const N: usize = 40_000;
    const data = try std.testing.allocator.alloc(f32, N);
    defer std.testing.allocator.free(data);
    for (data, 0..) |*v, i| v.* = @floatFromInt(i);
    const sh = [_]c_int{@intCast(N)};
    const x = m.mlx_array_new_data(data.ptr, &sh, 1, .float32);
    defer _ = m.mlx_array_free(x);

    var splits = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(splits);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_split(&splits, x, @intCast(N), 0, gs));
    try std.testing.expectEqual(N, m.mlx_vector_array_size(splits));

    // Spot-check first and last view values after sync.
    var first = m.mlx_array_new();
    defer _ = m.mlx_array_free(first);
    var last = m.mlx_array_new();
    defer _ = m.mlx_array_free(last);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&first, splits, 0));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&last, splits, N - 1));
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), m.mlx_array_data_float32(first).?[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(N - 1)), m.mlx_array_data_float32(last).?[0], 1e-5);
}

test "gpu: #875 CbC M03: declared in-place write orders cleanly and undeclared cast escape fails verify mode" {
    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    const N: usize = 16384;
    const zeros = try std.testing.allocator.alloc(u32, N);
    defer std.testing.allocator.free(zeros);
    @memset(zeros, 0);
    const sh = [_]c_int{@intCast(N)};

    const in_names = m.mlx_vector_string_new_data(&.{"x"}, 1);
    defer _ = m.mlx_vector_string_free(in_names);
    const out_names = m.mlx_vector_string_new_data(&.{"y"}, 1);
    defer _ = m.mlx_vector_string_free(out_names);

    const cast_header =
        \\inline void ws_m03_write(device const uint* p, uint i, uint v) {
        \\    ((device uint*)p)[i] = v;
        \\}
    ;

    const cfg = m.mlx_fast_metal_kernel_config_new();
    defer _ = m.mlx_fast_metal_kernel_config_free(cfg);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sh, 1, .uint32));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(cfg, @intCast(N), 1, 1));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));

    // 1. Explicitly declared path (`write_mask = 1 << 0`): plain write `x[i] = ...` (no cast!)
    //    compiles against `device uint*`, reflects slot 0 writable, and synchronizes host read.
    {
        const k_decl = m.mlx_fast_metal_kernel_new(
            "cbc_m03_declared_plain_write",
            in_names,
            out_names,
            \\uint i = thread_position_in_grid.x;
            \\if (i < 16384u) {
            \\    uint acc = i;
            \\    for (uint r = 0u; r < 2048u; ++r) { acc = acc * 1664525u + 1013904223u; }
            \\    x[i] = (0xA5000000u + i) ^ (acc ^ acc);
            \\    y[i] = i;
            \\}
        ,
            "",
            true,
            false,
        );
        defer _ = m.mlx_fast_metal_kernel_free(k_decl);
        try m.setFastMetalKernelWriteMask(k_decl.ctx, 1 << 0);

        const x = m.mlx_array_new_data(zeros.ptr, &sh, 1, .uint32);
        defer _ = m.mlx_array_free(x);
        const in_v = m.mlx_vector_array_new_value(x);
        defer _ = m.mlx_vector_array_free(in_v);
        var outs = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(outs);

        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&outs, k_decl, in_v, cfg, gs));
        // Direct host read of `x` (NO `mlx_eval` / `mlx_synchronize`): must flush & wait on `x`'s write epoch.
        const got = m.mlx_array_data_uint32(x) orelse return error.NullHostData;
        for (0..N) |i| {
            try std.testing.expectEqual(@as(u32, 0xA5000000 +% @as(u32, @intCast(i))), got[i]);
        }
    }

    // 2. Undeclared cast-away write (`write_mask = 0` with header cast):
    //    - Under `-Dverify-readonly-inputs=true`: MUST fail apply (`ImmutableBuffer`).
    //    - Under normal mode: follows MLX read-only input semantics (no implicit write epoch).
    {
        const k_cast = m.mlx_fast_metal_kernel_new(
            "cbc_m03_undeclared_cast_write",
            in_names,
            out_names,
            \\uint i = thread_position_in_grid.x;
            \\if (i < 16384u) {
            \\    ws_m03_write(x, i, 0x5A000000u + i);
            \\    y[i] = i;
            \\}
        ,
            cast_header,
            true,
            false,
        );
        defer _ = m.mlx_fast_metal_kernel_free(k_cast);

        const x = m.mlx_array_new_data(zeros.ptr, &sh, 1, .uint32);
        defer _ = m.mlx_array_free(x);
        const in_v = m.mlx_vector_array_new_value(x);
        defer _ = m.mlx_vector_array_free(in_v);
        var outs = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(outs);

        const rc = m.mlx_fast_metal_kernel_apply(&outs, k_cast, in_v, cfg, gs);
        if (comptime qs.verify_readonly.VERIFY_READONLY_INPUTS) {
            try std.testing.expectEqual(m.MLX_ERR, rc);
        } else {
            try std.testing.expectEqual(@as(c_int, 0), rc);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        }
    }
}

test "gpu: qs_buffer_contents drains ARC autorelease on non-Cocoa worker threads (zero retain leak)" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.info.backend != .metal) return error.SkipZigTest;

    const Worker = struct {
        ctx: *qs.Context,
        after_alloc: usize = 0,
        after_copies: usize = 0,
        has_probe: bool = false,
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            // allocBuffer invokes qs_buffer_contents once; each copyFromHost/copyToHost invokes
            // qs_buffer_contents again. On a bare std.Thread (no enclosing NSAutoreleasePool),
            // missing @autoreleasepool around NS_RETURNS_INNER_POINTER `[b contents]` accumulates
            // one leaked ARC retain per call until thread exit.
            var buf = self.ctx.allocBuffer(4096) catch |e| {
                self.err = e;
                return;
            };
            defer buf.deinit();
            const info0 = qs.backend.metal.bufferTrackingInfoForTest(buf.raw) orelse return;
            self.has_probe = true;
            self.after_alloc = info0.retain_count;
            var payload: [64]u8 = @splat(0x5A);
            var i: usize = 0;
            while (i < 8) : (i += 1) {
                buf.copyFromHost(self.ctx.queue, 0, &payload) catch |e| {
                    self.err = e;
                    return;
                };
                buf.copyToHost(self.ctx.queue, &payload, 0) catch |e| {
                    self.err = e;
                    return;
                };
            }
            const info1 = qs.backend.metal.bufferTrackingInfoForTest(buf.raw) orelse return;
            self.after_copies = info1.retain_count;
        }
    };

    var w: Worker = .{ .ctx = &ctx };
    const th = try std.Thread.spawn(.{}, Worker.run, .{&w});
    th.join();
    if (w.err) |e| return e;
    if (!w.has_probe) return error.SkipZigTest;
    // Sole owner retain count must stay at 1 after allocBuffer and 16 copyH2D/copyD2H calls.
    try std.testing.expectEqual(@as(usize, 1), w.after_alloc);
    try std.testing.expectEqual(@as(usize, 1), w.after_copies);
}

test "gpu: MemPool registers > 768 MiB buffer in MTLResidencySet" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var pool = try qs.MemPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer pool.deinit();

    // Fails on main if the old 768 MiB `RESIDENCY_MAX_BYTES` cap is restored: a 1 GiB pool slab
    // must be registered in the queue's MTLResidencySet immediately on acquire. On paravirtual
    // CI VMs without residency-set support or with max_buffer_bytes < 1 GiB, the > 768 MiB cap
    // itself is not exercised; fall back to a small slab so Lane A runs with zero skips.
    const one_gib: usize = 1024 * 1024 * 1024;
    if (ctx.queue.supportsResidency() and ctx.dev.info.max_buffer_bytes >= one_gib) {
        const pb = try pool.acquire(one_gib);
        defer pool.release(pb);
        ctx.queue.commitResidency();
        try std.testing.expect(pb.buf.isWired());
        try expectResidencyContains(ctx.dev.raw, ctx.queue.raw, pb.buf.raw, true);
    } else {
        const pb = try pool.acquire(64 * 1024);
        defer pool.release(pb);
        try std.testing.expectEqual(ctx.queue.supportsResidency(), pb.buf.isWired());
    }
}

test "gpu: managed_payload residency is lazy on CPU use and registers > 8 GiB on makeArrayResident" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    // Allocate an 8 GiB + 16 KiB page-aligned region (> 8 GiB) whenever the device's
    // max_buffer_length permits it (real Apple Silicon hosts). Note:
    // `mlx_array_new_data_managed_payload` wraps the backing region via `newBufferWithBytesNoCopy`,
    // which faults the pages in (~8 GB RSS while this test runs). On constrained paravirtual CI
    // VMs where max_buffer_length < 8 GiB + 16 KiB, fall back to 16 MiB so Lane A executes with
    // zero skips (the > 8 GiB cap itself is exercised on Apple Silicon hosts where
    // max_buffer_length >= 8 GiB + 16 KiB).
    const row_bytes: usize = 16384;
    const want_bytes: usize = 8 * 1024 * 1024 * 1024 + row_bytes;
    var max_buf_bytes: usize = 0;
    const dev_gpu = m.mlx_device_new_type(.gpu, 0);
    defer _ = m.mlx_device_free(dev_gpu);
    var dev_info = m.mlx_device_info_new();
    if (dev_info.ctx != null) {
        defer _ = m.mlx_device_info_free(dev_info);
        if (m.mlx_device_info_get(&dev_info, dev_gpu) == 0) {
            _ = m.mlx_device_info_get_size(&max_buf_bytes, dev_info, "max_buffer_length");
        }
    }
    const total_bytes: usize = if (max_buf_bytes >= want_bytes)
        want_bytes
    else
        16 * 1024 * 1024;
    const n_rows: usize = total_bytes / row_bytes;
    const backing = try std.heap.page_allocator.alloc(u8, total_bytes);

    const BackingOwner = struct {
        slice: []u8,
        freed: std.atomic.Value(u32) = .init(0),

        fn dtor(ctx: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(ctx orelse return));
            std.heap.page_allocator.free(self.slice);
            _ = self.freed.fetchAdd(1, .acq_rel);
        }
    };
    var owner: BackingOwner = .{ .slice = backing };
    const sh = [_]c_int{ @intCast(n_rows), @intCast(row_bytes) };
    const cpu_table = m.mlx_array_new_data_managed_payload(
        backing.ptr,
        &sh,
        2,
        .uint8,
        &owner,
        BackingOwner.dtor,
    );
    if (cpu_table.ctx == null) {
        std.heap.page_allocator.free(backing);
        return error.TestUnexpectedResult;
    }

    // 1. CPU-only laziness: touching host metadata and running an unrelated GPU op + commit must
    // leave the table unregistered in MTLResidencySet.
    try std.testing.expect(m.mlx_array_data_uint8(cpu_table) != null);
    const a = m.mlx_array_new_float(2.0);
    defer _ = m.mlx_array_free(a);
    const b = m.mlx_array_new_float(3.0);
    defer _ = m.mlx_array_free(b);
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&out, a, b, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    m.commitResidency();

    try std.testing.expect(!m.arrayIsResidentForTest(cpu_table));
    if (m.runtimeDeviceForTest()) |r_dev| {
        if (m.runtimeQueueForTest()) |q_stream| {
            if (m.arrayTensorForTest(cpu_table)) |wt| {
                if (wt.mtlBuf()) |raw| {
                    try expectResidencyContains(r_dev.raw, q_stream.raw, raw, false);
                }
            }
        }
    }

    // 2. Explicit GPU-use residency (fails on main when the old 8 GiB `WEIGHT_RESIDENCY_MAX_BYTES`
    // cap is restored on hosts with max_buffer_length >= 8 GiB + 16 KiB): calling
    // `makeArrayResident` must register the 8 GiB + 16 KiB buffer in MTLResidencySet.
    m.makeArrayResident(cpu_table);
    m.commitResidency();
    if (m.runtimeDeviceForTest()) |r_dev| {
        if (m.runtimeQueueForTest()) |q_stream| {
            if (q_stream.supportsResidency()) {
                try std.testing.expect(m.arrayIsResidentForTest(cpu_table));
                if (m.arrayTensorForTest(cpu_table)) |wt| {
                    if (wt.mtlBuf()) |raw| {
                        try expectResidencyContains(r_dev.raw, q_stream.raw, raw, true);
                    }
                }
            }
        }
    }

    _ = m.mlx_array_free(cpu_table);
    try std.testing.expectEqual(@as(u32, 1), owner.freed.load(.acquire));
}

test "gpu: custom_kernel declared write_in_mask enforces immutable-storage and QUICKSILVER_STRICT_COW guards (#813)" {
    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    {
        var clear_eb: [256]u8 = undefined;
        _ = m.takeError(&clear_eb);
    }
    defer {
        var eb: [256]u8 = undefined;
        _ = m.takeError(&eb);
    }
    defer m.shutdown();
    defer qs.types.setStrictCowForCustomWrites(null);

    // Must exceed `MED_CONST_MAX_BYTES` (4096 B) so `mlx_array_new_data` allocates `.pooled_buf`.
    const N: usize = 2048;
    const sh = [_]c_int{@intCast(N)};
    const out_sh = [_]c_int{1};

    // Custom kernel that mutates input 0 (`dst`) in place with an explicitly declared mask (`0b0001`).
    const in_names = [_][*:0]const u8{"dst"};
    const out_names = [_][*:0]const u8{"dummy"};
    const in_vec_names = m.mlx_vector_string_new_data(&in_names, in_names.len);
    defer _ = m.mlx_vector_string_free(in_vec_names);
    const out_vec_names = m.mlx_vector_string_new_data(&out_names, out_names.len);
    defer _ = m.mlx_vector_string_free(out_vec_names);

    const inplace_k = m.mlx_fast_metal_kernel_new(
        "guard813_inc_dst",
        in_vec_names,
        out_vec_names,
        \\uint i = thread_position_in_grid.x;
        \\if (i < dst_shape[0]) {
        \\    ((device float*)dst)[i] = dst[i] + 1.0f;
        \\}
        \\if (i == 0u) dummy[0] = 0.0f;
    ,
        "",
        true,
        false,
    );
    defer _ = m.mlx_fast_metal_kernel_free(inplace_k);
    try m.setFastMetalKernelWriteMask(inplace_k.ctx, 0b0001);
    try std.testing.expectEqual(@as(u32, 0b0001), try m.getFastMetalKernelWriteMask(inplace_k.ctx));

    const cfg = m.mlx_fast_metal_kernel_config_new();
    defer _ = m.mlx_fast_metal_kernel_config_free(cfg);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(cfg, @intCast(N), 1, 1));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_sh, 1, .float32));

    // 1a. `.managed_payload` weight buffer MUST fail closed with `ImmutableBuffer` on declared write
    //     even with strict COW off.
    const weight_buf = try std.testing.allocator.alignedAlloc(f32, std.mem.Alignment.fromByteUnits(4096), N);
    defer std.testing.allocator.free(weight_buf);
    @memset(weight_buf, 42.0);
    const managed_w = m.mlx_array_new_data_managed_payload(
        weight_buf.ptr,
        &sh,
        1,
        .float32,
        null,
        null,
    );
    defer _ = m.mlx_array_free(managed_w);
    {
        const in_v = m.mlx_vector_array_new_value(managed_w);
        defer _ = m.mlx_vector_array_free(in_v);
        var outs = m.mlx_vector_array_new();
        defer if (outs.ctx != null) {
            _ = m.mlx_vector_array_free(outs);
        };
        try std.testing.expectEqual(m.MLX_ERR, m.mlx_fast_metal_kernel_apply(&outs, inplace_k, in_v, cfg, gs));
        var ebuf: [256]u8 = undefined;
        const emsg = m.takeError(&ebuf) orelse "";
        try std.testing.expect(std.mem.indexOf(u8, emsg, "mlx_fast_metal_kernel_apply") != null);
        try std.testing.expect(std.mem.indexOf(u8, emsg, "ImmutableBuffer") != null);
        try std.testing.expectEqual(@as(f32, 42.0), weight_buf[0]);
    }

    // 1b. Undeclared kernel reading a `.managed_payload` input through a `(device float*)` cast
    //     MUST still dispatch (guards apply strictly to declared write masks per #875).
    {
        const ro_cast_k = m.mlx_fast_metal_kernel_new(
            "guard813_undeclared_ro_cast",
            in_vec_names,
            out_vec_names,
            \\uint i = thread_position_in_grid.x;
            \\if (i == 0u) {
            \\    float v = ((device float*)dst)[0];
            \\    dummy[0] = v;
            \\}
        ,
            "",
            true,
            false,
        );
        defer _ = m.mlx_fast_metal_kernel_free(ro_cast_k);
        const in_v = m.mlx_vector_array_new_value(managed_w);
        defer _ = m.mlx_vector_array_free(in_v);
        var outs = m.mlx_vector_array_new();
        defer if (outs.ctx != null) {
            _ = m.mlx_vector_array_free(outs);
        };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&outs, ro_cast_k, in_v, cfg, gs));
        var out0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&out0, outs, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out0));
        try std.testing.expectApproxEqAbs(@as(f32, 42.0), m.mlx_array_data_float32(out0).?[0], 1e-5);
    }

    // 2. Small eager `.tiny_const` (`<= 4096 B`) is immutable under #875 and MUST fail closed with
    //    `ImmutableBuffer` on a declared write mask.
    {
        const tiny_n: usize = 16;
        const tiny_sh = [_]c_int{@intCast(tiny_n)};
        const tiny_cfg = m.mlx_fast_metal_kernel_config_new();
        defer _ = m.mlx_fast_metal_kernel_config_free(tiny_cfg);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(tiny_cfg, @intCast(tiny_n), 1, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_thread_group(tiny_cfg, @intCast(tiny_n), 1, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(tiny_cfg, &out_sh, 1, .float32));

        const tiny_vals: [tiny_n]f32 = @splat(5.0);
        const tiny_arr = m.mlx_array_new_data(&tiny_vals, &tiny_sh, 1, .float32);
        defer _ = m.mlx_array_free(tiny_arr);
        try std.testing.expect(m.tinyConstSlotIdxForTest(tiny_arr) != null);

        const in_v = m.mlx_vector_array_new_value(tiny_arr);
        defer _ = m.mlx_vector_array_free(in_v);
        var outs = m.mlx_vector_array_new();
        defer if (outs.ctx != null) {
            _ = m.mlx_vector_array_free(outs);
        };
        try std.testing.expectEqual(m.MLX_ERR, m.mlx_fast_metal_kernel_apply(&outs, inplace_k, in_v, tiny_cfg, gs));
        var ebuf: [256]u8 = undefined;
        const emsg = m.takeError(&ebuf) orelse "";
        try std.testing.expect(std.mem.indexOf(u8, emsg, "mlx_fast_metal_kernel_apply") != null);
        try std.testing.expect(std.mem.indexOf(u8, emsg, "ImmutableBuffer") != null);
        try std.testing.expectApproxEqAbs(@as(f32, 5.0), m.mlx_array_data_float32(tiny_arr).?[0], 1e-5);
    }

    // 3. `QUICKSILVER_STRICT_COW`: sole-owner `.pooled_buf` succeeds; aliased `.pooled_buf` and
    //    aliased `.view_of` fail closed with `SharedBufferAlias`.
    const dst_vals = try std.testing.allocator.alloc(f32, N);
    defer std.testing.allocator.free(dst_vals);
    @memset(dst_vals, 10.0);
    const dst = m.mlx_array_new_data(dst_vals.ptr, &sh, 1, .float32);
    defer _ = m.mlx_array_free(dst);

    qs.types.setStrictCowForCustomWrites(true);
    {
        // Sole owner succeeds and increments in place.
        const in_v = m.mlx_vector_array_new_value(dst);
        defer _ = m.mlx_vector_array_free(in_v);
        var outs = m.mlx_vector_array_new();
        defer if (outs.ctx != null) {
            _ = m.mlx_vector_array_free(outs);
        };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&outs, inplace_k, in_v, cfg, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(dst));
        try std.testing.expectApproxEqAbs(@as(f32, 11.0), m.mlx_array_data_float32(dst).?[0], 1e-5);
    }
    {
        // Adding a second CPU owner (`alias`) triggers `SharedBufferAlias`.
        var alias = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_set(&alias, dst));
        defer _ = m.mlx_array_free(alias);

        const in_v = m.mlx_vector_array_new_value(dst);
        defer _ = m.mlx_vector_array_free(in_v);
        var outs = m.mlx_vector_array_new();
        defer if (outs.ctx != null) {
            _ = m.mlx_vector_array_free(outs);
        };
        try std.testing.expectEqual(m.MLX_ERR, m.mlx_fast_metal_kernel_apply(&outs, inplace_k, in_v, cfg, gs));
        var ebuf: [256]u8 = undefined;
        const emsg = m.takeError(&ebuf) orelse "";
        try std.testing.expect(std.mem.indexOf(u8, emsg, "mlx_fast_metal_kernel_apply") != null);
        try std.testing.expect(std.mem.indexOf(u8, emsg, "SharedBufferAlias") != null);
    }
    {
        // `.view_of` child while parent is still alive triggers `SharedBufferAlias`; once parent
        // is freed, the sole-owning view passes validation cleanly.
        const parent = m.mlx_array_new_data(dst_vals.ptr, &sh, 1, .float32);
        var parent_freed = false;
        defer if (!parent_freed) {
            _ = m.mlx_array_free(parent);
        };

        var view = m.mlx_array_new();
        const reshape_sh = [_]c_int{ 1, @intCast(N) };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&view, parent, &reshape_sh, 2, gs));
        defer _ = m.mlx_array_free(view);

        try std.testing.expectError(
            qs.Error.SharedBufferAlias,
            m.validateCustomWriteInputsForTest(&.{view}, 0b0001, false),
        );
        _ = m.mlx_array_free(parent);
        parent_freed = true;
        try m.validateCustomWriteInputsForTest(&.{view}, 0b0001, false);
    }

    // 4. `NativeGraph` replay MUST enforce `ImmutableBuffer` when a dynamic slot captured as a
    //    declared custom-kernel write is bound to `.managed_payload` at replay time.
    {
        var ng = m.NativeGraph.init(std.testing.allocator);
        defer ng.deinit();
        try ng.beginCapture(1024 * 1024, 64 * 1024);
        const dyn_dst = try ng.bindDynamic(dst);
        defer _ = m.mlx_array_free(dyn_dst);
        const in_v = m.mlx_vector_array_new_value(dyn_dst);
        defer _ = m.mlx_vector_array_free(in_v);
        var outs = m.mlx_vector_array_new();
        defer if (outs.ctx != null) {
            _ = m.mlx_vector_array_free(outs);
        };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&outs, inplace_k, in_v, cfg, gs));
        var dummy_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(dummy_out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&dummy_out, outs, 0));
        try ng.finalizeCapture(&.{dummy_out});

        var replay_outs = [_]m.mlx_array{m.mlx_array_new()};
        defer _ = m.mlx_array_free(replay_outs[0]);
        try std.testing.expectError(
            qs.Error.ImmutableBuffer,
            ng.replayIntoOpenStream(&.{managed_w}, &replay_outs),
        );
        try std.testing.expectEqual(@as(f32, 42.0), weight_buf[0]);
    }
}

test "gpu: #554 mlx_set_wired_limit and mlx_set_memory_limit enforce residency budget and cache trim on Metal" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const m = quickmlx.mlx;
    defer m.shutdown();

    // 1. Verify `Runtime.initInPlace` initializes `HoldContext.residencyBudget()` to
    //    `DeviceInfo.recommended_working_set_bytes` (before any `mlx_set_wired_limit` call) and
    //    `mlx_set_memory_limit` trims cached pooled buffers without changing behavior on reuse.
    const gs = m.gpuStream();
    const one_mib_elems: c_int = 256 * 1024; // 1 MiB f32
    const sh1 = [_]c_int{one_mib_elems};
    {
        var a = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_empty(&a, &sh1, 1, .float32, gs));
        try std.testing.expect(a.ctx != null);
        _ = m.mlx_array_free(a);
    }
    const rec_ws = m.runtimeRecommendedWorkingSetForTest();
    if (rec_ws > 0) {
        try std.testing.expectEqual(rec_ws, m.runtimeResidencyBudgetForTest());
        // #1056 N2: maxRecommendedWorkingSet() reports ledger.budgetBytes() so setting
        // wired_limit to max_recommended_working_set_size succeeds and +4096 fails.
        try std.testing.expectEqual(rec_ws, m.maxRecommendedWorkingSet());
        var prev_w_max: usize = 999;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_set_wired_limit(&prev_w_max, rec_ws));
        try std.testing.expectEqual(@as(usize, 0), prev_w_max);
        var prev_w_over: usize = 999;
        try std.testing.expect(m.mlx_set_wired_limit(&prev_w_over, rec_ws +| 4096) != 0);
        // Restore tracked wired_limit to 0 so section 2 observes the clean baseline.
        var prev_w_reset: usize = 999;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_set_wired_limit(&prev_w_reset, 0));
        try std.testing.expectEqual(rec_ws, prev_w_reset);
    }
    var cached_before: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_cache_memory(&cached_before));
    try std.testing.expect(cached_before >= 1024 * 1024);

    var prev_mem_limit: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_set_memory_limit(&prev_mem_limit, 256 * 1024));
    try std.testing.expect(prev_mem_limit > 0);
    var cached_after: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_cache_memory(&cached_after));
    try std.testing.expect(cached_after <= 256 * 1024);

    var restore_mem: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_set_memory_limit(&restore_mem, prev_mem_limit));
    try std.testing.expectEqual(@as(usize, 256 * 1024), restore_mem);

    // 2. Verify `mlx_set_wired_limit` enforces `HoldContext` residency budget on Metal
    //    (full `ResidencySet::resize` semantics — deny, grow/auto-wire, shrink/unwire, regrow/rewire):
    //    - First call returns previous value 0 (MLX parity).
    //    - Under `wired_limit == 0`, a new 2 MiB `.managed_payload` weight is refused residency.
    //    - Raising `wired_limit` to 64 MiB automatically wires the tracked weight into `MTLResidencySet`.
    //    - Lowering `wired_limit` to 1 MiB (below the 2 MiB weight) immediately unwires the weight
    //      and brings `residentBytes() <= 1 MiB`.
    //    - Raising `wired_limit` back to 64 MiB automatically re-wires the weight.
    var prev_wired: usize = 999;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_set_wired_limit(&prev_wired, 0));
    try std.testing.expectEqual(@as(usize, 0), prev_wired);
    try std.testing.expectEqual(@as(usize, 0), m.runtimeResidentBytesForTest());

    const w_bytes: usize = 2 * 1024 * 1024;
    const w_buf = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(16384), w_bytes);
    defer std.testing.allocator.free(w_buf);
    @memset(w_buf, 0x3C);
    const w_sh = [_]c_int{@intCast(w_bytes)};
    const w_arr = m.mlx_array_new_data_managed_payload(w_buf.ptr, &w_sh, 1, .uint8, null, null);
    defer _ = m.mlx_array_free(w_arr);

    m.makeArrayResident(w_arr);
    m.commitResidency();
    try std.testing.expect(!m.arrayIsResidentForTest(w_arr));
    try std.testing.expectEqual(@as(usize, 0), m.runtimeResidentBytesForTest());
    if (m.runtimeDeviceForTest()) |r_dev| {
        if (m.runtimeQueueForTest()) |q| {
            if (m.arrayTensorForTest(w_arr)) |t| {
                if (t.mtlBuf()) |raw| {
                    try expectResidencyContains(r_dev.raw, q.raw, raw, false);
                }
            }
        }
    }

    var prev_wired2: usize = 999;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_set_wired_limit(&prev_wired2, 64 * 1024 * 1024));
    try std.testing.expectEqual(@as(usize, 0), prev_wired2);

    if (m.runtimeDeviceForTest()) |r_dev| {
        if (m.runtimeQueueForTest()) |q| {
            if (q.supportsResidency()) {
                try std.testing.expect(m.arrayIsResidentForTest(w_arr));
                try std.testing.expect(m.runtimeResidentBytesForTest() >= w_bytes);
                if (m.arrayTensorForTest(w_arr)) |t| {
                    if (t.mtlBuf()) |raw| {
                        try expectResidencyContains(r_dev.raw, q.raw, raw, true);
                    }
                }

                // Lower limit below the resident 2 MiB `.managed_payload` weight -> MUST unwire it
                // and enforce `residentBytes() <= limit` (fails if only idle pool slabs are unwired).
                var prev_wired3: usize = 999;
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_set_wired_limit(&prev_wired3, 1024 * 1024));
                try std.testing.expectEqual(@as(usize, 64 * 1024 * 1024), prev_wired3);
                try std.testing.expect(!m.arrayIsResidentForTest(w_arr));
                try std.testing.expect(m.runtimeResidentBytesForTest() <= 1024 * 1024);
                if (m.arrayTensorForTest(w_arr)) |t| {
                    if (t.mtlBuf()) |raw| {
                        try expectResidencyContains(r_dev.raw, q.raw, raw, false);
                    }
                }

                // Raise limit back to 64 MiB -> MUST automatically re-wire the weight.
                var prev_wired4: usize = 999;
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_set_wired_limit(&prev_wired4, 64 * 1024 * 1024));
                try std.testing.expectEqual(@as(usize, 1024 * 1024), prev_wired4);
                try std.testing.expect(m.arrayIsResidentForTest(w_arr));
                try std.testing.expect(m.runtimeResidentBytesForTest() >= w_bytes);
                if (m.arrayTensorForTest(w_arr)) |t| {
                    if (t.mtlBuf()) |raw| {
                        try expectResidencyContains(r_dev.raw, q.raw, raw, true);
                    }
                }

                // 3. Weights win residency over idle pooled slabs (`ArrayBox.ensureGpuResident`
                //    `trimResidencyFor` retry): fill the exact budget with an idle resident 2 MiB
                //    pooled slab, then touch a fresh 2 MiB `.managed_payload` weight; the weight MUST
                //    evict idle slab residency and become resident within the tight budget.
                const two_mib_elems: c_int = 512 * 1024; // 2 MiB f32
                const sh2 = [_]c_int{two_mib_elems};
                {
                    var tmp = m.mlx_array_new();
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_empty(&tmp, &sh2, 1, .float32, gs));
                    try std.testing.expect(tmp.ctx != null);
                    _ = m.mlx_array_free(tmp); // sits idle & resident in MemPool
                }
                const tight_budget = m.runtimeResidentBytesForTest();
                try std.testing.expect(tight_budget >= 2 * w_bytes);
                var prev_wired5: usize = 0;
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_set_wired_limit(&prev_wired5, tight_budget));

                const w2_buf = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(16384), w_bytes);
                defer std.testing.allocator.free(w2_buf);
                @memset(w2_buf, 0x5A);
                const w2_arr = m.mlx_array_new_data_managed_payload(w2_buf.ptr, &w_sh, 1, .uint8, null, null);
                defer _ = m.mlx_array_free(w2_arr);

                m.makeArrayResident(w2_arr);
                m.commitResidency();
                try std.testing.expect(m.arrayIsResidentForTest(w2_arr));
                try std.testing.expect(m.runtimeResidentBytesForTest() <= tight_budget);
                if (m.arrayTensorForTest(w2_arr)) |t| {
                    if (t.mtlBuf()) |raw| {
                        try expectResidencyContains(r_dev.raw, q.raw, raw, true);
                    }
                }
            }
        }
    }
}

test "gpu: #1056 Runtime shutdown resets device ledger wired_limit back to budget" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const m = quickmlx.mlx;
    defer m.shutdown();

    var dev = try qs.Device.initBackend(.metal);
    defer dev.deinit();
    const led = try dev.ledger();
    const budget = led.budgetBytes();
    const tight: u64 = 4 * 1024 * 1024;
    if (budget <= tight * 2) return error.SkipZigTest;

    // 1. Start Runtime #1 and tighten wired_limit well below budget.
    const gs1 = m.gpuStream();
    const sh = [_]c_int{256};
    {
        var a = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_empty(&a, &sh, 1, .float32, gs1));
        _ = m.mlx_array_free(a);
    }
    var prev1: usize = 999;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_set_wired_limit(&prev1, @intCast(tight)));
    try std.testing.expectEqual(@as(usize, 0), prev1);
    try std.testing.expectEqual(tight, led.wiredLimit());

    // 2. Shut down Runtime #1; device ledger wired_limit MUST reset back to full budget so
    //    subsequent Runtime / Context lifetimes in the same process are not capped at `tight`.
    m.shutdown();
    try std.testing.expectEqual(budget, led.wiredLimit());

    // 3. Start Runtime #2: wired_limit is full budget and mlx_set_wired_limit sees prev == 0.
    const gs2 = m.gpuStream();
    {
        var b = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_empty(&b, &sh, 1, .float32, gs2));
        _ = m.mlx_array_free(b);
    }
    try std.testing.expectEqual(budget, led.wiredLimit());
    try std.testing.expectEqual(@as(usize, @intCast(budget)), m.runtimeResidencyBudgetForTest());
    var prev2: usize = 999;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_set_wired_limit(&prev2, @intCast(budget)));
    try std.testing.expectEqual(@as(usize, 0), prev2);
    try std.testing.expectEqual(budget, led.wiredLimit());
}

test "gpu: residency probe-vs-queue agreement and QS_METAL_MAX_INLINE_BYTES replay refusal (#392, #528)" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;

    // 1. Probe-vs-queue agreement on direct `Context`: `supportsResidencySetsForTest(dev)` MUST
    //    match whether `qs_queue_create` created an active `MTLResidencySet` (`residencyStatsForTest != null`).
    {
        var ctx = try qs.Context.init(std.testing.allocator);
        defer ctx.deinit();
        const probe = qs.backend.metal.supportsResidencySetsForTest(ctx.dev.raw);
        const has_queue_rs = qs.backend.metal.residencyStatsForTest(ctx.queue.raw) != null;
        try std.testing.expectEqual(probe, has_queue_rs);

        var buf = try ctx.allocBuffer(4096);
        defer buf.deinit();
        try expectResidencyContains(ctx.dev.raw, ctx.queue.raw, buf.raw, false);
        if (probe) {
            ctx.queue.vt.residencyAdd.?(ctx.queue.raw, buf.raw);
            ctx.queue.commitResidency();
            try expectResidencyContains(ctx.dev.raw, ctx.queue.raw, buf.raw, true);
            ctx.queue.vt.residencyRemove.?(ctx.queue.raw, buf.raw);
            ctx.queue.commitResidency();
            try expectResidencyContains(ctx.dev.raw, ctx.queue.raw, buf.raw, false);
        }

        // 2. Live Metal `qs_encoder_replay_batch` rejects inline bytes > `QS_METAL_MAX_INLINE_BYTES` (4096).
        const replay_batch = qs.backend.metal.vtable.encReplayBatch.?;
        const noop_msl =
            \\#include <metal_stdlib>
            \\using namespace metal;
            \\kernel void qs_noop_inline_check(constant uchar* p [[buffer(0)]], uint gid [[thread_position_in_grid]]) { (void)p; (void)gid; }
        ;
        var pso = try ctx.dev.compilePipeline(noop_msl, "qs_noop_inline_check", .fast);
        defer pso.deinit();
        var cb = try qs.CommandBuffer.begin(ctx.queue, false);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();
        const enc_raw = enc.raw orelse return error.TestUnexpectedResult;

        var oversized_pool: [qs.types.MAX_INLINE_BYTES + 1]u8 = @splat(0);
        const cmds = [_]qs.backend.ReplayCmd{.{
            .pso = pso.raw,
            .binding_start = 0,
            .binding_count = 1,
            .barrier_before = 0,
            .use_threadgroups = 0,
            .grid = .{ 1, 1, 1 },
            .tg = .{ 1, 1, 1 },
            .tgmem_len = 0,
            .tgmem_idx = 0,
        }};
        const bad_binds = [_]qs.backend.ReplayBind{.{
            .mtl_buf = null,
            .offset_or_len = qs.types.MAX_INLINE_BYTES + 1,
            .bytes_pool_off = 0,
            .patch_id = 0,
            .slot = 0,
            .kind = 1,
        }};
        try std.testing.expectError(
            qs.Error.InvalidShape,
            replay_batch(enc_raw, &cmds, cmds.len, &bad_binds, bad_binds.len, &oversized_pool, oversized_pool.len, null, 0, 0),
        );
        // Boundary control: exact `MAX_INLINE_BYTES` (4096) succeeds.
        const ok_binds = [_]qs.backend.ReplayBind{.{
            .mtl_buf = null,
            .offset_or_len = qs.types.MAX_INLINE_BYTES,
            .bytes_pool_off = 0,
            .patch_id = 0,
            .slot = 0,
            .kind = 1,
        }};
        try replay_batch(enc_raw, &cmds, cmds.len, &ok_binds, ok_binds.len, &oversized_pool, oversized_pool.len, null, 0, 0);
    }

    // 3. Probe-vs-queue agreement on `quickmlx.mlx` Runtime.
    {
        const m = quickmlx.mlx;
        defer m.shutdown();
        const gs = m.gpuStream();
        const a = m.mlx_array_new_float(1.0);
        defer _ = m.mlx_array_free(a);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const r_dev = m.runtimeDeviceForTest() orelse return error.TestUnexpectedResult;
        const r_q = m.runtimeQueueForTest() orelse return error.TestUnexpectedResult;
        const probe = qs.backend.metal.supportsResidencySetsForTest(r_dev.raw);
        const has_queue_rs = qs.backend.metal.residencyStatsForTest(r_q.raw) != null;
        try std.testing.expectEqual(probe, has_queue_rs);
    }
}

test "gpu: #777 T2 KernelBox reuse after shutdown/initBackend and across distinct custom Contexts" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const m = quickmlx.mlx;
    m.shutdown();
    defer m.shutdown();
    const gs = m.gpuStream();

    const in_names = m.mlx_vector_string_new_data(&.{"x"}, 1);
    defer _ = m.mlx_vector_string_free(in_names);
    const out_names = m.mlx_vector_string_new_data(&.{"y"}, 1);
    defer _ = m.mlx_vector_string_free(out_names);
    const k = m.mlx_fast_metal_kernel_new(
        "qs_777_t2_add1",
        in_names,
        out_names,
        "uint i = thread_position_in_grid.x; if (i < 4u) { y[i] = x[i] + 1.0f; }",
        "",
        true,
        false,
    );
    defer _ = m.mlx_fast_metal_kernel_free(k);

    const sh = [_]c_int{4};
    const cfg = m.mlx_fast_metal_kernel_config_new();
    defer _ = m.mlx_fast_metal_kernel_config_free(cfg);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sh, 1, .float32));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(cfg, 4, 1, 1));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_thread_group(cfg, 4, 1, 1));

    const vals = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const want = [_]f32{ 2.0, 3.0, 4.0, 5.0 };

    // 1. Apply on global Runtime (warms fast_pso), cycle shutdown + initBackend(.metal), re-apply.
    for (0..2) |round| {
        if (round == 1) {
            m.shutdown();
            try m.initBackend(.metal);
        }
        const x = m.mlx_array_new_data(&vals, &sh, 1, .float32);
        defer _ = m.mlx_array_free(x);
        const iv = m.mlx_vector_array_new_value(x);
        defer _ = m.mlx_vector_array_free(iv);
        var ov = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(ov);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, gs));
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&y, ov, 0));
        const ptr = m.mlx_array_data_float32(y) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualSlices(f32, &want, ptr[0..4]);
    }

    // 2. Apply the SAME KernelBox across two sequential custom ActiveSession Contexts, destroying
    //    ctx1 before creating and applying on ctx2 (verifies Context.id keying prevents stale-PSO UAF).
    m.shutdown();
    for (0..2) |_| {
        var ctx = try qs.Context.init(std.testing.allocator);
        defer ctx.deinit();
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        var sess: m.ActiveSession = .{
            .ctx = &ctx,
            .arena = null,
            .enc = &enc,
            .record_only = false,
            .owner_rt_id = 0,
        };
        const prev = m.beginSession(&sess);
        const x = m.mlx_array_new_data(&vals, &sh, 1, .float32);
        defer _ = m.mlx_array_free(x);
        const iv = m.mlx_vector_array_new_value(x);
        defer _ = m.mlx_vector_array_free(iv);
        var ov = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(ov);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, gs));
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&y, ov, 0));
        enc.end();
        _ = try cb.commitAndWait();
        m.endSession(prev);
        const ptr = m.mlx_array_data_float32(y) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualSlices(f32, &want, ptr[0..4]);
    }
}

test "gpu: #777 T3+T4 NativeGraph replay/finalize and NativeDirectSession fail closed after shutdown/initBackend" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const m = quickmlx.mlx;
    m.shutdown();
    defer m.shutdown();
    const gs = m.gpuStream();

    const sh = [_]c_int{4};
    const vals = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const one_vals = [_]f32{ 1.0, 1.0, 1.0, 1.0 };

    // Finalize ng1 and verify live replay works before shutdown.
    var ng1 = m.NativeGraph.init(std.testing.allocator);
    defer ng1.deinit();
    {
        const tmpl = m.mlx_array_new_data(&vals, &sh, 1, .float32);
        defer _ = m.mlx_array_free(tmpl);
        try ng1.beginCaptureDefault();
        const dyn = try ng1.bindDynamic(tmpl);
        defer _ = m.mlx_array_free(dyn);
        const one = m.mlx_array_new_data(&one_vals, &sh, 1, .float32);
        defer _ = m.mlx_array_free(one);
        var sum = m.mlx_array_new();
        defer _ = m.mlx_array_free(sum);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&sum, dyn, one, gs));
        try ng1.finalizeCapture(&.{sum});
    }
    {
        const live_in = m.mlx_array_new_data(&vals, &sh, 1, .float32);
        defer _ = m.mlx_array_free(live_in);
        var outs = [_]m.mlx_array{m.mlx_array_new()};
        defer _ = m.mlx_array_free(outs[0]);
        _ = try ng1.replayAndWait(&.{live_in}, &outs);
        const p = m.mlx_array_data_float32(outs[0]) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualSlices(f32, &.{ 2.0, 3.0, 4.0, 5.0 }, p[0..4]);
    }

    // Start open capture ng2, then swap Runtime via initBackend(.metal).
    var ng2 = m.NativeGraph.init(std.testing.allocator);
    defer ng2.deinit();
    {
        const tmpl = m.mlx_array_new_data(&vals, &sh, 1, .float32);
        defer _ = m.mlx_array_free(tmpl);
        try ng2.beginCaptureDefault();
        const dyn = try ng2.bindDynamic(tmpl);
        defer _ = m.mlx_array_free(dyn);
        const one = m.mlx_array_new_data(&one_vals, &sh, 1, .float32);
        defer _ = m.mlx_array_free(one);
        var sum = m.mlx_array_new();
        defer _ = m.mlx_array_free(sum);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&sum, dyn, one, gs));

        try m.initBackend(.metal);

        // Open capture bindDynamic and finalizeCapture must both fail closed on rt_id mismatch.
        try std.testing.expectError(qs.Error.UnsupportedOperation, ng2.bindDynamic(tmpl));
        try std.testing.expectError(qs.Error.UnsupportedOperation, ng2.finalizeCapture(&.{sum}));
        try std.testing.expect(m.currentSession() == null);
    }

    // Open capture bindDynamic must also fail closed after shutdown() (no active Runtime).
    {
        const tmpl = m.mlx_array_new_data(&vals, &sh, 1, .float32);
        defer _ = m.mlx_array_free(tmpl);
        var ng3 = m.NativeGraph.init(std.testing.allocator);
        defer ng3.deinit();
        try ng3.beginCaptureDefault();
        m.shutdown();
        try std.testing.expectError(qs.Error.UnsupportedOperation, ng3.bindDynamic(tmpl));
        ng3.abortCapture();
        try std.testing.expect(m.currentSession() == null);
        try m.initBackend(.metal);
    }

    // Managed payload destructor calling shutdown() on Metal must return cleanly (no Debug assert/deadlock).
    {
        const backing = try std.testing.allocator.alignedAlloc(f32, .fromByteUnits(16384), 4096);
        defer std.testing.allocator.free(backing);
        @memset(backing, 1.0);
        const Dtor = struct {
            called: std.atomic.Value(u32) = .init(0),
            fn run(raw: ?*anyopaque) callconv(.c) void {
                const st: *@This() = @ptrCast(@alignCast(raw.?));
                m.shutdown();
                _ = st.called.fetchAdd(1, .acq_rel);
            }
        };
        var d: Dtor = .{};
        const msh = [_]c_int{4096};
        const marr = m.mlx_array_new_data_managed_payload(backing.ptr, &msh, 1, .float32, @ptrCast(&d), Dtor.run);
        try std.testing.expect(marr.ctx != null);
        _ = m.mlx_array_free(marr);
        try std.testing.expectEqual(@as(u32, 1), d.called.load(.acquire));
    }

    // Finalized ng1 from the old Runtime must fail closed on every replay entry point.
    {
        const live_in = m.mlx_array_new_data(&vals, &sh, 1, .float32);
        defer _ = m.mlx_array_free(live_in);
        var outs = [_]m.mlx_array{m.mlx_array_new()};
        defer _ = m.mlx_array_free(outs[0]);
        try std.testing.expectError(qs.Error.UnsupportedOperation, ng1.replayIntoOpenStream(&.{live_in}, &outs));
        try std.testing.expectError(qs.Error.UnsupportedOperation, ng1.replayIntoOpenStreamAndFlush(&.{live_in}, &outs));
        try std.testing.expectError(qs.Error.UnsupportedOperation, ng1.replayAndWait(&.{live_in}, &outs));
    }

    // NativeDirectSession open across shutdown fails closed on commitAsync & deinit is safe.
    {
        var ds = m.NativeDirectSession.init();
        defer ds.deinit();
        try ds.begin(null);
        const a = m.mlx_array_new_data(&vals, &sh, 1, .float32);
        defer _ = m.mlx_array_free(a);
        var b = m.mlx_array_new();
        defer _ = m.mlx_array_free(b);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&b, a, a, gs));

        m.shutdown();

        try std.testing.expectError(qs.Error.UnsupportedOperation, ds.commitAsync());
        try std.testing.expect(m.currentSession() == null);
    }
}

test "gpu: #777 T5 wrapBorrowedTensor capture retention across source deinit, ImmutableBuffer, bindDynamic drop, and const_arena" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const m = quickmlx.mlx;
    m.shutdown();
    defer m.shutdown();
    const gs = m.gpuStream();

    const ctx = try m.getContext();
    var w_arena = try ctx.createArena(4096);
    var w_arena_live = true;
    defer if (w_arena_live) w_arena.deinit();

    const w_t = try w_arena.allocTensor(&.{4}, .float32);
    const w_owner = w_t.owner.?;
    const w_ptr: [*]f32 = @ptrCast(@alignCast(w_t.hostPtr().?));
    const w_vals = [_]f32{ 10.0, 20.0, 30.0, 40.0 };
    @memcpy(w_ptr[0..4], &w_vals);

    // Unowned raw tensor must be refused.
    const raw_t = try qs.Tensor.initContiguous(w_t.mtlBuf(), 0, null, &.{4}, .float32);
    try std.testing.expectError(qs.Error.UnsupportedOperation, m.wrapBorrowedTensor(raw_t));

    const w_arr = try m.wrapBorrowedTensor(w_t);
    var w_arr_live = true;
    defer if (w_arr_live) {
        _ = m.mlx_array_free(w_arr);
    };
    try std.testing.expectError(qs.Error.ImmutableBuffer, m.validateCustomWriteInputsForTest(&.{w_arr}, 0b0001, false));

    const sh = [_]c_int{4};
    const vals = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const two_vals = [_]f32{ 2.0, 2.0, 2.0, 2.0 };

    var ng = m.NativeGraph.init(std.testing.allocator);
    var ng_live = true;
    defer if (ng_live) ng.deinit();

    var const_2 = m.mlx_array_new();
    defer _ = m.mlx_array_free(const_2);

    {
        try ng.beginCaptureDefault();
        // Drop bindDynamic template BEFORE finalizeCapture (verifies CaptureState.bound_templates).
        const dyn = blk: {
            const tmpl = m.mlx_array_new_data(&vals, &sh, 1, .float32);
            defer _ = m.mlx_array_free(tmpl);
            break :blk try ng.bindDynamic(tmpl);
        };
        defer _ = m.mlx_array_free(dyn);

        const_2 = m.mlx_array_new_data(&two_vals, &sh, 1, .float32);
        try std.testing.expect(const_2.ctx != null);

        var t1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(t1);
        var t2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(t2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&t1, dyn, w_arr, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&t2, t1, const_2, gs));
        try ng.finalizeCapture(&.{t2});
    }

    // Free BOTH caller's `w_arr` AND source `w_arena` BEFORE replay!
    _ = m.mlx_array_free(w_arr);
    w_arr_live = false;
    w_arena.deinit();
    w_arena_live = false;
    // GraphResources.retained_boxes must keep w_owner alive until ng.deinit()!
    try std.testing.expect(w_owner.refCount() > 0);

    // Replay must produce exact [1+10+2, 2+20+2, 3+30+2, 4+40+2] = [13, 24, 35, 46].
    {
        const live_in = m.mlx_array_new_data(&vals, &sh, 1, .float32);
        defer _ = m.mlx_array_free(live_in);
        var outs = [_]m.mlx_array{m.mlx_array_new()};
        defer _ = m.mlx_array_free(outs[0]);
        _ = try ng.replayAndWait(&.{live_in}, &outs);
        const p = m.mlx_array_data_float32(outs[0]) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualSlices(f32, &.{ 13.0, 24.0, 35.0, 46.0 }, p[0..4]);
    }

    // Deinit ng while `const_2` is still held: `const_2` must keep `const_arena` alive and readable!
    ng.deinit();
    ng_live = false;
    const c_ptr = m.mlx_array_data_float32(const_2) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualSlices(f32, &two_vals, c_ptr[0..4]);
}

test "gpu: #777 T6 custom ActiveSession isolation without RuntimeOwner init and 0-byte managed_payload on Metal" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const m = quickmlx.mlx;
    m.shutdown();
    defer m.shutdown();
    try std.testing.expect(m.runtimeDeviceForTest() == null);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginCompute();
    var sess: m.ActiveSession = .{
        .ctx = &ctx,
        .arena = null,
        .enc = &enc,
        .record_only = false,
        .owner_rt_id = 0,
    };
    const prev = m.beginSession(&sess);
    defer m.endSession(prev);

    // Calling `gpuStream()` inside custom ActiveSession must resolve via `sess.ctx` (never RuntimeOwner).
    const gs = m.gpuStream();
    try std.testing.expect(m.runtimeDeviceForTest() == null);

    // 1. All 3 size tiers (<=256B, <=4KiB, >=64KiB) + mlx_add + custom kernel inside custom ActiveSession.
    const sh4 = [_]c_int{4};
    const a_vals = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const b_vals = [_]f32{ 5.0, 6.0, 7.0, 8.0 };
    const a = m.mlx_array_new_data(&a_vals, &sh4, 1, .float32);
    defer _ = m.mlx_array_free(a);
    const b = m.mlx_array_new_data(&b_vals, &sh4, 1, .float32);
    defer _ = m.mlx_array_free(b);

    const med_vals = try std.testing.allocator.alloc(f32, 256);
    defer std.testing.allocator.free(med_vals);
    @memset(med_vals, 1.0);
    const sh_med = [_]c_int{256};
    const a_med = m.mlx_array_new_data(med_vals.ptr, &sh_med, 1, .float32);
    defer _ = m.mlx_array_free(a_med);

    const big_vals = try std.testing.allocator.alloc(f32, 20000);
    defer std.testing.allocator.free(big_vals);
    @memset(big_vals, 2.0);
    const sh_big = [_]c_int{20000};
    const a_big = m.mlx_array_new_data(big_vals.ptr, &sh_big, 1, .float32);
    defer _ = m.mlx_array_free(a_big);

    var sum = m.mlx_array_new();
    defer _ = m.mlx_array_free(sum);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&sum, a, b, gs));

    const in_names = m.mlx_vector_string_new_data(&.{"x"}, 1);
    defer _ = m.mlx_vector_string_free(in_names);
    const out_names = m.mlx_vector_string_new_data(&.{"y"}, 1);
    defer _ = m.mlx_vector_string_free(out_names);
    const k = m.mlx_fast_metal_kernel_new(
        "qs_777_t6_scale2",
        in_names,
        out_names,
        "uint i = thread_position_in_grid.x; if (i < 4u) { y[i] = x[i] * 2.0f; }",
        "",
        true,
        false,
    );
    defer _ = m.mlx_fast_metal_kernel_free(k);
    const cfg = m.mlx_fast_metal_kernel_config_new();
    defer _ = m.mlx_fast_metal_kernel_config_free(cfg);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sh4, 1, .float32));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(cfg, 4, 1, 1));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_thread_group(cfg, 4, 1, 1));
    const iv = m.mlx_vector_array_new_value(a);
    defer _ = m.mlx_vector_array_free(iv);
    var ov = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(ov);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, gs));
    var doubled = m.mlx_array_new();
    defer _ = m.mlx_array_free(doubled);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&doubled, ov, 0));

    // 2. 0-byte managed_payload with null and non-null sentinel pointer (skips wrapHostRange, calls dtor).
    const Dtor = struct {
        var calls: std.atomic.Value(u32) = .init(0);
        fn run(p: ?*anyopaque) callconv(.c) void {
            if (p != null) _ = calls.fetchAdd(1, .acq_rel);
        }
    };
    Dtor.calls.store(0, .release);
    var sentinel_payload: u8 = 0x77;
    const z_sh = [_]c_int{ 0, 4 };
    const z1 = m.mlx_array_new_data_managed_payload(null, &z_sh, 2, .float32, &sentinel_payload, Dtor.run);
    try std.testing.expect(z1.ctx != null);
    try std.testing.expect(m.arrayTensorForTest(z1).?.mtlBuf() == null);
    _ = m.mlx_array_free(z1);
    const z2 = m.mlx_array_new_data_managed_payload(@ptrFromInt(0x100), &z_sh, 2, .float32, &sentinel_payload, Dtor.run);
    try std.testing.expect(z2.ctx != null);
    try std.testing.expect(m.arrayTensorForTest(z2).?.mtlBuf() == null);
    _ = m.mlx_array_free(z2);
    try std.testing.expectEqual(@as(u32, 2), Dtor.calls.load(.acquire));

    enc.end();
    _ = try cb.commitAndWait();
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sum));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(doubled));
    const sp = m.mlx_array_data_float32(sum) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualSlices(f32, &.{ 6.0, 8.0, 10.0, 12.0 }, sp[0..4]);
    const dp = m.mlx_array_data_float32(doubled) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualSlices(f32, &.{ 2.0, 4.0, 6.0, 8.0 }, dp[0..4]);

    // Global RuntimeOwner must still be completely uninitialized!
    try std.testing.expect(m.runtimeDeviceForTest() == null);
}

test "gpu: a = mlx_slice_update(a, ...) writes in place, and copies while anything else holds the old value" {
    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();
    const N: usize = 4096; // bf16-sized rows of a small KV cache: [1, 2, 64, 32] f32, 16 KiB
    const sh = [_]c_int{ 1, 2, 64, 32 };
    const flat = [_]c_int{@intCast(N)};
    var init: [N]f32 = undefined;
    for (&init, 0..) |*v, i| v.* = @floatFromInt(i);
    const upd_vals: [2 * 32]f32 = @splat(-1.0);
    const upd = m.mlx_array_new_data(&upd_vals, &[_]c_int{ 1, 2, 1, 32 }, 4, .float32);
    defer _ = m.mlx_array_free(upd);
    const start = [_]c_int{ 0, 0, 5, 0 };
    const stop = [_]c_int{ 1, 2, 6, 32 };
    const step = [_]c_int{ 1, 1, 1, 1 };
    const zero = [_]c_int{ 0, 0, 0, 0 };

    const Holder = enum { none, handle, view, reshape, copy, update_is_view, update_is_self };
    for (std.enums.values(Holder)) |holder| {
        errdefer std.debug.print("holder: {t}\n", .{holder});
        var a = m.mlx_array_new_data(&init, &sh, 4, .float32);
        defer _ = m.mlx_array_free(a);
        const before = m.arrayTensorForTest(a).?.mtlBuf().?;
        var held = m.mlx_array_new();
        defer _ = m.mlx_array_free(held);
        const rc = switch (holder) {
            .none, .update_is_self => 0,
            .handle => m.mlx_array_set(&held, a),
            .view => m.mlx_slice(&held, a, &zero, 4, &sh, 4, &step, 4, gs),
            .reshape => m.mlx_reshape(&held, a, &flat, 1, gs),
            .copy => m.mlx_copy(&held, a, gs),
            // Row 4 written over row 5: the source rows are read from the array being written.
            .update_is_view => m.mlx_slice(&held, a, &[_]c_int{ 0, 0, 4, 0 }, 4, &[_]c_int{ 1, 2, 5, 32 }, 4, &step, 4, gs),
        };
        try std.testing.expectEqual(@as(c_int, 0), rc);

        const rev_self = holder == .update_is_self;
        const u = switch (holder) {
            .update_is_view => held,
            .update_is_self => a,
            else => upd,
        };
        // Reversing `a` into itself (`step = -1` on axis 2) cannot use the whole-slice return
        // shortcut (`ops.cpp:910-913`) and would clobber rows if donated in place.
        const rev_start = [_]c_int{ 0, 0, 63, 0 };
        const rev_stop = [_]c_int{ 1, 2, -65, 32 };
        const rev_step = [_]c_int{ 1, 1, -1, 1 };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&a, a, u, if (rev_self) &rev_start else &start, 4, if (rev_self) &rev_stop else &stop, 4, if (rev_self) &rev_step else &step, 4, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(a)); // a held source is updated at the eval
        const after = m.arrayTensorForTest(a).?.mtlBuf().?;
        // mlx_copy wrote its own buffer, so it does not hold a's.
        try std.testing.expectEqual(holder == .none or holder == .copy, before == after);

        var want = init;
        if (rev_self) {
            for (0..2) |c| for (0..64) |r| for (0..32) |x| {
                want[(c * 64 + (63 - r)) * 32 + x] = init[(c * 64 + r) * 32 + x];
            };
        } else for (0..2) |c| for (0..32) |x| {
            const at = (c * 64 + 5) * 32 + x;
            want[at] = if (holder == .update_is_view) init[at - 32] else -1.0;
        };
        try std.testing.expectEqualSlices(f32, &want, m.mlx_array_data_float32(a).?[0..N]);
        switch (holder) {
            .none, .update_is_self => {},
            .update_is_view => try std.testing.expectEqual(init[4 * 32], m.mlx_array_data_float32(held).?[0]),
            else => try std.testing.expectEqualSlices(f32, &init, m.mlx_array_data_float32(held).?[0..N]),
        }
    }
}

test "gpu: a = mlx_slice_update(a, ...) on an unevaluated source, and after a refused call" {
    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();
    const sh = [_]c_int{ 8, 512 };
    const start = [_]c_int{ 3, 0 };
    const stop = [_]c_int{ 4, 512 };
    const step = [_]c_int{ 1, 1 };
    const row: [512]f32 = @splat(7.0);
    const upd = m.mlx_array_new_data(&row, &[_]c_int{ 1, 512 }, 2, .float32);
    defer _ = m.mlx_array_free(upd);

    // mlx_ones is lazy: its buffer does not exist yet. A second handle on it must still read ones.
    for ([_]bool{ false, true }) |held| {
        var a = m.mlx_array_new();
        defer _ = m.mlx_array_free(a);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&a, &sh, 2, .float32, gs));
        try std.testing.expect(!m.arrayIsAvailable(a));
        var other = m.mlx_array_new();
        defer _ = m.mlx_array_free(other);
        if (held) try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_set(&other, a));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&a, a, upd, &start, 2, &stop, 2, &step, 2, gs));
        const got = m.mlx_array_data_float32(a).?[0 .. 8 * 512];
        for (got, 0..) |v, i| try std.testing.expectEqual(@as(f32, if (i / 512 == 3) 7.0 else 1.0), v);
        if (held) for (m.mlx_array_data_float32(other).?[0 .. 8 * 512]) |v| try std.testing.expectEqual(@as(f32, 1.0), v);
    }

    var vals: [8 * 512]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @floatFromInt(i);
    var a = m.mlx_array_new_data(&vals, &sh, 2, .float32);
    defer _ = m.mlx_array_free(a);
    const wrong = m.mlx_array_new_data(&row, &[_]c_int{ 1, 511 }, 2, .float32);
    defer _ = m.mlx_array_free(wrong);
    const ctx = a.ctx;
    // The update does not broadcast to the slice; the wrong number of starts; a zero step.
    try std.testing.expect(m.mlx_slice_update(&a, a, wrong, &start, 2, &stop, 2, &step, 2, gs) != 0);
    try std.testing.expect(m.mlx_slice_update(&a, a, upd, &start, 1, &stop, 2, &step, 2, gs) != 0);
    try std.testing.expect(m.mlx_slice_update(&a, a, upd, &start, 2, &stop, 2, &[_]c_int{ 0, 1 }, 2, gs) != 0);
    try std.testing.expectEqual(ctx, a.ctx);
    try std.testing.expectEqualSlices(f32, &vals, m.mlx_array_data_float32(a).?[0 .. 8 * 512]);
}

test "gpu: qsWideReserve, qsSliceUpdateDonate, and qsArrayFromHostMmap axis-0 stack (small + >=1 MiB exact)" {
    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    // 1. Wide reserve: arm 2x 2 MiB slabs, survive mlx_clear_cache, observe hits, unified active
    // bytes across arm / free while armed / disarm / live-across-disarm-and-rearm, and in-flight
    // GPU reuse safety.
    var act_pre_arm: usize = 0;
    _ = m.mlx_get_active_memory(&act_pre_arm);

    const sizes = [_]usize{ 2 * 1024 * 1024, 2 * 1024 * 1024 };
    try std.testing.expectEqual(@as(c_int, 0), m.qsWideReserve(1024 * 1024, &sizes, sizes.len));
    defer _ = m.qsWideReserve(0, null, 0);

    _ = m.mlx_clear_cache();
    var stats: [7]usize = @splat(0);
    m.qsWideReserveStats(&stats, stats.len);
    try std.testing.expectEqual(@as(usize, 1024 * 1024), stats[0]);
    try std.testing.expectEqual(@as(usize, 2), stats[1]);
    try std.testing.expect(stats[2] >= 4 * 1024 * 1024);
    try std.testing.expectEqual(stats[2], stats[3]);

    const big_sh = [_]c_int{512 * 1024}; // 2 MiB f32
    var act_armed: usize = 0;
    _ = m.mlx_get_active_memory(&act_armed);
    try std.testing.expectEqual(act_pre_arm + stats[2], act_armed);
    var u_arr = m.mlx_array_new();
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&u_arr, &big_sh, 1, .float32, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(u_arr));
    var act_during: usize = 0;
    _ = m.mlx_get_active_memory(&act_during);
    try std.testing.expectEqual(act_armed, act_during);
    m.qsWideReserveStats(&stats, stats.len);
    try std.testing.expectEqual(@as(usize, 1), stats[4]); // hits == 1
    _ = m.mlx_array_free(u_arr);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    m.qsWideReserveStats(&stats, stats.len);
    try std.testing.expectEqual(stats[2], stats[3]);
    // M1: freeing a wide array while armed must keep active memory unchanged (not double-free).
    var act_after_free: usize = 0;
    _ = m.mlx_get_active_memory(&act_after_free);
    try std.testing.expectEqual(act_armed, act_after_free);

    // M3: disarming releases all idle wide slabs from active memory back to pre-arm value.
    try std.testing.expectEqual(@as(c_int, 0), m.qsWideReserve(0, null, 0));
    var act_after_disarm: usize = 0;
    _ = m.mlx_get_active_memory(&act_after_disarm);
    try std.testing.expectEqual(act_pre_arm, act_after_disarm);

    // M2: wide array kept live across disarm and re-arm must still free its bytes when dropped.
    try std.testing.expectEqual(@as(c_int, 0), m.qsWideReserve(1024 * 1024, &sizes, sizes.len));
    var u_live = m.mlx_array_new();
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&u_live, &big_sh, 1, .float32, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(u_live));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    try std.testing.expectEqual(@as(c_int, 0), m.qsWideReserve(0, null, 0));
    var act_disarm_live: usize = 0;
    _ = m.mlx_get_active_memory(&act_disarm_live);
    try std.testing.expectEqual(act_pre_arm + 2 * 1024 * 1024, act_disarm_live);
    try std.testing.expectEqual(@as(c_int, 0), m.qsWideReserve(1024 * 1024, &sizes, sizes.len));
    m.qsWideReserveStats(&stats, stats.len);
    _ = m.mlx_array_free(u_live);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    var act_after_stale_free: usize = 0;
    _ = m.mlx_get_active_memory(&act_after_stale_free);
    try std.testing.expectEqual(act_pre_arm + stats[2], act_after_stale_free);
    try std.testing.expectEqual(@as(c_int, 0), m.qsWideReserve(0, null, 0));

    // M8: wide slab with an in-flight GPU write must NOT be reused by a host-idle acquisition.
    const sw_sh = [_]c_int{8192}; // 32 KiB f32
    var sw_src = m.mlx_array_new();
    defer _ = m.mlx_array_free(sw_src);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&sw_src, &sw_sh, 1, .float32, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sw_src));
    const small_wide = [_]usize{32 * 1024};
    try std.testing.expectEqual(@as(c_int, 0), m.qsWideReserve(16 * 1024, &small_wide, small_wide.len));
    var w_busy = m.mlx_array_new();
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&w_busy, sw_src, gs));
    const busy_ptr = m.arrayTensorForTest(w_busy).?.mtlBuf().?;
    // Free while GPU copy is still open/in-flight (no synchronize yet).
    _ = m.mlx_array_free(w_busy);
    const host_fill = try std.testing.allocator.alloc(f32, 8192);
    defer std.testing.allocator.free(host_fill);
    @memset(host_fill, 42.0);
    // 32 KiB < 64 KiB routes through allocHostBox -> acquireIdle -> tryAcquireWideLocked(.idle).
    const w_host = m.mlx_array_new_data(host_fill.ptr, &sw_sh, 1, .float32);
    defer _ = m.mlx_array_free(w_host);
    try std.testing.expect(busy_ptr != m.arrayTensorForTest(w_host).?.mtlBuf().?);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const wh_ptr = m.mlx_array_data_float32(w_host).?;
    try std.testing.expectApproxEqAbs(@as(f32, 42.0), wh_ptr[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 42.0), wh_ptr[8191], 1e-5);
    try std.testing.expectEqual(@as(c_int, 0), m.qsWideReserve(0, null, 0));

    // 2. qsSliceUpdateDonate: sole-owner donates in place; aliased clone or aliased update falls back to COW.
    const N: usize = 2048;
    const sh = [_]c_int{@intCast(N)};
    const init_vals: [N]f32 = @splat(1.0);
    const dst = m.mlx_array_new_data(&init_vals, &sh, 1, .float32);
    defer _ = m.mlx_array_free(dst);
    const patch_vals = [_]f32{ 9.0, 9.0, 9.0, 9.0 };
    const patch_sh = [_]c_int{4};
    const patch = m.mlx_array_new_data(&patch_vals, &patch_sh, 1, .float32);
    defer _ = m.mlx_array_free(patch);
    const st0 = [_]c_int{0};
    const sp4 = [_]c_int{4};
    const str1 = [_]c_int{1};

    const orig_ptr = m.arrayTensorForTest(dst).?.mtlBuf().?;
    var donated = m.mlx_array_new();
    defer _ = m.mlx_array_free(donated);
    try std.testing.expectEqual(@as(c_int, 0), m.qsSliceUpdateDonate(&donated, dst, patch, &st0, 1, &sp4, 1, &str1, 1, gs));
    try std.testing.expectEqual(orig_ptr, m.arrayTensorForTest(donated).?.mtlBuf().?);

    const patch2_vals = [_]f32{ 7.0, 7.0, 7.0, 7.0 };
    const patch2 = m.mlx_array_new_data(&patch2_vals, &patch_sh, 1, .float32);
    defer _ = m.mlx_array_free(patch2);
    var cow_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(cow_out);
    try std.testing.expectEqual(@as(c_int, 0), m.qsSliceUpdateDonate(&cow_out, dst, patch2, &st0, 1, &sp4, 1, &str1, 1, gs));
    try std.testing.expect(orig_ptr != m.arrayTensorForTest(cow_out).?.mtlBuf().?);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    try std.testing.expectApproxEqAbs(@as(f32, 9.0), m.mlx_array_data_float32(donated).?[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 7.0), m.mlx_array_data_float32(cow_out).?[0], 1e-5);

    // M6: alias check in qsSliceUpdateDonate on a PROVEN `.pooled_buf` source (2048 f32 = 8 KiB,
    // above tiny_const and below 64 KiB exact-alloc). First verify a non-aliasing sole-owner donate
    // reuses `alias_orig_ptr` in place (proving the source reaches the donate path), drop that
    // handle to restore `refCount == 1`, then verify:
    // 1. Whole-array self-alias (`update == src`, `0..N:1`): `sliceUpdateDonated` refuses in-place
    //    write (`upd.rootBox() == src.rootBox()`) and falls back to `mlx_slice_update`, which
    //    returns the retained `update` (`ops.cpp:910-913`, same buffer, `refCount` 1 -> 2). A
    //    subsequent `qsSliceUpdateDonate` through EITHER handle MUST see `refCount > 1`, COW to a
    //    fresh buffer, and leave the other handle untouched.
    // 2. Reversed self-alias (`update == src`, `step = -1`) and overlapping slice-view alias
    //    (`update = mlx_slice(src, ...)`) both COW to a fresh buffer matching `mlx_slice_update`.
    var alias_vals: [N]f32 = undefined;
    for (&alias_vals, 0..) |*v, i| v.* = @floatFromInt(i);
    const alias_src = m.mlx_array_new_data(&alias_vals, &sh, 1, .float32);
    defer _ = m.mlx_array_free(alias_src);
    const alias_orig_ptr = m.arrayTensorForTest(alias_src).?.mtlBuf().?;
    {
        var probe_donated = m.mlx_array_new();
        defer _ = m.mlx_array_free(probe_donated);
        try std.testing.expectEqual(@as(c_int, 0), m.qsSliceUpdateDonate(&probe_donated, alias_src, patch, &st0, 1, &sp4, 1, &str1, 1, gs));
        // Proves `alias_src` is `.pooled_buf` and passes every donate gate when not aliased.
        try std.testing.expectEqual(alias_orig_ptr, m.arrayTensorForTest(probe_donated).?.mtlBuf().?);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    }
    const st_all = [_]c_int{0};
    const sp_all = [_]c_int{@intCast(N)};
    var self_alias_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(self_alias_out);
    try std.testing.expectEqual(@as(c_int, 0), m.qsSliceUpdateDonate(&self_alias_out, alias_src, alias_src, &st_all, 1, &sp_all, 1, &str1, 1, gs));
    try std.testing.expectEqual(alias_orig_ptr, m.arrayTensorForTest(self_alias_out).?.mtlBuf().?);

    // Shared buffer from whole-array self-alias (`refCount == 2` across `alias_src` and
    // `self_alias_out` alone) must stay isolated under later donation of either handle.
    {
        var donate_via_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(donate_via_out);
        try std.testing.expectEqual(@as(c_int, 0), m.qsSliceUpdateDonate(&donate_via_out, self_alias_out, patch2, &st0, 1, &sp4, 1, &str1, 1, gs));
        try std.testing.expect(alias_orig_ptr != m.arrayTensorForTest(donate_via_out).?.mtlBuf().?);
        var donate_via_src = m.mlx_array_new();
        defer _ = m.mlx_array_free(donate_via_src);
        try std.testing.expectEqual(@as(c_int, 0), m.qsSliceUpdateDonate(&donate_via_src, alias_src, patch2, &st0, 1, &sp4, 1, &str1, 1, gs));
        try std.testing.expect(alias_orig_ptr != m.arrayTensorForTest(donate_via_src).?.mtlBuf().?);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        try std.testing.expectApproxEqAbs(@as(f32, 7.0), m.mlx_array_data_float32(donate_via_out).?[0], 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 7.0), m.mlx_array_data_float32(donate_via_src).?[0], 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 9.0), m.mlx_array_data_float32(alias_src).?[0], 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 9.0), m.mlx_array_data_float32(self_alias_out).?[0], 1e-5);
    }

    var ref_self_alias = m.mlx_array_new();
    defer _ = m.mlx_array_free(ref_self_alias);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&ref_self_alias, alias_src, alias_src, &st_all, 1, &sp_all, 1, &str1, 1, gs));

    // Non-whole-array self-alias (reverse step = -1): must COW to a fresh buffer matching `mlx_slice_update`.
    const rev_st = [_]c_int{@intCast(N - 1)};
    const rev_sp = [_]c_int{@as(c_int, -@as(c_int, @intCast(N)) - 1)};
    const rev_str = [_]c_int{-1};
    var rev_self_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(rev_self_out);
    try std.testing.expectEqual(@as(c_int, 0), m.qsSliceUpdateDonate(&rev_self_out, alias_src, alias_src, &rev_st, 1, &rev_sp, 1, &rev_str, 1, gs));
    try std.testing.expect(alias_orig_ptr != m.arrayTensorForTest(rev_self_out).?.mtlBuf().?);
    var ref_rev_self = m.mlx_array_new();
    defer _ = m.mlx_array_free(ref_rev_self);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&ref_rev_self, alias_src, alias_src, &rev_st, 1, &rev_sp, 1, &rev_str, 1, gs));

    const sp8 = [_]c_int{8};
    const st4 = [_]c_int{4};
    const sp12 = [_]c_int{12};
    var alias_view = m.mlx_array_new();
    defer _ = m.mlx_array_free(alias_view);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&alias_view, alias_src, &st0, 1, &sp8, 1, &str1, 1, gs));
    var view_alias_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(view_alias_out);
    try std.testing.expectEqual(@as(c_int, 0), m.qsSliceUpdateDonate(&view_alias_out, alias_src, alias_view, &st4, 1, &sp12, 1, &str1, 1, gs));
    try std.testing.expect(alias_orig_ptr != m.arrayTensorForTest(view_alias_out).?.mtlBuf().?);
    var ref_view_alias = m.mlx_array_new();
    defer _ = m.mlx_array_free(ref_view_alias);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&ref_view_alias, alias_src, alias_view, &st4, 1, &sp12, 1, &str1, 1, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    try std.testing.expectEqualSlices(f32, m.mlx_array_data_float32(ref_self_alias).?[0..N], m.mlx_array_data_float32(self_alias_out).?[0..N]);
    try std.testing.expectEqualSlices(f32, m.mlx_array_data_float32(ref_rev_self).?[0..N], m.mlx_array_data_float32(rev_self_out).?[0..N]);
    try std.testing.expectEqualSlices(f32, m.mlx_array_data_float32(ref_view_alias).?[0..N], m.mlx_array_data_float32(view_alias_out).?[0..N]);

    // 3a. Small `qsArrayFromHostMmap` + `mlx_stack_axis(axis=0)`.
    var h0 = [_]f32{ 1, 2, 3, 4 };
    var h1 = [_]f32{ 5, 6, 7, 8 };
    const hsh = [_]c_int{4};
    const hm0 = m.qsArrayFromHostMmap(&h0, &hsh, 1, .float32, null, null);
    defer _ = m.mlx_array_free(hm0);
    const hm1 = m.qsArrayFromHostMmap(&h1, &hsh, 1, .float32, null, null);
    defer _ = m.mlx_array_free(hm1);
    const hv = m.mlx_vector_array_new_data(&[_]m.mlx_array{ hm0, hm1 }, 2);
    defer _ = m.mlx_vector_array_free(hv);
    var stacked = m.mlx_array_new();
    defer _ = m.mlx_array_free(stacked);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_stack_axis(&stacked, hv, 0, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(stacked));
    const sp = m.mlx_array_data_float32(stacked).?;
    for ([_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 }, 0..) |want, i| {
        try std.testing.expectEqual(want, sp[i]);
    }

    // 3b. Large (>= 2 MiB) `qsArrayFromHostMmap` + `mlx_stack_axis(axis=0)` exercises `allocExactHostBox`.
    const part_n: usize = 256 * 1024; // 1 MiB per part -> 2 MiB total
    const big0 = try std.testing.allocator.alloc(f32, part_n);
    defer std.testing.allocator.free(big0);
    const big1 = try std.testing.allocator.alloc(f32, part_n);
    defer std.testing.allocator.free(big1);
    for (big0, 0..) |*v, i| v.* = @floatFromInt(i & 1023);
    for (big1, 0..) |*v, i| v.* = @floatFromInt((i & 1023) + 2000);
    const bsh = [_]c_int{@intCast(part_n)};
    const bhm0 = m.qsArrayFromHostMmap(big0.ptr, &bsh, 1, .float32, null, null);
    defer _ = m.mlx_array_free(bhm0);
    const bhm1 = m.qsArrayFromHostMmap(big1.ptr, &bsh, 1, .float32, null, null);
    defer _ = m.mlx_array_free(bhm1);
    const bhv = m.mlx_vector_array_new_data(&[_]m.mlx_array{ bhm0, bhm1 }, 2);
    defer _ = m.mlx_vector_array_free(bhv);
    var bstacked = m.mlx_array_new();
    defer _ = m.mlx_array_free(bstacked);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_stack_axis(&bstacked, bhv, 0, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(bstacked));
    const bsp = m.mlx_array_data_float32(bstacked).?;
    try std.testing.expectEqual(big0[0], bsp[0]);
    try std.testing.expectEqual(big0[part_n - 1], bsp[part_n - 1]);
    try std.testing.expectEqual(big1[0], bsp[part_n]);
    try std.testing.expectEqual(big1[part_n - 1], bsp[2 * part_n - 1]);

    // 3c. Static weight fusion via `mlx_concatenate_axis`: two 135 KiB exact/unpooled arrays
    // concatenate into an exact 270 KiB buffer (not rounded up to the 384 KiB MemPool class).
    const w_part_bytes: usize = 135 * 1024;
    const w0_host = try std.testing.allocator.alloc(u8, w_part_bytes);
    defer std.testing.allocator.free(w0_host);
    const w1_host = try std.testing.allocator.alloc(u8, w_part_bytes);
    defer std.testing.allocator.free(w1_host);
    @memset(w0_host, 0x11);
    @memset(w1_host, 0x22);
    const wsh = [_]c_int{ 135, 1024 };
    const w0 = m.mlx_array_new_data(w0_host.ptr, &wsh, 2, .uint8);
    defer _ = m.mlx_array_free(w0);
    const w1 = m.mlx_array_new_data(w1_host.ptr, &wsh, 2, .uint8);
    defer _ = m.mlx_array_free(w1);
    var active_before: usize = 0;
    _ = m.mlx_get_active_memory(&active_before);
    const wvec = m.mlx_vector_array_new_data(&[_]m.mlx_array{ w0, w1 }, 2);
    defer _ = m.mlx_vector_array_free(wvec);
    var wcat = m.mlx_array_new();
    defer _ = m.mlx_array_free(wcat);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&wcat, wvec, 0, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(wcat));
    var active_after: usize = 0;
    _ = m.mlx_get_active_memory(&active_after);
    // Exact unpooled allocation adds 270 KiB (276,480 B), strictly below the 384 KiB MemPool class.
    try std.testing.expectEqual(@as(usize, 2 * w_part_bytes), active_after - active_before);
    const cp = m.mlx_array_data_uint8(wcat).?;
    try std.testing.expectEqual(@as(u8, 0x11), cp[0]);
    try std.testing.expectEqual(@as(u8, 0x11), cp[w_part_bytes - 1]);
    try std.testing.expectEqual(@as(u8, 0x22), cp[w_part_bytes]);
    try std.testing.expectEqual(@as(u8, 0x22), cp[2 * w_part_bytes - 1]);

    // 3c-guards: verify all guards on exact-alloc routing:
    // (i) Inside an arena-backed session (`tls_session != null`), BOTH `mlx_array_new_data >= 64 KiB`
    // and `mlx_concatenate_axis` on exact inputs must allocate from the session arena, not exact buffers.
    {
        const ctx = try m.getContext();
        var arena = try ctx.createArena(1024 * 1024);
        defer arena.deinit();
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var rec_enc: qs.Encoder = .{ .vt = ctx.dev.vt, .raw = null };
        try rec_enc.attachRecorder(&graph);
        var sess: m.ActiveSession = .{ .ctx = ctx, .arena = &arena, .enc = &rec_enc, .record_only = true };
        const prev = m.beginSession(&sess);
        var wcat_sess = m.mlx_array_new();
        defer _ = m.mlx_array_free(wcat_sess);
        {
            defer m.endSession(prev);
            const w_in_sess = m.mlx_array_new_data(w0_host.ptr, &wsh, 2, .uint8);
            defer _ = m.mlx_array_free(w_in_sess);
            try std.testing.expectEqual(arena.buf.raw, m.arrayTensorForTest(w_in_sess).?.mtlBuf().?);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&wcat_sess, wvec, 0, gs));
            try std.testing.expectEqual(arena.buf.raw, m.arrayTensorForTest(wcat_sess).?.mtlBuf().?);
        }
        rec_enc.end();
    }
    // (ii) Pooled GPU-op inputs (2x 50 KiB -> 100 KiB >= 64 KiB) must NOT take the exact path;
    // their concat output must allocate from the 128 KiB MemPool class, not exact 100 KiB.
    {
        const psh = [_]c_int{ 50, 1024 }; // 50 KiB uint8 -> 64 KiB pooled class
        var p0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(p0);
        var p1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(p1);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&p0, &psh, 2, .uint8, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&p1, &psh, 2, .uint8, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(p0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(p1));
        var p_act_before: usize = 0;
        _ = m.mlx_get_active_memory(&p_act_before);
        const pvec = m.mlx_vector_array_new_data(&[_]m.mlx_array{ p0, p1 }, 2);
        defer _ = m.mlx_vector_array_free(pvec);
        var pcat = m.mlx_array_new();
        defer _ = m.mlx_array_free(pcat);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&pcat, pvec, 0, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(pcat));
        var p_act_after: usize = 0;
        _ = m.mlx_get_active_memory(&p_act_after);
        // 100 KiB rounds up to the 128 KiB MemPool class (strictly != exact 100 KiB).
        try std.testing.expectEqual(@as(usize, 128 * 1024), p_act_after - p_act_before);
    }
    // (iii) Mixed exact + `.tiny_const` input (135 KiB + 16 B -> 138,256 B) must NOT take the
    // exact path (kills `else => true` on non-exact storage kinds); allocates from 192 KiB class.
    {
        const w1d_sh = [_]c_int{@intCast(w_part_bytes)};
        const w0_1d = m.mlx_array_new_data(w0_host.ptr, &w1d_sh, 1, .uint8);
        defer _ = m.mlx_array_free(w0_1d);
        const tiny_bytes: [16]u8 = @splat(0x33);
        const tiny_sh = [_]c_int{16};
        const tiny_1d = m.mlx_array_new_data(&tiny_bytes, &tiny_sh, 1, .uint8);
        defer _ = m.mlx_array_free(tiny_1d);
        var t_act_before: usize = 0;
        _ = m.mlx_get_active_memory(&t_act_before);
        const tvec = m.mlx_vector_array_new_data(&[_]m.mlx_array{ w0_1d, tiny_1d }, 2);
        defer _ = m.mlx_vector_array_free(tvec);
        var tcat = m.mlx_array_new();
        defer _ = m.mlx_array_free(tcat);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&tcat, tvec, 0, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(tcat));
        var t_act_after: usize = 0;
        _ = m.mlx_get_active_memory(&t_act_after);
        try std.testing.expectEqual(@as(usize, 192 * 1024), t_act_after - t_act_before);
    }

    // 3d. M7: `mlx_stack_axis` fast-path guard must NOT trigger for GPU-resident arrays written by
    // an unflushed GPU op, nor for mixed host-mmap + GPU inputs (host-mmap fails cleanly on GPU path).
    const g_a = m.mlx_array_new_data(&[_]f32{ 1, 2, 3, 4 }, &hsh, 1, .float32);
    defer _ = m.mlx_array_free(g_a);
    const g_b = m.mlx_array_new_data(&[_]f32{ 10, 20, 30, 40 }, &hsh, 1, .float32);
    defer _ = m.mlx_array_free(g_b);
    var g_sum0 = m.mlx_array_new();
    defer _ = m.mlx_array_free(g_sum0);
    var g_sum1 = m.mlx_array_new();
    defer _ = m.mlx_array_free(g_sum1);
    // Encode GPU adds without synchronizing before stacking: CPU fast-path memcpy would read stale bytes.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&g_sum0, g_a, g_b, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&g_sum1, g_sum0, g_a, gs));
    const gv = m.mlx_vector_array_new_data(&[_]m.mlx_array{ g_sum0, g_sum1 }, 2);
    defer _ = m.mlx_vector_array_free(gv);
    var g_stacked = m.mlx_array_new();
    defer _ = m.mlx_array_free(g_stacked);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_stack_axis(&g_stacked, gv, 0, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(g_stacked));
    try std.testing.expectEqualSlices(f32, &[_]f32{ 11, 22, 33, 44, 12, 24, 36, 48 }, m.mlx_array_data_float32(g_stacked).?[0..8]);

    // Mixed host-mmap + GPU-resident input must bypass the fast path and reject host-mmap on the GPU path.
    const mix_v = m.mlx_vector_array_new_data(&[_]m.mlx_array{ hm0, g_sum0 }, 2);
    defer _ = m.mlx_vector_array_free(mix_v);
    var mix_stacked = m.mlx_array_new();
    defer _ = m.mlx_array_free(mix_stacked);
    try std.testing.expect(m.mlx_stack_axis(&mix_stacked, mix_v, 0, gs) != 0);
}

fn resLoadTmpPath(tmp: anytype, name: []const u8) ![:0]u8 {
    return std.fmt.allocPrintSentinel(std.testing.allocator, ".zig-cache/tmp/{s}/{s}", .{ &tmp.sub_path, name }, 0);
}

fn resWriteMappedW(tmp: anytype, name: []const u8, w_vals: *const [4]f32) !void {
    const json = "{\"w\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
    const header_bytes = comptime blk: {
        var buf: [std.mem.alignForward(usize, json.len, 8)]u8 = @splat(' ');
        @memcpy(buf[0..json.len], json);
        break :blk buf;
    };
    const header: []const u8 = &header_bytes;
    var len_b: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_b, header.len, .little);
    try fsopen.replaceFileChunks(std.testing.allocator, tmp.dir.handle, name, &.{ &len_b, header, std.mem.sliceAsBytes(w_vals) }, .{ .source = .project, .max_bytes = std.math.maxInt(usize) });
}

fn resExpectTakenError(want: []const u8) !void {
    var buf: [512]u8 = undefined;
    try std.testing.expectEqualStrings(want, quickmlx.mlx.takeError(&buf) orelse return error.NoErrorLatched);
}

const res_slice_update_refusal = "mlx_slice_update_inplace: ImmutableBuffer: [slice_update_inplace] the destination holds mapped weights or a shared constant";
const res_replay_refusal = "ImmutableBuffer: [replay] a slot the graph writes holds mapped weights or a shared constant";

/// A writable float32 array holding `vals`: a copy of a host-made one, which is `.tiny_const`.
fn resPooledF32(vals: []const f32) !quickmlx.mlx.mlx_array {
    const m = quickmlx.mlx;
    const host = m.mlx_array_new_data(@ptrCast(vals.ptr), &[_]c_int{@intCast(vals.len)}, 1, .float32);
    defer _ = m.mlx_array_free(host);
    var out = m.mlx_array_new();
    if (m.mlx_copy(&out, host, m.gpuStream()) != 0) return error.CopyFailed;
    if (m.tinyConstSlotIdxForTest(out) != null) return error.StillTinyConst;
    return out;
}

/// Wraps a read-only file mapping of `name` (containing raw `f32[4]`) as an immutable
/// `.managed_payload` array (`mlx_array_new_data_managed_payload`), unmapping it on drop.
fn resMappedManagedF32(tmp: anytype, name: []const u8, w_vals: *const [4]f32) !quickmlx.mlx.mlx_array {
    const m = quickmlx.mlx;
    try fsopen.replaceFile(std.testing.allocator, tmp.dir.handle, name, std.mem.sliceAsBytes(w_vals), .{ .source = .project, .max_bytes = 4096 });
    const mapped = try fsopen.mapReadOnly(std.testing.allocator, tmp.dir.handle, name, .{ .source = .project, .max_bytes = 4096 });
    const Box = struct {
        mapped: fsopen.MappedFile,
        fn drop(p: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(p orelse return));
            self.mapped.close();
            std.testing.allocator.destroy(self);
        }
    };
    const holder = try std.testing.allocator.create(Box);
    holder.* = .{ .mapped = mapped };
    const sh = [_]c_int{4};
    const arr = m.mlx_array_new_data_managed_payload(@ptrCast(@constCast(holder.mapped.data.ptr)), &sh, 1, .float32, holder, Box.drop);
    if (arr.ctx == null) {
        Box.drop(holder);
        return error.WrapFailed;
    }
    return arr;
}

test "gpu: a managed_payload read-only file mapping is never written in place" {
    const m = quickmlx.mlx;
    defer m.shutdown();
    const alloc = std.testing.allocator;
    const s = m.gpuStream();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const w_vals = [_]f32{ 1.5, -2.0, 3.25, 4.0 };
    const w = try resMappedManagedF32(tmp, "ro.safetensors", &w_vals);
    defer _ = m.mlx_array_free(w);
    const file_before = try fsopen.readAlloc(alloc, tmp.dir.handle, "ro.safetensors", .{ .source = .project, .max_bytes = 4096 });
    defer alloc.free(file_before);
    var drain: [512]u8 = undefined;
    _ = m.takeError(&drain);

    // mlx_slice_update_inplace into the mapping is refused with a named error.
    const nines = [_]f32{ 9.0, 9.0 };
    const upd_sh = [_]c_int{2};
    const upd = m.mlx_array_new_data(@ptrCast(&nines), &upd_sh, 1, .float32);
    defer _ = m.mlx_array_free(upd);
    const start = [_]c_int{0};
    const stop = [_]c_int{2};
    const step = [_]c_int{1};
    try std.testing.expect(m.mlx_slice_update_inplace(w, upd, &start, 1, &stop, 1, &step, 1, s) != 0);
    try resExpectTakenError(res_slice_update_refusal);
    // The same holds for a small host-made array (.tiny_const); a writable copy takes the update.
    const small_vals = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const small = m.mlx_array_new_data(@ptrCast(&small_vals), &[_]c_int{4}, 1, .float32);
    defer _ = m.mlx_array_free(small);
    _ = m.tinyConstSlotIdxForTest(small) orelse return error.NotTinyConst;
    try std.testing.expect(m.mlx_slice_update_inplace(small, upd, &start, 1, &stop, 1, &step, 1, s) != 0);
    try resExpectTakenError(res_slice_update_refusal);
    try std.testing.expectEqualSlices(f32, &small_vals, m.mlx_array_data_float32(small).?[0..4]);
    const writable = try resPooledF32(&small_vals);
    defer _ = m.mlx_array_free(writable);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(writable, upd, &start, 1, &stop, 1, &step, 1, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
    try std.testing.expectEqualSlices(f32, &.{ 9.0, 9.0, 3.0, 4.0 }, m.mlx_array_data_float32(writable).?[0..4]);

    // A custom kernel that declares a write to its input is refused on the mapping by
    // validateCustomWriteInputs, which refuses declared writes into any `.managed_payload`; a kernel
    // that only reads it runs.
    const in_names = m.mlx_vector_string_new_data(&.{"w"}, 1);
    defer _ = m.mlx_vector_string_free(in_names);
    const out_names = m.mlx_vector_string_new_data(&.{"y"}, 1);
    defer _ = m.mlx_vector_string_free(out_names);
    const write_k = m.mlx_fast_metal_kernel_new("ro_map_write", in_names, out_names,
        \\uint i = thread_position_in_grid.x;
        \\((device float*)w)[i] = 9.0f;
        \\y[i] = w[i];
    , "", true, false);
    defer _ = m.mlx_fast_metal_kernel_free(write_k);
    try m.setFastMetalKernelWriteMask(write_k.ctx, 0b1);
    const read_k = m.mlx_fast_metal_kernel_new("ro_map_read", in_names, out_names,
        \\uint i = thread_position_in_grid.x;
        \\y[i] = w[i] + 1.0f;
    , "", true, false);
    defer _ = m.mlx_fast_metal_kernel_free(read_k);
    const cfg = m.mlx_fast_metal_kernel_config_new();
    defer _ = m.mlx_fast_metal_kernel_config_free(cfg);
    const out_sh = [_]c_int{4};
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_sh, 1, .float32));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(cfg, 4, 1, 1));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_thread_group(cfg, 4, 1, 1));
    const ins = m.mlx_vector_array_new_value(w);
    defer _ = m.mlx_vector_array_free(ins);
    var outs = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(outs);
    try std.testing.expect(m.mlx_fast_metal_kernel_apply(&outs, write_k, ins, cfg, s) != 0);
    try resExpectTakenError("mlx_fast_metal_kernel_apply: ImmutableBuffer");
    const small_ins = m.mlx_vector_array_new_value(small);
    defer _ = m.mlx_vector_array_free(small_ins);
    try std.testing.expect(m.mlx_fast_metal_kernel_apply(&outs, write_k, small_ins, cfg, s) != 0);
    try resExpectTakenError("mlx_fast_metal_kernel_apply: ImmutableBuffer");
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&outs, read_k, ins, cfg, s));
    var y = m.mlx_array_new();
    defer _ = m.mlx_array_free(y);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&y, outs, 0));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
    try std.testing.expectEqualSlices(f32, &.{ 2.5, -1.0, 4.25, 5.0 }, m.mlx_array_data_float32(y).?[0..4]);

    // No mutable host pointer is handed out for the mapping. The small host-made array takes host
    // writes through mlx_array_data_raw (its hold gate), as stock's arrays do.
    try std.testing.expect(m.mlx_array_data_raw(w) == null);
    try resExpectTakenError("mlx_array_data_raw: ImmutableBuffer: [data_raw] array storage is immutable (mapped weights)");
    const small_raw: [*]f32 = @ptrCast(@alignCast(m.mlx_array_data_raw(small) orelse return error.NoHostPointer));
    small_raw[0] = 7.0;
    try std.testing.expectEqualSlices(f32, &.{ 7.0, 2.0, 3.0, 4.0 }, m.mlx_array_data_float32(small).?[0..4]);
    try std.testing.expect(m.mlx_array_data_raw(writable) != null);

    // The array's values and the file's bytes on disk are unchanged.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
    try std.testing.expectEqualSlices(f32, &w_vals, m.mlx_array_data_float32(w).?[0..4]);
    const file_after = try fsopen.readAlloc(alloc, tmp.dir.handle, "ro.safetensors", .{ .source = .project, .max_bytes = 4096 });
    defer alloc.free(file_after);
    try std.testing.expectEqualSlices(u8, file_before, file_after);
}

test "gpu: graph replay refuses a managed_payload array in a slot the graph writes in place" {
    const m = quickmlx.mlx;
    defer m.shutdown();
    const alloc = std.testing.allocator;
    const s = m.gpuStream();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const w_vals = [_]f32{ 1.5, -2.0, 3.25, 4.0 };
    const w = try resMappedManagedF32(tmp, "ro.safetensors", &w_vals);
    defer _ = m.mlx_array_free(w);
    const file_before = try fsopen.readAlloc(alloc, tmp.dir.handle, "ro.safetensors", .{ .source = .project, .max_bytes = 4096 });
    defer alloc.free(file_before);

    // Capture over a writable template: the graph writes rows [0, 2) of its input in place
    // (the KV-cache append pattern), then reads it.
    const sh = [_]c_int{4};
    const tmpl = try resPooledF32(&.{ 0.0, 0.0, 0.0, 0.0 });
    defer _ = m.mlx_array_free(tmpl);
    const nines = [_]f32{ 9.0, 9.0 };
    const upd_sh = [_]c_int{2};
    const upd = m.mlx_array_new_data(@ptrCast(&nines), &upd_sh, 1, .float32);
    defer _ = m.mlx_array_free(upd);
    const one = m.mlx_array_new_float32(1.0);
    defer _ = m.mlx_array_free(one);
    const start = [_]c_int{0};
    const stop = [_]c_int{2};
    const step = [_]c_int{1};

    var ng = m.NativeGraph.init(std.testing.allocator);
    defer ng.deinit();
    try ng.beginCaptureDefault();
    const dyn = try ng.bindDynamic(tmpl);
    defer _ = m.mlx_array_free(dyn);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(dyn, upd, &start, 1, &stop, 1, &step, 1, s));
    var y = m.mlx_array_new();
    defer _ = m.mlx_array_free(y);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&y, dyn, one, s));
    try ng.finalizeCapture(&.{y});
    try std.testing.expectEqualSlices(bool, &.{true}, ng.input_is_write.items);

    // The control: a writable array in the write slot replays and is written.
    const dst = try resPooledF32(&.{ 0.5, 0.25, -1.0, 2.0 });
    defer _ = m.mlx_array_free(dst);
    var outs = [_]m.mlx_array{m.mlx_array_new()};
    defer _ = m.mlx_array_free(outs[0]);
    _ = try ng.replayAndWait(&.{dst}, &outs);
    try std.testing.expectEqualSlices(f32, &.{ 9.0, 9.0, -1.0, 2.0 }, m.mlx_array_data_float32(dst).?[0..4]);
    try std.testing.expectEqualSlices(f32, &.{ 10.0, 10.0, 0.0, 3.0 }, m.mlx_array_data_float32(outs[0]).?[0..4]);

    // The loaded array (.managed_payload) and a small host-made array (.tiny_const) in the write
    // slot are refused on both replay entry points.
    var drain: [512]u8 = undefined;
    _ = m.takeError(&drain);
    try std.testing.expectError(qs.Error.ImmutableBuffer, ng.replayAndWait(&.{w}, &outs));
    try resExpectTakenError(res_replay_refusal);
    try std.testing.expectError(qs.Error.ImmutableBuffer, ng.replayAsync(&.{w}, &outs));
    try resExpectTakenError(res_replay_refusal);
    const small_vals = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const small = m.mlx_array_new_data(@ptrCast(&small_vals), &sh, 1, .float32);
    defer _ = m.mlx_array_free(small);
    _ = m.tinyConstSlotIdxForTest(small) orelse return error.NotTinyConst;
    try std.testing.expectError(qs.Error.ImmutableBuffer, ng.replayAndWait(&.{small}, &outs));
    try resExpectTakenError(res_replay_refusal);
    try std.testing.expectEqualSlices(f32, &small_vals, m.mlx_array_data_float32(small).?[0..4]);

    // The array's values and the file's bytes on disk are unchanged.
    try m.syncAll();
    try std.testing.expectEqualSlices(f32, &w_vals, m.mlx_array_data_float32(w).?[0..4]);
    const file_after = try fsopen.readAlloc(alloc, tmp.dir.handle, "ro.safetensors", .{ .source = .project, .max_bytes = 4096 });
    defer alloc.free(file_after);
    try std.testing.expectEqualSlices(u8, file_before, file_after);
}

test "gpu: #1259 mlx_gather single-dispatch ReplayGraph/ActiveSession count" {
    const m = quickmlx.mlx;
    defer m.shutdown();
    const s = m.gpuStream();
    const ctx = try m.getContext();

    var src_host: [4 * 6 * 5]i32 = undefined;
    for (0..4) |i| {
        for (0..6) |j| {
            for (0..5) |k| {
                src_host[(i * 6 + j) * 5 + k] = @intCast(i * 100 + j * 10 + k);
            }
        }
    }
    const src_dims = [_]c_int{ 4, 6, 5 };
    const src = m.mlx_array_new_data(&src_host, &src_dims, 3, .int32);
    defer _ = m.mlx_array_free(src);

    // 1. Real-model 3-index gather (three rank-3 int64 index arrays on int32 source): MUST be 1 GPU dispatch.
    const i0_host = [_]i64{ 0, 1, 2, -1, 1, 0 };
    const i1_host = [_]i64{ 5, 0, -2 };
    const i2_host = [_]i64{ -1, 4, 0, 1, -2, 3 };
    const idx_d3 = [_]c_int{ 1, 2, 3 };
    const idx_d3_bc = [_]c_int{ 1, 1, 3 };
    const ix0 = m.mlx_array_new_data(&i0_host, &idx_d3, 3, .int64);
    defer _ = m.mlx_array_free(ix0);
    const ix1 = m.mlx_array_new_data(&i1_host, &idx_d3_bc, 3, .int64);
    defer _ = m.mlx_array_free(ix1);
    const ix2 = m.mlx_array_new_data(&i2_host, &idx_d3, 3, .int64);
    defer _ = m.mlx_array_free(ix2);
    const vec3 = m.mlx_vector_array_new_data(&[_]m.mlx_array{ ix0, ix1, ix2 }, 3);
    defer _ = m.mlx_vector_array_free(vec3);
    const axes3 = [_]c_int{ 0, 1, 2 };
    const slice1 = [_]c_int{ 1, 1, 1 };

    {
        var arena = try ctx.createArena(1024 * 1024);
        defer arena.deinit();
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var rec_enc: qs.Encoder = .{ .vt = ctx.dev.vt, .raw = null };
        try rec_enc.attachRecorder(&graph);
        var sess: m.ActiveSession = .{ .ctx = ctx, .arena = &arena, .enc = &rec_enc, .record_only = true };
        const prev = m.beginSession(&sess);
        var out_rec = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_rec);
        {
            defer m.endSession(prev);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_gather(&out_rec, src, vec3, &axes3, 3, &slice1, 3, s));
        }
        rec_enc.end();
        try std.testing.expectEqual(@as(usize, 1), graph.cmdCount());
    }

    // 2. int8 + int16 indices: stock casts to the common dtype first. Transposed source and index: 1 dispatch.
    const n8_host = [_]i8{ -1, 0, -4, 2 };
    const n16_host = [_]i16{ -2, 3, -6, 1 };
    const n_dims = [_]c_int{ 2, 2 };
    const n8 = m.mlx_array_new_data(&n8_host, &n_dims, 2, .int8);
    defer _ = m.mlx_array_free(n8);
    const n16 = m.mlx_array_new_data(&n16_host, &n_dims, 2, .int16);
    defer _ = m.mlx_array_free(n16);
    const vec_narrow = m.mlx_vector_array_new_data(&[_]m.mlx_array{ n8, n16 }, 2);
    defer _ = m.mlx_vector_array_free(vec_narrow);
    const axes2 = [_]c_int{ 0, 1 };
    const slice_narrow = [_]c_int{ 1, 1, 5 };
    {
        var arena = try ctx.createArena(1024 * 1024);
        defer arena.deinit();
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var rec_enc: qs.Encoder = .{ .vt = ctx.dev.vt, .raw = null };
        try rec_enc.attachRecorder(&graph);
        var sess: m.ActiveSession = .{ .ctx = ctx, .arena = &arena, .enc = &rec_enc, .record_only = true };
        const prev = m.beginSession(&sess);
        var out_rec = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_rec);
        {
            defer m.endSession(prev);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_gather(&out_rec, src, vec_narrow, &axes2, 2, &slice_narrow, 3, s));
        }
        rec_enc.end();
        try std.testing.expectEqual(@as(usize, 2), graph.cmdCount()); // the cast of int8 to int16, then the gather
    }

    var src_t = m.mlx_array_new();
    defer _ = m.mlx_array_free(src_t);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&src_t, src, &[_]c_int{ 2, 0, 1 }, 3, s));
    var n8_t = m.mlx_array_new();
    defer _ = m.mlx_array_free(n8_t);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&n8_t, n8, &[_]c_int{ 1, 0 }, 2, s));
    const vec_tr = m.mlx_vector_array_new_data(&[_]m.mlx_array{n8_t}, 1);
    defer _ = m.mlx_vector_array_free(vec_tr);
    const axes1 = [_]c_int{0};
    const slice_tr = [_]c_int{ 1, 4, 6 };
    {
        var arena = try ctx.createArena(1024 * 1024);
        defer arena.deinit();
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var rec_enc: qs.Encoder = .{ .vt = ctx.dev.vt, .raw = null };
        try rec_enc.attachRecorder(&graph);
        var sess: m.ActiveSession = .{ .ctx = ctx, .arena = &arena, .enc = &rec_enc, .record_only = true };
        const prev = m.beginSession(&sess);
        var out_rec = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_rec);
        {
            defer m.endSession(prev);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_gather(&out_rec, src_t, vec_tr, &axes1, 1, &slice_tr, 3, s));
        }
        rec_enc.end();
        try std.testing.expectEqual(@as(usize, 1), graph.cmdCount());
    }
}

test "gpu: #1059 PR A managed_payload active memory matches safetensors bytes and releases on drop" {
    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // Build a multi-tensor .safetensors shard with:
    //   - `a`: 64 KiB (4 OS pages) — interior pages exist regardless of header offset
    //   - `b`: 48 KiB (3 OS pages) — adjacent multi-page sibling in the same shard
    //   - `c`: 128 B — small sibling sharing a boundary page with `a`/`b`
    const a_bytes: usize = 64 * 1024;
    const b_bytes: usize = 48 * 1024;
    const c_bytes: usize = 128;

    const a_host = try std.testing.allocator.alloc(u8, a_bytes);
    defer std.testing.allocator.free(a_host);
    const b_host = try std.testing.allocator.alloc(u8, b_bytes);
    defer std.testing.allocator.free(b_host);
    var c_host: [c_bytes]u8 = undefined;
    for (a_host, 0..) |*v, i| v.* = @truncate((i *% 31) +% 7);
    for (b_host, 0..) |*v, i| v.* = @truncate((i *% 17) +% 53);
    for (&c_host, 0..) |*v, i| v.* = @truncate((i *% 13) +% 97);

    const path_z = try std.fmt.allocPrintSentinel(std.testing.allocator, ".zig-cache/tmp/{s}/shard.safetensors", .{&tmp.sub_path}, 0);
    defer std.testing.allocator.free(path_z);
    {
        const ctx = try m.getContext();
        var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4b0b });
        defer case.deinit();

        const a_src = (try case.mlxInput("a", .uint8, &.{@intCast(a_bytes)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = a_host } })).mlx_arr.?;
        const b_src = (try case.mlxInput("b", .uint8, &.{@intCast(b_bytes)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = b_host } })).mlx_arr.?;
        const c_src = (try case.mlxInput("c", .uint8, &.{@intCast(c_bytes)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = &c_host } })).mlx_arr.?;

        const smap = m.mlx_map_string_to_array_new();
        defer _ = m.mlx_map_string_to_array_free(smap);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(smap, "a", a_src));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(smap, "b", b_src));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(smap, "c", c_src));
        const meta = m.mlx_map_string_to_string_new();
        defer _ = m.mlx_map_string_to_string_free(meta);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_string_insert(meta, "format", "pt"));

        try std.testing.expectEqual(@as(c_int, 0), m.mlx_save_safetensors(path_z.ptr, smap, meta));
        try case.finish();
    }

    // Map the saved safetensors shard read-only (`mmap(PROT_READ, MAP_PRIVATE)`) under a
    // refcounted owner mirroring `LoadMapping` (one ref per live managed array).
    const ShardOwner = struct {
        sf: quickweights.SafetensorsFile,
        refs: std.atomic.Value(usize) = .init(1),
        unmapped: std.atomic.Value(bool) = .init(false),

        fn retain(self: *@This()) void {
            _ = self.refs.fetchAdd(1, .monotonic);
        }
        fn release(self: *@This()) void {
            if (self.refs.fetchSub(1, .acq_rel) != 1) return;
            self.sf.deinit();
            self.unmapped.store(true, .release);
        }
        fn dtor(ctx: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(ctx orelse return));
            self.release();
        }
    };

    var owner: ShardOwner = .{
        .sf = try quickweights.SafetensorsFile.openHostReadOnly(std.testing.allocator, path_z),
    };
    defer if (!owner.unmapped.load(.acquire)) owner.sf.deinit();

    const a_slice = owner.sf.getBytes("a") orelse return error.TestUnexpectedResult;
    const b_slice = owner.sf.getBytes("b") orelse return error.TestUnexpectedResult;
    const c_slice = owner.sf.getBytes("c") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(a_bytes, a_slice.len);
    try std.testing.expectEqual(b_bytes, b_slice.len);
    try std.testing.expectEqual(c_bytes, c_slice.len);

    var active_before: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&active_before));

    owner.retain();
    const arr_a = m.mlx_array_new_data_managed_payload(@ptrCast(@constCast(a_slice.ptr)), &[_]c_int{@intCast(a_bytes)}, 1, .uint8, &owner, ShardOwner.dtor);
    try std.testing.expect(arr_a.ctx != null);
    owner.retain();
    const arr_b = m.mlx_array_new_data_managed_payload(@ptrCast(@constCast(b_slice.ptr)), &[_]c_int{@intCast(b_bytes)}, 1, .uint8, &owner, ShardOwner.dtor);
    try std.testing.expect(arr_b.ctx != null);
    owner.retain();
    const arr_c = m.mlx_array_new_data_managed_payload(@ptrCast(@constCast(c_slice.ptr)), &[_]c_int{@intCast(c_bytes)}, 1, .uint8, &owner, ShardOwner.dtor);
    try std.testing.expect(arr_c.ctx != null);
    // Drop loader's initial ref: 3 managed arrays now own the mapping.
    owner.release();
    try std.testing.expectEqual(@as(usize, 3), owner.refs.load(.acquire));

    // 1. Active memory after loading all 3 safetensors arrays must equal the exact tensor byte
    //    sum (matching stock MLX 0.33.0's active_memory accounting for loaded weights).
    const total_bytes = a_bytes + b_bytes + c_bytes;
    var active_loaded: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&active_loaded));
    try std.testing.expectEqual(active_before + total_bytes, active_loaded);

    // 2. Creating a `.view_of` slice of `arr_a` must NOT double-count active memory, and freeing
    //    `arr_a` while the view is still alive must keep both the mapping ref and active bytes live.
    var view_a = m.mlx_array_new();
    const starts = [_]c_int{16};
    const stops = [_]c_int{272};
    const strides = [_]c_int{1};
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&view_a, arr_a, &starts, 1, &stops, 1, &strides, 1, gs));
    var active_with_view: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&active_with_view));
    try std.testing.expectEqual(active_loaded, active_with_view);

    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_free(arr_a));
    try std.testing.expectEqual(@as(usize, 3), owner.refs.load(.acquire));
    var active_after_root_drop: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&active_after_root_drop));
    try std.testing.expectEqual(active_loaded, active_after_root_drop);
    try std.testing.expectEqualSlices(u8, a_host[16..272], m.mlx_array_data_uint8(view_a).?[0..256]);

    // 3. Dropping the last view of `arr_a` runs `ArrayBox.dropHold`: decrements active memory by
    //    exactly `a_bytes`, drops `owner.refs` to 2 (shard stays mapped), and leaves sibling
    //    tensors `b` and `c` readable with identical bits on CPU + GPU.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_free(view_a));
    try std.testing.expectEqual(@as(usize, 2), owner.refs.load(.acquire));
    try std.testing.expect(!owner.unmapped.load(.acquire));
    var active_after_a: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&active_after_a));
    try std.testing.expectEqual(active_before + b_bytes + c_bytes, active_after_a);

    try std.testing.expectEqualSlices(u8, b_host, m.mlx_array_data_uint8(arr_b).?[0..b_bytes]);
    try std.testing.expectEqualSlices(u8, &c_host, m.mlx_array_data_uint8(arr_c).?[0..c_bytes]);

    // Verify GPU reads of siblings `b` and `c` remain bit-exact after `a`'s interior madvise.
    {
        var b_copy = m.mlx_array_new();
        defer _ = m.mlx_array_free(b_copy);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&b_copy, arr_b, gs));
        var c_copy = m.mlx_array_new();
        defer _ = m.mlx_array_free(c_copy);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&c_copy, arr_c, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        try std.testing.expectEqualSlices(u8, b_host, m.mlx_array_data_uint8(b_copy).?[0..b_bytes]);
        try std.testing.expectEqualSlices(u8, &c_host, m.mlx_array_data_uint8(c_copy).?[0..c_bytes]);
    }

    // 4. Drop small sibling `c`: active memory drops by `c_bytes` and `b` stays intact.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_free(arr_c));
    try std.testing.expectEqual(@as(usize, 1), owner.refs.load(.acquire));
    var active_after_c: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&active_after_c));
    try std.testing.expectEqual(active_before + b_bytes, active_after_c);
    try std.testing.expectEqualSlices(u8, b_host, m.mlx_array_data_uint8(arr_b).?[0..b_bytes]);

    // 5. Free `arr_b` while a GPU copy from `arr_b` is in flight: active memory and mapping ref
    //    drop cleanly on completion and `b_inflight` gets bit-exact bytes.
    var b_inflight = m.mlx_array_new();
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&b_inflight, arr_b, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_free(arr_b));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    try std.testing.expectEqual(@as(usize, 0), owner.refs.load(.acquire));
    try std.testing.expect(owner.unmapped.load(.acquire));
    try std.testing.expectEqualSlices(u8, b_host, m.mlx_array_data_uint8(b_inflight).?[0..b_bytes]);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_free(b_inflight));
    var active_after_all: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&active_after_all));
    try std.testing.expectEqual(active_before, active_after_all);

    // 6. Borrowed `.managed_payload` (`dtor == null`): counts active memory on create/free
    //    and leaves caller buffer untouched.
    const borrowed = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(16384), 32768);
    defer std.testing.allocator.free(borrowed);
    for (borrowed, 0..) |*v, i| v.* = @truncate(i ^ 0x5A);
    const borrow_arr = m.mlx_array_new_data_managed_payload(borrowed.ptr, &[_]c_int{32768}, 1, .uint8, null, null);
    try std.testing.expect(borrow_arr.ctx != null);
    var active_borrowed: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&active_borrowed));
    try std.testing.expectEqual(active_before + 32768, active_borrowed);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_free(borrow_arr));
    var active_post_borrow: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&active_post_borrow));
    try std.testing.expectEqual(active_before, active_post_borrow);
    for (borrowed, 0..) |v, i| try std.testing.expectEqual(@as(u8, @truncate(i ^ 0x5A)), v);
}

test "gpu: NativeGraph replay of a verified custom kernel, then eager operations (#1341)" {
    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();
    const N: usize = 1024;
    var init_vals: [N]u32 = undefined;
    for (&init_vals, 0..) |*v, i| v.* = @intCast(i);
    const sh = [_]c_int{@intCast(N)};
    const in_names = m.mlx_vector_string_new_data(&.{"x"}, 1);
    defer _ = m.mlx_vector_string_free(in_names);
    const out_names = m.mlx_vector_string_new_data(&.{"y"}, 1);
    defer _ = m.mlx_vector_string_free(out_names);
    const cfg = m.mlx_fast_metal_kernel_config_new();
    defer _ = m.mlx_fast_metal_kernel_config_free(cfg);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sh, 1, .uint32));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(cfg, @intCast(N), 1, 1));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    const k = m.mlx_fast_metal_kernel_new("replay_then_eager_plus_one", in_names, out_names,
        \\uint i = thread_position_in_grid.x;
        \\if (i < 1024u) { y[i] = x[i] + 1u; }
    , "", true, false);
    defer _ = m.mlx_fast_metal_kernel_free(k);
    const x = m.mlx_array_new_data(&init_vals, &sh, 1, .uint32);
    defer _ = m.mlx_array_free(x);

    var ng = m.NativeGraph.init(std.testing.allocator);
    defer ng.deinit();
    try ng.beginCaptureDefault();
    const dyn_x = try ng.bindDynamic(x);
    defer _ = m.mlx_array_free(dyn_x);
    const in_v = m.mlx_vector_array_new_value(dyn_x);
    defer _ = m.mlx_vector_array_free(in_v);
    var outs = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(outs);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&outs, k, in_v, cfg, gs));
    var y = m.mlx_array_new();
    defer _ = m.mlx_array_free(y);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&y, outs, 0));
    try ng.finalizeCapture(&.{y});

    // An eager op first, so the eager encoder (and its window) is open when the graph replays.
    var a = m.mlx_array_new();
    defer _ = m.mlx_array_free(a);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&a, x, x, gs));
    var r = [_]m.mlx_array{m.mlx_array_new()};
    defer _ = m.mlx_array_free(r[0]);
    _ = try ng.replayAsync(&.{x}, &r);
    var z = m.mlx_array_new();
    defer _ = m.mlx_array_free(z);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&z, r[0], a, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const got = m.mlx_array_data_uint32(z) orelse return error.NullHostData;
    for (0..N) |i| try std.testing.expectEqual(@as(u32, @intCast(3 * i + 1)), got[i]);
}

test "gpu: #1515 exact-weight mlx_concatenate_axis charges ri_phys_footprint and returns memory on free" {
    const builtin = @import("builtin");
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    const Rusage = struct {
        extern "c" fn proc_pid_rusage(pid: std.c.pid_t, flavor: c_int, buffer: *anyopaque) c_int;
        extern "c" fn usleep(usec: c_uint) c_int;
        fn readPhysFootprintBytes() !u64 {
            var buf: [64]u64 = @splat(0);
            if (proc_pid_rusage(std.c.getpid(), 4, @ptrCast(&buf)) != 0) return error.ProcPidRusageFailed;
            // `struct rusage_info_v4.ri_phys_footprint` sits at byte offset 72 (index 9 of u64).
            return buf[9];
        }
    };
    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    // Two 64 MiB exact-weight inputs -> 128 MiB GPU-filled concatenated output.
    const part_bytes: usize = 64 * 1024 * 1024;
    const total_bytes: usize = 2 * part_bytes;
    const h0 = try std.testing.allocator.alloc(u8, part_bytes);
    defer std.testing.allocator.free(h0);
    const h1 = try std.testing.allocator.alloc(u8, part_bytes);
    defer std.testing.allocator.free(h1);
    @memset(h0, 0x33);
    @memset(h1, 0x44);

    const sh = [_]c_int{ 64 * 1024, 1024 };
    const w0 = m.mlx_array_new_data(h0.ptr, &sh, 2, .uint8);
    defer _ = m.mlx_array_free(w0);
    const w1 = m.mlx_array_new_data(h1.ptr, &sh, 2, .uint8);
    defer _ = m.mlx_array_free(w1);
    // Warm up the concat pipeline once on a tiny array and let Metal settle any transient
    // compiler scratch before sampling `phys_before`.
    {
        var t0_buf = [_]u8{ 1, 2, 3, 4 };
        const tsh = [_]c_int{4};
        const t0 = m.mlx_array_new_data(&t0_buf, &tsh, 1, .uint8);
        defer _ = m.mlx_array_free(t0);
        const tv = m.mlx_vector_array_new_data(&[_]m.mlx_array{ t0, t0 }, 2);
        defer _ = m.mlx_vector_array_free(tv);
        var tc = m.mlx_array_new();
        defer _ = m.mlx_array_free(tc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&tc, tv, 0, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(tc));
    }
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    _ = m.mlx_clear_cache();
    _ = Rusage.usleep(300_000);

    var active_before: usize = 0;
    var cache_before: usize = 0;
    _ = m.mlx_get_active_memory(&active_before);
    _ = m.mlx_get_cache_memory(&cache_before);
    const phys_before = try Rusage.readPhysFootprintBytes();

    const vec = m.mlx_vector_array_new_data(&[_]m.mlx_array{ w0, w1 }, 2);
    defer _ = m.mlx_vector_array_free(vec);
    var wcat = m.mlx_array_new();
    var freed = false;
    defer if (!freed) {
        _ = m.mlx_array_free(wcat);
    };

    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&wcat, vec, 0, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(wcat));

    // Measure BEFORE any CPU read of `wcat`: GPU-filled pages must already be charged to
    // XNU `ri_phys_footprint` (anonymous `mmap` + `NoCopy` would add ~0 bytes here).
    var active_after: usize = 0;
    var cache_after: usize = 0;
    _ = m.mlx_get_active_memory(&active_after);
    _ = m.mlx_get_cache_memory(&cache_after);
    const phys_after = try Rusage.readPhysFootprintBytes();

    try std.testing.expectEqual(total_bytes, active_after - active_before);
    try std.testing.expectEqual(cache_before, cache_after);
    try std.testing.expect(phys_after >= phys_before + 96 * 1024 * 1024);

    // Verify concatenated payload bytes.
    const cp = m.mlx_array_data_uint8(wcat).?;
    try std.testing.expectEqual(@as(u8, 0x33), cp[0]);
    try std.testing.expectEqual(@as(u8, 0x33), cp[part_bytes - 1]);
    try std.testing.expectEqual(@as(u8, 0x44), cp[part_bytes]);
    try std.testing.expectEqual(@as(u8, 0x44), cp[total_bytes - 1]);

    // Unload / free `wcat` + clear_cache (matching oMLX unload): must bypass MemPool cache,
    // commit pending `MTLResidencySet` removals, and return physical pages to macOS.
    _ = m.mlx_array_free(wcat);
    freed = true;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    _ = m.mlx_clear_cache();

    var active_post: usize = 0;
    var cache_post: usize = 0;
    _ = m.mlx_get_active_memory(&active_post);
    _ = m.mlx_get_cache_memory(&cache_post);
    try std.testing.expectEqual(active_before, active_post);
    try std.testing.expectEqual(cache_before, cache_post);

    // Metal's IOKit buffer reaper reclaims released `MTLBuffer` pages asynchronously (~100 ms)
    // once the `MTLResidencySet` removal is committed; poll up to 1.5 s.
    var phys_post = try Rusage.readPhysFootprintBytes();
    var tries: usize = 0;
    while (phys_post + 96 * 1024 * 1024 > phys_after and tries < 30) : (tries += 1) {
        _ = Rusage.usleep(50_000);
        phys_post = try Rusage.readPhysFootprintBytes();
    }
    try std.testing.expect(phys_post + 96 * 1024 * 1024 <= phys_after);
}

test "gpu: #1515 evictResident commits residency on free without clear_cache (unpooled, set_cache_limit(0), cache_limit=0)" {
    const builtin = @import("builtin");
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const Rusage = struct {
        extern "c" fn proc_pid_rusage(pid: std.c.pid_t, flavor: c_int, buffer: *anyopaque) c_int;
        extern "c" fn usleep(usec: c_uint) c_int;
        fn readPhysFootprintBytes() !u64 {
            var buf: [64]u64 = @splat(0);
            if (proc_pid_rusage(std.c.getpid(), 4, @ptrCast(&buf)) != 0) return error.ProcPidRusageFailed;
            return buf[9];
        }
        fn waitDrop(ref_bytes: u64, min_drop: u64) !u64 {
            var cur = try readPhysFootprintBytes();
            var tries: usize = 0;
            while (cur + min_drop > ref_bytes and tries < 30) : (tries += 1) {
                _ = usleep(50_000);
                cur = try readPhysFootprintBytes();
            }
            return cur;
        }
    };
    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    const part_bytes: usize = 64 * 1024 * 1024;
    const min_drop: u64 = 96 * 1024 * 1024;
    const h0 = try std.testing.allocator.alloc(u8, part_bytes);
    defer std.testing.allocator.free(h0);
    const h1 = try std.testing.allocator.alloc(u8, part_bytes);
    defer std.testing.allocator.free(h1);
    @memset(h0, 0x21);
    @memset(h1, 0x42);

    const sh = [_]c_int{ 64 * 1024, 1024 };
    const w0 = m.mlx_array_new_data(h0.ptr, &sh, 2, .uint8);
    defer _ = m.mlx_array_free(w0);
    const w1 = m.mlx_array_new_data(h1.ptr, &sh, 2, .uint8);
    defer _ = m.mlx_array_free(w1);

    // Warm concat and add pipelines once and settle transient Metal scratch.
    {
        var t0_buf = [_]u8{ 1, 2, 3, 4 };
        const tsh = [_]c_int{4};
        const t0 = m.mlx_array_new_data(&t0_buf, &tsh, 1, .uint8);
        defer _ = m.mlx_array_free(t0);
        const tv = m.mlx_vector_array_new_data(&[_]m.mlx_array{ t0, t0 }, 2);
        defer _ = m.mlx_vector_array_free(tv);
        var tc = m.mlx_array_new();
        defer _ = m.mlx_array_free(tc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&tc, tv, 0, gs));
        var ta = m.mlx_array_new();
        defer _ = m.mlx_array_free(ta);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&ta, tc, tc, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ta));
    }
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    _ = m.mlx_clear_cache();
    _ = Rusage.usleep(300_000);

    const r_q = m.runtimeQueueForTest() orelse return error.TestUnexpectedResult;
    const has_rs = qs.backend.metal.residencyStatsForTest(r_q.raw) != null;

    // Part 1: Unpooled 128 MiB exact weight buffer freed without clear_cache.
    // GpuHold.drop -> HoldContext.evictResident commits the removal synchronously on free.
    {
        const phys_before = try Rusage.readPhysFootprintBytes();
        const vec = m.mlx_vector_array_new_data(&[_]m.mlx_array{ w0, w1 }, 2);
        defer _ = m.mlx_vector_array_free(vec);
        var wcat = m.mlx_array_new();
        var freed = false;
        defer if (!freed) {
            _ = m.mlx_array_free(wcat);
        };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&wcat, vec, 0, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(wcat));
        const phys_peak = try Rusage.readPhysFootprintBytes();
        try std.testing.expect(phys_peak >= phys_before + min_drop);

        const before_free = if (has_rs) qs.backend.metal.residencyStatsForTest(r_q.raw).? else null;
        _ = m.mlx_array_free(wcat);
        freed = true;
        if (before_free) |st| {
            const after_free = qs.backend.metal.residencyStatsForTest(r_q.raw).?;
            try std.testing.expect(!after_free.dirty);
            try std.testing.expect(after_free.commits > st.commits);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));

        const phys_post = try Rusage.waitDrop(phys_peak, min_drop);
        try std.testing.expect(phys_post + min_drop <= phys_peak);
    }

    // Part 2 & 3: Pooled 128 MiB buffer under set_cache_limit(0) without ever calling clear_cache.
    var prev_limit: usize = 0;
    var limit_changed = false;
    defer if (limit_changed) {
        var restore_prev: usize = 0;
        _ = m.mlx_set_cache_limit(&restore_prev, prev_limit);
    };

    const big_sh = [_]c_int{ 128 * 1024, 1024 };
    const one_u8 = m.mlx_array_new_int(1);
    defer _ = m.mlx_array_free(one_u8);
    var one_u8_typed = m.mlx_array_new();
    defer _ = m.mlx_array_free(one_u8_typed);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&one_u8_typed, one_u8, .uint8, gs));

    // Part 2: Free pooled 128 MiB buffer (cached in MemPool), then evict via set_cache_limit(0) ONLY.
    {
        const phys_before = try Rusage.readPhysFootprintBytes();
        var filled = m.mlx_array_new();
        defer _ = m.mlx_array_free(filled);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&filled, &big_sh, 2, one_u8_typed, .uint8, gs));
        var pooled = m.mlx_array_new();
        var freed = false;
        defer if (!freed) {
            _ = m.mlx_array_free(pooled);
        };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&pooled, filled, one_u8_typed, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(pooled));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));

        const phys_peak = try Rusage.readPhysFootprintBytes();
        try std.testing.expect(phys_peak >= phys_before + min_drop);

        _ = m.mlx_array_free(pooled);
        freed = true;
        var cache_mid: usize = 0;
        _ = m.mlx_get_cache_memory(&cache_mid);
        try std.testing.expect(cache_mid >= 128 * 1024 * 1024);

        const before_limit = if (has_rs) qs.backend.metal.residencyStatsForTest(r_q.raw).? else null;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_set_cache_limit(&prev_limit, 0));
        limit_changed = true;
        var cache_post: usize = 0;
        _ = m.mlx_get_cache_memory(&cache_post);
        try std.testing.expectEqual(@as(usize, 0), cache_post);
        if (before_limit) |st| {
            const after_limit = qs.backend.metal.residencyStatsForTest(r_q.raw).?;
            try std.testing.expect(!after_limit.dirty);
            try std.testing.expect(after_limit.commits > st.commits);
        }

        const phys_post = try Rusage.waitDrop(phys_peak, min_drop);
        try std.testing.expect(phys_post + min_drop <= phys_peak);
    }

    // Part 3: While cache_limit == 0, allocate/eval/free a fresh 128 MiB pooled buffer and sync ONLY.
    {
        const phys_before = try Rusage.readPhysFootprintBytes();
        var filled = m.mlx_array_new();
        defer _ = m.mlx_array_free(filled);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&filled, &big_sh, 2, one_u8_typed, .uint8, gs));
        var pooled = m.mlx_array_new();
        var freed = false;
        defer if (!freed) {
            _ = m.mlx_array_free(pooled);
        };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&pooled, filled, one_u8_typed, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(pooled));
        const phys_peak = try Rusage.readPhysFootprintBytes();
        try std.testing.expect(phys_peak >= phys_before + min_drop);

        const before_free = if (has_rs) qs.backend.metal.residencyStatsForTest(r_q.raw).? else null;
        _ = m.mlx_array_free(pooled);
        freed = true;
        var cache_post: usize = 0;
        _ = m.mlx_get_cache_memory(&cache_post);
        try std.testing.expectEqual(@as(usize, 0), cache_post);
        if (before_free) |st| {
            const after_free = qs.backend.metal.residencyStatsForTest(r_q.raw).?;
            try std.testing.expect(!after_free.dirty);
            try std.testing.expect(after_free.commits > st.commits);
        }

        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const phys_post = try Rusage.waitDrop(phys_peak, min_drop);
        try std.testing.expect(phys_post + min_drop <= phys_peak);
    }
}
