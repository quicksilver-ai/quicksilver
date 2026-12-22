//! Buffer pools, Metal residency (#528, rev3.0) and teardown r3 lifetime tests.
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_operands");
const common = @import("common.zig");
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

test "gpu: SlabPool warmBufferPool (16 MiB), budget=0 no-op, and immediate from_pool hits" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var pool = try qs.SlabPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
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
    var held: [warmed_classes.len]qs.PooledBuf = undefined;
    var held_n: usize = 0;
    errdefer {
        for (held[0..held_n]) |pb| pool.release(pb);
    }

    for (warmed_classes, 0..) |sz, i| {
        const pb = if ((i & 1) == 0) try pool.acquire(sz) else try pool.acquireForGpu(sz);
        try std.testing.expect(pb.from_pool);
        try std.testing.expectEqual(sz, pb.capacity);
        if (pb.buf.ptr) |p| {
            // Pages were pre-faulted and zero-initialized on unified memory.
            try std.testing.expectEqual(@as(u8, 0), p[0]);
            try std.testing.expectEqual(@as(u8, 0), p[pb.buf.len - 1]);
        }
        held[held_n] = pb;
        held_n += 1;
    }

    for (held[0..held_n]) |pb| pool.release(pb);
    try std.testing.expectEqual(warmed, pool.pooledBytes());

    pool.clearCache();
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());
}

test "gpu: SlabPool custom warmSpecs respects counts, budget, and cache limit" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var pool = try qs.SlabPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer pool.deinit();

    const specs = [_]qs.SlabPool.WarmSpec{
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
    var capped = try qs.SlabPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer capped.deinit();
    _ = capped.setCacheLimit(3 * 1024 * 1024);
    const cap_specs = [_]qs.SlabPool.WarmSpec{
        .{ .bytes = 1 * 1024 * 1024, .count = 5 },
    };
    const cap_warmed = capped.warmSpecs(&cap_specs, 8 * 1024 * 1024);
    try std.testing.expectEqual(@as(usize, 3 * 1024 * 1024), cap_warmed);
    try std.testing.expectEqual(@as(usize, 3 * 1024 * 1024), capped.pooledBytes());
}

test "gpu: mlx prewarmPool, prewarmPoolSpecs, and qs_mlx_prewarm_pool C-ABI entrypoint" {
    const m = qs.mlx;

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

test "gpu: Wave 20 SlabPool purge-on-evict, hold-based backpressure, and residency commit" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var pool = try qs.SlabPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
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
        pool: *qs.SlabPool,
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
    var topup = try qs.SlabPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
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
    const m = qs.mlx;
    m.makeArrayResident(.{ .ctx = null });
    var arr = m.mlx_array_new();
    defer _ = m.mlx_array_free(arr);
    m.makeArrayResident(arr); // empty ArrayBox
    const sh = [_]c_int{ 64 };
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
    var pool = try qs.SlabPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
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
    const m = qs.mlx;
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
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.slice_update_contract, .update, .vec16),
            .stride_align = 4,
        });
        const src = try case.mlxInput("src", .float32, &.{ d.UB, d.UH, d.US, d.UD }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.slice_update_contract, .update, .vec16),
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

    // B=256 truly non-contiguous strided fast path (transposed 4x2 -> 2x4, strides [1, 4],
    // pinning `io += idx * in_strides[d]` in `qs_elem_reduce_tile.qk.hpp:31`).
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
    const m = qs.mlx;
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
    const m = qs.mlx;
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

    var pool = try qs.pool.SlabPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer pool.deinit();

    const pb = try pool.acquireForGpu(16 * 1024);
    defer pool.release(pb);

    const info = qs.backend.metal.bufferTrackingInfoForTest(pb.buf.raw) orelse return error.MissingTrackingProbe;
    try std.testing.expect(!info.is_untracked);
    try std.testing.expect(!info.has_heap);
}

test "gpu: residency rev3.0 T1b (B1) and T2/Rule 2 (G015): mlx_empty stays idle, timeline reuses immediately at CPU 0, foreign CB blocks reuse" {
    const m = qs.mlx;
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
        defer if (in_v.ctx != null) { _ = m.mlx_vector_array_free(in_v); };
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
    const m = qs.mlx;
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

    const m = qs.mlx;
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
    const m = qs.mlx;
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
        defer if (outs_x.ctx != null) { _ = m.mlx_vector_array_free(outs_x); };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&outs_x, write_k, in_a, cfg, gs));
        var x = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&x, outs_x, 0));
        const x_raw = m.arrayTensorForTest(x).?.mtlBuf().?;

        var in_x = m.mlx_vector_array_new_value(x);
        defer if (in_x.ctx != null) { _ = m.mlx_vector_array_free(in_x); };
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
    const m = qs.mlx;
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
    const m = qs.mlx;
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
    const m = qs.mlx;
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
    const m = qs.mlx;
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
    const m = qs.mlx;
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
    const m = qs.mlx;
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
    const m = qs.mlx;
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
        if (comptime qs.custom_kernel.VERIFY_READONLY_INPUTS) {
            try std.testing.expectEqual(@as(c_int, -1), rc);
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

test "gpu: SlabPool registers > 768 MiB buffer in MTLResidencySet" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var pool = try qs.SlabPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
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
    const m = qs.mlx;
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
    const m = qs.mlx;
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
        defer if (outs.ctx != null) { _ = m.mlx_vector_array_free(outs); };
        try std.testing.expectEqual(@as(c_int, -1), m.mlx_fast_metal_kernel_apply(&outs, inplace_k, in_v, cfg, gs));
        var ebuf: [128]u8 = undefined;
        try std.testing.expectEqualStrings("ImmutableBuffer", m.takeError(&ebuf) orelse "");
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
        defer if (outs.ctx != null) { _ = m.mlx_vector_array_free(outs); };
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
        defer if (outs.ctx != null) { _ = m.mlx_vector_array_free(outs); };
        try std.testing.expectEqual(@as(c_int, -1), m.mlx_fast_metal_kernel_apply(&outs, inplace_k, in_v, tiny_cfg, gs));
        var ebuf: [128]u8 = undefined;
        try std.testing.expectEqualStrings("ImmutableBuffer", m.takeError(&ebuf) orelse "");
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
        defer if (outs.ctx != null) { _ = m.mlx_vector_array_free(outs); };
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
        defer if (outs.ctx != null) { _ = m.mlx_vector_array_free(outs); };
        try std.testing.expectEqual(@as(c_int, -1), m.mlx_fast_metal_kernel_apply(&outs, inplace_k, in_v, cfg, gs));
        var ebuf: [128]u8 = undefined;
        try std.testing.expectEqualStrings("SharedBufferAlias", m.takeError(&ebuf) orelse "");
    }
    {
        // `.view_of` child while parent is still alive triggers `SharedBufferAlias`; once parent
        // is freed, the sole-owning view passes validation cleanly.
        const parent = m.mlx_array_new_data(dst_vals.ptr, &sh, 1, .float32);
        var parent_freed = false;
        defer if (!parent_freed) { _ = m.mlx_array_free(parent); };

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
        defer if (outs.ctx != null) { _ = m.mlx_vector_array_free(outs); };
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
    const m = qs.mlx;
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
                    _ = m.mlx_array_free(tmp); // sits idle & resident in SlabPool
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
    const m = qs.mlx;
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

    // 3. Probe-vs-queue agreement on `qs.mlx` Runtime.
    {
        const m = qs.mlx;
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
    const m = qs.mlx;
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
    const m = qs.mlx;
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

        // Open capture finalizeCapture must fail closed and unwind tls_session.
        try std.testing.expectError(qs.Error.UnsupportedOperation, ng2.finalizeCapture(&.{sum}));
        try std.testing.expect(m.currentSession() == null);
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
    const m = qs.mlx;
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
    const m = qs.mlx;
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
