//! Runtime, command buffers and graphs (CustomKernel, ReplayGraph, NativeGraph, NativeDirectSession, barriers, #481/#392 checks).
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const quickllm = @import("quickllm");
const quickmlx = @import("quickmlx");
const test_operands = @import("qs_test_support").test_operands;
const common = @import("qs_test_support").gpu_common;
const requireResidencySets = common.requireResidencySets;

/// `scripts/ci/gpu_test_runner.zig` calls this before each test. The first `mlx_*` error of the process
/// stays until it is taken, so without this a test can read the message of an earlier one.
export fn qs_gpu_test_before_each() void {
    quickmlx.mlx.dropLatchedErrorUnless(false);
}

fn leaveAnError() !void {
    try std.testing.expect(!quickmlx.mlx.errorPending());
    quickmlx.mlx.latchErrorForTest("left by an earlier test");
    try std.testing.expect(quickmlx.mlx.errorPending());
}

// Each of the two leaves an error, so the second one that runs fails if the runner does not drop it.
test "gpu: a stored error does not reach the next test (1 of 2)" {
    try leaveAnError();
}

test "gpu: a stored error does not reach the next test (2 of 2)" {
    try leaveAnError();
}

test "gpu: CustomKernel (MLX-compatible body + template + shape_infos) & ReplayGraph + SharedEvent" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const a = try arena.allocTensor(&.{ 1, 256 }, .float32);
    const b = try arena.allocTensor(&.{ 1, 256 }, .float32);
    const out1 = try arena.allocTensor(&.{ 1, 256 }, .float32);
    const out2 = try arena.allocTensor(&.{ 1, 256 }, .float32);

    for (a.hostSlice(f32).?, 0..) |*v, i| v.* = @floatFromInt(i);
    for (b.hostSlice(f32).?, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.5 + 1.0;

    const desc: quickmlx.custom_kernel.KernelDesc = .{
        .name = "axpby_test",
        .input_names = &.{ "a", "b" },
        .output_names = &.{"out"},
        .source =
        \\  const uint tid = thread_position_in_grid.x;
        \\  const uint N = uint(a_shape[1]);
        \\  if (tid < N) {
        \\    out[tid] = float(SCALE_INT) * a[tid] + b[tid];
        \\  }
        ,
    };

    var ev = try ctx.dev.createSharedEvent();
    defer ev.deinit();

    // Direct CustomKernel dispatch with SharedEvent signal (value 1).
    // Under `-Dverify-readonly-inputs`, direct dispatch on a caller-owned live encoder is refused;
    // exercise that refusal and record into a ReplayGraph for verified execution.
    if (comptime qs.verify_readonly.VERIFY_READONLY_INPUTS) {
        {
            var cb_refuse = try ctx.beginCommandBuffer(true);
            defer cb_refuse.release();
            var enc_refuse = try cb_refuse.beginCompute();
            try std.testing.expectError(
                qs.Error.UnsupportedOperation,
                quickmlx.custom_kernel.dispatch(
                    std.testing.allocator,
                    ctx.dev,
                    &ctx.pipelines,
                    &enc_refuse,
                    desc,
                    &.{ a, b },
                    &.{out1},
                    &.{.{ .name = "SCALE_INT", .value = .{ .int = 3 } }},
                    .{ 256, 1, 1 },
                    .{ 64, 1, 1 },
                ),
            );
            enc_refuse.end();
        }
        var g1 = qs.ReplayGraph.init(std.testing.allocator);
        defer g1.deinit();
        var rec: qs.Encoder = .{ .vt = ctx.dev.vt, .raw = null };
        try rec.attachRecorder(&g1);
        try quickmlx.custom_kernel.dispatch(
            std.testing.allocator,
            ctx.dev,
            &ctx.pipelines,
            &rec,
            desc,
            &.{ a, b },
            &.{out1},
            &.{.{ .name = "SCALE_INT", .value = .{ .int = 3 } }},
            .{ 256, 1, 1 },
            .{ 64, 1, 1 },
        );
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        if (a.owner) |own| try cb.addGraphHold(own);
        var enc = try cb.beginCompute();
        try g1.replay(&enc, &.{});
        enc.end();
        try cb.signalSharedEvent(ev, 1);
        _ = try cb.commitAndWait();
    } else {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try quickmlx.custom_kernel.dispatch(
            std.testing.allocator,
            ctx.dev,
            &ctx.pipelines,
            &enc,
            desc,
            &.{ a, b },
            &.{out1},
            &.{.{ .name = "SCALE_INT", .value = .{ .int = 3 } }},
            .{ 256, 1, 1 },
            .{ 64, 1, 1 },
        );
        enc.end();
        try cb.signalSharedEvent(ev, 1);
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(@as(u64, 1), ev.signaledValue());

    // Now test ReplayGraph waiting on SharedEvent=1 and signaling SharedEvent=2 with patched output!
    var gen = try quickmlx.custom_kernel.generateSource(
        std.testing.allocator,
        desc,
        &.{ a, b },
        &.{out1},
        &.{.{ .name = "SCALE_INT", .value = .{ .int = 3 } }},
    );
    defer gen.deinit(std.testing.allocator);
    const pso = try quickmlx.custom_kernel.compileGenerated(ctx.dev, &ctx.pipelines, &gen, .fast);

    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();
    var cmd = graph.beginCmd();
    try cmd.bindTensor(0, a);
    try cmd.bindBytes(1, std.mem.sliceAsBytes(a.shape[0..2]));
    try cmd.bindTensor(2, b);
    try cmd.bindPatchSlot(3, 0); // patched output tensor!
    try cmd.finish(pso, .{ 256, 1, 1 }, .{ 64, 1, 1 }, false, false);

    {
        var cb = try ctx.beginCommandBuffer(true);
        try cb.waitSharedEvent(ev, 1);
        var enc = try cb.beginCompute();
        try graph.replay(&enc, &.{out2});
        enc.end();
        try cb.signalSharedEvent(ev, 2);
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(@as(u64, 2), ev.signaledValue());

    const o1 = out1.hostSlice(f32).?;
    const o2 = out2.hostSlice(f32).?;
    for (0..256) |i| {
        const exp: f32 = 3.0 * @as(f32, @floatFromInt(i)) + (@as(f32, @floatFromInt(i)) * 0.5 + 1.0);
        try std.testing.expectEqual(exp, o1[i]);
        try std.testing.expectEqual(o1[i], o2[i]);
    }
}

test "gpu: Lane D1 (16-entry epoch ring, NativeDirectSession, NativeGraph, mlx_slice_update_inplace, TinyConstRing, takeAxisVec16Bf16)" {
    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1. TinyConstRing: permanent constant survives >512 ephemeral allocations; values match 0-ULP.
    const perm_vals = [_]i32{ 42, -7, 1337, 99 };
    const perm_sh = [_]c_int{4};
    const perm_arr = m.mlx_array_new_data(@ptrCast(&perm_vals), &perm_sh, 1, .int32);
    defer _ = m.mlx_array_free(perm_arr);
    for (0..512) |iter| {
        const tmp_v = [_]i32{ @intCast(iter), @intCast(iter + 1) };
        const tmp_sh = [_]c_int{2};
        const tmp = m.mlx_array_new_data(@ptrCast(&tmp_v), &tmp_sh, 1, .int32);
        try std.testing.expectEqual(@as(i32, @intCast(iter)), m.mlx_array_data_int32(tmp).?[0]);
        _ = m.mlx_array_free(tmp);
    }
    try std.testing.expectEqualSlices(i32, &perm_vals, m.mlx_array_data_int32(perm_arr).?[0..4]);

    // 2. Vectorized `qs_take_axis_vec16_bf16`: 3D PLE gather `[V=16, L=4, D=256]` with uint32 & int32 (neg wrap) ids.
    {
        var ctx = try qs.Context.init(std.testing.allocator);
        defer ctx.deinit();
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_0800 });
        defer case.deinit();

        const d = try case.dims(.{ .V = 16, .L = 3, .D = 256, .M = 4 });
        const ple_op = try case.mlxInput("ple_tbl", .bfloat16, &.{ d.V, d.L, d.D }, .{ .layout = .packed_no_contract });
        const ids_i32_vals = [_]i32{ 0, 5, -1, 12 }; // -1 wraps to 15
        const ids_i32_op = try case.mlxInput("ids_i32", .int32, &.{d.M}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i32 = &ids_i32_vals },
        });
        const ids_u32_vals = [_]u32{ 0, 5, 15, 12 };
        const ids_u32_op = try case.mlxInput("ids_u32", .uint32, &.{d.M}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = &ids_u32_vals },
        });

        var ple_out_i = m.mlx_array_new();
        defer _ = m.mlx_array_free(ple_out_i);
        var ple_out_u = m.mlx_array_new();
        defer _ = m.mlx_array_free(ple_out_u);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_axis(&ple_out_i, ple_op.mlx_arr.?, ids_i32_op.mlx_arr.?, 0, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_axis(&ple_out_u, ple_op.mlx_arr.?, ids_u32_op.mlx_arr.?, 0, s));

        const pi = m.mlx_array_data_bfloat16(ple_out_i).?;
        const pu = m.mlx_array_data_bfloat16(ple_out_u).?;
        const ple_log = try ple_op.logical(u16);
        const l_u: usize = @intCast(d.L);
        const d_u: usize = @intCast(d.D);
        const m_u: usize = @intCast(d.M);
        const row_elems = l_u * d_u;
        try std.testing.expectEqualSlices(u16, pi[0 .. m_u * row_elems], pu[0 .. m_u * row_elems]);
        for (ids_u32_vals, 0..) |row_u, m_i| {
            const exp_row = ple_log[row_u * row_elems ..][0..row_elems];
            const got_row = pi[m_i * row_elems ..][0..row_elems];
            try std.testing.expectEqualSlices(u16, exp_row, got_row);
        }
        try case.finish();
    }

    // 3. Fast in-place slice update (`mlx_slice_update_inplace` -> `qs_kv_append_bf16`):
    //    multi-batch 4D padded KV cache `[B=2, H=3, CAP=11, D=256]` bf16 with `dst_ss > D`,
    //    `dst_sh > CAP * dst_ss`, `dst_sb > H * dst_sh`, non-zero offset, and non-zero step.
    {
        var ctx = try qs.Context.init(std.testing.allocator);
        defer ctx.deinit();
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_0801 });
        defer case.deinit();

        const d = try case.dims(.{ .B = 3, .H = 5, .CAP = 11, .S_new = 4, .D = 256 });
        const step: i32 = try case.offset("kv_step", 1, d.CAP - d.S_new);
        const kv_op = try case.mlxInput("kv", .bfloat16, &.{ d.B, d.H, d.CAP, d.D }, .{});
        const upd_op = try case.mlxInput("upd", .bfloat16, &.{ d.B, d.H, d.S_new, d.D }, .{});

        const kv_cache = kv_op.mlx_arr.?;
        const kv_buf_before = (try m.asTensor(kv_cache)).mtlBuf();

        // `.kv_append` fast path requires full B/H/D match, so only axis 2 (`step`) has shape freedom.
        const st4 = [_]c_int{ 0, 0, @intCast(step), 0 };
        const sp4 = [_]c_int{ @intCast(d.B), @intCast(d.H), @intCast(step + d.S_new), @intCast(d.D) };
        const sr4 = [_]c_int{ 1, 1, 1, 1 };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(kv_cache, upd_op.mlx_arr.?, &st4, 4, &sp4, 4, &sr4, 4, s));
        // Must mutate the exact same underlying GPU buffer in place!
        try std.testing.expectEqual(kv_buf_before, (try m.asTensor(kv_cache)).mtlBuf());

        // Generic multi-axis sub-slice update on the same buffer with non-zero `case.offset` on all 4 axes.
        const ds = try case.dimsAllow(.{ .Bs = 1, .Hs = 2, .Ss = 3, .Ds = 64 }, .{ .one = &.{.Bs} });
        const b0: i32 = try case.offset("sub_b", 1, d.B - ds.Bs);
        const h0: i32 = try case.offset("sub_h", 1, d.H - ds.Hs);
        const s0: i32 = try case.offset("sub_s", 1, d.CAP - ds.Ss);
        const d0: i32 = try case.offset("sub_d", 1, d.D - ds.Ds);
        const sub_op = try case.mlxInput("sub", .bfloat16, &.{ ds.Bs, ds.Hs, ds.Ss, ds.Ds }, .{});
        const sub_st = [_]c_int{ @intCast(b0), @intCast(h0), @intCast(s0), @intCast(d0) };
        const sub_sp = [_]c_int{ @intCast(b0 + ds.Bs), @intCast(h0 + ds.Hs), @intCast(s0 + ds.Ss), @intCast(d0 + ds.Ds) };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(kv_cache, sub_op.mlx_arr.?, &sub_st, 4, &sub_sp, 4, &sr4, 4, s));
        try std.testing.expectEqual(kv_buf_before, (try m.asTensor(kv_cache)).mtlBuf());

        var kv_mat = m.mlx_array_new();
        defer _ = m.mlx_array_free(kv_mat);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&kv_mat, kv_cache, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(kv_mat));
        const kv_ptr = m.mlx_array_data_bfloat16(kv_mat).?;

        const kv_init = try kv_op.logical(u16);
        const upd_log = try upd_op.logical(u16);
        const sub_log = try sub_op.logical(u16);
        const b_u: usize = @intCast(d.B);
        const h_u: usize = @intCast(d.H);
        const cap_u: usize = @intCast(d.CAP);
        const snew_u: usize = @intCast(d.S_new);
        const d_u: usize = @intCast(d.D);
        const step_u: usize = @intCast(step);
        const b0_u: usize = @intCast(b0);
        const h0_u: usize = @intCast(h0);
        const s0_u: usize = @intCast(s0);
        const d0_u: usize = @intCast(d0);
        const hs_u: usize = @intCast(ds.Hs);
        const ss_u: usize = @intCast(ds.Ss);
        const ds_u: usize = @intCast(ds.Ds);
        for (0..b_u) |bi| {
            for (0..h_u) |hi| {
                for (0..cap_u) |t_i| {
                    const row_base = ((bi * h_u + hi) * cap_u + t_i) * d_u;
                    for (0..d_u) |di| {
                        const in_sub = bi >= b0_u and bi < b0_u + @as(usize, @intCast(ds.Bs)) and
                            hi >= h0_u and hi < h0_u + hs_u and
                            t_i >= s0_u and t_i < s0_u + ss_u and
                            di >= d0_u and di < d0_u + ds_u;
                        const want = if (in_sub)
                            sub_log[(((bi - b0_u) * hs_u + (hi - h0_u)) * ss_u + (t_i - s0_u)) * ds_u + (di - d0_u)]
                        else if (t_i >= step_u and t_i < step_u + snew_u)
                            upd_log[((bi * h_u + hi) * snew_u + (t_i - step_u)) * d_u + di]
                        else
                            kv_init[row_base + di];
                        try std.testing.expectEqual(want, kv_ptr[row_base + di]);
                    }
                }
            }
        }
        try case.finish();
    }

    // 4. NativeDirectSession + 16-entry Epoch Ring wrap-around (18 async sessions) + targeted waitForEpoch.
    var ctx_ng = try qs.Context.init(std.testing.allocator);
    defer ctx_ng.deinit();
    var case_ng = try test_operands.Case.init(&ctx_ng, std.testing.allocator, .{ .seed = 0x5d9a_0802 });
    defer case_ng.deinit();

    const d_ng = try case_ng.dims(.{ .M = 4, .D = 256 });
    const a_op = try case_ng.mlxInput("a", .bfloat16, &.{ d_ng.M, d_ng.D }, .{ .layout = .packed_no_contract });
    const a_arr = a_op.mlx_arr.?;
    const a_log = try a_op.logical(u16);

    var ep_first: m.RuntimeEpoch = .none;
    var first_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(first_out);
    for (0..18) |round| {
        var ds = m.NativeDirectSession.init();
        defer ds.deinit();
        try ds.begin(null);
        var sum_a = m.mlx_array_new();
        defer _ = m.mlx_array_free(sum_a);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&sum_a, a_arr, a_arr, s));
        const ep = try ds.commitAsync();
        if (round == 0) {
            ep_first = ep;
            _ = m.mlx_array_set(&first_out, sum_a);
        } else if (round == 1) {
            // Waiting on round 0's epoch waits ONLY on ep_first without blocking on round 1!
            try m.waitForEpoch(ep_first);
            try std.testing.expectEqual(
                qs.f32ToBf16(qs.bf16ToF32(a_log[0]) * 2.0),
                m.mlx_array_data_bfloat16(first_out).?[0],
            );
        }
    }
    try m.syncAll();

    // 5. Record-only NativeGraph (concurrent scheduling + arena compaction + live dynamic patch bindings).
    const w_op = try case_ng.mlxInput("w", .bfloat16, &.{d_ng.D}, .{ .layout = .packed_no_contract });
    const w_arr = w_op.mlx_arr.?;

    var ng = m.NativeGraph.init(std.testing.allocator);
    defer ng.deinit();
    try ng.beginCapture(16 * 1024 * 1024, 64 * 1024);
    const dyn_x = try ng.bindDynamic(a_arr);
    defer _ = m.mlx_array_free(dyn_x);

    // Parallel independent branches (br1, br2) + join -> concurrent scheduling collapses waves!
    var br1 = m.mlx_array_new();
    defer _ = m.mlx_array_free(br1);
    var br2 = m.mlx_array_new();
    defer _ = m.mlx_array_free(br2);
    var joined = m.mlx_array_new();
    defer _ = m.mlx_array_free(joined);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&br1, dyn_x, w_arr, 1e-6, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&br2, dyn_x, dyn_x, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&joined, br1, br2, s));
    try ng.finalizeCapture(&.{joined});

    try std.testing.expect(ng.isFinalized());
    try std.testing.expectEqual(@as(usize, 3), ng.cmdCount());
    try std.testing.expect(ng.waveCount() <= 2); // br1 & br2 scheduled concurrently in wave 0, joined in wave 1!

    // Replay with a DIFFERENT live input tensor (`b_arr`) and compare 0-ULP against NativeDirectSession!
    const b_op = try case_ng.mlxInput("b", .bfloat16, &.{ d_ng.M, d_ng.D }, .{ .layout = .packed_no_contract });
    const b_arr = b_op.mlx_arr.?;

    var ng_outs = [_]m.mlx_array{m.mlx_array_new()};
    defer _ = m.mlx_array_free(ng_outs[0]);
    _ = try ng.replayAndWait(&.{b_arr}, &ng_outs);

    var ref_ds = m.NativeDirectSession.init();
    defer ref_ds.deinit();
    try ref_ds.begin(null);
    var r_br1 = m.mlx_array_new();
    defer _ = m.mlx_array_free(r_br1);
    var r_br2 = m.mlx_array_new();
    defer _ = m.mlx_array_free(r_br2);
    var r_joined = m.mlx_array_new();
    defer _ = m.mlx_array_free(r_joined);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&r_br1, b_arr, w_arr, 1e-6, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&r_br2, b_arr, b_arr, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&r_joined, r_br1, r_br2, s));
    _ = try ref_ds.commitAndWait();

    try std.testing.expectEqualSlices(
        u16,
        m.mlx_array_data_bfloat16(r_joined).?[0 .. 4 * 256],
        m.mlx_array_data_bfloat16(ng_outs[0]).?[0 .. 4 * 256],
    );

    // 6. Verify non-recordable host readback during NativeGraph capture cleanly fails to fallback.
    var bad_ng = m.NativeGraph.init(std.testing.allocator);
    defer bad_ng.deinit();
    try bad_ng.beginCapture(4 * 1024 * 1024, 64 * 1024);
    const dyn_bad = try bad_ng.bindDynamic(a_arr);
    defer _ = m.mlx_array_free(dyn_bad);
    var tmp_bad = m.mlx_array_new();
    defer _ = m.mlx_array_free(tmp_bad);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&tmp_bad, dyn_bad, dyn_bad, s));
    _ = m.mlx_array_data_bfloat16(tmp_bad); // host readback of GPU arena tensor -> non-recordable!
    try std.testing.expectError(qs.Error.UnsupportedOperation, bad_ng.finalizeCapture(&.{tmp_bad}));
    try case_ng.finish();
}

test "gpu: Wave 3B ConcurrentBarrierTracker RAW/WAW/WAR + concatAxis vec16 + mlx_full/mlx_pad + ensureHostReadable 0-ULP vs serial" {
    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_0901 });
    defer case.deinit();

    // Distinct dims across all ops: R=6, H=64, U_r=2, U_c=40, concat A=48 != B=80 != C=32.
    const d = try case.dims(.{ .R = 6, .H = 64, .U_r = 2, .U_c = 40, .A = 48, .B = 80, .C = 32 });
    const R: usize = @intCast(d.R);
    const H: usize = @intCast(d.H);
    const U_r: usize = @intCast(d.U_r);
    const U_c: usize = @intCast(d.U_c);
    const A: usize = @intCast(d.A);
    const B_cat: usize = @intCast(d.B);
    const C_cat: usize = @intCast(d.C);
    const pad_lo_c: usize = 4;
    const pad_hi_c: usize = 4;
    const n_elems: usize = R * H;
    const pad_w: usize = H + pad_lo_c + pad_hi_c;
    const pad_elems: usize = R * pad_w;
    const cat2_w: usize = A + B_cat;
    const cat3_w: usize = A + B_cat + C_cat;
    const cat2_elems: usize = R * cat2_w;
    const cat3_elems: usize = R * cat3_w;

    const x_op = try case.mlxInput("x", .bfloat16, &.{ d.R, d.H }, .{});
    const y_op = try case.mlxInput("y", .bfloat16, &.{ d.R, d.H }, .{});
    const w_op = try case.mlxInput("w", .bfloat16, &.{d.H}, .{});
    const upd1_op = try case.mlxInput("upd1", .bfloat16, &.{ d.U_r, d.U_c }, .{});
    const upd2_op = try case.mlxInput("upd2", .bfloat16, &.{ d.U_r, d.U_c }, .{});

    const cat_a_op = try case.mlxInput("cat_a", .bfloat16, &.{ d.R, d.A }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.concat_axis2_contract, .a, .scalar),
    });
    const cat_b_op = try case.mlxInput("cat_b", .bfloat16, &.{ d.R, d.B }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.concat_axis2_contract, .b, .scalar),
    });
    const cat_c_op = try case.mlxInput("cat_c", .bfloat16, &.{ d.R, d.C }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.concat_axis2_contract, .a, .scalar),
    });

    // Seed non-zero starts on BOTH row and col axes while keeping an overlapping WAW region.
    const row_a: i32 = try case.offset("mut_row_a", 1, d.R - d.U_r - 1);
    const row_b: i32 = row_a + 1;
    const col_a: i32 = try case.offset("mut_col_a", 1, d.H - d.U_c - 8);
    const col_b: i32 = col_a + try case.offset("mut_col_d", 1, 8);

    const RunResult = struct {
        joined: []u16,
        snap_before_mut: []u16,
        mut_final: []u16,
        concat2: []u16,
        concat3: []u16,
        padded: []u16,
        mid_read_elem0: u16,
        barriers: u32,
        dispatches: u32,

        fn deinit(self: @This(), alloc: std.mem.Allocator) void {
            alloc.free(self.joined);
            alloc.free(self.snap_before_mut);
            alloc.free(self.mut_final);
            alloc.free(self.concat2);
            alloc.free(self.concat3);
            alloc.free(self.padded);
        }
    };

    const Runner = struct {
        fn run(
            alloc: std.mem.Allocator,
            concurrent_mode: bool,
            xa: m.mlx_array,
            ya: m.mlx_array,
            wa: m.mlx_array,
            upd_a: m.mlx_array,
            upd_b: m.mlx_array,
            ca: m.mlx_array,
            cb: m.mlx_array,
            cc: m.mlx_array,
            fill_val: m.mlx_array,
            pad_val: m.mlx_array,
            r_dim: i32,
            h_dim: i32,
            ur_dim: i32,
            uc_dim: i32,
            ra: i32,
            rb: i32,
            cola: i32,
            colb: i32,
            plo: i32,
            phi: i32,
            c2_n: usize,
            c3_n: usize,
            st: m.mlx_stream,
        ) !RunResult {
            try m.syncAll();

            var ds = m.NativeDirectSession.init();
            defer ds.deinit();
            try ds.beginWithOptions(null, concurrent_mode);
            try std.testing.expectEqual(concurrent_mode, ds.isConcurrent());

            // 1. Four independent parallel dispatches (zero barriers between them in concurrent mode!).
            var br1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(br1);
            var br2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(br2);
            var br3 = m.mlx_array_new();
            defer _ = m.mlx_array_free(br3);
            var br4 = m.mlx_array_new();
            defer _ = m.mlx_array_free(br4);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&br1, xa, wa, 1e-6, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&br2, xa, ya, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&br3, xa, ya, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&br4, ya, wa, 1e-6, st));

            // 2. RAW dependency chain merging all 4 parallel branches.
            var j12 = m.mlx_array_new();
            defer _ = m.mlx_array_free(j12);
            var j34 = m.mlx_array_new();
            defer _ = m.mlx_array_free(j34);
            var joined = m.mlx_array_new();
            defer _ = m.mlx_array_free(joined);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&j12, br1, br2, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&j34, br3, br4, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&joined, j12, j34, st));

            // 3. WAR + WAW hazard sequence: copy `mut_buf` -> `snap` (READ), then in-place mutate
            //    overlapping tiles twice (WRITE after READ, then WRITE after WRITE) at seeded starts.
            var mut_buf = m.mlx_array_new();
            defer _ = m.mlx_array_free(mut_buf);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&mut_buf, joined, st));

            var snap = m.mlx_array_new();
            defer _ = m.mlx_array_free(snap);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&snap, mut_buf, br1, st));

            const st_a = [_]c_int{ @intCast(ra), @intCast(cola) };
            const sp_a = [_]c_int{ @intCast(ra + ur_dim), @intCast(cola + uc_dim) };
            const st_b = [_]c_int{ @intCast(rb), @intCast(colb) };
            const sp_b = [_]c_int{ @intCast(rb + ur_dim), @intCast(colb + uc_dim) };
            const sr2 = [_]c_int{ 1, 1 };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(mut_buf, upd_a, &st_a, 2, &sp_a, 2, &sr2, 2, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(mut_buf, upd_b, &st_b, 2, &sp_b, 2, &sr2, 2, st));

            // 4. `mlx_concatenate_axis` with distinct widths `A != B != C`.
            var c2_items = [_]m.mlx_array{ ca, cb };
            const c2_vec = m.mlx_vector_array_new_data(&c2_items, 2);
            defer _ = m.mlx_vector_array_free(c2_vec);
            var concat2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(concat2);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&concat2, c2_vec, 1, st));

            var c3_items = [_]m.mlx_array{ ca, cb, cc };
            const c3_vec = m.mlx_vector_array_new_data(&c3_items, 3);
            defer _ = m.mlx_vector_array_free(c3_vec);
            var concat3 = m.mlx_array_new();
            defer _ = m.mlx_array_free(concat3);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&concat3, c3_vec, 1, st));

            // 5. `mlx_full` and `mlx_pad` with host f32 scalar converted to bf16 on CPU inside session.
            const full_sh = [_]c_int{ @intCast(r_dim), @intCast(h_dim) };
            var filled = m.mlx_array_new();
            defer _ = m.mlx_array_free(filled);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&filled, &full_sh, 2, fill_val, .bfloat16, st));

            const pad_axes = [_]c_int{1};
            const pad_lo = [_]c_int{@intCast(plo)};
            const pad_hi = [_]c_int{@intCast(phi)};
            var padded = m.mlx_array_new();
            defer _ = m.mlx_array_free(padded);
            // Pad non-uniform `xa` (not constant `filled`) so `src[off]` indexing in `qs_pad` is pinned.
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad(&padded, xa, &pad_axes, 1, &pad_lo, 1, &pad_hi, 1, pad_val, "constant", st));

            // 6. Mid-session host readback (`ensureHostReadable` must flush+wait cleanly and reopen CB!).
            const mid_ptr = m.mlx_array_data_bfloat16(joined).?;
            const mid_elem0 = mid_ptr[0];

            // Continue encoding AFTER mid-session readback to verify replacement CB works cleanly.
            var post_mut = m.mlx_array_new();
            defer _ = m.mlx_array_free(post_mut);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&post_mut, mut_buf, filled, st));

            const barriers = ds.barrierCount();
            const dispatches = ds.dispatchCount();
            _ = try ds.commitAndWait();

            const n_el: usize = @as(usize, @intCast(r_dim)) * @as(usize, @intCast(h_dim));
            const p_el: usize = @as(usize, @intCast(r_dim)) * @as(usize, @intCast(h_dim + plo + phi));
            return .{
                .joined = try alloc.dupe(u16, m.mlx_array_data_bfloat16(joined).?[0..n_el]),
                .snap_before_mut = try alloc.dupe(u16, m.mlx_array_data_bfloat16(snap).?[0..n_el]),
                .mut_final = try alloc.dupe(u16, m.mlx_array_data_bfloat16(post_mut).?[0..n_el]),
                .concat2 = try alloc.dupe(u16, m.mlx_array_data_bfloat16(concat2).?[0..c2_n]),
                .concat3 = try alloc.dupe(u16, m.mlx_array_data_bfloat16(concat3).?[0..c3_n]),
                .padded = try alloc.dupe(u16, m.mlx_array_data_bfloat16(padded).?[0..p_el]),
                .mid_read_elem0 = mid_elem0,
                .barriers = barriers,
                .dispatches = dispatches,
            };
        }
    };

    const fill_val_op = try case.mlxScalar("fill_val", .float32, .{ .literal_f32 = &.{0.75} });
    const pad_val_op = try case.mlxScalar("pad_val", .float32, .{ .literal_f32 = &.{-0.5} });
    const ref_serial = try Runner.run(std.testing.allocator, false, x_op.mlx_arr.?, y_op.mlx_arr.?, w_op.mlx_arr.?, upd1_op.mlx_arr.?, upd2_op.mlx_arr.?, cat_a_op.mlx_arr.?, cat_b_op.mlx_arr.?, cat_c_op.mlx_arr.?, fill_val_op.mlx_arr.?, pad_val_op.mlx_arr.?, d.R, d.H, d.U_r, d.U_c, row_a, row_b, col_a, col_b, @intCast(pad_lo_c), @intCast(pad_hi_c), cat2_elems, cat3_elems, s);
    defer ref_serial.deinit(std.testing.allocator);
    const got_conc = try Runner.run(std.testing.allocator, true, x_op.mlx_arr.?, y_op.mlx_arr.?, w_op.mlx_arr.?, upd1_op.mlx_arr.?, upd2_op.mlx_arr.?, cat_a_op.mlx_arr.?, cat_b_op.mlx_arr.?, cat_c_op.mlx_arr.?, fill_val_op.mlx_arr.?, pad_val_op.mlx_arr.?, d.R, d.H, d.U_r, d.U_c, row_a, row_b, col_a, col_b, @intCast(pad_lo_c), @intCast(pad_hi_c), cat2_elems, cat3_elems, s);
    defer got_conc.deinit(std.testing.allocator);

    // Serial mode must emit zero concurrent-encoder barriers; concurrent mode must emit strictly
    // fewer barriers than dispatches (parallel overlap!).
    try std.testing.expectEqual(@as(u32, 0), ref_serial.barriers);
    try std.testing.expect(got_conc.dispatches >= 12);
    try std.testing.expect(got_conc.barriers > 0);
    try std.testing.expect(got_conc.barriers < got_conc.dispatches);

    // Strict 0-ULP bit-for-bit identical results across EVERY hazard and op!
    try std.testing.expectEqual(n_elems, got_conc.joined.len);
    try std.testing.expectEqual(pad_elems, got_conc.padded.len);
    try std.testing.expectEqualSlices(u16, ref_serial.joined, got_conc.joined);
    try std.testing.expectEqualSlices(u16, ref_serial.snap_before_mut, got_conc.snap_before_mut);
    try std.testing.expectEqualSlices(u16, ref_serial.mut_final, got_conc.mut_final);
    try std.testing.expectEqualSlices(u16, ref_serial.concat2, got_conc.concat2);
    try std.testing.expectEqualSlices(u16, ref_serial.concat3, got_conc.concat3);
    try std.testing.expectEqualSlices(u16, ref_serial.padded, got_conc.padded);
    try std.testing.expectEqual(ref_serial.joined[0], got_conc.mid_read_elem0);
    try std.testing.expectEqual(ref_serial.mid_read_elem0, got_conc.mid_read_elem0);

    // Independent host-reference checks for `joined`, `snap_before_mut`, `mut_final`, and `padded`.
    const x_log = try x_op.logical(u16);
    const y_log = try y_op.logical(u16);
    const w_log = try w_op.logical(u16);
    const upd1_log = try upd1_op.logical(u16);
    const upd2_log = try upd2_op.logical(u16);
    const ra_u: usize = @intCast(row_a);
    const rb_u: usize = @intCast(row_b);
    const ca_u: usize = @intCast(col_a);
    const cb_u: usize = @intCast(col_b);
    const ulp_rel: f64 = test_operands.BF16_1ULP_REL;
    for (0..R) |r| {
        var ss_x: f64 = 0.0;
        var ss_y: f64 = 0.0;
        for (0..H) |c| {
            const xv: f64 = qs.bf16ToF32(x_log[r * H + c]);
            const yv: f64 = qs.bf16ToF32(y_log[r * H + c]);
            ss_x += xv * xv;
            ss_y += yv * yv;
        }
        const inv_x: f64 = 1.0 / @sqrt(ss_x / @as(f64, @floatFromInt(H)) + 1e-6);
        const inv_y: f64 = 1.0 / @sqrt(ss_y / @as(f64, @floatFromInt(H)) + 1e-6);
        for (0..H) |c| {
            const idx = r * H + c;
            const xv: f32 = qs.bf16ToF32(x_log[idx]);
            const yv: f32 = qs.bf16ToF32(y_log[idx]);
            const wv: f32 = qs.bf16ToF32(w_log[c]);

            const br1_f: f64 = @as(f64, xv) * inv_x * @as(f64, wv);
            const br4_f: f64 = @as(f64, yv) * inv_y * @as(f64, wv);
            const br1_bf: f64 = qs.bf16ToF32(qs.f32ToBf16(@floatCast(br1_f)));
            const br4_bf: f64 = qs.bf16ToF32(qs.f32ToBf16(@floatCast(br4_f)));
            const br2_bf: f64 = qs.bf16ToF32(qs.f32ToBf16(xv + yv));
            const br3_bf: f64 = qs.bf16ToF32(qs.f32ToBf16(xv * yv));

            // Analytical error bounds propagated through bf16 rmsNorm -> add -> mul -> add.
            const e_br1: f64 = @as(f64, test_operands.rmsNormFloor(H, br1_f)) + ulp_rel * @abs(br1_bf);
            const e_br4: f64 = @as(f64, test_operands.rmsNormFloor(H, br4_f)) + ulp_rel * @abs(br4_bf);

            const j12_f: f64 = br1_bf + br2_bf;
            const j12_bf: f64 = qs.bf16ToF32(qs.f32ToBf16(@floatCast(j12_f)));
            const e_j12: f64 = e_br1 + ulp_rel * @abs(j12_bf);

            const j34_f: f64 = br3_bf + br4_bf;
            const j34_bf: f64 = qs.bf16ToF32(qs.f32ToBf16(@floatCast(j34_f)));
            const e_j34: f64 = e_br4 + ulp_rel * @abs(j34_bf);

            const joined_f: f64 = j12_bf * j34_bf;
            const joined_bf: f64 = qs.bf16ToF32(qs.f32ToBf16(@floatCast(joined_f)));
            const e_joined: f64 = @abs(j34_bf) * e_j12 + @abs(j12_bf) * e_j34 + e_j12 * e_j34 + ulp_rel * @abs(joined_bf);
            try std.testing.expect(@abs(@as(f64, qs.bf16ToF32(got_conc.joined[idx])) - joined_bf) <= e_joined);

            const snap_f: f64 = joined_bf + br1_bf;
            const snap_bf: f64 = qs.bf16ToF32(qs.f32ToBf16(@floatCast(snap_f)));
            const e_snap: f64 = e_joined + e_br1 + ulp_rel * @abs(snap_bf);
            try std.testing.expect(@abs(@as(f64, qs.bf16ToF32(got_conc.snap_before_mut[idx])) - snap_bf) <= e_snap);

            const in_b = r >= rb_u and r < rb_u + U_r and c >= cb_u and c < cb_u + U_c;
            const in_a = r >= ra_u and r < ra_u + U_r and c >= ca_u and c < ca_u + U_c;
            if (in_b) {
                const uv = qs.bf16ToF32(upd2_log[(r - rb_u) * U_c + (c - cb_u)]);
                try std.testing.expectEqual(qs.f32ToBf16(uv + 0.75), got_conc.mut_final[idx]);
            } else if (in_a) {
                const uv = qs.bf16ToF32(upd1_log[(r - ra_u) * U_c + (c - ca_u)]);
                try std.testing.expectEqual(qs.f32ToBf16(uv + 0.75), got_conc.mut_final[idx]);
            } else {
                const mut_bf: f64 = qs.bf16ToF32(qs.f32ToBf16(@floatCast(joined_bf + 0.75)));
                const e_mut: f64 = e_joined + ulp_rel * @abs(mut_bf);
                try std.testing.expect(@abs(@as(f64, qs.bf16ToF32(got_conc.mut_final[idx])) - mut_bf) <= e_mut);
            }
        }
    }

    // Independent host-reference check on `concat2` (A+B) and `concat3` (A+B+C).
    const ca_log = try cat_a_op.logical(u16);
    const cb_log = try cat_b_op.logical(u16);
    const cc_log = try cat_c_op.logical(u16);
    for (0..R) |r| {
        try std.testing.expectEqualSlices(u16, ca_log[r * A ..][0..A], got_conc.concat2[r * cat2_w ..][0..A]);
        try std.testing.expectEqualSlices(u16, cb_log[r * B_cat ..][0..B_cat], got_conc.concat2[r * cat2_w + A ..][0..B_cat]);
        try std.testing.expectEqualSlices(u16, ca_log[r * A ..][0..A], got_conc.concat3[r * cat3_w ..][0..A]);
        try std.testing.expectEqualSlices(u16, cb_log[r * B_cat ..][0..B_cat], got_conc.concat3[r * cat3_w + A ..][0..B_cat]);
        try std.testing.expectEqualSlices(u16, cc_log[r * C_cat ..][0..C_cat], got_conc.concat3[r * cat3_w + A + B_cat ..][0..C_cat]);
    }

    // Verify `mlx_pad` values directly (`-0.5` border, seeded `x_log` interior).
    const exp_pad = qs.f32ToBf16(-0.5);
    for (0..R) |r| {
        for (0..pad_w) |c| {
            const want = if (c < pad_lo_c or c >= pad_lo_c + H) exp_pad else x_log[r * H + (c - pad_lo_c)];
            try std.testing.expectEqual(want, got_conc.padded[r * pad_w + c]);
        }
    }
    try case.finish();
}

test "gpu: Wave 3B NativeGraph multi-round output lifetime & self-feedback 0-ULP vs PG=0" {
    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x99aa_bbcc_ddee_ff11 });
    defer case.deinit();

    const d = try case.dims(.{ .M = 4, .H = 64 });
    const sh = [_]c_int{ @intCast(d.M), @intCast(d.H) };
    const n_elems: usize = @intCast(d.M * d.H);

    const x1_op = try case.mlxInput("x1", .bfloat16, &.{ d.M, d.H }, .{ .layout = .packed_no_contract });
    const x2_op = try case.mlxInput("x2", .bfloat16, &.{ d.M, d.H }, .{ .layout = .packed_no_contract });
    const x3_op = try case.mlxInput("x3", .bfloat16, &.{ d.M, d.H }, .{ .layout = .packed_no_contract });
    const s0_op = try case.mlxInput("s0", .bfloat16, &.{ d.M, d.H }, .{ .layout = .packed_no_contract });
    const w_op = try case.mlxInput("w", .bfloat16, &.{d.H}, .{ .layout = .packed_no_contract });
    const x1_arr = x1_op.mlx_arr.?;
    const x2_arr = x2_op.mlx_arr.?;
    const x3_arr = x3_op.mlx_arr.?;
    const s0_arr = s0_op.mlx_arr.?;
    const w_arr = w_op.mlx_arr.?;

    // Pre-capture TinyConstRing scalar that will be freed immediately after capture!
    // NativeGraph must retain it internally so TinyConstRing never recycles/corrupts it.
    var ext_scale = m.mlx_array_new_float(0.5);

    var r1_outs = [_]m.mlx_array{ m.mlx_array_new(), m.mlx_array_new() };
    defer for (&r1_outs) |a| {
        _ = m.mlx_array_free(a);
    };
    var r2_outs = [_]m.mlx_array{ m.mlx_array_new(), m.mlx_array_new() };
    defer for (&r2_outs) |a| {
        _ = m.mlx_array_free(a);
    };
    var r3_outs = [_]m.mlx_array{ m.mlx_array_new(), m.mlx_array_new() };
    defer for (&r3_outs) |a| {
        _ = m.mlx_array_free(a);
    };

    {
        var ng = m.NativeGraph.init(std.testing.allocator);
        defer ng.deinit();

        try ng.beginCapture(16 * 1024 * 1024, 64 * 1024);
        const dyn_x = try ng.bindDynamic(x1_arr);
        defer _ = m.mlx_array_free(dyn_x);
        const dyn_s = try ng.bindDynamic(s0_arr);
        defer _ = m.mlx_array_free(dyn_s);

        // Segment body: parallel branches + `mlx_full` host scalar + recurrent state output.
        var nx = m.mlx_array_new();
        defer _ = m.mlx_array_free(nx);
        var bias = m.mlx_array_new();
        defer _ = m.mlx_array_free(bias);
        var scaled_s = m.mlx_array_new();
        defer _ = m.mlx_array_free(scaled_s);
        var next_state_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(next_state_f32);
        var next_state = m.mlx_array_new();
        defer _ = m.mlx_array_free(next_state);
        var y_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_out);

        const bias_scalar = (try case.mlxScalar("bias_scalar", .float32, .{ .literal_f32 = &.{0.25} })).mlx_arr.?;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&bias, &sh, 2, bias_scalar, .bfloat16, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&nx, dyn_x, w_arr, 1e-6, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&scaled_s, dyn_s, ext_scale, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&next_state_f32, nx, scaled_s, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&next_state, next_state_f32, .bfloat16, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&y_out, next_state, bias, s));

        try ng.finalizeCapture(&.{ y_out, next_state });
        try std.testing.expect(ng.isFinalized());

        // Free pre-capture TinyConstRing scalar and churn 64 TinyConstRing slots!
        _ = m.mlx_array_free(ext_scale);
        ext_scale = m.mlx_array_new();
        for (0..64) |churn| {
            const tmp_c = m.mlx_array_new_float(@as(f32, @floatFromInt(churn + 10)));
            _ = m.mlx_array_free(tmp_c);
        }

        // Round 1 -> Round 2 -> Round 3 back-to-back WITHOUT waiting between rounds!
        // Round 2 feeds Round 1's `next_state` back into `ng` while Round 1's outputs remain held!
        _ = try ng.replayAsync(&.{ x1_arr, s0_arr }, &r1_outs);
        _ = try ng.replayAsync(&.{ x2_arr, r1_outs[1] }, &r2_outs);
        _ = try ng.replayAndWait(&.{ x3_arr, r2_outs[1] }, &r3_outs);
        // `ng.deinit()` runs here BEFORE reading r1_outs/r2_outs/r3_outs -> proves zero dangling `exec_arena` refs!
    }

    // Reference PG=0 (serial NativeDirectSession) over the exact same 3 rounds.
    const ref_scale = (try case.mlxScalar("ref_scale", .float32, .{ .literal_f32 = &.{0.5} })).mlx_arr.?;
    const ref_bias_s = (try case.mlxScalar("ref_bias_s", .float32, .{ .literal_f32 = &.{0.25} })).mlx_arr.?;

    const xs = [_]m.mlx_array{ x1_arr, x2_arr, x3_arr };
    const ng_all = [_][2]m.mlx_array{ r1_outs, r2_outs, r3_outs };
    var ref_state = m.mlx_array_new();
    defer _ = m.mlx_array_free(ref_state);
    _ = m.mlx_array_set(&ref_state, s0_arr);

    for (0..3) |round| {
        var ds = m.NativeDirectSession.init();
        defer ds.deinit();
        try ds.beginWithOptions(null, false);
        try std.testing.expect(!ds.isConcurrent());

        var nx = m.mlx_array_new();
        defer _ = m.mlx_array_free(nx);
        var bias = m.mlx_array_new();
        defer _ = m.mlx_array_free(bias);
        var scaled_s = m.mlx_array_new();
        defer _ = m.mlx_array_free(scaled_s);
        var next_state_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(next_state_f32);
        var next_state = m.mlx_array_new();
        defer _ = m.mlx_array_free(next_state);
        var y_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_out);

        try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&bias, &sh, 2, ref_bias_s, .bfloat16, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&nx, xs[round], w_arr, 1e-6, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&scaled_s, ref_state, ref_scale, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&next_state_f32, nx, scaled_s, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&next_state, next_state_f32, .bfloat16, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&y_out, next_state, bias, s));
        try std.testing.expectEqual(@as(u32, 0), ds.barrierCount());
        _ = try ds.commitAndWait();

        // Assert Round 1, Round 2, AND Round 3 outputs are ALL uncorrupted & 0-ULP identical to PG=0!
        try std.testing.expectEqualSlices(
            u16,
            m.mlx_array_data_bfloat16(y_out).?[0..n_elems],
            m.mlx_array_data_bfloat16(ng_all[round][0]).?[0..n_elems],
        );
        try std.testing.expectEqualSlices(
            u16,
            m.mlx_array_data_bfloat16(next_state).?[0..n_elems],
            m.mlx_array_data_bfloat16(ng_all[round][1]).?[0..n_elems],
        );
        _ = m.mlx_array_set(&ref_state, next_state);
    }
    try case.finish();
}

test "gpu: Wave 19 baked ReplayGraph cached-IMP batch replay 0-ULP parity (scheduled/none/every_cmd + inline_bytes + patch_offset)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1900_0001 });
    defer case.deinit();

    // Two disjoint 128-element slices inside a single patch buffer to exercise non-zero patch_rel_offset.
    const n_elems: usize = 128;
    const slice_bytes: usize = n_elems * @sizeOf(u16);
    var in_vals: [n_elems * 2]u16 = undefined;
    for (0..n_elems * 2) |i| {
        in_vals[i] = qs.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(i)) - 64)) * 0.125);
    }
    const in_op = try case.input("in", .bfloat16, &.{@intCast(n_elems * 2)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &in_vals } });
    const ref_op = try case.output("ref", .bfloat16, &.{@intCast(n_elems * 2)}, .{ .layout = .packed_no_contract });
    const baked_op = try case.output("baked", .bfloat16, &.{@intCast(n_elems * 2)}, .{ .layout = .packed_no_contract });
    const mid_op = try case.scratch("mid", .bfloat16, &.{@intCast(n_elems)}, .{ .layout = .packed_no_contract });
    const in_t = in_op.tensor;
    const ref_t = ref_op.tensor;
    const baked_t = baked_op.tensor;
    const mid_t = mid_op.tensor;

    const Params = extern struct {
        pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
        count: u32,
        scale: f32,
        bias: f32,
    };
    const src = comptime "#include <metal_stdlib>\nusing namespace metal;\n" ++
        qs.kernel_abi.mslStructNamed(Params, "ScaleParams") ++
        \\kernel void qs_test_scale_bias(
        \\    const device bfloat* x [[buffer(0)]],
        \\    device bfloat* y       [[buffer(1)]],
        \\    constant ScaleParams& p [[buffer(2)]],
        \\    uint tid [[thread_position_in_grid]]) {
        \\    if (tid >= p.count) return;
        \\    y[tid] = bfloat(float(x[tid]) * p.scale + p.bias);
        \\}
    ;
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, src, "qs_test_scale_bias", .fast);
    const p0: Params = .{ .count = @intCast(n_elems), .scale = 1.5, .bias = 0.25 };
    const p1: Params = .{ .count = @intCast(n_elems), .scale = -0.75, .bias = 1.0 };

    // Record a 2-dispatch graph:
    //   cmd 0: patch[0] (+slice_bytes rel_offset) -> mid_t (with inline_bytes p0)
    //   cmd 1: mid_t -> patch[1] (+slice_bytes rel_offset) (with inline_bytes p1, barrier_before=true)
    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();
    {
        var b0 = graph.beginCmd();
        try b0.bindPatchSlotOffset(0, 0, slice_bytes);
        try b0.bindTensor(1, mid_t);
        try b0.bindBytes(2, std.mem.asBytes(&p0));
        try b0.finish(pso, .{ @intCast(n_elems), 1, 1 }, .{ 64, 1, 1 }, false, false);

        var b1 = graph.beginCmd();
        try b1.bindTensor(0, mid_t);
        try b1.bindPatchSlotOffset(1, 1, slice_bytes);
        try b1.bindBytes(2, std.mem.asBytes(&p1));
        try b1.finish(pso, .{ @intCast(n_elems), 1, 1 }, .{ 64, 1, 1 }, false, true);
    }

    const modes = [_]qs.ReplayGraph.BarrierMode{ .scheduled, .every_cmd, .none };
    const ref_u16: [*]u16 = @ptrCast(@alignCast(ref_t.hostPtr().?));
    const got_u16: [*]u16 = @ptrCast(@alignCast(baked_t.hostPtr().?));
    for (modes) |mode| {
        // Poison both output halves before every mode so stale outputs can never mask a missing dispatch,
        // and untouched prefix [0..n_elems] proves patch_rel_offset == slice_bytes was respected.
        @memset(ref_u16[0 .. n_elems * 2], 0xA5A5);
        @memset(got_u16[0 .. n_elems * 2], 0x5A5A);

        // 1) Unbaked reference path
        graph.baked_valid = false;
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            if (in_t.owner) |own| try cb.addGraphHold(own);
            if (mid_t.owner) |own| try cb.addGraphHold(own);
            if (ref_t.owner) |own| try cb.addGraphHold(own);
            var enc = if (mode == .none) try cb.beginCompute() else try cb.beginComputeConcurrent();
            try graph.replayWithMode(&enc, &.{ in_t, ref_t }, mode);
            try std.testing.expectEqual(@as(u32, 2), enc.dispatch_count);
            enc.end();
            _ = try cb.commitAndWait();
        }
        // 2) Baked cached-IMP batch replay path
        try graph.bakeReplayBatch();
        try std.testing.expect(graph.baked_valid);
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            if (in_t.owner) |own| try cb.addGraphHold(own);
            if (mid_t.owner) |own| try cb.addGraphHold(own);
            if (baked_t.owner) |own| try cb.addGraphHold(own);
            var enc = if (mode == .none) try cb.beginCompute() else try cb.beginComputeConcurrent();
            try graph.replayWithMode(&enc, &.{ in_t, baked_t }, mode);
            try std.testing.expectEqual(@as(u32, 2), enc.dispatch_count);
            enc.end();
            _ = try cb.commitAndWait();
        }

        // Prefix [0..n_elems] must remain untouched poison; suffix [n_elems..n_elems*2] must be 0-ULP identical and non-poison.
        for (0..n_elems) |i| {
            try std.testing.expectEqual(@as(u16, 0xA5A5), ref_u16[i]);
            try std.testing.expectEqual(@as(u16, 0x5A5A), got_u16[i]);
        }
        try std.testing.expect(got_u16[n_elems] != 0x5A5A);
        try std.testing.expectEqualSlices(u16, ref_u16[n_elems .. n_elems * 2], got_u16[n_elems .. n_elems * 2]);
    }

    var want_ref: [n_elems * 2]u16 = @splat(0xA5A5);
    var want_baked: [n_elems * 2]u16 = @splat(0x5A5A);
    for (0..n_elems) |i| {
        const xv = qs.bf16ToF32(in_vals[n_elems + i]);
        const mv = qs.bf16ToF32(qs.f32ToBf16(@mulAdd(f32, xv, p0.scale, p0.bias)));
        const yv = qs.f32ToBf16(@mulAdd(f32, mv, p1.scale, p1.bias));
        want_ref[n_elems + i] = yv;
        want_baked[n_elems + i] = yv;
    }
    try ref_op.expectEqual(u16, &want_ref);
    try baked_op.expectEqual(u16, &want_baked);
    try case.finish();
}

test "gpu: Area 4 Slice B (#392 K01-K05) Metal CommandBuffer illegal moves return typed errors" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // K02: second commit returns CommandBufferCommitFailed instead of Metal assertion abort.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        try cb.commitAsync();
        try std.testing.expectError(error.CommandBufferCommitFailed, cb.commitAsync());
        _ = try cb.wait();
    }

    // K03: second encoder while one is open returns EncoderBeginFailed instead of Metal abort.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();
        try std.testing.expectError(error.EncoderBeginFailed, cb.beginCompute());
        try std.testing.expectError(error.EncoderBeginFailed, cb.beginComputeConcurrent());
    }

    // K04: commit with an open encoder returns CommandBufferCommitFailed instead of Metal abort.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();
        try std.testing.expectError(error.CommandBufferCommitFailed, cb.commitAsync());
        try std.testing.expectError(error.CommandBufferCommitFailed, cb.commitAndWait());
    }

    // K05: dispatch with no pipeline set returns FunctionNotFound instead of Metal SIGSEGV.
    {
        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();
        try std.testing.expectError(error.FunctionNotFound, enc.launchThreads(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
        try std.testing.expectError(error.FunctionNotFound, enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
    }

    // K01 (placed last so a regression hang cannot block K02-K05): wait before commit returns
    // CommandBufferExecutionFailed instead of hanging forever.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        try std.testing.expectError(error.CommandBufferExecutionFailed, cb.wait());
    }
}

test "gpu: T-P0-TGMEM (#481) sticky setThreadgroupMemoryLength resets across dispatches and encoders" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // Kernel A uses dynamic threadgroup memory at index 0 (24 KiB).
    // Kernel B uses 20 KiB STATIC threadgroup memory and 0 dynamic threadgroup memory.
    // On PSO switch, Encoder resets stale dynamic slot 0 to 0 while preserving same-PSO loops.
    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void dyn_tg_k(
        \\    device uint* out [[buffer(0)]],
        \\    threadgroup uint* smem [[threadgroup(0)]],
        \\    uint tid [[thread_index_in_threadgroup]]) {
        \\    smem[tid] = tid + 10u;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if (tid == 0u) out[0] = smem[31];
        \\}
        \\kernel void static_tg_k(
        \\    device uint* out [[buffer(0)]],
        \\    uint tid [[thread_index_in_threadgroup]]) {
        \\    threadgroup uint big_static[5120]; // 20 KiB static SMEM
        \\    big_static[tid] = tid + 100u;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if (tid == 0u) out[1] = big_static[31];
        \\}
    ;

    const pso_dyn = try ctx.pipelines.getOrCompile(ctx.dev, msl, "dyn_tg_k", .precise);
    const pso_static = try ctx.pipelines.getOrCompile(ctx.dev, msl, "static_tg_k", .precise);
    var out_buf = try ctx.allocBuffer(256);
    defer out_buf.deinit();
    const out_u32 = out_buf.sliceAs(u32, 4).?;
    @memset(out_u32[0..4], 0);

    const tt = qs.op_contract.mintTestTicket();
    // 1. Same encoder: 24 KiB dynamic tgmem -> repeated same-PSO dispatch -> switch to 20 KiB static.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_dyn);
        try enc.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
        try enc.setThreadgroupMemory(24 * 1024, 0);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        // Second dispatch on same PSO preserves slot 0 (no MTL_DEBUG_LAYER missing-binding abort).
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });

        try enc.bindPipeline(tt, pso_static);
        try enc.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(@as(u32, 41), out_u32[0]);
    try std.testing.expectEqual(@as(u32, 131), out_u32[1]);

    // 2. Two consecutive encoders on one CB with the SAME PSO and different tgmem.
    @memset(out_u32[0..4], 0);
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        {
            var enc1 = try cb.beginCompute();
            try enc1.bindPipeline(tt, pso_dyn);
            try enc1.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
            try enc1.setThreadgroupMemory(24 * 1024, 0);
            try enc1.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
            enc1.end();
        }
        {
            var enc2 = try cb.beginCompute();
            try enc2.bindPipeline(tt, pso_dyn); // must NOT be skipped across encoders!
            try enc2.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
            try enc2.setThreadgroupMemory(4 * 1024, 0);
            try enc2.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
            enc2.end();
        }
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(@as(u32, 41), out_u32[0]);

    // 3. ReplayGraph boundary: 24 KiB dynamic tgmem -> 20 KiB static tgmem inside ReplayGraph,
    //    followed by eager static_tg_k on the same encoder.
    @memset(out_u32[0..4], 0);
    {
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        const out_t = try qs.Tensor.initContiguous(out_buf.raw, 0, out_buf.ptr, &.{4}, .uint32);
        {
            var c0 = graph.beginCmd();
            try c0.bindTensor(0, out_t);
            c0.setSharedMem(24 * 1024, 0);
            try c0.finish(pso_dyn, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false);
        }
        {
            var c1 = graph.beginCmd();
            try c1.bindTensor(0, out_t);
            try c1.finish(pso_static, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, true);
        }
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try enc.addHoldForBuf(out_buf.ownerHold().?, out_buf.raw);
        try graph.replay(&enc, &.{});
        try enc.bindPipeline(tt, pso_static);
        try enc.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(@as(u32, 41), out_u32[0]);
    try std.testing.expectEqual(@as(u32, 131), out_u32[1]);
}

test "gpu: T-P0-RSET-LOCK (#481 / #392 R01) residency refcount survives queue release and concurrent commits" {
    try requireResidencySets("T-P0-RSET-LOCK");

    var dev = try qs.Device.initBackend(.metal);
    defer dev.deinit();

    var q_primary = try dev.createStream();
    var q_primary_released = false;
    defer if (!q_primary_released) q_primary.deinit();

    // On devices supporting MTLResidencySet (macOS 15+ Metal 3), a missing residency set is a hard test failure, never a skip.
    const st_before_workers = qs.backend.metal.residencyStatsForTest(q_primary.raw) orelse return error.MissingResidencySet;
    try std.testing.expectEqual(@as(u32, 1), st_before_workers.refs);

    const hc_primary = try qs.HoldContext.createForQueue(q_primary.raw, q_primary.vt.residencyAdd, q_primary.vt.residencyRemove, q_primary.vt.residencyCommit, try dev.ledger());
    defer hc_primary.destroy();
    var b1 = try qs.Buffer.allocWithHoldContext(dev, 4096, hc_primary);
    defer b1.deinit();
    var b2 = try qs.Buffer.allocWithHoldContext(dev, 4096, hc_primary);
    defer b2.deinit();

    // Concurrent make/evict/commit on one queue's QsResidencyState.
    const WorkerCtx = struct {
        q: qs.Stream,
        buf: *qs.Buffer,
    };
    const worker_fn = struct {
        fn run(wctx: WorkerCtx) void {
            for (0..64) |_| {
                _ = wctx.buf.wire();
                wctx.q.commitResidency();
                _ = wctx.buf.evict();
                wctx.q.commitResidency();
            }
        }
    }.run;

    const t1 = try std.Thread.spawn(.{}, worker_fn, .{WorkerCtx{ .q = q_primary, .buf = &b1 }});
    const t2 = try std.Thread.spawn(.{}, worker_fn, .{WorkerCtx{ .q = q_primary, .buf = &b2 }});
    t1.join();
    t2.join();

    const st_init = qs.backend.metal.residencyStatsForTest(q_primary.raw) orelse return error.MissingResidencySet;
    try std.testing.expectEqual(@as(u32, 1), st_init.refs);

    // Commit-path dirty residency flush + Context-owned residency lifetime:
    // Mark `b2` resident WITHOUT calling `commitResidency` manually, verify `refs` stays 1
    // (no per-CB residency ref; residency lives with queues/Context and is never detached),
    // commit async (asserting `commits` bumps by +1 and `dirty` clears to false on CB commit),
    // then wait and verify output.
    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void rset_write_k(device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
        \\    if (tid == 0u) out[0] = 0xCAFEBABEu;
        \\}
    ;
    var pipes = qs.PipelineCache.init(std.testing.allocator);
    defer pipes.deinit();
    const pso = try pipes.getOrCompile(dev, msl, "rset_write_k", .precise);
    const out_u32 = b2.sliceAs(u32, 4).?;
    out_u32[0] = 0;

    try std.testing.expect(b2.wire());
    const st_dirty = qs.backend.metal.residencyStatsForTest(q_primary.raw).?;
    try std.testing.expect(st_dirty.dirty);
    const commits_before = st_dirty.commits;

    var cb = try qs.CommandBuffer.begin(q_primary, false);
    const st_cb = qs.backend.metal.residencyStatsForTest(q_primary.raw).?;
    try std.testing.expectEqual(@as(u32, 1), st_cb.refs);
    const tt = qs.op_contract.mintTestTicket();
    var enc = try cb.beginCompute();
    try enc.bindPipeline(tt, pso);
    try enc.setBufferHeld(b2.raw, b2.ownerHold().?, 0, 0);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
    enc.end();
    try cb.commitAsync();

    // Kills "CB commit skips dirty check": commitAsync synchronously flushed residency.
    const st_after_commit = qs.backend.metal.residencyStatsForTest(q_primary.raw).?;
    try std.testing.expectEqual(commits_before + 1, st_after_commit.commits);
    try std.testing.expect(!st_after_commit.dirty);

    // Wait for GPU completion, close the queue-bound HoldContext gate before releasing the queue
    // (S1/T01 teardown order so `defer b2.deinit()` releases its wired accounting without calling
    // into a freed queue), then release the queue (which never detaches the residency set).
    _ = try cb.wait();
    try std.testing.expectEqual(@as(u32, 0xCAFEBABE), out_u32[0]);
    hc_primary.closeOwner();
    q_primary_released = true;
    q_primary.deinit();

    // Context teardown waits on `HoldContext.inflight_handlers == 0` while `cb_a.release()` is
    // non-blocking: CB A waits on a shared event signaled after ~20 ms; releasing `cb_a` returns
    // immediately, and `ctx_two.deinit()` waits until CB A's completed handler finishes BEFORE
    // releasing the queue, residency set, and device!
    {
        const DelaySignaler = struct {
            extern "c" fn usleep(usec: c_uint) c_int;
            ev: qs.Event,
            flag: *std.atomic.Value(bool),
            fn run(self: @This()) void {
                _ = usleep(20_000);
                self.flag.store(true, .release);
                self.ev.signalCpu(1);
            }
        };

        var ctx_two = try qs.Context.initBackend(std.testing.allocator, .metal);
        var out_buf = try ctx_two.allocBuffer(4096);
        const out2_u32 = out_buf.sliceAs(u32, 4).?;
        out2_u32[0] = 0;
        try std.testing.expect(out_buf.wire());

        const pso_two = try ctx_two.pipelines.getOrCompile(ctx_two.dev, msl, "rset_write_k", .precise);
        var gate_ev = try ctx_two.dev.createSharedEvent();
        defer gate_ev.deinit();

        var cb_a = try ctx_two.beginCommandBuffer(false);
        try cb_a.waitSharedEvent(gate_ev, 1);
        var enc_a = try cb_a.beginCompute();
        try enc_a.bindPipeline(tt, pso_two);
        try enc_a.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
        try enc_a.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        enc_a.end();
        try cb_a.commitAsync();

        var cb_b = try ctx_two.beginCommandBuffer(false);
        var enc_b = try cb_b.beginCompute();
        enc_b.end();
        try cb_b.commitAsync();

        const st_two = qs.backend.metal.residencyStatsForTest(ctx_two.queue.raw).?;
        try std.testing.expectEqual(@as(u32, 1), st_two.refs);
        try std.testing.expect(ctx_two.hold_ctx.inflightHandlers() >= 1);

        var signaled_flag: std.atomic.Value(bool) = .init(false);
        const sig_t = try std.Thread.spawn(.{}, DelaySignaler.run, .{DelaySignaler{
            .ev = gate_ev,
            .flag = &signaled_flag,
        }});
        defer sig_t.join();

        // Release both CB handles AND drop CPU ref on `out_buf` while CB A is still gated:
        // neither call blocks!
        cb_a.release();
        cb_b.release();
        // Keep a snapshot pointer? No — keep `out_buf` alive until after `ctx_two.deinit()` to verify output,
        // OR check `signaled_flag` right after `ctx_two.deinit()`!
        // `ctx_two.deinit()` MUST wait until CB A's completion handler finishes!
        ctx_two.deinit();
        try std.testing.expect(signaled_flag.load(.acquire));
        try std.testing.expectEqual(@as(u32, 0xCAFEBABE), out2_u32[0]);
        out_buf.deinit();
    }
}

test "gpu: T-P0-DEBUG-IMP (#481) primary stream uses lock-free encoder and cached IMP dispatch" {
    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void imp_gate_k(
        \\    device uint* out [[buffer(0)]],
        \\    constant uint& addend [[buffer(1)]],
        \\    uint tid [[thread_position_in_grid]]) {
        \\    if (tid == 0u) out[0] = 0x100u + addend;
        \\}
    ;

    var ctx = try qs.Context.initBackend(std.testing.allocator, .metal);
    defer ctx.deinit();

    const pso = try ctx.pipelines.getOrCompile(ctx.dev, msl, "imp_gate_k", .precise);
    var out_buf = try ctx.allocBuffer(64);
    defer out_buf.deinit();
    const out_u32 = out_buf.sliceAs(u32, 4).?;

    out_u32[0] = 0;
    const addend: u32 = 42;

    qs.backend.metal.resetEagerImpHitsForTest();

    const tt = qs.op_contract.mintTestTicket();
    var cb = try qs.CommandBuffer.begin(ctx.queue, false);
    defer cb.release();
    var enc = try cb.beginCompute();
    try enc.bindPipeline(tt, pso);
    try enc.bindPipeline(tt, pso); // consecutive identical PSO bind is deduplicated
    try enc.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
    try enc.setBytes(&addend, @sizeOf(u32), 1);
    enc.memoryBarrierBuffers();
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqual(@as(u32, 0x100) + addend, out_u32[0]);

    // Metal C eager IMP cache proof (enabled on all test artifacts regardless of optimize mode).
    const hits = qs.backend.metal.eagerImpHitsForTest() orelse return error.SkipZigTest;
    // setPipeline (1, 2nd deduped) + setBuffer + setBytes + barrier + dispatch = 5 eager IMP hits.
    try std.testing.expectEqual(@as(u64, 5), hits);
}

test "gpu: #392 slice A S02 nested NativeDirectSession on same thread is refused" {
    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x0392_0002 });
    defer case.deinit();

    const a = (try case.mlxScalar("a", .float32, .{ .literal_f32 = &.{1.0} })).mlx_arr.?;
    const b = (try case.mlxScalar("b", .float32, .{ .literal_f32 = &.{1.0} })).mlx_arr.?;

    var outer = m.NativeDirectSession.init();
    defer outer.deinit();
    try outer.begin(null);

    // S02: second NativeDirectSession on the same thread must be refused with UnsupportedOperation.
    var inner = m.NativeDirectSession.init();
    defer inner.deinit();
    try std.testing.expectError(qs.ext.Error.UnsupportedOperation, inner.begin(null));

    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&out, a, b, s));
    _ = try outer.commitAndWait();

    var got: f32 = 0.0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_float32(&got, out));
    try std.testing.expectEqual(@as(f32, 2.0), got);
    try case.finish();
}

test "gpu: #392 slice A S07 aborted NativeDirectSession fails eval, data, item, waitForEpoch, and sync" {
    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x0392_0007 });
    defer case.deinit();

    const a = (try case.mlxScalar("a", .float32, .{ .literal_f32 = &.{3.0} })).mlx_arr.?;
    const b = (try case.mlxScalar("b", .float32, .{ .literal_f32 = &.{4.0} })).mlx_arr.?;

    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);

    var aborted_ep: m.RuntimeEpoch = .none;
    {
        var ds = m.NativeDirectSession.init();
        defer ds.deinit();
        try ds.begin(null);
        aborted_ep = m.slice_a_test.sessionEpoch(&ds);
        try std.testing.expect(!aborted_ep.isNone());
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&out, a, b, s));
        // Scope exits without commit -> ds.deinit() aborts the session (S07).
    }

    // S07 & D2: every host read and wait on the aborted epoch MUST fail.
    try std.testing.expectError(qs.ext.Error.CommandBufferExecutionFailed, m.waitForEpoch(aborted_ep));
    try std.testing.expect(m.mlx_array_eval(out) != 0);
    try std.testing.expect(m.mlx_array_data_float32(out) == null);
    var bad_val: f32 = 0.0;
    try std.testing.expect(m.mlx_array_item_float32(&bad_val, out) != 0);
    try std.testing.expect(m.mlx_synchronize(s) != 0);

    // Subsequent healthy GPU work succeeds cleanly while the aborted array stays permanently unreadable.
    var ok_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(ok_out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&ok_out, a, b, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
    var ok_val: f32 = 0.0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_float32(&ok_val, ok_out));
    try std.testing.expectEqual(@as(f32, 7.0), ok_val);

    try std.testing.expectError(qs.ext.Error.CommandBufferExecutionFailed, m.waitForEpoch(aborted_ep));
    try std.testing.expect(m.mlx_array_eval(out) != 0);
    try std.testing.expect(m.mlx_array_data_float32(out) == null);
    try case.finish();
}

test "gpu: #392 slice A S09 NativeGraph capture on top of NativeDirectSession refuses out-of-order commit" {
    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x0392_0009 });
    defer case.deinit();

    const a = (try case.mlxScalar("a", .float32, .{ .literal_f32 = &.{1.5} })).mlx_arr.?;
    const b = (try case.mlxScalar("b", .float32, .{ .literal_f32 = &.{2.5} })).mlx_arr.?;

    var ds = m.NativeDirectSession.init();
    defer ds.deinit();
    try ds.begin(null);

    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&out, a, b, s));

    var ng = m.NativeGraph.init(std.testing.allocator);
    defer ng.deinit();
    try ng.beginCaptureDefault();

    // S09: while capture sits on top of the session stack, committing ds MUST be refused.
    try std.testing.expectError(qs.ext.Error.UnsupportedOperation, ds.commitAsync());
    try std.testing.expectError(qs.ext.Error.UnsupportedOperation, ds.commitAndWait());

    // After capture ends, ds is back on top and commits cleanly.
    ng.abortCapture();
    _ = try ds.commitAndWait();

    var got: f32 = 0.0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_float32(&got, out));
    try std.testing.expectEqual(@as(f32, 4.0), got);
    try case.finish();
}

test "gpu: #392 slice A Metal status mapping and wrapping-vtable error handler path" {
    const mc = qs.backend.metal.c;
    // Verify qs_metal_map_cmdbuf_status mapping used by qs_cmdbuf_add_completed_handler:
    // MTLCommandBufferStatusCompleted (4) -> 0; Error (5) -> 5; NotEnqueued (0) -> -1.
    try std.testing.expectEqual(@as(c_int, 0), mc.C.call(.qs_metal_map_cmdbuf_status, .{4}));
    try std.testing.expectEqual(@as(c_int, 5), mc.C.call(.qs_metal_map_cmdbuf_status, .{5}));
    try std.testing.expectEqual(@as(c_int, -1), mc.C.call(.qs_metal_map_cmdbuf_status, .{0}));

    // Drive ActiveStream's real Metal handler path through a wrapping hal.VTable over
    // `&qs.backend.metal.vtable` that maps a simulated MTLCommandBufferStatusError (5).
    const sa = quickmlx.mlx.slice_a_test;
    const hal = qs.backend;
    const MetalWrap = struct {
        var real_fn: ?hal.CmdCompletedFn = null;
        var real_ctx: ?*anyopaque = null;
        var vt: hal.VTable = undefined;

        fn wrapAddHandler(cmd: *anyopaque, fn_ptr: hal.CmdCompletedFn, ctx: ?*anyopaque) qs.ext.Error!void {
            real_fn = fn_ptr;
            real_ctx = ctx;
            const real_hook = hal.metal.vtable.cmdAddCompletedHandler;
            return real_hook(cmd, onRealMetalDone, null);
        }

        fn onRealMetalDone(_: ?*anyopaque, _: c_int) callconv(.c) void {
            if (real_fn) |f| {
                f(real_ctx, mc.C.call(.qs_metal_map_cmdbuf_status, .{5}));
            }
        }
    };

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    MetalWrap.real_fn = null;
    MetalWrap.real_ctx = null;
    MetalWrap.vt = hal.metal.vtable;
    MetalWrap.vt.cmdAddCompletedHandler = MetalWrap.wrapAddHandler;

    var raw_ev = try ctx.dev.createEvent();
    defer raw_ev.deinit();
    const wrapped_stream: qs.ext.Stream = .{ .raw = ctx.queue.raw, .vt = &MetalWrap.vt };
    const wrapped_event: qs.ext.Event = .{ .raw = raw_ev.raw, .vt = &MetalWrap.vt, .owned = false };

    var st: sa.EpochStream = undefined;
    try sa.initInPlace(&st, wrapped_stream, wrapped_event);
    defer sa.deinit(&st);

    const ep = try sa.openEager(&st);
    try std.testing.expectEqual(@as(u64, 1), ep);
    try sa.flushAsync(&st);

    try std.testing.expectError(qs.ext.Error.CommandBufferExecutionFailed, sa.waitForEpoch(&st, ep));
    try std.testing.expect(sa.isTerminal(&st, ep));
    try std.testing.expect(sa.isFailed(&st, ep));
    try std.testing.expect(!sa.isSucceeded(&st, ep));
    try std.testing.expectEqual(ep, sa.handledThrough(&st));
}

test "gpu: Readback(f32) over landed Hold with CommandBuffer producer and late GPU drop (Rev 2.8 §3.3)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_5801 });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    // Non-multiple-of-4 count (19 = 4*4 + 3) exercises the scalar tail in `qs_fill_f32_vec4`
    // (`min(4ul, cnt - base)` at qs_ops_copy.qk.hpp:331); `fill_tail`'s output guard catches tail overrun.
    const d = try case.dims(.{ .N = 19 });
    const N: usize = @intCast(d.N);
    const fill_tail = try case.output("fill_tail", .float32, &.{d.N}, .{
        .layout = LS.fromContract(qs.ops.fill_f32_contract, .out, .vec4),
    });

    // 1. Healthy CommandBuffer producer: GPU fills Readback(f32) + guarded output, commitAsync, read() awaits + returns 0-ULP slice.
    var rb = try qs.Readback(f32, quickllm.llm.Step).init(&ctx, N);
    defer rb.deinit();
    const rb_t = try rb.tensor();

    var cb = try ctx.beginCommandBuffer(true);
    errdefer cb.release();
    var enc = try cb.beginCompute();
    try qs.ops.fillAny(ctx.dev, &ctx.pipelines, &enc, rb_t, 3.25);
    try qs.ops.fillAny(ctx.dev, &ctx.pipelines, &enc, fill_tail.tensor, 3.25);
    rb.attachProducer(.{ .command_buffer = &cb });
    enc.end();
    try cb.commitAsync();

    const vals = try rb.read();
    try std.testing.expectEqual(N, vals.len);
    const want: [19]f32 = @splat(3.25);
    try std.testing.expectEqualSlices(f32, &want, vals);
    try fill_tail.expectEqual(f32, &want);
    try case.finish();

    // 2. Dropping Readback while CB is in flight keeps GPU buffer alive until completion handler finishes.
    var rb2 = try qs.Readback(f32, quickllm.llm.Step).init(&ctx, N);
    const rb2_t = try rb2.tensor();
    var cb2 = try ctx.beginCommandBuffer(true);
    errdefer cb2.release();
    var enc2 = try cb2.beginCompute();
    try qs.ops.fillAny(ctx.dev, &ctx.pipelines, &enc2, rb2_t, 7.5);
    enc2.end();
    try cb2.commitAsync();
    rb2.deinit(); // Drop CPU ref while cb2 is in flight!
    _ = try cb2.wait();
    ctx.waitForInflightHandlers();
}

test "gpu: #1022 WrapCache overlapping unequal spans (whole<->slice, reverse convergence, raw dual-handle refusal)" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const TOTAL_BYTES: usize = 64 * 1024;
    const SLICE_OFF: usize = 16 * 1024;
    const SLICE_BYTES: usize = 16 * 1024;
    const N_WHOLE: usize = TOTAL_BYTES / @sizeOf(f32);
    const N_SLICE: usize = SLICE_BYTES / @sizeOf(f32);
    const SLICE_ELEM_OFF: usize = SLICE_OFF / @sizeOf(f32);

    const backing = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(16384), TOTAL_BYTES);
    defer std.testing.allocator.free(backing);
    defer ctx.wraps.invalidateRange(backing.ptr, TOTAL_BYTES);
    const backing_f32: [*]f32 = @ptrCast(@alignCast(backing.ptr));

    // (a) Wrap whole [0, 64 KiB) then inner slice [16 KiB, 32 KiB) through `WrapCache`.
    // Single-owner `WrapCache` reuses the enclosing `MTLBuffer` with `byte_offset == SLICE_OFF`,
    // avoiding Metal's GPU-VA-tagged L2 incoherency across two `newBufferWithBytesNoCopy` handles.
    const v_whole = try ctx.wraps.wrapExternal(ctx.dev, backing.ptr, TOTAL_BYTES);
    const v_slice = try ctx.wraps.wrapExternal(ctx.dev, backing.ptr + SLICE_OFF, SLICE_BYTES);
    try std.testing.expectEqual(v_whole.mtl_buf, v_slice.mtl_buf);
    try std.testing.expectEqual(SLICE_OFF, v_slice.byte_offset);

    var t_whole = try qs.Tensor.initContiguous(v_whole.mtl_buf, v_whole.byte_offset, backing.ptr, &.{@intCast(N_WHOLE)}, .float32);
    t_whole.owner = v_whole.owner;
    var t_slice = try qs.Tensor.initContiguous(v_slice.mtl_buf, v_slice.byte_offset, backing.ptr + SLICE_OFF, &.{@intCast(N_SLICE)}, .float32);
    t_slice.owner = v_slice.owner;

    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void qs_k1022_fill(
        \\    device float* dst [[buffer(0)]],
        \\    constant float& val [[buffer(1)]],
        \\    uint tid [[thread_position_in_grid]]) {
        \\    dst[tid] = val;
        \\}
        \\kernel void qs_k1022_copy(
        \\    const device float* src [[buffer(0)]],
        \\    device float* out [[buffer(1)]],
        \\    uint tid [[thread_position_in_grid]]) {
        \\    out[tid] = src[tid];
        \\}
    ;
    const pso_fill = try ctx.pipelines.getOrCompile(ctx.dev, msl, "qs_k1022_fill", .fast);
    const pso_copy = try ctx.pipelines.getOrCompile(ctx.dev, msl, "qs_k1022_copy", .fast);

    var cap_arena = try ctx.createArena(2 * 1024 * 1024);
    defer cap_arena.deinit();
    var exec_arena = try ctx.createArena(2 * 1024 * 1024);
    defer exec_arena.deinit();

    const ticket = qs.op_contract.mintReplayTicket();

    // Case (a1): write WHOLE (42.5) -> read SLICE in one concurrent ReplayGraph.
    {
        @memset(backing_f32[0..N_WHOLE], -1.0);
        try cap_arena.reset();
        const out_t = try cap_arena.allocTensor(&.{@intCast(N_SLICE)}, .float32);
        var allocs = [_]qs.ext.replay.ArenaAlloc{
            .{ .old_off = out_t.byteOffset(), .size = qs.types.alignUp(@max(out_t.nbytes(), 16), qs.arena.ARENA_ALIGN) },
        };
        var out_specs = [_]qs.Tensor{out_t};

        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var enc: qs.Encoder = .{ .vt = ctx.dev.vt, .raw = null };
        try enc.attachRecorder(&graph);

        const fill_val: f32 = 42.5;
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_fill);
        try enc.setTensor(t_whole, 0);
        try enc.setValue(f32, &fill_val, 1);
        try enc.launchThreads(ticket, .{ @intCast(N_WHOLE), 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_copy);
        try enc.setTensorReadOnly(t_slice, 0);
        try enc.setTensor(out_t, 1);
        try enc.launchThreads(ticket, .{ @intCast(N_SLICE), 1, 1 }, .{ 256, 1, 1 });

        var sched = try graph.scheduleConcurrentGraph(&allocs, cap_arena.buf.raw, 0, true);
        defer sched.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(u32, 2), sched.n_waves);
        try std.testing.expect(graph.cmds.items[1].barrier_before);

        _ = try graph.compactGraphArena(&out_specs, &allocs, sched.cmd_waves, cap_arena.buf.raw, &exec_arena);

        var cb = try ctx.beginCommandBuffer(true);
        errdefer cb.release();
        var live_enc = try cb.beginComputeConcurrent();
        try live_enc.addHoldForBuf(v_whole.owner.?, v_whole.mtl_buf);
        try live_enc.addHoldForBuf(exec_arena.buf.ownerHold().?, exec_arena.buf.raw);
        try graph.replay(&live_enc, &.{});
        live_enc.end();
        _ = try cb.commitAndWait();

        const got: [*]const f32 = @ptrCast(@alignCast(out_specs[0].hostPtr().?));
        for (0..N_SLICE) |i| try std.testing.expectEqual(fill_val, got[i]);
    }

    // Case (a2) (reverse + WAW): write WHOLE (11.0) -> write SLICE (99.25) -> read WHOLE in one concurrent ReplayGraph.
    {
        @memset(backing_f32[0..N_WHOLE], -1.0);
        try cap_arena.reset();
        const out_t = try cap_arena.allocTensor(&.{@intCast(N_WHOLE)}, .float32);
        var allocs = [_]qs.ext.replay.ArenaAlloc{
            .{ .old_off = out_t.byteOffset(), .size = qs.types.alignUp(@max(out_t.nbytes(), 16), qs.arena.ARENA_ALIGN) },
        };
        var out_specs = [_]qs.Tensor{out_t};

        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var enc: qs.Encoder = .{ .vt = ctx.dev.vt, .raw = null };
        try enc.attachRecorder(&graph);

        const v1: f32 = 11.0;
        const v2: f32 = 99.25;
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_fill);
        try enc.setTensor(t_whole, 0);
        try enc.setValue(f32, &v1, 1);
        try enc.launchThreads(ticket, .{ @intCast(N_WHOLE), 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_fill);
        try enc.setTensor(t_slice, 0);
        try enc.setValue(f32, &v2, 1);
        try enc.launchThreads(ticket, .{ @intCast(N_SLICE), 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_copy);
        try enc.setTensorReadOnly(t_whole, 0);
        try enc.setTensor(out_t, 1);
        try enc.launchThreads(ticket, .{ @intCast(N_WHOLE), 1, 1 }, .{ 256, 1, 1 });

        var sched = try graph.scheduleConcurrentGraph(&allocs, cap_arena.buf.raw, 0, true);
        defer sched.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(u32, 3), sched.n_waves);
        try std.testing.expect(graph.cmds.items[1].barrier_before);
        try std.testing.expect(graph.cmds.items[2].barrier_before);

        _ = try graph.compactGraphArena(&out_specs, &allocs, sched.cmd_waves, cap_arena.buf.raw, &exec_arena);

        var cb = try ctx.beginCommandBuffer(true);
        errdefer cb.release();
        var live_enc = try cb.beginComputeConcurrent();
        try live_enc.addHoldForBuf(v_whole.owner.?, v_whole.mtl_buf);
        try live_enc.addHoldForBuf(exec_arena.buf.ownerHold().?, exec_arena.buf.raw);
        try graph.replay(&live_enc, &.{});
        live_enc.end();
        _ = try cb.commitAndWait();

        const got: [*]const f32 = @ptrCast(@alignCast(out_specs[0].hostPtr().?));
        for (0..N_WHOLE) |i| {
            const want: f32 = if (i >= SLICE_ELEM_OFF and i < SLICE_ELEM_OFF + N_SLICE) v2 else v1;
            try std.testing.expectEqual(want, got[i]);
        }
    }

    // (b) Reverse wrap order: slice wrapped BEFORE whole through `WrapCache` converges to one
    // handle, and executing write-slice -> read-whole on the converged pair produces exact bits.
    {
        const backing_b = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(16384), TOTAL_BYTES);
        defer std.testing.allocator.free(backing_b);
        defer ctx.wraps.invalidateRange(backing_b.ptr, TOTAL_BYTES);
        const b_f32: [*]f32 = @ptrCast(@alignCast(backing_b.ptr));
        @memset(b_f32[0..N_WHOLE], -2.0);

        const vb_slice_old = try ctx.wraps.wrapExternal(ctx.dev, backing_b.ptr + SLICE_OFF, SLICE_BYTES);
        const vb_whole = try ctx.wraps.wrapExternal(ctx.dev, backing_b.ptr, TOTAL_BYTES);
        try std.testing.expect(vb_whole.mtl_buf != vb_slice_old.mtl_buf);

        const vb_slice = try ctx.wraps.wrapExternal(ctx.dev, backing_b.ptr + SLICE_OFF, SLICE_BYTES);
        try std.testing.expectEqual(vb_whole.mtl_buf, vb_slice.mtl_buf);
        try std.testing.expectEqual(SLICE_OFF, vb_slice.byte_offset);
        const hit_b = ctx.wraps.lookupExternal(backing_b.ptr + SLICE_OFF, SLICE_BYTES) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(vb_whole.mtl_buf, hit_b.mtl_buf);
        try std.testing.expectEqual(SLICE_OFF, hit_b.byte_offset);

        var tb_whole = try qs.Tensor.initContiguous(vb_whole.mtl_buf, vb_whole.byte_offset, backing_b.ptr, &.{@intCast(N_WHOLE)}, .float32);
        tb_whole.owner = vb_whole.owner;
        var tb_slice = try qs.Tensor.initContiguous(vb_slice.mtl_buf, vb_slice.byte_offset, backing_b.ptr + SLICE_OFF, &.{@intCast(N_SLICE)}, .float32);
        tb_slice.owner = vb_slice.owner;

        try cap_arena.reset();
        const out_t = try cap_arena.allocTensor(&.{@intCast(N_WHOLE)}, .float32);
        var allocs = [_]qs.ext.replay.ArenaAlloc{
            .{ .old_off = out_t.byteOffset(), .size = qs.types.alignUp(@max(out_t.nbytes(), 16), qs.arena.ARENA_ALIGN) },
        };
        var out_specs = [_]qs.Tensor{out_t};

        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var enc: qs.Encoder = .{ .vt = ctx.dev.vt, .raw = null };
        try enc.attachRecorder(&graph);

        const slice_val: f32 = 73.75;
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_fill);
        try enc.setTensor(tb_slice, 0);
        try enc.setValue(f32, &slice_val, 1);
        try enc.launchThreads(ticket, .{ @intCast(N_SLICE), 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_copy);
        try enc.setTensorReadOnly(tb_whole, 0);
        try enc.setTensor(out_t, 1);
        try enc.launchThreads(ticket, .{ @intCast(N_WHOLE), 1, 1 }, .{ 256, 1, 1 });

        var sched = try graph.scheduleConcurrentGraph(&allocs, cap_arena.buf.raw, 0, true);
        defer sched.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(u32, 2), sched.n_waves);
        try std.testing.expect(graph.cmds.items[1].barrier_before);

        _ = try graph.compactGraphArena(&out_specs, &allocs, sched.cmd_waves, cap_arena.buf.raw, &exec_arena);

        var cb = try ctx.beginCommandBuffer(true);
        errdefer cb.release();
        var live_enc = try cb.beginComputeConcurrent();
        try live_enc.addHoldForBuf(vb_whole.owner.?, vb_whole.mtl_buf);
        try live_enc.addHoldForBuf(exec_arena.buf.ownerHold().?, exec_arena.buf.raw);
        try graph.replay(&live_enc, &.{});
        live_enc.end();
        _ = try cb.commitAndWait();

        const got: [*]const f32 = @ptrCast(@alignCast(out_specs[0].hostPtr().?));
        for (0..N_WHOLE) |i| {
            const want: f32 = if (i >= SLICE_ELEM_OFF and i < SLICE_ELEM_OFF + N_SLICE) slice_val else -2.0;
            try std.testing.expectEqual(want, got[i]);
        }
    }

    // (c) Two raw handles bypassing `WrapCache` (`Buffer.wrapExternalNoCopy`) MUST be refused
    // by `ReplayGraph` with `Error.UnsupportedOperation` (naming both bindings) rather than
    // silently reading stale data across incoherent Apple Silicon GPU-VA L2 lines.
    {
        const raw_whole = try qs.Buffer.wrapExternalNoCopy(ctx.dev, backing.ptr, TOTAL_BYTES);
        defer qs.Buffer.releaseRaw(ctx.dev.vt, raw_whole.mtl_buf);
        const raw_slice = try qs.Buffer.wrapExternalNoCopy(ctx.dev, backing.ptr + SLICE_OFF, SLICE_BYTES);
        defer qs.Buffer.releaseRaw(ctx.dev.vt, raw_slice.mtl_buf);
        try std.testing.expect(raw_whole.mtl_buf != raw_slice.mtl_buf);

        const tr_whole = try qs.Tensor.initContiguous(raw_whole.mtl_buf, raw_whole.byte_offset, backing.ptr, &.{@intCast(N_WHOLE)}, .float32);
        const tr_slice = try qs.Tensor.initContiguous(raw_slice.mtl_buf, raw_slice.byte_offset, backing.ptr + SLICE_OFF, &.{@intCast(N_SLICE)}, .float32);

        try cap_arena.reset();
        const out_t = try cap_arena.allocTensor(&.{@intCast(N_SLICE)}, .float32);
        var allocs = [_]qs.ext.replay.ArenaAlloc{
            .{ .old_off = out_t.byteOffset(), .size = qs.types.alignUp(@max(out_t.nbytes(), 16), qs.arena.ARENA_ALIGN) },
        };

        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var enc: qs.Encoder = .{ .vt = ctx.dev.vt, .raw = null };
        try enc.attachRecorder(&graph);

        const fill_val: f32 = 42.5;
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_fill);
        try enc.setTensor(tr_whole, 0);
        try enc.setValue(f32, &fill_val, 1);
        try enc.launchThreads(ticket, .{ @intCast(N_WHOLE), 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_copy);
        try enc.setTensorReadOnly(tr_slice, 0);
        try enc.setTensor(out_t, 1);
        try enc.launchThreads(ticket, .{ @intCast(N_SLICE), 1, 1 }, .{ 256, 1, 1 });

        try std.testing.expectError(qs.Error.UnsupportedOperation, graph.scheduleConcurrentGraph(&allocs, cap_arena.buf.raw, 0, true));
        const conflict = graph.last_alias_conflict orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(@as(u32, 0), conflict.a.cmd_index);
        try std.testing.expectEqual(@as(u8, 0), conflict.a.slot);
        try std.testing.expectEqual(@as(?*anyopaque, raw_whole.mtl_buf), conflict.a.mtl_buf);
        try std.testing.expectEqual(@as(u32, 1), conflict.b.cmd_index);
        try std.testing.expectEqual(@as(u8, 0), conflict.b.slot);
        try std.testing.expectEqual(@as(?*anyopaque, raw_slice.mtl_buf), conflict.b.mtl_buf);

        try std.testing.expectError(qs.Error.UnsupportedOperation, graph.scheduleConcurrentGraph(&allocs, cap_arena.buf.raw, 0, false));
    }
}

test "gpu: #875 CbC Metal reflection, compiler const refusal, and verify-readonly-inputs" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // 1. MTLPipelineOptionBindingInfo reflection across:
    //   slot 0: const device float*        (read-only -> bit 0 clear)
    //   slot 1: const constant float&      (read-only -> bit 1 clear)
    //   slot 2: device float*              (written -> bit 2 set)
    //   slot 3: device atomic<uint>*       (atomic write -> bit 3 set)
    //   slot 4: device float*              (read-only body, declared device -> bit 4 set)
    //   slot 5: const device float*        (cast-away const write -> bit 5 clear; caught by verify mode)
    const refl_msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void qs_p875_refl(
        \\    const device float* ro_dev [[buffer(0)]],
        \\    const constant float& ro_const [[buffer(1)]],
        \\    device float* rw_dev [[buffer(2)]],
        \\    device atomic<uint>* rw_atom [[buffer(3)]],
        \\    device float* dev_only_read [[buffer(4)]],
        \\    const device float* cast_write [[buffer(5)]],
        \\    uint tid [[thread_position_in_grid]]) {
        \\    float v = ro_dev[tid] + ro_const + dev_only_read[tid];
        \\    rw_dev[tid] = v;
        \\    atomic_fetch_add_explicit(&rw_atom[0], 1u, memory_order_relaxed);
        \\    ((device float*)cast_write)[tid] = v;
        \\}
    ;
    const pso_refl = try ctx.pipelines.getOrCompile(ctx.dev, refl_msl, "qs_p875_refl", .fast);
    const mask = pso_refl.written_slots orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, (1 << 2) | (1 << 3) | (1 << 4)), mask);

    // 2. Compiler-checked signature: a plain write to an undeclared input fails compilation,
    //    while declaring `write_inputs = 1 << 0` emits `device float*` and reflects slot 0 written.
    var arena = try ctx.createArena(64 * 1024);
    defer arena.deinit();
    const x_t = try arena.allocTensor(&.{16}, .float32);
    const y_t = try arena.allocTensor(&.{16}, .float32);
    @memset(x_t.hostSlice(f32).?, 1.0);
    @memset(y_t.hostSlice(f32).?, 0.0);

    const plain_write_ro: quickmlx.custom_kernel.KernelDesc = .{
        .name = "cbc_plain_write_ro",
        .input_names = &.{"x"},
        .output_names = &.{"y"},
        .source = "uint i = thread_position_in_grid.x; if (i < 16u) { x[i] = 2.0f; y[i] = x[i]; }",
        .write_inputs = 0,
    };
    {
        var gen_bad = try quickmlx.custom_kernel.generateSource(std.testing.allocator, plain_write_ro, &.{x_t}, &.{y_t}, &.{});
        defer gen_bad.deinit(std.testing.allocator);
        try std.testing.expectError(
            qs.Error.PipelineCompileFailed,
            quickmlx.custom_kernel.compileGenerated(ctx.dev, &ctx.pipelines, &gen_bad, .fast),
        );
    }
    var plain_write_rw = plain_write_ro;
    plain_write_rw.name = "cbc_plain_write_rw";
    plain_write_rw.write_inputs = 1 << 0;
    {
        var gen_ok = try quickmlx.custom_kernel.generateSource(std.testing.allocator, plain_write_rw, &.{x_t}, &.{y_t}, &.{});
        defer gen_ok.deinit(std.testing.allocator);
        const pso_ok = try quickmlx.custom_kernel.compileGenerated(ctx.dev, &ctx.pipelines, &gen_ok, .fast);
        const ok_ws = pso_ok.written_slots orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(@as(u32, (1 << 0) | (1 << 1)), ok_ws);
        try std.testing.expectEqual(
            @as(u32, 1 << 0),
            try quickmlx.custom_kernel.writtenInputsFromPipeline(pso_ok, &.{x_t}, gen_ok.shape_infos),
        );
    }

    // 3. Under `-Dverify-readonly-inputs`:
    //    (a) ReplayGraph catches a cast-away write to an undeclared read-only input (`ImmutableBuffer`).
    //    (b) ReplayGraph passes when a shared backing buffer (`arena`) has a declared-written input
    //        mutated in place while the read-only input on the same backing buffer is untouched.
    if (comptime qs.verify_readonly.VERIFY_READONLY_INPUTS) {
        const ro_shared = try arena.allocTensor(&.{16}, .float32);
        const rw_shared = try arena.allocTensor(&.{16}, .float32);
        const out_shared = try arena.allocTensor(&.{16}, .float32);
        @memset(ro_shared.hostSlice(f32).?, 3.0);
        @memset(rw_shared.hostSlice(f32).?, 4.0);
        @memset(out_shared.hostSlice(f32).?, 0.0);

        // (a) Undeclared cast-away write on `ro_shared` MUST fail verify with ImmutableBuffer.
        const cast_desc: quickmlx.custom_kernel.KernelDesc = .{
            .name = "cbc_replay_cast_escape",
            .input_names = &.{"ro_in"},
            .output_names = &.{"out"},
            .source = "uint i = thread_position_in_grid.x; if (i < 16u) { ((device float*)ro_in)[i] = 99.0f; out[i] = 1.0f; }",
            .write_inputs = 0,
        };
        var g_bad = qs.ReplayGraph.init(std.testing.allocator);
        defer g_bad.deinit();
        var rec_bad: qs.Encoder = .{ .vt = ctx.dev.vt, .raw = null };
        try rec_bad.attachRecorder(&g_bad);
        try quickmlx.custom_kernel.dispatch(std.testing.allocator, ctx.dev, &ctx.pipelines, &rec_bad, cast_desc, &.{ro_shared}, &.{out_shared}, &.{}, .{ 16, 1, 1 }, .{ 16, 1, 1 });
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            try std.testing.expectError(qs.Error.ImmutableBuffer, g_bad.replay(&enc, &.{}));
            enc.end();
        }

        // (b) Shared backing buffer: declared-written `rw_shared` mutated while `ro_shared` untouched -> PASS.
        @memset(ro_shared.hostSlice(f32).?, 3.0);
        const good_shared_desc: quickmlx.custom_kernel.KernelDesc = .{
            .name = "cbc_replay_shared_backing_ok",
            .input_names = &.{ "ro_in", "rw_in" },
            .output_names = &.{"out"},
            .source = "uint i = thread_position_in_grid.x; if (i < 16u) { rw_in[i] = ro_in[i] + 10.0f; out[i] = rw_in[i]; }",
            .write_inputs = 1 << 1,
        };
        var g_ok = qs.ReplayGraph.init(std.testing.allocator);
        defer g_ok.deinit();
        var rec_ok: qs.Encoder = .{ .vt = ctx.dev.vt, .raw = null };
        try rec_ok.attachRecorder(&g_ok);
        try quickmlx.custom_kernel.dispatch(std.testing.allocator, ctx.dev, &ctx.pipelines, &rec_ok, good_shared_desc, &.{ ro_shared, rw_shared }, &.{out_shared}, &.{}, .{ 16, 1, 1 }, .{ 16, 1, 1 });
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            if (ro_shared.owner) |own| try cb.addGraphHold(own);
            var enc = try cb.beginCompute();
            try g_ok.replay(&enc, &.{});
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(@as(f32, 13.0), rw_shared.hostSlice(f32).?[0]);
        try std.testing.expectEqual(@as(f32, 13.0), out_shared.hostSlice(f32).?[0]);
    }
}

test "gpu: #875 live encoder qs_ck dispatch refused under verify mode" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024);
    defer arena.deinit();
    const ro = try arena.allocTensor(&.{16}, .float32);
    const out = try arena.allocTensor(&.{16}, .float32);
    @memset(ro.hostSlice(f32).?, 3.0);
    @memset(out.hostSlice(f32).?, 0.0);
    const tt = qs.op_contract.mintTestTicket();
    if (comptime qs.verify_readonly.VERIFY_READONLY_INPUTS) {
        const desc: quickmlx.custom_kernel.KernelDesc = .{
            .name = "cbc_live_enc_refusal",
            .input_names = &.{"ro_in"},
            .output_names = &.{"out"},
            .source = "uint i = thread_position_in_grid.x; if (i < 16u) { ((device float*)ro_in)[i] = 99.0f; out[i] = 1.0f; }",
        };
        var gen = try quickmlx.custom_kernel.generateSource(std.testing.allocator, desc, &.{ro}, &.{out}, &.{});
        defer gen.deinit(std.testing.allocator);
        const pso = try quickmlx.custom_kernel.compileGenerated(ctx.dev, &ctx.pipelines, &gen, .fast);
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso);
        try enc.setTensorReadOnly(ro, 0);
        try enc.setTensor(out, 1);
        try std.testing.expectError(qs.Error.UnsupportedOperation, enc.launchThreads(tt, .{ 16, 1, 1 }, .{ 16, 1, 1 }));
        try std.testing.expectError(qs.Error.UnsupportedOperation, enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 16, 1, 1 }));
        enc.end();
        try std.testing.expectEqual(@as(f32, 3.0), ro.hostSlice(f32).?[0]);
    } else {
        // Non-verify build: raw live-encoder dispatch of a clean `qs_ck_*` kernel succeeds
        // (avoids SkipZigTest on Lane A while exercising the same encoder path).
        const desc: quickmlx.custom_kernel.KernelDesc = .{
            .name = "cbc_live_enc_nonverify_ok",
            .input_names = &.{"ro_in"},
            .output_names = &.{"out"},
            .source = "uint i = thread_position_in_grid.x; if (i < 16u) { out[i] = ro_in[i] + 1.0f; }",
        };
        var gen = try quickmlx.custom_kernel.generateSource(std.testing.allocator, desc, &.{ro}, &.{out}, &.{});
        defer gen.deinit(std.testing.allocator);
        const pso = try quickmlx.custom_kernel.compileGenerated(ctx.dev, &ctx.pipelines, &gen, .fast);
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso);
        try enc.setTensorReadOnly(ro, 0);
        try enc.setTensor(out, 1);
        try enc.launchThreads(tt, .{ 16, 1, 1 }, .{ 16, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqual(@as(f32, 3.0), ro.hostSlice(f32).?[0]);
        try std.testing.expectEqual(@as(f32, 4.0), out.hostSlice(f32).?[0]);
    }
}

test "gpu: #875 MPP tensor<device const half> compile probe" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    // Positive control on NAX hardware: non-const `tensor<device half, ...>` compiles, proving
    // MPP headers and `matmul2d` syntax are valid so the `const` probe below fails specifically
    // on `const`-qualified element types. On non-NAX runners (e.g. paravirtual Metal 4.1), the
    // `const` probe still runs and fails closed with `PipelineCompileFailed` (no SkipZigTest).
    if (ctx.dev.info.supportsNax()) {
        const msl_ok =
            \\#include <metal_stdlib>
            \\#include <metal_tensor>
            \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
            \\using namespace metal;
            \\using namespace mpp::tensor_ops;
            \\kernel void qs_probe_875_mpp_nonconst(
            \\    device half* A [[buffer(0)]],
            \\    device half* B [[buffer(1)]],
            \\    device float* C [[buffer(2)]]) {
            \\    auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(32, 32));
            \\    auto tB = tensor<device half, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(32, 32));
            \\    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(C, dextents<int, 2>(32, 32));
            \\    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply);
            \\    matmul2d<desc, execution_simdgroups<4>> op;
            \\    auto c = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            \\    op.run(tA, tB, c);
            \\    c.store(tC);
            \\}
        ;
        _ = try ctx.pipelines.getOrCompile(ctx.dev, msl_ok, "qs_probe_875_mpp_nonconst", .fast);
    }
    const msl =
        \\#include <metal_stdlib>
        \\#include <metal_tensor>
        \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        \\using namespace metal;
        \\using namespace mpp::tensor_ops;
        \\kernel void qs_probe_875_mpp_const(
        \\    const device half* A [[buffer(0)]],
        \\    const device half* B [[buffer(1)]],
        \\    device float* C [[buffer(2)]]) {
        \\    auto tA = tensor<device const half, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(32, 32));
        \\    auto tB = tensor<device const half, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(32, 32));
        \\    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(C, dextents<int, 2>(32, 32));
        \\    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply);
        \\    matmul2d<desc, execution_simdgroups<4>> op;
        \\    auto c = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        \\    op.run(tA, tB, c);
        \\    c.store(tC);
        \\}
    ;
    // Metal 4.0 MPP rejects `const`-qualified element types in `matmul2d` (`static_assert` in
    // `MPPTensorOpsMatMul2dImpl.h`), so read-only `tensor_inline` views rely on
    // `-Dverify-readonly-inputs=true` rather than MSL `const`. If a future SDK accepts `const`
    // here, this probe turns red so the cast workarounds can be retired.
    try std.testing.expectError(
        qs.Error.PipelineCompileFailed,
        ctx.pipelines.getOrCompile(ctx.dev, msl, "qs_probe_875_mpp_const", .fast),
    );
}

test "gpu: TinyConstRing and MedConstRing boundary payloads and >64 consecutive pinned slots" {
    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    // Verify TinyConstRing/MedConstRing/HostBox boundary payloads (256 B, 260 B, 4096 B, 4100 B)
    // and >64 consecutive pinned MedConstRing slots (cursor advance past busy run).
    for ([_]usize{ 64, 65, 1024, 1025 }) |n_elems| {
        var host_buf: [1025]i32 = undefined;
        for (host_buf[0..n_elems], 0..) |*v, i| v.* = @as(i32, @intCast(i)) * 3 - 512;
        const arr = m.mlx_array_new_data(&host_buf, &[_]c_int{@intCast(n_elems)}, 1, .int32);
        defer _ = m.mlx_array_free(arr);
        var copy_arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(copy_arr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&copy_arr, arr, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const got = m.mlx_array_data_int32(copy_arr).?;
        for (host_buf[0..n_elems], 0..) |exp, i| {
            try std.testing.expectEqual(exp, got[i]);
        }
    }
    var pinned: [80]m.mlx_array = undefined;
    var p_count: usize = 0;
    defer for (pinned[0..p_count]) |a| {
        _ = m.mlx_array_free(a);
    };
    var med_payload: [128]i32 = undefined; // 512 B -> MedConstRing tier
    for (&pinned, 0..) |*slot, k| {
        for (&med_payload, 0..) |*v, i| v.* = @as(i32, @intCast(k * 1000 + i));
        slot.* = m.mlx_array_new_data(&med_payload, &[_]c_int{128}, 1, .int32);
        p_count += 1;
    }
    var last_copy = m.mlx_array_new();
    defer _ = m.mlx_array_free(last_copy);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&last_copy, pinned[pinned.len - 1], gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const got_last = m.mlx_array_data_int32(last_copy).?;
    for (0..128) |i| {
        try std.testing.expectEqual(@as(i32, @intCast((pinned.len - 1) * 1000 + i)), got_last[i]);
    }
}

test "gpu: #1155 encReplayBatch mutant-killing non-zero patch+rel offset readback and SIZE_MAX overflow parity" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void qs_1155_copy4_u32(
        \\    device const uint* src [[buffer(0)]],
        \\    device uint* dst [[buffer(1)]],
        \\    uint gid [[thread_position_in_grid]]) {
        \\    if (gid < 4u) dst[gid] = src[gid];
        \\}
    ;
    const pso_orig = try ctx.pipelines.getOrCompile(ctx.dev, msl, "qs_1155_copy4_u32", .fast);
    const orig_replay_batch = ctx.dev.vt.encReplayBatch orelse return;

    const Wrap = struct {
        var orig_fn: @TypeOf(orig_replay_batch) = undefined;
        var batch_calls: usize = 0;
        var vt: qs.backend.VTable = undefined;

        fn encReplayBatch(
            enc: *anyopaque,
            cmds: [*]const qs.backend.ReplayCmd,
            n_cmds: u32,
            binds: [*]const qs.backend.ReplayBind,
            n_binds: u32,
            bytes_pool: ?[*]const u8,
            bytes_pool_len: usize,
            patches: ?[*]const qs.backend.ReplayPatchTensor,
            n_patches: u32,
            barrier_mode: u8,
        ) qs.Error!void {
            batch_calls += 1;
            return orig_fn(enc, cmds, n_cmds, binds, n_binds, bytes_pool, bytes_pool_len, patches, n_patches, barrier_mode);
        }
    };
    Wrap.orig_fn = orig_replay_batch;
    Wrap.batch_calls = 0;
    Wrap.vt = ctx.dev.vt.*;
    Wrap.vt.encReplayBatch = Wrap.encReplayBatch;

    var pso = pso_orig;
    pso.vt = &Wrap.vt;

    var in_buf = try ctx.allocBuffer(64); // 16 x u32
    defer in_buf.deinit();
    var out_buf = try ctx.allocBuffer(16); // 4 x u32
    defer out_buf.deinit();

    const in_words = in_buf.sliceAs(u32, 16).?;
    for (0..4) |i| {
        in_words[i] = 0x1111_0000 + @as(u32, @intCast(i)); // off 0
        in_words[4 + i] = 0x2222_0000 + @as(u32, @intCast(i)); // off 16 (rel only)
        in_words[8 + i] = 0x3333_0000 + @as(u32, @intCast(i)); // off 32 (patch only)
        in_words[12 + i] = 0x4444_0000 + @as(u32, @intCast(i)); // off 48 (patch 32 + rel 16)
    }
    const out_words = out_buf.sliceAs(u32, 4).?;
    @memset(out_words, 0);

    // Record graph with non-zero b.offset_or_len == 16 on patch slot 0.
    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();
    var rec_enc: qs.Encoder = .{ .vt = &Wrap.vt, .raw = null };
    try rec_enc.attachRecorder(&graph);
    const ticket = qs.op_contract.mintTestTicket();
    const cap_in = try (try (try in_buf.asTensor(&.{4}, .uint32)).withPatch(0)).advanceBytes(16);
    const out_t = try out_buf.asTensor(&.{4}, .uint32);
    try rec_enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
    try rec_enc.setTensorReadOnly(cap_in, 0);
    try rec_enc.setTensor(out_t, 1);
    try rec_enc.launchThreads(ticket, .{ 4, 1, 1 }, .{ 4, 1, 1 });
    try graph.bakeReplayBatch();
    try std.testing.expect(graph.baked_valid);
    try std.testing.expectEqual(@as(usize, 16), graph.bindings.items[0].offset_or_len);

    // 1. Live replay with non-zero pt.byteOffset() == 32 -> combined offset 48 -> must read 0x4444_0000..3.
    const live_pt = try (try in_buf.asTensor(&.{16}, .uint32)).advanceBytes(32);
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        const saved_vt = enc.vt;
        enc.vt = &Wrap.vt;
        defer enc.vt = saved_vt;
        try enc.addHoldForBuf(out_buf.ownerHold().?, out_buf.raw);
        try graph.replayWithMode(&enc, &.{live_pt}, .scheduled);
        enc.vt = saved_vt;
        enc.end();
        _ = try cb.commitAndWait();
    }
    if (comptime !qs.verify_readonly.VERIFY_READONLY_INPUTS) {
        try std.testing.expectEqual(@as(usize, 1), Wrap.batch_calls);
    }
    try std.testing.expectEqualSlices(u32, &.{ 0x4444_0000, 0x4444_0001, 0x4444_0002, 0x4444_0003 }, out_words);

    // 2. SIZE_MAX overflow (`pt.byteOffset() + b.offset_or_len` wraps size_t) -> Error.InvalidShape (`QS_METAL_RC_BAD_SHAPE`).
    const overflow_pt = try live_pt.rebindBuffer(in_buf.raw, null, std.math.maxInt(usize) - 8, in_buf.ownerHold());
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        const saved_vt = enc.vt;
        enc.vt = &Wrap.vt;
        defer enc.vt = saved_vt;
        try std.testing.expectError(qs.Error.InvalidShape, graph.replayWithMode(&enc, &.{overflow_pt}, .scheduled));
        enc.vt = saved_vt;
        enc.end();
    }
}

test "gpu: #1060 stock utils() prelude (bf16 precise::exp/down_silu, fast::exp, atan2/fmod/sinh/rint, complex64_t, NSError text)" {
    const m = quickmlx.mlx;
    const gs = m.gpuStream();
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x1060_0001 });
    defer case.deinit();

    // 1. bfloat precise::exp + down_silu + fast::exp (fails to compile on pre-#1060 qs_prelude.h).
    {
        const n: usize = 8;
        const sh = [_]c_int{@intCast(n)};
        const vals_f32 = [_]f32{ -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0 };
        var in_bf16: [n]u16 = undefined;
        for (0..n) |i| {
            const u: u32 = @bitCast(vals_f32[i]);
            in_bf16[i] = @intCast((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
        }
        const x_op = try case.mlxInput("src_exp", .bfloat16, &.{@intCast(n)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &in_bf16 },
        });
        const inputs = m.mlx_vector_array_new_value(x_op.mlx_arr.?);
        defer _ = m.mlx_vector_array_free(inputs);

        const in_names = [_][*:0]const u8{"src"};
        const out_names = [_][*:0]const u8{ "out_silu", "out_fast" };
        const ivs = m.mlx_vector_string_new_data(&in_names, in_names.len);
        defer _ = m.mlx_vector_string_free(ivs);
        const ovs = m.mlx_vector_string_new_data(&out_names, out_names.len);
        defer _ = m.mlx_vector_string_free(ovs);

        const k = m.mlx_fast_metal_kernel_new(
            "qs_1060_bf16_exp",
            ivs,
            ovs,
            \\uint i = thread_position_in_grid.x;
            \\bfloat16_t v = src[i];
            \\bfloat16_t pe = metal::precise::exp(-v);
            \\auto pe_auto = metal::precise::exp(-v);
            \\out_silu[i] = v / (bfloat16_t(1.0f) + pe);
            \\out_fast[i] = (i == 3u) ? metal::fast::exp(v) : bfloat16_t(pe_auto);
            ,
            "",
            true,
            false,
        );
        defer _ = m.mlx_fast_metal_kernel_free(k);
        const cfg = m.mlx_fast_metal_kernel_config_new();
        defer _ = m.mlx_fast_metal_kernel_config_free(cfg);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sh, 1, .bfloat16));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sh, 1, .bfloat16));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(cfg, @intCast(n), 1, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_thread_group(cfg, @intCast(n), 1, 1));

        var outputs = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(outputs);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&outputs, k, inputs, cfg, gs));
        var y_silu = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_silu);
        var y_fast = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_fast);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&y_silu, outputs, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&y_fast, outputs, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_silu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_fast));
        const got_silu = m.mlx_array_data_bfloat16(y_silu).?;
        const got_fast = m.mlx_array_data_bfloat16(y_fast).?;
        // At x = 0.0 (idx 3): silu(0) == 0.0 (0x0000), exp(0) == 1.0 (0x3F80).
        try std.testing.expectEqual(@as(u16, 0x0000), got_silu[3]);
        try std.testing.expectEqual(@as(u16, 0x3F80), got_fast[3]);
    }

    // 2. bfloat atan2/fmod/sinh/rint (P07) + complex64_t body arithmetic (P16).
    {
        const sh = [_]c_int{4};
        const a_bf = [_]u16{ 0x3F80, 0x4000, 0xBF80, 0x4040 }; // 1.0, 2.0, -1.0, 3.0
        const x_op = try case.mlxInput("src_math", .bfloat16, &.{4}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &a_bf },
        });
        const inputs = m.mlx_vector_array_new_value(x_op.mlx_arr.?);
        defer _ = m.mlx_vector_array_free(inputs);

        const in_names = [_][*:0]const u8{"src"};
        const out_names = [_][*:0]const u8{"dst"};
        const ivs = m.mlx_vector_string_new_data(&in_names, 1);
        defer _ = m.mlx_vector_string_free(ivs);
        const ovs = m.mlx_vector_string_new_data(&out_names, 1);
        defer _ = m.mlx_vector_string_free(ovs);

        const k = m.mlx_fast_metal_kernel_new(
            "qs_1060_bf16_math_complex",
            ivs,
            ovs,
            \\uint i = thread_position_in_grid.x;
            \\bfloat16_t v = src[i];
            \\bfloat16_t m = metal::atan2(v, bfloat16_t(1.0f)) + metal::fmod(v, bfloat16_t(2.0f))
            \\             + metal::sinh(v) + metal::rint(v);
            \\complex64_t z = complex64_t(float(m), 1.0f) * complex64_t(1.0f, -1.0f);
            \\dst[i] = bfloat16_t(z.real);
            ,
            "",
            true,
            false,
        );
        defer _ = m.mlx_fast_metal_kernel_free(k);
        const cfg = m.mlx_fast_metal_kernel_config_new();
        defer _ = m.mlx_fast_metal_kernel_config_free(cfg);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sh, 1, .bfloat16));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(cfg, 4, 1, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_thread_group(cfg, 4, 1, 1));

        var outputs = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(outputs);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&outputs, k, inputs, cfg, gs));
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&y, outputs, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y));
        const got = m.mlx_array_data_bfloat16(y).?;
        // Ensure finite non-NaN output produced from complex64_t * complex64_t.
        for (0..4) |i| try std.testing.expect((got[i] & 0x7FFF) < 0x7F80);
    }

    // 3. Compile failure propagates the Metal compiler NSError text into MLX's error handler (#1060).
    {
        const ErrCapture = struct {
            buf: [512]u8 = @splat(0),
            len: usize = 0,
            calls: usize = 0,
            fn onErr(msg: [*:0]const u8, data: ?*anyopaque) callconv(.c) void {
                const self: *@This() = @ptrCast(@alignCast(data.?));
                const s_msg = std.mem.span(msg);
                const take = @min(s_msg.len, self.buf.len);
                @memcpy(self.buf[0..take], s_msg[0..take]);
                self.len = take;
                self.calls += 1;
            }
        };
        var cap: ErrCapture = .{};
        m.mlx_set_error_handler(ErrCapture.onErr, &cap, null);
        defer m.mlx_set_error_handler(null, null, null);

        const sh = [_]c_int{2};
        const a_f32 = [_]f32{ 1.0, 2.0 };
        const x_op = try case.mlxInput("src_err", .float32, &.{2}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &a_f32 },
        });
        const inputs = m.mlx_vector_array_new_value(x_op.mlx_arr.?);
        defer _ = m.mlx_vector_array_free(inputs);

        const in_names = [_][*:0]const u8{"src"};
        const out_names = [_][*:0]const u8{"dst"};
        const ivs = m.mlx_vector_string_new_data(&in_names, 1);
        defer _ = m.mlx_vector_string_free(ivs);
        const ovs = m.mlx_vector_string_new_data(&out_names, 1);
        defer _ = m.mlx_vector_string_free(ovs);

        const bad_k = m.mlx_fast_metal_kernel_new(
            "qs_1060_bad_compile",
            ivs,
            ovs,
            "uint i = thread_position_in_grid.x; dst[i] = definitely_undeclared_ident_1060(src[i]);",
            "",
            true,
            false,
        );
        defer _ = m.mlx_fast_metal_kernel_free(bad_k);
        const cfg = m.mlx_fast_metal_kernel_config_new();
        defer _ = m.mlx_fast_metal_kernel_config_free(cfg);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sh, 1, .float32));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(cfg, 2, 1, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_thread_group(cfg, 2, 1, 1));

        var outputs = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(outputs);
        try std.testing.expectEqual(m.MLX_ERR, m.mlx_fast_metal_kernel_apply(&outputs, bad_k, inputs, cfg, gs));
        try std.testing.expect(cap.calls >= 1);
        const msg = cap.buf[0..cap.len];
        try std.testing.expect(std.mem.indexOf(u8, msg, "PipelineCompileFailed:") != null);
        try std.testing.expect(std.mem.indexOf(u8, msg, "definitely_undeclared_ident_1060") != null);
    }
    try case.finish();
}

test "gpu: #1244 a wait polls for its bound, then blocks" {
    const Gate = struct {
        const SignalWhen = enum { blocked, spin_poll };
        fn signalWhenObserved(ev: qs.Event, when: SignalWhen) void {
            // Bounded wait (hang guard only, never a timing assertion): release the shared event
            // once `qs_cmdbuf_wait` has deterministically entered the target wait path.
            const step_ts: std.c.timespec = .{ .sec = 0, .nsec = std.time.ns_per_ms };
            var i: usize = 0;
            while (i < 2000) : (i += 1) {
                if (qs.backend.metal.waitStatsForTest()) |st| {
                    const ready = switch (when) {
                        .blocked => st.blocked > 0,
                        .spin_poll => st.spin_polls > 0,
                    };
                    if (ready) break;
                }
                _ = std.c.nanosleep(&step_ts, null);
            }
            ev.signalCpu(1);
        }
        fn runWait(ctx: *qs.Context, spin_ns: u64, when: SignalWhen) !qs.backend.metal.WaitStats {
            qs.backend.metal.resetWaitStatsForTest();
            var ev = try ctx.dev.createSharedEvent();
            defer ev.deinit();
            var cb = try ctx.beginCommandBuffer(false);
            cb.wait_spin_ns = spin_ns;
            try cb.waitSharedEvent(ev, 1);
            try cb.commitAsync();
            const opener = try std.Thread.spawn(.{}, signalWhenObserved, .{ ev, when });
            defer opener.join();
            _ = try cb.wait();
            return qs.backend.metal.waitStatsForTest() orelse error.SkipZigTest;
        }
    };
    var ctx = try qs.Context.initBackend(std.testing.allocator, .metal);
    defer ctx.deinit();
    if (qs.backend.metal.waitStatsForTest() == null) return error.SkipZigTest;

    // 1. spin_ns == 0: skips the polling loop completely and blocks in waitUntilCompleted.
    const no_spin = try Gate.runWait(&ctx, 0, .blocked);
    try std.testing.expectEqual(@as(u64, 0), no_spin.spin_polls);
    try std.testing.expectEqual(@as(u64, 0), no_spin.spin_bounded_exits);
    try std.testing.expectEqual(@as(u64, 1), no_spin.blocked);

    // 2. Bounded spin exceeded while GPU is held back: polls > 0 times, exits the spin loop
    //    because the bound expired, and then falls through to waitUntilCompleted.
    const bounded = try Gate.runWait(&ctx, 50 * std.time.ns_per_ms, .blocked);
    try std.testing.expect(bounded.spin_polls > 0);
    try std.testing.expectEqual(@as(u64, 1), bounded.spin_bounded_exits);
    try std.testing.expectEqual(@as(u64, 1), bounded.blocked);

    // 3. Fast completion inside the spin bound: polls > 0 times and finishes without blocking.
    const fast = try Gate.runWait(&ctx, 2 * std.time.ns_per_s, .spin_poll);
    try std.testing.expect(fast.spin_polls > 0);
    try std.testing.expectEqual(@as(u64, 0), fast.spin_bounded_exits);
    try std.testing.expectEqual(@as(u64, 0), fast.blocked);
}

test "gpu: #1309 failed command buffer reports Metal status, NSError domain/code/msg, and leaves process usable" {
    const Capture = struct {
        buf: [1024]u8 = @splat(0),
        len: usize = 0,
        calls: usize = 0,

        fn onErr(msg: [*:0]const u8, data: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(data.?));
            const s = std.mem.span(msg);
            if (self.calls == 0) {
                const n = @min(s.len, self.buf.len);
                @memcpy(self.buf[0..n], s[0..n]);
                self.len = n;
            }
            self.calls += 1;
        }
    };

    const ok_msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void qs_1309_ok_k(
        \\    device uint* out [[buffer(0)]],
        \\    uint gid [[thread_position_in_grid]]) {
        \\    if (gid == 0u) out[0] = 0xCAFEBABEu;
        \\}
    ;

    // 1. Direct Context / CommandBuffer path on a worker thread: an unsignaled MTLSharedEvent
    //    wait times out in Metal (deterministic MTLCommandBufferStatusError / Timeout), surfacing
    //    status, domain, code, and msg on that thread, recovering on the same Context, and NOT
    //    contaminating another thread's lastError() (e.g. a subsequent main-thread missing-function
    //    compile error still reports "not found").
    {
        const WorkerState = struct {
            failed_ok: bool = false,
            err_matched: bool = false,
            recovered_ok: bool = false,
        };
        const Worker = struct {
            fn run(st: *WorkerState) void {
                var ctx = qs.Context.initBackend(std.heap.page_allocator, .metal) catch return;
                defer ctx.deinit();

                const pso_ok = ctx.pipelines.getOrCompile(ctx.dev, ok_msl, "qs_1309_ok_k", .precise) catch return;
                var case = test_operands.Case.init(&ctx, std.heap.page_allocator, .{ .seed = 0x1309_0001 }) catch return;
                defer case.deinit();
                const out_op = case.output("out", .uint32, &.{4}, .{ .layout = .packed_no_contract }) catch return;
                const out_u32 = out_op.tensor.hostSlice(u32) orelse return;
                @memset(out_u32[0..4], 0);

                const tt = qs.op_contract.mintTestTicket();
                var never_ev = ctx.dev.createSharedEvent() catch return;
                defer never_ev.deinit();
                {
                    var cb = ctx.beginCommandBuffer(false) catch return;
                    defer cb.release();
                    cb.wait_spin_ns = 0;
                    cb.waitSharedEvent(never_ev, 1) catch return;
                    var enc = cb.beginCompute() catch return;
                    enc.bindPipeline(tt, pso_ok) catch return;
                    enc.setTensor(out_op.tensor, 0) catch return;
                    enc.launchThreads(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }) catch return;
                    enc.end();
                    if (cb.commitAndWait()) |_| {
                        return;
                    } else |e| {
                        st.failed_ok = (e == error.CommandBufferExecutionFailed);
                    }
                }

                const detail = qs.lastError();
                st.err_matched =
                    (std.mem.indexOf(u8, detail, "status=5(Error)") != null) and
                    (std.mem.indexOf(u8, detail, "domain=MTLCommandBufferErrorDomain") != null) and
                    (std.mem.indexOf(u8, detail, "code=2(Timeout)") != null) and
                    (std.mem.indexOf(u8, detail, "msg=\"") != null);

                // Process & same Context remain usable immediately after a terminal GPU fault.
                {
                    var cb = ctx.beginCommandBuffer(false) catch return;
                    defer cb.release();
                    var enc = cb.beginCompute() catch return;
                    enc.bindPipeline(tt, pso_ok) catch return;
                    enc.setTensor(out_op.tensor, 0) catch return;
                    enc.launchThreads(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }) catch return;
                    enc.end();
                    _ = cb.commitAndWait() catch return;
                }
                const want_out = [_]u32{ 0xCAFEBABE, 0, 0, 0 };
                if (out_op.expectEqual(u32, &want_out)) |_| {
                    st.recovered_ok = true;
                } else |_| {
                    st.recovered_ok = false;
                }
                case.finish() catch {
                    st.recovered_ok = false;
                };
            }
        };
        var ws: WorkerState = .{};
        const th = try std.Thread.spawn(.{}, Worker.run, .{&ws});
        th.join();
        try std.testing.expect(ws.failed_ok);
        try std.testing.expect(ws.err_matched);
        try std.testing.expect(ws.recovered_ok);

        // Cross-thread isolation: main thread's subsequent unrelated compile error MUST NOT be
        // masked by the worker thread's command buffer timeout.
        var main_ctx = try qs.Context.initBackend(std.testing.allocator, .metal);
        defer main_ctx.deinit();
        try std.testing.expectError(
            error.PipelineCompileFailed,
            main_ctx.pipelines.getOrCompile(main_ctx.dev, ok_msl, "qs_1309_missing_k", .precise),
        );
        const main_err = qs.lastError();
        try std.testing.expect(std.mem.indexOf(u8, main_err, "not found") != null);
        try std.testing.expect(std.mem.indexOf(u8, main_err, "Timeout") == null);
    }

    // 2. MLX path: real failing Metal command buffer inside mlx_array_eval propagates Metal cause
    //    into mlx's error handler & latched error text, and leaves the MLX runtime usable.
    {
        const m = quickmlx.mlx;
        defer m.shutdown();
        var cap: Capture = .{};
        m.mlx_set_error_handler(&Capture.onErr, &cap, null);
        defer m.mlx_set_error_handler(null, null, null);
        m.dropLatchedErrorUnless(false);

        const s = m.mlx_default_gpu_stream_new();
        defer _ = m.mlx_stream_free(s);
        const ctx = try m.getContext();
        var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x1309_0002 });
        defer case.deinit();
        const a = (try case.mlxInput("a", .float32, &.{4}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &.{ 3.0, 3.0, 3.0, 3.0 } },
        })).mlx_arr.?;
        const b = (try case.mlxInput("b", .float32, &.{4}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &.{ 4.0, 4.0, 4.0, 4.0 } },
        })).mlx_arr.?;
        // Ensure any prior eager work is flushed before arming the next CB wait event.
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));

        var never_ev = try m.createSharedEventForTest();
        defer never_ev.deinit();
        m.armNextEagerWaitEventForTest(never_ev, 1);
        defer m.armNextEagerWaitEventForTest(null, 0);

        var fail_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(fail_out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&fail_out, a, b, s));
        try std.testing.expect(m.mlx_array_eval(fail_out) != 0);

        try std.testing.expect(cap.calls >= 1);
        const err_msg = cap.buf[0..cap.len];
        try std.testing.expect(std.mem.indexOf(u8, err_msg, "CommandBufferExecutionFailed") != null);
        try std.testing.expect(std.mem.indexOf(u8, err_msg, "status=5(Error)") != null);
        try std.testing.expect(std.mem.indexOf(u8, err_msg, "domain=MTLCommandBufferErrorDomain") != null);
        try std.testing.expect(std.mem.indexOf(u8, err_msg, "code=2(Timeout)") != null);
        try std.testing.expect(std.mem.indexOf(u8, err_msg, "msg=\"") != null);

        var latched_buf: [1024]u8 = undefined;
        const latched = m.takeError(&latched_buf) orelse return error.TestExpectedEqual;
        try std.testing.expect(std.mem.indexOf(u8, latched, "status=5(Error)") != null);
        try std.testing.expect(std.mem.indexOf(u8, latched, "code=2(Timeout)") != null);

        // MLX runtime stays usable immediately after the failed command buffer.
        var ok_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(ok_out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&ok_out, a, b, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ok_out));
        const ok_ptr = m.mlx_array_data_float32(ok_out) orelse return error.TestExpectedEqual;
        try std.testing.expectEqualSlices(f32, &.{ 7.0, 7.0, 7.0, 7.0 }, ok_ptr[0..4]);
        try case.finish();
    }
}

test "gpu: #484 qs_encoder_replay_batch inline-scalar patching and divisible dispatchThreads promotion" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void qs_484_scale_add(
        \\    device const float* x [[buffer(0)]],
        \\    constant float& alpha [[buffer(1)]],
        \\    device float* y [[buffer(2)]],
        \\    constant uint& n [[buffer(3)]],
        \\    uint gid [[thread_position_in_grid]])
        \\{
        \\    if (gid < n) y[gid] = x[gid] * alpha + 1.0f;
        \\}
    ;
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, msl, "qs_484_scale_add", .precise);

    const Wrap = struct {
        var vt: qs.backend.VTable = undefined;
        var orig_batch: @TypeOf(qs.backend.metal.vtable.encReplayBatch.?) = undefined;
        var batch_calls: usize = 0;

        fn replayBatch(
            enc_raw: *anyopaque,
            cmds: [*]const qs.backend.ReplayCmd,
            n_cmds: u32,
            binds: [*]const qs.backend.ReplayBind,
            n_binds: u32,
            bytes_pool: ?[*]const u8,
            bytes_pool_len: usize,
            patches: ?[*]const qs.backend.ReplayPatchTensor,
            n_patches: u32,
            barrier_mode: u8,
        ) qs.Error!void {
            batch_calls += 1;
            return orig_batch(enc_raw, cmds, n_cmds, binds, n_binds, bytes_pool, bytes_pool_len, patches, n_patches, barrier_mode);
        }
    };
    Wrap.vt = ctx.dev.vt.*;
    Wrap.orig_batch = ctx.dev.vt.encReplayBatch.?;
    Wrap.vt.encReplayBatch = Wrap.replayBatch;
    Wrap.batch_calls = 0;

    const n: u32 = 64;
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x4840_0001 });
    defer case.deinit();

    var x_vals: [n]f32 = undefined;
    for (0..n) |i| x_vals[i] = @as(f32, @floatFromInt(i)) * 0.5 - 4.0;
    const x_op = try case.input("x", .float32, &.{@intCast(n)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &x_vals } });
    const y_ref_op = try case.output("y_ref", .float32, &.{@intCast(n)}, .{ .layout = .packed_no_contract });
    const y_baked_op = try case.output("y_baked", .float32, &.{@intCast(n)}, .{ .layout = .packed_no_contract });

    const x_t = x_op.tensor;
    const y_ref_t = y_ref_op.tensor;
    const y_baked_t = y_baked_op.tensor;
    const y_ref_s: [*]f32 = @ptrCast(@alignCast(y_ref_t.hostPtr().?));
    const y_baked_s: [*]f32 = @ptrCast(@alignCast(y_baked_t.hostPtr().?));

    // Record graph using a dynamic inline scalar at patch slot 1 (with non-zero offset 4 into an
    // 8-byte inline pair to also exercise span_len + delta bounds inside qs_encoder_replay_batch)
    // and divisible dispatchThreads (64, 1, 1) / tg (32, 1, 1) -> promoted to threadgroups (2, 1, 1).
    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();
    var rec_enc: qs.Encoder = .{ .vt = &Wrap.vt, .raw = null };
    try rec_enc.attachRecorder(&graph);
    const ticket = qs.op_contract.mintTestTicket();
    var pso_wrapped = pso;
    pso_wrapped.vt = &Wrap.vt;

    const cap_pair = [2]f32{ 0.0, 1.0 };
    const cap_alpha = try (try (try qs.Tensor.initInline(&cap_pair, &.{2}, .float32)).withPatch(1)).advanceBytes(4);
    // Narrow capture tensor shape to 1 float (4 bytes) so recorded span_len == 4.
    var cap_alpha_1 = cap_alpha;
    cap_alpha_1.shape[0] = 1;
    const cap_x = try x_t.withPatch(0);
    const cap_y = try y_ref_t.withPatch(2);

    try rec_enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_wrapped);
    try rec_enc.setTensorReadOnly(cap_x, 0);
    try rec_enc.setTensorReadOnly(cap_alpha_1, 1);
    try rec_enc.setTensor(cap_y, 2);
    try rec_enc.setBytes(std.mem.asBytes(&n).ptr, @sizeOf(u32), 3);
    try rec_enc.launchThreads(ticket, .{ n, 1, 1 }, .{ 32, 1, 1 });

    // Confirm bakeReplayBatch promoted (64,1,1)/(32,1,1) -> threadgroups (2,1,1)/(32,1,1).
    try graph.bakeReplayBatch();
    try std.testing.expect(graph.baked_valid);
    try std.testing.expectEqual(@as(u8, 1), graph.baked_cmds.items[0].use_threadgroups);
    try std.testing.expectEqual([3]u32{ 2, 1, 1 }, graph.baked_cmds.items[0].grid);

    // Replay twice with different inline scalar values; verify 0-ULP match against unbaked path
    // and verify every baked replay executes via qs_encoder_replay_batch (zero fallback).
    for ([_]f32{ 3.5, -2.25 }, 0..) |alpha_val, step| {
        @memset(y_ref_s[0..n], -999.0);
        @memset(y_baked_s[0..n], -888.0);
        const live_pair = [2]f32{ 123.0, alpha_val };
        const alpha_t = try qs.Tensor.initInline(&live_pair, &.{2}, .float32);

        // 1) Unbaked reference path
        graph.baked_valid = false;
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            const saved_vt = enc.vt;
            enc.vt = &Wrap.vt;
            defer enc.vt = saved_vt;
            try graph.replayWithMode(&enc, &.{ x_t, alpha_t, y_ref_t }, .scheduled);
            enc.vt = saved_vt;
            enc.end();
            _ = try cb.commitAndWait();
        }
        // 2) Baked qs_encoder_replay_batch path
        try graph.bakeReplayBatch();
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            const saved_vt = enc.vt;
            enc.vt = &Wrap.vt;
            defer enc.vt = saved_vt;
            try graph.replayWithMode(&enc, &.{ x_t, alpha_t, y_baked_t }, .scheduled);
            enc.vt = saved_vt;
            enc.end();
            _ = try cb.commitAndWait();
        }
        if (comptime !qs.verify_readonly.VERIFY_READONLY_INPUTS) {
            try std.testing.expectEqual(step + 1, Wrap.batch_calls);
        }
        try std.testing.expectEqualSlices(f32, y_ref_s[0..n], y_baked_s[0..n]);
        for (0..n) |i| {
            const want = x_vals[i] * alpha_val + 1.0;
            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(y_baked_s[i])));
        }
    }

    // 3) Negative bounds inside qs_encoder_replay_batch:
    //    - Inline patch shorter than delta + span_len (only 4 bytes when delta=4, span_len=4) -> Error.InvalidShape.
    //    - Dual mtl_buf + inline_ptr on QsMetalPatchTensor -> Error.InvalidShape.
    {
        const short_bytes = std.mem.toBytes(@as(f32, 1.0));
        const short_t = try qs.Tensor.initInline(&short_bytes, &.{1}, .float32);
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        const saved_vt = enc.vt;
        enc.vt = &Wrap.vt;
        defer enc.vt = saved_vt;
        try std.testing.expectError(qs.Error.InvalidShape, graph.replayWithMode(&enc, &.{ x_t, short_t, y_baked_t }, .scheduled));

        const dual_patch = [_]qs.backend.ReplayPatchTensor{
            .{ .mtl_buf = x_t.mtlBuf(), .byte_offset = 0, .inline_ptr = &short_bytes, .inline_len = 4 },
        };
        const replay_batch = qs.backend.metal.vtable.encReplayBatch.?;
        try std.testing.expectError(qs.Error.InvalidShape, replay_batch(
            enc.raw.?,
            graph.baked_cmds.items.ptr,
            @intCast(graph.baked_cmds.items.len),
            graph.baked_binds.items.ptr,
            @intCast(graph.baked_binds.items.len),
            if (graph.bytes_pool.items.len > 0) graph.bytes_pool.items.ptr else null,
            graph.bytes_pool.items.len,
            &dual_patch,
            1,
            0,
        ));
        enc.vt = saved_vt;
        enc.end();
    }

    var want_last: [n]f32 = undefined;
    for (0..n) |i| want_last[i] = x_vals[i] * (-2.25) + 1.0;
    try y_ref_op.expectEqual(f32, &want_last);
    try y_baked_op.expectEqual(f32, &want_last);
    try case.finish();
}

test "gpu: #1514 qs_mlx_empty_exact allocates page-exact exact-marked GPU arrays and frees on release" {
    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 16K + 256 tokens KV shape: [1, 8, 16640, 128] float16 = 34,078,720 bytes (32.5 MiB).
    // Normal MemPool rounds up to 48 MiB (+47.7%); qs_mlx_empty_exact stays page-exact (32.5 MiB).
    const shape = [_]c_int{ 1, 8, 16640, 128 };
    const logical_bytes: usize = 1 * 8 * 16640 * 128 * 2;
    const expected_exact: usize = std.mem.alignForward(usize, logical_bytes, 16 * 1024);

    var exact_arr = m.mlx_array_new();
    defer _ = m.mlx_array_free(exact_arr);
    try std.testing.expectEqual(@as(c_int, 0), m.qs_mlx_empty_exact(&exact_arr, &shape, shape.len, .float16));
    try std.testing.expect(m.arrayIsExact(exact_arr));
    try std.testing.expectEqual(expected_exact, m.arrayBackingCapacityForTest(exact_arr));

    var pooled_arr = m.mlx_array_new();
    defer _ = m.mlx_array_free(pooled_arr);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_empty(&pooled_arr, &shape, shape.len, .float16, s));
    try std.testing.expect(!m.arrayIsExact(pooled_arr));
    try std.testing.expectEqual(@as(usize, 48 * 1024 * 1024), m.arrayBackingCapacityForTest(pooled_arr));

    // Verify small exact array is host-writable and usable on GPU, and releasing it does not grow pool cache.
    const small_shape = [_]c_int{4};
    var small_exact = m.mlx_array_new();
    try std.testing.expectEqual(@as(c_int, 0), m.qs_mlx_empty_exact(&small_exact, &small_shape, 1, .float32));
    try std.testing.expect(m.arrayIsExact(small_exact));
    const raw_ptr = m.arrayDataRaw(small_exact, true) orelse return error.TestExpectedEqual;
    const f32_ptr: [*]f32 = @ptrCast(@alignCast(raw_ptr));
    f32_ptr[0] = 2.0;
    f32_ptr[1] = 3.0;
    f32_ptr[2] = 5.0;
    f32_ptr[3] = 7.0;

    var doubled = m.mlx_array_new();
    defer _ = m.mlx_array_free(doubled);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&doubled, small_exact, small_exact, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(doubled));
    const out_ptr = m.mlx_array_data_float32(doubled) orelse return error.TestExpectedEqual;
    try std.testing.expectEqualSlices(f32, &.{ 4.0, 6.0, 10.0, 14.0 }, out_ptr[0..4]);

    var cache_before: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_cache_memory(&cache_before));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_free(small_exact));
    var cache_after: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_cache_memory(&cache_after));
    try std.testing.expectEqual(cache_before, cache_after);

    // Negative argument checks fail closed cleanly.
    const bad_shape = [_]c_int{-1};
    var bad_arr = m.mlx_array_new();
    defer _ = m.mlx_array_free(bad_arr);
    try std.testing.expect(m.qs_mlx_empty_exact(&bad_arr, &bad_shape, 1, .float32) != 0);
    try std.testing.expect(m.qs_mlx_empty_exact(&bad_arr, null, 1, .float32) != 0);

    // #1514 B1 regression test: concatenating two qs_mlx_empty_exact arrays (>= 64 KiB output,
    // no active session) MUST NOT be misclassified as `all_exact_weights` (which would route to
    // Mach VM `allocExactHostBox` -> `.standalone_buf` where `arrayBackingCapacityForTest == 0`).
    const cat_in_shape = [_]c_int{ 1, 8, 64, 128 }; // 128 KiB each -> 256 KiB output
    var cat_a = m.mlx_array_new();
    defer _ = m.mlx_array_free(cat_a);
    var cat_b = m.mlx_array_new();
    defer _ = m.mlx_array_free(cat_b);
    try std.testing.expectEqual(@as(c_int, 0), m.qs_mlx_empty_exact(&cat_a, &cat_in_shape, cat_in_shape.len, .float16));
    try std.testing.expectEqual(@as(c_int, 0), m.qs_mlx_empty_exact(&cat_b, &cat_in_shape, cat_in_shape.len, .float16));
    const cat_a_raw = m.arrayDataRaw(cat_a, true) orelse return error.TestExpectedEqual;
    const cat_b_raw = m.arrayDataRaw(cat_b, true) orelse return error.TestExpectedEqual;
    @memset(cat_a_raw[0 .. 128 * 1024], 0);
    @memset(cat_b_raw[0 .. 128 * 1024], 0);

    const cat_inputs = [_]m.mlx_array{ cat_a, cat_b };
    const cat_vec = m.mlx_vector_array_new_data(&cat_inputs, cat_inputs.len);
    defer _ = m.mlx_vector_array_free(cat_vec);
    var cat_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(cat_out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&cat_out, cat_vec, 2, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(cat_out));
    // Must stay on MemPool (`.pooled_buf`, non-zero backing capacity), NOT Mach VM weight path.
    try std.testing.expect(m.arrayBackingCapacityForTest(cat_out) >= 256 * 1024);
}
