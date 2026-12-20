//! Native llm contract tests, quickgroup-llm single-owner slices and Layer 1/2 fusion.
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_operands");
const common = @import("common.zig");
const handleMissingDevice = common.handleMissingDevice;
const randUniform = common.randUniform;

test "native llm: feed-forward prefill and decode match direct dispatch" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var data = try ctx.createArena(1024 * 1024);
    defer data.deinit();
    var scratch = try ctx.createArena(64 * 1024);
    defer scratch.deinit();
    _ = try scratch.allocBytes(17);
    const n = try data.allocTensor(&.{64}, .bfloat16);
    const up = try data.allocTensor(&.{ 128, 64 }, .bfloat16);
    const down = try data.allocTensor(&.{ 64, 64 }, .bfloat16);
    var rng: u64 = 42;
    for ([_]qs.Tensor{ n, up, down }) |t| for (t.hostSlice(u16).?) |*v| {
        v.* = qs.f32ToBf16(randUniform(&rng, -0.25, 0.25));
    };
    for ([_]i32{ 4, 1 }) |rows| {
        const x = try data.allocTensor(&.{ rows, 64 }, .bfloat16);
        for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2, 2));
        const h = try data.allocTensor(x.shapeSlice(), .bfloat16);
        const pair = try data.allocTensor(&.{ rows, 128 }, .bfloat16);
        const act = try data.allocTensor(x.shapeSlice(), .bfloat16);
        const projection = try data.allocTensor(x.shapeSlice(), .bfloat16);
        const expected = try data.allocTensor(x.shapeSlice(), .bfloat16);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x, n, h, 1e-5);
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, h, up, pair);
        try qs.ext.llm.fusedSwiglu(ctx.dev, &ctx.pipelines, &enc, pair, act);
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, act, down, projection);
        try qs.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc, x, projection, expected, .add);
        enc.end();
        _ = try cb.commitAndWait();

        var step = try qs.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        const normalized = try step.rmsNorm(x, n, 1e-5);
        const gate_up = try step.linear(normalized, .{ .format = .bf16_nt, .weight = up });
        const hidden = try step.gated(gate_up, .silu);
        const result = try step.add(x, try step.linear(hidden, .{ .format = .bf16_nt, .weight = down }));
        try std.testing.expectEqual(enc.dispatch_count, step.enc.dispatch_count);
        try step.submit();
        try std.testing.expectError(error.CommandBufferCommitFailed, step.submit());
        try std.testing.expectError(error.EncoderBeginFailed, step.add(x, x));
        _ = try step.wait();
        try std.testing.expectEqualSlices(u16, expected.hostSlice(u16).?, result.hostSlice(u16).?);
        try std.testing.expectError(error.CommandBufferExecutionFailed, step.wait());
    }
    try std.testing.expectEqual(17, scratch.used());
    var cancelled = try qs.llm.Step.begin(&ctx, &scratch);
    _ = try cancelled.add(n, n);
    cancelled.deinit();
    try std.testing.expectEqual(17, scratch.used());
}

test "native llm: append, cancel and attend over a bounded KV prefix" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_0601 });
    defer case.deinit();
    var scratch = try case.stepScratch(4 * 1024 * 1024);
    defer scratch.deinit();

    // Multi-batch, multi-head, multi-step KV prefix (`3 * S_new == CAP`) with seeded non-uniform values.
    const d = try case.dims(.{ .B = 2, .HKV = 3, .S_new = 4, .CAP = 12, .D = 64 });
    const B: usize = @intCast(d.B);
    const HKV: usize = @intCast(d.HKV);
    const S_new: usize = @intCast(d.S_new);
    const CAP: usize = @intCast(d.CAP);
    const D: usize = @intCast(d.D);

    // `qs.llm.Step` enforces dense tensors via `Step.check` (no op_contract), so inputs use `.packed_no_contract`.
    const cache_k = try case.inout("cache_k", .bfloat16, &.{ d.B, d.HKV, d.CAP, d.D }, .{
        .layout = .packed_no_contract,
    });
    const cache_v = try case.inout("cache_v", .bfloat16, &.{ d.B, d.HKV, d.CAP, d.D }, .{
        .layout = .packed_no_contract,
    });
    const k_cancel = try case.input("k_cancel", .bfloat16, &.{ d.B, d.HKV, d.S_new, d.D }, .{
        .layout = .packed_no_contract,
    });
    const v_cancel = try case.input("v_cancel", .bfloat16, &.{ d.B, d.HKV, d.S_new, d.D }, .{
        .layout = .packed_no_contract,
    });

    const ref_k = try std.testing.allocator.dupe(u16, try cache_k.logical(u16));
    defer std.testing.allocator.free(ref_k);
    const ref_v = try std.testing.allocator.dupe(u16, try cache_v.logical(u16));
    defer std.testing.allocator.free(ref_v);

    var kv: qs.llm.KV = .{ .key = cache_k.tensor, .value = cache_v.tensor };
    // Unsubmitted step must cancel cleanly without mutating the KV cache.
    {
        var step = try qs.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        _ = try step.appendKV(kv, k_cancel.tensor, v_cancel.tensor);
    }
    try std.testing.expectEqualSlices(u16, ref_k, try cache_k.logical(u16));
    try std.testing.expectEqualSlices(u16, ref_v, try cache_v.logical(u16));

    var ref_len: usize = 0;
    const step_names = [_]struct { kn: []const u8, vn: []const u8, on: []const u8 }{
        .{ .kn = "k0", .vn = "v0", .on = "rope_off0" },
        .{ .kn = "k1", .vn = "v1", .on = "rope_off1" },
        .{ .kn = "k2", .vn = "v2", .on = "rope_off2" },
    };
    const q_ref = try std.testing.allocator.alloc(u16, B * HKV * S_new * D);
    defer std.testing.allocator.free(q_ref);
    const y_ref = try std.testing.allocator.alloc(u16, B * HKV * S_new * D);
    defer std.testing.allocator.free(y_ref);

    for (step_names) |sn| {
        const k_step = try case.input(sn.kn, .bfloat16, &.{ d.B, d.HKV, d.S_new, d.D }, .{
            .layout = .packed_no_contract,
        });
        const v_step = try case.input(sn.vn, .bfloat16, &.{ d.B, d.HKV, d.S_new, d.D }, .{
            .layout = .packed_no_contract,
        });
        const rope_off: i32 = try case.offset(sn.on, 1, 19);

        var step = try qs.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        const next = try step.appendKV(kv, k_step.tensor, v_step.tensor);
        const q = try step.rope(k_step.tensor, .{ .dims = @intCast(D), .offset = rope_off });
        const y = try step.attention(q, next, .{ .scale = 0.125 });
        try step.submit();
        _ = try step.wait();
        kv = next;

        const k_log = try k_step.logical(u16);
        const v_log = try v_step.logical(u16);
        try ref.appendKV(k_log, ref_k, B, HKV, S_new, D, CAP, ref_len);
        try ref.appendKV(v_log, ref_v, B, HKV, S_new, D, CAP, ref_len);
        ref_len += S_new;

        try ref.rope(u16, k_log, q_ref, B, HKV, S_new, D, .{ .dims = @intCast(D), .offset = rope_off });

        // Pack the active [0..ref_len) KV prefix for `llm_ref.attention`.
        const k_pfx = try std.testing.allocator.alloc(u16, B * HKV * ref_len * D);
        defer std.testing.allocator.free(k_pfx);
        const v_pfx = try std.testing.allocator.alloc(u16, B * HKV * ref_len * D);
        defer std.testing.allocator.free(v_pfx);
        for (0..B * HKV) |bh| {
            @memcpy(k_pfx[bh * ref_len * D ..][0 .. ref_len * D], ref_k[bh * CAP * D ..][0 .. ref_len * D]);
            @memcpy(v_pfx[bh * ref_len * D ..][0 .. ref_len * D], ref_v[bh * CAP * D ..][0 .. ref_len * D]);
        }
        const causal_off: usize = ref_len - S_new;
        try ref.attention(q_ref, k_pfx, v_pfx, y_ref, B, HKV, HKV, S_new, ref_len, D, .{
            .scale = 0.125,
            .causal = true,
            .causal_offset = @intCast(causal_off),
        });

        // `y` is a Step-owned scratch tensor (not `case.output`), so the loop below performs the
        // full-element analytical floor check; `case.finish()` checks `cache_k`/`cache_v` and pads.
        const y_got = y.hostSlice(u16).?;
        for (0..B) |bi| {
            for (0..HKV) |hi| {
                for (0..S_new) |si| {
                    for (0..D) |dd| {
                        const floor = test_operands.denseAttentionFloor(
                            q_ref,
                            k_pfx,
                            v_pfx,
                            HKV,
                            HKV,
                            S_new,
                            ref_len,
                            D,
                            0.125,
                            true,
                            causal_off,
                            0,
                            bi,
                            hi,
                            si,
                            dd,
                            false,
                        );
                        const idx = ((bi * HKV + hi) * S_new + si) * D + dd;
                        const wf = qs.bf16ToF32(y_ref[idx]);
                        const gf = qs.bf16ToF32(y_got[idx]);
                        try std.testing.expect(std.math.isFinite(gf));
                        // `q` comes from GPU `step.rope` (up to 1 BF16 ULP from host `q_ref`), so allow 2 BF16 ULP relative + analytical attention floor.
                        try std.testing.expect(@abs(wf - gf) <= floor + test_operands.BF16_2ULP_REL * @abs(wf) + 0.005);
                    }
                }
            }
        }
    }

    // Verify full cache bit-exactness and pad integrity on both `cache_k` and `cache_v`.
    try cache_k.expectEqual(u16, ref_k);
    try cache_v.expectEqual(u16, ref_v);

    // Overflow and aliased-cache refusals must emit zero dispatches.
    var step = try qs.llm.Step.begin(&ctx, &scratch);
    defer step.deinit();
    try std.testing.expectError(error.InvalidShape, step.appendKV(kv, k_cancel.tensor, v_cancel.tensor));
    try std.testing.expectError(error.InvalidShape, step.appendKV(.{ .key = cache_k.tensor, .value = cache_k.tensor }, k_cancel.tensor, v_cancel.tensor));
    try std.testing.expectEqual(0, step.enc.dispatch_count);

    try case.finish();
}

test "native llm: gather, cast, route and update caller-owned recurrent state" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var a = try ctx.createArena(65536);
    defer a.deinit();
    var arena = try ctx.createArena(65536);
    defer arena.deinit();
    const table = try a.allocTensor(&.{ 2, 4 }, .bfloat16);
    for (table.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(@floatFromInt(i));
    const ids = try a.allocTensor(&.{1}, .int32);
    ids.hostSlice(i32).?[0] = 1;
    const x = try a.allocTensor(&.{ 1, 1, 1 }, .bfloat16);
    x.hostSlice(u16).?[0] = qs.f32ToBf16(1);
    const state = try a.allocTensor(&.{ 1, 1, 1, 1 }, .float32);
    state.hostSlice(f32).?[0] = 0;
    const decay = try a.allocTensor(&.{ 1, 1 }, .float32);
    decay.hostSlice(f32).?[0] = 1;
    var step = try qs.llm.Step.begin(&ctx, &arena);
    defer step.deinit();
    const row = try step.gather(table, ids);
    const raw = try step.cast(row, .float32);
    const routes = try step.topK(row, null, .{ .top_k = 2 });
    const y = try step.recurrent(x, x, x, decay, decay, state);
    try step.submit();
    _ = try step.wait();
    try std.testing.expectEqualSlices(f32, &.{ 4, 5, 6, 7 }, raw.hostSlice(f32).?);
    try std.testing.expectEqualSlices(i32, &.{ 3, 2 }, routes.ids.hostSlice(i32).?);
    const weights = routes.weights.hostSlice(f32).?;
    try std.testing.expectApproxEqAbs(@as(f32, 1), weights[0] + weights[1], 1e-5);
    try std.testing.expectEqual(@as(f32, 1), state.hostSlice(f32).?[0]);
    try std.testing.expectEqual(qs.f32ToBf16(1), y.hostSlice(u16).?[0]);
}

test "native llm: grouped projections preserve token-major route order" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var a = try ctx.createArena(65536);
    defer a.deinit();
    var arena = try ctx.createArena(65536);
    defer arena.deinit();
    const x = try a.allocTensor(&.{ 2, 64 }, .bfloat16);
    const w = try a.allocTensor(&.{ 2, 8, 64 }, .bfloat16);
    const codes = try a.allocTensor(&.{ 2, 8, 8 }, .uint32);
    const scales = try a.allocTensor(&.{ 2, 8, 1 }, .bfloat16);
    const biases = try a.allocTensor(&.{ 2, 8, 1 }, .bfloat16);
    const ids = try a.allocTensor(&.{ 2, 2 }, .int32);
    const weights = try a.allocTensor(&.{ 2, 2 }, .float32);
    @memcpy(ids.hostSlice(i32).?, &[_]i32{ 1, 0, 0, 1 });
    @memcpy(weights.hostSlice(f32).?, &[_]f32{ 0.25, 0.75, 0.25, 0.75 });
    for (x.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(if (i < 64) 1 else 2);
    for (w.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(if (i < 512) 1 else 3);
    @memset(codes.hostSlice(u32).?, 0x11111111);
    @memset(biases.hostSlice(u16).?, 0);
    for (scales.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(if (i < 8) 1 else 3);
    var step = try qs.llm.Step.begin(&ctx, &arena);
    defer step.deinit();
    const dense = try step.groupedLinear(x, .{ .format = .bf16_nt, .weight = w }, ids);
    const q4 = try step.groupedLinear(x, .{ .format = .q4_g64_affine, .weight = codes, .scales = scales, .biases = biases }, ids);
    const out = try step.combine(dense, weights);
    try step.submit();
    _ = try step.wait();
    try std.testing.expectEqualSlices(u16, dense.hostSlice(u16).?, q4.hostSlice(u16).?);
    for (out.hostSlice(u16).?, 0..) |value, i| try std.testing.expectEqual(qs.f32ToBf16(if (i < 8) 96 else 320), value);
}

test "native llm: per-token ropePositions matches CPU ref and static rope (BF16/F32, bhsd/bshd, non-multiple D=80)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var data = try ctx.createArena(1024 * 1024);
    defer data.deinit();
    var scratch = try ctx.createArena(1024 * 1024);
    defer scratch.deinit();

    const B: usize = 2;
    const H: usize = 2;
    const S: usize = 3;
    const D: usize = 80; // Non-multiple of 32/64 to exercise tail dims
    const dims: u32 = 48;
    const base: f32 = 10000.0;
    const pos_scale: f32 = 0.5;
    const pos_vals = [_]i32{ 7, 2, 15, 0, 9, 4 };

    const pos_t = try data.allocTensor(&.{ @intCast(B), @intCast(S) }, .int32);
    @memcpy(pos_t.hostSlice(i32).?, &pos_vals);

    var rng: u64 = 12345;
    const x_bf_bhsd = try data.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(S), @intCast(D) }, .bfloat16);
    const x_f32_bshd = try data.allocTensor(&.{ @intCast(B), @intCast(S), @intCast(H), @intCast(D) }, .float32);
    for (x_bf_bhsd.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
    for (x_f32_bshd.hostSlice(f32).?) |*v| v.* = randUniform(&rng, -2.0, 2.0);

    for ([_]bool{ false, true }) |traditional| {
        var step = try qs.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        const y_bf = try step.ropePositions(x_bf_bhsd, pos_t, .{
            .dims = dims,
            .traditional = traditional,
            .base = base,
            .scale = pos_scale,
            .layout = .bhsd,
        });
        const y_f32 = try step.ropePositions(x_f32_bshd, pos_t, .{
            .dims = dims,
            .traditional = traditional,
            .base = base,
            .scale = pos_scale,
            .layout = .bshd,
        });
        try step.submit();
        _ = try step.wait();

        const half_d = dims / 2;
        const xb = x_bf_bhsd.hostSlice(u16).?;
        const yb = y_bf.hostSlice(u16).?;
        const xf = x_f32_bshd.hostSlice(f32).?;
        const yf = y_f32.hostSlice(f32).?;

        for (0..B) |b| {
            for (0..H) |h| {
                for (0..S) |s| {
                    const pos: f64 = @as(f64, @floatFromInt(pos_vals[b * S + s])) * @as(f64, pos_scale);
                    const off_bhsd = ((b * H + h) * S + s) * D;
                    const off_bshd = ((b * S + s) * H + h) * D;
                    for (0..half_d) |i| {
                        const freq = std.math.pow(f64, @as(f64, base), -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(dims)));
                        const ang = pos * freq;
                        const c = @cos(ang);
                        const sn = @sin(ang);
                        const d0: usize = if (traditional) 2 * i else i;
                        const d1: usize = if (traditional) 2 * i + 1 else i + half_d;

                        const bx0: f64 = qs.bf16ToF32(xb[off_bhsd + d0]);
                        const bx1: f64 = qs.bf16ToF32(xb[off_bhsd + d1]);
                        try std.testing.expectApproxEqAbs(bx0 * c - bx1 * sn, @as(f64, qs.bf16ToF32(yb[off_bhsd + d0])), 0.03);
                        try std.testing.expectApproxEqAbs(bx0 * sn + bx1 * c, @as(f64, qs.bf16ToF32(yb[off_bhsd + d1])), 0.03);

                        const fx0: f64 = xf[off_bshd + d0];
                        const fx1: f64 = xf[off_bshd + d1];
                        try std.testing.expectApproxEqAbs(fx0 * c - fx1 * sn, @as(f64, yf[off_bshd + d0]), 1e-4);
                        try std.testing.expectApproxEqAbs(fx0 * sn + fx1 * c, @as(f64, yf[off_bshd + d1]), 1e-4);
                    }
                    // Pass-through dims >= dims must match bit-for-bit.
                    for (dims..D) |d| {
                        try std.testing.expectEqual(xb[off_bhsd + d], yb[off_bhsd + d]);
                        try std.testing.expectEqual(xf[off_bshd + d], yf[off_bshd + d]);
                    }
                }
            }
        }
    }

    // 0-ULP agreement with static Step.rope on sequential positions [5, 6, 7].
    const seq_pos = try data.allocTensor(&.{@intCast(S)}, .int32);
    @memcpy(seq_pos.hostSlice(i32).?, &[_]i32{ 5, 6, 7 });
    var step = try qs.llm.Step.begin(&ctx, &scratch);
    defer step.deinit();
    const ref_static = try step.rope(x_bf_bhsd, .{ .dims = dims, .offset = 5, .traditional = false, .base = base, .scale = 1.0 });
    const got_pos = try step.ropePositions(x_bf_bhsd, seq_pos, .{ .dims = dims, .traditional = false, .base = base, .scale = 1.0, .layout = .bhsd });
    try step.submit();
    _ = try step.wait();
    try std.testing.expectEqualSlices(u16, ref_static.hostSlice(u16).?, got_pos.hostSlice(u16).?);
}

test "native llm: sliding-window and soft-capped dense attention match CPU ref (non-multiple D=80)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var data = try ctx.createArena(1024 * 1024);
    defer data.deinit();
    var scratch = try ctx.createArena(1024 * 1024);
    defer scratch.deinit();

    const HQ: usize = 4;
    const HKV: usize = 2;
    const SQ: usize = 4;
    const cap: usize = 10;
    const len: u32 = 8;
    const D: usize = 80; // Non-multiple of 32 to exercise SIMD tail path (d < D)
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    const window_size: u32 = 3;
    const softcap: f32 = 20.0;

    const q = try data.allocTensor(&.{ 1, @intCast(HQ), @intCast(SQ), @intCast(D) }, .bfloat16);
    const q_single = try data.allocTensor(&.{ 1, @intCast(HQ), 1, @intCast(D) }, .bfloat16);
    const cache_k = try data.allocTensor(&.{ 1, @intCast(HKV), @intCast(cap), @intCast(D) }, .bfloat16);
    const cache_v = try data.allocTensor(&.{ 1, @intCast(HKV), @intCast(cap), @intCast(D) }, .bfloat16);
    var rng: u64 = 777;
    for ([_]qs.Tensor{ q, q_single, cache_k, cache_v }) |t| {
        for (t.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
    }
    const kv: qs.llm.KV = .{ .key = cache_k, .value = cache_v, .len = len };

    // Reject negative softcap, NaN softcap, and non-causal sliding window with SQ > 1 before dispatching.
    {
        var bad = try qs.llm.Step.begin(&ctx, &scratch);
        defer bad.deinit();
        try std.testing.expectError(error.InvalidShape, bad.attention(q, kv, .{ .scale = scale, .softcap = -1.0 }));
        try std.testing.expectError(error.InvalidShape, bad.attention(q, kv, .{ .scale = scale, .softcap = std.math.nan(f32) }));
        try std.testing.expectError(error.InvalidShape, bad.attention(q, kv, .{ .scale = scale, .causal = false, .window_size = window_size }));
        try std.testing.expectEqual(@as(u32, 0), bad.enc.dispatch_count);
    }

    const Case = struct { q_t: qs.Tensor, sq_len: usize, causal: bool };
    const cases = [_]Case{
        .{ .q_t = q, .sq_len = SQ, .causal = true }, // Multi-query causal sliding window
        .{ .q_t = q_single, .sq_len = 1, .causal = false }, // Single-token decode non-causal trailing window
    };

    for (cases) |c| {
        var step = try qs.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        const out = try step.attention(c.q_t, kv, .{
            .scale = scale,
            .causal = c.causal,
            .window_size = window_size,
            .softcap = softcap,
        });
        try step.submit();
        _ = try step.wait();

        const qs_s = c.q_t.hostSlice(u16).?;
        const ks_s = cache_k.hostSlice(u16).?;
        const vs_s = cache_v.hostSlice(u16).?;
        const os_s = out.hostSlice(u16).?;
        const offset: usize = if (c.causal) len - c.sq_len else 0;

        for (0..HQ) |hq| {
            const hkv = hq / (HQ / HKV);
            for (0..c.sq_len) |sq| {
                const max_k: usize = if (c.causal) @min(@as(usize, len), offset + sq + 1) else @as(usize, len);
                const min_k: usize = if (max_k > window_size) max_k - window_size else 0;
                var scores: [10]f64 = undefined;
                var max_s: f64 = -std.math.inf(f64);
                for (min_k..max_k) |ki| {
                    var dot: f64 = 0.0;
                    for (0..D) |d| {
                        const qv: f64 = qs.bf16ToF32(qs_s[(hq * c.sq_len + sq) * D + d]);
                        const kv_v: f64 = qs.bf16ToF32(ks_s[(hkv * cap + ki) * D + d]);
                        dot += qv * kv_v;
                    }
                    var sc = dot * @as(f64, scale);
                    sc = @as(f64, softcap) * std.math.tanh(std.math.clamp(sc / @as(f64, softcap), -15.0, 15.0));
                    scores[ki] = sc;
                    if (sc > max_s) max_s = sc;
                }
                var denom: f64 = 0.0;
                for (min_k..max_k) |ki| denom += @exp(scores[ki] - max_s);
                for (0..D) |d| {
                    var acc: f64 = 0.0;
                    for (min_k..max_k) |ki| {
                        const w = @exp(scores[ki] - max_s) / denom;
                        acc += w * @as(f64, qs.bf16ToF32(vs_s[(hkv * cap + ki) * D + d]));
                    }
                    const got: f64 = qs.bf16ToF32(os_s[(hq * c.sq_len + sq) * D + d]);
                    try std.testing.expectApproxEqAbs(acc, got, 0.025);
                }
            }
        }
    }
}

test "gpu: quickgroup-llm Slice 1 single-owner parity (greedyArgmax bf16/f32, gdnStep, combine)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    var rng: u64 = 0x51A7_1111_2222_3333;

    // 1. greedyArgmax BF16 + F32 (B=3, V=1025 non-multiple of 256, with explicit ties & all-negative row).
    {
        const B: usize = 3;
        const V: usize = 1025;
        const logits_bf = try arena.allocTensor(&.{ @intCast(B), @intCast(V) }, .bfloat16);
        const logits_f32 = try arena.allocTensor(&.{ @intCast(B), @intCast(V) }, .float32);
        const ids_bf = try arena.allocTensor(&.{@intCast(B)}, .int32);
        const vals_bf = try arena.allocTensor(&.{@intCast(B)}, .float32);
        const ids_f32 = try arena.allocTensor(&.{@intCast(B)}, .int32);
        const vals_f32 = try arena.allocTensor(&.{@intCast(B)}, .float32);

        const bf_s = logits_bf.hostSlice(u16).?;
        const f32_s = logits_f32.hostSlice(f32).?;
        for (0..B) |b| {
            for (0..V) |v| {
                const val = if (b == 2) randUniform(&rng, -8.0, -0.5) else randUniform(&rng, -4.0, 4.0);
                bf_s[b * V + v] = qs.f32ToBf16(val);
                f32_s[b * V + v] = val;
            }
        }
        // Inject exact ties in row 0 (indices 77 and 900) and row 1 (indices 511 and 1024).
        bf_s[77] = qs.f32ToBf16(7.5);
        bf_s[900] = qs.f32ToBf16(7.5);
        f32_s[77] = 7.5;
        f32_s[900] = 7.5;
        bf_s[V + 511] = qs.f32ToBf16(6.25);
        bf_s[V + 1024] = qs.f32ToBf16(6.25);
        f32_s[V + 511] = 6.25;
        f32_s[V + 1024] = 6.25;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.greedyArgmax(ctx.dev, &ctx.pipelines, &enc, logits_bf, ids_bf, vals_bf);
        try qs.ext.llm.greedyArgmax(ctx.dev, &ctx.pipelines, &enc, logits_f32, ids_f32, vals_f32);
        enc.end();
        _ = try cb.commitAndWait();

        var ref_ids: [B]i32 = undefined;
        var ref_vals: [B]f32 = undefined;
        try qs.llm_ref.greedyArgmax(u16, bf_s, &ref_ids, &ref_vals, B, V);
        try std.testing.expectEqualSlices(i32, &ref_ids, ids_bf.hostSlice(i32).?);
        try std.testing.expectEqualSlices(f32, &ref_vals, vals_bf.hostSlice(f32).?);

        try qs.llm_ref.greedyArgmax(f32, f32_s, &ref_ids, &ref_vals, B, V);
        try std.testing.expectEqualSlices(i32, &ref_ids, ids_f32.hostSlice(i32).?);
        try std.testing.expectEqualSlices(f32, &ref_vals, vals_f32.hostSlice(f32).?);
    }

    // 2. gdnStep (B=2, H=4, DK=128, DV=64): verify against qs.llm_ref and repeat determinism.
    {
        const B: usize = 2;
        const H: usize = 4;
        const DK: usize = 128;
        const DV: usize = 64;
        const q = try arena.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(DK) }, .bfloat16);
        const k = try arena.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(DK) }, .bfloat16);
        const v = try arena.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(DV) }, .bfloat16);
        const decay = try arena.allocTensor(&.{ @intCast(B), @intCast(H) }, .float32);
        const beta = try arena.allocTensor(&.{ @intCast(B), @intCast(H) }, .float32);
        const state = try arena.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(DV), @intCast(DK) }, .float32);
        const out = try arena.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(DV) }, .bfloat16);

        for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        for (k.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        for (v.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        for (decay.hostSlice(f32).?) |*x| x.* = randUniform(&rng, 0.25, 0.95);
        for (beta.hostSlice(f32).?) |*x| x.* = randUniform(&rng, 0.1, 0.9);
        for (state.hostSlice(f32).?) |*x| x.* = randUniform(&rng, -0.25, 0.25);

        const init_state = try std.testing.allocator.dupe(f32, state.hostSlice(f32).?);
        defer std.testing.allocator.free(init_state);
        const ref_state = try std.testing.allocator.dupe(f32, init_state);
        defer std.testing.allocator.free(ref_state);
        const ref_out = try std.testing.allocator.alloc(u16, B * H * DV);
        defer std.testing.allocator.free(ref_out);
        try qs.llm_ref.gdnStep(
            q.hostSlice(u16).?,
            k.hostSlice(u16).?,
            v.hostSlice(u16).?,
            decay.hostSlice(f32).?,
            beta.hostSlice(f32).?,
            ref_state,
            ref_out,
            B,
            H,
            DK,
            DV,
        );

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.gdnStep(ctx.dev, &ctx.pipelines, &enc, q, k, v, decay, beta, state, out);
        enc.end();
        _ = try cb.commitAndWait();

        const first_state_bits = try std.testing.allocator.alloc(u32, init_state.len);
        defer std.testing.allocator.free(first_state_bits);
        for (state.hostSlice(f32).?, first_state_bits) |v_f32, *dst| dst.* = @bitCast(v_f32);
        const first_out = try std.testing.allocator.dupe(u16, out.hostSlice(u16).?);
        defer std.testing.allocator.free(first_out);

        var max_state_err: f32 = 0.0;
        for (ref_state, state.hostSlice(f32).?) |e, g| {
            max_state_err = @max(max_state_err, @abs(e - g));
        }
        try std.testing.expect(max_state_err <= 1e-4);

        var max_out_err: f32 = 0.0;
        for (ref_out, out.hostSlice(u16).?) |e, g| {
            max_out_err = @max(max_out_err, @abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)));
        }
        try std.testing.expect(max_out_err <= 2e-2);

        // Repeat from identical initial state and confirm bit-exact determinism.
        @memcpy(state.hostSlice(f32).?, init_state);
        @memset(out.hostSlice(u16).?, 0);
        var cb2 = try ctx.beginCommandBuffer(true);
        var enc2 = try cb2.beginCompute();
        try qs.ext.llm.gdnStep(ctx.dev, &ctx.pipelines, &enc2, q, k, v, decay, beta, state, out);
        enc2.end();
        _ = try cb2.commitAndWait();
        for (state.hostSlice(f32).?, first_state_bits) |v_f32, expected_bits| {
            try std.testing.expectEqual(expected_bits, @as(u32, @bitCast(v_f32)));
        }
        try std.testing.expectEqualSlices(u16, first_out, out.hostSlice(u16).?);
    }

    // 3. dispatchCombine (tokens=4, routes=8, width=300 non-multiple of 256): 0-ULP bit-exact vs qs.llm_ref.
    {
        const tokens: usize = 4;
        const routes: usize = 8;
        const width: usize = 300;
        const x = try arena.allocTensor(&.{ @intCast(tokens), @intCast(routes), @intCast(width) }, .bfloat16);
        const w = try arena.allocTensor(&.{ @intCast(tokens), @intCast(routes) }, .float32);
        const out = try arena.allocTensor(&.{ @intCast(tokens), @intCast(width) }, .bfloat16);

        for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
        for (w.hostSlice(f32).?) |*v| v.* = randUniform(&rng, 0.05, 0.5);

        const ref_out = try std.testing.allocator.alloc(u16, tokens * width);
        defer std.testing.allocator.free(ref_out);
        try qs.llm_ref.combine(x.hostSlice(u16).?, w.hostSlice(f32).?, ref_out, tokens, routes, width);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.dispatchCombine(ctx.dev, &ctx.pipelines, &enc, x, w, out);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(u16, ref_out, out.hostSlice(u16).?);
    }
}

test "gpu: quickgroup-llm Slice 2 single-owner parity (fusedSwiglu, fusedGeglu, moeRouteTopK)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try qs.Arena.init(ctx.dev, 16 * 1024 * 1024);
    defer arena.deinit();
    var rng: u64 = 0x5152_0002;

    // 1. fusedSwiglu & fusedGeglu (M=5, I=300 non-multiple of 256): parity vs qs.llm_ref + repeat determinism.
    {
        const M: usize = 5;
        const I: usize = 300;
        const gate_up = try arena.allocTensor(&.{ @intCast(M), @intCast(2 * I) }, .bfloat16);
        const out_sw = try arena.allocTensor(&.{ @intCast(M), @intCast(I) }, .bfloat16);
        const out_ge = try arena.allocTensor(&.{ @intCast(M), @intCast(I) }, .bfloat16);

        for (gate_up.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -4.0, 4.0));
        // Pin extreme negative gate value to verify the `g < -80.0f` clamp path.
        gate_up.hostSlice(u16).?[0] = qs.f32ToBf16(-90.0);

        const ref_sw = try std.testing.allocator.alloc(u16, M * I);
        defer std.testing.allocator.free(ref_sw);
        const ref_ge = try std.testing.allocator.alloc(u16, M * I);
        defer std.testing.allocator.free(ref_ge);
        try qs.llm_ref.gated(gate_up.hostSlice(u16).?, ref_sw, M, I, .silu);
        try qs.llm_ref.gated(gate_up.hostSlice(u16).?, ref_ge, M, I, .geglu);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.fusedSwiglu(ctx.dev, &ctx.pipelines, &enc, gate_up, out_sw);
        try qs.ext.llm.fusedGeglu(ctx.dev, &ctx.pipelines, &enc, gate_up, out_ge);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(qs.f32ToBf16(0.0), out_sw.hostSlice(u16).?[0]);
        for (ref_sw, out_sw.hostSlice(u16).?) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 5e-2);
        }
        for (ref_ge, out_ge.hostSlice(u16).?) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 5e-2);
        }

        const first_sw = try std.testing.allocator.dupe(u16, out_sw.hostSlice(u16).?);
        defer std.testing.allocator.free(first_sw);
        const first_ge = try std.testing.allocator.dupe(u16, out_ge.hostSlice(u16).?);
        defer std.testing.allocator.free(first_ge);
        @memset(out_sw.hostSlice(u16).?, 0);
        @memset(out_ge.hostSlice(u16).?, 0);
        var cb2 = try ctx.beginCommandBuffer(true);
        var enc2 = try cb2.beginCompute();
        try qs.ext.llm.fusedSwiglu(ctx.dev, &ctx.pipelines, &enc2, gate_up, out_sw);
        try qs.ext.llm.fusedGeglu(ctx.dev, &ctx.pipelines, &enc2, gate_up, out_ge);
        enc2.end();
        _ = try cb2.commitAndWait();
        try std.testing.expectEqualSlices(u16, first_sw, out_sw.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, first_ge, out_ge.hostSlice(u16).?);
    }

    // 2. moeRouteTopK (softmax f32, sigmoid+bias f32, softmax bf16_out): exact IDs, weight parity, repeat determinism.
    {
        const M: usize = 4;
        const E: usize = 128;
        const K: usize = 8;
        const logits = try arena.allocTensor(&.{ @intCast(M), @intCast(E) }, .bfloat16);
        const bias = try arena.allocTensor(&.{@intCast(E)}, .float32);
        const ids_f32 = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .int32);
        const w_f32 = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .float32);
        const ids_sig = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .int32);
        const w_sig = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .float32);
        const ids_bf16 = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .int32);
        const w_bf16 = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);

        // Distinct spaced logits per row so top-K ordering is unambiguous, plus one exact tie on row 0.
        for (0..M) |m| {
            for (0..E) |e| {
                const v = @as(f32, @floatFromInt(@as(i32, @intCast((e * 37 + m * 13) % E)) - 64)) * 0.125;
                logits.hostSlice(u16).?[m * E + e] = qs.f32ToBf16(v);
            }
        }
        // Row 0: cross-lane exact tie (lane 5 slot 0 vs lane 6 slot 2).
        logits.hostSlice(u16).?[5] = qs.f32ToBf16(10.0);
        logits.hostSlice(u16).?[70] = qs.f32ToBf16(10.0);
        // Row 1: same-lane exact tie (lane 3 slot 0 = id 3 vs lane 3 slot 1 = id 35).
        logits.hostSlice(u16).?[1 * E + 3] = qs.f32ToBf16(10.0);
        logits.hostSlice(u16).?[1 * E + 35] = qs.f32ToBf16(10.0);
        for (bias.hostSlice(f32).?, 0..) |*b, e| b.* = @as(f32, @floatFromInt(@as(i32, @intCast(e % 11)) - 5)) * 0.05;

        const cfg_sm: qs.ext.llm.MoeRouteConfig = .{ .top_k = K, .use_sigmoid = false, .renorm = true, .route_scale = 1.0 };
        const cfg_sig: qs.ext.llm.MoeRouteConfig = .{ .top_k = K, .use_sigmoid = true, .renorm = true, .route_scale = 2.5 };
        const ref_cfg_sm: qs.llm_ref.MoeRouteConfig = .{ .top_k = K, .use_sigmoid = false, .renorm = true, .route_scale = 1.0 };
        const ref_cfg_sig: qs.llm_ref.MoeRouteConfig = .{ .top_k = K, .use_sigmoid = true, .renorm = true, .route_scale = 2.5 };

        var ref_ids_sm: [M * K]i32 = undefined;
        var ref_w_sm: [M * K]f32 = undefined;
        try qs.llm_ref.moeRouteTopK(logits.hostSlice(u16).?, null, &ref_ids_sm, &ref_w_sm, M, E, ref_cfg_sm);

        var ref_ids_sig: [M * K]i32 = undefined;
        var ref_w_sig: [M * K]f32 = undefined;
        try qs.llm_ref.moeRouteTopK(logits.hostSlice(u16).?, bias.hostSlice(f32).?, &ref_ids_sig, &ref_w_sig, M, E, ref_cfg_sig);

        var ref_ids_bf: [M * K]i32 = undefined;
        var ref_w_bf: [M * K]u16 = undefined;
        try qs.llm_ref.moeRouteTopKBf16Weights(logits.hostSlice(u16).?, null, &ref_ids_bf, &ref_w_bf, M, E, ref_cfg_sm);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, logits, null, ids_f32, w_f32, cfg_sm);
        try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, logits, bias, ids_sig, w_sig, cfg_sig);
        try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, logits, null, ids_bf16, w_bf16, cfg_sm);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(i32, &ref_ids_sm, ids_f32.hostSlice(i32).?);
        try std.testing.expectEqual(@as(i32, 5), ids_f32.hostSlice(i32).?[0]);
        try std.testing.expectEqual(@as(i32, 70), ids_f32.hostSlice(i32).?[1]);
        try std.testing.expectEqual(@as(i32, 3), ids_f32.hostSlice(i32).?[1 * K + 0]);
        try std.testing.expectEqual(@as(i32, 35), ids_f32.hostSlice(i32).?[1 * K + 1]);
        for (ref_w_sm, w_f32.hostSlice(f32).?) |e, g| {
            try std.testing.expect(@abs(e - g) <= 1e-4);
        }

        try std.testing.expectEqualSlices(i32, &ref_ids_sig, ids_sig.hostSlice(i32).?);
        for (ref_w_sig, w_sig.hostSlice(f32).?) |e, g| {
            try std.testing.expect(@abs(e - g) <= 1e-4);
        }

        try std.testing.expectEqualSlices(i32, &ref_ids_bf, ids_bf16.hostSlice(i32).?);
        try std.testing.expectEqual(@as(i32, 3), ids_bf16.hostSlice(i32).?[1 * K + 0]);
        try std.testing.expectEqual(@as(i32, 35), ids_bf16.hostSlice(i32).?[1 * K + 1]);
        try std.testing.expectEqualSlices(u16, &ref_w_bf, w_bf16.hostSlice(u16).?);

        // Repeat determinism across all 3 MoE router dispatches (softmax f32, sigmoid+bias f32, softmax bf16).
        const first_w_sm = try std.testing.allocator.alloc(u32, M * K);
        defer std.testing.allocator.free(first_w_sm);
        for (w_f32.hostSlice(f32).?, first_w_sm) |v, *dst| dst.* = @bitCast(v);
        const first_w_sig = try std.testing.allocator.alloc(u32, M * K);
        defer std.testing.allocator.free(first_w_sig);
        for (w_sig.hostSlice(f32).?, first_w_sig) |v, *dst| dst.* = @bitCast(v);
        const first_w_bf = try std.testing.allocator.dupe(u16, w_bf16.hostSlice(u16).?);
        defer std.testing.allocator.free(first_w_bf);
        @memset(w_f32.hostSlice(f32).?, 0);
        @memset(w_sig.hostSlice(f32).?, 0);
        @memset(w_bf16.hostSlice(u16).?, 0);
        var cb2 = try ctx.beginCommandBuffer(true);
        var enc2 = try cb2.beginCompute();
        try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc2, logits, null, ids_f32, w_f32, cfg_sm);
        try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc2, logits, bias, ids_sig, w_sig, cfg_sig);
        try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc2, logits, null, ids_bf16, w_bf16, cfg_sm);
        enc2.end();
        _ = try cb2.commitAndWait();
        for (w_f32.hostSlice(f32).?, first_w_sm) |v, exp_bits| {
            try std.testing.expectEqual(exp_bits, @as(u32, @bitCast(v)));
        }
        for (w_sig.hostSlice(f32).?, first_w_sig) |v, exp_bits| {
            try std.testing.expectEqual(exp_bits, @as(u32, @bitCast(v)));
        }
        try std.testing.expectEqualSlices(u16, first_w_bf, w_bf16.hostSlice(u16).?);
    }
}

test "gpu: quickgroup-llm Slice 3 single-owner parity (ropePagedKvAppend, ropePositions bf16/f32)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try qs.Arena.init(ctx.dev, 16 * 1024 * 1024);
    defer arena.deinit();
    var rng: u64 = 0x5152_0003;

    // 1. ropePagedKvAppend (M=3, HQ=4, HKV=2, D=96, partial rope_dims=64, QK-norm, negative slot skip): parity + repeat determinism.
    {
        const M: usize = 3;
        const HQ: usize = 4;
        const HKV: usize = 2;
        const D: usize = 96;
        const total_slots: usize = 8;
        const row_stride = (HQ + 2 * HKV) * D;

        const qkv = try arena.allocTensor(&.{ @intCast(M), @intCast(row_stride) }, .bfloat16);
        const qw = try arena.allocTensor(&.{@intCast(D)}, .bfloat16);
        const kw = try arena.allocTensor(&.{@intCast(D)}, .bfloat16);
        const positions = try arena.allocTensor(&.{@intCast(M)}, .int32);
        const slots = try arena.allocTensor(&.{@intCast(M)}, .int32);
        const q_out = try arena.allocTensor(&.{ @intCast(M), @intCast(HQ), @intCast(D) }, .bfloat16);
        const k_cache = try arena.allocTensor(&.{ @intCast(total_slots), @intCast(HKV), @intCast(D) }, .bfloat16);
        const v_cache = try arena.allocTensor(&.{ @intCast(total_slots), @intCast(HKV), @intCast(D) }, .bfloat16);

        for (qkv.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
        for (qw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));
        for (kw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));
        @memcpy(positions.hostSlice(i32).?, &[_]i32{ 0, 7, 15 });
        @memcpy(slots.hostSlice(i32).?, &[_]i32{ 1, -1, 5 });
        @memset(k_cache.hostSlice(u16).?, qs.f32ToBf16(7.0));
        @memset(v_cache.hostSlice(u16).?, qs.f32ToBf16(7.0));

        const ref_q = try std.testing.allocator.alloc(u16, M * HQ * D);
        defer std.testing.allocator.free(ref_q);
        const ref_k = try std.testing.allocator.dupe(u16, k_cache.hostSlice(u16).?);
        defer std.testing.allocator.free(ref_k);
        const ref_v = try std.testing.allocator.dupe(u16, v_cache.hostSlice(u16).?);
        defer std.testing.allocator.free(ref_v);

        try qs.llm_ref.ropePagedKvAppend(
            qkv.hostSlice(u16).?,
            qw.hostSlice(u16).?,
            kw.hostSlice(u16).?,
            positions.hostSlice(i32).?,
            slots.hostSlice(i32).?,
            ref_q,
            ref_k,
            ref_v,
            M,
            total_slots,
            .{ .hq = HQ, .hkv = HKV, .head_dim = D, .rope_dims = 64, .rope_theta = 10000.0, .traditional = false, .pos_scale = 1.0, .eps = 1e-6 },
        );

        const cfg_rk: qs.ext.llm.RopeConfig = .{ .hq = HQ, .hkv = HKV, .head_dim = D, .rope_dims = 64, .rope_theta = 10000.0, .traditional = false, .pos_scale = 1.0, .eps = 1e-6 };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.ropePagedKvAppend(ctx.dev, &ctx.pipelines, &enc, qkv, qw, kw, positions, slots, q_out, k_cache, v_cache, cfg_rk);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(u16, ref_v, v_cache.hostSlice(u16).?);
        for (ref_q, q_out.hostSlice(u16).?) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 3e-2);
        }
        for (ref_k, k_cache.hostSlice(u16).?) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 3e-2);
        }

        const first_q = try std.testing.allocator.dupe(u16, q_out.hostSlice(u16).?);
        defer std.testing.allocator.free(first_q);
        const first_k = try std.testing.allocator.dupe(u16, k_cache.hostSlice(u16).?);
        defer std.testing.allocator.free(first_k);
        @memset(q_out.hostSlice(u16).?, 0);
        @memset(k_cache.hostSlice(u16).?, qs.f32ToBf16(7.0));
        @memset(v_cache.hostSlice(u16).?, qs.f32ToBf16(7.0));
        var cb2 = try ctx.beginCommandBuffer(true);
        var enc2 = try cb2.beginCompute();
        try qs.ext.llm.ropePagedKvAppend(ctx.dev, &ctx.pipelines, &enc2, qkv, qw, kw, positions, slots, q_out, k_cache, v_cache, cfg_rk);
        enc2.end();
        _ = try cb2.commitAndWait();
        try std.testing.expectEqualSlices(u16, first_q, q_out.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, first_k, k_cache.hostSlice(u16).?);
    }

    // 7b. ropePagedKvAppend at prefill batch scale (M=64, HQ=32, HKV=8, D=128, rope_dims=128): parity + repeat determinism.
    {
        var arena64 = try ctx.createArena(32 * 1024 * 1024);
        defer arena64.deinit();

        const M: usize = 64;
        const HQ: usize = 32;
        const HKV: usize = 8;
        const D: usize = 128;
        const total_slots: usize = 72;
        const row_stride = (HQ + 2 * HKV) * D;

        const qkv = try arena64.allocTensor(&.{ @intCast(M), @intCast(row_stride) }, .bfloat16);
        const qw = try arena64.allocTensor(&.{@intCast(D)}, .bfloat16);
        const kw = try arena64.allocTensor(&.{@intCast(D)}, .bfloat16);
        const positions = try arena64.allocTensor(&.{@intCast(M)}, .int32);
        const slots = try arena64.allocTensor(&.{@intCast(M)}, .int32);
        const q_out = try arena64.allocTensor(&.{ @intCast(M), @intCast(HQ), @intCast(D) }, .bfloat16);
        const k_cache = try arena64.allocTensor(&.{ @intCast(total_slots), @intCast(HKV), @intCast(D) }, .bfloat16);
        const v_cache = try arena64.allocTensor(&.{ @intCast(total_slots), @intCast(HKV), @intCast(D) }, .bfloat16);

        for (qkv.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
        for (qw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));
        for (kw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));
        for (positions.hostSlice(i32).?, 0..) |*p, i| p.* = @intCast(i * 5 + 3);
        for (slots.hostSlice(i32).?, 0..) |*s, i| s.* = @intCast(i + 2);
        @memset(k_cache.hostSlice(u16).?, 0);
        @memset(v_cache.hostSlice(u16).?, 0);

        const ref_q = try std.testing.allocator.alloc(u16, M * HQ * D);
        defer std.testing.allocator.free(ref_q);
        const ref_k = try std.testing.allocator.dupe(u16, k_cache.hostSlice(u16).?);
        defer std.testing.allocator.free(ref_k);
        const ref_v = try std.testing.allocator.dupe(u16, v_cache.hostSlice(u16).?);
        defer std.testing.allocator.free(ref_v);

        try qs.llm_ref.ropePagedKvAppend(
            qkv.hostSlice(u16).?,
            qw.hostSlice(u16).?,
            kw.hostSlice(u16).?,
            positions.hostSlice(i32).?,
            slots.hostSlice(i32).?,
            ref_q,
            ref_k,
            ref_v,
            M,
            total_slots,
            .{ .hq = HQ, .hkv = HKV, .head_dim = D, .rope_dims = D, .rope_theta = 10000.0, .traditional = false, .pos_scale = 1.0, .eps = 1e-6 },
        );

        const cfg_rk: qs.ext.llm.RopeConfig = .{ .hq = HQ, .hkv = HKV, .head_dim = D, .rope_dims = D, .rope_theta = 10000.0, .traditional = false, .pos_scale = 1.0, .eps = 1e-6 };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.ropePagedKvAppend(ctx.dev, &ctx.pipelines, &enc, qkv, qw, kw, positions, slots, q_out, k_cache, v_cache, cfg_rk);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(u16, ref_v, v_cache.hostSlice(u16).?);
        for (ref_q, q_out.hostSlice(u16).?) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 3e-2);
        }
        for (ref_k, k_cache.hostSlice(u16).?) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 3e-2);
        }

        const first_q = try std.testing.allocator.dupe(u16, q_out.hostSlice(u16).?);
        defer std.testing.allocator.free(first_q);
        const first_k = try std.testing.allocator.dupe(u16, k_cache.hostSlice(u16).?);
        defer std.testing.allocator.free(first_k);
        @memset(q_out.hostSlice(u16).?, 0);
        @memset(k_cache.hostSlice(u16).?, 0);
        @memset(v_cache.hostSlice(u16).?, 0);
        var cb2 = try ctx.beginCommandBuffer(true);
        var enc2 = try cb2.beginCompute();
        try qs.ext.llm.ropePagedKvAppend(ctx.dev, &ctx.pipelines, &enc2, qkv, qw, kw, positions, slots, q_out, k_cache, v_cache, cfg_rk);
        enc2.end();
        _ = try cb2.commitAndWait();
        try std.testing.expectEqualSlices(u16, first_q, q_out.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, first_k, k_cache.hostSlice(u16).?);
    }

    // 8. ropePositions (bf16 & f32, non-multiple D=160/dims=64 -> total_work=128 > 64, S=7): parity + repeat determinism.
    {
        const B: usize = 2;
        const H: usize = 3;
        const S: usize = 7;
        const D: usize = 160;
        const x_bf = try arena.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(S), @intCast(D) }, .bfloat16);
        const o_bf = try arena.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(S), @intCast(D) }, .bfloat16);
        const x_f32 = try arena.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(S), @intCast(D) }, .float32);
        const o_f32 = try arena.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(S), @intCast(D) }, .float32);
        const pos = try arena.allocTensor(&.{ @intCast(B), @intCast(S) }, .int32);

        for (x_bf.hostSlice(u16).?, x_f32.hostSlice(f32).?) |*bf, *fv| {
            const v = randUniform(&rng, -2.0, 2.0);
            bf.* = qs.f32ToBf16(v);
            fv.* = v;
        }
        for (pos.hostSlice(i32).?, 0..) |*p, i| p.* = @intCast(i * 3 + 1);

        for ([_]bool{ true, false }) |traditional| {
            const cfg_rp: qs.ext.llm.RopePositionsConfig = .{
                .dims = 64,
                .traditional = traditional,
                .base = 10000.0,
                .scale = 0.5,
                .layout = .bhsd,
            };

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ext.llm.ropePositions(ctx.dev, &ctx.pipelines, &enc, x_bf, pos, o_bf, cfg_rp);
            try qs.ext.llm.ropePositions(ctx.dev, &ctx.pipelines, &enc, x_f32, pos, o_f32, cfg_rp);
            enc.end();
            _ = try cb.commitAndWait();

            // Check pass-through non-rotary dimensions [64..160) are bit-exact (catches edge-TG clipping bugs).
            for (0..B * H * S) |row| {
                for (64..D) |d| {
                    const idx = row * D + d;
                    try std.testing.expectEqual(x_bf.hostSlice(u16).?[idx], o_bf.hostSlice(u16).?[idx]);
                    try std.testing.expectEqual(
                        @as(u32, @bitCast(x_f32.hostSlice(f32).?[idx])),
                        @as(u32, @bitCast(o_f32.hostSlice(f32).?[idx])),
                    );
                }
            }
            // Check rotating pairs against exact f64 host reference for both BF16 and F32.
            const xb = x_bf.hostSlice(u16).?;
            const ob = o_bf.hostSlice(u16).?;
            const xf = x_f32.hostSlice(f32).?;
            const of = o_f32.hostSlice(f32).?;
            const pv = pos.hostSlice(i32).?;
            for (0..B) |b| {
                for (0..H) |h| {
                    for (0..S) |s| {
                        const p_scaled: f64 = @as(f64, @floatFromInt(pv[b * S + s])) * @as(f64, cfg_rp.scale);
                        const base_off = ((b * H + h) * S + s) * D;
                        for (0..32) |i| {
                            const freq = std.math.pow(f64, @as(f64, cfg_rp.base), -2.0 * @as(f64, @floatFromInt(i)) / 64.0);
                            const ang = p_scaled * freq;
                            const c = @cos(ang);
                            const sn = @sin(ang);
                            const d0: usize = if (traditional) 2 * i else i;
                            const d1: usize = if (traditional) 2 * i + 1 else i + 32;

                            const fx0: f64 = xf[base_off + d0];
                            const fx1: f64 = xf[base_off + d1];
                            try std.testing.expectApproxEqAbs(fx0 * c - fx1 * sn, @as(f64, of[base_off + d0]), 1e-4);
                            try std.testing.expectApproxEqAbs(fx0 * sn + fx1 * c, @as(f64, of[base_off + d1]), 1e-4);

                            const bx0: f64 = qs.bf16ToF32(xb[base_off + d0]);
                            const bx1: f64 = qs.bf16ToF32(xb[base_off + d1]);
                            try std.testing.expectApproxEqAbs(bx0 * c - bx1 * sn, @as(f64, qs.bf16ToF32(ob[base_off + d0])), 3e-2);
                            try std.testing.expectApproxEqAbs(bx0 * sn + bx1 * c, @as(f64, qs.bf16ToF32(ob[base_off + d1])), 3e-2);
                        }
                    }
                }
            }

            // Repeat determinism.
            const first_bf = try std.testing.allocator.dupe(u16, ob);
            defer std.testing.allocator.free(first_bf);
            const first_f32_bits = try std.testing.allocator.alloc(u32, B * H * S * D);
            defer std.testing.allocator.free(first_f32_bits);
            for (of, first_f32_bits) |v, *dst| dst.* = @bitCast(v);
            @memset(ob, 0);
            @memset(of, 0);
            var cb2 = try ctx.beginCommandBuffer(true);
            var enc2 = try cb2.beginCompute();
            try qs.ext.llm.ropePositions(ctx.dev, &ctx.pipelines, &enc2, x_bf, pos, o_bf, cfg_rp);
            try qs.ext.llm.ropePositions(ctx.dev, &ctx.pipelines, &enc2, x_f32, pos, o_f32, cfg_rp);
            enc2.end();
            _ = try cb2.commitAndWait();
            try std.testing.expectEqualSlices(u16, first_bf, ob);
            for (of, first_f32_bits) |v, exp_bits| {
                try std.testing.expectEqual(exp_bits, @as(u32, @bitCast(v)));
            }
        }
    }
}

test "gpu: quickgroup-llm Slice 4 single-owner parity (rmsNormResidual, pagedGqaAttention, denseGqaAttention)" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| {
        return handleMissingDevice(err);
    };
    defer ctx.deinit();

    var arena = try qs.Arena.init(ctx.dev, 128 * 1024 * 1024);
    defer arena.deinit();
    var rng: u64 = 0x5153_0004;

    // 9. rmsNormResidual covering all 3 paths: vec8 H<=2048 (weighted + in-place), vec8 H>2048 (weighted + unweighted),
    //    and scalar H%8!=0 (weighted + unweighted), compared against `qs.llm_ref.rmsNormResidual`.
    inline for (.{
        .{ .M = 4, .H = 1024, .has_w = true, .in_place = false },
        .{ .M = 4, .H = 1024, .has_w = true, .in_place = true },
        .{ .M = 2, .H = 2560, .has_w = true, .in_place = false },
        .{ .M = 2, .H = 2560, .has_w = false, .in_place = false },
        .{ .M = 3, .H = 300, .has_w = true, .in_place = false },
        .{ .M = 3, .H = 300, .has_w = false, .in_place = false },
    }) |cfg| {
        try arena.reset();
        const M: usize = cfg.M;
        const H: usize = cfg.H;
        const eps: f32 = 1e-5;
        const x = try arena.allocTensor(&.{ M, H }, .bfloat16);
        const residual = try arena.allocTensor(&.{ M, H }, .bfloat16);
        const weight: ?qs.Tensor = if (cfg.has_w) try arena.allocTensor(&.{H}, .bfloat16) else null;
        const x_out = if (cfg.in_place) x else try arena.allocTensor(&.{ M, H }, .bfloat16);
        const normed = try arena.allocTensor(&.{ M, H }, .bfloat16);

        const x_orig = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(x_orig);
        for (x.hostSlice(u16).?, x_orig) |*v, *orig| {
            const bf = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
            v.* = bf;
            orig.* = bf;
        }
        for (residual.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
        if (weight) |w_t| {
            for (w_t.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));
        }

        const ref_xout = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_xout);
        const ref_normed = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_normed);
        try qs.llm_ref.rmsNormResidual(
            x_orig,
            residual.hostSlice(u16).?,
            if (weight) |w_t| w_t.hostSlice(u16).? else null,
            ref_xout,
            ref_normed,
            M,
            H,
            eps,
        );

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x, residual, weight, x_out, normed, eps);
        enc.end();
        _ = try cb.commitAndWait();

        // Residual sum is exact BF16 addition.
        try std.testing.expectEqualSlices(u16, ref_xout, x_out.hostSlice(u16).?);
        for (ref_normed, normed.hostSlice(u16).?) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 2e-2);
        }

        // Repeat determinism.
        const first_normed = try std.testing.allocator.dupe(u16, normed.hostSlice(u16).?);
        defer std.testing.allocator.free(first_normed);
        if (cfg.in_place) @memcpy(x.hostSlice(u16).?, x_orig);
        @memset(normed.hostSlice(u16).?, 0);
        var cb2 = try ctx.beginCommandBuffer(true);
        var enc2 = try cb2.beginCompute();
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc2, x, residual, weight, x_out, normed, eps);
        enc2.end();
        _ = try cb2.commitAndWait();
        try std.testing.expectEqualSlices(u16, first_normed, normed.hostSlice(u16).?);
    }

    // 10. pagedGqaAttention (B=2, SQ=3, HQ=4, HKV=2, D=64, causal + sliding window + active softcap + seq_len=0): parity + repeat determinism.
    {
        try arena.reset();
        const B: usize = 2;
        const SQ: usize = 3;
        const HQ: usize = 4;
        const HKV: usize = 2;
        const D: usize = 64;
        const page_size: usize = 4;
        const num_pages: usize = 6;
        const max_pages: usize = 4;

        const q = try arena.allocTensor(&.{ @intCast(B), @intCast(SQ), @intCast(HQ), @intCast(D) }, .bfloat16);
        const kc = try arena.allocTensor(&.{ @intCast(num_pages), @intCast(page_size), @intCast(HKV), @intCast(D) }, .bfloat16);
        const vc = try arena.allocTensor(&.{ @intCast(num_pages), @intCast(page_size), @intCast(HKV), @intCast(D) }, .bfloat16);
        const bt = try arena.allocTensor(&.{ @intCast(B), @intCast(max_pages) }, .int32);
        const sl = try arena.allocTensor(&.{@intCast(B)}, .int32);
        const out = try arena.allocTensor(&.{ @intCast(B), @intCast(SQ), @intCast(HQ), @intCast(D) }, .bfloat16);

        for (q.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.5, 2.5));
        for (kc.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.5, 2.5));
        for (vc.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
        @memcpy(bt.hostSlice(i32).?, &[_]i32{ 3, 1, 5, 0, 2, 4, -1, -1 });
        @memcpy(sl.hostSlice(i32).?, &[_]i32{ 10, 0 });

        const ref_out = try std.testing.allocator.alloc(u16, B * SQ * HQ * D);
        defer std.testing.allocator.free(ref_out);
        try qs.llm_ref.pagedGqaAttention(
            q.hostSlice(u16).?,
            kc.hostSlice(u16).?,
            vc.hostSlice(u16).?,
            bt.hostSlice(i32).?,
            sl.hostSlice(i32).?,
            ref_out,
            B,
            SQ,
            HQ,
            HKV,
            D,
            num_pages,
            max_pages,
            .{ .page_size = page_size, .scale = 0.5, .is_causal = true, .window_size = 5, .softcap = 1.5 },
        );

        const cfg_pa: qs.ext.llm.PagedAttnConfig = .{
            .page_size = page_size,
            .scale = 0.5,
            .is_causal = true,
            .window_size = 5,
            .softcap = 1.5,
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.pagedGqaAttention(ctx.dev, &ctx.pipelines, &enc, q, kc, vc, bt, sl, out, cfg_pa);
        enc.end();
        _ = try cb.commitAndWait();

        for (ref_out, out.hostSlice(u16).?) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 3e-2);
        }
        // Batch 1 (seq_len == 0) must be exact 0.0.
        for (out.hostSlice(u16).?[SQ * HQ * D ..]) |g| try std.testing.expectEqual(qs.f32ToBf16(0.0), g);

        const first_pa = try std.testing.allocator.dupe(u16, out.hostSlice(u16).?);
        defer std.testing.allocator.free(first_pa);
        @memset(out.hostSlice(u16).?, 0);
        var cb2 = try ctx.beginCommandBuffer(true);
        var enc2 = try cb2.beginCompute();
        try qs.ext.llm.pagedGqaAttention(ctx.dev, &ctx.pipelines, &enc2, q, kc, vc, bt, sl, out, cfg_pa);
        enc2.end();
        _ = try cb2.commitAndWait();
        try std.testing.expectEqualSlices(u16, first_pa, out.hostSlice(u16).?);
    }

    // 11. denseGqaAttention (B=2, HQ=4, HKV=2, SQ=3, SK=9, D=64, causal_offset=4, sliding window=4, active softcap=1.5): parity + repeat determinism.
    {
        try arena.reset();
        const B: usize = 2;
        const HQ: usize = 4;
        const HKV: usize = 2;
        const SQ: usize = 3;
        const SK: usize = 9;
        const D: usize = 64;

        const q = try arena.allocTensor(&.{ @intCast(B), @intCast(HQ), @intCast(SQ), @intCast(D) }, .bfloat16);
        const k = try arena.allocTensor(&.{ @intCast(B), @intCast(HKV), @intCast(SK), @intCast(D) }, .bfloat16);
        const v = try arena.allocTensor(&.{ @intCast(B), @intCast(HKV), @intCast(SK), @intCast(D) }, .bfloat16);
        const out = try arena.allocTensor(&.{ @intCast(B), @intCast(HQ), @intCast(SQ), @intCast(D) }, .bfloat16);

        for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -2.5, 2.5));
        for (k.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -2.5, 2.5));
        for (v.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));

        const ref_out = try std.testing.allocator.alloc(u16, B * HQ * SQ * D);
        defer std.testing.allocator.free(ref_out);
        try qs.llm_ref.attention(
            q.hostSlice(u16).?,
            k.hostSlice(u16).?,
            v.hostSlice(u16).?,
            ref_out,
            B,
            HQ,
            HKV,
            SQ,
            SK,
            D,
            .{ .scale = 0.5, .causal = true, .causal_offset = 4, .window_size = 4, .softcap = 1.5 },
        );

        const cfg_da: qs.ext.llm.DenseAttnConfig = .{
            .scale = 0.5,
            .is_causal = true,
            .causal_offset = 4,
            .window_size = 4,
            .softcap = 1.5,
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.denseGqaAttention(ctx.dev, &ctx.pipelines, &enc, q, k, v, out, cfg_da);
        enc.end();
        _ = try cb.commitAndWait();

        for (ref_out, out.hostSlice(u16).?) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 3e-2);
        }

        const first_da = try std.testing.allocator.dupe(u16, out.hostSlice(u16).?);
        defer std.testing.allocator.free(first_da);
        @memset(out.hostSlice(u16).?, 0);
        var cb2 = try ctx.beginCommandBuffer(true);
        var enc2 = try cb2.beginCompute();
        try qs.ext.llm.denseGqaAttention(ctx.dev, &ctx.pipelines, &enc2, q, k, v, out, cfg_da);
        enc2.end();
        _ = try cb2.commitAndWait();
        try std.testing.expectEqualSlices(u16, first_da, out.hostSlice(u16).?);
    }

    // 12. rmsNormResidual misaligned input branch (`vec8 == true`, `inputs_aligned16 == false`):
    //     offset x/residual by 2 bytes so `(xr & 15) != 0` while outputs/w stay 16-byte aligned;
    //     must be 0-ULP bit-identical to aligned rmsNormResidual.
    {
        try arena.reset();
        const M: usize = 3;
        const H: usize = 64;
        const x_al = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        const r_al = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        const w = try arena.allocTensor(&.{@intCast(H)}, .bfloat16);
        const xout_al = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        const norm_al = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        const xout_mis = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        const norm_mis = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);

        var bx_pad = try qs.Buffer.alloc(ctx.dev, (M * H + 8) * 2);
        defer bx_pad.deinit();
        var br_pad = try qs.Buffer.alloc(ctx.dev, (M * H + 8) * 2);
        defer br_pad.deinit();

        const x_al_s = x_al.hostSlice(u16).?;
        const r_al_s = r_al.hostSlice(u16).?;
        const bx_s = bx_pad.sliceAs(u16, M * H + 8).?;
        const br_s = br_pad.sliceAs(u16, M * H + 8).?;
        for (0..M * H) |i| {
            const xv = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
            const rv = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
            x_al_s[i] = xv;
            r_al_s[i] = rv;
            bx_s[i + 1] = xv; // +2 byte offset -> misaligned for uint4
            br_s[i + 1] = rv;
        }
        for (w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));

        var x_mis = try bx_pad.asTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        x_mis.byte_offset = 2;
        var r_mis = try br_pad.asTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        r_mis.byte_offset = 2;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x_al, r_al, w, xout_al, norm_al, 1e-6);
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x_mis, r_mis, w, xout_mis, norm_mis, 1e-6);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(u16, xout_al.hostSlice(u16).?, xout_mis.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, norm_al.hostSlice(u16).?, norm_mis.hostSlice(u16).?);
    }

    // 13. pagedGqaAttention at served head dim D=128 with multi-batch distinct block_tables + OOB page_idx guard.
    {
        try arena.reset();
        const B: usize = 3;
        const SQ: usize = 2;
        const HQ: usize = 4;
        const HKV: usize = 2;
        const D: usize = 128;
        const page_size: usize = 4;
        const num_pages: usize = 5;
        const max_pages: usize = 3;

        const q = try arena.allocTensor(&.{ @intCast(B), @intCast(SQ), @intCast(HQ), @intCast(D) }, .bfloat16);
        const kc = try arena.allocTensor(&.{ @intCast(num_pages), @intCast(page_size), @intCast(HKV), @intCast(D) }, .bfloat16);
        const vc = try arena.allocTensor(&.{ @intCast(num_pages), @intCast(page_size), @intCast(HKV), @intCast(D) }, .bfloat16);
        const bt = try arena.allocTensor(&.{ @intCast(B), @intCast(max_pages) }, .int32);
        const sl = try arena.allocTensor(&.{@intCast(B)}, .int32);
        const out = try arena.allocTensor(&.{ @intCast(B), @intCast(SQ), @intCast(HQ), @intCast(D) }, .bfloat16);

        for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
        for (kc.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
        // Give each physical page a distinct V offset so reading another batch's block table is immediately caught.
        const vc_s = vc.hostSlice(u16).?;
        const page_elems = page_size * HKV * D;
        for (0..num_pages) |pg| {
            const bias: f32 = (@as(f32, @floatFromInt(pg)) - 2.0) * 1.5;
            for (0..page_elems) |k| {
                vc_s[pg * page_elems + k] = qs.f32ToBf16(bias + randUniform(&rng, -0.3, 0.3));
            }
        }
        // Batch 0: valid non-monotonic pages {4, 1, 3} with seq_len=10 (spans 3 pages).
        // Batch 1: valid distinct pages {0, 2, 1} with seq_len=7 (spans 2 pages) -> pins block_tables batch axis.
        // Batch 2: invalid/OOB mid-sequence page entry {2, -1, 99} with seq_len=9 -> kernel must skip OOB pages safely.
        @memcpy(bt.hostSlice(i32).?, &[_]i32{ 4, 1, 3, 0, 2, 1, 2, -1, 99 });
        @memcpy(sl.hostSlice(i32).?, &[_]i32{ 10, 7, 9 });

        const ref_out = try std.testing.allocator.alloc(u16, B * SQ * HQ * D);
        defer std.testing.allocator.free(ref_out);
        try qs.llm_ref.pagedGqaAttention(
            q.hostSlice(u16).?,
            kc.hostSlice(u16).?,
            vc.hostSlice(u16).?,
            bt.hostSlice(i32).?,
            sl.hostSlice(i32).?,
            ref_out,
            B,
            SQ,
            HQ,
            HKV,
            D,
            num_pages,
            max_pages,
            .{ .page_size = page_size, .scale = 0.08838835, .is_causal = true, .window_size = 0, .softcap = 0.0 },
        );

        const cfg_pa: qs.ext.llm.PagedAttnConfig = .{
            .page_size = page_size,
            .scale = 0.08838835,
            .is_causal = true,
            .window_size = 0,
            .softcap = 0.0,
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.pagedGqaAttention(ctx.dev, &ctx.pipelines, &enc, q, kc, vc, bt, sl, out, cfg_pa);
        enc.end();
        _ = try cb.commitAndWait();

        const b01_elems = 2 * SQ * HQ * D;
        for (ref_out[0..b01_elems], out.hostSlice(u16).?[0..b01_elems]) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 3e-2);
        }
        // Batch 2 (with mid-sequence invalid pages) must produce finite outputs without faulting.
        for (out.hostSlice(u16).?[b01_elems..]) |g| {
            try std.testing.expect(std.math.isFinite(qs.bf16ToF32(g)));
        }
    }

    // 14. denseGqaAttention at served head dim D=128 with strided K/V (`SK_alloc=16`, logical `SK=9`).
    {
        try arena.reset();
        const B: usize = 2;
        const HQ: usize = 4;
        const HKV: usize = 2;
        const SQ: usize = 3;
        const SK: usize = 9;
        const SK_ALLOC: usize = 16;
        const D: usize = 128;

        const q = try arena.allocTensor(&.{ @intCast(B), @intCast(HQ), @intCast(SQ), @intCast(D) }, .bfloat16);
        const k_full = try arena.allocTensor(&.{ @intCast(B), @intCast(HKV), @intCast(SK_ALLOC), @intCast(D) }, .bfloat16);
        const v_full = try arena.allocTensor(&.{ @intCast(B), @intCast(HKV), @intCast(SK_ALLOC), @intCast(D) }, .bfloat16);
        const out = try arena.allocTensor(&.{ @intCast(B), @intCast(HQ), @intCast(SQ), @intCast(D) }, .bfloat16);

        for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
        // Poison unused tail slots [SK..SK_ALLOC) with large values so any stride bug immediately explodes output.
        for (k_full.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(100.0);
        for (v_full.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(100.0);

        const k_packed = try std.testing.allocator.alloc(u16, B * HKV * SK * D);
        defer std.testing.allocator.free(k_packed);
        const v_packed = try std.testing.allocator.alloc(u16, B * HKV * SK * D);
        defer std.testing.allocator.free(v_packed);
        const kf_s = k_full.hostSlice(u16).?;
        const vf_s = v_full.hostSlice(u16).?;
        for (0..B) |bi| {
            for (0..HKV) |hi| {
                for (0..SK) |ki| {
                    for (0..D) |di| {
                        const kv = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
                        const vv = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
                        kf_s[(((bi * HKV + hi) * SK_ALLOC + ki) * D + di)] = kv;
                        vf_s[(((bi * HKV + hi) * SK_ALLOC + ki) * D + di)] = vv;
                        k_packed[(((bi * HKV + hi) * SK + ki) * D + di)] = kv;
                        v_packed[(((bi * HKV + hi) * SK + ki) * D + di)] = vv;
                    }
                }
            }
        }

        // Strided view over [B, HKV, SK, D] keeping SK_ALLOC stride on axis 1 (head) and axis 0 (batch).
        var k_strided = k_full;
        k_strided.shape[2] = @intCast(SK);
        var v_strided = v_full;
        v_strided.shape[2] = @intCast(SK);

        const ref_out = try std.testing.allocator.alloc(u16, B * HQ * SQ * D);
        defer std.testing.allocator.free(ref_out);
        try qs.llm_ref.attention(
            q.hostSlice(u16).?,
            k_packed,
            v_packed,
            ref_out,
            B,
            HQ,
            HKV,
            SQ,
            SK,
            D,
            .{ .scale = 0.08838835, .causal = true, .causal_offset = 4, .window_size = 0, .softcap = 0.0 },
        );

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.denseGqaAttention(ctx.dev, &ctx.pipelines, &enc, q, k_strided, v_strided, out, .{
            .scale = 0.08838835,
            .is_causal = true,
            .causal_offset = 4,
            .window_size = 0,
            .softcap = 0.0,
        });
        enc.end();
        _ = try cb.commitAndWait();

        for (ref_out, out.hostSlice(u16).?) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 3e-2);
        }
    }
}

test "gpu: llm Layer 1 explicit fusion and Layer 2 step-recording auto-fusion bit-exact vs unfused add+rmsNorm" {
    defer qs.types.setMathOrder(null);
    qs.types.setMathOrder(.fast_lossless);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena_in = try ctx.createArena(32 * 1024 * 1024);
    defer arena_in.deinit();
    var arena_unfused = try ctx.createArena(32 * 1024 * 1024);
    defer arena_unfused.deinit();
    var arena_fused = try ctx.createArena(32 * 1024 * 1024);
    defer arena_fused.deinit();
    var arena_map = try ctx.createArena(32 * 1024 * 1024);
    defer arena_map.deinit();

    var rng: u64 = 0x51A7_C0DE_1234_5678;

    // 1. Compare Layer 2 `beginFused` (`add -> rmsNorm`), Layer 1 `rmsNormResidual`, and Layer 1 `map`
    //    directly against UNFUSED `Step.begin` (`add` + `rmsNorm`) — 0-ULP bit-for-bit across
    //    H in {2048, 4096, 4095, 8}, both 16-byte aligned and 2-byte unaligned, weighted and unweighted.
    const hidden_sizes = [_]i32{ 2048, 4096, 4095, 8 };
    const m_rows: i32 = 4;
    for (hidden_sizes) |h_dim| {
        const elems: usize = @intCast(m_rows * h_dim);
        const h_u: usize = @intCast(h_dim);
        // Allocate with +8 bf16 padding so we can test both byte_offset aligned (0) and unaligned (+2 bytes).
        const x_backing = try arena_in.allocTensor(&.{@intCast(elems + 8)}, .bfloat16);
        const r_backing = try arena_in.allocTensor(&.{@intCast(elems + 8)}, .bfloat16);
        const w_backing = try arena_in.allocTensor(&.{@intCast(h_u + 8)}, .bfloat16);
        for (x_backing.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
        for (r_backing.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
        for (w_backing.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));

        const ref_sum = try std.testing.allocator.alloc(u16, elems);
        defer std.testing.allocator.free(ref_sum);
        const ref_norm = try std.testing.allocator.alloc(u16, elems);
        defer std.testing.allocator.free(ref_norm);

        for ([_]usize{ 0, 2 }) |byte_off| {
            var x = try qs.Tensor.initContiguous(
                x_backing.mtl_buf,
                x_backing.byte_offset + byte_off,
                if (x_backing.host_ptr) |hp| hp + byte_off else null,
                &.{ m_rows, h_dim },
                .bfloat16,
            );
            x.owner = x_backing.owner;
            var r = try qs.Tensor.initContiguous(
                r_backing.mtl_buf,
                r_backing.byte_offset + byte_off,
                if (r_backing.host_ptr) |hp| hp + byte_off else null,
                &.{ m_rows, h_dim },
                .bfloat16,
            );
            r.owner = r_backing.owner;
            var w = try qs.Tensor.initContiguous(
                w_backing.mtl_buf,
                w_backing.byte_offset + byte_off,
                if (w_backing.host_ptr) |hp| hp + byte_off else null,
                &.{h_dim},
                .bfloat16,
            );
            w.owner = w_backing.owner;

            for ([_]?qs.Tensor{ w, null }) |maybe_w| {
                // Ground truth: UNFUSED `Step.begin` (`add`, then `rmsNorm`).
                {
                    var sa = try qs.llm.Step.begin(&ctx, &arena_unfused);
                    defer sa.deinit();
                    const s = try sa.add(x, r);
                    const n = try sa.rmsNorm(s, maybe_w, 1e-6);
                    try sa.submit();
                    _ = try sa.wait();
                    @memcpy(ref_sum, s.hostSlice(u16).?);
                    @memcpy(ref_norm, n.hostSlice(u16).?);
                    try std.testing.expectEqual(@as(u32, 0), sa.fusionStats().fusions_applied);
                    try std.testing.expectEqual(@as(u32, 2), sa.fusionStats().launches_after);
                }

                // Layer 2 `beginFused` (`add -> rmsNorm` auto-fused): MUST match unfused 0-ULP bit-for-bit.
                {
                    var sb = try qs.llm.Step.beginFused(&ctx, &arena_fused);
                    defer sb.deinit();
                    const s = try sb.add(x, r);
                    const n = try sb.rmsNorm(s, maybe_w, 1e-6);
                    try sb.submit();
                    _ = try sb.wait();
                    const st = sb.fusionStats();
                    try std.testing.expectEqual(@as(u32, 1), st.fusions_applied);
                    try std.testing.expectEqual(@as(u32, 2), st.launches_before);
                    try std.testing.expectEqual(@as(u32, 1), st.launches_after);
                    try std.testing.expectEqualSlices(u16, ref_sum, s.hostSlice(u16).?);
                    try std.testing.expectEqualSlices(u16, ref_norm, n.hostSlice(u16).?);
                }

                // Layer 1 explicit `Step.map([add, rms_norm])`: MUST match unfused 0-ULP bit-for-bit.
                {
                    var sm = try qs.llm.Step.begin(&ctx, &arena_map);
                    defer sm.deinit();
                    const n = try sm.map(x, &.{ .{ .add = r }, .{ .rms_norm = .{ .weight = maybe_w, .eps = 1e-6 } } });
                    try sm.submit();
                    _ = try sm.wait();
                    try std.testing.expectEqual(@as(u32, 1), sm.fusionStats().fusions_applied);
                    try std.testing.expectEqual(@as(u32, 1), sm.fusionStats().launches_after);
                    try std.testing.expectEqualSlices(u16, ref_norm, n.hostSlice(u16).?);
                }
            }
        }
    }

    // 2. Also verify unaligned output buffers (`xo` and `no` offset by +2 bytes) directly on
    //    `qs.ext.llm.rmsNormResidual` vs unfused `ops.elemwiseBf16(.add)` + `ops.rmsNorm` at H=2048 & H=4096.
    for ([_]i32{ 2048, 4096 }) |h_dim| {
        const elems: usize = @intCast(m_rows * h_dim);
        const x = try arena_in.allocTensor(&.{ m_rows, h_dim }, .bfloat16);
        const r = try arena_in.allocTensor(&.{ m_rows, h_dim }, .bfloat16);
        const w = try arena_in.allocTensor(&.{h_dim}, .bfloat16);
        for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
        for (r.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
        for (w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));

        const s_un_b = try arena_unfused.allocTensor(&.{@intCast(elems + 8)}, .bfloat16);
        const n_un_b = try arena_unfused.allocTensor(&.{@intCast(elems + 8)}, .bfloat16);
        const s_fu_b = try arena_fused.allocTensor(&.{@intCast(elems + 8)}, .bfloat16);
        const n_fu_b = try arena_fused.allocTensor(&.{@intCast(elems + 8)}, .bfloat16);
        var s_un = try qs.Tensor.initContiguous(s_un_b.mtl_buf, s_un_b.byte_offset + 2, s_un_b.host_ptr.? + 2, &.{ m_rows, h_dim }, .bfloat16);
        s_un.owner = s_un_b.owner;
        var n_un = try qs.Tensor.initContiguous(n_un_b.mtl_buf, n_un_b.byte_offset + 2, n_un_b.host_ptr.? + 2, &.{ m_rows, h_dim }, .bfloat16);
        n_un.owner = n_un_b.owner;
        var s_fu = try qs.Tensor.initContiguous(s_fu_b.mtl_buf, s_fu_b.byte_offset + 2, s_fu_b.host_ptr.? + 2, &.{ m_rows, h_dim }, .bfloat16);
        s_fu.owner = s_fu_b.owner;
        var n_fu = try qs.Tensor.initContiguous(n_fu_b.mtl_buf, n_fu_b.byte_offset + 2, n_fu_b.host_ptr.? + 2, &.{ m_rows, h_dim }, .bfloat16);
        n_fu.owner = n_fu_b.owner;

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try qs.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc, x, r, s_un, .add);
        try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, s_un, w, n_un, 1e-6);
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x, r, w, s_fu, n_fu, 1e-6);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(u16, s_un.hostSlice(u16).?, s_fu.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, n_un.hostSlice(u16).?, n_fu.hostSlice(u16).?);
    }

    // 3. Discriminating reduction-tree parity fixtures at H=2048 and H=4096:
    //    Concentrate large values in the leading elements and sub-half-ULP small values in the
    //    tail so a strided per-thread reduction absorbs the tail while the `vec8` tree preserves
    //    it, shifting `inv_rms` across BF16 half-ULP midpoints when `w` sweeps `[1.0, 2.0)`.
    const DiscCase = struct {
        h: i32,
        n_big: usize,
        big_bits: u16,
        small_bits: u16,
    };
    const disc_cases = [_]DiscCase{
        .{ .h = 2048, .n_big = 16, .big_bits = 0x428e, .small_bits = 0x3c73 },
        .{ .h = 4096, .n_big = 8, .big_bits = 0x42c6, .small_bits = 0x3cac },
    };
    var total_disc_diff: usize = 0;
    for (disc_cases) |dc| {
        const h_u: usize = @intCast(dc.h);
        const x = try arena_in.allocTensor(&.{ 1, dc.h }, .bfloat16);
        const r = try arena_in.allocTensor(&.{ 1, dc.h }, .bfloat16);
        const w = try arena_in.allocTensor(&.{dc.h}, .bfloat16);
        const xs = x.hostSlice(u16).?;
        const rs = r.hostSlice(u16).?;
        const ws = w.hostSlice(u16).?;
        for (0..h_u) |h| {
            xs[h] = if (h < dc.n_big) dc.big_bits else dc.small_bits;
            rs[h] = 0;
            ws[h] = 0x3f80 + @as(u16, @intCast(h & 0x7f));
        }

        const ref_sum = try std.testing.allocator.alloc(u16, h_u);
        defer std.testing.allocator.free(ref_sum);
        const ref_norm = try std.testing.allocator.alloc(u16, h_u);
        defer std.testing.allocator.free(ref_norm);

        {
            var sa = try qs.llm.Step.begin(&ctx, &arena_unfused);
            defer sa.deinit();
            const s = try sa.add(x, r);
            const n = try sa.rmsNorm(s, w, 1e-6);
            try sa.submit();
            _ = try sa.wait();
            @memcpy(ref_sum, s.hostSlice(u16).?);
            @memcpy(ref_norm, n.hostSlice(u16).?);
        }
        {
            var sb = try qs.llm.Step.beginFused(&ctx, &arena_fused);
            defer sb.deinit();
            const s = try sb.add(x, r);
            const n = try sb.rmsNorm(s, w, 1e-6);
            try sb.submit();
            _ = try sb.wait();
            try std.testing.expectEqual(@as(u32, 1), sb.fusionStats().fusions_applied);
            try std.testing.expectEqualSlices(u16, ref_sum, s.hostSlice(u16).?);
            var n_diff: usize = 0;
            for (ref_norm, n.hostSlice(u16).?) |e, g| {
                if (e != g) n_diff += 1;
            }
            if (n_diff != 0) {
                std.debug.print("[llm-fusion] discriminating fixture H={d}: {d} elements differ\n", .{ dc.h, n_diff });
                total_disc_diff += n_diff;
            }
        }
        {
            var sm = try qs.llm.Step.begin(&ctx, &arena_map);
            defer sm.deinit();
            const n = try sm.map(x, &.{ .{ .add = r }, .{ .rms_norm = .{ .weight = w, .eps = 1e-6 } } });
            try sm.submit();
            _ = try sm.wait();
            try std.testing.expectEqual(@as(u32, 1), sm.fusionStats().fusions_applied);
            var m_diff: usize = 0;
            for (ref_norm, n.hostSlice(u16).?) |e, g| {
                if (e != g) m_diff += 1;
            }
            total_disc_diff += m_diff;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), total_disc_diff);
}
