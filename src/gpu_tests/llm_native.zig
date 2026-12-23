//! Native llm contract tests, quickgroup-llm single-owner slices and Layer 1/2 fusion.
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_operands");
const common = @import("common.zig");
const handleMissingDevice = common.handleMissingDevice;

/// Additive floor for one `ropePagedKvAppend` output element (same derivation as
/// `llm_ext.zig:ropeOutputFloor` / `ropeDimsFloor`, parameterized by `eps`).
fn ropePagedFloor(
    src: []const u16,
    w: ?[]const u16,
    dd: usize,
    rope_dims: usize,
    traditional: bool,
    pos: f64,
    log_theta: f64,
    eps: f64,
) f32 {
    const fp32_u: f64 = 5.960464477539063e-8;
    var inv: f64 = 1.0;
    if (w != null) {
        var sum_sq: f64 = 0.0;
        for (src) |v| {
            const fv: f64 = qs.bf16ToF32(v);
            sum_sq += fv * fv;
        }
        inv = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(src.len)) + eps);
    }
    const d0 = if (dd >= rope_dims) dd else if (traditional) dd & ~@as(usize, 1) else if (dd < rope_dims / 2) dd else dd - rope_dims / 2;
    const d1 = if (dd >= rope_dims) dd else if (traditional) d0 + 1 else d0 + rope_dims / 2;
    const max_angle: f64 = if (dd >= rope_dims)
        0.0
    else
        @abs(pos) * @exp(-log_theta * @as(f64, @floatFromInt(2 * d0)) / @as(f64, @floatFromInt(rope_dims)));
    const w0: f64 = if (w) |ww| @as(f64, qs.bf16ToF32(ww[d0])) else 1.0;
    const n0: f64 = @as(f64, qs.bf16ToF32(src[d0])) * inv * w0;
    const n1: f64 = if (d1 != d0) blk: {
        const w1: f64 = if (w) |ww| @as(f64, qs.bf16ToF32(ww[d1])) else 1.0;
        break :blk @as(f64, qs.bf16ToF32(src[d1])) * inv * w1;
    } else 0.0;
    const trig: f64 = 8.0 * fp32_u * (1.0 + max_angle);
    return @floatCast(trig * (@abs(n0) + @abs(n1)) + 4.0 * fp32_u * @abs(n0));
}

/// Builds a contiguous view into `base` shifted by `byte_delta` bytes with the given `dims`.
fn offsetContiguousView(base: qs.Tensor, byte_delta: usize, dims: []const i32) qs.Tensor {
    return (base.advanceBytes(byte_delta) catch unreachable).reinterpretDType(dims, base.dtype) catch unreachable;
}

test "native llm: feed-forward prefill and decode match direct dispatch" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_2501 });
    defer case.deinit();
    var scratch = try case.stepScratch(256 * 1024);
    defer scratch.deinit();
    _ = try scratch.allocBytes(17);
    // `qs.llm.Step` enforces dense tensors via `Step.check` (no op_contract), so Step inputs use `.packed_no_contract`.
    const step_pack: test_operands.LayoutSpec = .packed_no_contract;

    const d = try case.dims(.{ .H = 64, .I2 = 128 });
    const H: usize = @intCast(d.H);
    const I2: usize = @intCast(d.I2);
    const n = try case.input("n", .bfloat16, &.{d.H}, .{ .layout = step_pack });
    const up = try case.input("up", .bfloat16, &.{ d.I2, d.H }, .{ .layout = step_pack });
    const down = try case.input("down", .bfloat16, &.{ d.H, d.H }, .{ .layout = step_pack });

    const row_specs = [_]struct { rows: i32, tag: []const u8 }{
        .{ .rows = 4, .tag = "m4" },
        .{ .rows = 1, .tag = "m1" },
    };
    for (row_specs) |rs| {
        if (rs.rows == 1) {
            _ = try case.dimsAllow(.{ .M = 1, .H = d.H }, .{ .one = &.{.M} });
        } else {
            _ = try case.dims(.{ .M = rs.rows, .H = d.H });
        }
        const M: usize = @intCast(rs.rows);
        const x = try case.input(rs.tag, .bfloat16, &.{ rs.rows, d.H }, .{ .layout = step_pack });
        const h = try case.scratch("h", .bfloat16, &.{ rs.rows, d.H }, .{ .layout = step_pack });
        const pair = try case.scratch("pair", .bfloat16, &.{ rs.rows, d.I2 }, .{ .layout = step_pack });
        const act = try case.scratch("act", .bfloat16, &.{ rs.rows, d.H }, .{ .layout = step_pack });
        const projection = try case.scratch("proj", .bfloat16, &.{ rs.rows, d.H }, .{ .layout = step_pack });
        const expected = try case.output("expected", .bfloat16, &.{ rs.rows, d.H }, .{ .layout = step_pack });

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x.tensor, n.tensor, h.tensor, 1e-5, .fast_lossless);
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, h.tensor, up.tensor, pair.tensor, .fast_lossless);
        try qs.ext.llm.fusedSwiglu(ctx.dev, &ctx.pipelines, &enc, pair.tensor, act.tensor);
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, act.tensor, down.tensor, projection.tensor, .fast_lossless);
        try qs.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc, x.tensor, projection.tensor, expected.tensor, .add);
        enc.end();
        _ = try cb.commitAndWait();

        var step = try qs.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        const normalized = try step.rmsNorm(x.tensor, n.tensor, 1e-5);
        const gate_up = try step.linear(normalized, .{ .format = .bf16_nt, .weight = up.tensor });
        const hidden = try step.gated(gate_up, .silu);
        const result = try step.add(x.tensor, try step.linear(hidden, .{ .format = .bf16_nt, .weight = down.tensor }));
        try std.testing.expectEqual(enc.dispatch_count, step.enc.dispatch_count);
        try step.submit();
        try std.testing.expectError(error.CommandBufferCommitFailed, step.submit());
        try std.testing.expectError(error.EncoderBeginFailed, step.add(x.tensor, x.tensor));
        _ = try step.wait();

        // 1. Exact bit equality between Step and direct dispatch.
        const exp_log = try expected.logical(u16);
        try std.testing.expectEqualSlices(u16, exp_log, result.hostSlice(u16).?);
        try std.testing.expectError(error.CommandBufferExecutionFailed, step.wait());

        // 2. Independent CPU reference over the entire feed-forward block (kills self-oracle mutants).
        const x_s = try x.logical(u16);
        const n_s = try n.logical(u16);
        const up_s = try up.logical(u16);
        const down_s = try down.logical(u16);
        const ref_h = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_h);
        const ref_pair = try std.testing.allocator.alloc(u16, M * I2);
        defer std.testing.allocator.free(ref_pair);
        const ref_act = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_act);
        const ref_proj = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_proj);
        const ref_out = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_out);

        try ref.rmsNorm(u16, x_s, n_s, ref_h, M, H, 1e-5);
        try ref.quantLinear(ref_h, .{ .format = .bf16_nt, .weight = up_s }, ref_pair, M, I2, H);
        try ref.gated(ref_pair, ref_act, M, H, .silu);
        try ref.quantLinear(ref_act, .{ .format = .bf16_nt, .weight = down_s }, ref_proj, M, H, H);
        for (0..M * H) |i| {
            ref_out[i] = qs.f32ToBf16(qs.bf16ToF32(x_s[i]) + qs.bf16ToF32(ref_proj[i]));
        }
        // Analytical forward-error floor propagated across the 5-stage feed-forward chain:
        // rmsNorm (2 BF16 ULP) -> up linear (γ_H) -> gated SiLU (|d silu/dg| ≤ 1.1, 1 ULP) -> down linear (γ_H) -> add (1 ULP).
        const out_floors = try std.testing.allocator.alloc(f32, M * H);
        defer std.testing.allocator.free(out_floors);
        const h_err = try std.testing.allocator.alloc(f64, H);
        defer std.testing.allocator.free(h_err);
        const pair_err = try std.testing.allocator.alloc(f64, I2);
        defer std.testing.allocator.free(pair_err);
        const act_err = try std.testing.allocator.alloc(f64, H);
        defer std.testing.allocator.free(act_err);
        const gamma_h: f64 = test_operands.fp32Gamma(H);
        const u_bf1: f64 = test_operands.BF16_1ULP_REL;
        const u_bf2: f64 = test_operands.BF16_2ULP_REL;
        for (0..M) |m| {
            for (0..H) |k| {
                h_err[k] = u_bf2 * @abs(@as(f64, qs.bf16ToF32(ref_h[m * H + k])));
            }
            for (0..I2) |i| {
                var prop: f64 = 0;
                var abs_sum: f64 = 0;
                for (0..H) |k| {
                    const aw = @abs(@as(f64, qs.bf16ToF32(up_s[i * H + k])));
                    prop += h_err[k] * aw;
                    abs_sum += @abs(@as(f64, qs.bf16ToF32(ref_h[m * H + k]))) * aw;
                }
                pair_err[i] = prop + gamma_h * abs_sum + u_bf1 * @abs(@as(f64, qs.bf16ToF32(ref_pair[m * I2 + i])));
            }
            for (0..H) |i| {
                const gv: f64 = qs.bf16ToF32(ref_pair[m * I2 + i]);
                const uv: f64 = qs.bf16ToF32(ref_pair[m * I2 + H + i]);
                const sig: f64 = 1.0 / (1.0 + @exp(-gv));
                const silu_g: f64 = gv * sig;
                const d_silu: f64 = @abs(sig * (1.0 + gv * (1.0 - sig)));
                act_err[i] = d_silu * @abs(uv) * pair_err[i] + @abs(silu_g) * pair_err[H + i] +
                    u_bf1 * @abs(@as(f64, qs.bf16ToF32(ref_act[m * H + i])));
            }
            for (0..H) |o| {
                var prop: f64 = 0;
                var abs_sum: f64 = 0;
                for (0..H) |k| {
                    const aw = @abs(@as(f64, qs.bf16ToF32(down_s[o * H + k])));
                    prop += act_err[k] * aw;
                    abs_sum += @abs(@as(f64, qs.bf16ToF32(ref_act[m * H + k]))) * aw;
                }
                const proj_err = prop + gamma_h * abs_sum + u_bf1 * @abs(@as(f64, qs.bf16ToF32(ref_proj[m * H + o])));
                out_floors[m * H + o] = @floatCast(proj_err);
            }
        }
        try expected.expectBf16Floors(ref_out, out_floors, test_operands.BF16_1ULP_REL);
    }
    try std.testing.expectEqual(17, scratch.used());
    var cancelled = try qs.llm.Step.begin(&ctx, &scratch);
    _ = try cancelled.add(n.tensor, n.tensor);
    cancelled.deinit();
    try std.testing.expectEqual(17, scratch.used());
    try case.finish();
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

    // Unsubmitted command buffer must cancel cleanly without mutating the KV cache.
    {
        var cb = try ctx.beginCommandBuffer(true);
        defer cb.release();
        var enc = try cb.beginCompute();
        try qs.ops.kvAppendPairBf16(ctx.dev, &ctx.pipelines, &enc, k_cancel.tensor, v_cancel.tensor, cache_k.tensor, cache_v.tensor, 0);
        enc.end();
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

        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ops.kvAppendPairBf16(ctx.dev, &ctx.pipelines, &enc, k_step.tensor, v_step.tensor, cache_k.tensor, cache_v.tensor, @intCast(ref_len));
            enc.end();
            _ = try cb.commitAndWait();
        }
        var k_view = cache_k.tensor;
        var v_view = cache_v.tensor;
        k_view.shape[2] = @intCast(ref_len + S_new);
        v_view.shape[2] = @intCast(ref_len + S_new);

        var step = try qs.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        const q = try step.rope(k_step.tensor, .{ .dims = @intCast(D), .offset = rope_off });
        const y = try step.attention(q, k_view, v_view, .{ .scale = attn_scale });
        try step.submit();
        _ = try step.wait();

        const k_log = try k_step.logical(u16);
        const v_log = try v_step.logical(u16);
        try ref.appendKV(k_log, ref_k, B, HKV, S_new, D, CAP, ref_len);
        try ref.appendKV(v_log, ref_v, B, HKV, S_new, D, CAP, ref_len);
        ref_len += S_new;

        try ref.rope(u16, k_log, q_ref, B, HKV, S_new, D, .{ .dims = @intCast(D), .offset = rope_off });

        // `Step.rope` uses the deterministic double-float kernel (`qs_rope_math.h`) and matches
        // `llm_ref.rope` 0-ULP bit-exact.
        const q_got = q.hostSlice(u16).?[0 .. B * HKV * S_new * D];
        try std.testing.expectEqualSlices(u16, q_ref, q_got);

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
            .scale = attn_scale,
            .causal = true,
            .causal_offset = @intCast(causal_off),
        });

        // `y` is a Step-owned scratch tensor (not `case.output`), so the loop below performs the
        // full-element analytical floor check; `case.finish()` checks `cache_k`/`cache_v` and pads.
        const y_got = y.hostSlice(u16).?;
        for (0..B) |bi| {
            for (0..HKV) |hi| {
                for (0..S_new) |si| {
                    const q_row_off = ((bi * HKV + hi) * S_new + si) * D;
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
                            attn_scale,
                            true,
                            causal_off,
                            0,
                            bi,
                            hi,
                            si,
                            dd,
                            false,
                        );
                        const idx = q_row_off + dd;
                        const wf = qs.bf16ToF32(y_ref[idx]);
                        const gf = qs.bf16ToF32(y_got[idx]);
                        try std.testing.expect(std.math.isFinite(gf));
                        try std.testing.expect(@abs(@as(f64, wf) - @as(f64, gf)) <= @as(f64, floor) + @as(f64, test_operands.BF16_1ULP_REL) * @abs(@as(f64, wf)));
                    }
                }
            }
        }
    }

    // Verify full cache bit-exactness and pad integrity on both `cache_k` and `cache_v`.
    try cache_k.expectEqual(u16, ref_k);
    try cache_v.expectEqual(u16, ref_v);

    // Aliased K/V refusal on Step.attention must emit zero dispatches.
    var step = try qs.llm.Step.begin(&ctx, &scratch);
    defer step.deinit();
    var aliased_kv = cache_k.tensor;
    aliased_kv.shape[2] = @intCast(ref_len);
    try std.testing.expectError(error.InvalidShape, step.attention(k_cancel.tensor, aliased_kv, aliased_kv, .{ .scale = 0.25 }));
    try std.testing.expectEqual(0, step.enc.dispatch_count);

    try case.finish();
}

test "native llm: gather, cast, route and update caller-owned recurrent state" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_2601 });
    defer case.deinit();
    var arena = try case.stepScratch(1024 * 1024);
    defer arena.deinit();
    const step_pack: test_operands.LayoutSpec = .packed_no_contract;

    // Multi-row gather/cast/topK (V=5, E=7, M=3, K=2) and multi-batch/head recurrent state (B=2, H=3, DK=33, DV=36).
    const gd = try case.dims(.{ .V = 5, .E = 7, .M = 3, .K = 2 });
    const table = try case.input("table", .bfloat16, &.{ gd.V, gd.E }, .{ .layout = step_pack });
    const ids = try case.indices("ids", &.{gd.M}, .{ .lo = 0, .hi = gd.V, .layout = step_pack });

    const rd = try case.dims(.{ .B = 2, .H = 3, .DK = 33, .DV = 36 });
    const rq = try case.input("rq", .bfloat16, &.{ rd.B, rd.H, rd.DK }, .{ .layout = step_pack });
    const rk = try case.input("rk", .bfloat16, &.{ rd.B, rd.H, rd.DK }, .{ .layout = step_pack });
    const rv = try case.input("rv", .bfloat16, &.{ rd.B, rd.H, rd.DV }, .{ .layout = step_pack });
    var srng = test_operands.Rng.init(0x5d9a_2602);
    var dec_vals: [6]f32 = undefined;
    var beta_vals: [6]f32 = undefined;
    for (&dec_vals, &beta_vals) |*dv, *bv| {
        dv.* = 0.35 + (srng.nextUnitF32() + 1.0) * 0.25;
        bv.* = 0.15 + (srng.nextUnitF32() + 1.0) * 0.30;
    }
    const decay = try case.input("decay", .float32, &.{ rd.B, rd.H }, .{
        .layout = step_pack,
        .set = .{ .literal_f32 = &dec_vals },
    });
    const beta = try case.input("beta", .float32, &.{ rd.B, rd.H }, .{
        .layout = step_pack,
        .set = .{ .literal_f32 = &beta_vals },
    });
    const state = try case.inout("state", .float32, &.{ rd.B, rd.H, rd.DV, rd.DK }, .{ .layout = step_pack });
    const ref_state = try std.testing.allocator.dupe(f32, try state.logical(f32));
    defer std.testing.allocator.free(ref_state);

    var step = try qs.llm.Step.begin(&ctx, &arena);
    defer step.deinit();
    const row = try step.gather(table.tensor, ids.tensor);
    const raw = try step.cast(row, .float32);
    const routes = try step.topK(row, null, .{ .top_k = @intCast(gd.K) });
    const y = try step.recurrent(rq.tensor, rk.tensor, rv.tensor, decay.tensor, beta.tensor, state.tensor);
    try step.submit();
    _ = try step.wait();

    // 1. Verify gather + cast against host table rows.
    const tbl_s = try table.logical(u16);
    const ids_s = try ids.logical(i32);
    const M_u: usize = @intCast(gd.M);
    const E_u: usize = @intCast(gd.E);
    const K_u: usize = @intCast(gd.K);
    const ref_row = try std.testing.allocator.alloc(u16, M_u * E_u);
    defer std.testing.allocator.free(ref_row);
    const raw_s = raw.hostSlice(f32).?;
    for (0..M_u) |m| {
        const ti: usize = @intCast(ids_s[m]);
        for (0..E_u) |e| {
            const want_bf = tbl_s[ti * E_u + e];
            ref_row[m * E_u + e] = want_bf;
            try std.testing.expectEqual(qs.bf16ToF32(want_bf), raw_s[m * E_u + e]);
        }
    }

    // 2. Verify topK ids AND per-element weights against `llm_ref.moeRouteTopK` (8u FP32 relative).
    const ref_ids = try std.testing.allocator.alloc(i32, M_u * K_u);
    defer std.testing.allocator.free(ref_ids);
    const ref_w = try std.testing.allocator.alloc(f32, M_u * K_u);
    defer std.testing.allocator.free(ref_w);
    try ref.moeRouteTopK(ref_row, null, ref_ids, ref_w, M_u, E_u, .{ .top_k = @intCast(gd.K) });
    try std.testing.expectEqualSlices(i32, ref_ids, routes.ids.hostSlice(i32).?);
    const got_w = routes.weights.hostSlice(f32).?;
    for (ref_w, got_w) |ew, gw| {
        try std.testing.expect(@abs(ew - gw) <= test_operands.MOE_ROUTE_F32_REL * @abs(ew));
    }

    // 3. Verify recurrent output AND updated caller-owned state against `llm_ref.gdnStep` (exact Higham floors).
    const B_u: usize = @intCast(rd.B);
    const H_u: usize = @intCast(rd.H);
    const DK_u: usize = @intCast(rd.DK);
    const DV_u: usize = @intCast(rd.DV);
    const pre_state = try std.testing.allocator.dupe(f32, ref_state);
    defer std.testing.allocator.free(pre_state);
    const rq_s = try rq.logical(u16);
    const rk_s = try rk.logical(u16);
    const rv_s = try rv.logical(u16);
    const dec_s = try decay.logical(f32);
    const beta_s = try beta.logical(f32);
    const ref_y = try std.testing.allocator.alloc(u16, B_u * H_u * DV_u);
    defer std.testing.allocator.free(ref_y);
    try ref.gdnStep(rq_s, rk_s, rv_s, dec_s, beta_s, ref_state, ref_y, B_u, H_u, DK_u, DV_u);
    const gdn_err = try std.testing.allocator.alloc(f64, B_u * H_u * DV_u * DK_u);
    defer std.testing.allocator.free(gdn_err);
    @memset(gdn_err, 0.0);
    const y_floors = try std.testing.allocator.alloc(f32, B_u * H_u * DV_u);
    defer std.testing.allocator.free(y_floors);
    const s_floors = try std.testing.allocator.alloc(f32, B_u * H_u * DV_u * DK_u);
    defer std.testing.allocator.free(s_floors);
    test_operands.gdnStepFloors(rq_s, rk_s, rv_s, dec_s, beta_s, pre_state, gdn_err, y_floors, s_floors, B_u, H_u, DK_u, DV_u);
    const got_y = y.hostSlice(u16).?;
    for (ref_y, got_y, y_floors) |ey, gy, fl| {
        const ef: f64 = qs.bf16ToF32(ey);
        const gf: f64 = qs.bf16ToF32(gy);
        try std.testing.expect(@abs(ef - gf) <= @as(f64, fl) + @as(f64, test_operands.BF16_1ULP_REL) * @abs(ef));
    }
    try state.expectF32Floors(ref_state, s_floors, 0.0);
    try case.finish();
}

test "native llm: grouped projections preserve token-major route order" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_2701 });
    defer case.deinit();
    var arena = try case.stepScratch(1024 * 1024);
    defer arena.deinit();
    const step_pack: test_operands.LayoutSpec = .packed_no_contract;

    // Distinct dims, K=128 -> G=2 groups (zero unit dims!), seeded non-uniform weights, codes, scales, biases, and route weights.
    const d = try case.dims(.{ .T = 3, .R = 2, .E = 4, .N = 8, .K = 128, .KW = 16 });
    const T: usize = @intCast(d.T);
    const R: usize = @intCast(d.R);
    const E: usize = @intCast(d.E);
    const N: usize = @intCast(d.N);
    const K: usize = @intCast(d.K);
    const G: i32 = @divExact(d.K, 64); // 2
    const G_u: usize = @intCast(G);

    const x = try case.input("x", .bfloat16, &.{ d.T, d.K }, .{ .layout = step_pack });
    const w = try case.input("w", .bfloat16, &.{ d.E, d.N, d.K }, .{ .layout = step_pack });
    const codes = try case.input("codes", .uint32, &.{ d.E, d.N, d.KW }, .{ .layout = step_pack });
    const scales = try case.input("scales", .bfloat16, &.{ d.E, d.N, G }, .{ .layout = step_pack });
    const biases = try case.input("biases", .bfloat16, &.{ d.E, d.N, G }, .{ .layout = step_pack });
    const ids = try case.indices("ids", &.{ d.T, d.R }, .{ .lo = 0, .hi = d.E, .layout = step_pack });
    const weights = try case.input("weights", .float32, &.{ d.T, d.R }, .{ .layout = step_pack });

    var step = try qs.llm.Step.begin(&ctx, &arena);
    defer step.deinit();
    const dense = try step.groupedLinear(x.tensor, .{ .format = .bf16_nt, .weight = w.tensor }, ids.tensor);
    const q4 = try step.groupedLinear(x.tensor, .{
        .format = .q4_g64_affine,
        .weight = codes.tensor,
        .scales = scales.tensor,
        .biases = biases.tensor,
    }, ids.tensor);
    const out = try step.combine(dense, weights.tensor);
    try step.submit();
    _ = try step.wait();

    const ref_dense = try std.testing.allocator.alloc(u16, T * R * N);
    defer std.testing.allocator.free(ref_dense);
    const ref_q4 = try std.testing.allocator.alloc(u16, T * R * N);
    defer std.testing.allocator.free(ref_q4);
    const ref_out = try std.testing.allocator.alloc(u16, T * N);
    defer std.testing.allocator.free(ref_out);

    const x_s = try x.logical(u16);
    const w_s = try w.logical(u16);
    const c_s = try codes.logical(u32);
    const sc_s = try scales.logical(u16);
    const bi_s = try biases.logical(u16);
    const ids_s = try ids.logical(i32);
    const wt_s = try weights.logical(f32);

    try ref.groupedLinear(x_s, .{ .format = .bf16_nt, .weight = w_s }, ids_s, ref_dense, T, R, K, N, null);
    try ref.groupedLinear(x_s, .{ .format = .q4_g64_affine, .codes = c_s, .scales = sc_s, .biases = bi_s }, ids_s, ref_q4, T, R, K, N, null);
    try ref.combine(dense.hostSlice(u16).?, wt_s, ref_out, T, R, N);

    const dense_s = dense.hostSlice(u16).?;
    const q4_s = q4.hostSlice(u16).?;
    const out_s = out.hostSlice(u16).?;
    // Analytical Higham dot-product floors γ_K · Σ|x·w| + 1 BF16 ULP relative on every element.
    for (0..T) |t| {
        for (0..R) |r| {
            const e: usize = @intCast(ids_s[t * R + r]);
            for (0..N) |n| {
                var abs_dense: f64 = 0;
                var abs_q4: f64 = 0;
                for (0..K) |k| {
                    const ax = @abs(@as(f64, qs.bf16ToF32(x_s[t * K + k])));
                    abs_dense += ax * @abs(@as(f64, qs.bf16ToF32(w_s[(e * N + n) * K + k])));
                    const word = c_s[(e * N + n) * (K / 8) + (k / 8)];
                    const nib: f64 = @floatFromInt((word >> @intCast((k % 8) * 4)) & 0xF);
                    const g = k / 64;
                    const s_val: f64 = qs.bf16ToF32(sc_s[(e * N + n) * G_u + g]);
                    const b_val: f64 = qs.bf16ToF32(bi_s[(e * N + n) * G_u + g]);
                    abs_q4 += ax * @abs(nib * s_val + b_val);
                }
                const idx = (t * R + r) * N + n;
                const ed: f64 = qs.bf16ToF32(ref_dense[idx]);
                const gd: f64 = qs.bf16ToF32(dense_s[idx]);
                try std.testing.expect(@abs(ed - gd) <= @as(f64, test_operands.dotFloor(K, abs_dense)) + @as(f64, test_operands.BF16_1ULP_REL) * @abs(ed));

                const eq: f64 = qs.bf16ToF32(ref_q4[idx]);
                const gq: f64 = qs.bf16ToF32(q4_s[idx]);
                try std.testing.expect(@abs(eq - gq) <= @as(f64, test_operands.dotFloor(K, abs_q4)) + @as(f64, test_operands.BF16_1ULP_REL) * @abs(eq));
            }
        }
        for (0..N) |n| {
            var abs_comb: f64 = 0;
            for (0..R) |r| {
                abs_comb += @abs(@as(f64, qs.bf16ToF32(dense_s[(t * R + r) * N + n])) * @as(f64, wt_s[t * R + r]));
            }
            const ec: f64 = qs.bf16ToF32(ref_out[t * N + n]);
            const gc: f64 = qs.bf16ToF32(out_s[t * N + n]);
            try std.testing.expect(@abs(ec - gc) <= @as(f64, test_operands.dotFloor(R, abs_comb)) + @as(f64, test_operands.BF16_1ULP_REL) * @abs(ec));
        }
    }
    _ = E;
    try case.finish();
}

test "native llm: per-token ropePositions matches CPU ref and static rope (BF16/F32, bhsd/bshd, non-multiple D=80)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_2801 });
    defer case.deinit();
    var scratch = try case.stepScratch(1024 * 1024);
    defer scratch.deinit();
    const step_pack: test_operands.LayoutSpec = .packed_no_contract;

    const d = try case.dims(.{ .B = 2, .H = 3, .S = 5, .D = 80 });
    const B: usize = @intCast(d.B);
    const H: usize = @intCast(d.H);
    const S: usize = @intCast(d.S);
    const D: usize = @intCast(d.D);
    const dims: u32 = 48;
    const base: f32 = 10000.0;
    const pos_scale: f32 = 0.5;

    const pos_t = try case.indices("pos", &.{ d.B, d.S }, .{
        .lo = 0,
        .hi = 29,
        .layout = test_operands.LayoutSpec.fromContract(qs.ext.llm.rope_positions_contract, .positions, .metal_bf16),
    });
    const pos_vals = try pos_t.logical(i32);

    // 1. Step.ropePositions (dense row-contiguous inputs) + 2. direct `ext.llm.ropePositions`
    //    with padded `.inner_unit` strides from `rope_positions_contract` (both bf16 bhsd & f32 bshd).
    const x_bf_bhsd = try case.input("x_bf_bhsd", .bfloat16, &.{ d.B, d.H, d.S, d.D }, .{ .layout = step_pack });
    const x_f32_bshd = try case.input("x_f32_bshd", .float32, &.{ d.B, d.S, d.H, d.D }, .{ .layout = step_pack });
    const x_bf_pad = try case.input("x_bf_pad", .bfloat16, &.{ d.B, d.H, d.S, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ext.llm.rope_positions_contract, .x, .metal_bf16),
    });
    const x_f32_pad = try case.input("x_f32_pad", .float32, &.{ d.B, d.S, d.H, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ext.llm.rope_positions_contract, .x, .metal_f32),
    });
    const y_bf_pad = try case.output("y_bf_pad", .bfloat16, &.{ d.B, d.H, d.S, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ext.llm.rope_positions_contract, .out, .metal_bf16),
    });
    const y_f32_pad = try case.output("y_f32_pad", .float32, &.{ d.B, d.S, d.H, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ext.llm.rope_positions_contract, .out, .metal_f32),
    });

    const ref_bf_pad = try std.testing.allocator.alloc(u16, B * H * S * D);
    defer std.testing.allocator.free(ref_bf_pad);
    const ref_f32_pad = try std.testing.allocator.alloc(f32, B * H * S * D);
    defer std.testing.allocator.free(ref_f32_pad);
    const bf_pad_floors = try std.testing.allocator.alloc(f32, B * H * S * D);
    defer std.testing.allocator.free(bf_pad_floors);
    const f32_pad_floors = try std.testing.allocator.alloc(f32, B * H * S * D);
    defer std.testing.allocator.free(f32_pad_floors);

    for ([_]bool{ false, true }) |traditional| {
        const cfg_bhsd: qs.ext.llm.RopePositionsConfig = .{
            .dims = dims,
            .traditional = traditional,
            .base = base,
            .scale = pos_scale,
            .layout = .bhsd,
        };
        const cfg_bshd: qs.ext.llm.RopePositionsConfig = .{
            .dims = dims,
            .traditional = traditional,
            .base = base,
            .scale = pos_scale,
            .layout = .bshd,
        };

        var step = try qs.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        const y_bf = try step.ropePositions(x_bf_bhsd.tensor, pos_t.tensor, cfg_bhsd);
        const y_f32 = try step.ropePositions(x_f32_bshd.tensor, pos_t.tensor, cfg_bshd);
        try step.submit();
        _ = try step.wait();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.ropePositions(ctx.dev, &ctx.pipelines, &enc, x_bf_pad.tensor, pos_t.tensor, y_bf_pad.tensor, cfg_bhsd);
        try qs.ext.llm.ropePositions(ctx.dev, &ctx.pipelines, &enc, x_f32_pad.tensor, pos_t.tensor, y_f32_pad.tensor, cfg_bshd);
        enc.end();
        _ = try cb.commitAndWait();

        const half_d = dims / 2;
        const xb = try x_bf_bhsd.logical(u16);
        const yb = y_bf.hostSlice(u16).?;
        const xf = try x_f32_bshd.logical(f32);
        const yf = y_f32.hostSlice(f32).?;
        const xbp = try x_bf_pad.logical(u16);
        const xfp = try x_f32_pad.logical(f32);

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
                        const bw0: f64 = bx0 * c - bx1 * sn;
                        const bw1: f64 = bx0 * sn + bx1 * c;
                        const bfl: f64 = test_operands.ropePairFloor(bx0, bx1, @abs(ang));
                        try std.testing.expect(@abs(bw0 - @as(f64, qs.bf16ToF32(yb[off_bhsd + d0]))) <= bfl + @as(f64, test_operands.BF16_2ULP_REL) * @abs(bw0));
                        try std.testing.expect(@abs(bw1 - @as(f64, qs.bf16ToF32(yb[off_bhsd + d1]))) <= bfl + @as(f64, test_operands.BF16_2ULP_REL) * @abs(bw1));

                        const fx0: f64 = xf[off_bshd + d0];
                        const fx1: f64 = xf[off_bshd + d1];
                        const ffl: f64 = test_operands.ropePairFloor(fx0, fx1, @abs(ang));
                        try std.testing.expect(@abs((fx0 * c - fx1 * sn) - @as(f64, yf[off_bshd + d0])) <= ffl);
                        try std.testing.expect(@abs((fx0 * sn + fx1 * c) - @as(f64, yf[off_bshd + d1])) <= ffl);

                        const pbx0: f64 = qs.bf16ToF32(xbp[off_bhsd + d0]);
                        const pbx1: f64 = qs.bf16ToF32(xbp[off_bhsd + d1]);
                        ref_bf_pad[off_bhsd + d0] = qs.f32ToBf16(@floatCast(pbx0 * c - pbx1 * sn));
                        ref_bf_pad[off_bhsd + d1] = qs.f32ToBf16(@floatCast(pbx0 * sn + pbx1 * c));
                        const pbfl = test_operands.ropePairFloor(pbx0, pbx1, @abs(ang));
                        bf_pad_floors[off_bhsd + d0] = pbfl;
                        bf_pad_floors[off_bhsd + d1] = pbfl;

                        const pfx0: f64 = xfp[off_bshd + d0];
                        const pfx1: f64 = xfp[off_bshd + d1];
                        ref_f32_pad[off_bshd + d0] = @floatCast(pfx0 * c - pfx1 * sn);
                        ref_f32_pad[off_bshd + d1] = @floatCast(pfx0 * sn + pfx1 * c);
                        const pffl = test_operands.ropePairFloor(pfx0, pfx1, @abs(ang));
                        f32_pad_floors[off_bshd + d0] = pffl;
                        f32_pad_floors[off_bshd + d1] = pffl;
                    }
                    for (dims..D) |dd| {
                        try std.testing.expectEqual(xb[off_bhsd + dd], yb[off_bhsd + dd]);
                        try std.testing.expectEqual(xf[off_bshd + dd], yf[off_bshd + dd]);
                        ref_bf_pad[off_bhsd + dd] = xbp[off_bhsd + dd];
                        ref_f32_pad[off_bshd + dd] = xfp[off_bshd + dd];
                        bf_pad_floors[off_bhsd + dd] = 0.0;
                        f32_pad_floors[off_bshd + dd] = 0.0;
                    }
                }
            }
        }
        try y_bf_pad.expectBf16Floors(ref_bf_pad, bf_pad_floors, test_operands.BF16_2ULP_REL);
        try y_f32_pad.expectF32Floors(ref_f32_pad, f32_pad_floors, 0.0);
    }

    // 0-ULP agreement with static Step.rope on sequential positions [5..5+S).
    const seq_pos = try case.indices("seq_pos", &.{d.S}, .{
        .lo = 5,
        .hi = 15,
        .layout = step_pack,
        .map = .{ .literal = &[_]i32{ 5, 6, 7, 8, 9 } },
    });
    var step = try qs.llm.Step.begin(&ctx, &scratch);
    defer step.deinit();
    const ref_static = try step.rope(x_bf_bhsd.tensor, .{ .dims = dims, .offset = 5, .traditional = false, .base = base, .scale = 1.0 });
    const got_pos = try step.ropePositions(x_bf_bhsd.tensor, seq_pos.tensor, .{ .dims = dims, .traditional = false, .base = base, .scale = 1.0, .layout = .bhsd });
    try step.submit();
    _ = try step.wait();
    try std.testing.expectEqualSlices(u16, ref_static.hostSlice(u16).?, got_pos.hostSlice(u16).?);
    try case.finish();
}

test "native llm: sliding-window and soft-capped dense attention match CPU ref (non-multiple D=80)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_2901 });
    defer case.deinit();
    var scratch = try case.stepScratch(2 * 1024 * 1024);
    defer scratch.deinit();
    const step_pack: test_operands.LayoutSpec = .packed_no_contract;

    // Multi-batch (B=2, HQ=6, HKV=3, SQ=4, CAP=11, LEN=9, D=80) + padded `.inner_unit` K/V direct check.
    const d = try case.dims(.{ .B = 2, .HQ = 6, .HKV = 3, .SQ = 4, .CAP = 11, .LEN = 9, .D = 80 });
    const B: usize = @intCast(d.B);
    const HQ: usize = @intCast(d.HQ);
    const HKV: usize = @intCast(d.HKV);
    const SQ: usize = @intCast(d.SQ);
    const cap: usize = @intCast(d.CAP);
    const len: u32 = @intCast(d.LEN);
    const D: usize = @intCast(d.D);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    const window_size: u32 = 3;
    const softcap: f32 = 20.0;

    const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{ .layout = step_pack });
    const cache_k = try case.input("cache_k", .bfloat16, &.{ d.B, d.HKV, d.CAP, d.D }, .{ .layout = step_pack });
    const cache_v = try case.input("cache_v", .bfloat16, &.{ d.B, d.HKV, d.CAP, d.D }, .{ .layout = step_pack });
    var k_view = cache_k.tensor;
    var v_view = cache_v.tensor;
    k_view.shape[2] = @intCast(len);
    v_view.shape[2] = @intCast(len);

    // Padded `.inner_unit` K/V (`k_ss > D`, `k_sh > LEN * k_ss`, `k_sb > HKV * k_sh`) for direct `denseGqaAttention`.
    const k_pad = try case.input("k_pad", .bfloat16, &.{ d.B, d.HKV, d.LEN, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ext.llm.dense_gqa_attn_contract, .k, .metal),
    });
    const v_pad = try case.input("v_pad", .bfloat16, &.{ d.B, d.HKV, d.LEN, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ext.llm.dense_gqa_attn_contract, .v, .metal),
    });
    const out_pad = try case.output("out_pad", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ext.llm.dense_gqa_attn_contract, .out, .metal),
    });

    const ds = try case.dimsAllow(.{ .B = d.B, .HQ = d.HQ, .SQ1 = 1, .D = d.D }, .{ .one = &.{.SQ1} });
    const q_single = try case.input("q_single", .bfloat16, &.{ ds.B, ds.HQ, ds.SQ1, ds.D }, .{ .layout = step_pack });

    // Reject negative softcap, NaN softcap, and non-causal sliding window with SQ > 1 before dispatching.
    {
        var bad = try qs.llm.Step.begin(&ctx, &scratch);
        defer bad.deinit();
        try std.testing.expectError(error.InvalidShape, bad.attention(q.tensor, k_view, v_view, .{ .scale = scale, .softcap = -1.0 }));
        try std.testing.expectError(error.InvalidShape, bad.attention(q.tensor, k_view, v_view, .{ .scale = scale, .softcap = std.math.nan(f32) }));
        try std.testing.expectError(error.InvalidShape, bad.attention(q.tensor, k_view, v_view, .{ .scale = scale, .causal = false, .window_size = window_size }));
        try std.testing.expectEqual(@as(u32, 0), bad.enc.dispatch_count);
    }

    const StepCase = struct { q_op: *test_operands.Operand, sq_len: usize, causal: bool };
    const cases = [_]StepCase{
        .{ .q_op = q, .sq_len = SQ, .causal = true },
        .{ .q_op = q_single, .sq_len = 1, .causal = false },
    };

    const ks_s = try cache_k.logical(u16);
    const vs_s = try cache_v.logical(u16);
    for (cases) |c| {
        var step = try qs.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        const out = try step.attention(c.q_op.tensor, k_view, v_view, .{
            .scale = scale,
            .causal = c.causal,
            .window_size = window_size,
            .softcap = softcap,
        });
        try step.submit();
        _ = try step.wait();

        const qs_s = try c.q_op.logical(u16);
        const os_s = out.hostSlice(u16).?;
        const offset: usize = if (c.causal) len - c.sq_len else 0;

        for (0..B) |bi| {
            for (0..HQ) |hq| {
                const hkv = hq / (HQ / HKV);
                for (0..c.sq_len) |sq| {
                    const max_k: usize = if (c.causal) @min(@as(usize, len), offset + sq + 1) else @as(usize, len);
                    const min_k: usize = if (max_k > window_size) max_k - window_size else 0;
                    var scores: [16]f64 = undefined;
                    var max_s: f64 = -std.math.inf(f64);
                    for (min_k..max_k) |ki| {
                        var dot: f64 = 0.0;
                        for (0..D) |di| {
                            const qv: f64 = qs.bf16ToF32(qs_s[((bi * HQ + hq) * c.sq_len + sq) * D + di]);
                            const kv_v: f64 = qs.bf16ToF32(ks_s[((bi * HKV + hkv) * cap + ki) * D + di]);
                            dot += qv * kv_v;
                        }
                        var sc = dot * @as(f64, scale);
                        sc = @as(f64, softcap) * std.math.tanh(std.math.clamp(sc / @as(f64, softcap), -15.0, 15.0));
                        scores[ki] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    var denom: f64 = 0.0;
                    for (min_k..max_k) |ki| denom += @exp(scores[ki] - max_s);
                    var dot_sum_max: f64 = 0.0;
                    for (min_k..max_k) |ki| {
                        var dot_abs: f64 = 0.0;
                        for (0..D) |di| {
                            dot_abs += @abs(@as(f64, qs.bf16ToF32(qs_s[((bi * HQ + hq) * c.sq_len + sq) * D + di])) *
                                @as(f64, qs.bf16ToF32(ks_s[((bi * HKV + hkv) * cap + ki) * D + di])));
                        }
                        if (dot_abs > dot_sum_max) dot_sum_max = dot_abs;
                    }
                    for (0..D) |di| {
                        var acc: f64 = 0.0;
                        var sum_abs_v: f64 = 0.0;
                        var max_abs_v: f64 = 0.0;
                        for (min_k..max_k) |ki| {
                            const w = @exp(scores[ki] - max_s) / denom;
                            const vv: f64 = qs.bf16ToF32(vs_s[((bi * HKV + hkv) * cap + ki) * D + di]);
                            acc += w * vv;
                            sum_abs_v += @abs(vv);
                            if (@abs(vv) > max_abs_v) max_abs_v = @abs(vv);
                        }
                        const fl: f64 = test_operands.attentionWeightsFloor(max_k - min_k, D, scale, dot_sum_max, sum_abs_v, softcap, max_abs_v, false);
                        const got: f64 = qs.bf16ToF32(os_s[((bi * HQ + hq) * c.sq_len + sq) * D + di]);
                        try std.testing.expect(@abs(acc - got) <= fl + @as(f64, test_operands.BF16_1ULP_REL) * @abs(acc));
                    }
                }
            }
        }
    }

    // Direct `denseGqaAttention` on padded `.inner_unit` K/V (`k_ss > D`, `k_sb > HKV * k_sh`).
    const pad_off: u32 = @intCast(d.LEN - d.SQ);
    var cb_p = try ctx.beginCommandBuffer(true);
    var enc_p = try cb_p.beginCompute();
    try qs.ext.llm.denseGqaAttention(ctx.dev, &ctx.pipelines, &enc_p, q.tensor, k_pad.tensor, v_pad.tensor, out_pad.tensor, .{
        .scale = scale,
        .is_causal = true,
        .causal_offset = pad_off,
        .window_size = window_size,
        .softcap = softcap,
    });
    enc_p.end();
    _ = try cb_p.commitAndWait();

    const q_log = try q.logical(u16);
    const kp_log = try k_pad.logical(u16);
    const vp_log = try v_pad.logical(u16);
    const ref_pad = try std.testing.allocator.alloc(u16, B * HQ * SQ * D);
    defer std.testing.allocator.free(ref_pad);
    try qs.llm_ref.attention(q_log, kp_log, vp_log, ref_pad, B, HQ, HKV, SQ, @intCast(d.LEN), D, .{
        .scale = scale,
        .causal = true,
        .causal_offset = pad_off,
        .window_size = window_size,
        .softcap = softcap,
    });
    const pad_floors = try std.testing.allocator.alloc(f32, B * HQ * SQ * D);
    defer std.testing.allocator.free(pad_floors);
    for (0..B) |bi| for (0..HQ) |hi| for (0..SQ) |si| for (0..D) |di| {
        pad_floors[((bi * HQ + hi) * SQ + si) * D + di] = test_operands.denseAttentionFloorWithSoftcap(
            q_log,
            kp_log,
            vp_log,
            HQ,
            HKV,
            SQ,
            @intCast(d.LEN),
            D,
            scale,
            true,
            pad_off,
            window_size,
            softcap,
            bi,
            hi,
            si,
            di,
            false,
        );
    };
    try out_pad.expectBf16Floors(ref_pad, pad_floors, test_operands.BF16_1ULP_REL);
    try case.finish();
}

test "gpu: quickgroup-llm Slice 1 single-owner parity (greedyArgmax bf16/f32, gdnStep, combine)" {
    const LS = test_operands.LayoutSpec;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // 1. greedyArgmax BF16 + F32 (B=3, V=1025 non-multiple of 256, with explicit ties & all-negative row).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_8201 });
        defer case.deinit();
        const d = try case.dims(.{ .B = 3, .V = 1025 });
        const B: usize = @intCast(d.B);
        const V: usize = @intCast(d.V);

        var rng = test_operands.Rng.init(0x5d9a_8202);
        const bf_s = try std.testing.allocator.alloc(u16, B * V);
        defer std.testing.allocator.free(bf_s);
        const f32_s = try std.testing.allocator.alloc(f32, B * V);
        defer std.testing.allocator.free(f32_s);
        for (0..B) |b| {
            for (0..V) |v| {
                const u = rng.nextUnitF32();
                const val: f32 = if (b == 2) -8.0 + (u + 1.0) * 3.75 else u * 4.0;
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

        const logits_bf = try case.input("logits_bf", .bfloat16, &.{ d.B, d.V }, .{
            .layout = LS.fromContract(qs.ext.llm.greedy_argmax_contract, .logits, .metal_bf16),
            .set = .{ .literal_u16 = bf_s },
        });
        const logits_f32 = try case.input("logits_f32", .float32, &.{ d.B, d.V }, .{
            .layout = LS.fromContract(qs.ext.llm.greedy_argmax_contract, .logits, .metal_f32),
            .set = .{ .literal_f32 = f32_s },
        });
        const ids_bf = try case.output("ids_bf", .int32, &.{d.B}, .{ .layout = LS.fromContract(qs.ext.llm.greedy_argmax_contract, .out_ids, .metal_bf16) });
        const vals_bf = try case.output("vals_bf", .float32, &.{d.B}, .{ .layout = LS.fromContract(qs.ext.llm.greedy_argmax_contract, .out_vals, .metal_bf16) });
        const ids_f32 = try case.output("ids_f32", .int32, &.{d.B}, .{ .layout = LS.fromContract(qs.ext.llm.greedy_argmax_contract, .out_ids, .metal_f32) });
        const vals_f32 = try case.output("vals_f32", .float32, &.{d.B}, .{ .layout = LS.fromContract(qs.ext.llm.greedy_argmax_contract, .out_vals, .metal_f32) });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.greedyArgmax(ctx.dev, &ctx.pipelines, &enc, logits_bf.tensor, ids_bf.tensor, vals_bf.tensor);
        try qs.ext.llm.greedyArgmax(ctx.dev, &ctx.pipelines, &enc, logits_f32.tensor, ids_f32.tensor, vals_f32.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        var ref_ids: [3]i32 = undefined;
        var ref_vals: [3]f32 = undefined;
        try qs.llm_ref.greedyArgmax(u16, bf_s, &ref_ids, &ref_vals, B, V);
        try ids_bf.expectEqual(i32, &ref_ids);
        try vals_bf.expectEqual(f32, &ref_vals);

        try qs.llm_ref.greedyArgmax(f32, f32_s, &ref_ids, &ref_vals, B, V);
        try ids_f32.expectEqual(i32, &ref_ids);
        try vals_f32.expectEqual(f32, &ref_vals);
        try case.finish();
    }

    // 2. gdnStep (B=2, H=4, DK=128, DV=64): verify against qs.llm_ref and repeat determinism.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_8210 });
        defer case.deinit();
        const d = try case.dims(.{ .B = 2, .H = 4, .DK = 128, .DV = 64 });
        const B: usize = @intCast(d.B);
        const H: usize = @intCast(d.H);
        const DK: usize = @intCast(d.DK);
        const DV: usize = @intCast(d.DV);

        var rng = test_operands.Rng.init(0x5d9a_8211);
        var dec_h: [2 * 4]f32 = undefined;
        var beta_h: [2 * 4]f32 = undefined;
        for (&dec_h, &beta_h) |*dv, *bv| {
            dv.* = 0.25 + (rng.nextUnitF32() + 1.0) * 0.35;
            bv.* = 0.10 + (rng.nextUnitF32() + 1.0) * 0.40;
        }

        const q = try case.input("q", .bfloat16, &.{ d.B, d.H, d.DK }, .{ .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .q, .metal) });
        const k = try case.input("k", .bfloat16, &.{ d.B, d.H, d.DK }, .{ .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .k, .metal) });
        const v = try case.input("v", .bfloat16, &.{ d.B, d.H, d.DV }, .{ .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .v, .metal) });
        const decay = try case.input("decay", .float32, &.{ d.B, d.H }, .{
            .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .decay, .metal),
            .set = .{ .literal_f32 = &dec_h },
        });
        const beta = try case.input("beta", .float32, &.{ d.B, d.H }, .{
            .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .beta, .metal),
            .set = .{ .literal_f32 = &beta_h },
        });
        const state1 = try case.inout("state1", .float32, &.{ d.B, d.H, d.DV, d.DK }, .{ .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .state, .metal) });
        const init_state = try std.testing.allocator.dupe(f32, try state1.logical(f32));
        defer std.testing.allocator.free(init_state);
        const state2 = try case.inout("state2", .float32, &.{ d.B, d.H, d.DV, d.DK }, .{
            .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .state, .metal),
            .set = .{ .literal_f32 = init_state },
        });
        const out1 = try case.output("out1", .bfloat16, &.{ d.B, d.H, d.DV }, .{ .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .out, .metal) });
        const out2 = try case.output("out2", .bfloat16, &.{ d.B, d.H, d.DV }, .{ .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .out, .metal) });

        const q_s = try q.logical(u16);
        const k_s = try k.logical(u16);
        const v_s = try v.logical(u16);
        const ref_state = try std.testing.allocator.dupe(f32, init_state);
        defer std.testing.allocator.free(ref_state);
        const state_err = try std.testing.allocator.alloc(f64, B * H * DV * DK);
        defer std.testing.allocator.free(state_err);
        @memset(state_err, 0.0);
        const ref_out = try std.testing.allocator.alloc(u16, B * H * DV);
        defer std.testing.allocator.free(ref_out);
        const out_floors = try std.testing.allocator.alloc(f32, B * H * DV);
        defer std.testing.allocator.free(out_floors);
        const state_floors = try std.testing.allocator.alloc(f32, B * H * DV * DK);
        defer std.testing.allocator.free(state_floors);

        try qs.llm_ref.gdnStep(q_s, k_s, v_s, &dec_h, &beta_h, ref_state, ref_out, B, H, DK, DV);
        test_operands.gdnStepFloors(q_s, k_s, v_s, &dec_h, &beta_h, init_state, state_err, out_floors, state_floors, B, H, DK, DV);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.gdnStep(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, decay.tensor, beta.tensor, state1.tensor, out1.tensor);
        try qs.ext.llm.gdnStep(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, decay.tensor, beta.tensor, state2.tensor, out2.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        try state1.expectSameAs(f32, state2);
        try out1.expectSameAs(u16, out2);
        try state1.expectF32Floors(ref_state, state_floors, 0.0);
        try state2.expectF32Floors(ref_state, state_floors, 0.0);
        try out1.expectBf16Floors(ref_out, out_floors, test_operands.BF16_1ULP_REL);
        try out2.expectBf16Floors(ref_out, out_floors, test_operands.BF16_1ULP_REL);
        try case.finish();
    }

    // 3. dispatchCombine (tokens=4, routes=8, width=300 non-multiple of 256): parity vs qs.llm_ref.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_8220 });
        defer case.deinit();
        const d = try case.dims(.{ .T = 4, .R = 8, .W = 300 });
        const tokens: usize = @intCast(d.T);
        const routes: usize = @intCast(d.R);
        const width: usize = @intCast(d.W);

        const x = try case.input("x", .bfloat16, &.{ d.T, d.R, d.W }, .{ .layout = LS.fromContract(qs.ext.llm.combine_contract, .x, .metal) });
        const w = try case.input("w", .float32, &.{ d.T, d.R }, .{ .layout = LS.fromContract(qs.ext.llm.combine_contract, .weights, .metal) });
        const out = try case.output("out", .bfloat16, &.{ d.T, d.W }, .{ .layout = LS.fromContract(qs.ext.llm.combine_contract, .out, .metal) });

        const x_s = try x.logical(u16);
        const w_s = try w.logical(f32);
        const ref_out = try std.testing.allocator.alloc(u16, tokens * width);
        defer std.testing.allocator.free(ref_out);
        try qs.llm_ref.combine(x_s, w_s, ref_out, tokens, routes, width);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.dispatchCombine(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, out.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        try out.expectEqual(u16, ref_out);
        try case.finish();
    }
}

test "gpu: quickgroup-llm Slice 2 single-owner parity (fusedSwiglu, fusedGeglu, moeRouteTopK)" {
    const LS = test_operands.LayoutSpec;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // 1. fusedSwiglu & fusedGeglu (M=5, I=300 non-multiple of 256): parity vs qs.llm_ref + repeat determinism.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_8230 });
        defer case.deinit();
        const d = try case.dims(.{ .M = 5, .I = 300, .I2 = 600 });
        const M: usize = @intCast(d.M);
        const I: usize = @intCast(d.I);

        var rng = test_operands.Rng.init(0x5d9a_8231);
        const gu_host = try std.testing.allocator.alloc(u16, M * 2 * I);
        defer std.testing.allocator.free(gu_host);
        for (gu_host) |*v| v.* = qs.f32ToBf16(rng.nextUnitF32() * 4.0);
        // Pin extreme negative gate value to verify the `g < -80.0f` clamp path.
        gu_host[0] = qs.f32ToBf16(-90.0);

        const gate_up = try case.input("gate_up", .bfloat16, &.{ d.M, d.I2 }, .{
            .layout = LS.fromContract(qs.ext.llm.fused_gate_up_contract, .gate_up, .metal),
            .set = .{ .literal_u16 = gu_host },
        });
        const out_sw1 = try case.output("out_sw1", .bfloat16, &.{ d.M, d.I }, .{ .layout = LS.fromContract(qs.ext.llm.fused_gate_up_contract, .out, .metal) });
        const out_sw2 = try case.output("out_sw2", .bfloat16, &.{ d.M, d.I }, .{ .layout = LS.fromContract(qs.ext.llm.fused_gate_up_contract, .out, .metal) });
        const out_ge1 = try case.output("out_ge1", .bfloat16, &.{ d.M, d.I }, .{ .layout = LS.fromContract(qs.ext.llm.fused_gate_up_contract, .out, .metal) });
        const out_ge2 = try case.output("out_ge2", .bfloat16, &.{ d.M, d.I }, .{ .layout = LS.fromContract(qs.ext.llm.fused_gate_up_contract, .out, .metal) });

        const ref_sw = try std.testing.allocator.alloc(u16, M * I);
        defer std.testing.allocator.free(ref_sw);
        const ref_ge = try std.testing.allocator.alloc(u16, M * I);
        defer std.testing.allocator.free(ref_ge);
        try qs.llm_ref.gated(gu_host, ref_sw, M, I, .silu);
        try qs.llm_ref.gated(gu_host, ref_ge, M, I, .geglu);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.fusedSwiglu(ctx.dev, &ctx.pipelines, &enc, gate_up.tensor, out_sw1.tensor);
        try qs.ext.llm.fusedSwiglu(ctx.dev, &ctx.pipelines, &enc, gate_up.tensor, out_sw2.tensor);
        try qs.ext.llm.fusedGeglu(ctx.dev, &ctx.pipelines, &enc, gate_up.tensor, out_ge1.tensor);
        try qs.ext.llm.fusedGeglu(ctx.dev, &ctx.pipelines, &enc, gate_up.tensor, out_ge2.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(qs.f32ToBf16(0.0), (try out_sw1.logical(u16))[0]);
        try out_sw1.expectSameAs(u16, out_sw2);
        try out_ge1.expectSameAs(u16, out_ge2);

        const sw_floors = try std.testing.allocator.alloc(f32, M * I);
        defer std.testing.allocator.free(sw_floors);
        const ge_floors = try std.testing.allocator.alloc(f32, M * I);
        defer std.testing.allocator.free(ge_floors);
        for (0..M) |m| {
            for (0..I) |c| {
                const gv: f64 = qs.bf16ToF32(gu_host[m * 2 * I + c]);
                const uv: f64 = qs.bf16ToF32(gu_host[m * 2 * I + I + c]);
                sw_floors[m * I + c] = @floatCast(5.0 * test_operands.FP32_U * @abs(gv * uv));
                const gc = std.math.clamp(gv, -20.0, 20.0);
                const cval = std.math.clamp(0.7978845608 * (gc + 0.044715 * gc * gc * gc), -15.0, 15.0);
                ge_floors[m * I + c] = @floatCast(0.5 * @abs(gv * uv) * 8.0 * test_operands.FP32_U * (1.0 + @abs(cval)));
            }
        }
        try out_sw1.expectBf16Floors(ref_sw, sw_floors, test_operands.BF16_1ULP_REL);
        try out_sw2.expectBf16Floors(ref_sw, sw_floors, test_operands.BF16_1ULP_REL);
        try out_ge1.expectBf16Floors(ref_ge, ge_floors, test_operands.BF16_1ULP_REL);
        try out_ge2.expectBf16Floors(ref_ge, ge_floors, test_operands.BF16_1ULP_REL);
        try case.finish();
    }

    // 2. moeRouteTopK (softmax f32, sigmoid+bias f32, softmax bf16_out): exact IDs, weight parity, repeat determinism.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_8240 });
        defer case.deinit();
        const d = try case.dims(.{ .M = 4, .E = 128, .K = 8 });
        const M: usize = @intCast(d.M);
        const E: usize = @intCast(d.E);
        const K: usize = @intCast(d.K);

        var logits_h: [4 * 128]u16 = undefined;
        for (0..M) |m| {
            for (0..E) |e| {
                const v = @as(f32, @floatFromInt(@as(i32, @intCast((e * 37 + m * 13) % E)) - 64)) * 0.125;
                logits_h[m * E + e] = qs.f32ToBf16(v);
            }
        }
        // Row 0: cross-lane exact tie (lane 5 slot 0 vs lane 6 slot 2).
        logits_h[5] = qs.f32ToBf16(10.0);
        logits_h[70] = qs.f32ToBf16(10.0);
        // Row 1: same-lane exact tie (lane 3 slot 0 = id 3 vs lane 3 slot 1 = id 35).
        logits_h[1 * E + 3] = qs.f32ToBf16(10.0);
        logits_h[1 * E + 35] = qs.f32ToBf16(10.0);

        var bias_h: [128]f32 = undefined;
        for (&bias_h, 0..) |*b, e| b.* = @as(f32, @floatFromInt(@as(i32, @intCast(e % 11)) - 5)) * 0.05;

        const logits = try case.input("logits", .bfloat16, &.{ d.M, d.E }, .{
            .layout = LS.fromContract(qs.ext.llm.moe_route_topk_contract, .logits, .metal_f32),
            .set = .{ .literal_u16 = &logits_h },
        });
        const bias = try case.input("bias", .float32, &.{d.E}, .{
            .layout = LS.fromContract(qs.ext.llm.moe_route_topk_contract, .bias, .metal_f32),
            .set = .{ .literal_f32 = &bias_h },
        });
        const ids_f32_1 = try case.output("ids_f32_1", .int32, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ext.llm.moe_route_topk_contract, .out_ids, .metal_f32) });
        const w_f32_1 = try case.output("w_f32_1", .float32, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ext.llm.moe_route_topk_contract, .out_weights, .metal_f32) });
        const ids_sig_1 = try case.output("ids_sig_1", .int32, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ext.llm.moe_route_topk_contract, .out_ids, .metal_f32) });
        const w_sig_1 = try case.output("w_sig_1", .float32, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ext.llm.moe_route_topk_contract, .out_weights, .metal_f32) });
        const ids_bf16_1 = try case.output("ids_bf16_1", .int32, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ext.llm.moe_route_topk_contract, .out_ids, .metal_bf16) });
        const w_bf16_1 = try case.output("w_bf16_1", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ext.llm.moe_route_topk_contract, .out_weights, .metal_bf16) });

        const ids_f32_2 = try case.output("ids_f32_2", .int32, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ext.llm.moe_route_topk_contract, .out_ids, .metal_f32) });
        const w_f32_2 = try case.output("w_f32_2", .float32, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ext.llm.moe_route_topk_contract, .out_weights, .metal_f32) });
        const ids_sig_2 = try case.output("ids_sig_2", .int32, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ext.llm.moe_route_topk_contract, .out_ids, .metal_f32) });
        const w_sig_2 = try case.output("w_sig_2", .float32, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ext.llm.moe_route_topk_contract, .out_weights, .metal_f32) });
        const ids_bf16_2 = try case.output("ids_bf16_2", .int32, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ext.llm.moe_route_topk_contract, .out_ids, .metal_bf16) });
        const w_bf16_2 = try case.output("w_bf16_2", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ext.llm.moe_route_topk_contract, .out_weights, .metal_bf16) });

        const cfg_sm: qs.ext.llm.MoeRouteConfig = .{ .top_k = K, .use_sigmoid = false, .renorm = true, .route_scale = 1.0 };
        const cfg_sig: qs.ext.llm.MoeRouteConfig = .{ .top_k = K, .use_sigmoid = true, .renorm = true, .route_scale = 2.5 };
        const ref_cfg_sm: qs.llm_ref.MoeRouteConfig = .{ .top_k = K, .use_sigmoid = false, .renorm = true, .route_scale = 1.0 };
        const ref_cfg_sig: qs.llm_ref.MoeRouteConfig = .{ .top_k = K, .use_sigmoid = true, .renorm = true, .route_scale = 2.5 };

        var ref_ids_sm: [4 * 8]i32 = undefined;
        var ref_w_sm: [4 * 8]f32 = undefined;
        try qs.llm_ref.moeRouteTopK(&logits_h, null, &ref_ids_sm, &ref_w_sm, M, E, ref_cfg_sm);

        var ref_ids_sig: [4 * 8]i32 = undefined;
        var ref_w_sig: [4 * 8]f32 = undefined;
        try qs.llm_ref.moeRouteTopK(&logits_h, &bias_h, &ref_ids_sig, &ref_w_sig, M, E, ref_cfg_sig);

        var ref_ids_bf: [4 * 8]i32 = undefined;
        var ref_w_bf: [4 * 8]u16 = undefined;
        try qs.llm_ref.moeRouteTopKBf16Weights(&logits_h, null, &ref_ids_bf, &ref_w_bf, M, E, ref_cfg_sm);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, logits.tensor, null, ids_f32_1.tensor, w_f32_1.tensor, cfg_sm);
        try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, logits.tensor, bias.tensor, ids_sig_1.tensor, w_sig_1.tensor, cfg_sig);
        try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, logits.tensor, null, ids_bf16_1.tensor, w_bf16_1.tensor, cfg_sm);
        try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, logits.tensor, null, ids_f32_2.tensor, w_f32_2.tensor, cfg_sm);
        try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, logits.tensor, bias.tensor, ids_sig_2.tensor, w_sig_2.tensor, cfg_sig);
        try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, logits.tensor, null, ids_bf16_2.tensor, w_bf16_2.tensor, cfg_sm);
        enc.end();
        _ = try cb.commitAndWait();

        try w_f32_1.expectSameAs(f32, w_f32_2);
        try w_sig_1.expectSameAs(f32, w_sig_2);
        try w_bf16_1.expectSameAs(u16, w_bf16_2);

        const route_rel: f32 = @floatCast(2.0 * @as(f64, test_operands.fp32Gamma(E)) + 10.0 * test_operands.FP32_U);
        try ids_f32_1.expectEqual(i32, &ref_ids_sm);
        try ids_f32_2.expectEqual(i32, &ref_ids_sm);
        const ids1_s = try ids_f32_1.logical(i32);
        try std.testing.expectEqual(@as(i32, 5), ids1_s[0]);
        try std.testing.expectEqual(@as(i32, 70), ids1_s[1]);
        try std.testing.expectEqual(@as(i32, 3), ids1_s[1 * K + 0]);
        try std.testing.expectEqual(@as(i32, 35), ids1_s[1 * K + 1]);
        try w_f32_1.expectF32Rel(&ref_w_sm, route_rel);
        try w_f32_2.expectF32Rel(&ref_w_sm, route_rel);

        try ids_sig_1.expectEqual(i32, &ref_ids_sig);
        try ids_sig_2.expectEqual(i32, &ref_ids_sig);
        try w_sig_1.expectF32Rel(&ref_w_sig, route_rel);
        try w_sig_2.expectF32Rel(&ref_w_sig, route_rel);

        try ids_bf16_1.expectEqual(i32, &ref_ids_bf);
        try ids_bf16_2.expectEqual(i32, &ref_ids_bf);
        const ids_bf_s = try ids_bf16_1.logical(i32);
        try std.testing.expectEqual(@as(i32, 3), ids_bf_s[1 * K + 0]);
        try std.testing.expectEqual(@as(i32, 35), ids_bf_s[1 * K + 1]);
        try w_bf16_1.expectEqual(u16, &ref_w_bf);
        try w_bf16_2.expectEqual(u16, &ref_w_bf);
        try case.finish();
    }
}

test "gpu: quickgroup-llm Slice 3 single-owner parity (ropePagedKvAppend, ropePositions bf16/f32)" {
    const LS = test_operands.LayoutSpec;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // 1. ropePagedKvAppend (M=3, HQ=4, HKV=2, D=96, partial rope_dims=64, QK-norm, negative slot skip): parity + repeat determinism.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_8250 });
        defer case.deinit();
        const d = try case.dims(.{ .M = 3, .HQ = 4, .HKV = 2, .D = 96, .TS = 8 });
        const M: usize = @intCast(d.M);
        const HQ: usize = @intCast(d.HQ);
        const HKV: usize = @intCast(d.HKV);
        const D: usize = @intCast(d.D);
        const total_slots: usize = @intCast(d.TS);
        const row_stride = (HQ + 2 * HKV) * D;

        const qkv = try case.input("qkv", .bfloat16, &.{ d.M, @intCast(row_stride) }, .{ .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .qkv, .metal) });
        const qw = try case.input("qw", .bfloat16, &.{d.D}, .{ .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .q_norm_w, .metal) });
        const kw = try case.input("kw", .bfloat16, &.{d.D}, .{ .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .k_norm_w, .metal) });
        const pos_vals = [_]i32{ 0, 7, 15 };
        const slot_vals = [_]i32{ 1, -1, 5 };
        const positions = try case.indices("positions", &.{d.M}, .{
            .lo = 0,
            .hi = 20,
            .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .positions, .metal),
            .map = .{ .literal = &pos_vals },
        });
        const slots = try case.indices("slots", &.{d.M}, .{
            .lo = 0,
            .hi = d.TS,
            .negative = true,
            .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .slot_mapping, .metal),
            .map = .{ .literal = &slot_vals },
        });

        const q_out1 = try case.output("q_out1", .bfloat16, &.{ d.M, d.HQ, d.D }, .{ .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .q_out, .metal) });
        const q_out2 = try case.output("q_out2", .bfloat16, &.{ d.M, d.HQ, d.D }, .{ .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .q_out, .metal) });
        const k_cache1 = try case.inout("k_cache1", .bfloat16, &.{ d.TS, d.HKV, d.D }, .{ .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .k_cache, .metal) });
        const k_init = try std.testing.allocator.dupe(u16, try k_cache1.logical(u16));
        defer std.testing.allocator.free(k_init);
        const k_cache2 = try case.inout("k_cache2", .bfloat16, &.{ d.TS, d.HKV, d.D }, .{
            .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .k_cache, .metal),
            .set = .{ .literal_u16 = k_init },
        });
        const v_cache1 = try case.inout("v_cache1", .bfloat16, &.{ d.TS, d.HKV, d.D }, .{ .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .v_cache, .metal) });
        const v_init = try std.testing.allocator.dupe(u16, try v_cache1.logical(u16));
        defer std.testing.allocator.free(v_init);
        const v_cache2 = try case.inout("v_cache2", .bfloat16, &.{ d.TS, d.HKV, d.D }, .{
            .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .v_cache, .metal),
            .set = .{ .literal_u16 = v_init },
        });

        const ref_q = try std.testing.allocator.alloc(u16, M * HQ * D);
        defer std.testing.allocator.free(ref_q);
        const ref_k = try std.testing.allocator.dupe(u16, k_init);
        defer std.testing.allocator.free(ref_k);
        const ref_v = try std.testing.allocator.dupe(u16, v_init);
        defer std.testing.allocator.free(ref_v);

        const qkv_s = try qkv.logical(u16);
        const qw_s = try qw.logical(u16);
        const kw_s = try kw.logical(u16);
        try qs.llm_ref.ropePagedKvAppend(
            qkv_s,
            qw_s,
            kw_s,
            &pos_vals,
            &slot_vals,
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
        try qs.ext.llm.ropePagedKvAppendForTest(ctx.dev, &ctx.pipelines, &enc, qkv.tensor, qw.tensor, kw.tensor, positions.tensor, slots.tensor, q_out1.tensor, k_cache1.tensor, v_cache1.tensor, cfg_rk);
        try qs.ext.llm.ropePagedKvAppendForTest(ctx.dev, &ctx.pipelines, &enc, qkv.tensor, qw.tensor, kw.tensor, positions.tensor, slots.tensor, q_out2.tensor, k_cache2.tensor, v_cache2.tensor, cfg_rk);
        enc.end();
        _ = try cb.commitAndWait();

        const q_floors = try std.testing.allocator.alloc(f32, M * HQ * D);
        defer std.testing.allocator.free(q_floors);
        const k_floors = try std.testing.allocator.alloc(f32, total_slots * HKV * D);
        defer std.testing.allocator.free(k_floors);
        @memset(k_floors, 0.0);
        const log_theta: f64 = @log(@as(f64, 10000.0));
        for (0..M) |mi| {
            const row = qkv_s[mi * row_stride ..][0..row_stride];
            const pos_f: f64 = @floatFromInt(pos_vals[mi]);
            for (0..HQ) |hi| {
                const src = row[hi * D ..][0..D];
                for (0..D) |dd| {
                    q_floors[(mi * HQ + hi) * D + dd] = ropePagedFloor(src, qw_s, dd, 64, false, pos_f, log_theta, 1e-6);
                }
            }
            const slot = slot_vals[mi];
            if (slot >= 0 and slot < total_slots) {
                for (0..HKV) |hi| {
                    const src = row[(HQ + hi) * D ..][0..D];
                    for (0..D) |dd| {
                        k_floors[(@as(usize, @intCast(slot)) * HKV + hi) * D + dd] = ropePagedFloor(src, kw_s, dd, 64, false, pos_f, log_theta, 1e-6);
                    }
                }
            }
        }

        try q_out1.expectSameAs(u16, q_out2);
        try k_cache1.expectSameAs(u16, k_cache2);
        try v_cache1.expectSameAs(u16, v_cache2);
        try v_cache1.expectEqual(u16, ref_v);
        try v_cache2.expectEqual(u16, ref_v);
        try q_out1.expectBf16Floors(ref_q, q_floors, test_operands.BF16_2ULP_REL);
        try q_out2.expectBf16Floors(ref_q, q_floors, test_operands.BF16_2ULP_REL);
        try k_cache1.expectBf16Floors(ref_k, k_floors, test_operands.BF16_2ULP_REL);
        try k_cache2.expectBf16Floors(ref_k, k_floors, test_operands.BF16_2ULP_REL);
        try q_out1.expectNear(u16, ref_q, 3e-2, 0.0);
        try q_out2.expectNear(u16, ref_q, 3e-2, 0.0);
        try k_cache1.expectNear(u16, ref_k, 3e-2, 0.0);
        try k_cache2.expectNear(u16, ref_k, 3e-2, 0.0);
        try case.finish();
    }

    // 7b. ropePagedKvAppend at prefill batch scale (M=64, HQ=32, HKV=8, D=128, rope_dims=128): parity + repeat determinism.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_8260 });
        defer case.deinit();
        const d = try case.dims(.{ .M = 64, .HQ = 32, .HKV = 8, .D = 128, .TS = 72 });
        const M: usize = @intCast(d.M);
        const HQ: usize = @intCast(d.HQ);
        const HKV: usize = @intCast(d.HKV);
        const D: usize = @intCast(d.D);
        const total_slots: usize = @intCast(d.TS);
        const row_stride = (HQ + 2 * HKV) * D;

        const qkv = try case.input("qkv", .bfloat16, &.{ d.M, @intCast(row_stride) }, .{ .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .qkv, .metal) });
        const qw = try case.input("qw", .bfloat16, &.{d.D}, .{ .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .q_norm_w, .metal) });
        const kw = try case.input("kw", .bfloat16, &.{d.D}, .{ .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .k_norm_w, .metal) });
        var pos_vals: [64]i32 = undefined;
        var slot_vals: [64]i32 = undefined;
        for (&pos_vals, 0..) |*p, i| p.* = @intCast(i * 5 + 3);
        for (&slot_vals, 0..) |*s, i| s.* = @intCast(i + 2);
        const positions = try case.indices("positions", &.{d.M}, .{
            .lo = 0,
            .hi = 400,
            .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .positions, .metal),
            .map = .{ .literal = &pos_vals },
        });
        const slots = try case.indices("slots", &.{d.M}, .{
            .lo = 0,
            .hi = d.TS,
            .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .slot_mapping, .metal),
            .map = .{ .literal = &slot_vals },
        });
        const q_out1 = try case.output("q_out1", .bfloat16, &.{ d.M, d.HQ, d.D }, .{ .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .q_out, .metal) });
        const q_out2 = try case.output("q_out2", .bfloat16, &.{ d.M, d.HQ, d.D }, .{ .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .q_out, .metal) });
        const k_cache1 = try case.inout("k_cache1", .bfloat16, &.{ d.TS, d.HKV, d.D }, .{ .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .k_cache, .metal) });
        const k_init = try std.testing.allocator.dupe(u16, try k_cache1.logical(u16));
        defer std.testing.allocator.free(k_init);
        const k_cache2 = try case.inout("k_cache2", .bfloat16, &.{ d.TS, d.HKV, d.D }, .{
            .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .k_cache, .metal),
            .set = .{ .literal_u16 = k_init },
        });
        const v_cache1 = try case.inout("v_cache1", .bfloat16, &.{ d.TS, d.HKV, d.D }, .{ .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .v_cache, .metal) });
        const v_init = try std.testing.allocator.dupe(u16, try v_cache1.logical(u16));
        defer std.testing.allocator.free(v_init);
        const v_cache2 = try case.inout("v_cache2", .bfloat16, &.{ d.TS, d.HKV, d.D }, .{
            .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .v_cache, .metal),
            .set = .{ .literal_u16 = v_init },
        });

        const ref_q = try std.testing.allocator.alloc(u16, M * HQ * D);
        defer std.testing.allocator.free(ref_q);
        const ref_k = try std.testing.allocator.dupe(u16, k_init);
        defer std.testing.allocator.free(ref_k);
        const ref_v = try std.testing.allocator.dupe(u16, v_init);
        defer std.testing.allocator.free(ref_v);

        const qkv_s = try qkv.logical(u16);
        const qw_s = try qw.logical(u16);
        const kw_s = try kw.logical(u16);
        try qs.llm_ref.ropePagedKvAppend(
            qkv_s,
            qw_s,
            kw_s,
            &pos_vals,
            &slot_vals,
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
        try qs.ext.llm.ropePagedKvAppendForTest(ctx.dev, &ctx.pipelines, &enc, qkv.tensor, qw.tensor, kw.tensor, positions.tensor, slots.tensor, q_out1.tensor, k_cache1.tensor, v_cache1.tensor, cfg_rk);
        try qs.ext.llm.ropePagedKvAppendForTest(ctx.dev, &ctx.pipelines, &enc, qkv.tensor, qw.tensor, kw.tensor, positions.tensor, slots.tensor, q_out2.tensor, k_cache2.tensor, v_cache2.tensor, cfg_rk);
        enc.end();
        _ = try cb.commitAndWait();

        const q_floors = try std.testing.allocator.alloc(f32, M * HQ * D);
        defer std.testing.allocator.free(q_floors);
        const k_floors = try std.testing.allocator.alloc(f32, total_slots * HKV * D);
        defer std.testing.allocator.free(k_floors);
        @memset(k_floors, 0.0);
        const log_theta: f64 = @log(@as(f64, 10000.0));
        for (0..M) |mi| {
            const row = qkv_s[mi * row_stride ..][0..row_stride];
            const pos_f: f64 = @floatFromInt(pos_vals[mi]);
            for (0..HQ) |hi| {
                const src = row[hi * D ..][0..D];
                for (0..D) |dd| {
                    q_floors[(mi * HQ + hi) * D + dd] = ropePagedFloor(src, qw_s, dd, D, false, pos_f, log_theta, 1e-6);
                }
            }
            const slot = slot_vals[mi];
            if (slot >= 0 and slot < total_slots) {
                for (0..HKV) |hi| {
                    const src = row[(HQ + hi) * D ..][0..D];
                    for (0..D) |dd| {
                        k_floors[(@as(usize, @intCast(slot)) * HKV + hi) * D + dd] = ropePagedFloor(src, kw_s, dd, D, false, pos_f, log_theta, 1e-6);
                    }
                }
            }
        }

        try q_out1.expectSameAs(u16, q_out2);
        try k_cache1.expectSameAs(u16, k_cache2);
        try v_cache1.expectSameAs(u16, v_cache2);
        try v_cache1.expectEqual(u16, ref_v);
        try v_cache2.expectEqual(u16, ref_v);
        try q_out1.expectBf16Floors(ref_q, q_floors, test_operands.BF16_2ULP_REL);
        try q_out2.expectBf16Floors(ref_q, q_floors, test_operands.BF16_2ULP_REL);
        try k_cache1.expectBf16Floors(ref_k, k_floors, test_operands.BF16_2ULP_REL);
        try k_cache2.expectBf16Floors(ref_k, k_floors, test_operands.BF16_2ULP_REL);
        try q_out1.expectNear(u16, ref_q, 3e-2, 0.0);
        try q_out2.expectNear(u16, ref_q, 3e-2, 0.0);
        try k_cache1.expectNear(u16, ref_k, 3e-2, 0.0);
        try k_cache2.expectNear(u16, ref_k, 3e-2, 0.0);
        try case.finish();
    }

    // 8. ropePositions (bf16 & f32, padded `.inner_unit` x strides, bhsd + bshd, non-multiple D=160/dims=64): parity + repeat determinism.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_2a01 });
        defer case.deinit();

        const d = try case.dims(.{ .B = 2, .H = 3, .S = 7, .D = 160 });
        const B: usize = @intCast(d.B);
        const H: usize = @intCast(d.H);
        const S: usize = @intCast(d.S);
        const D: usize = @intCast(d.D);
        const x_bf = try case.input("x_bf", .bfloat16, &.{ d.B, d.H, d.S, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ext.llm.rope_positions_contract, .x, .metal_bf16),
        });
        const o_bf1 = try case.output("o_bf1", .bfloat16, &.{ d.B, d.H, d.S, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ext.llm.rope_positions_contract, .out, .metal_bf16),
        });
        const o_bf2 = try case.output("o_bf2", .bfloat16, &.{ d.B, d.H, d.S, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ext.llm.rope_positions_contract, .out, .metal_bf16),
        });
        const x_f32 = try case.input("x_f32", .float32, &.{ d.B, d.S, d.H, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ext.llm.rope_positions_contract, .x, .metal_f32),
        });
        const o_f32_1 = try case.output("o_f32_1", .float32, &.{ d.B, d.S, d.H, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ext.llm.rope_positions_contract, .out, .metal_f32),
        });
        const o_f32_2 = try case.output("o_f32_2", .float32, &.{ d.B, d.S, d.H, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ext.llm.rope_positions_contract, .out, .metal_f32),
        });
        const pos = try case.indices("pos", &.{ d.B, d.S }, .{
            .lo = 0,
            .hi = 43,
            .layout = test_operands.LayoutSpec.fromContract(qs.ext.llm.rope_positions_contract, .positions, .metal_bf16),
        });

        const xb = try x_bf.logical(u16);
        const xf = try x_f32.logical(f32);
        const pv = try pos.logical(i32);
        const ref_bf = try std.testing.allocator.alloc(u16, B * H * S * D);
        defer std.testing.allocator.free(ref_bf);
        const ref_f32 = try std.testing.allocator.alloc(f32, B * H * S * D);
        defer std.testing.allocator.free(ref_f32);
        const bf_floors = try std.testing.allocator.alloc(f32, B * H * S * D);
        defer std.testing.allocator.free(bf_floors);
        const f32_floors = try std.testing.allocator.alloc(f32, B * H * S * D);
        defer std.testing.allocator.free(f32_floors);

        for ([_]bool{ true, false }) |traditional| {
            const cfg_bf: qs.ext.llm.RopePositionsConfig = .{
                .dims = 64,
                .traditional = traditional,
                .base = 10000.0,
                .scale = 0.5,
                .layout = .bhsd,
            };
            const cfg_f32: qs.ext.llm.RopePositionsConfig = .{
                .dims = 64,
                .traditional = traditional,
                .base = 10000.0,
                .scale = 0.5,
                .layout = .bshd,
            };

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ext.llm.ropePositions(ctx.dev, &ctx.pipelines, &enc, x_bf.tensor, pos.tensor, o_bf1.tensor, cfg_bf);
            try qs.ext.llm.ropePositions(ctx.dev, &ctx.pipelines, &enc, x_bf.tensor, pos.tensor, o_bf2.tensor, cfg_bf);
            try qs.ext.llm.ropePositions(ctx.dev, &ctx.pipelines, &enc, x_f32.tensor, pos.tensor, o_f32_1.tensor, cfg_f32);
            try qs.ext.llm.ropePositions(ctx.dev, &ctx.pipelines, &enc, x_f32.tensor, pos.tensor, o_f32_2.tensor, cfg_f32);
            enc.end();
            _ = try cb.commitAndWait();

            try o_bf1.expectSameAs(u16, o_bf2);
            try o_f32_1.expectSameAs(f32, o_f32_2);

            for (0..B) |b| {
                for (0..H) |h| {
                    for (0..S) |s| {
                        const p_scaled: f64 = @as(f64, @floatFromInt(pv[b * S + s])) * @as(f64, cfg_bf.scale);
                        const off_bhsd = ((b * H + h) * S + s) * D;
                        const off_bshd = ((b * S + s) * H + h) * D;
                        for (0..32) |i| {
                            const freq = std.math.pow(f64, @as(f64, cfg_bf.base), -2.0 * @as(f64, @floatFromInt(i)) / 64.0);
                            const ang = p_scaled * freq;
                            const c = @cos(ang);
                            const sn = @sin(ang);
                            const d0: usize = if (traditional) 2 * i else i;
                            const d1: usize = if (traditional) 2 * i + 1 else i + 32;

                            const bx0: f64 = qs.bf16ToF32(xb[off_bhsd + d0]);
                            const bx1: f64 = qs.bf16ToF32(xb[off_bhsd + d1]);
                            ref_bf[off_bhsd + d0] = qs.f32ToBf16(@floatCast(bx0 * c - bx1 * sn));
                            ref_bf[off_bhsd + d1] = qs.f32ToBf16(@floatCast(bx0 * sn + bx1 * c));
                            const bfl = test_operands.ropePairFloor(bx0, bx1, @abs(ang));
                            bf_floors[off_bhsd + d0] = bfl;
                            bf_floors[off_bhsd + d1] = bfl;

                            const fx0: f64 = xf[off_bshd + d0];
                            const fx1: f64 = xf[off_bshd + d1];
                            ref_f32[off_bshd + d0] = @floatCast(fx0 * c - fx1 * sn);
                            ref_f32[off_bshd + d1] = @floatCast(fx0 * sn + fx1 * c);
                            const ffl = test_operands.ropePairFloor(fx0, fx1, @abs(ang));
                            f32_floors[off_bshd + d0] = ffl;
                            f32_floors[off_bshd + d1] = ffl;
                        }
                        for (64..D) |dd| {
                            ref_bf[off_bhsd + dd] = xb[off_bhsd + dd];
                            ref_f32[off_bshd + dd] = xf[off_bshd + dd];
                            bf_floors[off_bhsd + dd] = 0.0;
                            f32_floors[off_bshd + dd] = 0.0;
                        }
                    }
                }
            }
            try o_bf1.expectBf16Floors(ref_bf, bf_floors, test_operands.BF16_2ULP_REL);
            try o_bf2.expectBf16Floors(ref_bf, bf_floors, test_operands.BF16_2ULP_REL);
            try o_f32_1.expectF32Floors(ref_f32, f32_floors, 0.0);
            try o_f32_2.expectF32Floors(ref_f32, f32_floors, 0.0);
        }
        try case.finish();
    }
}

test "gpu: quickgroup-llm Slice 4 single-owner parity (rmsNormResidual, pagedGqaAttention, denseGqaAttention)" {
    const LS = test_operands.LayoutSpec;
    var ctx = qs.Context.init(std.testing.allocator) catch |err| {
        return handleMissingDevice(err);
    };
    defer ctx.deinit();

    // 9. rmsNormResidual covering all 3 paths: vec8 H<=2048 (weighted + in-place), vec8 H>2048 (weighted + unweighted),
    //    and scalar H%8!=0 (weighted + unweighted), compared against `qs.llm_ref.rmsNormResidual`.
    inline for (.{
        .{ .M = 4, .H = 1024, .has_w = true, .in_place = false, .seed = 0x5d9a_8270 },
        .{ .M = 4, .H = 1024, .has_w = true, .in_place = true, .seed = 0x5d9a_8272 },
        .{ .M = 2, .H = 2560, .has_w = true, .in_place = false, .seed = 0x5d9a_8274 },
        .{ .M = 2, .H = 2560, .has_w = false, .in_place = false, .seed = 0x5d9a_8276 },
        .{ .M = 3, .H = 300, .has_w = true, .in_place = false, .seed = 0x5d9a_8278 },
        .{ .M = 3, .H = 300, .has_w = false, .in_place = false, .seed = 0x5d9a_827a },
    }) |cfg| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = cfg.seed });
        defer case.deinit();
        const d = try case.dims(.{ .M = cfg.M, .H = cfg.H });
        const M: usize = @intCast(d.M);
        const H: usize = @intCast(d.H);
        const eps: f32 = 1e-5;

        const x1 = if (cfg.in_place)
            try case.inout("x1", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .x, .metal) })
        else
            try case.input("x1", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .x, .metal) });
        const x_orig = try std.testing.allocator.dupe(u16, try x1.logical(u16));
        defer std.testing.allocator.free(x_orig);
        const x2 = if (cfg.in_place)
            try case.inout("x2", .bfloat16, &.{ d.M, d.H }, .{
                .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .x, .metal),
                .set = .{ .literal_u16 = x_orig },
            })
        else
            x1;

        const residual = try case.input("residual", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .residual, .metal) });
        const weight_op: ?*test_operands.Operand = if (cfg.has_w)
            try case.input("weight", .bfloat16, &.{d.H}, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .weight, .metal) })
        else
            null;
        const x_out1 = if (cfg.in_place)
            x1
        else
            try case.output("x_out1", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .x_out, .metal) });
        const x_out2 = if (cfg.in_place)
            x2
        else
            try case.output("x_out2", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .x_out, .metal) });
        const normed1 = try case.output("normed1", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .normed, .metal) });
        const normed2 = try case.output("normed2", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .normed, .metal) });

        const ref_xout = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_xout);
        const ref_normed = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_normed);
        try qs.llm_ref.rmsNormResidual(
            x_orig,
            try residual.logical(u16),
            if (weight_op) |w_op| try w_op.logical(u16) else null,
            ref_xout,
            ref_normed,
            M,
            H,
            eps,
        );

        const weight_t: ?qs.Tensor = if (weight_op) |w_op| w_op.tensor else null;
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x1.tensor, residual.tensor, weight_t, x_out1.tensor, normed1.tensor, eps);
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x2.tensor, residual.tensor, weight_t, x_out2.tensor, normed2.tensor, eps);
        enc.end();
        _ = try cb.commitAndWait();

        try normed1.expectSameAs(u16, normed2);
        try x_out1.expectEqual(u16, ref_xout);
        try x_out2.expectEqual(u16, ref_xout);
        try normed1.expectBf16Rel(ref_normed, test_operands.BF16_2ULP_REL);
        try normed2.expectBf16Rel(ref_normed, test_operands.BF16_2ULP_REL);
        try case.finish();
    }

    // 10. pagedGqaAttention (B=2, SQ=3, HQ=4, HKV=2, D=64, causal + sliding window + active softcap + seq_len=0): parity + repeat determinism.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_8280 });
        defer case.deinit();
        const d = try case.dimsAllow(
            .{ .B = 2, .SQ = 3, .HQ = 4, .HKV = 2, .D = 64, .PS = 4, .NP = 6, .MP = 4 },
            .{ .equal = &.{ .{ .B, .HKV }, .{ .HQ, .PS }, .{ .HQ, .MP }, .{ .PS, .MP } } },
        );
        const B: usize = @intCast(d.B);
        const SQ: usize = @intCast(d.SQ);
        const HQ: usize = @intCast(d.HQ);
        const HKV: usize = @intCast(d.HKV);
        const D: usize = @intCast(d.D);
        const page_size: usize = @intCast(d.PS);
        const num_pages: usize = @intCast(d.NP);
        const max_pages: usize = @intCast(d.MP);

        const q = try case.input("q", .bfloat16, &.{ d.B, d.SQ, d.HQ, d.D }, .{ .layout = LS.fromContract(qs.ext.llm.paged_gqa_attn_contract, .q, .metal) });
        const kc = try case.input("kc", .bfloat16, &.{ d.NP, d.PS, d.HKV, d.D }, .{ .layout = LS.fromContract(qs.ext.llm.paged_gqa_attn_contract, .k_cache, .metal) });
        const vc = try case.input("vc", .bfloat16, &.{ d.NP, d.PS, d.HKV, d.D }, .{ .layout = LS.fromContract(qs.ext.llm.paged_gqa_attn_contract, .v_cache, .metal) });
        const bt_vals = [_]i32{ 3, 1, 5, 0, 2, 4, -1, -1 };
        const sl_vals = [_]i32{ 10, 0 };
        const bt = try case.indices("bt", &.{ d.B, d.MP }, .{
            .lo = 0,
            .hi = d.NP,
            .negative = true,
            .layout = LS.fromContract(qs.ext.llm.paged_gqa_attn_contract, .block_tables, .metal),
            .map = .{ .literal = &bt_vals },
        });
        const sl = try case.indices("sl", &.{d.B}, .{
            .lo = 0,
            .hi = 16,
            .layout = LS.fromContract(qs.ext.llm.paged_gqa_attn_contract, .seq_lens, .metal),
            .map = .{ .literal = &sl_vals },
        });
        const out1 = try case.output("out1", .bfloat16, &.{ d.B, d.SQ, d.HQ, d.D }, .{ .layout = LS.fromContract(qs.ext.llm.paged_gqa_attn_contract, .out, .metal) });
        const out2 = try case.output("out2", .bfloat16, &.{ d.B, d.SQ, d.HQ, d.D }, .{ .layout = LS.fromContract(qs.ext.llm.paged_gqa_attn_contract, .out, .metal) });

        const ref_out = try std.testing.allocator.alloc(u16, B * SQ * HQ * D);
        defer std.testing.allocator.free(ref_out);
        try qs.llm_ref.pagedGqaAttention(
            try q.logical(u16),
            try kc.logical(u16),
            try vc.logical(u16),
            &bt_vals,
            &sl_vals,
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
        try qs.ext.llm.pagedGqaAttentionForTest(ctx.dev, &ctx.pipelines, &enc, q.tensor, kc.tensor, vc.tensor, bt.tensor, sl.tensor, out1.tensor, cfg_pa);
        try qs.ext.llm.pagedGqaAttentionForTest(ctx.dev, &ctx.pipelines, &enc, q.tensor, kc.tensor, vc.tensor, bt.tensor, sl.tensor, out2.tensor, cfg_pa);
        enc.end();
        _ = try cb.commitAndWait();

        try out1.expectSameAs(u16, out2);
        try out1.expectNear(u16, ref_out, 3e-2, 0.0);
        try out2.expectNear(u16, ref_out, 3e-2, 0.0);
        // Batch 1 (seq_len == 0) must be exact 0.0.
        for ((try out1.logical(u16))[SQ * HQ * D ..]) |g| try std.testing.expectEqual(qs.f32ToBf16(0.0), g);
        try case.finish();
    }

    // 11. denseGqaAttention (B=2, HQ=6, HKV=3, SQ=4, SK=9, D=64, padded `.inner_unit` K/V (`k_ss > D`),
    //     causal_offset=4, sliding window=4, active softcap=1.5): parity + repeat determinism.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_2b01 });
        defer case.deinit();

        const d = try case.dims(.{ .B = 2, .HQ = 6, .HKV = 3, .SQ = 4, .SK = 9, .D = 64 });
        const B: usize = @intCast(d.B);
        const HQ: usize = @intCast(d.HQ);
        const HKV: usize = @intCast(d.HKV);
        const SQ: usize = @intCast(d.SQ);
        const SK: usize = @intCast(d.SK);
        const D: usize = @intCast(d.D);

        const q = try case.input("da_q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ext.llm.dense_gqa_attn_contract, .q, .metal),
        });
        const k = try case.input("da_k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ext.llm.dense_gqa_attn_contract, .k, .metal),
        });
        const v = try case.input("da_v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ext.llm.dense_gqa_attn_contract, .v, .metal),
        });
        const out1 = try case.output("da_out1", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ext.llm.dense_gqa_attn_contract, .out, .metal),
        });
        const out2 = try case.output("da_out2", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ext.llm.dense_gqa_attn_contract, .out, .metal),
        });

        const q_l = try q.logical(u16);
        const k_l = try k.logical(u16);
        const v_l = try v.logical(u16);
        const ref_out = try std.testing.allocator.alloc(u16, B * HQ * SQ * D);
        defer std.testing.allocator.free(ref_out);
        try qs.llm_ref.attention(
            q_l,
            k_l,
            v_l,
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
        try qs.ext.llm.denseGqaAttention(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, out1.tensor, cfg_da);
        try qs.ext.llm.denseGqaAttention(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, out2.tensor, cfg_da);
        enc.end();
        _ = try cb.commitAndWait();

        const da_floors = try std.testing.allocator.alloc(f32, B * HQ * SQ * D);
        defer std.testing.allocator.free(da_floors);
        for (0..B) |bi| for (0..HQ) |hi| for (0..SQ) |si| for (0..D) |di| {
            da_floors[((bi * HQ + hi) * SQ + si) * D + di] = test_operands.denseAttentionFloorWithSoftcap(
                q_l,
                k_l,
                v_l,
                HQ,
                HKV,
                SQ,
                SK,
                D,
                0.5,
                true,
                4,
                4,
                1.5,
                bi,
                hi,
                si,
                di,
                false,
            );
        };
        try out1.expectSameAs(u16, out2);
        try out1.expectBf16Floors(ref_out, da_floors, test_operands.BF16_1ULP_REL);
        try out2.expectBf16Floors(ref_out, da_floors, test_operands.BF16_1ULP_REL);
        try case.finish();
    }

    // 12. rmsNormResidual misaligned input branch (`vec8 == true`, `inputs_aligned16 == false`):
    //     offset x/residual by 2 bytes so `(xr & 15) != 0` while outputs/w stay 16-byte aligned;
    //     must be 0-ULP bit-identical to aligned rmsNormResidual.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_8290 });
        defer case.deinit();
        const d = try case.dims(.{ .M = 3, .H = 64 });
        const M: usize = @intCast(d.M);
        const H: usize = @intCast(d.H);

        const x_al = try case.input("x_al", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .x, .metal) });
        const r_al = try case.input("r_al", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .residual, .metal) });
        const w = try case.input("w", .bfloat16, &.{d.H}, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .weight, .metal) });
        const xout_al = try case.output("xout_al", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .x_out, .metal) });
        const norm_al = try case.output("norm_al", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .normed, .metal) });
        const xout_mis = try case.output("xout_mis", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .x_out, .metal) });
        const norm_mis = try case.output("norm_mis", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .normed, .metal) });

        const x_al_s = try x_al.logical(u16);
        const r_al_s = try r_al.logical(u16);
        const bx_vals = try std.testing.allocator.alloc(u16, M * H + 8);
        defer std.testing.allocator.free(bx_vals);
        const br_vals = try std.testing.allocator.alloc(u16, M * H + 8);
        defer std.testing.allocator.free(br_vals);
        @memset(bx_vals, 0);
        @memset(br_vals, 0);
        @memcpy(bx_vals[1 .. 1 + M * H], x_al_s);
        @memcpy(br_vals[1 .. 1 + M * H], r_al_s);

        const x_pad = try case.input("x_pad", .bfloat16, &.{@intCast(M * H + 8)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = bx_vals } });
        const r_pad = try case.input("r_pad", .bfloat16, &.{@intCast(M * H + 8)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = br_vals } });
        const x_mis = offsetContiguousView(x_pad.tensor, 2, &.{ d.M, d.H });
        const r_mis = offsetContiguousView(r_pad.tensor, 2, &.{ d.M, d.H });

        const ref_xout = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_xout);
        const ref_norm = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_norm);
        try qs.llm_ref.rmsNormResidual(x_al_s, r_al_s, try w.logical(u16), ref_xout, ref_norm, M, H, 1e-6);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x_al.tensor, r_al.tensor, w.tensor, xout_al.tensor, norm_al.tensor, 1e-6);
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x_mis, r_mis, w.tensor, xout_mis.tensor, norm_mis.tensor, 1e-6);
        enc.end();
        _ = try cb.commitAndWait();

        try xout_al.expectSameAs(u16, xout_mis);
        try norm_al.expectSameAs(u16, norm_mis);
        try xout_al.expectEqual(u16, ref_xout);
        try xout_mis.expectEqual(u16, ref_xout);
        try norm_al.expectBf16Rel(ref_norm, test_operands.BF16_2ULP_REL);
        try norm_mis.expectBf16Rel(ref_norm, test_operands.BF16_2ULP_REL);
        try case.finish();
    }

    // 13. pagedGqaAttention at served head dim D=128 with multi-batch distinct block_tables + OOB page_idx guard.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_82a0 });
        defer case.deinit();
        const d = try case.dimsAllow(
            .{ .B = 3, .SQ = 2, .HQ = 4, .HKV = 2, .D = 128, .PS = 4, .NP = 5, .MP = 3 },
            .{ .equal = &.{ .{ .B, .MP }, .{ .SQ, .HKV }, .{ .HQ, .PS } } },
        );
        const B: usize = @intCast(d.B);
        const SQ: usize = @intCast(d.SQ);
        const HQ: usize = @intCast(d.HQ);
        const HKV: usize = @intCast(d.HKV);
        const D: usize = @intCast(d.D);
        const page_size: usize = @intCast(d.PS);
        const num_pages: usize = @intCast(d.NP);
        const max_pages: usize = @intCast(d.MP);

        var rng = test_operands.Rng.init(0x5d9a_82a1);
        // Give each physical page a distinct V offset so reading another batch's block table is immediately caught.
        const page_elems = page_size * HKV * D;
        const vc_h = try std.testing.allocator.alloc(u16, num_pages * page_elems);
        defer std.testing.allocator.free(vc_h);
        for (0..num_pages) |pg| {
            const bias: f32 = (@as(f32, @floatFromInt(pg)) - 2.0) * 1.5;
            for (0..page_elems) |k| {
                vc_h[pg * page_elems + k] = qs.f32ToBf16(bias + rng.nextUnitF32() * 0.3);
            }
        }

        const q = try case.input("q", .bfloat16, &.{ d.B, d.SQ, d.HQ, d.D }, .{ .layout = LS.fromContract(qs.ext.llm.paged_gqa_attn_contract, .q, .metal) });
        const kc = try case.input("kc", .bfloat16, &.{ d.NP, d.PS, d.HKV, d.D }, .{ .layout = LS.fromContract(qs.ext.llm.paged_gqa_attn_contract, .k_cache, .metal) });
        const vc = try case.input("vc", .bfloat16, &.{ d.NP, d.PS, d.HKV, d.D }, .{
            .layout = LS.fromContract(qs.ext.llm.paged_gqa_attn_contract, .v_cache, .metal),
            .set = .{ .literal_u16 = vc_h },
        });
        // Batch 0: valid non-monotonic pages {4, 1, 3} with seq_len=10 (spans 3 pages).
        // Batch 1: valid distinct pages {0, 2, 1} with seq_len=7 (spans 2 pages) -> pins block_tables batch axis.
        // Batch 2: invalid/OOB mid-sequence page entry {2, -1, 99} with seq_len=9 -> kernel must skip OOB pages safely.
        const bt_vals = [_]i32{ 4, 1, 3, 0, 2, 1, 2, -1, 99 };
        const sl_vals = [_]i32{ 10, 7, 9 };
        const bt = try case.indices("bt", &.{ d.B, d.MP }, .{
            .lo = -1,
            .hi = 100,
            .layout = LS.fromContract(qs.ext.llm.paged_gqa_attn_contract, .block_tables, .metal),
            .map = .{ .literal = &bt_vals },
        });
        const sl = try case.indices("sl", &.{d.B}, .{
            .lo = 1,
            .hi = 16,
            .layout = LS.fromContract(qs.ext.llm.paged_gqa_attn_contract, .seq_lens, .metal),
            .map = .{ .literal = &sl_vals },
        });
        const out = try case.output("out", .bfloat16, &.{ d.B, d.SQ, d.HQ, d.D }, .{ .layout = LS.fromContract(qs.ext.llm.paged_gqa_attn_contract, .out, .metal) });

        const ref_out = try std.testing.allocator.alloc(u16, B * SQ * HQ * D);
        defer std.testing.allocator.free(ref_out);
        try qs.llm_ref.pagedGqaAttention(
            try q.logical(u16),
            try kc.logical(u16),
            vc_h,
            &bt_vals,
            &sl_vals,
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
        try qs.ext.llm.pagedGqaAttentionForTest(ctx.dev, &ctx.pipelines, &enc, q.tensor, kc.tensor, vc.tensor, bt.tensor, sl.tensor, out.tensor, cfg_pa);
        enc.end();
        _ = try cb.commitAndWait();

        try out.expectNear(u16, ref_out, 3e-2, 0.0);
        // Batch 2 (with mid-sequence invalid pages) must produce finite outputs without faulting.
        const b01_elems = 2 * SQ * HQ * D;
        for ((try out.logical(u16))[b01_elems..]) |g| {
            try std.testing.expect(std.math.isFinite(qs.bf16ToF32(g)));
        }
        try case.finish();
    }

    // 14. denseGqaAttention at served head dim D=128 with padded strided K/V (fromContract `.inner_unit`).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_82b0 });
        defer case.deinit();
        const d = try case.dimsAllow(.{ .B = 2, .HQ = 4, .HKV = 2, .SQ = 3, .SK = 9, .D = 128 }, .{ .equal = &.{.{ .B, .HKV }} });
        const B: usize = @intCast(d.B);
        const HQ: usize = @intCast(d.HQ);
        const HKV: usize = @intCast(d.HKV);
        const SQ: usize = @intCast(d.SQ);
        const SK: usize = @intCast(d.SK);
        const D: usize = @intCast(d.D);

        const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{ .layout = LS.fromContract(qs.ext.llm.dense_gqa_attn_contract, .q, .metal) });
        const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{ .layout = LS.fromContract(qs.ext.llm.dense_gqa_attn_contract, .k, .metal) });
        const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{ .layout = LS.fromContract(qs.ext.llm.dense_gqa_attn_contract, .v, .metal) });
        const out = try case.output("out", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{ .layout = LS.fromContract(qs.ext.llm.dense_gqa_attn_contract, .out, .metal) });

        const q_l = try q.logical(u16);
        const k_l = try k.logical(u16);
        const v_l = try v.logical(u16);
        const ref_out = try std.testing.allocator.alloc(u16, B * HQ * SQ * D);
        defer std.testing.allocator.free(ref_out);
        try qs.llm_ref.attention(
            q_l,
            k_l,
            v_l,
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
        try qs.ext.llm.denseGqaAttention(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, out.tensor, .{
            .scale = 0.08838835,
            .is_causal = true,
            .causal_offset = 4,
            .window_size = 0,
            .softcap = 0.0,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const da_floors = try std.testing.allocator.alloc(f32, B * HQ * SQ * D);
        defer std.testing.allocator.free(da_floors);
        for (0..B) |bi| for (0..HQ) |hi| for (0..SQ) |si| for (0..D) |di| {
            da_floors[((bi * HQ + hi) * SQ + si) * D + di] = test_operands.denseAttentionFloor(
                q_l,
                k_l,
                v_l,
                HQ,
                HKV,
                SQ,
                SK,
                D,
                0.08838835,
                true,
                4,
                0,
                bi,
                hi,
                si,
                di,
                false,
            );
        };
        try out.expectBf16Floors(ref_out, da_floors, test_operands.BF16_1ULP_REL);
        try case.finish();
    }
}

test "gpu: llm Layer 1 explicit fusion and Layer 2 step-recording auto-fusion bit-exact vs unfused add+rmsNorm" {
    defer qs.types.setMathOrder(null);
    qs.types.setMathOrder(.fast_lossless);

    const step_pack: test_operands.LayoutSpec = .packed_no_contract;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // 1. Compare Layer 2 `beginFused` (`add -> rmsNorm`), Layer 1 `rmsNormResidual`, and Layer 1 `map`
    //    directly against UNFUSED `Step.begin` (`add` + `rmsNorm`) — 0-ULP bit-for-bit across
    //    H in {2048, 4096, 4095, 8}, both 16-byte aligned and 2-byte unaligned, weighted and unweighted.
    const hidden_sizes = [_]i32{ 2048, 4096, 4095, 8 };
    const m_rows: i32 = 4;
    for (hidden_sizes, 0..) |h_dim, hi| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_82c0 + @as(u64, hi) * 16 });
        defer case.deinit();
        var arena_unfused = try case.stepScratch(16 * 1024 * 1024);
        defer arena_unfused.deinit();
        var arena_fused = try case.stepScratch(16 * 1024 * 1024);
        defer arena_fused.deinit();
        var arena_map = try case.stepScratch(16 * 1024 * 1024);
        defer arena_map.deinit();

        const elems: usize = @intCast(m_rows * h_dim);
        const h_u: usize = @intCast(h_dim);
        // Allocate with +8 bf16 padding so we can test both byte_offset aligned (+0) and unaligned (+2 bytes).
        const x_backing = try case.input("x_back", .bfloat16, &.{@intCast(elems + 8)}, .{ .layout = step_pack });
        const r_backing = try case.input("r_back", .bfloat16, &.{@intCast(elems + 8)}, .{ .layout = step_pack });
        const w_backing = try case.input("w_back", .bfloat16, &.{@intCast(h_u + 8)}, .{ .layout = step_pack });

        const ref_sum = try std.testing.allocator.alloc(u16, elems);
        defer std.testing.allocator.free(ref_sum);
        const ref_norm = try std.testing.allocator.alloc(u16, elems);
        defer std.testing.allocator.free(ref_norm);

        for ([_]usize{ 0, 2 }) |byte_off| {
            const x = offsetContiguousView(x_backing.tensor, byte_off, &.{ m_rows, h_dim });
            const r = offsetContiguousView(r_backing.tensor, byte_off, &.{ m_rows, h_dim });
            const w = offsetContiguousView(w_backing.tensor, byte_off, &.{h_dim});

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
        try case.finish();
    }

    // 2. Also verify unaligned output buffers (`xo` and `no` offset by +2 bytes) directly on
    //    `qs.ext.llm.rmsNormResidual` vs unfused `ops.elemwiseBf16(.add)` + `ops.rmsNorm` at H=2048 & H=4096.
    for ([_]i32{ 2048, 4096 }, 0..) |h_dim, hi| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_82f0 + @as(u64, hi) * 16 });
        defer case.deinit();
        const elems: usize = @intCast(m_rows * h_dim);
        const x = try case.input("x", .bfloat16, &.{ m_rows, h_dim }, .{ .layout = step_pack });
        const r = try case.input("r", .bfloat16, &.{ m_rows, h_dim }, .{ .layout = step_pack });
        const w = try case.input("w", .bfloat16, &.{h_dim}, .{ .layout = step_pack });

        const s_un_b = try case.scratch("s_un_b", .bfloat16, &.{@intCast(elems + 8)}, .{ .layout = step_pack });
        const n_un_b = try case.scratch("n_un_b", .bfloat16, &.{@intCast(elems + 8)}, .{ .layout = step_pack });
        const s_fu_b = try case.scratch("s_fu_b", .bfloat16, &.{@intCast(elems + 8)}, .{ .layout = step_pack });
        const n_fu_b = try case.scratch("n_fu_b", .bfloat16, &.{@intCast(elems + 8)}, .{ .layout = step_pack });

        const s_un = offsetContiguousView(s_un_b.tensor, 2, &.{ m_rows, h_dim });
        const n_un = offsetContiguousView(n_un_b.tensor, 2, &.{ m_rows, h_dim });
        const s_fu = offsetContiguousView(s_fu_b.tensor, 2, &.{ m_rows, h_dim });
        const n_fu = offsetContiguousView(n_fu_b.tensor, 2, &.{ m_rows, h_dim });

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try qs.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc, x.tensor, r.tensor, s_un, .add);
        try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, s_un, w.tensor, n_un, 1e-6, .fast_lossless);
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x.tensor, r.tensor, w.tensor, s_fu, n_fu, 1e-6);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(u16, s_un.hostSlice(u16).?, s_fu.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, n_un.hostSlice(u16).?, n_fu.hostSlice(u16).?);
        try case.finish();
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
    for (disc_cases, 0..) |dc, di| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_8310 + @as(u64, di) * 16 });
        defer case.deinit();
        var arena_unfused = try case.stepScratch(4 * 1024 * 1024);
        defer arena_unfused.deinit();
        var arena_fused = try case.stepScratch(4 * 1024 * 1024);
        defer arena_fused.deinit();
        var arena_map = try case.stepScratch(4 * 1024 * 1024);
        defer arena_map.deinit();

        const h_u: usize = @intCast(dc.h);
        const xs = try std.testing.allocator.alloc(u16, h_u);
        defer std.testing.allocator.free(xs);
        const rs = try std.testing.allocator.alloc(u16, h_u);
        defer std.testing.allocator.free(rs);
        const ws = try std.testing.allocator.alloc(u16, h_u);
        defer std.testing.allocator.free(ws);
        for (0..h_u) |h| {
            xs[h] = if (h < dc.n_big) dc.big_bits else dc.small_bits;
            rs[h] = 0;
            ws[h] = 0x3f80 + @as(u16, @intCast(h & 0x7f));
        }
        const dd = try case.dimsAllow(.{ .M = 1, .H = dc.h }, .{ .one = &.{.M} });
        const x = try case.input("x", .bfloat16, &.{ dd.M, dd.H }, .{ .layout = step_pack, .set = .{ .literal_u16 = xs } });
        const r = try case.input("r", .bfloat16, &.{ dd.M, dd.H }, .{ .layout = step_pack, .set = .{ .literal_u16 = rs } });
        const w = try case.input("w", .bfloat16, &.{dd.H}, .{ .layout = step_pack, .set = .{ .literal_u16 = ws } });

        const ref_sum = try std.testing.allocator.alloc(u16, h_u);
        defer std.testing.allocator.free(ref_sum);
        const ref_norm = try std.testing.allocator.alloc(u16, h_u);
        defer std.testing.allocator.free(ref_norm);

        {
            var sa = try qs.llm.Step.begin(&ctx, &arena_unfused);
            defer sa.deinit();
            const s = try sa.add(x.tensor, r.tensor);
            const n = try sa.rmsNorm(s, w.tensor, 1e-6);
            try sa.submit();
            _ = try sa.wait();
            @memcpy(ref_sum, s.hostSlice(u16).?);
            @memcpy(ref_norm, n.hostSlice(u16).?);
        }
        {
            var sb = try qs.llm.Step.beginFused(&ctx, &arena_fused);
            defer sb.deinit();
            const s = try sb.add(x.tensor, r.tensor);
            const n = try sb.rmsNorm(s, w.tensor, 1e-6);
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
            const n = try sm.map(x.tensor, &.{ .{ .add = r.tensor }, .{ .rms_norm = .{ .weight = w.tensor, .eps = 1e-6 } } });
            try sm.submit();
            _ = try sm.wait();
            try std.testing.expectEqual(@as(u32, 1), sm.fusionStats().fusions_applied);
            var m_diff: usize = 0;
            for (ref_norm, n.hostSlice(u16).?) |e, g| {
                if (e != g) m_diff += 1;
            }
            total_disc_diff += m_diff;
        }
        try case.finish();
    }
    try std.testing.expectEqual(@as(usize, 0), total_disc_diff);
}

test "gpu: #1123 qs_llm_rope_paged_kv_bf16 exact 0-ULP parity vs f64 llm_ref" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const LS = test_operands.LayoutSpec;

    const pos_vals = [_]i32{ 0, 5, 13, 37, 128, 511, 1308, 4095, 8192, 16384, 32767, 65535 };
    const slot_vals = [_]i32{ 0, 2, -1, 4, 6, 8, 9, 10, 19, 12, 14, 15 };

    for ([_]bool{ false, true }, 0..) |traditional, ti| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1123_5566 + @as(u64, ti) * 16 });
        defer case.deinit();
        const d = try case.dims(.{ .M = 12, .HQ = 4, .HKV = 2, .D = 72, .TS = 16 });
        const M: usize = @intCast(d.M);
        const HQ: usize = @intCast(d.HQ);
        const HKV: usize = @intCast(d.HKV);
        const D: usize = @intCast(d.D);
        const rope_dims: u32 = 64;
        const total_slots: usize = @intCast(d.TS);
        const row_stride = (HQ + 2 * HKV) * D;

        const qkv = try case.input("qkv", .bfloat16, &.{ d.M, @intCast(row_stride) }, .{
            .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .qkv, .metal),
        });
        const positions = try case.indices("positions", &.{d.M}, .{
            .lo = 0,
            .hi = 65536,
            .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .positions, .metal),
            .map = .{ .literal = &pos_vals },
        });
        const slots = try case.indices("slots", &.{d.M}, .{
            .lo = -1,
            .hi = 20,
            .negative = true,
            .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .slot_mapping, .metal),
            .map = .{ .literal = &slot_vals },
        });

        const init_kv = try std.testing.allocator.alloc(u16, total_slots * HKV * D);
        defer std.testing.allocator.free(init_kv);
        @memset(init_kv, qs.f32ToBf16(7.0));

        const q_out = try case.output("q_out", .bfloat16, &.{ d.M, d.HQ, d.D }, .{
            .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .q_out, .metal),
        });
        const k_cache = try case.inout("k_cache", .bfloat16, &.{ d.TS, d.HKV, d.D }, .{
            .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .k_cache, .metal),
            .set = .{ .literal_u16 = init_kv },
        });
        const v_cache = try case.inout("v_cache", .bfloat16, &.{ d.TS, d.HKV, d.D }, .{
            .layout = LS.fromContract(qs.ext.llm.rope_paged_kv_contract, .v_cache, .metal),
            .set = .{ .literal_u16 = init_kv },
        });

        const ref_q = try std.testing.allocator.alloc(u16, M * HQ * D);
        defer std.testing.allocator.free(ref_q);
        const ref_k = try std.testing.allocator.dupe(u16, init_kv);
        defer std.testing.allocator.free(ref_k);
        const ref_v = try std.testing.allocator.dupe(u16, init_kv);
        defer std.testing.allocator.free(ref_v);

        const cfg: qs.ext.llm.RopeConfig = .{
            .hq = HQ,
            .hkv = HKV,
            .head_dim = D,
            .rope_dims = rope_dims,
            .rope_theta = 10000.0,
            .traditional = traditional,
            .pos_scale = 1.0,
            .eps = 1e-6,
        };
        try qs.llm_ref.ropePagedKvAppend(
            try qkv.logical(u16),
            null,
            null,
            &pos_vals,
            &slot_vals,
            ref_q,
            ref_k,
            ref_v,
            M,
            total_slots,
            .{
                .hq = cfg.hq,
                .hkv = cfg.hkv,
                .head_dim = cfg.head_dim,
                .rope_dims = cfg.rope_dims,
                .rope_theta = cfg.rope_theta,
                .traditional = cfg.traditional,
                .pos_scale = cfg.pos_scale,
                .eps = cfg.eps,
            },
        );

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.ropePagedKvAppendForTest(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            qkv.tensor,
            null,
            null,
            positions.tensor,
            slots.tensor,
            q_out.tensor,
            k_cache.tensor,
            v_cache.tensor,
            cfg,
        );
        enc.end();
        _ = try cb.commitAndWait();

        try q_out.expectEqual(u16, ref_q);
        try k_cache.expectEqual(u16, ref_k);
        try v_cache.expectEqual(u16, ref_v);
        try case.finish();
    }
}

test "gpu: #1123 qs_rope_math.h bf16 sin/cos exact 0-ULP across all 65,536 patterns (precise & fast)" {
    const kg_common = @import("quickgroup_common");
    const msl_src = comptime kg_common.assembleStaticMsl(kg_common.QS_KERNEL_HEADER,
        \\#include "qs_kernel.h"
        \\#include "qs_rope_math.h"
        \\extern "C" kernel void qs_test_rope_bf16_sincos(
        \\    const device bfloat* x [[buffer(0)]],
        \\    device bfloat* y_sin [[buffer(1)]],
        \\    device bfloat* y_cos [[buffer(2)]],
        \\    uint i [[thread_position_in_grid]])
        \\{
        \\    if (i < 65536u) {
        \\        const bfloat v = x[i];
        \\        y_sin[i] = qs_rope_bf16_sin(v);
        \\        y_cos[i] = qs_rope_bf16_cos(v);
        \\    }
        \\}
        \\
    );

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const N: usize = 65536;
    const all_bits = try std.testing.allocator.alloc(u16, N);
    defer std.testing.allocator.free(all_bits);
    const want_sin = try std.testing.allocator.alloc(u16, N);
    defer std.testing.allocator.free(want_sin);
    const want_cos = try std.testing.allocator.alloc(u16, N);
    defer std.testing.allocator.free(want_cos);

    for (0..N) |i| {
        const bits: u16 = @intCast(i);
        all_bits[i] = bits;
        const xf: f64 = qs.bf16ToF32(bits);
        if (std.math.isNan(xf) or std.math.isInf(xf)) {
            want_sin[i] = 0x7fc0;
            want_cos[i] = 0x7fc0;
        } else {
            want_sin[i] = qs.llm_ref.f64ToBf16(@sin(xf));
            want_cos[i] = qs.llm_ref.f64ToBf16(@cos(xf));
        }
    }

    inline for ([_]qs.MathMode{ .precise, .fast }, 0..) |mode, mi| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1123_6600 + @as(u64, mi) * 16 });
        defer case.deinit();
        const d = try case.dims(.{ .N = @as(i32, N) });
        const x = try case.input("x", .bfloat16, &.{d.N}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = all_bits },
        });
        const out_sin = try case.output("out_sin", .bfloat16, &.{d.N}, .{ .layout = .packed_no_contract });
        const out_cos = try case.output("out_cos", .bfloat16, &.{d.N}, .{ .layout = .packed_no_contract });

        const pso = try ctx.pipelines.getOrCompile(ctx.dev, msl_src, "qs_test_rope_bf16_sincos", mode);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setTensor(x.tensor, 0);
        try enc.setTensor(out_sin.tensor, 1);
        try enc.setTensor(out_cos.tensor, 2);
        try enc.dispatchThreads(.{ @intCast(N), 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const got_sin = try out_sin.logical(u16);
        const got_cos = try out_cos.logical(u16);
        for (0..N) |i| {
            const bits: u16 = @intCast(i);
            const xf: f64 = qs.bf16ToF32(bits);
            if (std.math.isNan(xf) or std.math.isInf(xf)) {
                try std.testing.expect((got_sin[i] & 0x7fff) > 0x7f80);
                try std.testing.expect((got_cos[i] & 0x7fff) > 0x7f80);
                want_sin[i] = got_sin[i];
                want_cos[i] = got_cos[i];
            }
        }
        try out_sin.expectEqual(u16, want_sin);
        try out_cos.expectEqual(u16, want_cos);
        try case.finish();
    }
}

test "gpu: #225 Lane A KvPool ropePagedAppend + pagedAttention bit-exact vs current ext.llm path" {
    const alloc = std.testing.allocator;
    var ctx = qs.Context.init(alloc) catch |err| {
        return handleMissingDevice(err);
    };
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x225A_0001 });
    defer case.deinit();
    var arena = try case.stepScratch(8 * 1024 * 1024);
    defer arena.deinit();

    const B: usize = 2;
    const S_PFX: usize = 6;
    const S_DEC: usize = 2;
    const HQ: u32 = 4;
    const HKV: u32 = 2;
    const D: u32 = 64;
    const PAGE_SIZE: u32 = 4;
    const NUM_PAGES: u32 = 8;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    const M_pfx: usize = B * S_PFX;
    const M_dec: usize = B * S_DEC;
    const qkv_cols: i32 = @intCast((HQ + 2 * HKV) * D);

    const qkv_pfx = try case.input("qkv_pfx", .bfloat16, &.{ @intCast(M_pfx), qkv_cols }, .{ .layout = .packed_no_contract });
    const qkv_dec = try case.input("qkv_dec", .bfloat16, &.{ @intCast(M_dec), qkv_cols }, .{ .layout = .packed_no_contract });
    const q_nw = try case.input("q_nw", .bfloat16, &.{@intCast(D)}, .{ .layout = .packed_no_contract });
    const k_nw = try case.input("k_nw", .bfloat16, &.{@intCast(D)}, .{ .layout = .packed_no_contract });

    var pos_pfx_vals: [M_pfx]i32 = undefined;
    for (0..B) |b| {
        for (0..S_PFX) |s| pos_pfx_vals[b * S_PFX + s] = @intCast(s);
    }
    var pos_dec_vals: [M_dec]i32 = undefined;
    for (0..B) |b| {
        for (0..S_DEC) |s| pos_dec_vals[b * S_DEC + s] = @intCast(S_PFX + s);
    }
    const pos_pfx = try case.input("pos_pfx", .int32, &.{@intCast(M_pfx)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_i32 = &pos_pfx_vals },
    });
    const pos_dec = try case.input("pos_dec", .int32, &.{@intCast(M_dec)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_i32 = &pos_dec_vals },
    });

    // 1. KvPool + Step path
    var ledger = try qs.kv.Ledger.init(alloc, .{
        .max_slots = 4,
        .num_pages = NUM_PAGES,
        .page_size = PAGE_SIZE,
        .bytes_per_page = try qs.kv.KvPool.bytesPerPage(.{ .num_layers = 1, .num_kv_heads = HKV, .head_dim = D }, PAGE_SIZE),
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer ledger.deinit();

    var pool = try qs.kv.KvPool.init(alloc, &ctx, &ledger, .{
        .num_layers = 1,
        .num_kv_heads = HKV,
        .head_dim = D,
    });
    defer pool.deinit();

    const seq0 = try pool.open();
    const seq1 = try pool.open();
    const t_pfx0 = [_]i32{ 1, 2, 3, 4, 5, 6 };
    const t_pfx1 = [_]i32{ 11, 12, 13, 14, 15, 16 };
    const t_dec0 = [_]i32{ 7, 8 };
    const t_dec1 = [_]i32{ 17, 18 };

    var slot_pfx_saved: [M_pfx]i32 = undefined;
    var slot_dec_saved: [M_dec]i32 = undefined;
    var bt_saved: [B * 2]i32 = undefined;
    var sl_saved: [B]i32 = undefined;

    const rope_cfg: qs.kv.RopeAppendConfig = .{
        .hq = HQ,
        .rope_dims = 32,
        .rope_theta = 10000.0,
        .pos_scale = 1.0,
        .traditional = false,
        .eps = 1e-6,
    };

    // Prefill step
    {
        var step = try qs.llm.Step.begin(&ctx, &arena);
        defer step.deinit();
        const lease = try step.bindKv(&pool, &.{
            .{ .seq = seq0, .append = S_PFX, .tokens = &t_pfx0 },
            .{ .seq = seq1, .append = S_PFX, .tokens = &t_pfx1 },
        }, .{});
        @memcpy(&slot_pfx_saved, lease.view.slot_mapping);
        _ = try step.ropePagedAppend(lease, 0, qkv_pfx.tensor, q_nw.tensor, k_nw.tensor, pos_pfx.tensor, rope_cfg);
        try step.submit();
        _ = try step.wait();
    }

    // Decode step (append + attention in one Step)
    const q_dec_got = try alloc.alloc(u16, M_dec * HQ * D);
    defer alloc.free(q_dec_got);
    const o_dec_got = try alloc.alloc(u16, B * S_DEC * HQ * D);
    defer alloc.free(o_dec_got);
    {
        var step = try qs.llm.Step.begin(&ctx, &arena);
        defer step.deinit();
        const lease = try step.bindKv(&pool, &.{
            .{ .seq = seq0, .append = S_DEC, .tokens = &t_dec0 },
            .{ .seq = seq1, .append = S_DEC, .tokens = &t_dec1 },
        }, .{});
        @memcpy(&slot_dec_saved, lease.view.slot_mapping);
        try std.testing.expectEqual(@as(u32, 2), lease.view.max_pages);
        @memcpy(&bt_saved, lease.view.block_tables);
        @memcpy(&sl_saved, lease.view.seq_lens);

        const q_rot = try step.ropePagedAppend(lease, 0, qkv_dec.tensor, q_nw.tensor, k_nw.tensor, pos_dec.tensor, rope_cfg);
        const q_4d = try step.view(q_rot, &.{ @intCast(B), @intCast(S_DEC), @intCast(HQ), @intCast(D) });
        const attn_out = try step.pagedAttention(lease, 0, q_4d, .{
            .scale = scale,
            .is_causal = true,
            .window_size = 0,
            .softcap = 0.0,
        });
        try step.submit();
        _ = try step.wait();
        @memcpy(q_dec_got, q_rot.hostSlice(u16).?);
        @memcpy(o_dec_got, attn_out.hostSlice(u16).?);
    }

    // 2. Current ext.llm.*ForTest path on identical slots/block_tables/seq_lens
    const sm_pfx = try case.input("sm_pfx", .int32, &.{@intCast(M_pfx)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_i32 = &slot_pfx_saved },
    });
    const sm_dec = try case.input("sm_dec", .int32, &.{@intCast(M_dec)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_i32 = &slot_dec_saved },
    });
    const bt_op = try case.input("bt", .int32, &.{ @intCast(B), 2 }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_i32 = &bt_saved },
    });
    const sl_op = try case.input("sl", .int32, &.{@intCast(B)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_i32 = &sl_saved },
    });
    const kc_ref = try case.scratch("kc_ref", .bfloat16, &.{ @intCast(NUM_PAGES), @intCast(PAGE_SIZE), @intCast(HKV), @intCast(D) }, .{ .layout = .packed_no_contract });
    const vc_ref = try case.scratch("vc_ref", .bfloat16, &.{ @intCast(NUM_PAGES), @intCast(PAGE_SIZE), @intCast(HKV), @intCast(D) }, .{ .layout = .packed_no_contract });
    const q_pfx_ref = try case.scratch("q_pfx_ref", .bfloat16, &.{ @intCast(M_pfx), @intCast(HQ), @intCast(D) }, .{ .layout = .packed_no_contract });
    const q_dec_ref = try case.output("q_dec_ref", .bfloat16, &.{ @intCast(M_dec), @intCast(HQ), @intCast(D) }, .{ .layout = .packed_no_contract });
    const o_dec_ref = try case.output("o_dec_ref", .bfloat16, &.{ @intCast(B), @intCast(S_DEC), @intCast(HQ), @intCast(D) }, .{ .layout = .packed_no_contract });

    const ext_rcfg: qs.ext.llm.RopeConfig = .{
        .hq = HQ,
        .hkv = HKV,
        .head_dim = D,
        .rope_dims = 32,
        .rope_theta = 10000.0,
        .pos_scale = 1.0,
        .traditional = false,
        .eps = 1e-6,
    };
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.ropePagedKvAppendForTest(ctx.dev, &ctx.pipelines, &enc, qkv_pfx.tensor, q_nw.tensor, k_nw.tensor, pos_pfx.tensor, sm_pfx.tensor, q_pfx_ref.tensor, kc_ref.tensor, vc_ref.tensor, ext_rcfg);
        try qs.ext.llm.ropePagedKvAppendForTest(ctx.dev, &ctx.pipelines, &enc, qkv_dec.tensor, q_nw.tensor, k_nw.tensor, pos_dec.tensor, sm_dec.tensor, q_dec_ref.tensor, kc_ref.tensor, vc_ref.tensor, ext_rcfg);
        const q_ref_4d = try qs.llm.view(q_dec_ref.tensor, &.{ @intCast(B), @intCast(S_DEC), @intCast(HQ), @intCast(D) });
        try qs.ext.llm.pagedGqaAttentionForTest(ctx.dev, &ctx.pipelines, &enc, q_ref_4d, kc_ref.tensor, vc_ref.tensor, bt_op.tensor, sl_op.tensor, o_dec_ref.tensor, .{
            .page_size = PAGE_SIZE,
            .scale = scale,
            .is_causal = true,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    // 0-ULP bit-for-bit equality between KvPool+Step and current ext.llm path!
    try q_dec_ref.expectEqual(u16, q_dec_got);
    try o_dec_ref.expectEqual(u16, o_dec_got);
    try case.finish();

    _ = try pool.end(seq0, 0, null);
    _ = try pool.end(seq1, 0, null);
    try pool.close();
    try ledger.close();
}

test "gpu: #225 Lane A KvPool GPU copy-on-write bit-exact across layers, shared page isolation, and red mutant" {
    const alloc = std.testing.allocator;
    var ctx = qs.Context.init(alloc) catch |err| {
        return handleMissingDevice(err);
    };
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x225A_0002 });
    defer case.deinit();
    var arena = try case.stepScratch(8 * 1024 * 1024);
    defer arena.deinit();

    const LAYERS: u32 = 2;
    const HQ: u32 = 4;
    const HKV: u32 = 2;
    const D: u32 = 64;
    const PAGE_SIZE: u32 = 8;
    const NUM_PAGES: u32 = 8;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    // Two distinct 8-token pages per layer (A = [pfx0..4, orig4..8], B_suf = [new4..8], poison = distinct values)
    var k_a: [LAYERS]*test_operands.Operand = undefined;
    var v_a: [LAYERS]*test_operands.Operand = undefined;
    var k_b_suf: [LAYERS]*test_operands.Operand = undefined;
    var v_b_suf: [LAYERS]*test_operands.Operand = undefined;
    var k_b_full: [LAYERS]*test_operands.Operand = undefined;
    var v_b_full: [LAYERS]*test_operands.Operand = undefined;
    var k_poison: [LAYERS]*test_operands.Operand = undefined;
    var v_poison: [LAYERS]*test_operands.Operand = undefined;

    for (0..LAYERS) |l| {
        var nbuf: [32]u8 = undefined;
        k_a[l] = try case.input(try std.fmt.bufPrint(&nbuf, "k_a_{d}", .{l}), .bfloat16, &.{ 8, @intCast(HKV), @intCast(D) }, .{ .layout = .packed_no_contract });
        v_a[l] = try case.input(try std.fmt.bufPrint(&nbuf, "v_a_{d}", .{l}), .bfloat16, &.{ 8, @intCast(HKV), @intCast(D) }, .{ .layout = .packed_no_contract });
        k_b_suf[l] = try case.input(try std.fmt.bufPrint(&nbuf, "k_bs_{d}", .{l}), .bfloat16, &.{ 4, @intCast(HKV), @intCast(D) }, .{ .layout = .packed_no_contract });
        v_b_suf[l] = try case.input(try std.fmt.bufPrint(&nbuf, "v_bs_{d}", .{l}), .bfloat16, &.{ 4, @intCast(HKV), @intCast(D) }, .{ .layout = .packed_no_contract });
        k_poison[l] = try case.input(try std.fmt.bufPrint(&nbuf, "k_p_{d}", .{l}), .bfloat16, &.{ 8, @intCast(HKV), @intCast(D) }, .{ .layout = .packed_no_contract });
        v_poison[l] = try case.input(try std.fmt.bufPrint(&nbuf, "v_p_{d}", .{l}), .bfloat16, &.{ 8, @intCast(HKV), @intCast(D) }, .{ .layout = .packed_no_contract });

        // Build exact unshared reference [pfx(0..4), b_suf(0..4)] for sequence B
        const row_elems = @as(usize, HKV) * @as(usize, D);
        const kb_lit = try alloc.alloc(u16, 8 * row_elems);
        defer alloc.free(kb_lit);
        const vb_lit = try alloc.alloc(u16, 8 * row_elems);
        defer alloc.free(vb_lit);
        @memcpy(kb_lit[0 .. 4 * row_elems], (try k_a[l].logical(u16))[0 .. 4 * row_elems]);
        @memcpy(kb_lit[4 * row_elems .. 8 * row_elems], try k_b_suf[l].logical(u16));
        @memcpy(vb_lit[0 .. 4 * row_elems], (try v_a[l].logical(u16))[0 .. 4 * row_elems]);
        @memcpy(vb_lit[4 * row_elems .. 8 * row_elems], try v_b_suf[l].logical(u16));

        k_b_full[l] = try case.input(try std.fmt.bufPrint(&nbuf, "k_bf_{d}", .{l}), .bfloat16, &.{ 8, @intCast(HKV), @intCast(D) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = kb_lit },
        });
        v_b_full[l] = try case.input(try std.fmt.bufPrint(&nbuf, "v_bf_{d}", .{l}), .bfloat16, &.{ 8, @intCast(HKV), @intCast(D) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = vb_lit },
        });
    }
    const q_probe = try case.input("q_probe", .bfloat16, &.{ 2, 2, @intCast(HQ), @intCast(D) }, .{ .layout = .packed_no_contract });

    const out_elems = 2 * 2 * @as(usize, HQ) * @as(usize, D);
    var ref_b_out: [LAYERS][]u16 = undefined;
    var orig_a_out: [LAYERS][]u16 = undefined;
    for (0..LAYERS) |l| {
        ref_b_out[l] = try alloc.alloc(u16, out_elems);
        orig_a_out[l] = try alloc.alloc(u16, out_elems);
    }
    defer for (0..LAYERS) |l| {
        alloc.free(ref_b_out[l]);
        alloc.free(orig_a_out[l]);
    };

    const RunCowScenario = struct {
        fn run(
            a_alloc: std.mem.Allocator,
            c: *qs.Context,
            ar: *qs.Arena,
            skip_cow_mutant: bool,
            ka: *const [LAYERS]*test_operands.Operand,
            va: *const [LAYERS]*test_operands.Operand,
            kbs: *const [LAYERS]*test_operands.Operand,
            vbs: *const [LAYERS]*test_operands.Operand,
            kbf: *const [LAYERS]*test_operands.Operand,
            vbf: *const [LAYERS]*test_operands.Operand,
            kp: *const [LAYERS]*test_operands.Operand,
            vp: *const [LAYERS]*test_operands.Operand,
            q_op: *test_operands.Operand,
            out_a: ?*[LAYERS][]u16,
            out_ref_b: ?*[LAYERS][]u16,
            out_cow_b: *[LAYERS][]u16,
            out_iso_c: *[LAYERS][]u16,
        ) !void {
            var led = try qs.kv.Ledger.init(a_alloc, .{
                .max_slots = 4,
                .num_pages = NUM_PAGES,
                .page_size = PAGE_SIZE,
                .bytes_per_page = try qs.kv.KvPool.bytesPerPage(.{ .num_layers = LAYERS, .num_kv_heads = HKV, .head_dim = D }, PAGE_SIZE),
                .state_kinds = .attention_only,
                .enforce_owner_thread = true,
            });
            defer led.deinit();

            var pool = try qs.kv.KvPool.init(a_alloc, c, &led, .{
                .num_layers = LAYERS,
                .num_kv_heads = HKV,
                .head_dim = D,
            });
            defer pool.deinit();

            const toks_a = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
            const toks_b_suf = [_]i32{ 50, 60, 70, 80 };
            const toks_b_full = [_]i32{ 1, 2, 3, 4, 50, 60, 70, 80 };
            const toks_p = [_]i32{ 91, 92, 93, 94, 95, 96, 97, 98 };

            // Pre-dirty all free pages with poison values and free them so any skipped CoW copy
            // reads non-matching stale K/V data rather than lucky zeros.
            {
                const sp = try pool.open();
                var st = try qs.llm.Step.begin(c, ar);
                defer st.deinit();
                const l = try st.bindKv(&pool, &.{.{ .seq = sp, .append = 8, .tokens = &toks_p }}, .{});
                for (0..LAYERS) |li| try st.pagedAppend(l, @intCast(li), kp[li].tensor, vp[li].tensor);
                try st.submit();
                _ = try st.wait();
                _ = try pool.end(sp, 0, null);
            }

            // 1. Sequence A appends 8 tokens -> donate page 0; also seed unshared Ref sequence B.
            const seq_a = try pool.open();
            const seq_ref = try pool.open();
            {
                var st = try qs.llm.Step.begin(c, ar);
                defer st.deinit();
                const l = try st.bindKv(&pool, &.{.{ .seq = seq_a, .append = 8, .tokens = &toks_a }}, .{});
                for (0..LAYERS) |li| try st.pagedAppend(l, @intCast(li), ka[li].tensor, va[li].tensor);
                try st.submit();
                _ = try st.wait();
            }
            {
                var st = try qs.llm.Step.begin(c, ar);
                defer st.deinit();
                const l = try st.bindKv(&pool, &.{.{ .seq = seq_ref, .append = 8, .tokens = &toks_b_full }}, .{});
                for (0..LAYERS) |li| try st.pagedAppend(l, @intCast(li), kbf[li].tensor, vbf[li].tensor);
                try st.submit();
                _ = try st.wait();
            }
            if (out_a != null and out_ref_b != null) {
                var st = try qs.llm.Step.begin(c, ar);
                defer st.deinit();
                const l = try st.bindKv(&pool, &.{
                    .{ .seq = seq_a, .append = 0 },
                    .{ .seq = seq_ref, .append = 0 },
                }, .{});
                var outs: [LAYERS]qs.Tensor = undefined;
                for (0..LAYERS) |li| {
                    outs[li] = try st.pagedAttention(l, @intCast(li), q_op.tensor, .{ .scale = scale, .is_causal = true });
                }
                try st.submit();
                _ = try st.wait();
                for (0..LAYERS) |li| {
                    const hs = outs[li].hostSlice(u16).?;
                    @memcpy(out_a.?[li], hs);
                    @memcpy(out_ref_b.?[li], hs);
                }
            }

            var donated: [1]u32 = undefined;
            const end_a = try pool.end(seq_a, 8, &donated);
            try std.testing.expectEqual(@as(u32, 1), end_a.donated_pages);
            const shared_pid = donated[0];

            // Dirty the next free page that CoW will allocate so skipped CoW is guaranteed to read poison!
            {
                const sp2 = try pool.open();
                var st = try qs.llm.Step.begin(c, ar);
                defer st.deinit();
                const l = try st.bindKv(&pool, &.{.{ .seq = sp2, .append = 8, .tokens = &toks_p }}, .{});
                for (0..LAYERS) |li| try st.pagedAppend(l, @intCast(li), kp[li].tensor, vp[li].tensor);
                try st.submit();
                _ = try st.wait();
                _ = try pool.end(sp2, 0, null);
            }

            // 2. Sequence B attaches shared_pid (refs==2), rewinds to 4, appends 4 new tokens -> triggers GPU CoW!
            const seq_b = try pool.open();
            try std.testing.expectEqual(@as(u32, 8), try pool.attachPrefix(seq_b, &.{shared_pid}, &toks_a));
            _ = try pool.rewind(seq_b, 4);

            pool.test_skip_cow_for_mutant = skip_cow_mutant;
            {
                var st = try qs.llm.Step.begin(c, ar);
                defer st.deinit();
                const l = try st.bindKv(&pool, &.{.{ .seq = seq_b, .append = 4, .tokens = &toks_b_suf }}, .{});
                try std.testing.expectEqual(@as(usize, 1), l.view.cow_copies.len);
                try std.testing.expectEqual(@as(u32, 4), l.view.cow_copies[0].copy_tokens);
                for (0..LAYERS) |li| try st.pagedAppend(l, @intCast(li), kbs[li].tensor, vbs[li].tensor);
                try st.submit();
                _ = try st.wait();
            }
            pool.test_skip_cow_for_mutant = false;

            // 3. Sequence C attaches shared_pid -> proves shared_pid was untouched by B's CoW append.
            const seq_c = try pool.open();
            try std.testing.expectEqual(@as(u32, 8), try pool.attachPrefix(seq_c, &.{shared_pid}, &toks_a));

            {
                var st = try qs.llm.Step.begin(c, ar);
                defer st.deinit();
                const l = try st.bindKv(&pool, &.{
                    .{ .seq = seq_c, .append = 0 },
                    .{ .seq = seq_b, .append = 0 },
                }, .{});
                var outs: [LAYERS]qs.Tensor = undefined;
                for (0..LAYERS) |li| {
                    outs[li] = try st.pagedAttention(l, @intCast(li), q_op.tensor, .{ .scale = scale, .is_causal = true });
                }
                try st.submit();
                _ = try st.wait();
                for (0..LAYERS) |li| {
                    const hs = outs[li].hostSlice(u16).?;
                    @memcpy(out_iso_c[li], hs);
                    @memcpy(out_cow_b[li], hs);
                }
            }

            _ = try pool.end(seq_ref, 0, null);
            _ = try pool.end(seq_b, 0, null);
            _ = try pool.end(seq_c, 0, null);
            try led.releaseRadixPage(shared_pid);
            try pool.close();
            try led.close();
        }
    };

    var cow_b_out: [LAYERS][]u16 = undefined;
    var iso_c_out: [LAYERS][]u16 = undefined;
    var mut_b_out: [LAYERS][]u16 = undefined;
    var mut_c_out: [LAYERS][]u16 = undefined;
    for (0..LAYERS) |l| {
        cow_b_out[l] = try alloc.alloc(u16, out_elems);
        iso_c_out[l] = try alloc.alloc(u16, out_elems);
        mut_b_out[l] = try alloc.alloc(u16, out_elems);
        mut_c_out[l] = try alloc.alloc(u16, out_elems);
    }
    defer for (0..LAYERS) |l| {
        alloc.free(cow_b_out[l]);
        alloc.free(iso_c_out[l]);
        alloc.free(mut_b_out[l]);
        alloc.free(mut_c_out[l]);
    };

    try RunCowScenario.run(alloc, &ctx, &arena, false, &k_a, &v_a, &k_b_suf, &v_b_suf, &k_b_full, &v_b_full, &k_poison, &v_poison, q_probe, &orig_a_out, &ref_b_out, &cow_b_out, &iso_c_out);

    const half = out_elems / 2;
    for (0..LAYERS) |l| {
        // Batch row 0 = seq_c vs orig seq_a: 0-ULP identical (shared page untouched)
        try std.testing.expectEqualSlices(u16, orig_a_out[l][0..half], iso_c_out[l][0..half]);
        // Batch row 1 = CoW seq_b vs unshared ref_b: 0-ULP identical across both layers!
        try std.testing.expectEqualSlices(u16, ref_b_out[l][half..out_elems], cow_b_out[l][half..out_elems]);
        // Confirm B's new suffix genuinely changed attention output relative to A.
        try std.testing.expect(!std.mem.eql(u16, orig_a_out[l][0..half], cow_b_out[l][half..out_elems]));
    }

    // Red mutant: skipping GPU CoW copy MUST fail bit-exact match against unshared reference!
    try RunCowScenario.run(alloc, &ctx, &arena, true, &k_a, &v_a, &k_b_suf, &v_b_suf, &k_b_full, &v_b_full, &k_poison, &v_poison, q_probe, null, null, &mut_b_out, &mut_c_out);
    for (0..LAYERS) |l| {
        try std.testing.expect(!std.mem.eql(u16, ref_b_out[l][half..out_elems], mut_b_out[l][half..out_elems]));
    }

    try case.finish();
}

test "gpu: #225 Lane A KvPool contiguous_mode bit-exact vs ops.kvAppendPairBf16 + denseGqaAttention + red mutant" {
    const alloc = std.testing.allocator;
    var ctx = qs.Context.init(alloc) catch |err| {
        return handleMissingDevice(err);
    };
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x225A_0003 });
    defer case.deinit();
    var arena = try case.stepScratch(8 * 1024 * 1024);
    defer arena.deinit();

    const B: usize = 2;
    const S_PFX: usize = 12;
    const S_DEC: usize = 4;
    const CAP: u32 = 32;
    const HQ: u32 = 4;
    const HKV: u32 = 2;
    const D: u32 = 64;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    // Inputs in KvPool layout: K/V [B*S, HKV, D], Q [B, S_DEC, HQ, D]
    const k_pfx_shd = try case.input("k_pfx_shd", .bfloat16, &.{ @intCast(B * S_PFX), @intCast(HKV), @intCast(D) }, .{ .layout = .packed_no_contract });
    const v_pfx_shd = try case.input("v_pfx_shd", .bfloat16, &.{ @intCast(B * S_PFX), @intCast(HKV), @intCast(D) }, .{ .layout = .packed_no_contract });
    const k_dec_shd = try case.input("k_dec_shd", .bfloat16, &.{ @intCast(B * S_DEC), @intCast(HKV), @intCast(D) }, .{ .layout = .packed_no_contract });
    const v_dec_shd = try case.input("v_dec_shd", .bfloat16, &.{ @intCast(B * S_DEC), @intCast(HKV), @intCast(D) }, .{ .layout = .packed_no_contract });
    const q_bshd = try case.input("q_bshd", .bfloat16, &.{ @intCast(B), @intCast(S_DEC), @intCast(HQ), @intCast(D) }, .{ .layout = .packed_no_contract });

    // Transpose inputs into current contiguous-path BHSD layouts: K/V [B, HKV, S, D], Q [B, HQ, S_DEC, D]
    const makeBhsd = struct {
        fn kv(a_alloc: std.mem.Allocator, src: []const u16, b_n: usize, s_n: usize, h_n: usize, d_n: usize) ![]u16 {
            const dst = try a_alloc.alloc(u16, b_n * h_n * s_n * d_n);
            for (0..b_n) |b| {
                for (0..s_n) |s| {
                    for (0..h_n) |h| {
                        const so = ((b * s_n + s) * h_n + h) * d_n;
                        const do = ((b * h_n + h) * s_n + s) * d_n;
                        @memcpy(dst[do .. do + d_n], src[so .. so + d_n]);
                    }
                }
            }
            return dst;
        }
    };

    const kp_bhsd_vals = try makeBhsd.kv(alloc, try k_pfx_shd.logical(u16), B, S_PFX, HKV, D);
    defer alloc.free(kp_bhsd_vals);
    const vp_bhsd_vals = try makeBhsd.kv(alloc, try v_pfx_shd.logical(u16), B, S_PFX, HKV, D);
    defer alloc.free(vp_bhsd_vals);
    const kd_bhsd_vals = try makeBhsd.kv(alloc, try k_dec_shd.logical(u16), B, S_DEC, HKV, D);
    defer alloc.free(kd_bhsd_vals);
    const vd_bhsd_vals = try makeBhsd.kv(alloc, try v_dec_shd.logical(u16), B, S_DEC, HKV, D);
    defer alloc.free(vd_bhsd_vals);
    const q_bhsd_vals = try makeBhsd.kv(alloc, try q_bshd.logical(u16), B, S_DEC, HQ, D);
    defer alloc.free(q_bhsd_vals);

    const kp_bhsd = try case.input("kp_bhsd", .bfloat16, &.{ @intCast(B), @intCast(HKV), @intCast(S_PFX), @intCast(D) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = kp_bhsd_vals } });
    const vp_bhsd = try case.input("vp_bhsd", .bfloat16, &.{ @intCast(B), @intCast(HKV), @intCast(S_PFX), @intCast(D) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = vp_bhsd_vals } });
    const kd_bhsd = try case.input("kd_bhsd", .bfloat16, &.{ @intCast(B), @intCast(HKV), @intCast(S_DEC), @intCast(D) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = kd_bhsd_vals } });
    const vd_bhsd = try case.input("vd_bhsd", .bfloat16, &.{ @intCast(B), @intCast(HKV), @intCast(S_DEC), @intCast(D) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = vd_bhsd_vals } });
    const q_bhsd = try case.input("q_bhsd", .bfloat16, &.{ @intCast(B), @intCast(HQ), @intCast(S_DEC), @intCast(D) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = q_bhsd_vals } });

    // 1. Current contiguous path: ops.kvAppendPairBf16 + ext.llm.denseGqaAttention
    const kc_contig = try case.scratch("kc_contig", .bfloat16, &.{ @intCast(B), @intCast(HKV), @intCast(CAP), @intCast(D) }, .{ .layout = .packed_no_contract });
    const vc_contig = try case.scratch("vc_contig", .bfloat16, &.{ @intCast(B), @intCast(HKV), @intCast(CAP), @intCast(D) }, .{ .layout = .packed_no_contract });
    const o_contig = try case.output("o_contig", .bfloat16, &.{ @intCast(B), @intCast(HQ), @intCast(S_DEC), @intCast(D) }, .{ .layout = .packed_no_contract });
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.kvAppendPairBf16(ctx.dev, &ctx.pipelines, &enc, kp_bhsd.tensor, vp_bhsd.tensor, kc_contig.tensor, vc_contig.tensor, 0);
        try qs.ops.kvAppendPairBf16(ctx.dev, &ctx.pipelines, &enc, kd_bhsd.tensor, vd_bhsd.tensor, kc_contig.tensor, vc_contig.tensor, S_PFX);
        var kc_view = kc_contig.tensor;
        var vc_view = vc_contig.tensor;
        kc_view.shape[2] = @intCast(S_PFX + S_DEC);
        vc_view.shape[2] = @intCast(S_PFX + S_DEC);
        try qs.ext.llm.denseGqaAttention(ctx.dev, &ctx.pipelines, &enc, q_bhsd.tensor, kc_view, vc_view, o_contig.tensor, .{
            .scale = scale,
            .is_causal = true,
            .causal_offset = S_PFX,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    // 2. KvPool contiguous_mode = true path (and red mutant)
    const RunContig = struct {
        fn run(
            a_alloc: std.mem.Allocator,
            c: *qs.Context,
            ar: *qs.Arena,
            corrupt_mutant: bool,
            kp: qs.Tensor,
            vp: qs.Tensor,
            kd: qs.Tensor,
            vd: qs.Tensor,
            qt: qs.Tensor,
            check_overflow: bool,
        ) ![]u16 {
            var led = try qs.kv.Ledger.init(a_alloc, .{
                .max_slots = @intCast(B),
                .num_pages = @intCast(B),
                .page_size = CAP,
                .bytes_per_page = try qs.kv.KvPool.bytesPerPage(.{ .num_layers = 1, .num_kv_heads = HKV, .head_dim = D }, CAP),
                .state_kinds = .attention_only,
                .contiguous_mode = true,
                .enforce_owner_thread = true,
            });
            defer led.deinit();

            var pool = try qs.kv.KvPool.init(a_alloc, c, &led, .{
                .num_layers = 1,
                .num_kv_heads = HKV,
                .head_dim = D,
            });
            defer pool.deinit();
            try std.testing.expect(pool.isContiguousMode());
            pool.test_corrupt_contiguous_slot_for_mutant = corrupt_mutant;

            const s0 = try pool.open();
            const s1 = try pool.open();
            var t_pfx0: [S_PFX]i32 = undefined;
            var t_pfx1: [S_PFX]i32 = undefined;
            for (0..S_PFX) |i| {
                t_pfx0[i] = @intCast(100 + i);
                t_pfx1[i] = @intCast(200 + i);
            }
            const t_dec0 = [_]i32{ 150, 151, 152, 153 };
            const t_dec1 = [_]i32{ 250, 251, 252, 253 };

            // Step 1: prefill 12 tokens per sequence
            {
                var st = try qs.llm.Step.begin(c, ar);
                defer st.deinit();
                const l = try st.bindKv(&pool, &.{
                    .{ .seq = s0, .append = S_PFX, .tokens = &t_pfx0 },
                    .{ .seq = s1, .append = S_PFX, .tokens = &t_pfx1 },
                }, .{});
                try std.testing.expectEqual(@as(u32, 1), l.view.max_pages);
                try st.pagedAppend(l, 0, kp, vp);
                try st.submit();
                _ = try st.wait();
            }

            // Step 2: decode 4 tokens + causal attention
            const out_bshd = try a_alloc.alloc(u16, B * S_DEC * HQ * D);
            errdefer a_alloc.free(out_bshd);
            {
                var st = try qs.llm.Step.begin(c, ar);
                defer st.deinit();
                const l = try st.bindKv(&pool, &.{
                    .{ .seq = s0, .append = S_DEC, .tokens = &t_dec0 },
                    .{ .seq = s1, .append = S_DEC, .tokens = &t_dec1 },
                }, .{});
                try std.testing.expectEqual(@as(u32, 1), l.view.max_pages);
                try st.pagedAppend(l, 0, kd, vd);
                const att = try st.pagedAttention(l, 0, qt, .{ .scale = scale, .is_causal = true });
                try st.submit();
                _ = try st.wait();
                @memcpy(out_bshd, att.hostSlice(u16).?);
            }

            // Contiguous capacity guard: appending past CAP (16 + 17 = 33 > 32) refuses SequenceTooLong.
            if (check_overflow) {
                var st = try qs.llm.Step.begin(c, ar);
                defer st.deinit();
                const too_many: [17]i32 = @splat(1);
                try std.testing.expectError(
                    qs.kv.Error.SequenceTooLong,
                    st.bindKv(&pool, &.{.{ .seq = s0, .append = 17, .tokens = &too_many }}, .{}),
                );
            }

            _ = try pool.end(s0, 0, null);
            _ = try pool.end(s1, 0, null);
            try pool.close();
            try led.close();

            // Transpose BSHD -> BHSD to match o_contig layout for 0-ULP comparison
            const out_bhsd = try makeBhsd.kv(a_alloc, out_bshd, B, S_DEC, HQ, D);
            a_alloc.free(out_bshd);
            return out_bhsd;
        }
    };

    const got_bhsd = try RunContig.run(alloc, &ctx, &arena, false, k_pfx_shd.tensor, v_pfx_shd.tensor, k_dec_shd.tensor, v_dec_shd.tensor, q_bshd.tensor, true);
    defer alloc.free(got_bhsd);
    try o_contig.expectEqual(u16, got_bhsd);

    // Red mutant: corrupting contiguous slot mapping MUST fail bit-exact match against current contiguous path!
    const mut_bhsd = try RunContig.run(alloc, &ctx, &arena, true, k_pfx_shd.tensor, v_pfx_shd.tensor, k_dec_shd.tensor, v_dec_shd.tensor, q_bshd.tensor, false);
    defer alloc.free(mut_bhsd);
    try std.testing.expect(!std.mem.eql(u16, try o_contig.logical(u16), mut_bhsd));

    try case.finish();
}
