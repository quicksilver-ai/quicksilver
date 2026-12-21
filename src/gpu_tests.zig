//! Live Apple Silicon Metal + Metal 4.0 NAX GPU verification suite for Quicksilver.
//! Run ONLY on Apple Silicon GPU target hosts (e.g., `qualification-host-1`).

const std = @import("std");
const qs = @import("quicksilver");

fn lcgNext(state: *u64) u32 {
    state.* = state.* *% 6364136223846793005 +% 1442695040888963407;
    return @intCast(state.* >> 32);
}

fn randUniform(state: *u64, lo: f32, hi: f32) f32 {
    const u: f32 = @as(f32, @floatFromInt(lcgNext(state) & 0x00ff_ffff)) / 16777216.0;
    return lo + (hi - lo) * u;
}

test "gpu: device info & Metal 4.0 NAX capability" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    std.debug.print(
        "\n[quicksilver] GPU: {s} | backend={s} | API {d}.{d} | unified={} | NAX={} | max_buf={d} GiB\n",
        .{
            ctx.dev.info.name(),
            @tagName(ctx.dev.info.backend),
            ctx.dev.info.apiMajor(),
            ctx.dev.info.apiMinor(),
            ctx.dev.info.has_unified_memory,
            ctx.dev.info.supportsNax(),
            ctx.dev.info.max_buffer_bytes / (1024 * 1024 * 1024),
        },
    );
    try std.testing.expect(ctx.dev.info.has_unified_memory);
    try std.testing.expect(ctx.dev.info.max_buffer_bytes >= 1024 * 1024 * 1024);
}

test "gpu: embedTake & fused embedTakeTile (Qwen4 Seg-0 hc=4) 0-ULP bit-exact" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const V: i32 = 128;
    const H: i32 = 2048;
    const M: i32 = 12;
    const HC: u32 = 4;

    const table = try arena.allocTensor(&.{ V, H }, .bfloat16);
    const ids = try arena.allocTensor(&.{M}, .int32);
    const out = try arena.allocTensor(&.{ M, @as(i32, @intCast(HC)) * H }, .bfloat16);

    var rng: u64 = 0x1111_2222_3333_4444;
    const t_slice = table.hostSlice(u16).?;
    for (t_slice) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
    const id_slice = ids.hostSlice(i32).?;
    for (id_slice, 0..) |*id, i| id.* = @intCast((i * 17 + 5) % @as(usize, @intCast(V)));

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.embedTakeTile(ctx.dev, &ctx.pipelines, &enc, table, ids, out, HC);
    enc.end();
    _ = try cb.commitAndWait();

    const o_slice = out.hostSlice(u16).?;
    for (0..@intCast(M)) |m| {
        const row: usize = @intCast(id_slice[m]);
        for (0..HC) |c| {
            for (0..@intCast(H)) |h| {
                const exp = t_slice[row * @as(usize, @intCast(H)) + h];
                const got = o_slice[(m * HC + c) * @as(usize, @intCast(H)) + h];
                try std.testing.expectEqual(exp, got);
            }
        }
    }
}

test "gpu: rmsNorm (M=16, H=2048) accuracy & 0-ULP repeat determinism" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const M: i32 = 16;
    const H: i32 = 2048;
    const eps: f32 = 1e-6;

    const x = try arena.allocTensor(&.{ M, H }, .bfloat16);
    const w = try arena.allocTensor(&.{H}, .bfloat16);
    const y1 = try arena.allocTensor(&.{ M, H }, .bfloat16);
    const y2 = try arena.allocTensor(&.{ M, H }, .bfloat16);

    var rng: u64 = 0xabcd_ef01_2345_6789;
    for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -3.0, 3.0));
    for (w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));

    // Run twice to verify bit-for-bit repeat determinism.
    inline for (.{ y1, y2 }) |dst| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x, w, dst, eps);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const xs = x.hostSlice(u16).?;
    const ws = w.hostSlice(u16).?;
    const y1s = y1.hostSlice(u16).?;
    const y2s = y2.hostSlice(u16).?;
    try std.testing.expectEqualSlices(u16, y1s, y2s);

    var max_err: f32 = 0.0;
    for (0..@intCast(M)) |m| {
        var sum_sq: f64 = 0.0;
        for (0..@intCast(H)) |h| {
            const fv: f64 = qs.bf16ToF32(xs[m * @as(usize, @intCast(H)) + h]);
            sum_sq += fv * fv;
        }
        const inv: f32 = @floatCast(1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(H)) + eps));
        for (0..@intCast(H)) |h| {
            const idx = m * @as(usize, @intCast(H)) + h;
            const ref = qs.bf16ToF32(xs[idx]) * inv * qs.bf16ToF32(ws[h]);
            const got = qs.bf16ToF32(y1s[idx]);
            max_err = @max(max_err, @abs(ref - got));
        }
    }
    try std.testing.expect(max_err <= 0.03);
}

test "gpu: bf16GemmNt (DFlash2 conv shape M=12, K=2048, N=512) & determinism" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const M: i32 = 12;
    const K: i32 = 2048;
    const N: i32 = 512;

    const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
    const w = try arena.allocTensor(&.{ N, K }, .bfloat16);
    const y1 = try arena.allocTensor(&.{ M, N }, .bfloat16);
    const y2 = try arena.allocTensor(&.{ M, N }, .bfloat16);

    var rng: u64 = 0x55aa_1234_9988_7766;
    for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.25, 0.25));
    for (w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.25, 0.25));

    inline for (.{ y1, y2 }) |dst| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x, w, dst);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const xs = x.hostSlice(u16).?;
    const ws = w.hostSlice(u16).?;
    const y1s = y1.hostSlice(u16).?;
    const y2s = y2.hostSlice(u16).?;
    try std.testing.expectEqualSlices(u16, y1s, y2s);

    var max_err: f32 = 0.0;
    for (0..@intCast(M)) |m| {
        for (0..@intCast(N)) |n| {
            var acc: f64 = 0.0;
            for (0..@intCast(K)) |k| {
                acc += @as(f64, qs.bf16ToF32(xs[m * @as(usize, @intCast(K)) + k])) *
                    @as(f64, qs.bf16ToF32(ws[n * @as(usize, @intCast(K)) + k]));
            }
            const ref = qs.bf16ToF32(qs.f32ToBf16(@floatCast(acc)));
            const got = qs.bf16ToF32(y1s[m * @as(usize, @intCast(N)) + n]);
            max_err = @max(max_err, @abs(ref - got));
        }
    }
    try std.testing.expect(max_err <= 0.05);
}

test "gpu: q4G64Gemm (DFlash2 affine Q4-G64) exact parity & strict M=1 vs M=12 0-ULP row invariance" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const M: i32 = 12;
    const K: i32 = 256;
    const N: i32 = 64;
    const NG64: i32 = K / 64;

    const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
    const wq = try arena.allocTensor(&.{ N, K / 8 }, .uint32);
    const sc = try arena.allocTensor(&.{ N, NG64 }, .bfloat16);
    const bi = try arena.allocTensor(&.{ N, NG64 }, .bfloat16);
    const y_batch = try arena.allocTensor(&.{ M, N }, .bfloat16);
    const y_solo = try arena.allocTensor(&.{ 1, N }, .bfloat16);

    var rng: u64 = 0xfeed_face_cafebabe;
    for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (wq.hostSlice(u32).?) |*v| v.* = lcgNext(&rng);
    for (sc.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.01, 0.05));
    for (bi.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.3, 0.3));

    const x_row5 = try x.sliceDim0(5, 1);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.q4G64Gemm(ctx.dev, &ctx.pipelines, &enc, x, wq, sc, bi, y_batch);
    try qs.ops.q4G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_row5, wq, sc, bi, y_solo);
    enc.end();
    _ = try cb.commitAndWait();

    // Row 5 of M=12 MUST be 0-ULP bit-for-bit identical to solo M=1!
    const yb = y_batch.hostSlice(u16).?;
    const ys = y_solo.hostSlice(u16).?;
    const n_u: usize = @intCast(N);
    try std.testing.expectEqualSlices(u16, yb[5 * n_u .. 6 * n_u], ys[0..n_u]);

    // Check numerical accuracy vs CPU FP64 dequant reference.
    const xs = x.hostSlice(u16).?;
    const wqs = wq.hostSlice(u32).?;
    const scs = sc.hostSlice(u16).?;
    const bis = bi.hostSlice(u16).?;
    var max_err: f32 = 0.0;
    for (0..@intCast(M)) |m| {
        for (0..n_u) |n| {
            var acc: f64 = 0.0;
            for (0..@intCast(K)) |k| {
                const word = wqs[n * @as(usize, @intCast(K / 8)) + (k / 8)];
                const nib: f64 = @floatFromInt((word >> @intCast((k % 8) * 4)) & 0xf);
                const g = k / 64;
                const s: f64 = qs.bf16ToF32(scs[n * @as(usize, @intCast(NG64)) + g]);
                const b: f64 = qs.bf16ToF32(bis[n * @as(usize, @intCast(NG64)) + g]);
                const wv = nib * s + b;
                acc += @as(f64, qs.bf16ToF32(xs[m * @as(usize, @intCast(K)) + k])) * wv;
            }
            const got = qs.bf16ToF32(yb[m * n_u + n]);
            max_err = @max(max_err, @abs(@as(f32, @floatCast(acc)) - got));
        }
    }
    try std.testing.expect(max_err <= 0.1);
}

test "gpu: stridedSliceCopyBf16 & concatAxis2 0-ULP exact" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    // 1. Strided slice `[B=4, Q=5, H=64]` -> `[B*E_d=12, H=64]` starting at q_start=1, E_d=3.
    const src = try arena.allocTensor(&.{ 4, 5, 64 }, .bfloat16);
    const dst = try arena.allocTensor(&.{ 12, 64 }, .bfloat16);
    for (src.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast((i * 13 + 7) & 0xffff);

    // 2. Concat `[outer=2, a_dim=3, inner=8]` + `[outer=2, b_dim=5, inner=8]`.
    const ca = try arena.allocTensor(&.{ 2, 3, 8 }, .bfloat16);
    const cb_t = try arena.allocTensor(&.{ 2, 5, 8 }, .bfloat16);
    const co = try arena.allocTensor(&.{ 2, 8, 8 }, .bfloat16);
    for (ca.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(100 + i);
    for (cb_t.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(500 + i);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.stridedSliceCopyBf16(ctx.dev, &ctx.pipelines, &enc, src, dst, 4, 5, 1, 3, 64);
    try qs.ops.concatAxis2(ctx.dev, &ctx.pipelines, &enc, ca, cb_t, co, 2, 3, 5, 8);
    enc.end();
    _ = try cb.commitAndWait();

    const ss = src.hostSlice(u16).?;
    const ds = dst.hostSlice(u16).?;
    for (0..4) |b| {
        for (0..3) |e| {
            for (0..64) |h| {
                try std.testing.expectEqual(ss[(b * 5 + (1 + e)) * 64 + h], ds[(b * 3 + e) * 64 + h]);
            }
        }
    }

    const cas = ca.hostSlice(u16).?;
    const cbs = cb_t.hostSlice(u16).?;
    const cos = co.hostSlice(u16).?;
    for (0..2) |o| {
        for (0..8) |d| {
            for (0..8) |in_i| {
                const exp = if (d < 3) cas[(o * 3 + d) * 8 + in_i] else cbs[(o * 5 + (d - 3)) * 8 + in_i];
                try std.testing.expectEqual(exp, cos[(o * 8 + d) * 8 + in_i]);
            }
        }
    }
}

test "gpu: denseSdpaBf16 (GQA HQ=16, HKV=2, D=256 causal) parity" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const B: i32 = 1;
    const HQ: i32 = 16;
    const HKV: i32 = 2;
    const SQ: i32 = 4;
    const SK: i32 = 32;
    const D: i32 = 256;
    const scale: f32 = 1.0 / @sqrt(@as(f32, D));
    const causal_off: u32 = 28; // last 4 tokens of 32-token context

    const q = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const k = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const v = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const o = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);

    var rng: u64 = 0x1234_5678_9abc_def0;
    for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (k.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (v.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, o, scale, true, causal_off);
    enc.end();
    _ = try cb.commitAndWait();

    const qs_s = q.hostSlice(u16).?;
    const ks_s = k.hostSlice(u16).?;
    const vs_s = v.hostSlice(u16).?;
    const os_s = o.hostSlice(u16).?;

    var max_err: f32 = 0.0;
    for (0..@intCast(HQ)) |hq| {
        const hkv = hq / 8;
        for (0..@intCast(SQ)) |sq| {
            const max_k = @min(@as(usize, @intCast(SK)), causal_off + sq + 1);
            var scores: [32]f64 = undefined;
            var m_max: f64 = -std.math.inf(f64);
            for (0..max_k) |sk| {
                var dot: f64 = 0.0;
                for (0..@intCast(D)) |d| {
                    const qv: f64 = qs.bf16ToF32(qs_s[(hq * @as(usize, @intCast(SQ)) + sq) * 256 + d]);
                    const kv: f64 = qs.bf16ToF32(ks_s[(hkv * @as(usize, @intCast(SK)) + sk) * 256 + d]);
                    dot += qv * kv;
                }
                scores[sk] = dot * scale;
                if (scores[sk] > m_max) m_max = scores[sk];
            }
            var l_sum: f64 = 0.0;
            for (0..max_k) |sk| {
                scores[sk] = @exp(scores[sk] - m_max);
                l_sum += scores[sk];
            }
            for (0..@intCast(D)) |d| {
                var acc: f64 = 0.0;
                for (0..max_k) |sk| {
                    const vv: f64 = qs.bf16ToF32(vs_s[(hkv * @as(usize, @intCast(SK)) + sk) * 256 + d]);
                    acc += (scores[sk] / l_sum) * vv;
                }
                const got = qs.bf16ToF32(os_s[(hq * @as(usize, @intCast(SQ)) + sq) * 256 + d]);
                max_err = @max(max_err, @abs(@as(f32, @floatCast(acc)) - got));
            }
        }
    }
    try std.testing.expect(max_err <= 0.02);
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

    const desc: qs.custom_kernel.KernelDesc = .{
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
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatch(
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
    var gen = try qs.custom_kernel.generateSource(
        std.testing.allocator,
        desc,
        &.{ a, b },
        &.{out1},
        &.{.{ .name = "SCALE_INT", .value = .{ .int = 3 } }},
    );
    defer gen.deinit(std.testing.allocator);
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, .fast);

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
        const timing = try cb.commitAndWait();
        std.debug.print("[quicksilver] ReplayGraph GPU time: {d:.4} ms\n", .{timing.elapsedMs()});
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

test "gpu: Metal 4.0 NAX MetalPerformancePrimitives (mpp::tensor_ops::matmul2d)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!ctx.dev.info.supportsNax()) {
        std.debug.print("[quicksilver] Skipping NAX MPP test (Metal 4.0 / Apple9+ unavailable)\n", .{});
        return;
    }

    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    // 32x32x32 FP16/BF16 -> FP32 NAX matmul2d using Apple MetalPerformancePrimitives!
    const A = try arena.allocTensor(&.{ 32, 32 }, .float16);
    const B = try arena.allocTensor(&.{ 32, 32 }, .float16);
    const C = try arena.allocTensor(&.{ 32, 32 }, .float32);

    const a_h = A.hostSlice(f16).?;
    const b_h = B.hostSlice(f16).?;
    for (0..32) |r| {
        for (0..32) |c_idx| {
            a_h[r * 32 + c_idx] = if (r == c_idx) @as(f16, 2.0) else @as(f16, 0.0);
            b_h[r * 32 + c_idx] = @floatFromInt(r + c_idx + 1);
        }
    }

    const nax_msl =
        \\#include <metal_stdlib>
        \\#include <metal_tensor>
        \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        \\using namespace metal;
        \\using namespace mpp::tensor_ops;
        \\
        \\kernel void qs_nax_matmul32(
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

    const pso = ctx.pipelines.getOrCompile(ctx.dev, nax_msl, "qs_nax_matmul32", .fast) catch |err| {
        std.debug.print("[quicksilver] NAX compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    enc.setPipeline(pso);
    try enc.setTensor(A, 0);
    try enc.setTensor(B, 1);
    try enc.setTensor(C, 2);
    try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 128, 1, 1 });
    enc.end();
    const timing = try cb.commitAndWait();
    std.debug.print("[quicksilver] Native Metal 4.0 NAX matmul2d 32x32x32 PASS ({d:.4} ms)\n", .{timing.elapsedMs()});

    const c_f = C.hostSlice(f32).?;
    for (0..32) |r| {
        for (0..32) |c_idx| {
            const exp: f32 = 2.0 * @as(f32, @floatFromInt(r + c_idx + 1));
            try std.testing.expectApproxEqAbs(exp, c_f[r * 32 + c_idx], 1e-3);
        }
    }

    // Also verify high-M auto-dispatched NAX BF16 GEMM (`M=80, K=256, N=96` — both full 64x64 and edge tiles!).
    const M_nax: i32 = 80;
    const K_nax: i32 = 256;
    const N_nax: i32 = 96;
    const X = try arena.allocTensor(&.{ M_nax, K_nax }, .bfloat16);
    const W = try arena.allocTensor(&.{ N_nax, K_nax }, .bfloat16);
    const Y1 = try arena.allocTensor(&.{ M_nax, N_nax }, .bfloat16);
    const Y2 = try arena.allocTensor(&.{ M_nax, N_nax }, .bfloat16);
    var rng: u64 = 0x1122_3344_5566_7788;
    for (X.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.25, 0.25));
    for (W.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.25, 0.25));
    inline for (.{ Y1, Y2 }) |dst| {
        var cb_n = try ctx.beginCommandBuffer(true);
        var enc_n = try cb_n.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc_n, X, W, dst);
        enc_n.end();
        _ = try cb_n.commitAndWait();
    }
    const y1s = Y1.hostSlice(u16).?;
    const y2s = Y2.hostSlice(u16).?;
    try std.testing.expectEqualSlices(u16, y1s, y2s);
    const xs = X.hostSlice(u16).?;
    const ws = W.hostSlice(u16).?;
    var max_err: f32 = 0.0;
    for (0..@intCast(M_nax)) |m| {
        for (0..@intCast(N_nax)) |n| {
            var acc: f64 = 0.0;
            for (0..@intCast(K_nax)) |k| {
                acc += @as(f64, qs.bf16ToF32(xs[m * @as(usize, @intCast(K_nax)) + k])) *
                    @as(f64, qs.bf16ToF32(ws[n * @as(usize, @intCast(K_nax)) + k]));
            }
            const got = qs.bf16ToF32(y1s[m * @as(usize, @intCast(N_nax)) + n]);
            max_err = @max(max_err, @abs(@as(f32, @floatCast(acc)) - got));
        }
    }
    try std.testing.expect(max_err <= 0.15);
    std.debug.print("[quicksilver] NAX BF16 GEMM (80x256x96 full+edge tiles) PASS (max_err={d:.4}, 0-ULP repeat)\n", .{max_err});
}

test "gpu: drop-in quicksilver.mlx ABI + ext.Arena + ext.ReplayGraph auto-capture" {
    const m = qs.mlx;
    const ext = qs.ext;

    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const shape_tbl = [_]c_int{ 16, 64 };
    var tbl_data: [16 * 64]u16 = undefined;
    for (&tbl_data, 0..) |*v, i| v.* = ext.f32ToBf16(@as(f32, @floatFromInt((i % 19) + 1)) * 0.25);
    const tbl = m.mlx_array_new_data(@ptrCast(&tbl_data), &shape_tbl, 2, .bfloat16);
    defer _ = m.mlx_array_free(tbl);

    const id_vals = [_]i32{ 3, 7, 1, 15 };
    const shape_ids = [_]c_int{4};
    const ids = m.mlx_array_new_data(@ptrCast(&id_vals), &shape_ids, 1, .int32);
    defer _ = m.mlx_array_free(ids);

    var w_data: [64]u16 = undefined;
    for (&w_data) |*v| v.* = ext.f32ToBf16(1.0);
    const shape_w = [_]c_int{64};
    const w = m.mlx_array_new_data(@ptrCast(&w_data), &shape_w, 1, .bfloat16);
    defer _ = m.mlx_array_free(w);

    // Eager drop-in mlx_* call chain: take_axis -> fast_rms_norm -> add
    var emb = m.mlx_array_new();
    defer _ = m.mlx_array_free(emb);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_axis(&emb, tbl, ids, 0, s));

    var normed = m.mlx_array_new();
    defer _ = m.mlx_array_free(normed);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&normed, emb, w, 1e-6, s));

    var doubled = m.mlx_array_new();
    defer _ = m.mlx_array_free(doubled);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&doubled, normed, normed, s));

    const n_ptr = m.mlx_array_data_bfloat16(normed).?;
    const d_ptr = m.mlx_array_data_bfloat16(doubled).?;
    for (0..4 * 64) |i| {
        const nv = ext.bf16ToF32(n_ptr[i]);
        const dv = ext.bf16ToF32(d_ptr[i]);
        try std.testing.expectApproxEqAbs(nv * 2.0, dv, 0.05);
    }

    // Batched ext.Session + automatic ReplayGraph capture!
    const ctx = try m.getContext();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();
    var graph = ext.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();

    // Retained CB for `ActiveSession` so overwriting an `.owned_buf` array keeps its `MTLBuffer` alive until completion.
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    enc.attachRecorder(&graph);
    var sess: m.ActiveSession = .{ .ctx = ctx, .arena = &arena, .enc = &enc };
    const prev = m.beginSession(&sess);
    var s_emb = m.mlx_array_new();
    defer _ = m.mlx_array_free(s_emb);
    var s_norm = m.mlx_array_new();
    defer _ = m.mlx_array_free(s_norm);
    var s_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(s_out);
    {
        defer m.endSession(prev);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_axis(&s_emb, tbl, ids, 0, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&s_norm, s_emb, w, 1e-6, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&s_out, s_norm, s_norm, s));
    }
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqual(@as(usize, 3), graph.cmdCount());
    const so_ptr = m.mlx_array_data_bfloat16(s_out).?;
    try std.testing.expectEqualSlices(u16, d_ptr[0 .. 4 * 64], so_ptr[0 .. 4 * 64]);
}

test "gpu: ext.llm fused primitives (rmsNormResidual, swiglu, ropePagedKv + pagedGqa, moeRouteTopK, greedyArgmax, gdnStep, DoubleBufferedScheduler)" {
    const ext = qs.ext;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var sched = try ext.DoubleBufferedScheduler.init(ctx.dev, 16 * 1024 * 1024);
    defer sched.deinit();

    // 1. Test rmsNormResidual + fusedSwiglu + moeRouteTopK + greedyArgmax + gdnStep + KvPool + pagedGqa!
    const ticket = try sched.beginRound();
    const arena = ticket.arena;

    // rmsNormResidual (M=4, H=256)
    const x = try arena.allocTensor(&.{ 4, 256 }, .bfloat16);
    const res = try arena.allocTensor(&.{ 4, 256 }, .bfloat16);
    const nw = try arena.allocTensor(&.{256}, .bfloat16);
    const x_out = try arena.allocTensor(&.{ 4, 256 }, .bfloat16);
    const normed = try arena.allocTensor(&.{ 4, 256 }, .bfloat16);
    for (x.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((i % 7) + 1)) * 0.25);
    for (res.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(0.5);
    for (nw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(1.0);

    // fusedSwiglu (M=4, 2*I=128 -> I=64)
    const gu = try arena.allocTensor(&.{ 4, 128 }, .bfloat16);
    const act = try arena.allocTensor(&.{ 4, 64 }, .bfloat16);
    for (gu.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(if ((i % 128) < 64) 1.0 else 2.0);

    // moeRouteTopK (M=2, E=16, K=4)
    const moe_logits = try arena.allocTensor(&.{ 2, 16 }, .bfloat16);
    const moe_ids = try arena.allocTensor(&.{ 2, 4 }, .int32);
    const moe_w = try arena.allocTensor(&.{ 2, 4 }, .float32);
    const ml_s = moe_logits.hostSlice(u16).?;
    for (0..2) |m_i| {
        for (0..16) |e_i| {
            // Make experts 11, 3, 15, 7 the strict top-4!
            const sc: f32 = if (e_i == 11) 9.0 else if (e_i == 3) 7.0 else if (e_i == 15) 5.0 else if (e_i == 7) 4.0 else 0.1;
            ml_s[m_i * 16 + e_i] = qs.f32ToBf16(sc);
        }
    }

    // greedyArgmax (B=2, V=1024) with exact tie at indices 100 and 500 -> MUST pick 100!
    const lm_logits = try arena.allocTensor(&.{ 2, 1024 }, .bfloat16);
    const arg_ids = try arena.allocTensor(&.{2}, .int32);
    const arg_vals = try arena.allocTensor(&.{2}, .float32);
    for (lm_logits.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(-1.0);
    lm_logits.hostSlice(u16).?[100] = qs.f32ToBf16(6.5);
    lm_logits.hostSlice(u16).?[500] = qs.f32ToBf16(6.5);
    lm_logits.hostSlice(u16).?[1024 + 777] = qs.f32ToBf16(8.0);

    // KvPool + ropePagedKvAppend + pagedGqaAttention (B=1, SQ=2, HQ=4, HKV=2, D=64, page_size=16)
    var kv_pool = try ext.KvPool.init(std.testing.allocator, ctx.dev, .{
        .num_layers = 1,
        .num_pages = 4,
        .page_size = 16,
        .num_kv_heads = 2,
        .head_dim = 64,
    });
    defer kv_pool.deinit();
    const p0 = try kv_pool.allocPage();
    try std.testing.expectEqual(@as(u32, 0), p0);
    // Double-free guard check on a second page.
    const p1 = try kv_pool.allocPage();
    try kv_pool.freePage(p1);
    try std.testing.expectError(qs.Error.UnsupportedOperation, kv_pool.freePage(p1));

    const qkv = try arena.allocTensor(&.{ 2, (4 + 4) * 64 }, .bfloat16);
    for (qkv.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((i % 13) + 1)) * 0.1);
    const pos = try arena.allocTensor(&.{2}, .int32);
    pos.hostSlice(i32).?[0] = 0;
    pos.hostSlice(i32).?[1] = 1;
    const slots = try arena.allocTensor(&.{2}, .int32);
    slots.hostSlice(i32).?[0] = 0;
    slots.hostSlice(i32).?[1] = 1;
    const q_rot = try arena.allocTensor(&.{ 1, 2, 4, 64 }, .bfloat16);
    const bt = try arena.allocTensor(&.{ 1, 4 }, .int32);
    bt.hostSlice(i32).?[0] = 0;
    bt.hostSlice(i32).?[1] = -1;
    bt.hostSlice(i32).?[2] = -1;
    bt.hostSlice(i32).?[3] = -1;
    const seq_lens = try arena.allocTensor(&.{1}, .int32);
    seq_lens.hostSlice(i32).?[0] = 2;
    const attn_out = try arena.allocTensor(&.{ 1, 2, 4, 64 }, .bfloat16);

    // gdnStep (B=1, H=2, DK=32, DV=32)
    const gq = try arena.allocTensor(&.{ 1, 2, 32 }, .bfloat16);
    const gk = try arena.allocTensor(&.{ 1, 2, 32 }, .bfloat16);
    const gv = try arena.allocTensor(&.{ 1, 2, 32 }, .bfloat16);
    const gdec = try arena.allocTensor(&.{ 1, 2 }, .float32);
    const gbeta = try arena.allocTensor(&.{ 1, 2 }, .float32);
    const gstate = try arena.allocTensor(&.{ 1, 2, 32, 32 }, .float32);
    const gout = try arena.allocTensor(&.{ 1, 2, 32 }, .bfloat16);
    for (gq.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(1.0);
    for (gk.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(0.25);
    for (gv.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(2.0);
    for (gdec.hostSlice(f32).?) |*v| v.* = 0.5;
    for (gbeta.hostSlice(f32).?) |*v| v.* = 1.0;
    @memset(gstate.hostSlice(f32).?, 0.0);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x, res, nw, x_out, normed, 1e-6);
    try ext.llm.fusedSwiglu(ctx.dev, &ctx.pipelines, &enc, gu, act);
    try ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, moe_logits, null, moe_ids, moe_w, .{ .top_k = 4 });
    try ext.llm.greedyArgmax(ctx.dev, &ctx.pipelines, &enc, lm_logits, arg_ids, arg_vals);
    try ext.llm.ropePagedKvAppend(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        qkv,
        null,
        null,
        pos,
        slots,
        q_rot,
        try kv_pool.kFlatTensor(0),
        try kv_pool.vFlatTensor(0),
        .{ .hq = 4, .hkv = 2, .head_dim = 64, .rope_dims = 64 },
    );
    enc.memoryBarrierBuffers();
    try ext.llm.pagedGqaAttention(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        q_rot,
        try kv_pool.kTensor(0),
        try kv_pool.vTensor(0),
        bt,
        seq_lens,
        attn_out,
        .{ .page_size = 16, .scale = 1.0 / 8.0, .is_causal = true },
    );
    try ext.llm.gdnStep(ctx.dev, &ctx.pipelines, &enc, gq, gk, gv, gdec, gbeta, gstate, gout);
    enc.end();
    try cb.signalSharedEvent(ticket.event, ticket.signal_value);
    try sched.submitAsync(ticket, &cb);
    _ = try sched.waitSlot(ticket.slot);

    // Verify outputs!
    // rmsNormResidual: x_out[0] = x[0] + res[0] = 0.25 + 0.5 = 0.75; normed[0] finite & positive.
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), qs.bf16ToF32(x_out.hostSlice(u16).?[0]), 0.02);
    const norm0 = qs.bf16ToF32(normed.hostSlice(u16).?[0]);
    try std.testing.expect(std.math.isFinite(norm0) and norm0 > 0.0);
    // SwiGLU(1.0) * 2.0 = (1 / (1 + e^-1)) * 2 = 1.4621
    try std.testing.expectApproxEqAbs(@as(f32, 1.4621), qs.bf16ToF32(act.hostSlice(u16).?[0]), 0.03);
    // MoE Top-4 strict order: [11, 3, 15, 7]
    const ids_s = moe_ids.hostSlice(i32).?;
    try std.testing.expectEqual(@as(i32, 11), ids_s[0]);
    try std.testing.expectEqual(@as(i32, 3), ids_s[1]);
    try std.testing.expectEqual(@as(i32, 15), ids_s[2]);
    try std.testing.expectEqual(@as(i32, 7), ids_s[3]);
    // Greedy argmax tie-break: row 0 -> 100 (NOT 500!), row 1 -> 777
    try std.testing.expectEqual(@as(i32, 100), arg_ids.hostSlice(i32).?[0]);
    try std.testing.expectEqual(@as(i32, 777), arg_ids.hostSlice(i32).?[1]);
    // GDN step: S starts 0 -> S += 0.25 * 2.0 = 0.5 -> out = sum_{32}(0.5 * 1.0) = 16.0
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), qs.bf16ToF32(gout.hostSlice(u16).?[0]), 0.1);
    // Paged GQA attention output is finite & non-zero (strictly rejects NaN!)
    const attn0 = qs.bf16ToF32(attn_out.hostSlice(u16).?[0]);
    try std.testing.expect(std.math.isFinite(attn0) and attn0 != 0.0);
}

test "gpu: denseSdpaSplitKBf16 parity vs denseSdpaBf16 + strided KV + 0-ULP repeat determinism" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try qs.Arena.init(ctx.dev, 64 * 1024 * 1024);
    defer arena.deinit();

    const B: i32 = 1;
    const HQ: i32 = 16;
    const HKV: i32 = 2;
    const SQ: i32 = 8;
    const SK: i32 = 512;
    const SK_CAP: i32 = 1024;
    const D: i32 = 256;
    const n_splits: u32 = 16;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    const q = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const k_backing = try arena.allocTensor(&.{ B, HKV, SK_CAP, D }, .bfloat16);
    const v_backing = try arena.allocTensor(&.{ B, HKV, SK_CAP, D }, .bfloat16);
    const out_ref = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const out_sk1 = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const out_sk2 = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const pm = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits) }, .float32);
    const pl = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits) }, .float32);
    const po = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits), D }, .float32);

    // Deterministic synthetic Q/K/V data (non-trivial values across all heads and KV positions).
    for (q.hostSlice(u16).?, 0..) |*x, i| {
        const v: f32 = @sin(@as(f32, @floatFromInt(i % 257)) * 0.07) * 0.8;
        x.* = qs.f32ToBf16(v);
    }
    for (k_backing.hostSlice(u16).?, 0..) |*x, i| {
        const v: f32 = @cos(@as(f32, @floatFromInt(i % 311)) * 0.05) * 0.8;
        x.* = qs.f32ToBf16(v);
    }
    for (v_backing.hostSlice(u16).?, 0..) |*x, i| {
        const v: f32 = @sin(@as(f32, @floatFromInt(i % 197)) * 0.09) * 0.5;
        x.* = qs.f32ToBf16(v);
    }

    // Strided K/V views slicing first SK=512 positions out of SK_CAP=1024 KV cache buffer!
    var k_view = k_backing;
    k_view.shape[2] = SK;
    var v_view = v_backing;
    v_view.shape[2] = SK;

    for ([_]bool{ true, false }) |is_causal| {
        const causal_off: u32 = if (is_causal) @intCast(SK - SQ) else 0;
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q, k_view, v_view, out_ref, scale, is_causal, causal_off);
        try qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k_view, v_view, pm, pl, po, out_sk1, scale, is_causal, causal_off, n_splits);
        try qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k_view, v_view, pm, pl, po, out_sk2, scale, is_causal, causal_off, n_splits);
        enc.end();
        _ = try cb.commitAndWait();

        const ref_s = out_ref.hostSlice(u16).?;
        const sk1_s = out_sk1.hostSlice(u16).?;
        const sk2_s = out_sk2.hostSlice(u16).?;

        // 1. Strict 0-ULP bit-for-bit repeat determinism between split-K runs!
        try std.testing.expectEqualSlices(u16, sk1_s, sk2_s);

        // 2. Parity against single-stage reference (`denseSdpaBf16`) within bf16 rounding tolerance.
        var max_diff: f32 = 0.0;
        for (ref_s, sk1_s) |rv, sv| {
            const rf = qs.bf16ToF32(rv);
            const sf = qs.bf16ToF32(sv);
            try std.testing.expect(std.math.isFinite(sf));
            const d = @abs(rf - sf);
            if (d > max_diff) max_diff = d;
        }
        try std.testing.expect(max_diff <= 0.015);
    }
}

test "gpu: Lane D1 (16-entry epoch ring, NativeDirectSession, NativeGraph, mlx_slice_update_inplace, TinyConstRing, takeAxisVec16Bf16)" {
    const m = qs.mlx;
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
    const ple_sh = [_]c_int{ 16, 4, 256 };
    const ple_n = 16 * 4 * 256;
    const ple_host = try std.testing.allocator.alloc(u16, ple_n);
    defer std.testing.allocator.free(ple_host);
    for (ple_host, 0..) |*v, idx| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((idx % 251) + 1)) * 0.125);
    const ple_tbl = m.mlx_array_new_data(@ptrCast(ple_host.ptr), &ple_sh, 3, .bfloat16);
    defer _ = m.mlx_array_free(ple_tbl);

    const ids_i32_vals = [_]i32{ 0, 5, -1, 12 }; // -1 wraps to 15
    const ids_sh = [_]c_int{4};
    const ids_i32 = m.mlx_array_new_data(@ptrCast(&ids_i32_vals), &ids_sh, 1, .int32);
    defer _ = m.mlx_array_free(ids_i32);

    const ids_u32_vals = [_]u32{ 0, 5, 15, 12 };
    const ids_u32 = m.mlx_array_new_data(@ptrCast(&ids_u32_vals), &ids_sh, 1, .uint32);
    defer _ = m.mlx_array_free(ids_u32);

    var ple_out_i = m.mlx_array_new();
    defer _ = m.mlx_array_free(ple_out_i);
    var ple_out_u = m.mlx_array_new();
    defer _ = m.mlx_array_free(ple_out_u);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_axis(&ple_out_i, ple_tbl, ids_i32, 0, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_axis(&ple_out_u, ple_tbl, ids_u32, 0, s));

    const pi = m.mlx_array_data_bfloat16(ple_out_i).?;
    const pu = m.mlx_array_data_bfloat16(ple_out_u).?;
    try std.testing.expectEqualSlices(u16, pi[0 .. 4 * 4 * 256], pu[0 .. 4 * 4 * 256]);
    for (ids_u32_vals, 0..) |row_u, m_i| {
        const exp_row = ple_host[row_u * 4 * 256 ..][0 .. 4 * 256];
        const got_row = pi[m_i * 4 * 256 ..][0 .. 4 * 256];
        try std.testing.expectEqualSlices(u16, exp_row, got_row);
    }

    // 3. Fast in-place slice update (`mlx_slice_update_inplace`): 4D KV cache `[1, 2, 32, 256]` bf16.
    const kv_sh = [_]c_int{ 1, 2, 32, 256 };
    var kv_cache = m.mlx_array_new();
    defer _ = m.mlx_array_free(kv_cache);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&kv_cache, &kv_sh, 4, .bfloat16, s));
    const kv_buf_before = (try m.asTensor(kv_cache)).mtl_buf;

    const upd_sh = [_]c_int{ 1, 2, 3, 256 };
    const upd_host = try std.testing.allocator.alloc(u16, 2 * 3 * 256);
    defer std.testing.allocator.free(upd_host);
    for (upd_host, 0..) |*v, idx| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((idx % 97) + 1)) * 0.5);
    const upd_arr = m.mlx_array_new_data(@ptrCast(upd_host.ptr), &upd_sh, 4, .bfloat16);
    defer _ = m.mlx_array_free(upd_arr);

    const st4 = [_]c_int{ 0, 0, 10, 0 };
    const sp4 = [_]c_int{ 1, 2, 13, 256 };
    const sr4 = [_]c_int{ 1, 1, 1, 1 };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(kv_cache, upd_arr, &st4, 4, &sp4, 4, &sr4, 4, s));
    // Must mutate the exact same underlying GPU buffer in place!
    try std.testing.expectEqual(kv_buf_before, (try m.asTensor(kv_cache)).mtl_buf);
    const kv_ptr = m.mlx_array_data_bfloat16(kv_cache).?;
    for (0..2) |h| {
        for (0..32) |t_i| {
            const dst_row = kv_ptr[(h * 32 + t_i) * 256 ..][0..256];
            if (t_i >= 10 and t_i < 13) {
                const exp_row = upd_host[(h * 3 + (t_i - 10)) * 256 ..][0..256];
                try std.testing.expectEqualSlices(u16, exp_row, dst_row);
            } else {
                for (dst_row) |elem| try std.testing.expectEqual(@as(u16, 0), elem);
            }
        }
    }

    // 4. NativeDirectSession + 16-entry Epoch Ring wrap-around (18 async sessions) + targeted waitForEpoch.
    const vec_sh = [_]c_int{ 4, 256 };
    var a_host: [4 * 256]u16 = undefined;
    for (&a_host, 0..) |*v, idx| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((idx % 31) + 1)) * 0.25);
    const a_arr = m.mlx_array_new_data(@ptrCast(&a_host), &vec_sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(a_arr);

    var ep_first: u64 = 0;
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
            try std.testing.expectApproxEqAbs(
                qs.bf16ToF32(a_host[0]) * 2.0,
                qs.bf16ToF32(m.mlx_array_data_bfloat16(first_out).?[0]),
                0.02,
            );
        }
    }
    try m.syncAll();

    // 5. Record-only NativeGraph (concurrent scheduling + arena compaction + live dynamic patch bindings).
    const w_sh = [_]c_int{256};
    var w_host: [256]u16 = undefined;
    for (&w_host) |*v| v.* = qs.f32ToBf16(1.0);
    const w_arr = m.mlx_array_new_data(@ptrCast(&w_host), &w_sh, 1, .bfloat16);
    defer _ = m.mlx_array_free(w_arr);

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
    var b_host: [4 * 256]u16 = undefined;
    for (&b_host, 0..) |*v, idx| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((idx % 17) + 2)) * 0.5);
    const b_arr = m.mlx_array_new_data(@ptrCast(&b_host), &vec_sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(b_arr);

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
}

fn bf16Ordered(bits: u16) i32 {
    const b: i32 = @intCast(bits);
    return if ((bits & 0x8000) != 0) -(b & 0x7fff) else b;
}

fn bf16UlpDiff(a: u16, b: u16) u32 {
    const da = bf16Ordered(a);
    const db = bf16Ordered(b);
    return @intCast(@abs(da - db));
}

test "gpu: q2G64Gemm (DFlash2 affine Q2-G64) parity vs qs_qmm_affine_gen_bf16 & strict M=1/4/7/8 0-ULP row invariance" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const M: i32 = 8;
    const K: i32 = 256;
    const N: i32 = 83; // non-multiple of 16 and 32 -> exercises partial tiles on both BM=4 and BM=8
    const NG64: i32 = K / 64;
    const n_u: usize = @intCast(N);

    const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
    const wq = try arena.allocTensor(&.{ N, K / 16 }, .uint32);
    const sc = try arena.allocTensor(&.{ N, NG64 }, .bfloat16);
    const bi = try arena.allocTensor(&.{ N, NG64 }, .bfloat16);

    const y_m8 = try arena.allocTensor(&.{ 8, N }, .bfloat16);
    const y_m7 = try arena.allocTensor(&.{ 7, N }, .bfloat16);
    const y_m4 = try arena.allocTensor(&.{ 4, N }, .bfloat16);
    const y_r0 = try arena.allocTensor(&.{ 1, N }, .bfloat16);
    const y_r3 = try arena.allocTensor(&.{ 1, N }, .bfloat16);
    const y_r6 = try arena.allocTensor(&.{ 1, N }, .bfloat16);
    const y_r7 = try arena.allocTensor(&.{ 1, N }, .bfloat16);
    const y_gen = try arena.allocTensor(&.{ M, N }, .bfloat16);

    var rng: u64 = 0x2222_cafe_beef_9911;
    for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (wq.hostSlice(u32).?) |*v| v.* = lcgNext(&rng);
    for (sc.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.02, 0.08));
    for (bi.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.3, 0.3));

    const x_m7 = try x.sliceDim0(0, 7);
    const x_m4 = try x.sliceDim0(0, 4);
    const x_r0 = try x.sliceDim0(0, 1);
    const x_r3 = try x.sliceDim0(3, 1);
    const x_r6 = try x.sliceDim0(6, 1);
    const x_r7 = try x.sliceDim0(7, 1);

    const QsGatherMmParams = extern struct {
        M: u32,
        N: u32,
        K: u32,
        E: u32,
        lhs_rows: u32,
        has_lhs_idx: u32,
        has_rhs_idx: u32,
        transpose_w: u32,
        group_size: u32,
        bits: u32,
        lhs_is_u32: u32,
        rhs_is_u32: u32,
    };
    const gen_params: QsGatherMmParams = .{
        .M = @intCast(M),
        .N = @intCast(N),
        .K = @intCast(K),
        .E = 1,
        .lhs_rows = @intCast(M),
        .has_lhs_idx = 0,
        .has_rhs_idx = 0,
        .transpose_w = 1,
        .group_size = 64,
        .bits = 2,
        .lhs_is_u32 = 0,
        .rhs_is_u32 = 0,
    };
    const gen_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "qs_qmm_affine_gen_bf16",
        .msl_source = qs.mlx.ELEM_OPS_MSL,
        .math_mode = .precise,
    });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x, wq, sc, bi, y_m8);
    try qs.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_m7, wq, sc, bi, y_m7);
    try qs.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_m4, wq, sc, bi, y_m4);
    try qs.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_r0, wq, sc, bi, y_r0);
    try qs.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_r3, wq, sc, bi, y_r3);
    try qs.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_r6, wq, sc, bi, y_r6);
    try qs.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_r7, wq, sc, bi, y_r7);

    enc.setPipeline(gen_pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(wq, 1);
    try enc.setTensorReadOnly(sc, 2);
    try enc.setTensorReadOnly(bi, 3);
    try enc.setTensor(y_gen, 4);
    try enc.setValue(QsGatherMmParams, &gen_params, 5);
    try enc.dispatchThreadgroups(.{ @intCast(M), (@as(u32, @intCast(N)) + 7) / 8, 1 }, .{ 64, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();

    // Strict 0-ULP bit-for-bit row invariance across M=1, M=4 (BM=4), M=7 (BM=8 partial), M=8 (BM=8 full).
    const ym8 = y_m8.hostSlice(u16).?;
    const ym7 = y_m7.hostSlice(u16).?;
    const ym4 = y_m4.hostSlice(u16).?;
    try std.testing.expectEqualSlices(u16, ym8[0 .. 7 * n_u], ym7[0 .. 7 * n_u]);
    try std.testing.expectEqualSlices(u16, ym8[0 .. 4 * n_u], ym4[0 .. 4 * n_u]);
    try std.testing.expectEqualSlices(u16, ym8[0 * n_u .. 1 * n_u], y_r0.hostSlice(u16).?[0..n_u]);
    try std.testing.expectEqualSlices(u16, ym8[3 * n_u .. 4 * n_u], y_r3.hostSlice(u16).?[0..n_u]);
    try std.testing.expectEqualSlices(u16, ym8[6 * n_u .. 7 * n_u], y_r6.hostSlice(u16).?[0..n_u]);
    try std.testing.expectEqualSlices(u16, ym8[7 * n_u .. 8 * n_u], y_r7.hostSlice(u16).?[0..n_u]);

    // Parity vs qs_qmm_affine_gen_bf16 (within 1 ULP BF16 for non-cancelling values & tiny abs error)
    // and vs CPU FP64 dequant reference.
    const yg = y_gen.hostSlice(u16).?;
    const xs = x.hostSlice(u16).?;
    const wqs = wq.hostSlice(u32).?;
    const scs = sc.hostSlice(u16).?;
    const bis = bi.hostSlice(u16).?;
    var max_err_fp64: f32 = 0.0;
    var max_err_gen: f32 = 0.0;
    for (0..@intCast(M)) |m| {
        for (0..n_u) |n| {
            var acc: f64 = 0.0;
            for (0..@intCast(K)) |k| {
                const word = wqs[n * @as(usize, @intCast(K / 16)) + (k / 16)];
                const q: f64 = @floatFromInt((word >> @intCast((k % 16) * 2)) & 0x3);
                const g = k / 64;
                const s_val: f64 = qs.bf16ToF32(scs[n * @as(usize, @intCast(NG64)) + g]);
                const b_val: f64 = qs.bf16ToF32(bis[n * @as(usize, @intCast(NG64)) + g]);
                acc += @as(f64, qs.bf16ToF32(xs[m * @as(usize, @intCast(K)) + k])) * (q * s_val + b_val);
            }
            const got_u16 = ym8[m * n_u + n];
            const gen_u16 = yg[m * n_u + n];
            const got = qs.bf16ToF32(got_u16);
            const gen_f = qs.bf16ToF32(gen_u16);
            max_err_fp64 = @max(max_err_fp64, @abs(@as(f32, @floatCast(acc)) - got));
            max_err_gen = @max(max_err_gen, @abs(gen_f - got));
            if (@abs(gen_f) >= 0.01) {
                try std.testing.expect(bf16UlpDiff(got_u16, gen_u16) <= 1);
            }
        }
    }
    try std.testing.expect(max_err_fp64 <= 0.05);
    try std.testing.expect(max_err_gen <= 0.02);

    // Verify `mlx_quantized_matmul` with group_size=64, bits=2 routes to `q2G64Gemm` 0-ULP identically.
    const m_api = qs.mlx;
    const s = m_api.mlx_default_gpu_stream_new();
    const x_sh = [_]c_int{ M, K };
    const w_sh = [_]c_int{ N, K / 16 };
    const sb_sh = [_]c_int{ N, NG64 };
    const ax = m_api.mlx_array_new_data(@ptrCast(xs.ptr), &x_sh, 2, .bfloat16);
    defer _ = m_api.mlx_array_free(ax);
    const aw = m_api.mlx_array_new_data(@ptrCast(wqs.ptr), &w_sh, 2, .uint32);
    defer _ = m_api.mlx_array_free(aw);
    const asc = m_api.mlx_array_new_data(@ptrCast(scs.ptr), &sb_sh, 2, .bfloat16);
    defer _ = m_api.mlx_array_free(asc);
    const abi = m_api.mlx_array_new_data(@ptrCast(bis.ptr), &sb_sh, 2, .bfloat16);
    defer _ = m_api.mlx_array_free(abi);
    var aout = m_api.mlx_array_new();
    defer _ = m_api.mlx_array_free(aout);
    try std.testing.expectEqual(
        @as(c_int, 0),
        m_api.mlx_quantized_matmul(&aout, ax, aw, asc, abi, true, m_api.mlx_optional_int.some(64), m_api.mlx_optional_int.some(2), "affine", s),
    );
    const mlx_out = m_api.mlx_array_data_bfloat16(aout).?[0 .. @as(usize, @intCast(M)) * n_u];
    try std.testing.expectEqualSlices(u16, ym8[0 .. @as(usize, @intCast(M)) * n_u], mlx_out);
}

test "gpu: bf16GemmNt & bf16GemmNn BM=8 exact parity & strict M=1 vs M=5 vs M=8 0-ULP row invariance" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    // Test both K=256 (K%64==0, 4x-unrolled NN) and K=40 (K%8==0, K%64!=0) with non-multiple-of-8 N=37.
    inline for (.{ 256, 40 }) |K_val| {
        const M: i32 = 8;
        const K: i32 = K_val;
        const N: i32 = 37;
        const n_u: usize = @intCast(N);
        const k_u: usize = @intCast(K);

        const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w_nt = try arena.allocTensor(&.{ N, K }, .bfloat16);
        const w_nn = try arena.allocTensor(&.{ K, N }, .bfloat16);

        var rng: u64 = 0x7711_aa22_cc33_ee44 ^ @as(u64, @intCast(K_val));
        for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.35, 0.35));
        for (w_nt.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.35, 0.35));
        // Mirror w_nn[k, n] = w_nt[n, k] so NT and NN compute the same mathematical matrix product.
        const w_nt_s = w_nt.hostSlice(u16).?;
        const w_nn_s = w_nn.hostSlice(u16).?;
        for (0..k_u) |k| {
            for (0..n_u) |n| {
                w_nn_s[k * n_u + n] = w_nt_s[n * k_u + k];
            }
        }

        const x_m5 = try x.sliceDim0(0, 5);
        const x_r0 = try x.sliceDim0(0, 1);
        const x_r4 = try x.sliceDim0(4, 1);
        const x_r7 = try x.sliceDim0(7, 1);

        const y_nt_m8 = try arena.allocTensor(&.{ 8, N }, .bfloat16);
        const y_nt_m5 = try arena.allocTensor(&.{ 5, N }, .bfloat16);
        const y_nt_r0 = try arena.allocTensor(&.{ 1, N }, .bfloat16);
        const y_nt_r4 = try arena.allocTensor(&.{ 1, N }, .bfloat16);
        const y_nt_r7 = try arena.allocTensor(&.{ 1, N }, .bfloat16);

        const y_nn_m8 = try arena.allocTensor(&.{ 8, N }, .bfloat16);
        const y_nn_m5 = try arena.allocTensor(&.{ 5, N }, .bfloat16);
        const y_nn_r0 = try arena.allocTensor(&.{ 1, N }, .bfloat16);
        const y_nn_r4 = try arena.allocTensor(&.{ 1, N }, .bfloat16);
        const y_nn_r7 = try arena.allocTensor(&.{ 1, N }, .bfloat16);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x, w_nt, y_nt_m8);
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_m5, w_nt, y_nt_m5);
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_r0, w_nt, y_nt_r0);
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_r4, w_nt, y_nt_r4);
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_r7, w_nt, y_nt_r7);

        try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x, w_nn, y_nn_m8);
        try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x_m5, w_nn, y_nn_m5);
        try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x_r0, w_nn, y_nn_r0);
        try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x_r4, w_nn, y_nn_r4);
        try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x_r7, w_nn, y_nn_r7);
        enc.end();
        _ = try cb.commitAndWait();

        // Exact 0-ULP bit-for-bit row invariance across M=1, M=5, M=8 for BOTH NT and NN!
        const nt8 = y_nt_m8.hostSlice(u16).?;
        const nt5 = y_nt_m5.hostSlice(u16).?;
        try std.testing.expectEqualSlices(u16, nt8[0 .. 5 * n_u], nt5[0 .. 5 * n_u]);
        try std.testing.expectEqualSlices(u16, nt8[0 * n_u .. 1 * n_u], y_nt_r0.hostSlice(u16).?[0..n_u]);
        try std.testing.expectEqualSlices(u16, nt8[4 * n_u .. 5 * n_u], y_nt_r4.hostSlice(u16).?[0..n_u]);
        try std.testing.expectEqualSlices(u16, nt8[7 * n_u .. 8 * n_u], y_nt_r7.hostSlice(u16).?[0..n_u]);

        const nn8 = y_nn_m8.hostSlice(u16).?;
        const nn5 = y_nn_m5.hostSlice(u16).?;
        try std.testing.expectEqualSlices(u16, nn8[0 .. 5 * n_u], nn5[0 .. 5 * n_u]);
        try std.testing.expectEqualSlices(u16, nn8[0 * n_u .. 1 * n_u], y_nn_r0.hostSlice(u16).?[0..n_u]);
        try std.testing.expectEqualSlices(u16, nn8[4 * n_u .. 5 * n_u], y_nn_r4.hostSlice(u16).?[0..n_u]);
        try std.testing.expectEqualSlices(u16, nn8[7 * n_u .. 8 * n_u], y_nn_r7.hostSlice(u16).?[0..n_u]);

        // Numerical accuracy vs CPU FP64 reference.
        const xs = x.hostSlice(u16).?;
        var max_nt_err: f32 = 0.0;
        var max_nn_err: f32 = 0.0;
        for (0..@intCast(M)) |m| {
            for (0..n_u) |n| {
                var acc: f64 = 0.0;
                for (0..k_u) |k| {
                    acc += @as(f64, qs.bf16ToF32(xs[m * k_u + k])) *
                        @as(f64, qs.bf16ToF32(w_nt_s[n * k_u + k]));
                }
                const ref = qs.bf16ToF32(qs.f32ToBf16(@floatCast(acc)));
                max_nt_err = @max(max_nt_err, @abs(ref - qs.bf16ToF32(nt8[m * n_u + n])));
                max_nn_err = @max(max_nn_err, @abs(ref - qs.bf16ToF32(nn8[m * n_u + n])));
            }
        }
        try std.testing.expect(max_nt_err <= 0.03);
        try std.testing.expect(max_nn_err <= 0.03);
    }
}

test "gpu: mlx_async_eval coalescing preserves exact host readback flush semantics" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    const sh = [_]c_int{ 4, 64 };
    var a_host: [4 * 64]u16 = undefined;
    for (&a_host, 0..) |*v, idx| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((idx % 13) + 1)) * 0.25);
    const a_arr = m.mlx_array_new_data(@ptrCast(&a_host), &sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(a_arr);

    var cur = m.mlx_array_new();
    defer _ = m.mlx_array_free(cur);
    _ = m.mlx_array_set(&cur, a_arr);

    // 6 dispatches (< default 32 threshold) with mlx_async_eval after every op:
    // coalesced into open CB, then auto-flushed cleanly on host readback.
    for (0..6) |_| {
        var next = m.mlx_array_new();
        defer _ = m.mlx_array_free(next);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&next, cur, a_arr, s));
        const vec = m.mlx_vector_array_new_value(next);
        defer _ = m.mlx_vector_array_free(vec);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_async_eval(vec));
        _ = m.mlx_array_set(&cur, next);
    }

    const got = m.mlx_array_data_bfloat16(cur).?[0 .. 4 * 64];
    for (0 .. 4 * 64) |idx| {
        const expected = qs.bf16ToF32(a_host[idx]) * 7.0;
        try std.testing.expectApproxEqAbs(expected, qs.bf16ToF32(got[idx]), 0.05);
    }
}

test "gpu: Wave 3B ConcurrentBarrierTracker RAW/WAW/WAR + concatAxis vec16 + mlx_full/mlx_pad + ensureHostReadable 0-ULP vs serial" {
    const m = qs.mlx;
    defer m.setConcurrentEncoderOverride(null);
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const sh = [_]c_int{ 4, 64 };
    const n_elems = 4 * 64;
    var x_host: [n_elems]u16 = undefined;
    var y_host: [n_elems]u16 = undefined;
    var w_host: [64]u16 = undefined;
    var rng: u64 = 0x3b11_9988_7766_5544;
    for (&x_host) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
    for (&y_host) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
    for (&w_host) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));

    const x_arr = m.mlx_array_new_data(@ptrCast(&x_host), &sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(x_arr);
    const y_arr = m.mlx_array_new_data(@ptrCast(&y_host), &sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(y_arr);
    const w_sh = [_]c_int{64};
    const w_arr = m.mlx_array_new_data(@ptrCast(&w_host), &w_sh, 1, .bfloat16);
    defer _ = m.mlx_array_free(w_arr);

    const upd_sh = [_]c_int{ 2, 64 };
    var upd1_host: [2 * 64]u16 = undefined;
    var upd2_host: [2 * 64]u16 = undefined;
    for (&upd1_host) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
    for (&upd2_host) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
    const upd1_arr = m.mlx_array_new_data(@ptrCast(&upd1_host), &upd_sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(upd1_arr);
    const upd2_arr = m.mlx_array_new_data(@ptrCast(&upd2_host), &upd_sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(upd2_arr);

    const RunResult = struct {
        joined: [n_elems]u16,
        snap_before_mut: [n_elems]u16,
        mut_final: [n_elems]u16,
        concat2: [n_elems * 2]u16,
        concat3: [n_elems * 3]u16,
        padded: [4 * 72]u16,
        mid_read_elem0: u16,
        barriers: u32,
        dispatches: u32,
    };

    const Runner = struct {
        fn run(
            concurrent_mode: bool,
            xa: m.mlx_array,
            ya: m.mlx_array,
            wa: m.mlx_array,
            upd_a: m.mlx_array,
            upd_b: m.mlx_array,
            st: m.mlx_stream,
        ) !RunResult {
            try m.syncAll();
            m.setConcurrentEncoderOverride(concurrent_mode);

            var ds = m.NativeDirectSession.init();
            defer ds.deinit();
            try ds.begin(null);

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
            //    overlapping rows twice (WRITE after READ, then WRITE after WRITE).
            var mut_buf = m.mlx_array_new();
            defer _ = m.mlx_array_free(mut_buf);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&mut_buf, joined, st));

            var snap = m.mlx_array_new();
            defer _ = m.mlx_array_free(snap);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&snap, mut_buf, br1, st));

            const st_a = [_]c_int{ 0, 0 };
            const sp_a = [_]c_int{ 2, 64 };
            const st_b = [_]c_int{ 1, 0 };
            const sp_b = [_]c_int{ 3, 64 };
            const sr2 = [_]c_int{ 1, 1 };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(mut_buf, upd_a, &st_a, 2, &sp_a, 2, &sr2, 2, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(mut_buf, upd_b, &st_b, 2, &sp_b, 2, &sr2, 2, st));

            // 4. `mlx_concatenate_axis` vec16 fast path (both 2-way single-dispatch and 3-way multi-slice).
            var c2_items = [_]m.mlx_array{ br1, br2 };
            const c2_vec = m.mlx_vector_array_new_data(&c2_items, 2);
            defer _ = m.mlx_vector_array_free(c2_vec);
            var concat2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(concat2);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&concat2, c2_vec, 1, st));

            var c3_items = [_]m.mlx_array{ br1, br2, br3 };
            const c3_vec = m.mlx_vector_array_new_data(&c3_items, 3);
            defer _ = m.mlx_vector_array_free(c3_vec);
            var concat3 = m.mlx_array_new();
            defer _ = m.mlx_array_free(concat3);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&concat3, c3_vec, 1, st));

            // 5. `mlx_full` and `mlx_pad` with host f32 scalar converted to bf16 on CPU inside session.
            const fill_val = m.mlx_array_new_float(0.75);
            defer _ = m.mlx_array_free(fill_val);
            const full_sh = [_]c_int{ 4, 64 };
            var filled = m.mlx_array_new();
            defer _ = m.mlx_array_free(filled);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&filled, &full_sh, 2, fill_val, .bfloat16, st));

            const pad_val = m.mlx_array_new_float(-0.5);
            defer _ = m.mlx_array_free(pad_val);
            const pad_axes = [_]c_int{1};
            const pad_lo = [_]c_int{4};
            const pad_hi = [_]c_int{4};
            var padded = m.mlx_array_new();
            defer _ = m.mlx_array_free(padded);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad(&padded, filled, &pad_axes, 1, &pad_lo, 1, &pad_hi, 1, pad_val, "constant", st));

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

            var res: RunResult = undefined;
            @memcpy(&res.joined, m.mlx_array_data_bfloat16(joined).?[0..n_elems]);
            @memcpy(&res.snap_before_mut, m.mlx_array_data_bfloat16(snap).?[0..n_elems]);
            @memcpy(&res.mut_final, m.mlx_array_data_bfloat16(post_mut).?[0..n_elems]);
            @memcpy(&res.concat2, m.mlx_array_data_bfloat16(concat2).?[0 .. n_elems * 2]);
            @memcpy(&res.concat3, m.mlx_array_data_bfloat16(concat3).?[0 .. n_elems * 3]);
            @memcpy(&res.padded, m.mlx_array_data_bfloat16(padded).?[0 .. 4 * 72]);
            res.mid_read_elem0 = mid_elem0;
            res.barriers = barriers;
            res.dispatches = dispatches;
            return res;
        }
    };

    const ref_serial = try Runner.run(false, x_arr, y_arr, w_arr, upd1_arr, upd2_arr, s);
    const got_conc = try Runner.run(true, x_arr, y_arr, w_arr, upd1_arr, upd2_arr, s);

    // Concurrent encoder must emit strictly fewer barriers than dispatches (parallel overlap!).
    try std.testing.expect(got_conc.dispatches >= 12);
    try std.testing.expect(got_conc.barriers > 0);
    try std.testing.expect(got_conc.barriers < got_conc.dispatches);

    // Strict 0-ULP bit-for-bit identical results across EVERY hazard and op!
    try std.testing.expectEqualSlices(u16, &ref_serial.joined, &got_conc.joined);
    try std.testing.expectEqualSlices(u16, &ref_serial.snap_before_mut, &got_conc.snap_before_mut);
    try std.testing.expectEqualSlices(u16, &ref_serial.mut_final, &got_conc.mut_final);
    try std.testing.expectEqualSlices(u16, &ref_serial.concat2, &got_conc.concat2);
    try std.testing.expectEqualSlices(u16, &ref_serial.concat3, &got_conc.concat3);
    try std.testing.expectEqualSlices(u16, &ref_serial.padded, &got_conc.padded);
    try std.testing.expectEqual(ref_serial.joined[0], got_conc.mid_read_elem0);
    try std.testing.expectEqual(ref_serial.mid_read_elem0, got_conc.mid_read_elem0);

    // Verify `mlx_pad` values directly (`-0.5` border, `0.75` interior).
    const exp_pad = qs.f32ToBf16(-0.5);
    const exp_fill = qs.f32ToBf16(0.75);
    for (0..4) |r| {
        for (0..72) |c| {
            const want = if (c < 4 or c >= 68) exp_pad else exp_fill;
            try std.testing.expectEqual(want, got_conc.padded[r * 72 + c]);
        }
    }
}

test "gpu: Wave 3B NativeGraph multi-round output lifetime & self-feedback 0-ULP vs PG=0" {
    const m = qs.mlx;
    defer m.setConcurrentEncoderOverride(null);
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const sh = [_]c_int{ 4, 64 };
    const n_elems = 4 * 64;
    var rng: u64 = 0x99aa_bbcc_ddee_ff11;

    var x1_host: [n_elems]u16 = undefined;
    var x2_host: [n_elems]u16 = undefined;
    var x3_host: [n_elems]u16 = undefined;
    var s0_host: [n_elems]u16 = undefined;
    var w_host: [64]u16 = undefined;
    for (&x1_host) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    for (&x2_host) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    for (&x3_host) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    for (&s0_host) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (&w_host) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.7, 1.3));

    const x1_arr = m.mlx_array_new_data(@ptrCast(&x1_host), &sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(x1_arr);
    const x2_arr = m.mlx_array_new_data(@ptrCast(&x2_host), &sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(x2_arr);
    const x3_arr = m.mlx_array_new_data(@ptrCast(&x3_host), &sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(x3_arr);
    const s0_arr = m.mlx_array_new_data(@ptrCast(&s0_host), &sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(s0_arr);
    const w_sh = [_]c_int{64};
    const w_arr = m.mlx_array_new_data(@ptrCast(&w_host), &w_sh, 1, .bfloat16);
    defer _ = m.mlx_array_free(w_arr);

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

        const bias_scalar = m.mlx_array_new_float(0.25);
        defer _ = m.mlx_array_free(bias_scalar);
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
    const ref_scale = m.mlx_array_new_float(0.5);
    defer _ = m.mlx_array_free(ref_scale);
    const ref_bias_s = m.mlx_array_new_float(0.25);
    defer _ = m.mlx_array_free(ref_bias_s);

    const xs = [_]m.mlx_array{ x1_arr, x2_arr, x3_arr };
    const ng_all = [_][2]m.mlx_array{ r1_outs, r2_outs, r3_outs };
    var ref_state = m.mlx_array_new();
    defer _ = m.mlx_array_free(ref_state);
    _ = m.mlx_array_set(&ref_state, s0_arr);

    m.setConcurrentEncoderOverride(false);
    for (0..3) |round| {
        var ds = m.NativeDirectSession.init();
        defer ds.deinit();
        try ds.begin(null);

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
}

fn refSigmoidMlxBf16(bits: u16) u16 {
    const xf: f32 = qs.bf16ToF32(bits);
    const ax_u16: u16 = qs.f32ToBf16(@abs(xf));
    const ex_u16: u16 = qs.f32ToBf16(@exp(qs.bf16ToF32(ax_u16)));
    const den_u16: u16 = qs.f32ToBf16(1.0 + qs.bf16ToF32(ex_u16));
    const y_raw: f32 = 1.0 / qs.bf16ToF32(den_u16);
    // Apple Silicon Metal GPU flushes FP32 subnormals to zero (FTZ) on `1.0f / den`.
    const y_ftz: f32 = if (@abs(y_raw) < std.math.floatMin(f32)) 0.0 else y_raw;
    const y_u16: u16 = qs.f32ToBf16(y_ftz);
    return if (xf < 0.0) y_u16 else qs.f32ToBf16(1.0 - qs.bf16ToF32(y_u16));
}

test "gpu: Wave 5 q4G64Gemm DFlash2 shapes (M=4,8 x N=256,512,2048 x K=2048) MathOrder fast_lossless & mlx parity + 0-ULP determinism" {
    defer qs.types.setMathOrder(null);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const K: i32 = 2048;
    const k_u: usize = @intCast(K);
    const ng64: i32 = K / 64;
    const ng64_u: usize = @intCast(ng64);
    const w_cols_u: usize = k_u / 8;

    const m_vals = [_]i32{ 4, 8 };
    const n_vals = [_]i32{ 256, 512, 2048 };
    const orders = [_]qs.types.MathOrder{ .fast_lossless, .mlx };

    const ref_buf = try std.testing.allocator.alloc(f32, 8 * 2048);
    defer std.testing.allocator.free(ref_buf);
    var w_row: [2048]f32 = undefined;
    var rng: u64 = 0x55a5_1122_3344_7788;

    for (m_vals) |M| {
        const m_u: usize = @intCast(M);
        for (n_vals) |N| {
            const n_u: usize = @intCast(N);
            arena.reset();

            const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
            const wq = try arena.allocTensor(&.{ N, K / 8 }, .uint32);
            const sc = try arena.allocTensor(&.{ N, ng64 }, .bfloat16);
            const bi = try arena.allocTensor(&.{ N, ng64 }, .bfloat16);
            const y1 = try arena.allocTensor(&.{ M, N }, .bfloat16);
            const y2 = try arena.allocTensor(&.{ M, N }, .bfloat16);

            const xs = x.hostSlice(u16).?;
            const wqs = wq.hostSlice(u32).?;
            const scs = sc.hostSlice(u16).?;
            const bis = bi.hostSlice(u16).?;
            for (xs) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.25, 0.25));
            for (wqs) |*v| v.* = lcgNext(&rng);
            for (scs, bis) |*sv, *bv| {
                const sf = randUniform(&rng, 0.004, 0.016);
                sv.* = qs.f32ToBf16(sf);
                bv.* = qs.f32ToBf16(-7.5 * sf);
            }

            // Compute CPU FP32 reference once for this (M, N) shape.
            for (0..n_u) |n_idx| {
                for (0..k_u) |k_idx| {
                    const word = wqs[n_idx * w_cols_u + (k_idx >> 3)];
                    const nib: f32 = @floatFromInt((word >> @as(u5, @intCast((k_idx & 7) * 4))) & 0xf);
                    const g = k_idx >> 6;
                    const s_val = qs.bf16ToF32(scs[n_idx * ng64_u + g]);
                    const b_val = qs.bf16ToF32(bis[n_idx * ng64_u + g]);
                    w_row[k_idx] = nib * s_val + b_val;
                }
                for (0..m_u) |m_idx| {
                    var acc: f32 = 0.0;
                    const x_row = xs[m_idx * k_u ..][0..k_u];
                    for (0..k_u) |k_idx| {
                        acc += qs.bf16ToF32(x_row[k_idx]) * w_row[k_idx];
                    }
                    ref_buf[m_idx * n_u + n_idx] = acc;
                }
            }

            for (orders) |ord| {
                qs.types.setMathOrder(ord);
                try std.testing.expectEqual(ord, qs.types.getMathOrder());
                try std.testing.expectEqual(ord == .mlx, qs.types.isMlxMathOrder());

                inline for (.{ y1, y2 }) |dst| {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.ops.q4G64Gemm(ctx.dev, &ctx.pipelines, &enc, x, wq, sc, bi, dst);
                    enc.end();
                    _ = try cb.commitAndWait();
                }

                const y1s = y1.hostSlice(u16).?;
                const y2s = y2.hostSlice(u16).?;
                try std.testing.expectEqualSlices(u16, y1s, y2s);

                var max_err: f32 = 0.0;
                for (0..m_u * n_u) |idx| {
                    const got = qs.bf16ToF32(y1s[idx]);
                    try std.testing.expect(std.math.isFinite(got));
                    max_err = @max(max_err, @abs(ref_buf[idx] - got));
                }
                try std.testing.expect(max_err < 0.02);
            }
        }
    }
}

test "gpu: Wave 5 bf16GemmNt MoE router shapes (M=4,8, N=256, K=2048) MathOrder fast_lossless & mlx parity + 0-ULP determinism" {
    defer qs.types.setMathOrder(null);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const N: i32 = 256;
    const K: i32 = 2048;
    const n_u: usize = @intCast(N);
    const k_u: usize = @intCast(K);
    const m_vals = [_]i32{ 4, 8 };
    const orders = [_]qs.types.MathOrder{ .fast_lossless, .mlx };

    const ref_buf = try std.testing.allocator.alloc(f32, 8 * 256);
    defer std.testing.allocator.free(ref_buf);
    var rng: u64 = 0x7711_8822_9933_aa44;

    for (m_vals) |M| {
        const m_u: usize = @intCast(M);
        arena.reset();

        const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w = try arena.allocTensor(&.{ N, K }, .bfloat16);
        const y1 = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y2 = try arena.allocTensor(&.{ M, N }, .bfloat16);

        const xs = x.hostSlice(u16).?;
        const ws = w.hostSlice(u16).?;
        for (xs) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.15, 0.15));
        for (ws) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.15, 0.15));

        for (0..m_u) |m_idx| {
            const x_row = xs[m_idx * k_u ..][0..k_u];
            for (0..n_u) |n_idx| {
                const w_row = ws[n_idx * k_u ..][0..k_u];
                var acc: f32 = 0.0;
                for (0..k_u) |k_idx| {
                    acc += qs.bf16ToF32(x_row[k_idx]) * qs.bf16ToF32(w_row[k_idx]);
                }
                ref_buf[m_idx * n_u + n_idx] = acc;
            }
        }

        for (orders) |ord| {
            qs.types.setMathOrder(ord);
            try std.testing.expectEqual(ord, qs.types.getMathOrder());

            inline for (.{ y1, y2 }) |dst| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x, w, dst);
                enc.end();
                _ = try cb.commitAndWait();
            }

            const y1s = y1.hostSlice(u16).?;
            const y2s = y2.hostSlice(u16).?;
            try std.testing.expectEqualSlices(u16, y1s, y2s);

            var max_err: f32 = 0.0;
            for (0..m_u * n_u) |idx| {
                const got = qs.bf16ToF32(y1s[idx]);
                try std.testing.expect(std.math.isFinite(got));
                max_err = @max(max_err, @abs(ref_buf[idx] - got));
            }
            try std.testing.expect(max_err < 0.02);
        }
    }
}

test "gpu: Wave 5 sigmoid MathOrder.mlx exact across all 65,536 BF16 bit patterns" {
    defer qs.types.setMathOrder(null);
    qs.types.setMathOrder(.mlx);
    try std.testing.expect(qs.types.isMlxMathOrder());

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const total: i32 = 65536;
    const src = try arena.allocTensor(&.{total}, .bfloat16);
    const dst1 = try arena.allocTensor(&.{total}, .bfloat16);
    const dst2 = try arena.allocTensor(&.{total}, .bfloat16);

    const src_s = src.hostSlice(u16).?;
    for (src_s, 0..) |*v, idx| v.* = @intCast(idx);

    inline for (.{ dst1, dst2 }) |dst| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.sigmoid(ctx.dev, &ctx.pipelines, &enc, src, dst);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const d1 = dst1.hostSlice(u16).?;
    const d2 = dst2.hostSlice(u16).?;
    try std.testing.expectEqualSlices(u16, d1, d2);

    var mismatches: usize = 0;
    for (0..65536) |idx| {
        const bits: u16 = @intCast(idx);
        if ((bits & 0x7fff) > 0x7f80) continue; // Exclude NaN.
        const exp = refSigmoidMlxBf16(bits);
        const got = d1[idx];
        if (got != exp) {
            if (mismatches < 8) {
                std.debug.print(
                    "[wave5-sigmoid] mismatch at bits=0x{x:0>4} (f32={d}): exp=0x{x:0>4}, got=0x{x:0>4}\n",
                    .{ bits, qs.bf16ToF32(bits), exp, got },
                );
            }
            mismatches += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), mismatches);
}

test "gpu: Wave 5 denseSdpaBf16 (B=1, HQ=16, HKV=2, SQ=15, SK=15, D=256 causal) MathOrder fast_lossless & mlx parity + 0-ULP determinism" {
    defer qs.types.setMathOrder(null);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const B: i32 = 1;
    const HQ: i32 = 16;
    const HKV: i32 = 2;
    const SQ: i32 = 15;
    const SK: i32 = 15;
    const D: i32 = 256;
    const hq_u: usize = @intCast(HQ);
    const sq_u: usize = @intCast(SQ);
    const sk_u: usize = @intCast(SK);
    const d_u: usize = @intCast(D);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    const causal_off: u32 = 0;

    const q = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const k = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const v = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const o1 = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const o2 = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);

    var rng: u64 = 0xfeed_5566_7788_99aa;
    const qs_s = q.hostSlice(u16).?;
    const ks_s = k.hostSlice(u16).?;
    const vs_s = v.hostSlice(u16).?;
    for (qs_s) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (ks_s) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (vs_s) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));

    // Compute CPU FP32 reference once.
    const ref_o = try std.testing.allocator.alloc(f32, hq_u * sq_u * d_u);
    defer std.testing.allocator.free(ref_o);
    for (0..hq_u) |hq| {
        const hkv = hq / (hq_u / @as(usize, @intCast(HKV)));
        for (0..sq_u) |sq| {
            const max_k = @min(sk_u, causal_off + sq + 1);
            var scores: [15]f32 = undefined;
            var m_max: f32 = -std.math.inf(f32);
            for (0..max_k) |sk| {
                var dot: f32 = 0.0;
                for (0..d_u) |d_idx| {
                    const qv = qs.bf16ToF32(qs_s[(hq * sq_u + sq) * d_u + d_idx]);
                    const kv = qs.bf16ToF32(ks_s[(hkv * sk_u + sk) * d_u + d_idx]);
                    dot += qv * kv;
                }
                scores[sk] = dot * scale;
                if (scores[sk] > m_max) m_max = scores[sk];
            }
            var l_sum: f32 = 0.0;
            for (0..max_k) |sk| {
                scores[sk] = @exp(scores[sk] - m_max);
                l_sum += scores[sk];
            }
            for (0..d_u) |d_idx| {
                var acc: f32 = 0.0;
                for (0..max_k) |sk| {
                    const vv = qs.bf16ToF32(vs_s[(hkv * sk_u + sk) * d_u + d_idx]);
                    acc += (scores[sk] / l_sum) * vv;
                }
                ref_o[(hq * sq_u + sq) * d_u + d_idx] = acc;
            }
        }
    }

    const orders = [_]qs.types.MathOrder{ .fast_lossless, .mlx };
    for (orders) |ord| {
        qs.types.setMathOrder(ord);
        try std.testing.expectEqual(ord, qs.types.getMathOrder());

        inline for (.{ o1, o2 }) |dst| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, dst, scale, true, causal_off);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const o1s = o1.hostSlice(u16).?;
        const o2s = o2.hostSlice(u16).?;
        try std.testing.expectEqualSlices(u16, o1s, o2s);

        var max_err: f32 = 0.0;
        for (0..hq_u * sq_u * d_u) |idx| {
            const got = qs.bf16ToF32(o1s[idx]);
            try std.testing.expect(std.math.isFinite(got));
            max_err = @max(max_err, @abs(ref_o[idx] - got));
        }
        try std.testing.expect(max_err < 0.01);
    }
}

test "gpu: Wave 5 Lane C mlx_eval epoch-aware flush + scalar zeros/ones + vectorized fill + strided concat + full-overwrite slice_update" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1. Scalar zeros/ones fast path (0-d) + materializedOwnedCopy pattern (`x + scalar_zero`).
    var z0 = m.mlx_array_new();
    defer _ = m.mlx_array_free(z0);
    var o0 = m.mlx_array_new();
    defer _ = m.mlx_array_free(o0);
    const dummy_sh = [_]c_int{1};
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&z0, &dummy_sh, 0, .bfloat16, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&o0, &dummy_sh, 0, .bfloat16, s));
    try std.testing.expectEqual(@as(u16, 0), m.mlx_array_data_bfloat16(z0).?[0]);
    try std.testing.expectEqual(qs.f32ToBf16(1.0), m.mlx_array_data_bfloat16(o0).?[0]);

    // 2. Vectorized 64-bit fill (`mlx_zeros` / `mlx_ones` >= 64 bytes) + epoch-aware `mlx_array_eval` / `mlx_eval`.
    const sh2 = [_]c_int{ 4, 32 };
    var z_big = m.mlx_array_new();
    defer _ = m.mlx_array_free(z_big);
    var o_big = m.mlx_array_new();
    defer _ = m.mlx_array_free(o_big);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&z_big, &sh2, 2, .bfloat16, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&o_big, &sh2, 2, .bfloat16, s));
    // Evaluating a static host scalar (write_epoch == 0) must not error or disturb pending GPU ops.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(z0));
    const eval_vec = m.mlx_vector_array_new_value(o_big);
    defer _ = m.mlx_vector_array_free(eval_vec);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_eval(eval_vec));
    // Re-evaluating already-submitted/completed tensors is a clean no-op.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(z_big));
    const zb_ptr = m.mlx_array_data_bfloat16(z_big).?;
    const ob_ptr = m.mlx_array_data_bfloat16(o_big).?;
    for (0 .. 4 * 32) |idx| {
        try std.testing.expectEqual(@as(u16, 0), zb_ptr[idx]);
        try std.testing.expectEqual(qs.f32ToBf16(1.0), ob_ptr[idx]);
    }

    // 3. Strided `mlx_concatenate_axis` batched single-encodeOp path (non-contiguous transposed views).
    var t_a = m.mlx_array_new();
    defer _ = m.mlx_array_free(t_a);
    var t_b = m.mlx_array_new();
    defer _ = m.mlx_array_free(t_b);
    var h_a: [4 * 8]u16 = undefined;
    var h_b: [4 * 8]u16 = undefined;
    for (0 .. 4 * 8) |idx| {
        h_a[idx] = qs.f32ToBf16(@as(f32, @floatFromInt(idx + 1)) * 0.25);
        h_b[idx] = qs.f32ToBf16(@as(f32, @floatFromInt(idx + 100)) * 0.25);
    }
    const sh_ab = [_]c_int{ 4, 8 };
    const a_raw = m.mlx_array_new_data(@ptrCast(&h_a), &sh_ab, 2, .bfloat16);
    defer _ = m.mlx_array_free(a_raw);
    const b_raw = m.mlx_array_new_data(@ptrCast(&h_b), &sh_ab, 2, .bfloat16);
    defer _ = m.mlx_array_free(b_raw);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&t_a, a_raw, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&t_b, b_raw, s));

    var parts = [_]m.mlx_array{ t_a, t_b };
    const pvec = m.mlx_vector_array_new_data(&parts, 2);
    defer _ = m.mlx_vector_array_free(pvec);
    var cat_strided = m.mlx_array_new();
    defer _ = m.mlx_array_free(cat_strided);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&cat_strided, pvec, 1, s));
    const cs_ptr = m.mlx_array_data_bfloat16(cat_strided).?;
    for (0..8) |r| {
        for (0..4) |c| {
            try std.testing.expectEqual(h_a[c * 8 + r], cs_ptr[r * 8 + c]);
            try std.testing.expectEqual(h_b[c * 8 + r], cs_ptr[r * 8 + (c + 4)]);
        }
    }

    // 4. `mlx_slice_update` full-overwrite fast path + `mlx_slice_update_inplace` leading-1 dim promotion.
    const st2 = [_]c_int{ 0, 0 };
    const sp2 = [_]c_int{ 4, 8 };
    const sr2 = [_]c_int{ 1, 1 };
    var full_upd = m.mlx_array_new();
    defer _ = m.mlx_array_free(full_upd);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&full_upd, a_raw, b_raw, &st2, 2, &sp2, 2, &sr2, 2, s));
    try std.testing.expectEqualSlices(u16, &h_b, m.mlx_array_data_bfloat16(full_upd).?[0 .. 4 * 8]);

    // 4D KV cache `[1, 2, 4, 16]` updated in-place by 3D `[2, 2, 16]` (leading size-1 dim promoted).
    const kv_sh = [_]c_int{ 1, 2, 4, 16 };
    var kv = m.mlx_array_new();
    defer _ = m.mlx_array_free(kv);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&kv, &kv_sh, 4, .bfloat16, s));
    var upd3_host: [2 * 2 * 16]u16 = undefined;
    for (&upd3_host, 0..) |*v, idx| v.* = qs.f32ToBf16(@as(f32, @floatFromInt(idx + 1)) * 0.125);
    const upd3_sh = [_]c_int{ 2, 2, 16 };
    const upd3_arr = m.mlx_array_new_data(@ptrCast(&upd3_host), &upd3_sh, 3, .bfloat16);
    defer _ = m.mlx_array_free(upd3_arr);
    const kv_st = [_]c_int{ 0, 0, 1, 0 };
    const kv_sp = [_]c_int{ 1, 2, 3, 16 };
    const kv_sr = [_]c_int{ 1, 1, 1, 1 };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(kv, upd3_arr, &kv_st, 4, &kv_sp, 4, &kv_sr, 4, s));
    const kv_ptr = m.mlx_array_data_bfloat16(kv).?;
    for (0..2) |h| {
        for (0..4) |seq| {
            for (0..16) |d_i| {
                const got = kv_ptr[(h * 4 + seq) * 16 + d_i];
                const want = if (seq >= 1 and seq < 3) upd3_host[(h * 2 + (seq - 1)) * 16 + d_i] else @as(u16, 0);
                try std.testing.expectEqual(want, got);
            }
        }
    }
}

test "gpu: Wave 6 bf16GemmNn small-N MoE router shapes (M=4,8 x N=256,512 x K=2048) MathOrder fast_lossless & mlx parity + 0-ULP determinism" {
    defer qs.types.setMathOrder(null);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const K: i32 = 2048;
    const k_u: usize = @intCast(K);
    const m_vals = [_]i32{ 4, 8 };
    const n_vals = [_]i32{ 256, 512 };
    const orders = [_]qs.types.MathOrder{ .fast_lossless, .mlx };

    const ref_buf = try std.testing.allocator.alloc(f32, 8 * 512);
    defer std.testing.allocator.free(ref_buf);
    var rng: u64 = 0x6611_2233_4455_8899;

    for (m_vals) |M| {
        const m_u: usize = @intCast(M);
        for (n_vals) |N| {
            const n_u: usize = @intCast(N);
            arena.reset();

            const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
            const w = try arena.allocTensor(&.{ K, N }, .bfloat16);
            const y1 = try arena.allocTensor(&.{ M, N }, .bfloat16);
            const y2 = try arena.allocTensor(&.{ M, N }, .bfloat16);

            const xs = x.hostSlice(u16).?;
            const ws = w.hostSlice(u16).?;
            for (xs) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.15, 0.15));
            for (ws) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.15, 0.15));

            for (0..m_u) |m_idx| {
                const x_row = xs[m_idx * k_u ..][0..k_u];
                for (0..n_u) |n_idx| {
                    var acc: f32 = 0.0;
                    for (0..k_u) |k_idx| {
                        acc += qs.bf16ToF32(x_row[k_idx]) * qs.bf16ToF32(ws[k_idx * n_u + n_idx]);
                    }
                    ref_buf[m_idx * n_u + n_idx] = acc;
                }
            }

            for (orders) |ord| {
                qs.types.setMathOrder(ord);
                try std.testing.expectEqual(ord, qs.types.getMathOrder());

                inline for (.{ y1, y2 }) |dst| {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x, w, dst);
                    enc.end();
                    _ = try cb.commitAndWait();
                }

                const y1s = y1.hostSlice(u16).?;
                const y2s = y2.hostSlice(u16).?;
                try std.testing.expectEqualSlices(u16, y1s, y2s);

                var max_err: f32 = 0.0;
                for (0..m_u * n_u) |idx| {
                    const got = qs.bf16ToF32(y1s[idx]);
                    try std.testing.expect(std.math.isFinite(got));
                    max_err = @max(max_err, @abs(ref_buf[idx] - got));
                }
                try std.testing.expect(max_err < 0.02);
            }
        }
    }
}

test "gpu: Wave 6 vectorized rmsNorm (H=2048, M=8) & strided concat u16x4 parity + 0-ULP determinism" {
    defer qs.types.setMathOrder(null);

    // 1. Vectorized rmsNorm (H=2048, M=8) across MathOrder.fast_lossless & MathOrder.mlx.
    {
        var ctx = try qs.Context.init(std.testing.allocator);
        defer ctx.deinit();
        var arena = try ctx.createArena(8 * 1024 * 1024);
        defer arena.deinit();

        const M: i32 = 8;
        const H: i32 = 2048;
        const m_u: usize = @intCast(M);
        const h_u: usize = @intCast(H);
        const eps: f32 = 1e-6;

        const x = try arena.allocTensor(&.{ M, H }, .bfloat16);
        const w = try arena.allocTensor(&.{H}, .bfloat16);
        const y1 = try arena.allocTensor(&.{ M, H }, .bfloat16);
        const y2 = try arena.allocTensor(&.{ M, H }, .bfloat16);

        var rng: u64 = 0x9988_7766_5544_3322;
        const xs = x.hostSlice(u16).?;
        const ws = w.hostSlice(u16).?;
        for (xs) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.5, 2.5));
        for (ws) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));

        const ref_y = try std.testing.allocator.alloc(f32, m_u * h_u);
        defer std.testing.allocator.free(ref_y);
        for (0..m_u) |r| {
            var sum_sq: f64 = 0.0;
            for (0..h_u) |c| {
                const fv: f64 = qs.bf16ToF32(xs[r * h_u + c]);
                sum_sq += fv * fv;
            }
            const inv: f32 = @floatCast(1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(H)) + eps));
            for (0..h_u) |c| {
                const idx = r * h_u + c;
                ref_y[idx] = qs.bf16ToF32(xs[idx]) * inv * qs.bf16ToF32(ws[c]);
            }
        }

        const orders = [_]qs.types.MathOrder{ .fast_lossless, .mlx };
        for (orders) |ord| {
            qs.types.setMathOrder(ord);
            inline for (.{ y1, y2 }) |dst| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x, w, dst, eps);
                enc.end();
                _ = try cb.commitAndWait();
            }

            const y1s = y1.hostSlice(u16).?;
            const y2s = y2.hostSlice(u16).?;
            try std.testing.expectEqualSlices(u16, y1s, y2s);

            var max_err: f32 = 0.0;
            for (0..m_u * h_u) |idx| {
                const got = qs.bf16ToF32(y1s[idx]);
                try std.testing.expect(std.math.isFinite(got));
                max_err = @max(max_err, @abs(ref_y[idx] - got));
            }
            try std.testing.expect(max_err < 0.03);
        }
    }

    // 2. Strided BF16 concat via `qs_copy_into_slice_u16x4` (both non-inner & inner axis,
    //    plus mixed u16x4 + scalar tail) — exact 0-ULP parity & repeat determinism.
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // Build 3D BF16 inputs [4, 6, 16] and swapaxes(0, 1) -> strided [6, 4, 16] with inner stride == 1.
    var h_a: [4 * 6 * 16]u16 = undefined;
    var h_b: [4 * 6 * 16]u16 = undefined;
    var h_c: [4 * 6 * 6]u16 = undefined;
    for (0..h_a.len) |idx| {
        h_a[idx] = @intCast((idx * 37 + 11) & 0x7fff);
        h_b[idx] = @intCast((idx * 53 + 29) & 0x7fff);
    }
    for (0..h_c.len) |idx| {
        h_c[idx] = @intCast((idx * 71 + 7) & 0x7fff);
    }
    const sh_ab = [_]c_int{ 4, 6, 16 };
    const sh_c = [_]c_int{ 4, 6, 6 };
    const a_raw = m.mlx_array_new_data(@ptrCast(&h_a), &sh_ab, 3, .bfloat16);
    defer _ = m.mlx_array_free(a_raw);
    const b_raw = m.mlx_array_new_data(@ptrCast(&h_b), &sh_ab, 3, .bfloat16);
    defer _ = m.mlx_array_free(b_raw);
    const c_raw = m.mlx_array_new_data(@ptrCast(&h_c), &sh_c, 3, .bfloat16);
    defer _ = m.mlx_array_free(c_raw);

    var a_sw = m.mlx_array_new();
    defer _ = m.mlx_array_free(a_sw);
    var b_sw = m.mlx_array_new();
    defer _ = m.mlx_array_free(b_sw);
    var c_sw = m.mlx_array_new();
    defer _ = m.mlx_array_free(c_sw);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&a_sw, a_raw, 0, 1, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&b_sw, b_raw, 0, 1, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&c_sw, c_raw, 0, 1, s));

    // (a) Concat along non-inner axis 1: [6, 4, 16] + [6, 4, 16] -> [6, 8, 16] (100% u16x4).
    var parts_ax1 = [_]m.mlx_array{ a_sw, b_sw };
    const vec_ax1 = m.mlx_vector_array_new_data(&parts_ax1, 2);
    defer _ = m.mlx_vector_array_free(vec_ax1);
    var out_ax1_a = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_ax1_a);
    var out_ax1_b = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_ax1_b);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&out_ax1_a, vec_ax1, 1, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&out_ax1_b, vec_ax1, 1, s));
    const p1_a = m.mlx_array_data_bfloat16(out_ax1_a).?;
    const p1_b = m.mlx_array_data_bfloat16(out_ax1_b).?;
    try std.testing.expectEqualSlices(u16, p1_a[0 .. 6 * 8 * 16], p1_b[0 .. 6 * 8 * 16]);
    for (0..6) |d0| {
        for (0..4) |d1| {
            for (0..16) |d2| {
                const src_idx = (d1 * 6 + d0) * 16 + d2;
                try std.testing.expectEqual(h_a[src_idx], p1_a[(d0 * 8 + d1) * 16 + d2]);
                try std.testing.expectEqual(h_b[src_idx], p1_a[(d0 * 8 + (d1 + 4)) * 16 + d2]);
            }
        }
    }

    // (b) Concat along inner axis 2: [6, 4, 16] (u16x4) + [6, 4, 16] (u16x4) + [6, 4, 6] (scalar u16) -> [6, 4, 38].
    var parts_ax2 = [_]m.mlx_array{ a_sw, b_sw, c_sw };
    const vec_ax2 = m.mlx_vector_array_new_data(&parts_ax2, 3);
    defer _ = m.mlx_vector_array_free(vec_ax2);
    var out_ax2_a = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_ax2_a);
    var out_ax2_b = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_ax2_b);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&out_ax2_a, vec_ax2, 2, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&out_ax2_b, vec_ax2, 2, s));
    const p2_a = m.mlx_array_data_bfloat16(out_ax2_a).?;
    const p2_b = m.mlx_array_data_bfloat16(out_ax2_b).?;
    try std.testing.expectEqualSlices(u16, p2_a[0 .. 6 * 4 * 38], p2_b[0 .. 6 * 4 * 38]);
    for (0..6) |d0| {
        for (0..4) |d1| {
            const out_base = (d0 * 4 + d1) * 38;
            for (0..16) |d2| {
                const src_idx = (d1 * 6 + d0) * 16 + d2;
                try std.testing.expectEqual(h_a[src_idx], p2_a[out_base + d2]);
                try std.testing.expectEqual(h_b[src_idx], p2_a[out_base + 16 + d2]);
            }
            for (0..6) |d2| {
                const src_idx = (d1 * 6 + d0) * 6 + d2;
                try std.testing.expectEqual(h_c[src_idx], p2_a[out_base + 32 + d2]);
            }
        }
    }
}

test "gpu: RMSNorm paired Zig and Metal BF16 rounding order" {
    const reference = @import("rms_reference.zig");
    qs.types.setMathOrder(.mlx);
    defer qs.types.setMathOrder(null);
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(1024 * 1024);
    defer arena.deinit();

    // Exact sum of squares, mean 9 and epsilon 16 give inverse RMS 1/5.
    // The weighted result is 0x3f67 with the intermediate cast, 0x3f66 without.
    const expected = qs.f32ToBf16(reference.weighted(1.5, 3, 0.2));
    try std.testing.expectEqual(@as(u16, 0x3f67), expected);
    try std.testing.expectEqual(@as(u16, 0x3f66), qs.f32ToBf16(1.5 * 3.0 / 5.0));
    for ([_]i32{ 127, 128, 4097 }) |width| {
        const x = try arena.allocTensor(&.{ 1, width }, .bfloat16);
        const w = try arena.allocTensor(&.{width}, .bfloat16);
        @memset(x.hostSlice(u16).?, qs.f32ToBf16(3));
        @memset(w.hostSlice(u16).?, qs.f32ToBf16(1.5));
        var step = try qs.llm.Step.begin(&ctx, &arena);
        defer step.deinit();
        const out = try step.rmsNorm(x, w, 16);
        try step.submit();
        _ = try step.wait();
        for (out.hostSlice(u16).?) |bits| try std.testing.expectEqual(expected, bits);
    }
}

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
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var data = try ctx.createArena(65536);
    defer data.deinit();
    var scratch = try ctx.createArena(65536);
    defer scratch.deinit();
    const k = try data.allocTensor(&.{ 1, 1, 1, 64 }, .bfloat16);
    const v = try data.allocTensor(k.shapeSlice(), .bfloat16);
    const cache_k = try data.allocTensor(&.{ 1, 1, 3, 64 }, .bfloat16);
    const cache_v = try data.allocTensor(cache_k.shapeSlice(), .bfloat16);
    @memset(k.hostSlice(u16).?, 0);
    @memset(v.hostSlice(u16).?, qs.f32ToBf16(2));
    @memset(cache_k.hostSlice(u16).?, 0);
    @memset(cache_v.hostSlice(u16).?, qs.f32ToBf16(100));
    var kv: qs.llm.KV = .{ .key = cache_k, .value = cache_v };
    {
        var step = try qs.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        _ = try step.appendKV(kv, k, v);
    }
    try std.testing.expectEqual(qs.f32ToBf16(100), cache_v.hostSlice(u16).?[0]);
    for ([_]f32{ 2, 4, 6 }, 0..) |val, i| {
        @memset(v.hostSlice(u16).?, qs.f32ToBf16(val));
        var step = try qs.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        const next = try step.appendKV(kv, k, v);
        const q = try step.rope(k, .{ .dims = 64, .offset = @intCast(i) });
        const y = try step.attention(q, next, .{ .scale = 0.125 });
        try step.submit();
        _ = try step.wait();
        kv = next;
        for (y.hostSlice(u16).?) |b| try std.testing.expectEqual(qs.f32ToBf16((val + 2) / 2), b);
    }
    var step = try qs.llm.Step.begin(&ctx, &scratch);
    defer step.deinit();
    try std.testing.expectError(error.InvalidShape, step.appendKV(kv, k, v));
    try std.testing.expectError(error.InvalidShape, step.appendKV(.{ .key = cache_k, .value = cache_k }, k, v));
    try std.testing.expectEqual(0, step.enc.dispatch_count);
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

test "gpu: NAX bf16->fp32 accumulator boundary exactness (+-2^24)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!ctx.dev.info.supportsNax()) return;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    // Drive FP32 accumulator right to +-2^24 (16,777,216) using exact BF16 integers across K=4096:
    // Each term is a[m,k] * b[n,k] = (+-64.0) * 64.0 = +-4096.0 -> 4096 * 4096 = +-16,777,216 = +-2^24.
    // Also test alternating cancellation (+2^23 - (2^23 - 4096) + 64 = 4160) to catch truncated internal accumulators.
    const M: i32 = 64;
    const N: i32 = 64;
    const K: i32 = 4096;
    const a = try arena.allocTensor(&.{ M, K }, .bfloat16);
    const b = try arena.allocTensor(&.{ N, K }, .bfloat16);
    const y = try arena.allocTensor(&.{ M, N }, .bfloat16);

    const a_sl = a.hostSlice(u16).?;
    const b_sl = b.hostSlice(u16).?;
    const bf_64 = qs.f32ToBf16(64.0);
    const bf_neg64 = qs.f32ToBf16(-64.0);
    const bf_1 = qs.f32ToBf16(1.0);
    const bf_0 = qs.f32ToBf16(0.0);

    for (0..@intCast(M)) |m| {
        for (0..@intCast(K)) |k| {
            a_sl[m * @as(usize, @intCast(K)) + k] = switch (m % 4) {
                0 => bf_64, // sum = +2^24
                1 => bf_neg64, // sum = -2^24
                2 => if (k < 2048) bf_64 else if (k < 4095) bf_neg64 else bf_1, // +2^23 - (2^23 - 4096) + 64 = 4160
                else => if (k < 4095) bf_0 else bf_64, // exact 4096
            };
        }
    }
    for (b_sl) |*v| v.* = bf_64;

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.mlx_nax_gemm.bf16GemmMlxNax(ctx.dev, &ctx.pipelines, &enc, a, b, y, null, true);
    enc.end();
    _ = try cb.commitAndWait();

    const y_sl = y.hostSlice(u16).?;
    const exp_rows = [4]u16{
        qs.f32ToBf16(16_777_216.0),
        qs.f32ToBf16(-16_777_216.0),
        qs.f32ToBf16(4160.0),
        qs.f32ToBf16(4096.0),
    };
    for (0..@intCast(M)) |m| {
        const exp = exp_rows[m % 4];
        for (0..@intCast(N)) |n| {
            try std.testing.expectEqual(exp, y_sl[m * @as(usize, @intCast(N)) + n]);
        }
    }
}

test "gpu: NAX int8->int32 Q4-G64 accumulator boundary & L2 swizzle 0-ULP invariance" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!ctx.dev.info.supportsNax()) return;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    // Large enough to trigger `qmm_int_nax` (M >= 32, 2*tiles >= 3*cores on M5 Ultra: M=520 -> tiles_m=9,
    // N=1024 -> tiles_n=16, 144 tiles; non-divisible tiles_m=9 also exercises the swz=2 padded-tile guard).
    const M: u32 = 520;
    const N: u32 = 1024;
    const K: u32 = 512;
    const ng64: u32 = K / 64;
    const k_words: u32 = K / 8;

    const x = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
    const w_q = try arena.allocTensor(&.{ @intCast(N), @intCast(k_words) }, .uint32);
    const scales = try arena.allocTensor(&.{ @intCast(N), @intCast(ng64) }, .bfloat16);
    const biases = try arena.allocTensor(&.{ @intCast(N), @intCast(ng64) }, .bfloat16);
    const y_swz0 = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
    const y_swz2 = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
    const scratch_bytes = qs.mlx_nax_qmm.scratchBytesNeeded(ctx.dev, M, N, K, 4, x.byte_offset, w_q.byte_offset, scales.byte_offset);
    const scratch = try arena.allocTensor(&.{@intCast(@max(scratch_bytes, 4096))}, .uint8);

    var rng: u64 = 0x55AA_1234_9876_CAFE;
    const x_sl = x.hostSlice(u16).?;
    for (0..M) |m| {
        for (0..K) |k| {
            // Row 0 stresses max positive saturation (`+127.0` * `q=15`), others random in `[-2, 2]`.
            x_sl[m * K + k] = if (m == 0) qs.f32ToBf16(127.0) else qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
        }
    }
    const wq_sl = w_q.hostSlice(u32).?;
    for (0..N) |n| {
        for (0..k_words) |kw| {
            wq_sl[n * k_words + kw] = if (n == 0) 0xFFFF_FFFF else lcgNext(&rng);
        }
    }
    const sc_sl = scales.hostSlice(u16).?;
    const bi_sl = biases.hostSlice(u16).?;
    for (0..N) |n| {
        for (0..ng64) |g| {
            sc_sl[n * ng64 + g] = if (n == 0) qs.f32ToBf16(1.0) else qs.f32ToBf16(randUniform(&rng, 0.01, 0.25));
            bi_sl[n * ng64 + g] = if (n == 0) qs.f32ToBf16(0.0) else qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        }
    }

    defer qs.mlx_nax_qmm.setQmmSwizzleOverrideForTest(null);
    inline for (.{ .{ @as(u32, 0), y_swz0 }, .{ @as(u32, 2), y_swz2 } }) |pair| {
        qs.mlx_nax_qmm.setQmmSwizzleOverrideForTest(pair[0]);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.mlx_nax_qmm.q4G64Mlx(ctx.dev, &ctx.pipelines, &enc, x, w_q, scales, biases, pair[1], M, N, K, scratch);
        enc.end();
        _ = try cb.commitAndWait();
    }

    // 1) L2 tile swizzle must be 100% 0-ULP bit-for-bit identical to unswizzled.
    try std.testing.expectEqualSlices(u16, y_swz0.hostSlice(u16).?, y_swz2.hostSlice(u16).?);
    // 2) Boundary check: row 0 x col 0 = 512 * (127 * 15) = 975,360 (exact, zero INT32 saturation/truncation).
    try std.testing.expectEqual(qs.f32ToBf16(975_360.0), y_swz0.hostSlice(u16).?[0]);
}

test "gpu: Wave 16 zero-copy strided mlx_reshape view + cross-boundary fallback 0-ULP exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // Base tensor [1, 8, 24] bf16 (simulates joined_qkvi); slice [1, 8, 16] has stride [192, 24, 1].
    var host_base: [1 * 8 * 24]u16 = undefined;
    for (0..host_base.len) |i| host_base[i] = qs.f32ToBf16(@as(f32, @floatFromInt(i % 97)) * 0.25 - 12.0);
    const base_arr = m.mlx_array_new_data(&host_base, &[_]c_int{ 1, 8, 24 }, 3, .bfloat16);
    defer _ = m.mlx_array_free(base_arr);

    const st3 = [_]c_int{ 1, 1, 1 };
    var sl = m.mlx_array_new();
    defer _ = m.mlx_array_free(sl);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&sl, base_arr, &[_]c_int{ 0, 0, 4 }, 3, &[_]c_int{ 1, 8, 20 }, 3, &st3, 3, s));

    // 1) Zero-copy strided reshape [1, 8, 16] -> [1, 8, 4, 4]: must remain a non-contiguous view!
    var view4 = m.mlx_array_new();
    defer _ = m.mlx_array_free(view4);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&view4, sl, &[_]c_int{ 1, 8, 4, 4 }, 4, s));
    var is_rc = true;
    try std.testing.expectEqual(@as(c_int, 0), m._mlx_array_is_row_contiguous(&is_rc, view4));
    try std.testing.expect(!is_rc);

    // Materialize view4 via mlx_copy and compare bit-for-bit against host reference.
    var view4_c = m.mlx_array_new();
    defer _ = m.mlx_array_free(view4_c);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&view4_c, view4, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(view4_c));
    const got4 = m.mlx_array_data_bfloat16(view4_c).?;
    for (0..8) |t| {
        for (0..16) |c| {
            try std.testing.expectEqual(host_base[t * 24 + 4 + c], got4[t * 16 + c]);
        }
    }

    // 2) Cross-boundary reshape [1, 8, 16] -> [32, 4]: must fall back to contiguous copy & match bit-for-bit!
    var cross2 = m.mlx_array_new();
    defer _ = m.mlx_array_free(cross2);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&cross2, sl, &[_]c_int{ 32, 4 }, 2, s));
    var cross_rc = false;
    try std.testing.expectEqual(@as(c_int, 0), m._mlx_array_is_row_contiguous(&cross_rc, cross2));
    try std.testing.expect(cross_rc);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(cross2));
    const got2 = m.mlx_array_data_bfloat16(cross2).?;
    for (0..8) |t| {
        for (0..16) |c| {
            try std.testing.expectEqual(host_base[t * 24 + 4 + c], got2[t * 16 + c]);
        }
    }
}

test "gpu: SlabPool warmBufferPool (16 MiB), budget=0 no-op, and immediate from_pool hits" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var pool = try qs.SlabPool.init(std.testing.allocator, ctx.dev, ctx.queue);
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
        for (held[0..held_n]) |pb| pool.release(pb, 0);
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

    for (held[0..held_n]) |pb| pool.release(pb, 0);
    try std.testing.expectEqual(warmed, pool.pooledBytes());

    pool.clearCache();
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());
}

test "gpu: SlabPool custom warmSpecs respects counts, budget, and cache limit" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var pool = try qs.SlabPool.init(std.testing.allocator, ctx.dev, ctx.queue);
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
    defer pool.release(a0, 0);
    const a1 = try pool.acquire(256 * 1024);
    defer pool.release(a1, 0);
    const a2 = try pool.acquire(256 * 1024);
    defer pool.release(a2, 0);
    const a3 = try pool.acquire(256 * 1024);
    defer pool.release(a3, 0);
    try std.testing.expect(a0.from_pool);
    try std.testing.expect(a1.from_pool);
    try std.testing.expect(a2.from_pool);
    try std.testing.expect(!a3.from_pool);

    // 2x 2 MiB slabs hit the pool immediately.
    const b0 = try pool.acquireForGpu(2 * 1024 * 1024);
    defer pool.release(b0, 0);
    const b1 = try pool.acquireForGpu(2 * 1024 * 1024);
    defer pool.release(b1, 0);
    try std.testing.expect(b0.from_pool);
    try std.testing.expect(b1.from_pool);

    // Verify `max_pool_bytes` cap is strictly respected even when `budget_bytes` is larger.
    var capped = try qs.SlabPool.init(std.testing.allocator, ctx.dev, ctx.queue);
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
    try std.testing.expectEqual(@as(usize, 0), m.qs_mlx_prewarm_pool(0));
    try std.testing.expectEqual(@as(usize, 0), m.prewarmPool(0));
    try std.testing.expectEqual(@as(usize, 0), m.prewarmPoolSpecs(&.{}, 4 * 1024 * 1024));

    // Reset cache so we verify exact bytes warmed through C-ABI + Zig spec helpers.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_clear_cache());

    const c_warmed = m.qs_mlx_prewarm_pool(8 * 1024 * 1024);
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

test "gpu: Wave 19 baked ReplayGraph cached-IMP batch replay 0-ULP parity (scheduled/none/every_cmd + inline_bytes + patch_offset)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    // Two disjoint 128-element slices inside a single patch buffer to exercise non-zero patch_rel_offset.
    const n_elems: usize = 128;
    const slice_bytes: usize = n_elems * @sizeOf(u16);
    const in_t = try arena.allocTensor(&.{ @intCast(n_elems * 2) }, .bfloat16);
    const ref_t = try arena.allocTensor(&.{ @intCast(n_elems * 2) }, .bfloat16);
    const baked_t = try arena.allocTensor(&.{ @intCast(n_elems * 2) }, .bfloat16);
    const mid_t = try arena.allocTensor(&.{ @intCast(n_elems) }, .bfloat16);

    const in_u16: [*]u16 = @ptrCast(@alignCast(in_t.host_ptr.?));
    for (0..n_elems * 2) |i| {
        in_u16[i] = qs.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(i)) - 64)) * 0.125);
    }

    const src =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\struct ScaleParams { uint count; float scale; float bias; };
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
    const Params = extern struct { count: u32, scale: f32, bias: f32 };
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
        try b0.bindBuffer(1, mid_t.mtl_buf.?, mid_t.byte_offset);
        try b0.bindBytes(2, std.mem.asBytes(&p0));
        try b0.finish(pso, .{ @intCast(n_elems), 1, 1 }, .{ 64, 1, 1 }, false, false);

        var b1 = graph.beginCmd();
        try b1.bindBuffer(0, mid_t.mtl_buf.?, mid_t.byte_offset);
        try b1.bindPatchSlotOffset(1, 1, slice_bytes);
        try b1.bindBytes(2, std.mem.asBytes(&p1));
        try b1.finish(pso, .{ @intCast(n_elems), 1, 1 }, .{ 64, 1, 1 }, false, true);
    }

    const modes = [_]qs.ReplayGraph.BarrierMode{ .scheduled, .every_cmd, .none };
    const ref_u16: [*]u16 = @ptrCast(@alignCast(ref_t.host_ptr.?));
    const got_u16: [*]u16 = @ptrCast(@alignCast(baked_t.host_ptr.?));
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
}

test "gpu: Wave 20 SlabPool purge-on-evict, pendingFreeBytes, committed-epoch backpressure, and residency commit" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var pool = try qs.SlabPool.init(std.testing.allocator, ctx.dev, ctx.queue);
    defer pool.deinit();

    const MiB: usize = 1024 * 1024;
    // Cap pool at 32 MiB so 3x 16 MiB slabs trigger eviction/pending_free + purgeBuffer cleanly.
    _ = pool.setCacheLimit(32 * MiB);

    const WaitTracker = struct {
        ev: qs.Event,
        submitted: std.atomic.Value(u64) = .init(0),
        waits: usize = 0,

        fn onWait(raw: *anyopaque, target_epochs: qs.pool.EpochVec) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.waits += 1;
            if (target_epochs[0] > 0) {
                self.ev.signalCpu(target_epochs[0]);
            }
        }
    };

    var tracker = WaitTracker{ .ev = pool.event };
    pool.registerStreamSubmittedEpoch(0, &tracker.submitted);
    pool.setBackpressureWaiter(&tracker, &WaitTracker.onWait);
    defer {
        pool.setBackpressureWaiter(null, null);
        pool.registerStreamSubmittedEpoch(0, null);
    }

    // Acquire three 16 MiB slabs and retire them with committed GPU epochs (1, 2, 3).
    const s1 = try pool.acquireForGpu(16 * MiB);
    const s2 = try pool.acquireForGpu(16 * MiB);
    const s3 = try pool.acquireForGpu(16 * MiB);
    tracker.submitted.store(3, .release);

    pool.release(s1, 1); // enters bucket (live=16 MiB)
    pool.release(s2, 2); // enters bucket (live=32 MiB)
    pool.release(s3, 3); // exceeds 32 MiB while in-flight -> enters pending_free (16 MiB)
    try std.testing.expectEqual(@as(usize, 32 * MiB), pool.pooledBytes());
    try std.testing.expectEqual(@as(usize, 16 * MiB), pool.pendingFreeBytes());

    // Acquiring a different 24 MiB class (>= 16 MiB miss) triggers committed-epoch backpressure,
    // advancing epoch 3 -> reaping pending_free (purgeBuffer + deinit) & evicting completed buckets.
    const s4 = try pool.acquireForGpu(24 * MiB);
    defer pool.release(s4, 0);
    try std.testing.expect(tracker.waits >= 1);
    try std.testing.expectEqual(@as(usize, 0), pool.pendingFreeBytes());
    try std.testing.expect(pool.pooledBytes() <= 8 * MiB);

    // Verify `topUpSpecs` sums colliding same-class specs minus initial existing slabs.
    var topup = try qs.SlabPool.init(std.testing.allocator, ctx.dev, ctx.queue);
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
    var pool = try qs.SlabPool.init(std.testing.allocator, ctx.dev, ctx.queue);
    defer pool.deinit();
    _ = pool.setCacheLimit(96 * MiB);

    const small_s = try pool.acquireForGpu(1 * MiB);
    pool.release(small_s, 0); // older lru_seq (1 MiB)
    const huge_s = try pool.acquireForGpu(64 * MiB);
    pool.release(huge_s, 0); // newer lru_seq (64 MiB)
    try std.testing.expectEqual(@as(usize, 65 * MiB), pool.pooledBytes());

    _ = pool.setCacheLimit(32 * MiB);
    // Huge 64 MiB slab must be evicted first, leaving the older 1 MiB slab intact!
    try std.testing.expectEqual(@as(usize, 1 * MiB), pool.pooledBytes());
    const small_reuse = try pool.acquireForGpu(1 * MiB);
    defer pool.release(small_reuse, 0);
    try std.testing.expectEqual(small_s.buf.raw, small_reuse.buf.raw);

    // 2. `mlx_empty` + `mlx_slice_update_inplace` roundtrip (zero GPU fill dispatch).
    const m = qs.mlx;
    const gs = m.gpuStream();
    var dst = m.mlx_array_new();
    defer _ = m.mlx_array_free(dst);
    const dst_sh = [_]c_int{ 1, 2, 8, 4 };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_empty(&dst, &dst_sh, 4, .float32, gs));

    var vals: [32]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i + 1)) * 0.5;
    const src_sh = [_]c_int{ 1, 2, 4, 4 };
    const src = m.mlx_array_new_data(&vals, &src_sh, 4, .float32);
    defer _ = m.mlx_array_free(src);
    const st0 = [_]c_int{ 0, 0, 0, 0 };
    const sp4 = [_]c_int{ 1, 2, 4, 4 };
    const sr4 = [_]c_int{ 1, 1, 1, 1 };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(dst, src, &st0, 4, &sp4, 4, &sr4, 4, gs));

    var view = m.mlx_array_new();
    defer _ = m.mlx_array_free(view);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&view, dst, &st0, 4, &sp4, 4, &sr4, 4, gs));
    var contig = m.mlx_array_new();
    defer _ = m.mlx_array_free(contig);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&contig, view, false, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const got = m.mlx_array_data_float32(contig).?;
    for (vals, 0..) |exp, i| {
        try std.testing.expectEqual(exp, got[i]);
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

    // B=256 strided fast path (non-contiguous transposed 4x1 -> 1x4 inputs).
    var strided_src: [256]m.mlx_array = undefined;
    var strided_t: [256]m.mlx_array = undefined;
    const perm_t = [_]c_int{ 1, 0 };
    for (0..256) |i| {
        var col: [4]f32 = .{ @floatFromInt(i), @floatFromInt(i + 10), @floatFromInt(i + 20), @floatFromInt(i + 30) };
        const csh = [_]c_int{ 4, 1 };
        strided_src[i] = m.mlx_array_new_data(&col, &csh, 2, .float32);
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
        for (0..4) |j| {
            try std.testing.expectEqual(@as(f32, @floatFromInt(i + j * 10)), cat256_s_ptr[i * 4 + j]);
        }
    }

    // B=257 fallback path (> CONCAT_FAST_MAX).
    const vec257 = m.mlx_vector_array_new_data(&parts257, 257);
    defer _ = m.mlx_vector_array_free(vec257);
    var cat257 = m.mlx_array_new();
    defer _ = m.mlx_array_free(cat257);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&cat257, vec257, 0, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const cat257_ptr = m.mlx_array_data_float32(cat257).?;
    try std.testing.expectEqual(@as(f32, 256.0), cat257_ptr[256 * 4 + 0]);
    try std.testing.expectEqual(@as(f32, 259.0), cat257_ptr[256 * 4 + 3]);

    // 4. `setStreamCbDispatches` / `qs_mlx_set_stream_cb_dispatches` tune, clamp & restore.
    const prev0 = m.setStreamCbDispatches(512);
    const prev1 = m.qs_mlx_set_stream_cb_dispatches(99999);
    try std.testing.expectEqual(@as(u32, 512), prev1);
    const prev_clamped = m.qs_mlx_set_stream_cb_dispatches(0);
    try std.testing.expectEqual(@as(u32, 8192), prev_clamped);
    const prev2 = m.setStreamCbDispatches(prev0);
    try std.testing.expectEqual(prev0, prev2);
}

test "gpu 35: Wave 22 BM=128 WM=8 Q4-G64 INT8 NAX 0-ULP parity & 4 KiB MedConstRing roundtrip" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    if (ctx.dev.info.supportsNax()) {
        var arena = try ctx.createArena(64 * 1024 * 1024);
        defer arena.deinit();

        // Verify 0-ULP bit-for-bit parity between BM=64 (WM=4) and BM=128 (WM=8) on aligned (M=256)
        // and unaligned edge (M=133, M=193) shapes at N=10240 (tiles_n=160, triggers BM=128).
        const N: u32 = 10240;
        const K: u32 = 256;
        const ng64: u32 = K / 64;
        const k_words: u32 = K / 8;

        const w_q = try arena.allocTensor(&.{ @intCast(N), @intCast(k_words) }, .uint32);
        const scales = try arena.allocTensor(&.{ @intCast(N), @intCast(ng64) }, .bfloat16);
        const biases = try arena.allocTensor(&.{ @intCast(N), @intCast(ng64) }, .bfloat16);

        var rng: u64 = 0x22AA_9988_7766_5544;
        for (w_q.hostSlice(u32).?) |*v| v.* = lcgNext(&rng);
        for (scales.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.01, 0.25));
        for (biases.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));

        defer qs.mlx_nax_qmm.setQmmBm128OverrideForTest(null);
        for ([_]u32{ 256, 133, 193 }) |M| {
            const x = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
            const y64 = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
            const y128 = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
            for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
            @memset(y64.hostSlice(u16).?, 0x1234);
            @memset(y128.hostSlice(u16).?, 0x5678);
            const sb = qs.mlx_nax_qmm.scratchBytesNeeded(ctx.dev, M, N, K, 4, x.byte_offset, w_q.byte_offset, scales.byte_offset);
            const scratch = try arena.allocTensor(&.{@intCast(@max(sb, 4096))}, .uint8);

            qs.mlx_nax_qmm.setQmmBm128OverrideForTest(false);
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.mlx_nax_qmm.q4G64Mlx(ctx.dev, &ctx.pipelines, &enc, x, w_q, scales, biases, y64, M, N, K, scratch);
                enc.end();
                _ = try cb.commitAndWait();
            }
            qs.mlx_nax_qmm.setQmmBm128OverrideForTest(true);
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.mlx_nax_qmm.q4G64Mlx(ctx.dev, &ctx.pipelines, &enc, x, w_q, scales, biases, y128, M, N, K, scratch);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expectEqualSlices(u16, y64.hostSlice(u16).?, y128.hostSlice(u16).?);
        }
    }

    // Verify TinyConstRing/MedConstRing/HostBox boundary payloads (256 B, 260 B, 4096 B, 4100 B)
    // and >64 consecutive pinned MedConstRing slots (cursor advance past busy run).
    const m = qs.mlx;
    const gs = m.gpuStream();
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

test "gpu 36: Wave 23 MathOrder.fast_lossless NAX QMM/GEMM/SDPA repeat determinism & accuracy" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!ctx.dev.info.supportsNax()) return;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    defer qs.types.setMathOrder(null);

    // 1. Q4-G64 INT8 NAX QMM (`BM=128`, M=128, N=8192, K=256)
    const M: u32 = 128;
    const N: u32 = 8192;
    const K: u32 = 256;
    const x = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
    const w_q = try arena.allocTensor(&.{ @intCast(N), @intCast(K / 8) }, .uint32);
    const scales = try arena.allocTensor(&.{ @intCast(N), @intCast(K / 64) }, .bfloat16);
    const biases = try arena.allocTensor(&.{ @intCast(N), @intCast(K / 64) }, .bfloat16);
    const y_mlx = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
    const y_fast1 = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
    const y_fast2 = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

    var rng: u64 = 0x23FF_1122_3344_5566;
    for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
    for (w_q.hostSlice(u32).?) |*v| v.* = lcgNext(&rng);
    for (scales.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.01, 0.25));
    for (biases.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    @memset(y_mlx.hostSlice(u16).?, 0x1111);
    @memset(y_fast1.hostSlice(u16).?, 0x2222);
    @memset(y_fast2.hostSlice(u16).?, 0x3333);

    const sb = qs.mlx_nax_qmm.scratchBytesNeeded(ctx.dev, M, N, K, 4, x.byte_offset, w_q.byte_offset, scales.byte_offset);
    const scratch = try arena.allocTensor(&.{@intCast(@max(sb, 4096))}, .uint8);

    qs.types.setMathOrder(.mlx);
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc, x, w_q, scales, biases, y_mlx, scratch);
        enc.end();
        _ = try cb.commitAndWait();
    }
    qs.types.setMathOrder(.fast_lossless);
    for ([_]qs.Tensor{ y_fast1, y_fast2 }) |yo| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc, x, w_q, scales, biases, yo, scratch);
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqualSlices(u16, y_fast1.hostSlice(u16).?, y_fast2.hostSlice(u16).?);
    for (y_mlx.hostSlice(u16).?, y_fast1.hostSlice(u16).?) |rb, fb| {
        const rv = qs.bf16ToF32(rb);
        const diff = @abs(rv - qs.bf16ToF32(fb));
        try std.testing.expect(diff <= @max(@as(f32, 0.125), 0.01 * @abs(rv)));
    }

    // 2. BF16 NAX GEMM (`M=64, N=128, K=256`, `.fast` vs `.precise`)
    const gx = try arena.allocTensor(&.{ 64, 256 }, .bfloat16);
    const gw = try arena.allocTensor(&.{ 128, 256 }, .bfloat16);
    const gy_mlx = try arena.allocTensor(&.{ 64, 128 }, .bfloat16);
    const gy_f1 = try arena.allocTensor(&.{ 64, 128 }, .bfloat16);
    const gy_f2 = try arena.allocTensor(&.{ 64, 128 }, .bfloat16);
    for (gx.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    for (gw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    @memset(gy_mlx.hostSlice(u16).?, 0x1111);
    @memset(gy_f1.hostSlice(u16).?, 0x2222);
    @memset(gy_f2.hostSlice(u16).?, 0x3333);
    qs.types.setMathOrder(.mlx);
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, gx, gw, gy_mlx);
        enc.end();
        _ = try cb.commitAndWait();
    }
    qs.types.setMathOrder(.fast_lossless);
    for ([_]qs.Tensor{ gy_f1, gy_f2 }) |yo| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, gx, gw, yo);
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqualSlices(u16, gy_f1.hostSlice(u16).?, gy_f2.hostSlice(u16).?);
    for (gy_mlx.hostSlice(u16).?, gy_f1.hostSlice(u16).?) |rb, fb| {
        const rv = qs.bf16ToF32(rb);
        const diff = @abs(rv - qs.bf16ToF32(fb));
        try std.testing.expect(diff <= @max(@as(f32, 0.125), 0.01 * @abs(rv)));
    }

    // 3. Full NAX Flash SDPA (`B=1, HQ=4, HKV=2, SQ=64, SK=64, D=128` causal, `.fast` vs `.precise`)
    const sq = try arena.allocTensor(&.{ 1, 4, 64, 128 }, .bfloat16);
    const sk = try arena.allocTensor(&.{ 1, 2, 64, 128 }, .bfloat16);
    const sv = try arena.allocTensor(&.{ 1, 2, 64, 128 }, .bfloat16);
    const so_mlx = try arena.allocTensor(&.{ 1, 4, 64, 128 }, .bfloat16);
    const so_f1 = try arena.allocTensor(&.{ 1, 4, 64, 128 }, .bfloat16);
    const so_f2 = try arena.allocTensor(&.{ 1, 4, 64, 128 }, .bfloat16);
    for (sq.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    for (sk.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    for (sv.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    @memset(so_mlx.hostSlice(u16).?, 0x1111);
    @memset(so_f1.hostSlice(u16).?, 0x2222);
    @memset(so_f2.hostSlice(u16).?, 0x3333);
    const sc: f32 = 1.0 / @sqrt(@as(f32, 128.0));
    qs.types.setMathOrder(.mlx);
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, sq, sk, sv, so_mlx, sc, true);
        enc.end();
        _ = try cb.commitAndWait();
    }
    qs.types.setMathOrder(.fast_lossless);
    for ([_]qs.Tensor{ so_f1, so_f2 }) |yo| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, sq, sk, sv, yo, sc, true);
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqualSlices(u16, so_f1.hostSlice(u16).?, so_f2.hostSlice(u16).?);
    for (so_mlx.hostSlice(u16).?, so_f1.hostSlice(u16).?) |rb, fb| {
        const rv = qs.bf16ToF32(rb);
        const diff = @abs(rv - qs.bf16ToF32(fb));
        try std.testing.expect(diff <= @max(@as(f32, 0.05), 0.01 * @abs(rv)));
    }
}

fn refDecodeE4m3(code: u8) f32 {
    const v: u16 = code & 0x7F;
    const u: u16 = (v << 7) | (((v + 1) >> 7) << 14) | (@as(u16, code & 0x80) << 8);
    return @as(f32, @floatCast(@as(f16, @bitCast(u)) * 256.0));
}

fn refDecodeE8m0(code: u8) f32 {
    if (code == 0) return 0.0; // GPU flushes 2^-127 * 1.0 subnormal to 0
    if (code == 0xFF) return std.math.nan(f32);
    return @bitCast(@as(u32, code) << 23);
}

fn f32BitsMatchOrBothNan(a: f32, b: f32) bool {
    if (std.math.isNan(b)) return std.math.isNan(a);
    return @as(u32, @bitCast(a)) == @as(u32, @bitCast(b));
}

test "gpu 37: MXFP8 / MXFP4 / NVFP4 dequant (all codes, uint32 & uint8) & quant roundtrip" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    const alloc = std.testing.allocator;

    // 1. Exhaustive 256-code scale decode parity for MXFP4 (UE8M0) and NVFP4 (E4M3FN).
    {
        const words_mx: [256 * 4]u32 = @splat(0x22222222); // every E2M1 nibble = 1.0 (code 2)
        const words_nv: [256 * 2]u32 = @splat(0x22222222);
        var codes: [256]u8 = undefined;
        for (&codes, 0..) |*c, i| c.* = @intCast(i);

        const w_mx = m.mlx_array_new_data(&words_mx, &[_]c_int{ 1, 256 * 4 }, 2, .uint32);
        defer _ = m.mlx_array_free(w_mx);
        const w_nv = m.mlx_array_new_data(&words_nv, &[_]c_int{ 1, 256 * 2 }, 2, .uint32);
        defer _ = m.mlx_array_free(w_nv);
        const sc = m.mlx_array_new_data(&codes, &[_]c_int{ 1, 256 }, 2, .uint8);
        defer _ = m.mlx_array_free(sc);

        var dq_mx = m.mlx_array_new();
        defer _ = m.mlx_array_free(dq_mx);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_dequantize(&dq_mx, w_mx, sc, .{}, m.mlx_optional_int.some(32), m.mlx_optional_int.some(4), "mxfp4", .{}, m.mlx_optional_dtype.some(.float32), gs));

        var dq_nv = m.mlx_array_new();
        defer _ = m.mlx_array_free(dq_nv);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_dequantize(&dq_nv, w_nv, sc, .{}, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", .{}, m.mlx_optional_dtype.some(.float32), gs));

        // NVFP4 with global_scale = 2.0f
        const gs_val = [_]f32{2.0};
        const gsc_arr = m.mlx_array_new_data(&gs_val, &[_]c_int{1}, 1, .float32);
        defer _ = m.mlx_array_free(gsc_arr);
        var dq_nv_gs = m.mlx_array_new();
        defer _ = m.mlx_array_free(dq_nv_gs);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_dequantize(&dq_nv_gs, w_nv, sc, .{}, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", gsc_arr, m.mlx_optional_dtype.some(.float32), gs));

        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const mx_ptr = m.mlx_array_data_float32(dq_mx).?;
        const nv_ptr = m.mlx_array_data_float32(dq_nv).?;
        const nv_gs_ptr = m.mlx_array_data_float32(dq_nv_gs).?;
        for (0..256) |code| {
            const exp_mx = refDecodeE8m0(@intCast(code));
            const exp_nv = refDecodeE4m3(@intCast(code));
            try std.testing.expect(f32BitsMatchOrBothNan(mx_ptr[code * 32], exp_mx));
            try std.testing.expect(f32BitsMatchOrBothNan(nv_ptr[code * 16], exp_nv));
            try std.testing.expect(f32BitsMatchOrBothNan(nv_gs_ptr[code * 16], exp_nv * (2.0 / 2688.0)));
        }
    }

    // 2. Exhaustive 16-code E2M1 decode check (-0.0 preserved for code 8 = 0x80000000).
    {
        const words = [_]u32{ 0x76543210, 0xFEDCBA98, 0x76543210, 0xFEDCBA98 };
        const scale = [_]u8{127};
        const w = m.mlx_array_new_data(&words, &[_]c_int{ 1, 4 }, 2, .uint32);
        defer _ = m.mlx_array_free(w);
        const sc = m.mlx_array_new_data(&scale, &[_]c_int{ 1, 1 }, 2, .uint8);
        defer _ = m.mlx_array_free(sc);
        var dq = m.mlx_array_new();
        defer _ = m.mlx_array_free(dq);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_dequantize(&dq, w, sc, .{}, m.mlx_optional_int.some(32), m.mlx_optional_int.some(4), "mxfp4", .{}, m.mlx_optional_dtype.some(.float32), gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const got = m.mlx_array_data_float32(dq).?[0..16];
        const expected = [_]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };
        for (got, expected) |g, e| {
            try std.testing.expectEqual(@as(u32, @bitCast(e)), @as(u32, @bitCast(g)));
        }
    }

    // 3. MXFP8 dequant parity between uint32 [N, K/4] and uint8 [N, K] packed layouts, plus quant roundtrip.
    {
        const N: usize = 16;
        const K: usize = 128;
        const x_vals = try alloc.alloc(u16, N * K);
        defer alloc.free(x_vals);
        var rng: u64 = 0x37A1_5566_7788_99AA;
        for (x_vals) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -3.0, 3.0));
        const x_arr = m.mlx_array_new_data(@ptrCast(x_vals.ptr), &[_]c_int{ @intCast(N), @intCast(K) }, 2, .bfloat16);
        defer _ = m.mlx_array_free(x_arr);

        // Quantize MXFP8 -> 2-element vector {w_u32, scales_u8}
        var qvec8 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(qvec8);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&qvec8, x_arr, m.mlx_optional_int.some(32), m.mlx_optional_int.some(8), "mxfp8", .{}, gs));
        try std.testing.expectEqual(@as(usize, 2), m.mlx_vector_array_size(qvec8));
        var w8_u32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(w8_u32);
        var s8 = m.mlx_array_new();
        defer _ = m.mlx_array_free(s8);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&w8_u32, qvec8, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&s8, qvec8, 1));
        try std.testing.expectEqual(m.mlx_dtype.uint32, m.mlx_array_dtype(w8_u32));
        try std.testing.expectEqual(m.mlx_dtype.uint8, m.mlx_array_dtype(s8));

        // Build identical uint8 [N, K] view of packed bytes.
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const w8_raw = m.mlx_array_data_uint32(w8_u32).?;
        const w8_u8 = m.mlx_array_new_data(@ptrCast(w8_raw), &[_]c_int{ @intCast(N), @intCast(K) }, 2, .uint8);
        defer _ = m.mlx_array_free(w8_u8);

        var dq8_from_u32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(dq8_from_u32);
        var dq8_from_u8 = m.mlx_array_new();
        defer _ = m.mlx_array_free(dq8_from_u8);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_dequantize(&dq8_from_u32, w8_u32, s8, .{}, m.mlx_optional_int.some(32), m.mlx_optional_int.some(8), "mxfp8", .{}, m.mlx_optional_dtype.some(.float32), gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_dequantize(&dq8_from_u8, w8_u8, s8, .{}, m.mlx_optional_int.some(32), m.mlx_optional_int.some(8), "mxfp8", .{}, m.mlx_optional_dtype.some(.float32), gs));

        // Quantize MXFP4 roundtrip
        var qvec4 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(qvec4);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&qvec4, x_arr, m.mlx_optional_int.some(32), m.mlx_optional_int.some(4), "mxfp4", .{}, gs));
        try std.testing.expectEqual(@as(usize, 2), m.mlx_vector_array_size(qvec4));
        var w4_u32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(w4_u32);
        var s4 = m.mlx_array_new();
        defer _ = m.mlx_array_free(s4);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&w4_u32, qvec4, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&s4, qvec4, 1));
        var dq4 = m.mlx_array_new();
        defer _ = m.mlx_array_free(dq4);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_dequantize(&dq4, w4_u32, s4, .{}, m.mlx_optional_int.some(32), m.mlx_optional_int.some(4), "mxfp4", .{}, m.mlx_optional_dtype.some(.float32), gs));

        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const d32 = m.mlx_array_data_float32(dq8_from_u32).?[0 .. N * K];
        const d8 = m.mlx_array_data_float32(dq8_from_u8).?[0 .. N * K];
        const d4 = m.mlx_array_data_float32(dq4).?[0 .. N * K];
        var max_err8: f32 = 0.0;
        var max_err4: f32 = 0.0;
        for (0..N * K) |i| {
            // uint32 and uint8 packed layouts must dequantize bit-for-bit identically.
            try std.testing.expectEqual(@as(u32, @bitCast(d32[i])), @as(u32, @bitCast(d8[i])));
            const ref = qs.bf16ToF32(x_vals[i]);
            max_err8 = @max(max_err8, @abs(d32[i] - ref));
            max_err4 = @max(max_err4, @abs(d4[i] - ref));
        }
        try std.testing.expect(max_err8 <= 0.25);
        try std.testing.expect(max_err4 <= 1.0);
    }
}

test "gpu 38: MXFP8 / MXFP4 / NVFP4 QMV row-invariance (M=1 vs M=4, 2D & 3D) & NAX QMM (M=64, 512)" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    const alloc = std.testing.allocator;

    const N: usize = 96; // non-multiple of 64 -> exercises both full 64x64 and edge tiles
    const K: usize = 256;
    var rng: u64 = 0x38BB_1234_5678_9ABC;

    const ModeSpec = struct { name: [*:0]const u8, group: c_int, bits: c_int };
    const specs = [_]ModeSpec{
        .{ .name = "mxfp8", .group = 32, .bits = 8 },
        .{ .name = "mxfp4", .group = 32, .bits = 4 },
        .{ .name = "nvfp4", .group = 16, .bits = 4 },
    };

    const wf_vals = try alloc.alloc(u16, N * K);
    defer alloc.free(wf_vals);
    for (wf_vals) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    const wf = m.mlx_array_new_data(@ptrCast(wf_vals.ptr), &[_]c_int{ @intCast(N), @intCast(K) }, 2, .bfloat16);
    defer _ = m.mlx_array_free(wf);

    // 3D batched weights [B=3, N=96, K=256]
    const B: usize = 3;
    const wf3_vals = try alloc.alloc(u16, B * N * K);
    defer alloc.free(wf3_vals);
    for (wf3_vals) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    const wf3 = m.mlx_array_new_data(@ptrCast(wf3_vals.ptr), &[_]c_int{ @intCast(B), @intCast(N), @intCast(K) }, 3, .bfloat16);
    defer _ = m.mlx_array_free(wf3);

    for (specs) |sp| {
        var qv = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(qv);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&qv, wf, m.mlx_optional_int.some(sp.group), m.mlx_optional_int.some(sp.bits), sp.name, .{}, gs));
        var wq = m.mlx_array_new();
        defer _ = m.mlx_array_free(wq);
        var sc = m.mlx_array_new();
        defer _ = m.mlx_array_free(sc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq, qv, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc, qv, 1));

        // Dequantize once to f32 for exact CPU FP64 ground truth.
        var wdq = m.mlx_array_new();
        defer _ = m.mlx_array_free(wdq);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_dequantize(&wdq, wq, sc, .{}, m.mlx_optional_int.some(sp.group), m.mlx_optional_int.some(sp.bits), sp.name, .{}, m.mlx_optional_dtype.some(.float32), gs));

        // A. 2D QMV row invariance: M=4 vs solo M=1 for every row r in 0..4
        const M4: usize = 4;
        const x4_vals = try alloc.alloc(u16, M4 * K);
        defer alloc.free(x4_vals);
        for (x4_vals) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        const x4 = m.mlx_array_new_data(@ptrCast(x4_vals.ptr), &[_]c_int{ @intCast(M4), @intCast(K) }, 2, .bfloat16);
        defer _ = m.mlx_array_free(x4);

        var y4 = m.mlx_array_new();
        defer _ = m.mlx_array_free(y4);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&y4, x4, wq, sc, .{}, true, m.mlx_optional_int.some(sp.group), m.mlx_optional_int.some(sp.bits), sp.name, gs));

        for (0..M4) |r| {
            const x1 = m.mlx_array_new_data(@ptrCast(x4_vals[r * K ..].ptr), &[_]c_int{ 1, @intCast(K) }, 2, .bfloat16);
            defer _ = m.mlx_array_free(x1);
            var y1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(y1);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&y1, x1, wq, sc, .{}, true, m.mlx_optional_int.some(sp.group), m.mlx_optional_int.some(sp.bits), sp.name, gs));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
            const y4s = m.mlx_array_data_bfloat16(y4).?[r * N .. (r + 1) * N];
            const y1s = m.mlx_array_data_bfloat16(y1).?[0..N];
            try std.testing.expectEqualSlices(u16, y1s, y4s);
        }

        // B. 3D batched QMV row invariance: [B=3, M=4, K] vs solo [B=3, 1, K]
        var qv3 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(qv3);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&qv3, wf3, m.mlx_optional_int.some(sp.group), m.mlx_optional_int.some(sp.bits), sp.name, .{}, gs));
        var wq3 = m.mlx_array_new();
        defer _ = m.mlx_array_free(wq3);
        var sc3 = m.mlx_array_new();
        defer _ = m.mlx_array_free(sc3);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq3, qv3, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc3, qv3, 1));

        const x3_vals = try alloc.alloc(u16, B * M4 * K);
        defer alloc.free(x3_vals);
        for (x3_vals) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        const x3 = m.mlx_array_new_data(@ptrCast(x3_vals.ptr), &[_]c_int{ @intCast(B), @intCast(M4), @intCast(K) }, 3, .bfloat16);
        defer _ = m.mlx_array_free(x3);
        var y3_batch = m.mlx_array_new();
        defer _ = m.mlx_array_free(y3_batch);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&y3_batch, x3, wq3, sc3, .{}, true, m.mlx_optional_int.some(sp.group), m.mlx_optional_int.some(sp.bits), sp.name, gs));

        const x3_r2_vals = try alloc.alloc(u16, B * K);
        defer alloc.free(x3_r2_vals);
        for (0..B) |bi| {
            @memcpy(x3_r2_vals[bi * K .. (bi + 1) * K], x3_vals[(bi * M4 + 2) * K .. (bi * M4 + 3) * K]);
        }
        const x3_r2 = m.mlx_array_new_data(@ptrCast(x3_r2_vals.ptr), &[_]c_int{ @intCast(B), 1, @intCast(K) }, 3, .bfloat16);
        defer _ = m.mlx_array_free(x3_r2);
        var y3_solo = m.mlx_array_new();
        defer _ = m.mlx_array_free(y3_solo);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&y3_solo, x3_r2, wq3, sc3, .{}, true, m.mlx_optional_int.some(sp.group), m.mlx_optional_int.some(sp.bits), sp.name, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const y3b = m.mlx_array_data_bfloat16(y3_batch).?;
        const y3s = m.mlx_array_data_bfloat16(y3_solo).?;
        for (0..B) |bi| {
            try std.testing.expectEqualSlices(u16, y3s[bi * N .. (bi + 1) * N], y3b[(bi * M4 + 2) * N .. (bi * M4 + 3) * N]);
        }

        // C. NAX QMM at M=64 and M=512 (repeat determinism + FP64 accuracy vs dequantized weights)
        const wdq_s = m.mlx_array_data_float32(wdq).?[0 .. N * K];
        for ([_]usize{ 64, 512 }) |M_big| {
            const xb_vals = try alloc.alloc(u16, M_big * K);
            defer alloc.free(xb_vals);
            for (xb_vals) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
            const xb = m.mlx_array_new_data(@ptrCast(xb_vals.ptr), &[_]c_int{ @intCast(M_big), @intCast(K) }, 2, .bfloat16);
            defer _ = m.mlx_array_free(xb);

            var ya = m.mlx_array_new();
            defer _ = m.mlx_array_free(ya);
            var yb = m.mlx_array_new();
            defer _ = m.mlx_array_free(yb);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&ya, xb, wq, sc, .{}, true, m.mlx_optional_int.some(sp.group), m.mlx_optional_int.some(sp.bits), sp.name, gs));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&yb, xb, wq, sc, .{}, true, m.mlx_optional_int.some(sp.group), m.mlx_optional_int.some(sp.bits), sp.name, gs));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));

            const yas = m.mlx_array_data_bfloat16(ya).?[0 .. M_big * N];
            const ybs = m.mlx_array_data_bfloat16(yb).?[0 .. M_big * N];
            try std.testing.expectEqualSlices(u16, yas, ybs);

            // Spot-check first, middle, and edge rows/cols against CPU FP64 reference.
            const check_rows = [_]usize{ 0, 17, M_big / 2, M_big - 1 };
            var max_err: f32 = 0.0;
            for (check_rows) |row| {
                for (0..N) |col| {
                    var acc: f64 = 0.0;
                    for (0..K) |k_idx| {
                        acc += @as(f64, qs.bf16ToF32(xb_vals[row * K + k_idx])) * @as(f64, wdq_s[col * K + k_idx]);
                    }
                    const got = qs.bf16ToF32(yas[row * N + col]);
                    max_err = @max(max_err, @abs(@as(f32, @floatCast(acc)) - got));
                }
            }
            try std.testing.expect(max_err <= 0.15);
        }
    }
}

test "gpu 39: MXFP4 / MXFP8 / NVFP4 gather QMM (E=16, indexed & MoE broadcast) determinism & parity" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    const alloc = std.testing.allocator;

    const E: usize = 16;
    const N: usize = 64;
    const K: usize = 128;
    const T: usize = 8;
    const TOPK: usize = 2;
    var rng: u64 = 0x39CC_CAFE_BABE_1024;

    const wf_vals = try alloc.alloc(u16, E * N * K);
    defer alloc.free(wf_vals);
    for (wf_vals) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    const wf = m.mlx_array_new_data(@ptrCast(wf_vals.ptr), &[_]c_int{ @intCast(E), @intCast(N), @intCast(K) }, 3, .bfloat16);
    defer _ = m.mlx_array_free(wf);

    const x_vals = try alloc.alloc(u16, T * K);
    defer alloc.free(x_vals);
    for (x_vals) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    const x_arr = m.mlx_array_new_data(@ptrCast(x_vals.ptr), &[_]c_int{ @intCast(T), 1, @intCast(K) }, 3, .bfloat16);
    defer _ = m.mlx_array_free(x_arr);

    var lhs_ids: [T * TOPK]i32 = undefined;
    var rhs_ids: [T * TOPK]u32 = undefined;
    for (0..T) |t_i| {
        for (0..TOPK) |k_i| {
            lhs_ids[t_i * TOPK + k_i] = @intCast(t_i);
            rhs_ids[t_i * TOPK + k_i] = @intCast((t_i * 3 + k_i * 5 + 1) % E);
        }
    }
    const lhs_arr = m.mlx_array_new_data(&lhs_ids, &[_]c_int{ @intCast(T), @intCast(TOPK) }, 2, .int32);
    defer _ = m.mlx_array_free(lhs_arr);
    const rhs_arr = m.mlx_array_new_data(&rhs_ids, &[_]c_int{ @intCast(T), @intCast(TOPK) }, 2, .uint32);
    defer _ = m.mlx_array_free(rhs_arr);

    const ModeSpec = struct { name: [*:0]const u8, group: c_int, bits: c_int };
    for ([_]ModeSpec{
        .{ .name = "mxfp4", .group = 32, .bits = 4 },
        .{ .name = "mxfp8", .group = 32, .bits = 8 },
        .{ .name = "nvfp4", .group = 16, .bits = 4 },
    }) |sp| {
        var qv = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(qv);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&qv, wf, m.mlx_optional_int.some(sp.group), m.mlx_optional_int.some(sp.bits), sp.name, .{}, gs));
        var wq = m.mlx_array_new();
        defer _ = m.mlx_array_free(wq);
        var sc = m.mlx_array_new();
        defer _ = m.mlx_array_free(sc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq, qv, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc, qv, 1));

        var wdq = m.mlx_array_new();
        defer _ = m.mlx_array_free(wdq);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_dequantize(&wdq, wq, sc, .{}, m.mlx_optional_int.some(sp.group), m.mlx_optional_int.some(sp.bits), sp.name, .{}, m.mlx_optional_dtype.some(.float32), gs));

        // 1. Explicit lhs_indices + rhs_indices (run twice for 0-ULP repeat determinism)
        var y1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(y1);
        var y2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(y2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_gather_qmm(&y1, x_arr, wq, sc, .{}, lhs_arr, rhs_arr, true, m.mlx_optional_int.some(sp.group), m.mlx_optional_int.some(sp.bits), sp.name, .{}, false, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_gather_qmm(&y2, x_arr, wq, sc, .{}, lhs_arr, rhs_arr, true, m.mlx_optional_int.some(sp.group), m.mlx_optional_int.some(sp.bits), sp.name, .{}, false, gs));

        // 2. MoE broadcast with empty lhs_indices (must match explicit lhs_indices bit-for-bit!)
        var y_bcast = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_bcast);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_gather_qmm(&y_bcast, x_arr, wq, sc, .{}, .{}, rhs_arr, true, m.mlx_optional_int.some(sp.group), m.mlx_optional_int.some(sp.bits), sp.name, .{}, false, gs));

        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const total = T * TOPK * N;
        const y1s = m.mlx_array_data_bfloat16(y1).?[0..total];
        const y2s = m.mlx_array_data_bfloat16(y2).?[0..total];
        const ybs = m.mlx_array_data_bfloat16(y_bcast).?[0..total];
        try std.testing.expectEqualSlices(u16, y1s, y2s);
        try std.testing.expectEqualSlices(u16, y1s, ybs);

        const wdq_s = m.mlx_array_data_float32(wdq).?;
        var max_err: f32 = 0.0;
        for (0..T * TOPK) |m_i| {
            const t_i: usize = @intCast(lhs_ids[m_i]);
            const e_i: usize = @intCast(rhs_ids[m_i]);
            for (0..N) |n_i| {
                var acc: f64 = 0.0;
                for (0..K) |k_i| {
                    acc += @as(f64, qs.bf16ToF32(x_vals[t_i * K + k_i])) * @as(f64, wdq_s[(e_i * N + n_i) * K + k_i]);
                }
                const got = qs.bf16ToF32(y1s[m_i * N + n_i]);
                max_err = @max(max_err, @abs(@as(f32, @floatCast(acc)) - got));
            }
        }
        try std.testing.expect(max_err <= 0.12);
    }
}

test "gpu 40: qsRowQmv (affine-8 & mxfp8, 2D & 3D), qsGemmNtWiden (bf16/f32/mixed, kblk=0 & 256), qsAllocUninit" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    const alloc = std.testing.allocator;
    var rng: u64 = 0x40DD_DEAD_BEEF_2048;

    // 1. qsRowQmv: affine-8 (2D & 3D transposed view) and mxfp8 (2D & 3D transposed view)
    {
        const B: usize = 3;
        const R: usize = 4;
        const N: usize = 72;
        const K: usize = 256;

        const w2_vals = try alloc.alloc(u16, N * K);
        defer alloc.free(w2_vals);
        for (w2_vals) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        const w2_f = m.mlx_array_new_data(@ptrCast(w2_vals.ptr), &[_]c_int{ @intCast(N), @intCast(K) }, 2, .bfloat16);
        defer _ = m.mlx_array_free(w2_f);

        const w3_vals = try alloc.alloc(u16, B * N * K);
        defer alloc.free(w3_vals);
        for (w3_vals) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        const w3_f = m.mlx_array_new_data(@ptrCast(w3_vals.ptr), &[_]c_int{ @intCast(B), @intCast(N), @intCast(K) }, 3, .bfloat16);
        defer _ = m.mlx_array_free(w3_f);

        const x2_vals = try alloc.alloc(u16, R * K);
        defer alloc.free(x2_vals);
        for (x2_vals) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        const x2 = m.mlx_array_new_data(@ptrCast(x2_vals.ptr), &[_]c_int{ @intCast(R), @intCast(K) }, 2, .bfloat16);
        defer _ = m.mlx_array_free(x2);

        // Non-contiguous transposed 3D input: [R, B, K] transposed to [B, R, K]
        const x3_raw_vals = try alloc.alloc(u16, R * B * K);
        defer alloc.free(x3_raw_vals);
        for (x3_raw_vals) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        const x3_raw = m.mlx_array_new_data(@ptrCast(x3_raw_vals.ptr), &[_]c_int{ @intCast(R), @intCast(B), @intCast(K) }, 3, .bfloat16);
        defer _ = m.mlx_array_free(x3_raw);
        var x3 = m.mlx_array_new();
        defer _ = m.mlx_array_free(x3);
        const perm = [_]c_int{ 1, 0, 2 };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&x3, x3_raw, &perm, 3, gs));

        const RowCase = struct { mode: [*:0]const u8, group: c_int, bits: c_int, has_bias: bool };
        for ([_]RowCase{
            .{ .mode = "affine", .group = 64, .bits = 8, .has_bias = true },
            .{ .mode = "mxfp8", .group = 32, .bits = 8, .has_bias = false },
        }) |rc| {
            // 2D
            var qv2 = m.mlx_vector_array_new();
            defer _ = m.mlx_vector_array_free(qv2);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&qv2, w2_f, m.mlx_optional_int.some(rc.group), m.mlx_optional_int.some(rc.bits), rc.mode, .{}, gs));
            var wq2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(wq2);
            var sc2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(sc2);
            var bi2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(bi2);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq2, qv2, 0));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc2, qv2, 1));
            if (rc.has_bias) try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&bi2, qv2, 2));

            var y2_row = m.mlx_array_new();
            defer _ = m.mlx_array_free(y2_row);
            try std.testing.expectEqual(@as(c_int, 0), m.qsRowQmv(&y2_row, x2, wq2, sc2, bi2, rc.group, rc.bits, rc.mode, gs));

            for (0..R) |r| {
                const x1 = m.mlx_array_new_data(@ptrCast(x2_vals[r * K ..].ptr), &[_]c_int{ 1, @intCast(K) }, 2, .bfloat16);
                defer _ = m.mlx_array_free(x1);
                var y1_qmm = m.mlx_array_new();
                defer _ = m.mlx_array_free(y1_qmm);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&y1_qmm, x1, wq2, sc2, bi2, true, m.mlx_optional_int.some(rc.group), m.mlx_optional_int.some(rc.bits), rc.mode, gs));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
                const got_r = m.mlx_array_data_bfloat16(y2_row).?[r * N .. (r + 1) * N];
                const want_r = m.mlx_array_data_bfloat16(y1_qmm).?[0..N];
                try std.testing.expectEqualSlices(u16, want_r, got_r);
            }

            // 3D transposed view: row r must match solo qsRowQmv(M=1) bit-for-bit!
            var qv3 = m.mlx_vector_array_new();
            defer _ = m.mlx_vector_array_free(qv3);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&qv3, w3_f, m.mlx_optional_int.some(rc.group), m.mlx_optional_int.some(rc.bits), rc.mode, .{}, gs));
            var wq3 = m.mlx_array_new();
            defer _ = m.mlx_array_free(wq3);
            var sc3 = m.mlx_array_new();
            defer _ = m.mlx_array_free(sc3);
            var bi3 = m.mlx_array_new();
            defer _ = m.mlx_array_free(bi3);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq3, qv3, 0));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc3, qv3, 1));
            if (rc.has_bias) try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&bi3, qv3, 2));

            var y3_row = m.mlx_array_new();
            defer _ = m.mlx_array_free(y3_row);
            try std.testing.expectEqual(@as(c_int, 0), m.qsRowQmv(&y3_row, x3, wq3, sc3, bi3, rc.group, rc.bits, rc.mode, gs));

            const st = [_]c_int{ 0, 2, 0 };
            const sp_s = [_]c_int{ @intCast(B), 3, @intCast(K) };
            const sr = [_]c_int{ 1, 1, 1 };
            var x3_solo = m.mlx_array_new();
            defer _ = m.mlx_array_free(x3_solo);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&x3_solo, x3, &st, 3, &sp_s, 3, &sr, 3, gs));
            var y3_solo = m.mlx_array_new();
            defer _ = m.mlx_array_free(y3_solo);
            try std.testing.expectEqual(@as(c_int, 0), m.qsRowQmv(&y3_solo, x3_solo, wq3, sc3, bi3, rc.group, rc.bits, rc.mode, gs));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
            const y3b_p = m.mlx_array_data_bfloat16(y3_row).?;
            const y3s_p = m.mlx_array_data_bfloat16(y3_solo).?;
            for (0..B) |bi| {
                try std.testing.expectEqualSlices(u16, y3s_p[bi * N .. (bi + 1) * N], y3b_p[(bi * R + 2) * N .. (bi * R + 3) * N]);
            }
        }
    }

    // 2. qsGemmNtWiden: bf16, f32, and mixed bf16 x f16 with kblk=0 and kblk=256 (edge tiles + determinism)
    {
        const M_w: usize = 80;
        const N_w: usize = 96;
        const K_w: usize = 512;

        const a_bf = try alloc.alloc(u16, M_w * K_w);
        defer alloc.free(a_bf);
        const b_bf = try alloc.alloc(u16, N_w * K_w);
        defer alloc.free(b_bf);
        const a_f32 = try alloc.alloc(f32, M_w * K_w);
        defer alloc.free(a_f32);
        const b_f32 = try alloc.alloc(f32, N_w * K_w);
        defer alloc.free(b_f32);
        const b_f16 = try alloc.alloc(f16, N_w * K_w);
        defer alloc.free(b_f16);

        for (0..M_w * K_w) |i| {
            const v = randUniform(&rng, -0.5, 0.5);
            a_bf[i] = qs.f32ToBf16(v);
            a_f32[i] = v;
        }
        for (0..N_w * K_w) |i| {
            const v = randUniform(&rng, -0.5, 0.5);
            b_bf[i] = qs.f32ToBf16(v);
            b_f32[i] = v;
            b_f16[i] = @floatCast(v);
        }

        const arr_a_bf = m.mlx_array_new_data(@ptrCast(a_bf.ptr), &[_]c_int{ @intCast(M_w), @intCast(K_w) }, 2, .bfloat16);
        defer _ = m.mlx_array_free(arr_a_bf);
        const arr_b_bf = m.mlx_array_new_data(@ptrCast(b_bf.ptr), &[_]c_int{ @intCast(N_w), @intCast(K_w) }, 2, .bfloat16);
        defer _ = m.mlx_array_free(arr_b_bf);
        const arr_a_f32 = m.mlx_array_new_data(@ptrCast(a_f32.ptr), &[_]c_int{ @intCast(M_w), @intCast(K_w) }, 2, .float32);
        defer _ = m.mlx_array_free(arr_a_f32);
        const arr_b_f32 = m.mlx_array_new_data(@ptrCast(b_f32.ptr), &[_]c_int{ @intCast(N_w), @intCast(K_w) }, 2, .float32);
        defer _ = m.mlx_array_free(arr_b_f32);
        const arr_b_f16 = m.mlx_array_new_data(@ptrCast(b_f16.ptr), &[_]c_int{ @intCast(N_w), @intCast(K_w) }, 2, .float16);
        defer _ = m.mlx_array_free(arr_b_f16);

        for ([_]u32{ 0, 256 }) |kblk| {
            // BF16 x BF16 -> F32
            var y_bf1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(y_bf1);
            var y_bf2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(y_bf2);
            try std.testing.expectEqual(@as(c_int, 0), m.qsGemmNtWiden(&y_bf1, arr_a_bf, arr_b_bf, kblk, gs));
            try std.testing.expectEqual(@as(c_int, 0), m.qsGemmNtWiden(&y_bf2, arr_a_bf, arr_b_bf, kblk, gs));
            try std.testing.expectEqual(m.mlx_dtype.float32, m.mlx_array_dtype(y_bf1));

            // F32 x F32 -> F32
            var y_f1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(y_f1);
            var y_f2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(y_f2);
            try std.testing.expectEqual(@as(c_int, 0), m.qsGemmNtWiden(&y_f1, arr_a_f32, arr_b_f32, kblk, gs));
            try std.testing.expectEqual(@as(c_int, 0), m.qsGemmNtWiden(&y_f2, arr_a_f32, arr_b_f32, kblk, gs));
            try std.testing.expectEqual(m.mlx_dtype.float32, m.mlx_array_dtype(y_f1));

            // Mixed BF16 x F16 -> F32
            var y_m1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(y_m1);
            var y_m2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(y_m2);
            try std.testing.expectEqual(@as(c_int, 0), m.qsGemmNtWiden(&y_m1, arr_a_bf, arr_b_f16, kblk, gs));
            try std.testing.expectEqual(@as(c_int, 0), m.qsGemmNtWiden(&y_m2, arr_a_bf, arr_b_f16, kblk, gs));

            try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
            const bf1s = m.mlx_array_data_float32(y_bf1).?[0 .. M_w * N_w];
            const bf2s = m.mlx_array_data_float32(y_bf2).?[0 .. M_w * N_w];
            const f1s = m.mlx_array_data_float32(y_f1).?[0 .. M_w * N_w];
            const f2s = m.mlx_array_data_float32(y_f2).?[0 .. M_w * N_w];
            const m1s = m.mlx_array_data_float32(y_m1).?[0 .. M_w * N_w];
            const m2s = m.mlx_array_data_float32(y_m2).?[0 .. M_w * N_w];

            for (0..M_w * N_w) |i| {
                try std.testing.expectEqual(@as(u32, @bitCast(bf1s[i])), @as(u32, @bitCast(bf2s[i])));
                try std.testing.expectEqual(@as(u32, @bitCast(f1s[i])), @as(u32, @bitCast(f2s[i])));
                try std.testing.expectEqual(@as(u32, @bitCast(m1s[i])), @as(u32, @bitCast(m2s[i])));
            }

            const check_rows = [_]usize{ 0, 31, 64, M_w - 1 };
            var max_bf_err: f32 = 0.0;
            var max_f_err: f32 = 0.0;
            var max_m_err: f32 = 0.0;
            for (check_rows) |row| {
                for (0..N_w) |col| {
                    var acc_bf: f64 = 0.0;
                    var acc_f: f64 = 0.0;
                    var acc_m: f64 = 0.0;
                    for (0..K_w) |k_i| {
                        const av_bf: f64 = qs.bf16ToF32(a_bf[row * K_w + k_i]);
                        acc_bf += av_bf * @as(f64, qs.bf16ToF32(b_bf[col * K_w + k_i]));
                        acc_f += @as(f64, a_f32[row * K_w + k_i]) * @as(f64, b_f32[col * K_w + k_i]);
                        acc_m += av_bf * @as(f64, @floatCast(b_f16[col * K_w + k_i]));
                    }
                    max_bf_err = @max(max_bf_err, @abs(@as(f32, @floatCast(acc_bf)) - bf1s[row * N_w + col]));
                    max_f_err = @max(max_f_err, @abs(@as(f32, @floatCast(acc_f)) - f1s[row * N_w + col]));
                    max_m_err = @max(max_m_err, @abs(@as(f32, @floatCast(acc_m)) - m1s[row * N_w + col]));
                }
            }
            try std.testing.expect(max_bf_err <= 0.05);
            try std.testing.expect(max_f_err <= 0.05);
            try std.testing.expect(max_m_err <= 0.05);
        }
    }

    // 3. qsAllocUninit: 2D, 3D, and 0D scalar allocation + GPU write roundtrip
    {
        var arr2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(arr2);
        const sh2 = [_]c_int{ 16, 64 };
        try std.testing.expectEqual(@as(c_int, 0), m.qsAllocUninit(&arr2, &sh2, 2, .bfloat16));
        try std.testing.expectEqual(@as(usize, 2), m.mlx_array_ndim(arr2));
        try std.testing.expectEqual(@as(usize, 16 * 64), m.mlx_array_size(arr2));
        try std.testing.expectEqual(m.mlx_dtype.bfloat16, m.mlx_array_dtype(arr2));

        var arr3 = m.mlx_array_new();
        defer _ = m.mlx_array_free(arr3);
        const sh3 = [_]c_int{ 2, 4, 8 };
        try std.testing.expectEqual(@as(c_int, 0), m.qsAllocUninit(&arr3, &sh3, 3, .float32));
        try std.testing.expectEqual(@as(usize, 3), m.mlx_array_ndim(arr3));
        try std.testing.expectEqual(@as(usize, 64), m.mlx_array_size(arr3));
        try std.testing.expectEqual(m.mlx_dtype.float32, m.mlx_array_dtype(arr3));

        var arr0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(arr0);
        const dummy = [_]c_int{0};
        try std.testing.expectEqual(@as(c_int, 0), m.qsAllocUninit(&arr0, &dummy, 0, .uint32));
        try std.testing.expectEqual(@as(usize, 0), m.mlx_array_ndim(arr0));
        try std.testing.expectEqual(m.mlx_dtype.uint32, m.mlx_array_dtype(arr0));

        // Write into arr3 via slice_update_inplace and read back.
        var vals: [64]f32 = undefined;
        for (&vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i + 1)) * 0.25;
        const src = m.mlx_array_new_data(&vals, &sh3, 3, .float32);
        defer _ = m.mlx_array_free(src);
        const st0 = [_]c_int{ 0, 0, 0 };
        const sr1 = [_]c_int{ 1, 1, 1 };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(arr3, src, &st0, 3, &sh3, 3, &sr1, 3, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const got = m.mlx_array_data_float32(arr3).?[0..64];
        for (vals, got) |e, g| {
            try std.testing.expectEqual(e, g);
        }
    }
}

test "metal residency set mirrors MLX multi-set sharding, wired_limit resize, and refcounted dedup" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| {
        if (err == qs.Error.NoMetalDevice) return error.SkipZigTest;
        return err;
    };
    defer ctx.deinit();
    if (ctx.dev.info.backend != .metal) return error.SkipZigTest;

    // 1. Default wired limit is bounded by recommendedMaxWorkingSetSize (no arbitrary 50% cap!),
    //    and setting wired_limit > recommendedMaxWorkingSetSize is refused (exact MLX contract).
    const rec = ctx.dev.info.recommended_working_set_bytes;
    const def_lim = ctx.wiredLimitBytes();
    if (rec > 0) {
        try std.testing.expect(def_lim > 0 and def_lim <= rec);
        try std.testing.expectError(qs.Error.InvalidShape, ctx.setWiredLimit(rec + (1 << 20)));
    }
    if (ctx.residencySetCount() == 0) return error.SkipZigTest;

    // 2. Multi-set sharding + dynamic resize (grow & shrink), mirroring MLX resident.cpp.
    const mib: u64 = 1024 * 1024;
    ctx.setMaxBytesPerSetForTest(2 * mib);
    _ = try ctx.setWiredLimit(6 * mib);
    try std.testing.expectEqual(@as(u64, 6 * mib), ctx.wiredLimitBytes());
    try std.testing.expectEqual(@as(u64, 0), ctx.residentBytes());

    var b1 = try ctx.allocBuffer(2 * mib);
    defer b1.deinit();
    defer ctx.evictBufferResident(b1.raw);
    var b2 = try ctx.allocBuffer(2 * mib);
    defer b2.deinit();
    defer ctx.evictBufferResident(b2.raw);
    var b3 = try ctx.allocBuffer(2 * mib);
    defer b3.deinit();
    defer ctx.evictBufferResident(b3.raw);
    var b4 = try ctx.allocBuffer(2 * mib);
    defer b4.deinit();
    defer ctx.evictBufferResident(b4.raw);

    // Add b1 twice -> refcounted, counted once in residentBytes.
    ctx.makeBufferResident(b1.raw);
    const len1 = ctx.residentBytes();
    try std.testing.expect(len1 >= 2 * mib and len1 <= 3 * mib);
    ctx.makeBufferResident(b1.raw);
    try std.testing.expectEqual(len1, ctx.residentBytes());
    // One evict drops refcount 2 -> 1 without evicting.
    ctx.evictBufferResident(b1.raw);
    try std.testing.expectEqual(len1, ctx.residentBytes());

    // Add b2 and b3 -> fills 3 separate 2 MiB sets up to 6 MiB wired_limit!
    ctx.makeBufferResident(b2.raw);
    ctx.makeBufferResident(b3.raw);
    try std.testing.expectEqual(len1 * 3, ctx.residentBytes());
    try std.testing.expectEqual(@as(u32, 3), ctx.residencySetCount());

    // Add b4 (would make 8 MiB > 6 MiB limit) -> tracked unwired; residentBytes stays 6 MiB.
    ctx.makeBufferResident(b4.raw);
    try std.testing.expectEqual(len1 * 3, ctx.residentBytes());
    ctx.commitResidency();

    // Grow wired_limit 6 MiB -> 8 MiB: resize() promotes tracked b4 into set 4 automatically!
    const prev_grow = try ctx.setWiredLimit(8 * mib);
    try std.testing.expectEqual(@as(u64, 6 * mib), prev_grow);
    try std.testing.expectEqual(len1 * 4, ctx.residentBytes());
    try std.testing.expectEqual(@as(u32, 4), ctx.residencySetCount());

    // Shrink wired_limit 8 MiB -> 4 MiB: resize() evicts down to <= 4 MiB!
    const prev_shrink = try ctx.setWiredLimit(4 * mib);
    try std.testing.expectEqual(@as(u64, 8 * mib), prev_shrink);
    try std.testing.expect(ctx.residentBytes() <= 4 * mib);

    // Shrink wired_limit to 0 -> everything unwired cleanly.
    _ = try ctx.setWiredLimit(0);
    try std.testing.expectEqual(@as(u64, 0), ctx.residentBytes());

    // Cleanly evict all 4 tracked buffers (mix of unwired entries).
    ctx.evictBufferResident(b1.raw);
    ctx.evictBufferResident(b2.raw);
    ctx.evictBufferResident(b3.raw);
    ctx.evictBufferResident(b4.raw);
    ctx.commitResidency();
    try std.testing.expectEqual(@as(u64, 0), ctx.residentBytes());
}

test "memory break-it: residency sets concurrent hammer, 32-set overflow, secondary attach, and reversed teardown" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| {
        if (err == qs.Error.NoMetalDevice) return error.SkipZigTest;
        return err;
    };
    defer ctx.deinit();
    if (ctx.dev.info.backend != .metal or ctx.residencySetCount() == 0) return error.SkipZigTest;

    // 1. 32-set cap overflow test: 40 x 64 KiB buffers with 64 KiB per-set cap must cap at 32 sets
    //    while wiring all 40 buffers cleanly into the emptiest sets!
    const kib: u64 = 1024;
    ctx.setMaxBytesPerSetForTest(64 * kib);
    _ = try ctx.setWiredLimit(16 * 1024 * kib);

    var bufs: [40]qs.Buffer = undefined;
    var n_alloc: usize = 0;
    defer {
        for (0..n_alloc) |i| {
            ctx.evictBufferResident(bufs[i].raw);
            bufs[i].deinit();
        }
    }
    for (0..bufs.len) |i| {
        bufs[i] = try ctx.allocBuffer(64 * kib);
        n_alloc = i + 1;
    }

    // Create a secondary queue sharing residency BEFORE sets 1..31 exist!
    const sec_raw = try qs.backend.metal.streamCreateSharingResidency(ctx.dev.raw, ctx.queue.raw);
    var sec_stream: qs.Stream = .{ .vt = ctx.dev.vt, .raw = sec_raw, .is_secondary = true };
    defer sec_stream.deinit();

    // Open a secondary command buffer while num_sets == 1, THEN overflow primary to 32 sets,
    // THEN commit the secondary command buffer -> prepareCommit must attach all 32 sets cleanly!
    var sec_cb = try qs.CommandBuffer.begin(sec_stream, false);
    defer sec_cb.release();
    for (bufs) |b| ctx.makeBufferResident(b.raw);
    try std.testing.expectEqual(@as(u32, 32), ctx.residencySetCount());
    const expected_wired = ctx.residentBytes();
    try std.testing.expect(expected_wired >= 40 * 64 * kib);
    _ = try sec_cb.commitAndWait();
    try std.testing.expectEqual(@as(u32, 32), qs.backend.metal.residencySetCount(sec_raw));

    // 2. Concurrent multi-thread hammer: add/evict + resize grow/shrink + secondary CB submits!
    const WorkerCtx = struct {
        ctx: *qs.Context,
        bufs: []qs.Buffer,
        sec_stream: qs.Stream,
        failed: std.atomic.Value(bool) = .init(false),
    };
    var wctx: WorkerCtx = .{ .ctx = &ctx, .bufs = &bufs, .sec_stream = sec_stream };

    const t_add_evict = struct {
        fn run(w: *WorkerCtx, start: usize, end: usize) void {
            for (0..60) |_| {
                for (w.bufs[start..end]) |b| w.ctx.makeBufferResident(b.raw);
                w.ctx.commitResidency();
                for (w.bufs[start..end]) |b| w.ctx.evictBufferResident(b.raw);
            }
        }
    }.run;
    const t_resize = struct {
        fn run(w: *WorkerCtx) void {
            const limits = [_]u64{ 0, 512 * 1024, 2 * 1024 * 1024, 8 * 1024 * 1024, 256 * 1024, 16 * 1024 * 1024 };
            for (0..50) |iter| {
                _ = w.ctx.setWiredLimit(limits[iter % limits.len]) catch {
                    w.failed.store(true, .release);
                    return;
                };
            }
        }
    }.run;
    const t_sec_cb = struct {
        fn run(w: *WorkerCtx) void {
            for (0..30) |_| {
                var cb = qs.CommandBuffer.begin(w.sec_stream, false) catch {
                    w.failed.store(true, .release);
                    return;
                };
                _ = cb.commitAndWait() catch {
                    w.failed.store(true, .release);
                    return;
                };
            }
        }
    }.run;

    {
        var threads: [4]std.Thread = undefined;
        var spawned: usize = 0;
        defer for (threads[0..spawned]) |th| th.join();
        threads[0] = try std.Thread.spawn(.{}, t_add_evict, .{ &wctx, 0, 20 });
        spawned = 1;
        threads[1] = try std.Thread.spawn(.{}, t_add_evict, .{ &wctx, 20, 40 });
        spawned = 2;
        threads[2] = try std.Thread.spawn(.{}, t_resize, .{&wctx});
        spawned = 3;
        threads[3] = try std.Thread.spawn(.{}, t_sec_cb, .{&wctx});
        spawned = 4;
    }
    try std.testing.expect(!wctx.failed.load(.acquire));

    // Evict all 40 initial refs -> resident_bytes must drop back to 0 cleanly.
    for (bufs) |b| ctx.evictBufferResident(b.raw);
    try std.testing.expectEqual(@as(u64, 0), ctx.residentBytes());

    // 3. Reversed teardown order test: release primary queue BEFORE secondary queue (must NOT UAF!).
    var dev2 = try qs.Device.initBackend(.metal);
    defer dev2.deinit();
    var p_stream = try dev2.createStream();
    var p_deinited = false;
    defer if (!p_deinited) p_stream.deinit();
    const s2_raw = try qs.backend.metal.streamCreateSharingResidency(dev2.raw, p_stream.raw);
    var s2_stream: qs.Stream = .{ .vt = dev2.vt, .raw = s2_raw, .is_secondary = true };
    defer s2_stream.deinit();
    // Intentionally release primary FIRST while secondary is still alive!
    p_stream.deinit();
    p_deinited = true;
    var cb_after = try qs.CommandBuffer.begin(s2_stream, false);
    defer cb_after.release();
    _ = try cb_after.commitAndWait();
}

test "memory break-it: SlabPool gc_limit pressure, warmSpecs, releaseMulti, and stream re-registration" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| {
        if (err == qs.Error.NoMetalDevice) return error.SkipZigTest;
        return err;
    };
    defer ctx.deinit();
    if (ctx.dev.info.backend != .metal) return error.SkipZigTest;

    var pool = try qs.pool.SlabPool.init(std.testing.allocator, ctx.dev, ctx.queue);
    defer pool.deinit();

    // Simulate a large model active weight footprint (e.g. 15 MiB active out of 20 MiB memory_limit -> 19 MiB gc_limit).
    const mib: usize = 1024 * 1024;
    var sim_active: std.atomic.Value(usize) = .init(15 * mib);
    pool.setActiveBytesPtr(&sim_active);
    _ = pool.setMemoryLimit(20 * mib); // gc_limit = 19 MiB -> only 4 MiB cache room!

    // 1. warmSpecs asking for 12 MiB must stop strictly at <= 4 MiB (respecting gc_limit!).
    const specs = [_]qs.WarmSpec{.{ .bytes = 1 * mib, .count = 12 }};
    const warmed = pool.warmSpecs(&specs, 12 * mib);
    try std.testing.expect(warmed <= 4 * mib);
    try std.testing.expect(pool.pooledBytes() <= 4 * mib);

    // 2. Acquire & release 8 x 1 MiB slabs: releaseMulti must NOT hoard past gc_limit (<= 4 MiB).
    var held: [8]qs.pool.PooledBuf = undefined;
    for (0..8) |i| {
        held[i] = try pool.acquire(1 * mib);
        _ = sim_active.fetchAdd(held[i].capacity, .monotonic);
    }
    for (0..8) |i| {
        _ = sim_active.fetchSub(held[i].capacity, .monotonic);
        pool.release(held[i], 0);
        try std.testing.expect(pool.pooledBytes() <= 4 * mib);
    }

    // 3. Active jumps above gc_limit -> setMemoryLimit immediately evicts all completed pooled slabs!
    sim_active.store(20 * mib, .monotonic);
    _ = pool.setMemoryLimit(20 * mib);
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());

    // 4. Stream re-registration hazard check: unregisterStreamEvent(1) sets cached_completed[1]=maxInt;
    //    re-registering a fresh Event (signaledValue=0) MUST reset cached_completed[1]=0 so an
    //    in-flight epoch-1 buffer is NOT prematurely purged/freed!
    var ev1 = try ctx.dev.createEvent();
    defer ev1.deinit();
    pool.registerStreamEvent(1, ev1);
    pool.unregisterStreamEvent(1);
    var ev2 = try ctx.dev.createEvent();
    defer ev2.deinit();
    pool.registerStreamEvent(1, ev2);
    defer pool.unregisterStreamEvent(1);

    sim_active.store(0, .monotonic);
    _ = pool.setMemoryLimit(128 * mib);
    _ = pool.setCacheLimit(0); // force freeOrDeferLocked on release
    const pb = try pool.acquire(1 * mib);
    var eps = qs.pool.ZERO_EPOCHS;
    eps[1] = 1; // still in-flight on stream 1 (ev2.signaledValue() == 0)
    pool.releaseMulti(pb, eps);
    // Must remain deferred in pending_free until ev2 signals 1!
    try std.testing.expect(pool.pendingFreeBytes() >= 1 * mib);
    ev2.signalCpu(1);
    pool.reapCompleted();
    try std.testing.expectEqual(@as(usize, 0), pool.pendingFreeBytes());
}

test "memory break-it: managed_payload active accounting, NativeGraph in-flight retention, KvPool & Arena bounds" {
    const m = qs.mlx;
    const gs = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(gs);

    // 1. Managed payload active memory accounting + NativeGraph in-flight retention + no mmap wiring!
    const DtorCtx = struct {
        count: std.atomic.Value(u32) = .init(0),
        shared_raw: ?*anyopaque = null,
        fn releaseC(ptr: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(ptr orelse return));
            if (self.shared_raw) |raw| m.qsReleaseHostBuffer(raw);
            _ = self.count.fetchAdd(1, .acq_rel);
        }
    };
    const page_sz = qs.types.APPLE_PAGE_SIZE;
    const n_elems: usize = 65536; // 256 KiB f32 (16 pages)
    const n_bytes = n_elems * @sizeOf(f32);
    const backing = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(page_sz), n_bytes);
    defer std.testing.allocator.free(backing);
    const f32_slice: []f32 = @alignCast(std.mem.bytesAsSlice(f32, backing));
    for (f32_slice, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 17)) * 0.25;

    // Ensure runtime (including 8 MiB ConstRing) is initialized before snapshotting `act_before`.
    const ctx = try m.getContext();
    var act_before: usize = 0;
    _ = m.mlx_get_active_memory(&act_before);

    const shared_raw = m.qsWrapHostBuffer(backing.ptr, n_bytes) orelse return error.BufferWrapFailed;
    var dctx: DtorCtx = .{ .shared_raw = shared_raw };
    const shape = [_]c_int{@intCast(n_elems)};
    const w_arr = m.qsArrayFromSharedBuffer(shared_raw, backing.ptr, 0, &shape, 1, .float32, &dctx, &DtorCtx.releaseC);
    try std.testing.expect(w_arr.ctx != null);
    var w_freed = false;
    defer if (!w_freed) {
        _ = m.mlx_array_free(w_arr);
    };

    var act_with_w: usize = 0;
    _ = m.mlx_get_active_memory(&act_with_w);
    try std.testing.expectEqual(act_before + n_bytes, act_with_w);

    // Capture a NativeGraph reading the managed_payload array `w_arr` + dynamic input `x`.
    const x_arr = m.mlx_array_new_data(backing.ptr, &shape, 1, .float32);
    defer _ = m.mlx_array_free(x_arr);
    {
        var ng = m.NativeGraph.init(std.testing.allocator);
        defer ng.deinit();
        try ng.beginCaptureDefault();
        const px = try ng.bindDynamic(x_arr);
        defer _ = m.mlx_array_free(px);
        var py = m.mlx_array_new();
        defer _ = m.mlx_array_free(py);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&py, px, w_arr, gs));
        try ng.finalizeCapture(&.{py});

        // Free caller's handle to `w_arr` BEFORE replaying `ng` — `ng` MUST have retained `w_arr`!
        _ = m.mlx_array_free(w_arr);
        w_freed = true;
        try std.testing.expectEqual(@as(u32, 0), dctx.count.load(.acquire));

        var out_arr = [_]m.mlx_array{m.mlx_array_new()};
        defer _ = m.mlx_array_free(out_arr[0]);
        _ = try ng.replayIntoOpenStream(&.{x_arr}, &out_arr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const got = m.mlx_array_data_float32(out_arr[0]).?[0..16];
        for (0..16) |i| try std.testing.expectApproxEqAbs(f32_slice[i] * 2.0, got[i], 1e-5);
    }

    // Scope exit destroyed `ng` -> releases its retained ref to `w_arr` -> dtor fires ONCE!
    _ = m.mlx_synchronize(gs);
    try std.testing.expectEqual(@as(u32, 1), dctx.count.load(.acquire));

    // Verify active memory dropped back down cleanly after freeing `w_arr` + `ng` (only `x_arr` remains).
    var act_after: usize = 0;
    _ = m.mlx_get_active_memory(&act_after);
    try std.testing.expect(act_after <= act_with_w - n_bytes + 512 * 1024);

    // 2. Arena overflow & stale ArenaMark protection + idempotent deinit!
    try std.testing.expectError(qs.Error.BufferAllocFailed, qs.Arena.init(ctx.dev, std.math.maxInt(usize)));
    var ar = try qs.Arena.init(ctx.dev, 64 * 1024);
    const s1 = try ar.allocBytes(512);
    try std.testing.expectEqual(@as(usize, 0), s1.byte_offset);
    const mk = ar.mark();
    ar.reset();
    // Stale mark from before reset() must be ignored safely in ALL build modes (Debug/Safe/Fast).
    ar.restore(mk);
    try std.testing.expectEqual(@as(usize, 0), ar.used());
    ar.deinit();
    ar.deinit(); // idempotent double-deinit must not crash!

    // 3. KvPool multi-thread allocPage/freePage hammer (4 threads x 500 iterations, zero dup pages!).
    var kv = try qs.ext.KvPool.init(std.testing.allocator, ctx.dev, .{
        .num_layers = 1,
        .num_pages = 32,
        .page_size = 16,
        .num_kv_heads = 2,
        .head_dim = 64,
        .dtype = .bfloat16,
    });
    defer kv.deinit();
    const KvWorker = struct {
        pool: *qs.ext.KvPool,
        failed: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This()) void {
            for (0..500) |_| {
                const pid = self.pool.allocPage() catch continue;
                std.Thread.yield() catch {};
                self.pool.freePage(pid) catch {
                    self.failed.store(true, .release);
                    return;
                };
            }
        }
    };
    var kvw: KvWorker = .{ .pool = &kv };
    var kts: [4]std.Thread = undefined;
    for (&kts) |*t| t.* = try std.Thread.spawn(.{}, KvWorker.run, .{&kvw});
    for (kts) |t| t.join();
    try std.testing.expect(!kvw.failed.load(.acquire));
    try std.testing.expectEqual(@as(usize, 32), kv.freePageCount());
    kv.deinit(); // idempotent double-deinit must not crash!
}

test "memory break-it: multi-thread live GPU SlabPool thrashing & data integrity" {
    const m = qs.mlx;
    const ctx = try m.getContext();
    const rec_ws: usize = @intCast(@min(ctx.dev.info.recommended_working_set_bytes, std.math.maxInt(usize)));
    var saved_cache: usize = 0;
    var saved_mem: usize = 0;
    _ = m.mlx_set_cache_limit(&saved_cache, 8 * 1024 * 1024);
    _ = m.mlx_set_memory_limit(&saved_mem, if (rec_ws > 0) rec_ws else 512 * 1024 * 1024);
    defer {
        var dummy: usize = 0;
        _ = m.mlx_set_cache_limit(&dummy, saved_cache);
        _ = m.mlx_set_memory_limit(&dummy, saved_mem);
        _ = m.mlx_clear_cache();
    }

    const State = struct {
        stop: std.atomic.Value(bool) = .init(false),
        failed: std.atomic.Value(bool) = .init(false),
        rec_ws: usize,
    };
    var st: State = .{ .rec_ws = rec_ws };

    const ChaosWorker = struct {
        fn run(s: *State) void {
            const cache_lims = [_]usize{ 0, 1 * 1024 * 1024, 4 * 1024 * 1024, 16 * 1024 * 1024 };
            const mem_lims = [_]usize{ 32 * 1024 * 1024, 128 * 1024 * 1024, if (s.rec_ws > 0) s.rec_ws else 512 * 1024 * 1024 };
            var iter: usize = 0;
            while (!s.stop.load(.acquire)) : (iter += 1) {
                var prev: usize = 0;
                _ = m.mlx_set_cache_limit(&prev, cache_lims[iter % cache_lims.len]);
                _ = m.mlx_set_memory_limit(&prev, mem_lims[iter % mem_lims.len]);
                if (iter % 4 == 0) _ = m.mlx_clear_cache();
                std.Thread.yield() catch {};
            }
        }
    };

    const GpuWorker = struct {
        fn run(s: *State, wid: u32) void {
            const gs = m.mlx_default_gpu_stream_new();
            defer _ = m.mlx_stream_free(gs);
            const sizes = [_]usize{ 16384, 65536, 262144 }; // 64 KiB, 256 KiB, 1 MiB f32
            for (0..24) |iter| {
                const n = sizes[(iter + wid) % sizes.len];
                const host_a = std.testing.allocator.alloc(f32, n) catch {
                    s.failed.store(true, .release);
                    return;
                };
                defer std.testing.allocator.free(host_a);
                const host_b = std.testing.allocator.alloc(f32, n) catch {
                    s.failed.store(true, .release);
                    return;
                };
                defer std.testing.allocator.free(host_b);
                const base: f32 = @floatFromInt(wid * 100 + @as(u32, @intCast(iter)));
                for (0..n) |i| {
                    host_a[i] = base + @as(f32, @floatFromInt(i & 63)) * 0.25;
                    host_b[i] = 1.5;
                }
                const shape = [_]c_int{@intCast(n)};
                const a = m.mlx_array_new_data(host_a.ptr, &shape, 1, .float32);
                const b = m.mlx_array_new_data(host_b.ptr, &shape, 1, .float32);
                var c = m.mlx_array_new();
                var d = m.mlx_array_new();
                const rc1 = m.mlx_add(&c, a, b, gs);
                // Immediately release `a` and `b` before `mlx_synchronize` to stress deferred free!
                _ = m.mlx_array_free(a);
                _ = m.mlx_array_free(b);
                if (rc1 != 0) {
                    _ = m.mlx_array_free(c);
                    _ = m.mlx_array_free(d);
                    s.failed.store(true, .release);
                    return;
                }
                const rc2 = m.mlx_add(&d, c, c, gs);
                _ = m.mlx_array_free(c);
                if (rc2 != 0 or m.mlx_synchronize(gs) != 0) {
                    _ = m.mlx_array_free(d);
                    s.failed.store(true, .release);
                    return;
                }
                const out = m.mlx_array_data_float32(d) orelse {
                    _ = m.mlx_array_free(d);
                    s.failed.store(true, .release);
                    return;
                };
                // Spot-check start, middle, and tail for exact analytical value = 2*(a + 1.5)
                const idxs = [_]usize{ 0, 17, n / 2, n - 1 };
                for (idxs) |idx| {
                    const want = (base + @as(f32, @floatFromInt(idx & 63)) * 0.25 + 1.5) * 2.0;
                    if (@abs(out[idx] - want) > 1e-4) {
                        _ = m.mlx_array_free(d);
                        s.failed.store(true, .release);
                        return;
                    }
                }
                _ = m.mlx_array_free(d);
            }
        }
    };

    const chaos_th = try std.Thread.spawn(.{}, ChaosWorker.run, .{&st});
    var chaos_joined = false;
    defer if (!chaos_joined) {
        st.stop.store(true, .release);
        chaos_th.join();
    };
    const gpu0 = try std.Thread.spawn(.{}, GpuWorker.run, .{ &st, 1 });
    var gpu0_joined = false;
    defer if (!gpu0_joined) gpu0.join();
    const gpu1 = try std.Thread.spawn(.{}, GpuWorker.run, .{ &st, 2 });
    gpu0.join();
    gpu0_joined = true;
    gpu1.join();
    st.stop.store(true, .release);
    chaos_th.join();
    chaos_joined = true;
    try std.testing.expect(!st.failed.load(.acquire));
}

test "memory break-it: WrapCache concurrent wrapExternalEx & invalidateRangeWithResidency" {
    const page_sz = qs.types.APPLE_PAGE_SIZE;
    const n_bufs = 16;
    const buf_bytes = 4 * page_sz; // 64 KiB each
    var slabs: [n_bufs][]align(page_sz) u8 = undefined;
    var n_alloc: usize = 0;
    defer for (slabs[0..n_alloc]) |s| std.testing.allocator.free(s);
    for (0..n_bufs) |i| {
        slabs[i] = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(page_sz), buf_bytes);
        @memset(slabs[i], @intCast(i + 1));
        n_alloc += 1;
    }

    // Initialize `ctx` AFTER `slabs` so LIFO `defer ctx.deinit()` always releases NoCopy
    // MTLBuffers in `ctx.wraps` strictly BEFORE host `slabs` are freed on any early error!
    var ctx = qs.Context.init(std.testing.allocator) catch |err| {
        if (err == qs.Error.NoMetalDevice) return error.SkipZigTest;
        return err;
    };
    defer ctx.deinit();
    if (ctx.dev.info.backend != .metal) return error.SkipZigTest;

    const EvictHooks = struct {
        fn add(c_ptr: ?*anyopaque, buf_raw: *anyopaque) void {
            const c: *qs.Context = @ptrCast(@alignCast(c_ptr orelse return));
            c.makeBufferResident(buf_raw);
        }
        fn evict(c_ptr: *anyopaque, buf_raw: *anyopaque) void {
            const c: *qs.Context = @ptrCast(@alignCast(c_ptr));
            c.evictBufferResident(buf_raw);
        }
        fn commit(c_ptr: *anyopaque) void {
            const c: *qs.Context = @ptrCast(@alignCast(c_ptr));
            c.commitResidency();
        }
    };

    // First verify the non-resident -> resident upgrade path (`wrapExternalEx` then `wrapExternalResident`)
    // AND verify `invalidateRange` (with null explicit hooks) uses WrapCache's default eviction hooks!
    {
        const v1 = try ctx.wraps.wrapExternalEx(ctx.dev, slabs[0].ptr, slabs[0].len);
        try std.testing.expect(v1.was_inserted and !v1.became_resident);
        try std.testing.expectEqual(@as(u64, 0), ctx.residentBytes());
        const v2 = try ctx.wraps.wrapExternalResident(ctx.dev, slabs[0].ptr, slabs[0].len, &ctx, &EvictHooks.add);
        try std.testing.expect(!v2.was_inserted and v2.became_resident);
        try std.testing.expect(ctx.residentBytes() >= buf_bytes);
        ctx.wraps.invalidateRange(slabs[0].ptr, slabs[0].len);
        try std.testing.expectEqual(@as(u64, 0), ctx.residentBytes());
        try std.testing.expectEqual(@as(usize, 0), ctx.wraps.count());
    }

    const WorkerCtx = struct {
        ctx: *qs.Context,
        slabs: *[n_bufs][]align(page_sz) u8,
        failed: std.atomic.Value(bool) = .init(false),
    };
    var wctx: WorkerCtx = .{ .ctx = &ctx, .slabs = &slabs };

    const t_wrap = struct {
        fn run(w: *WorkerCtx) void {
            for (0..40) |_| {
                for (w.slabs.*) |s| {
                    const res = w.ctx.wraps.wrapExternalResident(
                        w.ctx.dev,
                        s.ptr,
                        s.len,
                        w.ctx,
                        &EvictHooks.add,
                    ) catch {
                        w.failed.store(true, .release);
                        return;
                    };
                    if (res.became_resident) {
                        w.ctx.commitResidency();
                    }
                }
            }
        }
    }.run;
    const t_inval = struct {
        fn run(w: *WorkerCtx) void {
            for (0..40) |_| {
                for (w.slabs.*) |s| {
                    w.ctx.wraps.invalidateRangeWithResidency(
                        s.ptr,
                        s.len,
                        w.ctx,
                        &EvictHooks.evict,
                        &EvictHooks.commit,
                    );
                }
            }
        }
    }.run;

    var threads: [4]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (threads[0..spawned]) |t| t.join();
    threads[0] = try std.Thread.spawn(.{}, t_wrap, .{&wctx});
    spawned = 1;
    threads[1] = try std.Thread.spawn(.{}, t_wrap, .{&wctx});
    spawned = 2;
    threads[2] = try std.Thread.spawn(.{}, t_inval, .{&wctx});
    spawned = 3;
    threads[3] = try std.Thread.spawn(.{}, t_inval, .{&wctx});
    spawned = 4;
    for (threads) |t| t.join();
    spawned = 0;
    try std.testing.expect(!wctx.failed.load(.acquire));

    // Re-wrap all slabs resident, assert non-zero residency, then invalidate cleanly back to 0!
    for (slabs) |s| {
        _ = try ctx.wraps.wrapExternalResident(ctx.dev, s.ptr, s.len, &ctx, &EvictHooks.add);
    }
    try std.testing.expect(ctx.residentBytes() >= n_bufs * buf_bytes);
    for (slabs) |s| {
        ctx.wraps.invalidateRangeWithResidency(s.ptr, s.len, &ctx, &EvictHooks.evict, &EvictHooks.commit);
    }
    try std.testing.expectEqual(@as(u64, 0), ctx.residentBytes());
    try std.testing.expectEqual(@as(usize, 0), ctx.wraps.count());
}

test "memory break-it: mlx_set_wired_limit bounds & async deferred-free exactness" {
    const m = qs.mlx;
    const ctx = try m.getContext();
    const rec_ws: usize = @intCast(@min(ctx.dev.info.recommended_working_set_bytes, std.math.maxInt(usize)));
    if (rec_ws == 0) return error.SkipZigTest;

    // 1. Validate mlx_set_wired_limit transitions and > recommendedMaxWorkingSetSize rejection
    //    with a live resident GPU buffer so assertions are non-vacuous!
    var probe_buf = try ctx.allocBuffer(2 * 1024 * 1024);
    defer probe_buf.deinit();
    ctx.makeBufferResident(probe_buf.raw);
    defer ctx.evictBufferResident(probe_buf.raw);
    ctx.commitResidency();
    try std.testing.expect(ctx.residentBytes() >= 2 * 1024 * 1024);

    var orig_wired: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_set_wired_limit(&orig_wired, 0));
    defer {
        var tmp: usize = 0;
        _ = m.mlx_set_wired_limit(&tmp, orig_wired);
    }
    try std.testing.expectEqual(@as(u64, 0), ctx.residentBytes());

    var prev1: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_set_wired_limit(&prev1, 8 * 1024 * 1024));
    try std.testing.expectEqual(@as(usize, 0), prev1);
    try std.testing.expect(ctx.residentBytes() >= 2 * 1024 * 1024 and ctx.residentBytes() <= 8 * 1024 * 1024);

    // Setting above recommendedMaxWorkingSetSize MUST fail (-1) and keep limit intact!
    var prev_bad: usize = 12345;
    try std.testing.expectEqual(@as(c_int, -1), m.mlx_set_wired_limit(&prev_bad, rec_ws +| (64 * 1024 * 1024)));
    var err_buf: [256]u8 = undefined;
    try std.testing.expect(m.takeError(&err_buf) != null);

    var prev2: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_set_wired_limit(&prev2, rec_ws));
    try std.testing.expectEqual(@as(usize, 8 * 1024 * 1024), prev2);

    // 2. Async deferred-free chain exercising BOTH `SlabPool.pending_free` (`cache_limit = 0`)
    //    AND `Runtime.deferred_frees` (`.managed_payload` freed mid-flight before `mlx_synchronize`)!
    const gs = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(gs);
    _ = m.mlx_synchronize(gs);
    _ = m.mlx_clear_cache();

    var saved_cache: usize = 0;
    _ = m.mlx_set_cache_limit(&saved_cache, 0);
    defer {
        var tmp_c: usize = 0;
        _ = m.mlx_set_cache_limit(&tmp_c, saved_cache);
        _ = m.mlx_clear_cache();
    }

    var act_before: usize = 0;
    _ = m.mlx_get_active_memory(&act_before);

    const page_sz = qs.types.APPLE_PAGE_SIZE;
    const n: usize = 65536; // 256 KiB f32 (16 pages)
    const n_bytes = n * @sizeOf(f32);
    const host_one = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(page_sz), n_bytes);
    defer std.testing.allocator.free(host_one);
    defer _ = m.mlx_synchronize(gs);
    const host_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, host_one));
    for (host_f32) |*v| v.* = 1.0;
    const shape = [_]c_int{@intCast(n)};

    const ManagedDtor = struct {
        fired: std.atomic.Value(u32) = .init(0),
        shared_raw: ?*anyopaque = null,
        fn releaseC(ptr: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(ptr orelse return));
            if (self.shared_raw) |raw| m.qsReleaseHostBuffer(raw);
            _ = self.fired.fetchAdd(1, .acq_rel);
        }
    };
    const shared_raw = m.qsWrapHostBuffer(host_one.ptr, n_bytes) orelse return error.BufferWrapFailed;
    var shared_owned_by_array = false;
    errdefer if (!shared_owned_by_array) m.qsReleaseHostBuffer(shared_raw);
    var mdtor: ManagedDtor = .{ .shared_raw = shared_raw };
    const managed_inc = m.qsArrayFromSharedBuffer(shared_raw, host_one.ptr, 0, &shape, 1, .float32, &mdtor, &ManagedDtor.releaseC);
    try std.testing.expect(managed_inc.ctx != null);
    shared_owned_by_array = true;
    var managed_freed = false;
    defer if (!managed_freed) {
        _ = m.mlx_array_free(managed_inc);
    };

    var acc = m.mlx_array_new_data(host_f32.ptr, &shape, 1, .float32);
    defer _ = m.mlx_array_free(acc);

    // Step 0 uses `.managed_payload` (`managed_inc`) and frees it IMMEDIATELY while GPU op is in-flight!
    {
        var next0 = m.mlx_array_new();
        errdefer _ = m.mlx_array_free(next0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&next0, acc, managed_inc, gs));
        _ = m.mlx_array_free(acc);
        acc = next0;
        next0 = .{ .ctx = null };
        _ = m.mlx_array_free(managed_inc);
        managed_freed = true;
    }
    // Steps 1..15 stress `SlabPool.pending_free` (with `cache_limit = 0`, every freed `.pooled_buf`
    // enters `pending_free` while in-flight and is reaped after completion!).
    for (0..15) |_| {
        const inc = m.mlx_array_new_data(host_f32.ptr, &shape, 1, .float32);
        var next = m.mlx_array_new();
        const rc = m.mlx_add(&next, acc, inc, gs);
        _ = m.mlx_array_free(inc);
        if (rc != 0) {
            _ = m.mlx_array_free(next);
            return error.MetalOpFailed;
        }
        _ = m.mlx_array_free(acc);
        acc = next;
    }
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    // Managed payload dtor MUST have fired cleanly once GPU completed + `mlx_synchronize` reaped!
    try std.testing.expectEqual(@as(u32, 1), mdtor.fired.load(.acquire));

    const got = m.mlx_array_data_float32(acc).?;
    for ([_]usize{ 0, 1024, n / 2, n - 1 }) |idx| {
        try std.testing.expectApproxEqAbs(@as(f32, 17.0), got[idx], 1e-4);
    }
    _ = m.mlx_array_free(acc);
    acc = .{ .ctx = null };
    _ = m.mlx_synchronize(gs);
    _ = m.mlx_clear_cache();

    var act_after: usize = 0;
    _ = m.mlx_get_active_memory(&act_after);
    try std.testing.expectEqual(act_before, act_after);
}

test "memory/audit break-it: int64/uint64 remainder, any_axes bounds, layer_norm bias-only, as_strided neg shape, qmm gs=0" {
    const m = qs.mlx;
    var avail = false;
    _ = m.mlx_metal_is_available(&avail);
    if (!avail) return error.SkipZigTest;
    const gs = m.mlx_default_gpu_stream_new();

    // 1. mlx_remainder on int64 & uint64 (17 % 5 == 2, not 22!).
    {
        const sh1 = [_]c_int{2};
        const a_i64 = [_]i64{ 17, -17 };
        const b_i64 = [_]i64{ 5, 5 };
        const arr_a = m.mlx_array_new_data(&a_i64, &sh1, 1, .int64);
        defer _ = m.mlx_array_free(arr_a);
        const arr_b = m.mlx_array_new_data(&b_i64, &sh1, 1, .int64);
        defer _ = m.mlx_array_free(arr_b);
        var rem_i64 = m.mlx_array_new();
        defer _ = m.mlx_array_free(rem_i64);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_remainder(&rem_i64, arr_a, arr_b, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const got_i64 = m.mlx_array_data_int64(rem_i64).?[0..2];
        try std.testing.expectEqual(@as(i64, 2), got_i64[0]);
        try std.testing.expectEqual(@as(i64, 3), got_i64[1]);

        const a_u64 = [_]u64{ 17, 100 };
        const b_u64 = [_]u64{ 5, 7 };
        const u_a = m.mlx_array_new_data(&a_u64, &sh1, 1, .uint64);
        defer _ = m.mlx_array_free(u_a);
        const u_b = m.mlx_array_new_data(&b_u64, &sh1, 1, .uint64);
        defer _ = m.mlx_array_free(u_b);
        var rem_u64 = m.mlx_array_new();
        defer _ = m.mlx_array_free(rem_u64);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_remainder(&rem_u64, u_a, u_b, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const got_u64 = m.mlx_array_data_uint64(rem_u64).?[0..2];
        try std.testing.expectEqual(@as(u64, 2), got_u64[0]);
        try std.testing.expectEqual(@as(u64, 2), got_u64[1]);
    }

    // 2. mlx_any_axes bounds & duplicate-axis checks.
    {
        const sh2 = [_]c_int{ 2, 2 };
        const vals = [_]bool{ false, true, false, false };
        const arr = m.mlx_array_new_data(&vals, &sh2, 2, .bool_);
        defer _ = m.mlx_array_free(arr);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        const too_many_axes = [_]c_int{ 0, 1, 0 };
        try std.testing.expectEqual(@as(c_int, -1), m.mlx_any_axes(&out, arr, &too_many_axes, 3, false, gs));
        const dup_axes = [_]c_int{ 0, 0 };
        try std.testing.expectEqual(@as(c_int, -1), m.mlx_any_axes(&out, arr, &dup_axes, 2, false, gs));
        const ok_axes = [_]c_int{1};
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_any_axes(&out, arr, &ok_axes, 1, false, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const got_b = m.mlx_array_data_bool(out).?[0..2];
        try std.testing.expect(got_b[0]);
        try std.testing.expect(!got_b[1]);
    }

    // 3. mlx_fast_layer_norm with weight=null, bias=f32 on bf16 input promotes dtype to float32.
    {
        const sh_x = [_]c_int{ 1, 4 };
        const sh_b = [_]c_int{4};
        const x_bf = [_]u16{
            qs.f32ToBf16(1.0),
            qs.f32ToBf16(2.0),
            qs.f32ToBf16(3.0),
            qs.f32ToBf16(4.0),
        };
        const b_f32 = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
        const x_arr = m.mlx_array_new_data(&x_bf, &sh_x, 2, .bfloat16);
        defer _ = m.mlx_array_free(x_arr);
        const b_arr = m.mlx_array_new_data(&b_f32, &sh_b, 1, .float32);
        defer _ = m.mlx_array_free(b_arr);
        const empty_w = m.mlx_array_new();
        defer _ = m.mlx_array_free(empty_w);
        var ln_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(ln_out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_layer_norm(&ln_out, x_arr, empty_w, b_arr, 1e-5, gs));
        try std.testing.expectEqual(m.mlx_dtype.float32, m.mlx_array_dtype(ln_out));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const got_ln = m.mlx_array_data_float32(ln_out).?[0..4];
        try std.testing.expectApproxEqAbs(@as(f32, 0.5), (got_ln[0] + got_ln[1] + got_ln[2] + got_ln[3]) * 0.25, 1e-3);
    }

    // 4. mlx_as_strided rejects negative shape dims.
    {
        const sh4 = [_]c_int{4};
        const data = [_]f32{ 1, 2, 3, 4 };
        const arr = m.mlx_array_new_data(&data, &sh4, 1, .float32);
        defer _ = m.mlx_array_free(arr);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        const neg_sh = [_]c_int{-1};
        const st1 = [_]i64{1};
        try std.testing.expectEqual(@as(c_int, -1), m.mlx_as_strided(&out, arr, &neg_sh, 1, &st1, 1, 0, gs));
    }

    // 5. mlx_quantized_matmul rejects invalid group_size = 0.
    {
        const sh_x = [_]c_int{ 1, 64 };
        const sh_w = [_]c_int{ 8, 8 };
        const sh_sb = [_]c_int{ 8, 1 };
        var x_arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(x_arr);
        var w_arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(w_arr);
        var s_arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(s_arr);
        var b_arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(b_arr);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&x_arr, &sh_x, 2, .bfloat16, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&w_arr, &sh_w, 2, .uint32, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&s_arr, &sh_sb, 2, .bfloat16, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&b_arr, &sh_sb, 2, .bfloat16, gs));
        try std.testing.expectEqual(
            @as(c_int, -1),
            m.mlx_quantized_matmul(&out, x_arr, w_arr, s_arr, b_arr, true, m.mlx_optional_int.some(0), m.mlx_optional_int.some(4), "affine", gs),
        );
    }
}

test "memory/audit break-it: NativeGraph overlap pass-through, misaligned dynamic input rejection, and KernelBox PSO cache_id across shutdown" {
    const m = qs.mlx;
    var avail = false;
    _ = m.mlx_metal_is_available(&avail);
    if (!avail) return error.SkipZigTest;
    const gs = m.mlx_default_gpu_stream_new();

    // 1. NativeGraph overlapping out_arrays / dynamic_inputs pass-through safety + misaligned slice rejection.
    {
        const sh16 = [_]c_int{16};
        var x_vals: [16]f32 = undefined;
        var y_vals: [16]f32 = undefined;
        for (0..16) |i| {
            x_vals[i] = @as(f32, @floatFromInt(i + 1));
            y_vals[i] = 10.0;
        }
        const x_tpl = m.mlx_array_new_data(&x_vals, &sh16, 1, .float32);
        defer _ = m.mlx_array_free(x_tpl);
        const y_tpl = m.mlx_array_new_data(&y_vals, &sh16, 1, .float32);
        defer _ = m.mlx_array_free(y_tpl);

        var ng = m.NativeGraph.init(std.testing.allocator);
        defer ng.deinit();
        try ng.beginCaptureDefault();
        const px = try ng.bindDynamic(x_tpl);
        defer _ = m.mlx_array_free(px);
        const py = try ng.bindDynamic(y_tpl);
        defer _ = m.mlx_array_free(py);
        var psum = m.mlx_array_new();
        defer _ = m.mlx_array_free(psum);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&psum, px, py, gs));
        // Output 0 is computed sum, Output 1 is pass-through `px` (tests out_arrays[0] overwriting `x_live`
        // BEFORE out_arrays[1] views `x_live` if views were built lazily during assignResult!).
        try ng.finalizeCapture(&.{ psum, px });

        var slots = [_]m.mlx_array{
            m.mlx_array_new_data(&x_vals, &sh16, 1, .float32),
            m.mlx_array_new_data(&y_vals, &sh16, 1, .float32),
        };
        defer _ = m.mlx_array_free(slots[0]);
        defer _ = m.mlx_array_free(slots[1]);
        // Pass the EXACT same `slots` slice as both `dynamic_inputs` and `out_arrays`!
        _ = try ng.replayIntoOpenStream(&slots, &slots);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const got_sum = m.mlx_array_data_float32(slots[0]).?[0..16];
        const got_pass = m.mlx_array_data_float32(slots[1]).?[0..16];
        for (0..16) |i| {
            try std.testing.expectApproxEqAbs(x_vals[i] + 10.0, got_sum[i], 1e-5);
            try std.testing.expectApproxEqAbs(x_vals[i], got_pass[i], 1e-5);
        }

        // Misaligned sliced dynamic input (byte_offset = 4, not 16B aligned as captured) must be rejected!
        const sh32 = [_]c_int{32};
        var big_vals: [32]f32 = @splat(1.0);
        const big_arr = m.mlx_array_new_data(&big_vals, &sh32, 1, .float32);
        defer _ = m.mlx_array_free(big_arr);
        var mis_slice = m.mlx_array_new();
        defer _ = m.mlx_array_free(mis_slice);
        const s0 = [_]c_int{1};
        const s1 = [_]c_int{17};
        const st = [_]c_int{1};
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&mis_slice, big_arr, &s0, 1, &s1, 1, &st, 1, gs));
        var bad_outs = [_]m.mlx_array{ m.mlx_array_new(), m.mlx_array_new() };
        defer _ = m.mlx_array_free(bad_outs[0]);
        defer _ = m.mlx_array_free(bad_outs[1]);
        try std.testing.expectError(qs.Error.InvalidShape, ng.replayIntoOpenStream(&.{ mis_slice, y_tpl }, &bad_outs));
    }

    // 2. KernelBox PSO cache survival across `mlx.shutdown()` + re-init (no stale PSO UAF!).
    {
        const in_names = [_]?[*:0]const u8{"inp"};
        const out_names = [_]?[*:0]const u8{"out"};
        const in_vec = m.mlx_vector_string_new_data(&in_names, 1);
        defer _ = m.mlx_vector_string_free(in_vec);
        const out_vec = m.mlx_vector_string_new_data(&out_names, 1);
        defer _ = m.mlx_vector_string_free(out_vec);
        const kern = m.mlx_fast_metal_kernel_new(
            "audit_pso_survive",
            in_vec,
            out_vec,
            "uint idx = thread_position_in_grid.x; if (idx < 16) out[idx] = inp[idx] + 3.0f;",
            null,
            true,
            false,
        );
        try std.testing.expect(kern.ctx != null);
        defer _ = m.mlx_fast_metal_kernel_free(kern);

        const cfg = m.mlx_fast_metal_kernel_config_new();
        defer _ = m.mlx_fast_metal_kernel_config_free(cfg);
        const sh16 = [_]c_int{16};
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(cfg, 16, 1, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_thread_group(cfg, 16, 1, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sh16, 1, .float32));

        // Run #1 on initial Runtime (populates KernelBox.fast_pso + pso_cache).
        {
            const in_data = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
            const a = m.mlx_array_new_data(&in_data, &sh16, 1, .float32);
            defer _ = m.mlx_array_free(a);
            const iv = m.mlx_vector_array_new_value(a);
            defer _ = m.mlx_vector_array_free(iv);
            var ov = m.mlx_vector_array_new();
            defer _ = m.mlx_vector_array_free(ov);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, gs));
            var o0 = m.mlx_array_new();
            defer _ = m.mlx_array_free(o0);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&o0, ov, 0));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
            const got = m.mlx_array_data_float32(o0).?[0..16];
            try std.testing.expectApproxEqAbs(@as(f32, 4.0), got[0], 1e-5);
            try std.testing.expectApproxEqAbs(@as(f32, 19.0), got[15], 1e-5);
        }

        // Destroy global Runtime + its PipelineCache while `kern` stays alive!
        m.shutdown();

        // Run #2 on fresh Runtime (new PipelineCache.instance_id): must recompile cleanly without UAF!
        {
            const in_data = [_]f32{ 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32 };
            const a = m.mlx_array_new_data(&in_data, &sh16, 1, .float32);
            defer _ = m.mlx_array_free(a);
            const iv = m.mlx_vector_array_new_value(a);
            defer _ = m.mlx_vector_array_free(iv);
            var ov = m.mlx_vector_array_new();
            defer _ = m.mlx_vector_array_free(ov);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, gs));
            var o0 = m.mlx_array_new();
            defer _ = m.mlx_array_free(o0);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&o0, ov, 0));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
            const got = m.mlx_array_data_float32(o0).?[0..16];
            try std.testing.expectApproxEqAbs(@as(f32, 5.0), got[0], 1e-5);
            try std.testing.expectApproxEqAbs(@as(f32, 35.0), got[15], 1e-5);
        }
    }
}

test "break-it: qs_buffer_contents and accessors do not leak ARC retains on non-Cocoa threads" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const cf = struct {
        extern "c" fn CFGetRetainCount(cf: *const anyopaque) isize;
    };
    var ctx = qs.Context.init(std.testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (ctx.dev.info.backend != .metal) return error.SkipZigTest;

    // Run on a fresh raw Zig thread with zero outer Cocoa @autoreleasepool so any
    // unpooled `objc_retainAutorelease` (e.g. from `MTLBuffer.contents` NS_RETURNS_INNER_POINTER)
    // immediately shows up as a leaked retain count > 1.
    const Worker = struct {
        dev: qs.Device,
        rc_after_alloc: isize = 0,
        rc_after_contents_loop: isize = 0,
        rc_after_event_loop: isize = 0,
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            var buf = qs.Buffer.alloc(self.dev, 4 * 1024 * 1024) catch |e| {
                self.err = e;
                return;
            };
            defer buf.deinit();
            self.rc_after_alloc = cf.CFGetRetainCount(buf.raw);
            for (0..16) |_| {
                _ = qs.backend.metal.c.qs_buffer_contents(buf.raw);
                _ = qs.backend.metal.c.qs_buffer_length(buf.raw);
            }
            self.rc_after_contents_loop = cf.CFGetRetainCount(buf.raw);

            var ev = self.dev.createEvent() catch |e| {
                self.err = e;
                return;
            };
            defer ev.deinit();
            for (1..17) |v| {
                ev.signalCpu(v);
                _ = ev.signaledValue();
            }
            self.rc_after_event_loop = cf.CFGetRetainCount(ev.raw);
        }
    };
    var w: Worker = .{ .dev = ctx.dev };
    const th = try std.Thread.spawn(.{}, Worker.run, .{&w});
    th.join();
    if (w.err) |e| return e;
    try std.testing.expectEqual(@as(isize, 1), w.rc_after_alloc);
    try std.testing.expectEqual(@as(isize, 1), w.rc_after_contents_loop);
    try std.testing.expectEqual(@as(isize, 1), w.rc_after_event_loop);
}

test "wave26-33: GPU 4-bit LSD radix argsort stability & parity (n=4097, i32/u32/f32 with duplicates)" {
    const m = qs.mlx;
    const gs = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(gs);

    const n: usize = 4097;
    const sh = [_]c_int{@intCast(n)};

    // 1. int32 with negative values and heavy duplicates (tests signed flip + stability).
    {
        var vals = try std.testing.allocator.alloc(i32, n);
        defer std.testing.allocator.free(vals);
        for (0..n) |i| {
            const bucket: i32 = @intCast((i * 37 + 13) % 64);
            vals[i] = bucket - 32;
        }
        const a = m.mlx_array_new_data(vals.ptr, &sh, 1, .int32);
        defer _ = m.mlx_array_free(a);
        var idx = m.mlx_array_new();
        defer _ = m.mlx_array_free(idx);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argsort_axis(&idx, a, -1, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const got = m.mlx_array_data_uint32(idx).?[0..n];
        for (1..n) |i| {
            const p = got[i - 1];
            const c = got[i];
            try std.testing.expect(p < n and c < n);
            try std.testing.expect(vals[p] <= vals[c]);
            if (vals[p] == vals[c]) {
                // Stable sort: ties MUST preserve ascending original index.
                try std.testing.expect(p < c);
            }
        }
    }

    // 2. uint32 with high-bit values and duplicates.
    {
        var vals = try std.testing.allocator.alloc(u32, n);
        defer std.testing.allocator.free(vals);
        for (0..n) |i| {
            vals[i] = if ((i & 1) == 0)
                0x8000_0000 +% @as(u32, @intCast((i * 19) % 128))
            else
                @as(u32, @intCast((i * 29) % 128));
        }
        const a = m.mlx_array_new_data(vals.ptr, &sh, 1, .uint32);
        defer _ = m.mlx_array_free(a);
        var idx = m.mlx_array_new();
        defer _ = m.mlx_array_free(idx);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argsort_axis(&idx, a, -1, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const got = m.mlx_array_data_uint32(idx).?[0..n];
        for (1..n) |i| {
            const p = got[i - 1];
            const c = got[i];
            try std.testing.expect(vals[p] <= vals[c]);
            if (vals[p] == vals[c]) try std.testing.expect(p < c);
        }
    }

    // 3. float32 with negatives, zeros, and duplicates.
    {
        var vals = try std.testing.allocator.alloc(f32, n);
        defer std.testing.allocator.free(vals);
        for (0..n) |i| {
            const k: i32 = @as(i32, @intCast((i * 41 + 7) % 97)) - 48;
            vals[i] = @as(f32, @floatFromInt(k)) * 0.25;
        }
        const a = m.mlx_array_new_data(vals.ptr, &sh, 1, .float32);
        defer _ = m.mlx_array_free(a);
        var idx = m.mlx_array_new();
        defer _ = m.mlx_array_free(idx);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argsort_axis(&idx, a, -1, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const got = m.mlx_array_data_uint32(idx).?[0..n];
        for (1..n) |i| {
            const p = got[i - 1];
            const c = got[i];
            try std.testing.expect(vals[p] <= vals[c]);
            if (vals[p] == vals[c]) try std.testing.expect(p < c);
        }
    }
}

test "wave26-33: qs_bf16_mlx_gemv_wide_nv6_kl32 exact 0-ULP row-invariance vs M=1" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| {
        if (err == qs.Error.NoMetalDevice) return error.SkipZigTest;
        return err;
    };
    defer ctx.deinit();
    if (ctx.dev.info.backend != .metal) return error.SkipZigTest;

    const prev_order = qs.types.getMathOrder();
    qs.types.setMathOrder(.mlx);
    defer qs.types.setMathOrder(prev_order);

    const M: u32 = 6;
    const N: u32 = 256;
    const K: u32 = 512;
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const x6 = try arena.allocTensor(&.{ M, K }, .bfloat16);
    const w = try arena.allocTensor(&.{ N, K }, .bfloat16);
    const y6 = try arena.allocTensor(&.{ M, N }, .bfloat16);
    const x1 = try arena.allocTensor(&.{ 1, K }, .bfloat16);
    const y1 = try arena.allocTensor(&.{ 1, N }, .bfloat16);

    const x6_s = x6.hostSlice(u16).?;
    for (0..M) |r| {
        for (0..K) |k| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(((r * 131 + k * 17) % 29))) - 14)) * 0.0625;
            x6_s[r * K + k] = qs.types.f32ToBf16(v);
        }
    }
    const w_s = w.hostSlice(u16).?;
    for (0..N) |n_i| {
        for (0..K) |k| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(((n_i * 73 + k * 23) % 31))) - 15)) * 0.0625;
            w_s[n_i * K + k] = qs.types.f32ToBf16(v);
        }
    }

    // Run M=6 (exercises qs_bf16_mlx_gemv_wide_nv6_kl32_bf16).
    {
        var cb = try qs.CommandBuffer.begin(ctx.queue, false);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x6, w, y6);
        enc.end();
        try cb.commitAsync();
        _ = try cb.wait();
    }

    // Compare every row r=0..5 bit-for-bit against M=1 bf16GemmNt.
    const y6_s = y6.hostSlice(u16).?;
    const x1_s = x1.hostSlice(u16).?;
    const y1_s = y1.hostSlice(u16).?;
    for (0..M) |r| {
        @memcpy(x1_s, x6_s[r * K .. (r + 1) * K]);
        var cb = try qs.CommandBuffer.begin(ctx.queue, false);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x1, w, y1);
        enc.end();
        try cb.commitAsync();
        _ = try cb.wait();
        for (0..N) |n_i| {
            try std.testing.expectEqual(y1_s[n_i], y6_s[r * N + n_i]);
        }
    }
}

test "wave26-33: qs_mxfp8_qmm_nax_128x64_bk64_8sg static extents & edge-tile parity vs qmv" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| {
        if (err == qs.Error.NoMetalDevice) return error.SkipZigTest;
        return err;
    };
    defer ctx.deinit();
    if (ctx.dev.info.backend != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    // Case 1: aligned full tiles hitting t128x64 >= 240 (4 * 2 * 30 = 240).
    // Case 2: edge tiles (M=260, N=1924) exercising both full static-extents & dynamic tail paths.
    const cases = [_]struct { B: u32, M: u32, N: u32, K: u32 }{
        .{ .B = 4, .M = 256, .N = 1920, .K = 128 },
        .{ .B = 4, .M = 260, .N = 1924, .K = 128 },
    };
    for (cases) |c| {
        const x_bytes = @as(usize, c.B) * c.M * c.K * 2;
        const w_bytes = @as(usize, c.B) * c.N * c.K;
        const s_bytes = @as(usize, c.B) * c.N * (c.K / 32);
        const y_bytes = @as(usize, c.B) * c.M * c.N * 2;
        var arena = try ctx.createArena(x_bytes + w_bytes + s_bytes + 2 * y_bytes + 4 * 1024 * 1024);
        defer arena.deinit();

        const tx = try arena.allocTensor(&.{ @intCast(c.B), @intCast(c.M), @intCast(c.K) }, .bfloat16);
        const tw = try arena.allocTensor(&.{ @intCast(c.B), @intCast(c.N), @intCast(c.K) }, .uint8);
        const ts = try arena.allocTensor(&.{ @intCast(c.B), @intCast(c.N), @intCast(c.K / 32) }, .uint8);
        const y_nax = try arena.allocTensor(&.{ @intCast(c.B), @intCast(c.M), @intCast(c.N) }, .bfloat16);
        const y_ref = try arena.allocTensor(&.{ @intCast(c.B), @intCast(c.M), @intCast(c.N) }, .bfloat16);

        const xs = tx.hostSlice(u16).?;
        for (xs, 0..) |*v, i| {
            const f: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i * 17 + 3) % 19)) - 9)) * 0.125;
            v.* = qs.types.f32ToBf16(f);
        }
        const ws = tw.hostSlice(u8).?;
        for (ws, 0..) |*v, i| {
            // Valid non-NaN E4M3FN codes across positive & negative values.
            const mag: u8 = @intCast((i * 13 + 5) % 0x48);
            const sign: u8 = if ((i & 3) == 0) 0x80 else 0x00;
            v.* = sign | mag;
        }
        const ss = ts.hostSlice(u8).?;
        for (ss, 0..) |*v, i| {
            v.* = @intCast(124 + (i % 6));
        }

        var cb = try qs.CommandBuffer.begin(ctx.queue, false);
        var enc = try cb.beginCompute();
        try qs.mlx_mxfp.qmmNax(ctx.dev, &ctx.pipelines, &enc, .mxfp8, tx, tw, ts, null, y_nax, c.B, c.M, c.N, c.K);
        try qs.mlx_mxfp.qmv(ctx.dev, &ctx.pipelines, &enc, .mxfp8, tx, tw, ts, null, y_ref, c.B, c.M, c.N, c.K);
        enc.end();
        try cb.commitAsync();
        _ = try cb.wait();

        const got = y_nax.hostSlice(u16).?;
        const exp = y_ref.hostSlice(u16).?;
        var max_diff: f32 = 0.0;
        for (got, exp) |g, e| {
            const d = @abs(qs.types.bf16ToF32(g) - qs.types.bf16ToF32(e));
            if (d > max_diff) max_diff = d;
        }
        try std.testing.expect(max_diff <= 1e-2);
    }
}

test "wave26-33: strided concat qs_copy_into_slice_u16x8 bit-exact parity" {
    const m = qs.mlx;
    const gs = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(gs);

    const rows: usize = 16;
    const c0: usize = 16;
    const c1: usize = 24;
    const c_tot = c0 + c1;
    var a_data: [rows * c0]u16 = undefined;
    var b_data: [rows * c1]u16 = undefined;
    for (0..rows) |r| {
        for (0..c0) |j| a_data[r * c0 + j] = qs.types.f32ToBf16(@floatFromInt(r * 100 + j + 1));
        for (0..c1) |j| b_data[r * c1 + j] = qs.types.f32ToBf16(@floatFromInt(r * 100 + c0 + j + 1));
    }
    const sh_a = [_]c_int{ @intCast(rows), @intCast(c0) };
    const sh_b = [_]c_int{ @intCast(rows), @intCast(c1) };
    const a = m.mlx_array_new_data(&a_data, &sh_a, 2, .bfloat16);
    defer _ = m.mlx_array_free(a);
    const b = m.mlx_array_new_data(&b_data, &sh_b, 2, .bfloat16);
    defer _ = m.mlx_array_free(b);
    const pair = [_]m.mlx_array{ a, b };
    const vec = m.mlx_vector_array_new_data(&pair, 2);
    defer _ = m.mlx_vector_array_free(vec);
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&out, vec, 1, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const got = m.mlx_array_data_bfloat16(out).?[0 .. rows * c_tot];
    for (0..rows) |r| {
        for (0..c0) |j| try std.testing.expectEqual(a_data[r * c0 + j], got[r * c_tot + j]);
        for (0..c1) |j| try std.testing.expectEqual(b_data[r * c1 + j], got[r * c_tot + c0 + j]);
    }
}

test "wave26-33: mlxArrayDataConst ensureHostReadable does not block on downstream GPU readers + small async_eval" {
    const m = qs.mlx;
    const gs = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(gs);

    const sh_sm = [_]c_int{16};
    var init_a: [16]f32 = undefined;
    for (0..16) |i| init_a[i] = @floatFromInt(i + 1);
    const x = m.mlx_array_new_data(&init_a, &sh_sm, 1, .float32);
    defer _ = m.mlx_array_free(x);
    var prod = m.mlx_array_new();
    defer _ = m.mlx_array_free(prod);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&prod, x, x, gs));

    // Small-tensor `mlx_async_eval` flushes immediately so `prod` completes in its own epoch.
    const pv = m.mlx_vector_array_new_value(prod);
    defer _ = m.mlx_vector_array_free(pv);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_async_eval(pv));

    // Enqueue a downstream GPU reader consuming `prod` (stamps `prod.read_epochs` with a later epoch).
    var reader_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(reader_out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&reader_out, prod, x, gs));

    // Read-only `mlx_array_data_float32` uses `ensureHostReadable` (waits ONLY on `prod.write_epochs`),
    // returning exact producer values cleanly even while `reader_out` is queued/in-flight.
    const got_p = m.mlx_array_data_float32(prod).?[0..16];
    for (0..16) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(2 * (i + 1))), got_p[i], 1e-5);
    }

    // Downstream reader must also complete with exact values (`2*(i+1) + (i+1) = 3*(i+1)`).
    const got_r = m.mlx_array_data_float32(reader_out).?[0..16];
    for (0..16) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(3 * (i + 1))), got_r[i], 1e-5);
    }
}

test "wave34: NVFP4 global_scale divides by 2688 (448*6) across dequant, qmv, qmm_nax, and gather_qmm" {
    const m = qs.mlx;
    const gs = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(gs);

    // E2M1 code 2 (1.0), E4M3 scale 0x38 (1.0), global_scale = 5376.0 -> 5376 / (448*6) = 2.0!
    const N: usize = 64;
    const K: usize = 64;
    const w_words: [N * (K / 8)]u32 = @splat(0x22222222);
    const sc_bytes: [N * (K / 16)]u8 = @splat(0x38); // E4M3 1.0 = 0x38
    const gsc_val = [_]f32{5376.0}; // 5376 / 2688 = 2.0

    const w_arr = m.mlx_array_new_data(&w_words, &[_]c_int{ N, K / 8 }, 2, .uint32);
    defer _ = m.mlx_array_free(w_arr);
    const sc_arr = m.mlx_array_new_data(&sc_bytes, &[_]c_int{ N, K / 16 }, 2, .uint8);
    defer _ = m.mlx_array_free(sc_arr);
    const gsc_arr = m.mlx_array_new_data(&gsc_val, &[_]c_int{1}, 1, .float32);
    defer _ = m.mlx_array_free(gsc_arr);

    // 1. mlx_dequantize with non-unity global_scale (5376.0 -> 2.0)
    var dq = m.mlx_array_new();
    defer _ = m.mlx_array_free(dq);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_dequantize(&dq, w_arr, sc_arr, .{}, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", gsc_arr, m.mlx_optional_dtype.some(.float32), gs));

    // 2. mlx_gather_qmm with non-unity global_scale (5376.0 -> 2.0 * K)
    var x1_bf: [K]u16 = undefined;
    for (0..K) |k| x1_bf[k] = qs.f32ToBf16(1.0);
    const w_e: [2 * N * (K / 8)]u32 = @splat(0x22222222);
    const sc_e: [2 * N * (K / 16)]u8 = @splat(0x38);
    const we_arr = m.mlx_array_new_data(&w_e, &[_]c_int{ 2, N, K / 8 }, 3, .uint32);
    defer _ = m.mlx_array_free(we_arr);
    const sce_arr = m.mlx_array_new_data(&sc_e, &[_]c_int{ 2, N, K / 16 }, 3, .uint8);
    defer _ = m.mlx_array_free(sce_arr);
    const xg = m.mlx_array_new_data(&x1_bf, &[_]c_int{ 1, 1, K }, 3, .bfloat16);
    defer _ = m.mlx_array_free(xg);
    const ridx_data = [_]u32{ 0, 1 };
    const ridx = m.mlx_array_new_data(&ridx_data, &[_]c_int{ 1, 2 }, 2, .uint32);
    defer _ = m.mlx_array_free(ridx);
    var yg = m.mlx_array_new();
    defer _ = m.mlx_array_free(yg);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_gather_qmm(&yg, xg, we_arr, sce_arr, .{}, .{}, ridx, true, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", gsc_arr, false, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));

    const dqp = m.mlx_array_data_float32(dq).?[0 .. N * K];
    for (0..N * K) |i| try std.testing.expectApproxEqAbs(@as(f32, 2.0), dqp[i], 1e-5);
    const ygp = m.mlx_array_data_bfloat16(yg).?[0 .. 2 * N];
    for (0..N) |j| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(2 * K)), qs.bf16ToF32(ygp[j]), 1e-2);
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(2 * K)), qs.bf16ToF32(ygp[N + j]), 1e-2);
    }

    // 3. Direct qs.mlx_mxfp.qmv (M=1) & qs.mlx_mxfp.qmmNax (M=64) with global_scale = 5376.0 -> 2.0 * K!
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var w_buf = try qs.Buffer.alloc(ctx.dev, @sizeOf(@TypeOf(w_words)));
    defer w_buf.deinit();
    @memcpy(w_buf.sliceAs(u32, w_words.len).?, &w_words);
    var sc_buf = try qs.Buffer.alloc(ctx.dev, sc_bytes.len);
    defer sc_buf.deinit();
    @memcpy(sc_buf.sliceAs(u8, sc_bytes.len).?, &sc_bytes);
    var gs_buf = try qs.Buffer.alloc(ctx.dev, @sizeOf(f32));
    defer gs_buf.deinit();
    gs_buf.sliceAs(f32, 1).?[0] = 5376.0;
    var x64_buf = try qs.Buffer.alloc(ctx.dev, 64 * K * @sizeOf(u16));
    defer x64_buf.deinit();
    for (x64_buf.sliceAs(u16, 64 * K).?) |*v| v.* = qs.f32ToBf16(1.0);
    var y1_buf = try qs.Buffer.alloc(ctx.dev, N * @sizeOf(u16));
    defer y1_buf.deinit();
    var y64_buf = try qs.Buffer.alloc(ctx.dev, 64 * N * @sizeOf(u16));
    defer y64_buf.deinit();

    const wt = try w_buf.asTensor(&.{ N, K / 8 }, .uint32);
    const sct = try sc_buf.asTensor(&.{ N, K / 16 }, .uint8);
    const gst = try gs_buf.asTensor(&.{1}, .float32);
    const x1t = try x64_buf.asTensor(&.{ 1, K }, .bfloat16);
    const x64t = try x64_buf.asTensor(&.{ 64, K }, .bfloat16);
    const y1t = try y1_buf.asTensor(&.{ 1, N }, .bfloat16);
    const y64t = try y64_buf.asTensor(&.{ 64, N }, .bfloat16);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.mlx_mxfp.qmv(ctx.dev, &ctx.pipelines, &enc, .nvfp4, x1t, wt, sct, gst, y1t, 1, 1, N, K);
    try qs.mlx_mxfp.qmmNax(ctx.dev, &ctx.pipelines, &enc, .nvfp4, x64t, wt, sct, gst, y64t, 1, 64, N, K);
    enc.end();
    _ = try cb.commitAndWait();

    const y1p = y1_buf.sliceAs(u16, N).?;
    const y64p = y64_buf.sliceAs(u16, 64 * N).?;
    for (0..N) |j| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(2 * K)), qs.bf16ToF32(y1p[j]), 1e-2);
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(2 * K)), qs.bf16ToF32(y64p[j]), 1e-2);
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(2 * K)), qs.bf16ToF32(y64p[63 * N + j]), 1e-2);
    }
}

test "wave34: mlx_gather_mm multi-token MoE has_lhs_idx=2 repeats each token for its routes" {
    const m = qs.mlx;
    const gs = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(gs);

    // T=3 tokens, top_k=2 routes per token -> M=6 outputs, lhs_rows=3.
    // Token t has all elements = float(t + 1); expert e has identity-like sum = float(e + 1).
    const T: usize = 3;
    const R: usize = 2;
    const E: usize = 4;
    const K: usize = 8;
    const N: usize = 8;
    var x_bf: [T * K]u16 = undefined;
    for (0..T) |t| {
        for (0..K) |k| x_bf[t * K + k] = qs.f32ToBf16(@floatFromInt(t + 1));
    }
    var w_bf: [E * K * N]u16 = undefined;
    for (0..E) |e| {
        for (0..K * N) |i| w_bf[e * K * N + i] = qs.f32ToBf16(@floatFromInt(e + 1));
    }
    const rhs_idx = [_]u32{ 0, 1, 2, 3, 1, 2 }; // [T=3, R=2]

    const x_arr = m.mlx_array_new_data(&x_bf, &[_]c_int{ T, 1, K }, 3, .bfloat16);
    defer _ = m.mlx_array_free(x_arr);
    const w_arr = m.mlx_array_new_data(&w_bf, &[_]c_int{ E, K, N }, 3, .bfloat16);
    defer _ = m.mlx_array_free(w_arr);
    const r_arr = m.mlx_array_new_data(&rhs_idx, &[_]c_int{ T, R }, 2, .uint32);
    defer _ = m.mlx_array_free(r_arr);

    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_gather_mm(&out, x_arr, w_arr, .{}, r_arr, false, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));

    const got = m.mlx_array_data_bfloat16(out).?[0 .. T * R * N];
    for (0..T) |t| {
        for (0..R) |r| {
            const e = rhs_idx[t * R + r];
            const expected: f32 = @floatFromInt((t + 1) * (e + 1) * K);
            const row = (t * R + r) * N;
            for (0..N) |j| {
                try std.testing.expectApproxEqAbs(expected, qs.bf16ToF32(got[row + j]), 1e-2);
            }
        }
    }
}

test "wave34: mlx_fast_rms_norm promotes result_type(x, weight) for bf16+f32 and supports f16" {
    const m = qs.mlx;
    const gs = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(gs);

    const D: usize = 16;
    var x_bf: [D]u16 = undefined;
    var w_f32: [D]f32 = undefined;
    for (0..D) |i| {
        x_bf[i] = qs.f32ToBf16(2.0);
        w_f32[i] = 1.0 + 0.001 * @as(f32, @floatFromInt(i));
    }
    const xb = m.mlx_array_new_data(&x_bf, &[_]c_int{ 1, D }, 2, .bfloat16);
    defer _ = m.mlx_array_free(xb);
    const wf = m.mlx_array_new_data(&w_f32, &[_]c_int{D}, 1, .float32);
    defer _ = m.mlx_array_free(wf);

    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&out, xb, wf, 1e-6, gs));
    try std.testing.expectEqual(m.mlx_dtype.float32, m.mlx_array_dtype(out));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const got = m.mlx_array_data_float32(out).?[0..D];
    for (0..D) |i| {
        // Constant x=2.0 -> rms = sqrt(4 + 1e-6) ≈ 2.0 -> normalized = 1.0 * w_f32[i]
        try std.testing.expectApproxEqAbs(w_f32[i], got[i], 1e-4);
    }

    // f16 x + f16 weight -> f16 output
    var x_f16: [D]f16 = undefined;
    var w_f16: [D]f16 = undefined;
    for (0..D) |i| {
        x_f16[i] = 2.0;
        w_f16[i] = 1.5;
    }
    const xh = m.mlx_array_new_data(&x_f16, &[_]c_int{ 1, D }, 2, .float16);
    defer _ = m.mlx_array_free(xh);
    const wh = m.mlx_array_new_data(&w_f16, &[_]c_int{D}, 1, .float16);
    defer _ = m.mlx_array_free(wh);
    var out_h = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_h);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&out_h, xh, wh, 1e-6, gs));
    try std.testing.expectEqual(m.mlx_dtype.float16, m.mlx_array_dtype(out_h));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const got_h = m.mlx_array_data_float16(out_h).?[0..D];
    for (0..D) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, 1.5), @as(f32, @floatCast(got_h[i])), 5e-3);
    }
}

test "wave34: qs_matmul_f32_nt_vec4 parity and 0-ULP row-invariance for M=1,6,9" {
    const m = qs.mlx;
    const gs = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(gs);

    const allocator = std.testing.allocator;
    const M_max: usize = 9;
    const N: usize = 256;
    const K: usize = 512;

    const a_host = try allocator.alloc(f32, M_max * K);
    defer allocator.free(a_host);
    const b_host = try allocator.alloc(f32, N * K);
    defer allocator.free(b_host);
    for (0..M_max * K) |i| {
        a_host[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 37 + 11) % 29)) - 14)) * 0.0625;
    }
    for (0..N * K) |i| {
        b_host[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 53 + 7) % 31)) - 15)) * 0.0625;
    }

    const b_arr = m.mlx_array_new_data(b_host.ptr, &[_]c_int{ N, K }, 2, .float32);
    defer _ = m.mlx_array_free(b_arr);
    var bt_arr = m.mlx_array_new();
    defer _ = m.mlx_array_free(bt_arr);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&bt_arr, b_arr, gs));

    const a1 = m.mlx_array_new_data(a_host.ptr, &[_]c_int{ 1, K }, 2, .float32);
    defer _ = m.mlx_array_free(a1);
    const a6 = m.mlx_array_new_data(a_host.ptr, &[_]c_int{ 6, K }, 2, .float32);
    defer _ = m.mlx_array_free(a6);
    const a9 = m.mlx_array_new_data(a_host.ptr, &[_]c_int{ 9, K }, 2, .float32);
    defer _ = m.mlx_array_free(a9);

    var y1 = m.mlx_array_new();
    defer _ = m.mlx_array_free(y1);
    var y6 = m.mlx_array_new();
    defer _ = m.mlx_array_free(y6);
    var y9 = m.mlx_array_new();
    defer _ = m.mlx_array_free(y9);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&y1, a1, bt_arr, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&y6, a6, bt_arr, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&y9, a9, bt_arr, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));

    const p1 = m.mlx_array_data_float32(y1).?[0..N];
    const p6 = m.mlx_array_data_float32(y6).?[0 .. 6 * N];
    const p9 = m.mlx_array_data_float32(y9).?[0 .. 9 * N];

    // 0-ULP bit-identical row 0 across M=1, M=6, M=9 and rows 0..5 across M=6, M=9!
    for (0..N) |j| {
        try std.testing.expectEqual(@as(u32, @bitCast(p1[j])), @as(u32, @bitCast(p6[j])));
        try std.testing.expectEqual(@as(u32, @bitCast(p1[j])), @as(u32, @bitCast(p9[j])));
    }
    for (0..6 * N) |i| {
        try std.testing.expectEqual(@as(u32, @bitCast(p6[i])), @as(u32, @bitCast(p9[i])));
    }
    // Check numeric accuracy vs CPU f64 reference on row 8
    for (0..N) |j| {
        var ref: f64 = 0.0;
        for (0..K) |k| ref += @as(f64, a_host[8 * K + k]) * @as(f64, b_host[j * K + k]);
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), p9[8 * N + j], 1e-3);
    }

    // Also verify qs_matmul_f32_nn_vec4 on exact DSpark P @ V shape: [5, 64, 261] @ [261, 192] (odd K, broadcast B)
    const B_nn: usize = 5;
    const M_nn: usize = 64;
    const K_nn: usize = 261;
    const N_nn: usize = 192;
    const pa_host = try allocator.alloc(f32, B_nn * M_nn * K_nn);
    defer allocator.free(pa_host);
    const kv_host = try allocator.alloc(f32, K_nn * N_nn);
    defer allocator.free(kv_host);
    for (0..pa_host.len) |i| pa_host[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 19 + 3) % 23)) - 11)) * 0.03125;
    for (0..kv_host.len) |i| kv_host[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 29 + 5) % 19)) - 9)) * 0.03125;
    const pa_arr = m.mlx_array_new_data(pa_host.ptr, &[_]c_int{ B_nn, M_nn, K_nn }, 3, .float32);
    defer _ = m.mlx_array_free(pa_arr);
    const kv_arr = m.mlx_array_new_data(kv_host.ptr, &[_]c_int{ K_nn, N_nn }, 2, .float32);
    defer _ = m.mlx_array_free(kv_arr);
    var out_nn = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_nn);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&out_nn, pa_arr, kv_arr, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const got_nn = m.mlx_array_data_float32(out_nn).?[0 .. B_nn * M_nn * N_nn];
    for ([_]usize{ 0, 2, 4 }) |b_i| {
        for ([_]usize{ 0, 17, 63 }) |m_i| {
            for ([_]usize{ 0, 47, 191 }) |n_i| {
                var ref: f64 = 0.0;
                for (0..K_nn) |k_i| {
                    ref += @as(f64, pa_host[(b_i * M_nn + m_i) * K_nn + k_i]) * @as(f64, kv_host[k_i * N_nn + n_i]);
                }
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), got_nn[(b_i * M_nn + m_i) * N_nn + n_i], 1e-3);
            }
        }
    }
}

test "wave34: argmax NaN total order, +-0.0 argsort stability, and 3D dynamic RoPE per-batch offsets" {
    const m = qs.mlx;
    const gs = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(gs);

    const allocator = std.testing.allocator;

    // 1. ArgMax 2-stage (len=8192) & 1-stage (len=64) NaN determinism: lowest-index NaN wins!
    {
        const len: usize = 8192;
        const vals = try allocator.alloc(f32, len);
        defer allocator.free(vals);
        for (0..len) |i| vals[i] = @floatFromInt(i);
        vals[1234] = std.math.nan(f32);
        vals[5678] = std.math.nan(f32);
        const x = m.mlx_array_new_data(vals.ptr, &[_]c_int{ 1, len }, 2, .float32);
        defer _ = m.mlx_array_free(x);
        var idx = m.mlx_array_new();
        defer _ = m.mlx_array_free(idx);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argmax_axis(&idx, x, 1, false, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        try std.testing.expectEqual(@as(u32, 1234), m.mlx_array_data_uint32(idx).?[0]);
    }

    // 2. +-0.0f argsort stability (preserves original index order: +0.0 at idx 0 before -0.0 at idx 1)
    {
        const vals = [_]f32{ 1.0, 0.0, -0.0, 0.0, -0.0, -1.0 };
        const x = m.mlx_array_new_data(&vals, &[_]c_int{ 1, 6 }, 2, .float32);
        defer _ = m.mlx_array_free(x);
        var idx = m.mlx_array_new();
        defer _ = m.mlx_array_free(idx);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argsort_axis(&idx, x, 1, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const got = m.mlx_array_data_uint32(idx).?[0..6];
        const expected = [_]u32{ 5, 1, 2, 3, 4, 0 };
        try std.testing.expectEqualSlices(u32, &expected, got);
    }

    // 3. 3D [B=2, S=3, D=8] dynamic RoPE with per-batch offsets [0, 5] matches 4D [2, 1, 3, 8]
    {
        const B: usize = 2;
        const S: usize = 3;
        const D: usize = 8;
        var x_data: [B * S * D]f32 = undefined;
        for (0..B * S * D) |i| x_data[i] = @as(f32, @floatFromInt(i + 1)) * 0.1;
        const offs = [_]i32{ 0, 5 };

        const x3 = m.mlx_array_new_data(&x_data, &[_]c_int{ B, S, D }, 3, .float32);
        defer _ = m.mlx_array_free(x3);
        const x4 = m.mlx_array_new_data(&x_data, &[_]c_int{ B, 1, S, D }, 4, .float32);
        defer _ = m.mlx_array_free(x4);
        const off_arr = m.mlx_array_new_data(&offs, &[_]c_int{B}, 1, .int32);
        defer _ = m.mlx_array_free(off_arr);

        var y3 = m.mlx_array_new();
        defer _ = m.mlx_array_free(y3);
        var y4 = m.mlx_array_new();
        defer _ = m.mlx_array_free(y4);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rope_dynamic(&y3, x3, D, false, m.mlx_optional_float.some(10000.0), 1.0, off_arr, .{}, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rope_dynamic(&y4, x4, D, false, m.mlx_optional_float.some(10000.0), 1.0, off_arr, .{}, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));

        const p3 = m.mlx_array_data_float32(y3).?[0 .. B * S * D];
        const p4 = m.mlx_array_data_float32(y4).?[0 .. B * S * D];
        for (0..B * S * D) |i| {
            try std.testing.expectEqual(@as(u32, @bitCast(p4[i])), @as(u32, @bitCast(p3[i])));
        }
    }
}

test "unconditional residency: owned_buf + managed_payload registered at creation and promoted on setWiredLimit(same)" {
    const m = qs.mlx;
    try m.initBackend(.metal);
    const ctx = try m.getContext();
    if (ctx.dev.info.backend != .metal or ctx.residencySetCount() == 0 or ctx.wiredLimitBytes() == 0) return error.SkipZigTest;

    const mib: usize = 1024 * 1024;
    const base_res = ctx.residentBytes();
    const base_tracked = ctx.trackedBytes();
    try std.testing.expectEqual(base_tracked, base_res);

    // 1. Large >=64 KiB mlx_array_new_data (.owned_buf, e.g. stored HINT8 trunk / dense weights):
    //    MUST be registered in MTLResidencySet immediately at creation with ZERO GPU dispatch.
    const owned_len = 2 * mib;
    const host_owned = try std.testing.allocator.alloc(u8, owned_len);
    defer std.testing.allocator.free(host_owned);
    @memset(host_owned, 0x2a);
    const owned_arr = m.mlx_array_new_data(host_owned.ptr, &[_]c_int{@intCast(owned_len)}, 1, .uint8);
    try std.testing.expect(owned_arr.ctx != null);
    defer _ = m.mlx_array_free(owned_arr);

    const after_owned_res = ctx.residentBytes();
    const after_owned_tracked = ctx.trackedBytes();
    try std.testing.expect(after_owned_res >= base_res + owned_len);
    try std.testing.expectEqual(after_owned_tracked, after_owned_res);

    // 2. Managed no-copy host buffer (.managed_payload, e.g. 113.7 GB held Engram tables):
    //    MUST be registered in MTLResidencySet immediately at wrap time with ZERO GPU dispatch.
    const page = std.heap.pageSize();
    const managed_len = std.mem.alignForward(usize, 2 * mib, page);
    const mem = try std.posix.mmap(
        null,
        managed_len,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    defer std.posix.munmap(mem);
    @memset(mem, 0x55);
    const NoopDtor = struct {
        fn release(_: ?*anyopaque) callconv(.c) void {}
    };
    const managed_arr = m.mlx_array_new_data_managed_payload(
        mem.ptr,
        &[_]c_int{ @intCast(managed_len / 4096), 4096 },
        2,
        .uint8,
        null,
        &NoopDtor.release,
    );
    try std.testing.expect(managed_arr.ctx != null);
    defer _ = m.mlx_array_free(managed_arr);

    const after_managed_res = ctx.residentBytes();
    const after_managed_tracked = ctx.trackedBytes();
    try std.testing.expect(after_managed_res >= after_owned_res + managed_len);
    try std.testing.expectEqual(after_managed_tracked, after_managed_res);

    // 3. Transient overflow into QS_NO_SET followed by free + setWiredLimit(SAME limit):
    //    MUST promote QS_NO_SET entries even when limit_bytes == prev!
    const orig_lim = ctx.wiredLimitBytes();
    defer _ = ctx.setWiredLimit(orig_lim) catch {};

    // Cap wired limit tightly so a 2 MiB transient + 2 MiB second buffer forces second into QS_NO_SET.
    const tight_lim = after_managed_res + 2 * mib + page;
    if (tight_lim > orig_lim) return error.SkipZigTest;
    _ = try ctx.setWiredLimit(tight_lim);
    var b_tmp = try ctx.allocBuffer(2 * mib);
    var b_tmp_alive = true;
    ctx.makeBufferResident(b_tmp.raw);
    defer if (b_tmp_alive) {
        ctx.evictBufferResident(b_tmp.raw);
        b_tmp.deinit();
    };
    var b_overflow = try ctx.allocBuffer(2 * mib);
    defer {
        ctx.evictBufferResident(b_overflow.raw);
        b_overflow.deinit();
    }
    ctx.makeBufferResident(b_overflow.raw);
    // b_overflow must be tracked but NOT yet wired (shortfall > 0).
    try std.testing.expect(ctx.trackedBytes() > ctx.residentBytes());

    // Free b_tmp so room opens up, then re-apply the EXACT SAME wired limit.
    ctx.evictBufferResident(b_tmp.raw);
    b_tmp.deinit();
    b_tmp_alive = false;
    _ = try ctx.setWiredLimit(tight_lim);
    // b_overflow must now be promoted and residentBytes == trackedBytes!
    try std.testing.expectEqual(ctx.trackedBytes(), ctx.residentBytes());
}

