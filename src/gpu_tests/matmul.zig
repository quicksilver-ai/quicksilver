//! Dense and quantized GEMM/GEMV parity and determinism (bf16GemmNt/Nn, Q4-G64, Q2-G64, qs_ops_matmul).
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const kg_elem = @import("quickgroup_elem");
const common = @import("common.zig");
const handleMissingDevice = common.handleMissingDevice;
const lcgNext = common.lcgNext;
const randUniform = common.randUniform;
const GuardedOutTensor = common.GuardedOutTensor;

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
        .msl_source = kg_elem.INDEX_SORT_QUANT_MSL,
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

    const tt = qs.op_contract.mintTestTicket();
    try enc.bindPipeline(tt, gen_pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(wq, 1);
    try enc.setTensorReadOnly(sc, 2);
    try enc.setTensorReadOnly(bi, 3);
    try enc.setTensor(y_gen, 4);
    try enc.setValue(QsGatherMmParams, &gen_params, 5);
    try enc.launchThreadgroups(tt, .{ @intCast(M), (@as(u32, @intCast(N)) + 7) / 8, 1 }, .{ 64, 1, 1 });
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
            try arena.reset();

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
                try std.testing.expectEqual(ord, try qs.types.getMathOrder());
                try std.testing.expectEqual(ord == .mlx, try qs.types.isMlxMathOrder());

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
        try arena.reset();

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
            try std.testing.expectEqual(ord, try qs.types.getMathOrder());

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
            try arena.reset();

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
                try std.testing.expectEqual(ord, try qs.types.getMathOrder());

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

// ---------------------------------------------------------------------------
// #667 Group 5: qs_ops_matmul GPU tests (all 3 non-MLX-order untested entries
// from #685: qs_bf16_gemm_nt_bm8, qs_bf16_gemv_n1, qs_bf16_gemm_nn_tiled).
// The 2 MLX-order SDPA 2-pass kernels are tracked in #770 (#544 parity table).
// ---------------------------------------------------------------------------

test "gpu: #667 qs_ops_matmul bf16GemmNt bm8, bf16Gemv n1, and non-NAX bf16GemmNn tiled bit-exact + guard tail" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();

    qs.types.setMathOrder(.fast_lossless);
    defer qs.types.setMathOrder(null);

    // 1) qs_bf16_gemm_nt_bm8: M=11 (2..15, crosses 2 BM=8 blocks + tail), N=1035 (>1024 skips
    //    small_n_bm8, non-multiple of 8 exercises BN=8 tail), K=40 (K%8==0, >32 multiple K chunks).
    {
        const M: usize = 11;
        const N: usize = 1035;
        const K: usize = 40;
        var arena = try ctx.createArena(4 * 1024 * 1024);
        defer arena.deinit();

        const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w = try arena.allocTensor(&.{ N, K }, .bfloat16);
        const x_sl = x.hostSlice(u16).?;
        const w_sl = w.hostSlice(u16).?;
        for (0..M) |m| {
            for (0..K) |k| {
                const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((m * 13 + k * 7 + 3) % 15)) - 7)) * 0.25;
                x_sl[m * K + k] = qs.f32ToBf16(v);
            }
        }
        for (0..N) |n| {
            for (0..K) |k| {
                const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((n * 11 + k * 5 + 1) % 13)) - 6)) * 0.25;
                w_sl[n * K + k] = qs.f32ToBf16(v);
            }
        }

        var y_g = try GuardedOutTensor.init(&ctx, &.{ M, N }, .bfloat16);
        defer y_g.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x, w, y_g.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        try y_g.expectGuardIntact();
        const got = y_g.tensor.hostSlice(u16).?;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f32 = 0.0;
                for (0..K) |k| {
                    acc += qs.bf16ToF32(x_sl[m * K + k]) * qs.bf16ToF32(w_sl[n * K + k]);
                }
                const want = qs.f32ToBf16(acc);
                if (got[m * N + n] != want) {
                    std.debug.print("qs_bf16_gemm_nt_bm8 [{d},{d}] got=0x{x:0>4} ({d}) want=0x{x:0>4} ({d})\n", .{ m, n, got[m * N + n], qs.bf16ToF32(got[m * N + n]), want, qs.bf16ToF32(want) });
                    return error.TestExpectedEqual;
                }
            }
        }
    }

    // 2) qs_bf16_gemv_n1: bf16GemmNn with N=1 in fast_lossless:
    //    - K=307 (scalar `k += 256u` multi-pass + all 8 simdgroups including slot 7)
    //    - K=2112 (K%8==0, 16B-aligned `vec8` `k += 2048u` multi-pass + all 8 simdgroups)
    inline for (.{ @as(usize, 307), @as(usize, 2112) }) |K| {
        const M: usize = 7;
        const N: usize = 1;
        var arena = try ctx.createArena(1024 * 1024);
        defer arena.deinit();

        const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w = try arena.allocTensor(&.{ K, N }, .bfloat16);
        const x_sl = x.hostSlice(u16).?;
        const w_sl = w.hostSlice(u16).?;
        for (0..M) |m| {
            for (0..K) |k| {
                const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((m * 17 + k * 9 + 2) % 15)) - 7)) * 0.25;
                x_sl[m * K + k] = qs.f32ToBf16(v);
            }
        }
        for (0..K) |k| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((k * 13 + 5) % 13)) - 6)) * 0.25;
            w_sl[k] = qs.f32ToBf16(v);
        }

        var y_g = try GuardedOutTensor.init(&ctx, &.{ M, N }, .bfloat16);
        defer y_g.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x, w, y_g.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        try y_g.expectGuardIntact();
        const got = y_g.tensor.hostSlice(u16).?;
        for (0..M) |m| {
            var acc: f32 = 0.0;
            for (0..K) |k| {
                acc += qs.bf16ToF32(x_sl[m * K + k]) * qs.bf16ToF32(w_sl[k]);
            }
            const want = qs.f32ToBf16(acc);
            if (got[m] != want) {
                std.debug.print("qs_bf16_gemv_n1 K={d} [{d}] got=0x{x:0>4} ({d}) want=0x{x:0>4} ({d})\n", .{ K, m, got[m], qs.bf16ToF32(got[m]), want, qs.bf16ToF32(want) });
                return error.TestExpectedEqual;
            }
        }
    }

    // 3) qs_bf16_gemm_nn_tiled: portable non-NAX simdgroup_matrix path with M=37, N=39, K=72
    //    (crosses 2 BM=32 and 2 BN=32 tiles with partial edge tiles and multiple BK tiles).
    {
        const M: usize = 37;
        const N: usize = 39;
        const K: usize = 72;
        var arena = try ctx.createArena(1024 * 1024);
        defer arena.deinit();

        const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w = try arena.allocTensor(&.{ K, N }, .bfloat16);
        const x_sl = x.hostSlice(u16).?;
        const w_sl = w.hostSlice(u16).?;
        for (0..M) |m| {
            for (0..K) |k| {
                const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((m * 19 + k * 7 + 1) % 15)) - 7)) * 0.25;
                x_sl[m * K + k] = qs.f32ToBf16(v);
            }
        }
        for (0..K) |k| {
            for (0..N) |n| {
                const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((k * 11 + n * 5 + 3) % 13)) - 6)) * 0.25;
                w_sl[k * N + n] = qs.f32ToBf16(v);
            }
        }

        var y_g = try GuardedOutTensor.init(&ctx, &.{ M, N }, .bfloat16);
        defer y_g.deinit();

        // Force portable non-NAX dispatch even on NAX-capable Apple Silicon.
        var non_nax_dev = ctx.dev;
        non_nax_dev.info.matrix_accel = .none;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNn(non_nax_dev, &ctx.pipelines, &enc, x, w, y_g.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        try y_g.expectGuardIntact();
        const got = y_g.tensor.hostSlice(u16).?;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f32 = 0.0;
                for (0..K) |k| {
                    acc += qs.bf16ToF32(x_sl[m * K + k]) * qs.bf16ToF32(w_sl[k * N + n]);
                }
                const want = qs.f32ToBf16(acc);
                if (got[m * N + n] != want) {
                    std.debug.print("qs_bf16_gemm_nn_tiled [{d},{d}] got=0x{x:0>4} ({d}) want=0x{x:0>4} ({d})\n", .{ m, n, got[m * N + n], qs.bf16ToF32(got[m * N + n]), want, qs.bf16ToF32(want) });
                    return error.TestExpectedEqual;
                }
            }
        }
    }
}

test "gpu: #773 qs_bf16_mlx_gemv_nt_m1_bf16 split-K fallback bit-exact vs row-by-row bf16GemvMlx" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| {
        if (err == error.NoGpuAvailable) return error.SkipZigTest;
        return err;
    };
    defer ctx.deinit();

    const prev_order = try qs.types.getMathOrder();
    qs.types.setMathOrder(.mlx);
    defer qs.types.setMathOrder(prev_order);

    // M=65, N=65, K=133: M>64 & N>64 (not thin NAX), K>2*max(M,N) (split-K needed),
    // so zero-scratch `ops.bf16GemmNt` under MathOrder.mlx dispatches `qs_bf16_mlx_gemv_nt_m1_bf16`
    // even on NAX GPUs, exercising both n_iter=1 (128), leftover=5, and out_row>=N tail (65%4=1).
    const M: u32 = 65;
    const N: u32 = 65;
    const K: u32 = 133;
    try std.testing.expect(qs.mlx_nax_gemm.splitKScratchElemsFor(M, N, K, true) > 0);

    var arena = qs.Arena.init(ctx.dev, 8 * 1024 * 1024) catch return error.SkipZigTest;
    defer arena.deinit();

    var x = try arena.allocTensor(&.{ M, K }, .bfloat16);
    var w = try arena.allocTensor(&.{ N, K }, .bfloat16);
    var y_g = try GuardedOutTensor.init(&ctx, &.{ M, N }, .bfloat16);
    defer y_g.deinit();
    var y_ref = try arena.allocTensor(&.{ M, N }, .bfloat16);

    var rng: u64 = 0x7730_0001;
    for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    @memset(y_g.tensor.hostSlice(u16).?, 0x2222);
    @memset(y_ref.hostSlice(u16).?, 0x3333);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x, w, y_g.tensor);
    try qs.ops.bf16GemvMlx(ctx.dev, &ctx.pipelines, &enc, w, x, y_ref, M, K, N, K, @as(i64, K), 0, @as(i64, N), false);
    enc.end();
    _ = try cb.commitAndWait();

    // 0-ULP bit-exact against row-by-row `bf16GemvMlx` (which matches Stock MLX 0.33.0 bit-for-bit).
    try std.testing.expectEqualSlices(u16, y_ref.hostSlice(u16).?, y_g.tensor.hostSlice(u16).?);
    try y_g.expectGuardIntact();

    // Also sanity-check against host f64 matmul so both GPU paths cannot share a zero/constant bug.
    const xs = x.hostSlice(u16).?;
    const ws = w.hostSlice(u16).?;
    const ys = y_g.tensor.hostSlice(u16).?;
    for (0..M) |m| {
        for (0..N) |n| {
            var acc: f64 = 0.0;
            for (0..K) |k| {
                acc += @as(f64, qs.bf16ToF32(xs[m * K + k])) * @as(f64, qs.bf16ToF32(ws[n * K + k]));
            }
            const got = qs.bf16ToF32(ys[m * N + n]);
            const exp: f32 = @floatCast(acc);
            try std.testing.expect(@abs(got - exp) <= @max(@as(f32, 0.0625), 0.02 * @abs(exp)));
        }
    }
}
