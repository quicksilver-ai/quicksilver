//! Dense and quantized GEMM/GEMV parity and determinism (bf16GemmNt/Nn, Q4-G64, Q2-G64, qs_ops_matmul).
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_operands");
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
    //    small_n_bm8, non-multiple of 8 exercises BN=8 tail), K=40 (K%8==0).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x7710_0001 });
        defer case.deinit();

        const d = try case.dims(.{ .M = 11, .N = 1035, .K = 40 });
        const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.bf16_gemm_nt_contract, .x, .fast_bm8),
        });
        const w = try case.input("w", .bfloat16, &.{ d.N, d.K }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.bf16_gemm_nt_contract, .w, .fast_bm8),
        });
        const y = try case.output("y", .bfloat16, &.{ d.M, d.N }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .fast_bm8),
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, y.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);
        const x_sl = try x.logical(u16);
        const w_sl = try w.logical(u16);
        const want = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(want);
        for (0..M) |m| {
            for (0..N) |n| {
                // Exact `qs_bf16_gemm_nt_bm8` reduction tree: 8 lanes striding K by 64 (8 elems/step),
                // `dp = fma(x1, w1, x0 * w0)`, `acc += (dp.x + dp.y) + (dp.z + dp.w)`, then 8-lane XOR butterfly.
                var lanes: [8]f32 = @splat(0.0);
                for (0..8) |lk| {
                    var acc: f32 = 0.0;
                    var k: usize = lk * 8;
                    while (k < K) : (k += 64) {
                        var dp: [4]f32 = undefined;
                        for (0..4) |j| {
                            const x0 = qs.bf16ToF32(x_sl[m * K + k + j]);
                            const w0 = qs.bf16ToF32(w_sl[n * K + k + j]);
                            const x1 = qs.bf16ToF32(x_sl[m * K + k + 4 + j]);
                            const w1 = qs.bf16ToF32(w_sl[n * K + k + 4 + j]);
                            dp[j] = @mulAdd(f32, x1, w1, x0 * w0);
                        }
                        acc += (dp[0] + dp[1]) + (dp[2] + dp[3]);
                    }
                    lanes[lk] = acc;
                }
                var b4: [8]f32 = undefined;
                for (0..8) |l| b4[l] = lanes[l] + lanes[l ^ 4];
                var b2: [8]f32 = undefined;
                for (0..8) |l| b2[l] = b4[l] + b4[l ^ 2];
                want[m * N + n] = qs.f32ToBf16(b2[0] + b2[1]);
            }
        }
        try y.expectEqual(u16, want);
        try case.finish();
    }

    // 2) qs_bf16_gemv_n1: bf16GemmNn with N=1 in fast_lossless (seeded non-uniform weights):
    //    - K=307 (scalar `k += 256u` multi-pass + all 8 simdgroups)
    //    - K=2112 (K%8==0, 16B-aligned `vec8` `k += 2048u` multi-pass + all 8 simdgroups)
    inline for (.{ .{ @as(i32, 307), @as(u64, 0x7710_0002) }, .{ @as(i32, 2112), @as(u64, 0x7710_0003) } }) |spec| {
        const K_i32 = spec[0];
        const seed = spec[1];
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = seed });
        defer case.deinit();

        const d = try case.dimsAllow(.{ .M = 7, .N = 1, .K = K_i32 }, .{ .one = &.{.N} });
        const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.bf16_gemm_nn_contract, .x, .fast_n1),
        });
        const w = try case.input("w", .bfloat16, &.{ d.K, d.N }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.bf16_gemm_nn_contract, .w, .fast_n1),
        });
        const y = try case.output("y", .bfloat16, &.{ d.M, d.N }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.bf16_gemm_nn_contract, .y, .fast_n1),
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, y.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        const M: usize = @intCast(d.M);
        const K: usize = @intCast(d.K);
        const x_sl = try x.logical(u16);
        const w_sl = try w.logical(u16);
        const want = try std.testing.allocator.alloc(u16, M);
        defer std.testing.allocator.free(want);
        const vec8 = (K & 7) == 0;
        for (0..M) |m| {
            // `qs_bf16_gemv_n1` 8-simdgroup x 32-lane reduction; the kernel uses `simd_sum`
            // (implementation-defined lane order) while the host sums each simdgroup left to right
            // (bf16 rounding absorbs any f32 lane-order difference for these seeds).
            var sg_sums: [8]f32 = @splat(0.0);
            for (0..8) |sgi| {
                var l_acc: [32]f32 = @splat(0.0);
                for (0..32) |lane| {
                    const tid = sgi * 32 + lane;
                    var acc: f32 = 0.0;
                    if (vec8) {
                        var k: usize = tid * 8;
                        while (k < K) : (k += 2048) {
                            var dp: [4]f32 = undefined;
                            for (0..4) |j| {
                                const x0 = qs.bf16ToF32(x_sl[m * K + k + j]);
                                const w0 = qs.bf16ToF32(w_sl[k + j]);
                                const x1 = qs.bf16ToF32(x_sl[m * K + k + 4 + j]);
                                const w1 = qs.bf16ToF32(w_sl[k + 4 + j]);
                                dp[j] = @mulAdd(f32, x1, w1, x0 * w0);
                            }
                            acc += (dp[0] + dp[1]) + (dp[2] + dp[3]);
                        }
                    } else {
                        var k: usize = tid;
                        while (k < K) : (k += 256) {
                            acc = @mulAdd(f32, qs.bf16ToF32(x_sl[m * K + k]), qs.bf16ToF32(w_sl[k]), acc);
                        }
                    }
                    l_acc[lane] = acc;
                }
                var sg: f32 = 0.0;
                for (l_acc) |v| sg += v;
                sg_sums[sgi] = sg;
            }
            var total: f32 = 0.0;
            for (sg_sums) |v| total += v;
            want[m] = qs.f32ToBf16(total);
        }
        try y.expectEqual(u16, want);
        try case.finish();
    }

    // 3) qs_bf16_gemm_nn_tiled: portable non-NAX simdgroup_matrix path with M=37, N=39, K=72
    //    (crosses 2 BM=32 and 2 BN=32 tiles with partial edge tiles and multiple BK tiles).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x7710_0004 });
        defer case.deinit();

        const d = try case.dims(.{ .M = 37, .N = 39, .K = 72 });
        const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.bf16_gemm_nn_contract, .x, .fast_tiled),
        });
        const w = try case.input("w", .bfloat16, &.{ d.K, d.N }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.bf16_gemm_nn_contract, .w, .fast_tiled),
        });
        const y = try case.output("y", .bfloat16, &.{ d.M, d.N }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.bf16_gemm_nn_contract, .y, .fast_tiled),
        });

        // Force portable non-NAX dispatch even on NAX-capable Apple Silicon.
        var non_nax_dev = ctx.dev;
        non_nax_dev.info.matrix_accel = .none;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNn(non_nax_dev, &ctx.pipelines, &enc, x.tensor, w.tensor, y.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);
        const x_sl = try x.logical(u16);
        const w_sl = try w.logical(u16);
        const want = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(want);
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..K) |k| {
                    acc += @as(f64, qs.bf16ToF32(x_sl[m * K + k])) * @as(f64, qs.bf16ToF32(w_sl[k * N + n]));
                }
                want[m * N + n] = qs.f32ToBf16(@floatCast(acc));
            }
        }
        try y.expectEqual(u16, want);
        try case.finish();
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

test "gpu: op_contract GEMM/QMM strided inputs return InvalidShape without GPU writes and contiguous controls stay bit-exact" {
    defer qs.types.setMathOrder(null);
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const sentinel: u16 = 0xDEAD;

    // 1. bf16GemmNt: strided x (strides = {128, 1} for M=2 and {128, 2} for M=1) on fast_lossless and mlx routes.
    {
        const M: i32 = 2;
        const N: i32 = 8;
        const K: i32 = 64;
        const x_backing = try arena.allocTensor(&.{ M, 128 }, .bfloat16);
        const x_contig = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w_nk = try arena.allocTensor(&.{ N, K }, .bfloat16);
        const y_bad = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y_ok = try arena.allocTensor(&.{ M, N }, .bfloat16);

        var rng: u64 = 0x1020_3040_5060_7080;
        const xb_h = x_backing.hostSlice(u16).?;
        for (xb_h) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        const xc_h = x_contig.hostSlice(u16).?;
        for (0..@intCast(M)) |m| {
            for (0..@intCast(K)) |k| {
                xc_h[m * @as(usize, @intCast(K)) + k] = xb_h[m * 128 + k];
            }
        }
        const w_h = w_nk.hostSlice(u16).?;
        for (w_h) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));

        var x_strided = x_backing;
        x_strided.shape[0] = M;
        x_strided.shape[1] = K;
        x_strided.strides[0] = 128;
        x_strided.strides[1] = 1;

        for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
            qs.types.setMathOrder(ord);
            @memset(y_bad.hostSlice(u16).?, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_strided, w_nk, y_bad),
            );
            enc.end();
            _ = try cb.commitAndWait();
            for (y_bad.hostSlice(u16).?) |v| try std.testing.expectEqual(sentinel, v);

            // Contiguous control executes cleanly and matches CPU reference.
            @memset(y_ok.hostSlice(u16).?, 0);
            var cb_ok = try ctx.beginCommandBuffer(true);
            var enc_ok = try cb_ok.beginCompute();
            try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc_ok, x_contig, w_nk, y_ok);
            enc_ok.end();
            _ = try cb_ok.commitAndWait();
            const y_h = y_ok.hostSlice(u16).?;
            for (0..@intCast(M)) |m| {
                for (0..@intCast(N)) |n| {
                    var acc: f32 = 0.0;
                    for (0..@intCast(K)) |k| {
                        acc += qs.bf16ToF32(xc_h[m * @as(usize, @intCast(K)) + k]) *
                            qs.bf16ToF32(w_h[n * @as(usize, @intCast(K)) + k]);
                    }
                    const got = qs.bf16ToF32(y_h[m * @as(usize, @intCast(N)) + n]);
                    try std.testing.expect(@abs(got - acc) <= 0.05 * @max(1.0, @abs(acc)));
                }
            }
        }

        // M=1, N=1 under .mlx routes to bf16DotProductMlx; strided x [1, 64] strides {128, 2} must be refused.
        {
            qs.types.setMathOrder(.mlx);
            const w_1k = try arena.allocTensor(&.{ 1, K }, .bfloat16);
            @memcpy(w_1k.hostSlice(u16).?, w_h[0..@intCast(K)]);
            const y_11 = try arena.allocTensor(&.{ 1, 1 }, .bfloat16);
            @memset(y_11.hostSlice(u16).?, sentinel);

            var x_m1_strided = x_backing;
            x_m1_strided.shape[0] = 1;
            x_m1_strided.shape[1] = K;
            x_m1_strided.strides[0] = 128;
            x_m1_strided.strides[1] = 2;

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_m1_strided, w_1k, y_11),
            );
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.bf16DotProductMlx(ctx.dev, &ctx.pipelines, &enc, x_m1_strided, w_1k, y_11, @intCast(K)),
            );
            enc.end();
            _ = try cb.commitAndWait();
            try std.testing.expectEqual(sentinel, y_11.hostSlice(u16).?[0]);

            // M=1 fast_lossless qs_bf16_gemm_nt route with strided x [1, 64] strides {128, 2}.
            qs.types.setMathOrder(.fast_lossless);
            var cb_f = try ctx.beginCommandBuffer(true);
            var enc_f = try cb_f.beginCompute();
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc_f, x_m1_strided, w_nk, y_bad),
            );
            enc_f.end();
            _ = try cb_f.commitAndWait();
        }
    }

    // 2. bf16GemmNn: strided x (strides = {128, 1}) refused under fast_lossless and mlx; contiguous control matches CPU.
    {
        const M: i32 = 2;
        const N: i32 = 8;
        const K: i32 = 64;
        const x_backing = try arena.allocTensor(&.{ M, 128 }, .bfloat16);
        const x_contig = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w_kn = try arena.allocTensor(&.{ K, N }, .bfloat16);
        const y_bad = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y_ok = try arena.allocTensor(&.{ M, N }, .bfloat16);

        var rng: u64 = 0x2030_4050_6070_8090;
        const xb_h = x_backing.hostSlice(u16).?;
        for (xb_h) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        const xc_h = x_contig.hostSlice(u16).?;
        for (0..@intCast(M)) |m| {
            for (0..@intCast(K)) |k| {
                xc_h[m * @as(usize, @intCast(K)) + k] = xb_h[m * 128 + k];
            }
        }
        const w_h = w_kn.hostSlice(u16).?;
        for (w_h) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));

        var x_strided = x_backing;
        x_strided.shape[0] = M;
        x_strided.shape[1] = K;
        x_strided.strides[0] = 128;
        x_strided.strides[1] = 1;

        for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
            qs.types.setMathOrder(ord);
            @memset(y_bad.hostSlice(u16).?, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x_strided, w_kn, y_bad),
            );
            enc.end();
            _ = try cb.commitAndWait();
            for (y_bad.hostSlice(u16).?) |v| try std.testing.expectEqual(sentinel, v);

            @memset(y_ok.hostSlice(u16).?, 0);
            var cb_ok = try ctx.beginCommandBuffer(true);
            var enc_ok = try cb_ok.beginCompute();
            try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc_ok, x_contig, w_kn, y_ok);
            enc_ok.end();
            _ = try cb_ok.commitAndWait();
            const y_h = y_ok.hostSlice(u16).?;
            for (0..@intCast(M)) |m| {
                for (0..@intCast(N)) |n| {
                    var acc: f32 = 0.0;
                    for (0..@intCast(K)) |k| {
                        acc += qs.bf16ToF32(xc_h[m * @as(usize, @intCast(K)) + k]) *
                            qs.bf16ToF32(w_h[k * @as(usize, @intCast(N)) + n]);
                    }
                    const got = qs.bf16ToF32(y_h[m * @as(usize, @intCast(N)) + n]);
                    try std.testing.expect(@abs(got - acc) <= 0.05 * @max(1.0, @abs(acc)));
                }
            }
        }
    }

    // 3. q4G64GemmWithScratch & q2G64GemmWithScratch: strided x refused on fast_lossless base/bm4 AND mlx routes.
    {
        const M: i32 = 2;
        const N: i32 = 8;
        const K: i32 = 64;
        const x_backing = try arena.allocTensor(&.{ M, 128 }, .bfloat16);
        const x_contig = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w_q4 = try arena.allocTensor(&.{ N, K / 8 }, .uint32);
        const w_q2 = try arena.allocTensor(&.{ N, K / 16 }, .uint32);
        const scales = try arena.allocTensor(&.{ N, K / 64 }, .bfloat16);
        const biases = try arena.allocTensor(&.{ N, K / 64 }, .bfloat16);
        const y_bad = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y_ok = try arena.allocTensor(&.{ M, N }, .bfloat16);

        var rng: u64 = 0x3040_5060_7080_90a0;
        const xb_h = x_backing.hostSlice(u16).?;
        for (xb_h) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        const xc_h = x_contig.hostSlice(u16).?;
        for (0..@intCast(M)) |m| {
            for (0..@intCast(K)) |k| {
                xc_h[m * @as(usize, @intCast(K)) + k] = xb_h[m * 128 + k];
            }
        }
        for (w_q4.hostSlice(u32).?) |*v| v.* = lcgNext(&rng);
        for (w_q2.hostSlice(u32).?) |*v| v.* = lcgNext(&rng);
        for (scales.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(0.25);
        for (biases.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(-0.5);

        var x_strided = x_backing;
        x_strided.shape[0] = M;
        x_strided.shape[1] = K;
        x_strided.strides[0] = 128;
        x_strided.strides[1] = 1;

        var x_m1_strided = x_backing;
        x_m1_strided.shape[0] = 1;
        x_m1_strided.shape[1] = K;
        x_m1_strided.strides[0] = 128;
        x_m1_strided.strides[1] = 2;

        for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
            qs.types.setMathOrder(ord);
            @memset(y_bad.hostSlice(u16).?, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc, x_strided, w_q4, scales, biases, y_bad, null),
            );
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc, x_m1_strided, w_q4, scales, biases, y_bad, null),
            );
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.q2G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc, x_strided, w_q2, scales, biases, y_bad, null),
            );
            enc.end();
            _ = try cb.commitAndWait();
            for (y_bad.hostSlice(u16).?) |v| try std.testing.expectEqual(sentinel, v);

            // Contiguous Q4 and Q2 controls succeed cleanly.
            @memset(y_ok.hostSlice(u16).?, sentinel);
            var cb_ok = try ctx.beginCommandBuffer(true);
            var enc_ok = try cb_ok.beginCompute();
            try qs.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc_ok, x_contig, w_q4, scales, biases, y_ok, null);
            enc_ok.end();
            _ = try cb_ok.commitAndWait();
            const q4_h = y_ok.hostSlice(u16).?;
            for (0..@intCast(M)) |m| {
                for (0..@intCast(N)) |n| {
                    const s = qs.bf16ToF32(scales.hostSlice(u16).?[n]);
                    const b = qs.bf16ToF32(biases.hostSlice(u16).?[n]);
                    var acc: f32 = 0.0;
                    for (0..@intCast(K)) |k| {
                        const word = w_q4.hostSlice(u32).?[n * 8 + (k / 8)];
                        const q: f32 = @floatFromInt((word >> @intCast((k % 8) * 4)) & 0xF);
                        const wv = q * s + b;
                        acc += qs.bf16ToF32(xc_h[m * @as(usize, @intCast(K)) + k]) * wv;
                    }
                    const got = qs.bf16ToF32(q4_h[m * @as(usize, @intCast(N)) + n]);
                    try std.testing.expect(@abs(got - acc) <= 0.1 * @max(1.0, @abs(acc)));
                }
            }

            @memset(y_ok.hostSlice(u16).?, sentinel);
            var cb_q2 = try ctx.beginCommandBuffer(true);
            var enc_q2 = try cb_q2.beginCompute();
            try qs.ops.q2G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc_q2, x_contig, w_q2, scales, biases, y_ok, null);
            enc_q2.end();
            _ = try cb_q2.commitAndWait();
            const q2_h = y_ok.hostSlice(u16).?;
            for (0..@intCast(M)) |m| {
                for (0..@intCast(N)) |n| {
                    const s = qs.bf16ToF32(scales.hostSlice(u16).?[n]);
                    const b = qs.bf16ToF32(biases.hostSlice(u16).?[n]);
                    var acc: f32 = 0.0;
                    for (0..@intCast(K)) |k| {
                        const word = w_q2.hostSlice(u32).?[n * 4 + (k / 16)];
                        const q: f32 = @floatFromInt((word >> @intCast((k % 16) * 2)) & 0x3);
                        const wv = q * s + b;
                        acc += qs.bf16ToF32(xc_h[m * @as(usize, @intCast(K)) + k]) * wv;
                    }
                    const got = qs.bf16ToF32(q2_h[m * @as(usize, @intCast(N)) + n]);
                    try std.testing.expect(@abs(got - acc) <= 0.1 * @max(1.0, @abs(acc)));
                }
            }
        }
    }

    // 4. bf16GemvMlx & bf16GemvWideBatchedMlx: raw-stride OOB batch_stride / ld refused without GPU writes.
    {
        qs.types.setMathOrder(.mlx);
        const a_small = try arena.allocTensor(&.{ 2, 64 }, .bfloat16);
        const b_small = try arena.allocTensor(&.{ 8, 64 }, .bfloat16);
        const y_bad = try arena.allocTensor(&.{ 2, 8 }, .bfloat16);
        @memset(y_bad.hostSlice(u16).?, sentinel);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        // batch=2 with a_batch_stride=1024 far exceeds a_small's 128-element span.
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ops.bf16GemvWideBatchedMlx(ctx.dev, &ctx.pipelines, &enc, a_small, b_small, y_bad, 2, 2, 8, 64, 64, 64, 1024, 0, 16),
        );
        // mat_ld=256 with out_vec_size=8 exceeds b_small's 512-element span.
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ops.bf16GemvMlx(ctx.dev, &ctx.pipelines, &enc, b_small, a_small, y_bad, 1, 64, 8, 256, 0, 0, 0, false),
        );
        enc.end();
        _ = try cb.commitAndWait();
        for (y_bad.hostSlice(u16).?) |v| try std.testing.expectEqual(sentinel, v);
    }

    // 5. ext.llm.quantLinear: strided x refused across bf16_nt, bf16_nn, and q4_g64_affine.
    {
        qs.types.setMathOrder(.fast_lossless);
        const M: i32 = 2;
        const N: i32 = 8;
        const K: i32 = 64;
        const x_backing = try arena.allocTensor(&.{ M, 128 }, .bfloat16);
        var x_strided = x_backing;
        x_strided.shape[0] = M;
        x_strided.shape[1] = K;
        x_strided.strides[0] = 128;
        x_strided.strides[1] = 1;
        const w_nt = try arena.allocTensor(&.{ N, K }, .bfloat16);
        const w_nn = try arena.allocTensor(&.{ K, N }, .bfloat16);
        const w_q4 = try arena.allocTensor(&.{ N, K / 8 }, .uint32);
        const scales = try arena.allocTensor(&.{ N, K / 64 }, .bfloat16);
        const biases = try arena.allocTensor(&.{ N, K / 64 }, .bfloat16);
        const y_bad = try arena.allocTensor(&.{ M, N }, .bfloat16);
        @memset(y_bad.hostSlice(u16).?, sentinel);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ext.llm.quantLinear(ctx.dev, &ctx.pipelines, &enc, x_strided, .{ .format = .bf16_nt, .weight = w_nt }, y_bad),
        );
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ext.llm.quantLinear(ctx.dev, &ctx.pipelines, &enc, x_strided, .{ .format = .bf16_nn, .weight = w_nn }, y_bad),
        );
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ext.llm.quantLinear(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                x_strided,
                .{ .format = .q4_g64_affine, .weight = w_q4, .scales = scales, .biases = biases },
                y_bad,
            ),
        );
        enc.end();
        _ = try cb.commitAndWait();
        for (y_bad.hostSlice(u16).?) |v| try std.testing.expectEqual(sentinel, v);
    }

    // 6. ext.llm.rmsNormResidual & ext.llm.gdnStep live GPU strided-view regression checks + full CPU-ref controls.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_2c01 });
        defer case.deinit();
        const LS = test_operands.LayoutSpec;

        const d = try case.dims(.{ .M = 3, .H = 16 });
        const x = try case.input("x", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .x, .metal) });
        const res = try case.input("res", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .residual, .metal) });
        const w_strided_backing = try case.input("w_strided", .bfloat16, &.{d.H * 2}, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .weight, .metal) });
        var w_strided_t = w_strided_backing.tensor;
        w_strided_t.shape[0] = d.H;
        w_strided_t.strides[0] = 2;
        const w_contig = try case.input("w_contig", .bfloat16, &.{d.H}, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .weight, .metal) });
        const x_out = try case.output("x_out", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .x_out, .metal) });
        const normed = try case.output("normed", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .normed, .metal) });

        var cb_bad = try ctx.beginCommandBuffer(true);
        var enc_bad = try cb_bad.beginCompute();
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc_bad, x.tensor, res.tensor, w_strided_t, x_out.tensor, normed.tensor, 1e-5),
        );
        enc_bad.end();
        _ = try cb_bad.commitAndWait();
        for (x_out.rawBytes()) |b| try std.testing.expectEqual(test_operands.OUTPUT_PAD_BYTE, b);
        for (normed.rawBytes()) |b| try std.testing.expectEqual(test_operands.OUTPUT_PAD_BYTE, b);

        // Contiguous control executes cleanly and matches `qs.llm_ref.rmsNormResidual` on every row & element.
        var cb_ok = try ctx.beginCommandBuffer(true);
        var enc_ok = try cb_ok.beginCompute();
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc_ok, x.tensor, res.tensor, w_contig.tensor, x_out.tensor, normed.tensor, 1e-5);
        enc_ok.end();
        _ = try cb_ok.commitAndWait();

        const M_u: usize = @intCast(d.M);
        const H_u: usize = @intCast(d.H);
        const ref_xout = try std.testing.allocator.alloc(u16, M_u * H_u);
        defer std.testing.allocator.free(ref_xout);
        const ref_normed = try std.testing.allocator.alloc(u16, M_u * H_u);
        defer std.testing.allocator.free(ref_normed);
        try qs.llm_ref.rmsNormResidual(try x.logical(u16), try res.logical(u16), try w_contig.logical(u16), ref_xout, ref_normed, M_u, H_u, 1e-5);
        try x_out.expectEqual(u16, ref_xout);
        try normed.expectBf16Rel(ref_normed, test_operands.BF16_2ULP_REL);
        try case.finish();
    }
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_2c02 });
        defer case.deinit();
        const LS = test_operands.LayoutSpec;

        const d = try case.dims(.{ .B = 2, .H = 3, .DK = 8, .DV = 4 });
        const q = try case.input("q", .bfloat16, &.{ d.B, d.H, d.DK }, .{ .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .q, .metal) });
        const k = try case.input("k", .bfloat16, &.{ d.B, d.H, d.DK }, .{ .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .k, .metal) });
        const v = try case.input("v", .bfloat16, &.{ d.B, d.H, d.DV }, .{ .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .v, .metal) });
        // Padded outer-stride 2D views (`.default_inner_unit` -> strides[0] > d.H) rejected by `gdn_step_contract`.
        const d_strided = try case.input("d_strided", .float32, &.{ d.B, d.H }, .{
            .layout = .default_inner_unit,
        });
        const b_strided = try case.input("b_strided", .float32, &.{ d.B, d.H }, .{
            .layout = .default_inner_unit,
        });
        var srng = test_operands.Rng.init(0x5d9a_2c03);
        var d_vals: [6]f32 = undefined;
        var b_vals: [6]f32 = undefined;
        for (&d_vals, &b_vals) |*dv, *bv| {
            dv.* = 0.30 + (srng.nextUnitF32() + 1.0) * 0.325;
            bv.* = 0.15 + (srng.nextUnitF32() + 1.0) * 0.35;
        }
        const d_contig = try case.input("d_contig", .float32, &.{ d.B, d.H }, .{
            .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .decay, .metal),
            .set = .{ .literal_f32 = &d_vals },
        });
        const b_contig = try case.input("b_contig", .float32, &.{ d.B, d.H }, .{
            .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .beta, .metal),
            .set = .{ .literal_f32 = &b_vals },
        });
        const state = try case.inout("state", .float32, &.{ d.B, d.H, d.DV, d.DK }, .{ .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .state, .metal) });
        const state_before = try std.testing.allocator.dupe(f32, try state.logical(f32));
        defer std.testing.allocator.free(state_before);
        const out = try case.output("out", .bfloat16, &.{ d.B, d.H, d.DV }, .{ .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .out, .metal) });

        var cb_bad = try ctx.beginCommandBuffer(true);
        var enc_bad = try cb_bad.beginCompute();
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ext.llm.gdnStep(ctx.dev, &ctx.pipelines, &enc_bad, q.tensor, k.tensor, v.tensor, d_strided.tensor, b_contig.tensor, state.tensor, out.tensor),
        );
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ext.llm.gdnStep(ctx.dev, &ctx.pipelines, &enc_bad, q.tensor, k.tensor, v.tensor, d_contig.tensor, b_strided.tensor, state.tensor, out.tensor),
        );
        enc_bad.end();
        _ = try cb_bad.commitAndWait();
        try std.testing.expectEqualSlices(f32, state_before, try state.logical(f32));
        for (out.rawBytes()) |b| try std.testing.expectEqual(test_operands.OUTPUT_PAD_BYTE, b);

        // Contiguous control executes cleanly and matches `qs.llm_ref.gdnStep` on every element of `out` and `state`.
        var cb_ok = try ctx.beginCommandBuffer(true);
        var enc_ok = try cb_ok.beginCompute();
        try qs.ext.llm.gdnStep(ctx.dev, &ctx.pipelines, &enc_ok, q.tensor, k.tensor, v.tensor, d_contig.tensor, b_contig.tensor, state.tensor, out.tensor);
        enc_ok.end();
        _ = try cb_ok.commitAndWait();

        const B_u: usize = @intCast(d.B);
        const H_u: usize = @intCast(d.H);
        const DK_u: usize = @intCast(d.DK);
        const DV_u: usize = @intCast(d.DV);
        const pre_state = try std.testing.allocator.dupe(f32, state_before);
        defer std.testing.allocator.free(pre_state);
        const q_l = try q.logical(u16);
        const k_l = try k.logical(u16);
        const v_l = try v.logical(u16);
        const d_l = try d_contig.logical(f32);
        const b_l = try b_contig.logical(f32);
        const ref_out = try std.testing.allocator.alloc(u16, B_u * H_u * DV_u);
        defer std.testing.allocator.free(ref_out);
        try qs.llm_ref.gdnStep(q_l, k_l, v_l, d_l, b_l, state_before, ref_out, B_u, H_u, DK_u, DV_u);
        const gdn_err = try std.testing.allocator.alloc(f64, B_u * H_u * DV_u * DK_u);
        defer std.testing.allocator.free(gdn_err);
        @memset(gdn_err, 0.0);
        const out_floors = try std.testing.allocator.alloc(f32, B_u * H_u * DV_u);
        defer std.testing.allocator.free(out_floors);
        const state_floors = try std.testing.allocator.alloc(f32, B_u * H_u * DV_u * DK_u);
        defer std.testing.allocator.free(state_floors);
        test_operands.gdnStepFloors(q_l, k_l, v_l, d_l, b_l, pre_state, gdn_err, out_floors, state_floors, B_u, H_u, DK_u, DV_u);
        try out.expectBf16Floors(ref_out, out_floors, test_operands.BF16_1ULP_REL);
        try state.expectF32Floors(state_before, state_floors, 0.0);
        try case.finish();
    }
}

fn elemSlice5ExpectShape(arr: qs.mlx.mlx_array, expected: []const c_int) !void {
    const m = qs.mlx;
    try std.testing.expectEqual(expected.len, m.mlx_array_ndim(arr));
    var expected_size: usize = 1;
    for (expected, 0..) |d, i| {
        try std.testing.expectEqual(d, m.mlx_array_dim(arr, @intCast(i)));
        expected_size *= @intCast(d);
    }
    try std.testing.expectEqual(expected_size, m.mlx_array_size(arr));
}

fn elemSlice5ExpectF32Bits(expected: f32, actual: f32) !void {
    if (std.math.isNan(expected)) {
        try std.testing.expect(std.math.isNan(actual));
    } else {
        try std.testing.expectEqual(@as(u32, @bitCast(expected)), @as(u32, @bitCast(actual)));
    }
}

fn elemSlice5RintNonNeg(v: f32) u32 {
    const fl = @floor(v);
    const frac = v - fl;
    const fi: u32 = @intFromFloat(fl);
    if (frac > 0.5) return fi + 1;
    if (frac < 0.5) return fi;
    return if ((fi & 1) != 0) fi + 1 else fi;
}

fn elemSlice5PackE4(x: f32) u8 {
    const bits: u32 = @bitCast(x);
    const magnitude: u32 = bits & 0x7fff_ffff;
    const sign: u8 = @intCast((bits >> 24) & 128);
    if (magnitude > 0x7f80_0000) return sign | 127;
    if (magnitude >= 0x43e0_0000) return sign | 126;
    if (magnitude < 0x3c80_0000) return sign | @as(u8, @intCast(elemSlice5RintNonNeg(@abs(x) * 512.0)));
    const rounded: u32 = (magnitude + 0x7ffff + ((magnitude >> 20) & 1)) >> 20;
    return sign | @as(u8, @intCast(rounded - 960));
}

fn elemSlice5UnpackE4(byte: u8) f32 {
    const sign: u32 = @as(u32, byte & 128) << 24;
    const mag: u32 = byte & 127;
    if (mag == 127) return @bitCast(sign | 0x7fc0_0000);
    const bits: u32 = if (mag < 8)
        @bitCast(@as(f32, @floatFromInt(mag)) / 512.0)
    else
        (mag + 960) << 20;
    return @bitCast(sign | bits);
}

const ELEM_SLICE5_FP4_LEVELS = [_]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };

fn elemSlice5Round4(x: f32) f32 {
    const a = @abs(x);
    for (0..7) |i| {
        const mid = (ELEM_SLICE5_FP4_LEVELS[i] + ELEM_SLICE5_FP4_LEVELS[i + 1]) * 0.5;
        if (a < mid or (a == mid and (i & 1) == 0)) return std.math.copysign(ELEM_SLICE5_FP4_LEVELS[i], x);
    }
    return std.math.copysign(@as(f32, 6.0), x);
}

fn elemSlice5QqGroupsRef(
    dst: []f32,
    float_in: ?[]const f32,
    packed_in: ?[]const u32,
    scales_in: ?[]const u8,
    global_scale: ?f32,
    size: usize,
    bits: u5,
    dt: qs.DType,
) void {
    const n_groups = dst.len / size;
    const enc: f32 = if (global_scale) |g| 2688.0 / g else 1.0;
    const nv = (size == 16);
    const has_scales = (scales_in != null);
    const elems_per_word: usize = @as(usize, 32) / @as(usize, bits);
    const mask: u32 = (@as(u32, 1) << bits) - 1;
    const dt_tag: u8 = @intFromEnum(dt);

    for (0..n_groups) |gid| {
        const base = gid * size;
        var scale: f32 = 0.0;
        if (has_scales) {
            const sc = scales_in.?[gid];
            scale = if (nv)
                elemSlice5UnpackE4(sc)
            else if (sc == 255)
                std.math.nan(f32)
            else
                std.math.exp2(@as(f32, @floatFromInt(sc)) - 127.0);
        } else {
            var mx: f32 = 0.0;
            for (0..size) |i| {
                const av = @abs(float_in.?[base + i]);
                if (av > mx) mx = av;
            }
            const raw: f32 = (mx / (if (bits == 4) @as(f32, 6.0) else @as(f32, 448.0))) * enc;
            scale = if (nv)
                elemSlice5UnpackE4(elemSlice5PackE4(raw))
            else
                std.math.exp2(std.math.clamp(@ceil(@log2(raw)), @as(f32, -127.0), @as(f32, 127.0)));
        }
        const decoded: f32 = if (has_scales)
            (if (global_scale) |g| scale * (g / 2688.0) else scale)
        else
            scale / enc;

        for (0..size) |i| {
            const pos = base + i;
            const val: f32 = if (has_scales) blk: {
                const shift: u5 = @intCast((pos % elems_per_word) * @as(usize, bits));
                const code: u32 = (packed_in.?[pos / elems_per_word] >> shift) & mask;
                break :blk if (bits == 4)
                    ELEM_SLICE5_FP4_LEVELS[code & 7] * (if ((code & 8) != 0) @as(f32, -1.0) else @as(f32, 1.0))
                else
                    elemSlice5UnpackE4(@intCast(code));
            } else blk: {
                const x: f32 = if (scale == 0.0) 0.0 else float_in.?[pos] * (enc / scale);
                break :blk if (bits == 4) elemSlice5Round4(x) else elemSlice5UnpackE4(elemSlice5PackE4(x));
            };
            const v = decoded * val;
            dst[pos] = if (dt_tag == 9)
                @as(f32, @floatCast(@as(f16, @floatCast(v))))
            else if (dt_tag == 11)
                qs.bf16ToF32(qs.f32ToBf16(v))
            else
                v;
        }
    }
}

test "gpu: #667 qs_elem_matmul qs_matmul_gen bf16/f32/f16 strided batched matmul+addmm 0-ULP" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const B: usize = 2;
    const M: usize = 5;
    const N: usize = 11;
    const K: usize = 19;

    // A stored transposed [B, K, M] then swapaxes(-1, -2) -> [B, M, K] with non-unit a_sk=M.
    // B stored transposed [B, N, K] then swapaxes(-1, -2) -> [B, K, N] with non-unit b_sn=K.
    // Non-dyadic randUniform inputs ensure lane-reduction order (xor 4, 2, 1) and FMA/mul-add rounding are observable.
    var rng: u64 = 0x51a7_cafe_1234_9876;
    var a_f32_raw: [B * K * M]f32 = undefined;
    var b_f32_raw: [B * N * K]f32 = undefined;
    var c_f32: [B * M * N]f32 = undefined;
    for (&a_f32_raw) |*v| v.* = randUniform(&rng, -1.7, 1.7);
    for (&b_f32_raw) |*v| v.* = randUniform(&rng, -1.7, 1.7);
    for (&c_f32) |*v| v.* = randUniform(&rng, -1.7, 1.7);

    const sh_a_raw = [_]c_int{ @intCast(B), @intCast(K), @intCast(M) };
    const sh_b_raw = [_]c_int{ @intCast(B), @intCast(N), @intCast(K) };
    const sh_c = [_]c_int{ @intCast(B), @intCast(M), @intCast(N) };
    const empty_c = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty_c);

    // 1) qs_matmul_gen_f32: mlx_matmul, mlx_addmm with empty c + non-zero beta (has_c=0 guard), and mlx_addmm (has_c=1)
    {
        const a_raw = m.mlx_array_new_data(@ptrCast(&a_f32_raw), &sh_a_raw, 3, .float32);
        defer _ = m.mlx_array_free(a_raw);
        const b_raw = m.mlx_array_new_data(@ptrCast(&b_f32_raw), &sh_b_raw, 3, .float32);
        defer _ = m.mlx_array_free(b_raw);
        const c_arr = m.mlx_array_new_data(@ptrCast(&c_f32), &sh_c, 3, .float32);
        defer _ = m.mlx_array_free(c_arr);

        var a_view = m.mlx_array_new();
        defer _ = m.mlx_array_free(a_view);
        var b_view = m.mlx_array_new();
        defer _ = m.mlx_array_free(b_view);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&a_view, a_raw, -1, -2, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&b_view, b_raw, -1, -2, s));

        var out_mm = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_mm);
        var out_noc = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_noc);
        var out_add = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_add);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&out_mm, a_view, b_view, s));
        // empty c + beta != 0 guards `if (p.has_c != 0u)` against adding `beta * a[o_idx]`.
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_addmm(&out_noc, empty_c, a_view, b_view, 1.37, -1.25, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_addmm(&out_add, c_arr, a_view, b_view, 1.37, -0.63, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_mm));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_noc));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_add));
        try elemSlice5ExpectShape(out_mm, &sh_c);
        try elemSlice5ExpectShape(out_noc, &sh_c);
        try elemSlice5ExpectShape(out_add, &sh_c);

        const mm_ptr = m.mlx_array_data_float32(out_mm).?;
        const noc_ptr = m.mlx_array_data_float32(out_noc).?;
        const add_ptr = m.mlx_array_data_float32(out_add).?;
        for (0..B) |bi| {
            for (0..M) |mi| {
                for (0..N) |ni| {
                    var lanes: [8]f32 = @splat(0.0);
                    for (0..K) |k| {
                        const av = a_f32_raw[(bi * K + k) * M + mi];
                        const bv = b_f32_raw[(bi * N + ni) * K + k];
                        lanes[k & 7] = @mulAdd(f32, av, bv, lanes[k & 7]);
                    }
                    const acc = ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6])) + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7]));
                    const idx = (bi * M + mi) * N + ni;
                    try elemSlice5ExpectF32Bits(acc, mm_ptr[idx]);
                    try elemSlice5ExpectF32Bits(acc * @as(f32, 1.37), noc_ptr[idx]);
                    try elemSlice5ExpectF32Bits(@mulAdd(f32, @as(f32, -0.63), c_f32[idx], acc * @as(f32, 1.37)), add_ptr[idx]);
                }
            }
        }
    }

    // 2) qs_matmul_gen_bf16: mlx_addmm with empty c + alpha != 1 + beta != 0 (has_c=0 guard) AND with c (has_c=1)
    // Both bypass the NAX/MLX fast path (which requires c==null && alpha==1 && beta==0).
    {
        var a_bf16_raw: [B * K * M]u16 = undefined;
        var b_bf16_raw: [B * N * K]u16 = undefined;
        var c_bf16: [B * M * N]u16 = undefined;
        for (a_f32_raw, 0..) |v, i| a_bf16_raw[i] = qs.f32ToBf16(v);
        for (b_f32_raw, 0..) |v, i| b_bf16_raw[i] = qs.f32ToBf16(v);
        for (c_f32, 0..) |v, i| c_bf16[i] = qs.f32ToBf16(v);

        const a_raw = m.mlx_array_new_data(@ptrCast(&a_bf16_raw), &sh_a_raw, 3, .bfloat16);
        defer _ = m.mlx_array_free(a_raw);
        const b_raw = m.mlx_array_new_data(@ptrCast(&b_bf16_raw), &sh_b_raw, 3, .bfloat16);
        defer _ = m.mlx_array_free(b_raw);
        const c_arr = m.mlx_array_new_data(@ptrCast(&c_bf16), &sh_c, 3, .bfloat16);
        defer _ = m.mlx_array_free(c_arr);

        var a_view = m.mlx_array_new();
        defer _ = m.mlx_array_free(a_view);
        var b_view = m.mlx_array_new();
        defer _ = m.mlx_array_free(b_view);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&a_view, a_raw, -1, -2, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&b_view, b_raw, -1, -2, s));

        var out_noc = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_noc);
        var out_add = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_add);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_addmm(&out_noc, empty_c, a_view, b_view, 1.19, -1.25, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_addmm(&out_add, c_arr, a_view, b_view, 0.73, -1.27, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_noc));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_add));
        try elemSlice5ExpectShape(out_noc, &sh_c);
        try elemSlice5ExpectShape(out_add, &sh_c);

        const noc_ptr = m.mlx_array_data_bfloat16(out_noc).?;
        const add_ptr = m.mlx_array_data_bfloat16(out_add).?;
        for (0..B) |bi| {
            for (0..M) |mi| {
                for (0..N) |ni| {
                    var lanes: [8]f32 = @splat(0.0);
                    for (0..K) |k| {
                        const av = qs.bf16ToF32(a_bf16_raw[(bi * K + k) * M + mi]);
                        const bv = qs.bf16ToF32(b_bf16_raw[(bi * N + ni) * K + k]);
                        lanes[k & 7] = @mulAdd(f32, av, bv, lanes[k & 7]);
                    }
                    const acc = ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6])) + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7]));
                    const idx = (bi * M + mi) * N + ni;
                    try std.testing.expectEqual(qs.f32ToBf16(acc * @as(f32, 1.19)), noc_ptr[idx]);
                    const exp_add = @mulAdd(f32, @as(f32, -1.27), qs.bf16ToF32(c_bf16[idx]), acc * @as(f32, 0.73));
                    try std.testing.expectEqual(qs.f32ToBf16(exp_add), add_ptr[idx]);
                }
            }
        }
    }

    // 3) qs_matmul_gen_f16: mlx_matmul, mlx_addmm with empty c + non-zero beta (has_c=0 guard), and mlx_addmm (has_c=1)
    {
        var a_f16_raw: [B * K * M]f16 = undefined;
        var b_f16_raw: [B * N * K]f16 = undefined;
        var c_f16: [B * M * N]f16 = undefined;
        for (a_f32_raw, 0..) |v, i| a_f16_raw[i] = @floatCast(v);
        for (b_f32_raw, 0..) |v, i| b_f16_raw[i] = @floatCast(v);
        for (c_f32, 0..) |v, i| c_f16[i] = @floatCast(v);

        const a_raw = m.mlx_array_new_data(@ptrCast(&a_f16_raw), &sh_a_raw, 3, .float16);
        defer _ = m.mlx_array_free(a_raw);
        const b_raw = m.mlx_array_new_data(@ptrCast(&b_f16_raw), &sh_b_raw, 3, .float16);
        defer _ = m.mlx_array_free(b_raw);
        const c_arr = m.mlx_array_new_data(@ptrCast(&c_f16), &sh_c, 3, .float16);
        defer _ = m.mlx_array_free(c_arr);

        var a_view = m.mlx_array_new();
        defer _ = m.mlx_array_free(a_view);
        var b_view = m.mlx_array_new();
        defer _ = m.mlx_array_free(b_view);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&a_view, a_raw, -1, -2, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&b_view, b_raw, -1, -2, s));

        var out_mm = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_mm);
        var out_noc = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_noc);
        var out_add = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_add);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&out_mm, a_view, b_view, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_addmm(&out_noc, empty_c, a_view, b_view, 0.69, -1.25, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_addmm(&out_add, c_arr, a_view, b_view, 0.69, -1.31, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_mm));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_noc));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_add));
        try elemSlice5ExpectShape(out_mm, &sh_c);
        try elemSlice5ExpectShape(out_noc, &sh_c);
        try elemSlice5ExpectShape(out_add, &sh_c);

        const mm_ptr = m.mlx_array_data_float16(out_mm).?;
        const noc_ptr = m.mlx_array_data_float16(out_noc).?;
        const add_ptr = m.mlx_array_data_float16(out_add).?;
        for (0..B) |bi| {
            for (0..M) |mi| {
                for (0..N) |ni| {
                    var lanes: [8]f32 = @splat(0.0);
                    for (0..K) |k| {
                        const av: f32 = @floatCast(a_f16_raw[(bi * K + k) * M + mi]);
                        const bv: f32 = @floatCast(b_f16_raw[(bi * N + ni) * K + k]);
                        lanes[k & 7] = @mulAdd(f32, av, bv, lanes[k & 7]);
                    }
                    const acc = ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6])) + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7]));
                    const idx = (bi * M + mi) * N + ni;
                    const exp_mm: f16 = @floatCast(acc);
                    const exp_noc: f16 = @floatCast(acc * @as(f32, 0.69));
                    const exp_add: f16 = @floatCast(@mulAdd(f32, @as(f32, -1.31), @as(f32, @floatCast(c_f16[idx])), acc * @as(f32, 0.69)));
                    try std.testing.expectEqual(@as(u16, @bitCast(exp_mm)), @as(u16, @bitCast(mm_ptr[idx])));
                    try std.testing.expectEqual(@as(u16, @bitCast(exp_noc)), @as(u16, @bitCast(noc_ptr[idx])));
                    try std.testing.expectEqual(@as(u16, @bitCast(exp_add)), @as(u16, @bitCast(add_ptr[idx])));
                }
            }
        }
    }
}

test "gpu: #667 qs_elem_matmul qs_interval_mm segmented matmul 0-ULP" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // Case 1: f32 A[5,11], B[11,7], segments[2,2,2] covering prefix, interior, clamped end>K, empty.
    // Non-dyadic randUniform inputs ensure forward K summation order is observable.
    {
        const M: usize = 5;
        const K: usize = 11;
        const N: usize = 7;
        var rng: u64 = 0x2026_beef_0011_2233;
        var a_data: [M * K]f32 = undefined;
        var b_data: [K * N]f32 = undefined;
        for (&a_data) |*v| v.* = randUniform(&rng, -1.7, 1.7);
        for (&b_data) |*v| v.* = randUniform(&rng, -1.7, 1.7);
        const seg_data = [_]u32{ 0, 4, 3, 9, 7, 15, 6, 6 };
        const sh_a = [_]c_int{ M, K };
        const sh_b = [_]c_int{ K, N };
        const sh_seg = [_]c_int{ 2, 2, 2 };
        const sh_out = [_]c_int{ 2, 2, M, N };

        const a_arr = m.mlx_array_new_data(@ptrCast(&a_data), &sh_a, 2, .float32);
        defer _ = m.mlx_array_free(a_arr);
        const b_arr = m.mlx_array_new_data(@ptrCast(&b_data), &sh_b, 2, .float32);
        defer _ = m.mlx_array_free(b_arr);
        const seg_arr = m.mlx_array_new_data(@ptrCast(&seg_data), &sh_seg, 3, .uint32);
        defer _ = m.mlx_array_free(seg_arr);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_segmented_mm(&out, a_arr, b_arr, seg_arr, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try elemSlice5ExpectShape(out, &sh_out);

        const out_ptr = m.mlx_array_data_float32(out).?;
        for (0..4) |g| {
            const start: usize = seg_data[2 * g];
            const end: usize = @min(K, @as(usize, seg_data[2 * g + 1]));
            for (0..M) |r| {
                for (0..N) |c| {
                    var acc: f32 = 0.0;
                    var j = start;
                    while (j < end) : (j += 1) {
                        acc = @mulAdd(f32, a_data[r * K + j], b_data[j * N + c], acc);
                    }
                    try elemSlice5ExpectF32Bits(acc, out_ptr[(g * M + r) * N + c]);
                }
            }
        }
    }

    // Case 2: bf16 output promotion via finishFloat + i32 segment bounds.
    {
        const M: usize = 3;
        const K: usize = 9;
        const N: usize = 5;
        var rng: u64 = 0x2026_beef_4455_6677;
        var a_bf16: [M * K]u16 = undefined;
        var b_bf16: [K * N]u16 = undefined;
        for (&a_bf16) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.7, 1.7));
        for (&b_bf16) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.7, 1.7));
        const seg_i32 = [_]i32{ 1, 6, 4, 12 };
        const sh_a = [_]c_int{ M, K };
        const sh_b = [_]c_int{ K, N };
        const sh_seg = [_]c_int{ 2, 2 };
        const sh_out = [_]c_int{ 2, M, N };

        const a_arr = m.mlx_array_new_data(@ptrCast(&a_bf16), &sh_a, 2, .bfloat16);
        defer _ = m.mlx_array_free(a_arr);
        const b_arr = m.mlx_array_new_data(@ptrCast(&b_bf16), &sh_b, 2, .bfloat16);
        defer _ = m.mlx_array_free(b_arr);
        const seg_arr = m.mlx_array_new_data(@ptrCast(&seg_i32), &sh_seg, 2, .int32);
        defer _ = m.mlx_array_free(seg_arr);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_segmented_mm(&out, a_arr, b_arr, seg_arr, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try elemSlice5ExpectShape(out, &sh_out);

        const out_ptr = m.mlx_array_data_bfloat16(out).?;
        for (0..2) |g| {
            const start: usize = @intCast(seg_i32[2 * g]);
            const end: usize = @min(K, @as(usize, @intCast(seg_i32[2 * g + 1])));
            for (0..M) |r| {
                for (0..N) |c| {
                    var acc: f32 = 0.0;
                    var j = start;
                    while (j < end) : (j += 1) {
                        acc = @mulAdd(f32, qs.bf16ToF32(a_bf16[r * K + j]), qs.bf16ToF32(b_bf16[j * N + c]), acc);
                    }
                    try std.testing.expectEqual(qs.f32ToBf16(acc), out_ptr[(g * M + r) * N + c]);
                }
            }
        }
    }
}

test "gpu: #667 qs_elem_matmul qs_mask_mm block-masked matmul bs=32/64 0-ULP" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // Case 1: bs=32, batch=2, M=35, N=37, K=36 (2x2x2 non-multiple blocks), all 3 masks active
    // with non-dyadic float weights and NaN planted in every zero-masked block to prove zero-skip
    // and `(a*l)*(b*r)` product grouping + forward K summation order.
    {
        const B: usize = 2;
        const M: usize = 35;
        const N: usize = 37;
        const K: usize = 36;
        const BS: usize = 32;
        const BM: usize = (M + BS - 1) / BS;
        const BN: usize = (N + BS - 1) / BS;
        const BK: usize = (K + BS - 1) / BS;

        const a_data = try std.testing.allocator.alloc(f32, B * M * K);
        defer std.testing.allocator.free(a_data);
        const b_data = try std.testing.allocator.alloc(f32, B * K * N);
        defer std.testing.allocator.free(b_data);

        var rng: u64 = 0x9988_7766_5544_3321;
        for (a_data) |*v| v.* = randUniform(&rng, -1.7, 1.7);
        for (b_data) |*v| v.* = randUniform(&rng, -1.7, 1.7);

        // Non-dyadic mask scales so `(a*l)*(b*r)` vs `(a*b)*(l*r)` differs in IEEE f32 rounding.
        // Batch 0: outmask has (rb=0,cb=1)=0; left has (rb=1,kb=0)=0; right has (kb=1,cb=0)=0.
        // Batch 1: outmask has entire row-block rb=1 zeroed ((1,0)=0 and (1,1)=0) while left/right are non-zero.
        const om_data = [_]f32{
            0.3,  0.0,
            -1.7, 1.9,
            0.7,  -0.3,
            0.0,  0.0,
        };
        const lm_data = [_]f32{
            1.3,  -0.7,
            0.0,  0.9,
            -0.3, 1.7,
            1.9,  -1.1,
        };
        const rm_data = [_]f32{
            -0.9, 1.3,
            0.0,  -1.7,
            0.7,  1.9,
            -1.3, 0.3,
        };

        // Plant NaNs in masked-out blocks:
        // - left[0, rb=1, kb=0] == 0.0 -> A[0, r=33, j=5] = NaN
        a_data[(0 * M + 33) * K + 5] = std.math.nan(f32);
        // - right[0, kb=1, cb=0] == 0.0 -> B[0, j=34, c=7] = NaN
        b_data[(0 * K + 34) * N + 7] = std.math.nan(f32);
        // - outmask[1, rb=1, cb=0..1] == 0.0 (both col blocks!) -> A[1, r=34, j=2] = NaN
        a_data[(1 * M + 34) * K + 2] = std.math.nan(f32);

        const sh_a = [_]c_int{ B, M, K };
        const sh_b = [_]c_int{ B, K, N };
        const sh_om = [_]c_int{ B, BM, BN };
        const sh_lm = [_]c_int{ B, BM, BK };
        const sh_rm = [_]c_int{ B, BK, BN };
        const sh_out = [_]c_int{ B, M, N };

        const a_arr = m.mlx_array_new_data(@ptrCast(a_data.ptr), &sh_a, 3, .float32);
        defer _ = m.mlx_array_free(a_arr);
        const b_arr = m.mlx_array_new_data(@ptrCast(b_data.ptr), &sh_b, 3, .float32);
        defer _ = m.mlx_array_free(b_arr);
        const om_arr = m.mlx_array_new_data(@ptrCast(&om_data), &sh_om, 3, .float32);
        defer _ = m.mlx_array_free(om_arr);
        const lm_arr = m.mlx_array_new_data(@ptrCast(&lm_data), &sh_lm, 3, .float32);
        defer _ = m.mlx_array_free(lm_arr);
        const rm_arr = m.mlx_array_new_data(@ptrCast(&rm_data), &sh_rm, 3, .float32);
        defer _ = m.mlx_array_free(rm_arr);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_block_masked_mm(&out, a_arr, b_arr, @intCast(BS), om_arr, lm_arr, rm_arr, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try elemSlice5ExpectShape(out, &sh_out);

        const out_ptr = m.mlx_array_data_float32(out).?;
        for (0..B) |g| {
            for (0..M) |r| {
                const rm = g * BM + r / BS;
                for (0..N) |c| {
                    const om = om_data[rm * BN + c / BS];
                    var acc: f32 = 0.0;
                    if (om != 0.0) {
                        for (0..K) |j| {
                            const l = lm_data[rm * BK + j / BS];
                            const rf = rm_data[(g * BK + j / BS) * BN + c / BS];
                            if (l != 0.0 and rf != 0.0) {
                                acc = @mulAdd(f32, a_data[(g * M + r) * K + j] * l, b_data[(g * K + j) * N + c] * rf, acc);
                            }
                        }
                    }
                    try elemSlice5ExpectF32Bits(acc * om, out_ptr[(g * M + r) * N + c]);
                }
            }
        }
    }

    // Case 2: bs=64, 2D bf16, partial masks (only left mask active; outmask/right empty -> p[4]=0, p[6]=0).
    {
        const M: usize = 5;
        const N: usize = 7;
        const K: usize = 68;
        const BS: usize = 64;
        var rng: u64 = 0x1122_3344_5566_7789;
        var a_bf16: [M * K]u16 = undefined;
        var b_bf16: [K * N]u16 = undefined;
        for (&a_bf16) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.7, 1.7));
        for (&b_bf16) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.7, 1.7));
        const lm_data = [_]f32{ 0.7, -1.3 };
        const sh_a = [_]c_int{ M, K };
        const sh_b = [_]c_int{ K, N };
        const sh_lm = [_]c_int{ 1, 2 };
        const sh_out = [_]c_int{ M, N };

        const a_arr = m.mlx_array_new_data(@ptrCast(&a_bf16), &sh_a, 2, .bfloat16);
        defer _ = m.mlx_array_free(a_arr);
        const b_arr = m.mlx_array_new_data(@ptrCast(&b_bf16), &sh_b, 2, .bfloat16);
        defer _ = m.mlx_array_free(b_arr);
        const lm_arr = m.mlx_array_new_data(@ptrCast(&lm_data), &sh_lm, 2, .float32);
        defer _ = m.mlx_array_free(lm_arr);
        const empty = m.mlx_array_new();
        defer _ = m.mlx_array_free(empty);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_block_masked_mm(&out, a_arr, b_arr, @intCast(BS), empty, lm_arr, empty, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try elemSlice5ExpectShape(out, &sh_out);

        const out_ptr = m.mlx_array_data_bfloat16(out).?;
        for (0..M) |r| {
            for (0..N) |c| {
                var acc: f32 = 0.0;
                for (0..K) |j| {
                    const l = lm_data[j / BS];
                    acc = @mulAdd(f32, qs.bf16ToF32(a_bf16[r * K + j]) * l, qs.bf16ToF32(b_bf16[j * N + c]), acc);
                }
                try std.testing.expectEqual(qs.f32ToBf16(acc), out_ptr[r * N + c]);
            }
        }
    }
}

test "gpu: #667 qs_elem_matmul qs_qq_groups and qs_qq_dot nvfp4/mxfp4/mxfp8 + gather 0-ULP" {
    // Host-dependent @llvm.fmuladd.f32 contraction in JIT-compiled qs_qq_dot (qs_elem_nn_sdpa.qk.hpp)
    // causes 2-ULP drift against the CPU @mulAdd reference on Apple Paravirtual GPUs (Lane A,
    // supportsNax() == false). Owning issue: #667 (introduced in #854). Remove this Lane A skip
    // once the fp32-precise/contraction option-A PR lands and qs_qq_* parity runs against stock
    // MLX 0.33.0 on the same runner (#544).
    {
        var dev = qs.Device.initBackend(.metal) catch |err| return handleMissingDevice(err);
        defer dev.deinit();
        try common.requireNax(dev.info, "#667 qs_qq_groups/qs_qq_dot (paravirtual fmuladd contraction)");
    }

    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const empty = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty);

    // Case A: nvfp4 mlx_qqmm (bf16, pre-quantized RHS + non-dyadic global scales gx/gw, zero LHS group)
    {
        const M: usize = 3;
        const N: usize = 5;
        const K: usize = 32;
        var rng: u64 = 0xaaaa_bbbb_cccc_0001;
        var a_bf16: [M * K]u16 = undefined;
        var a_f32: [M * K]f32 = undefined;
        for (0..M) |mi| {
            for (0..K) |j| {
                const v: f32 = if (mi == 1 and j < 16)
                    0.0
                else
                    randUniform(&rng, -3.7, 3.7);
                a_bf16[mi * K + j] = qs.f32ToBf16(v);
                a_f32[mi * K + j] = qs.bf16ToF32(a_bf16[mi * K + j]);
            }
        }
        // Pre-quantized RHS: N=5, K/8=4 u32 words per row; scales u8[5, 2] (E4M3FN codes).
        var w_u32: [N * (K / 8)]u32 = undefined;
        var sc_u8: [N * (K / 16)]u8 = undefined;
        for (0..N) |ni| {
            for (0..(K / 8)) |wi| {
                var word: u32 = 0;
                for (0..8) |nib| {
                    const code: u32 = @intCast((ni * 7 + wi * 5 + nib * 3 + 1) & 15);
                    word |= code << @intCast(nib * 4);
                }
                w_u32[ni * (K / 8) + wi] = word;
            }
            for (0..(K / 16)) |gi| {
                sc_u8[ni * (K / 16) + gi] = @intCast(0x28 + ((ni * 5 + gi * 3) % 24));
            }
        }
        const gx_val = [_]f32{12.3};
        const gw_val = [_]f32{8.7};
        const sh_a = [_]c_int{ M, K };
        const sh_w = [_]c_int{ N, K / 8 };
        const sh_sc = [_]c_int{ N, K / 16 };
        const sh_g = [_]c_int{1};
        const sh_out = [_]c_int{ M, N };

        const a_arr = m.mlx_array_new_data(@ptrCast(&a_bf16), &sh_a, 2, .bfloat16);
        defer _ = m.mlx_array_free(a_arr);
        const w_arr = m.mlx_array_new_data(@ptrCast(&w_u32), &sh_w, 2, .uint32);
        defer _ = m.mlx_array_free(w_arr);
        const sc_arr = m.mlx_array_new_data(@ptrCast(&sc_u8), &sh_sc, 2, .uint8);
        defer _ = m.mlx_array_free(sc_arr);
        const gx_arr = m.mlx_array_new_data(@ptrCast(&gx_val), &sh_g, 1, .float32);
        defer _ = m.mlx_array_free(gx_arr);
        const gw_arr = m.mlx_array_new_data(@ptrCast(&gw_val), &sh_g, 1, .float32);
        defer _ = m.mlx_array_free(gw_arr);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(
            @as(c_int, 0),
            m.mlx_qqmm(&out, a_arr, w_arr, sc_arr, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", gx_arr, gw_arr, s),
        );
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try elemSlice5ExpectShape(out, &sh_out);

        var left_ref: [M * K]f32 = undefined;
        var right_ref: [N * K]f32 = undefined;
        elemSlice5QqGroupsRef(&left_ref, &a_f32, null, null, gx_val[0], 16, 4, .bfloat16);
        elemSlice5QqGroupsRef(&right_ref, null, &w_u32, &sc_u8, gw_val[0], 16, 4, .bfloat16);

        const out_ptr = m.mlx_array_data_bfloat16(out).?;
        for (0..M) |mi| {
            for (0..N) |ni| {
                var acc: f32 = 0.0;
                for (0..K) |j| acc = @mulAdd(f32, left_ref[mi * K + j], right_ref[ni * K + j], acc);
                try std.testing.expectEqual(qs.f32ToBf16(acc), out_ptr[mi * N + ni]);
            }
        }
    }

    // Case B: mxfp4 mlx_qqmm (f16, float LHS + float RHS, size=32, bits=4, no global scales)
    // Group (mi=0, j=0..31) has max=6.0 -> raw=1.0 -> scale=1.0, so exact FP4 ties-to-even midpoints are hit.
    {
        const M: usize = 2;
        const N: usize = 4;
        const K: usize = 64;
        var rng: u64 = 0xaaaa_bbbb_cccc_0002;
        var a_f16: [M * K]f16 = undefined;
        var w_f16: [N * K]f16 = undefined;
        var a_f32: [M * K]f32 = undefined;
        var w_f32: [N * K]f32 = undefined;
        const fp4_ties = [_]f32{ 6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 4.25 };
        for (0..M) |mi| {
            for (0..K) |j| {
                const raw_v: f32 = if (mi == 0 and j < fp4_ties.len) fp4_ties[j] else randUniform(&rng, -3.5, 3.5);
                const v: f16 = @floatCast(raw_v);
                a_f16[mi * K + j] = v;
                a_f32[mi * K + j] = @floatCast(v);
            }
        }
        for (0..N * K) |i| {
            const v: f16 = @floatCast(randUniform(&rng, -2.7, 2.7));
            w_f16[i] = v;
            w_f32[i] = @floatCast(v);
        }
        const sh_a = [_]c_int{ M, K };
        const sh_w = [_]c_int{ N, K };
        const sh_out = [_]c_int{ M, N };

        const a_arr = m.mlx_array_new_data(@ptrCast(&a_f16), &sh_a, 2, .float16);
        defer _ = m.mlx_array_free(a_arr);
        const w_arr = m.mlx_array_new_data(@ptrCast(&w_f16), &sh_w, 2, .float16);
        defer _ = m.mlx_array_free(w_arr);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(
            @as(c_int, 0),
            m.mlx_qqmm(&out, a_arr, w_arr, empty, m.mlx_optional_int.some(32), m.mlx_optional_int.some(4), "mxfp4", empty, empty, s),
        );
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try elemSlice5ExpectShape(out, &sh_out);

        var left_ref: [M * K]f32 = undefined;
        var right_ref: [N * K]f32 = undefined;
        elemSlice5QqGroupsRef(&left_ref, &a_f32, null, null, null, 32, 4, .float16);
        elemSlice5QqGroupsRef(&right_ref, &w_f32, null, null, null, 32, 4, .float16);

        const out_ptr = m.mlx_array_data_float16(out).?;
        for (0..M) |mi| {
            for (0..N) |ni| {
                var acc: f32 = 0.0;
                for (0..K) |j| acc = @mulAdd(f32, left_ref[mi * K + j], right_ref[ni * K + j], acc);
                const exp: f16 = @floatCast(acc);
                try std.testing.expectEqual(@as(u16, @bitCast(exp)), @as(u16, @bitCast(out_ptr[mi * N + ni])));
            }
        }
    }

    // Case C: mxfp8 mlx_qqmm (f32, float LHS + pre-quantized RHS):
    // - Non-dyadic randUniform LHS exposes qs_qq_dot forward K summation order.
    // - Row 1 group 0 (j=0..31) is all zeros, directly guarding `scale == 0.f ? 0.f :` for bits==8.
    // - Group 1 (j=32..63) has strictly positive LHS and strictly positive E4M3 RHS codes on ni==2
    //   where sc_u8[2,1]==255, so dropping `scales[id]==255?NAN` yields +inf instead of NaN.
    {
        const M: usize = 2;
        const N: usize = 3;
        const K: usize = 64;
        var rng: u64 = 0xaaaa_bbbb_cccc_0003;
        var a_f32: [M * K]f32 = undefined;
        for (0..M) |mi| {
            for (0..K) |j| {
                a_f32[mi * K + j] = if (mi == 1 and j < 32)
                    0.0
                else if (mi == 0 and j == 0)
                    1.0
                else if (j >= 32)
                    randUniform(&rng, 0.5, 1.5)
                else
                    randUniform(&rng, -1.0, 1.0);
            }
        }
        var w_u32: [N * (K / 4)]u32 = undefined;
        var sc_u8: [N * (K / 32)]u8 = undefined;
        for (0..N) |ni| {
            for (0..(K / 4)) |wi| {
                var word: u32 = 0;
                for (0..4) |bi| {
                    const is_255_grp = (ni == 2 and wi >= (32 / 4));
                    const is_order_g0 = (ni == 0 and wi < (32 / 4));
                    const is_order_g1 = (ni == 0 and wi >= (32 / 4));
                    const mag: u32 = if (is_255_grp)
                        @intCast(16 + ((wi * 7 + bi * 11) % 64))
                    else if (is_order_g0)
                        (if (wi == 0 and bi == 0) @as(u32, 0x38) else @as(u32, 0)) // +1.0 at j=0 only -> 2^24
                    else if (is_order_g1)
                        @as(u32, 0x38) // +1.0 in E4M3FN -> 32 coherent terms in [0.25, 0.75]
                    else
                        @intCast(1 + ((ni * 13 + wi * 7 + bi * 19 + 3) % 89));
                    const sgn: u32 = if (!is_255_grp and !is_order_g0 and !is_order_g1 and ((ni + wi + bi) & 1) != 0) 0x80 else 0;
                    word |= (sgn | mag) << @intCast(bi * 8);
                }
                w_u32[ni * (K / 4) + wi] = word;
            }
            for (0..(K / 32)) |gi| {
                // ni==0 sets j=0 to 2^24 (1 ULP = 2.0) and j=32..63 to 32 positive terms in [0.25, 0.75]
                // (each < half-ULP of 2^24, total ~16.0): forward K yields 2^24, reversed K yields 2^24+16.
                sc_u8[ni * (K / 32) + gi] = if (ni == 2 and gi == 1)
                    255
                else if (ni == 0 and gi == 0)
                    151
                else if (ni == 0 and gi == 1)
                    126
                else
                    @intCast(124 + ni * 2 + gi);
            }
        }
        const sh_a = [_]c_int{ M, K };
        const sh_w = [_]c_int{ N, K / 4 };
        const sh_sc = [_]c_int{ N, K / 32 };
        const sh_out = [_]c_int{ M, N };

        const a_arr = m.mlx_array_new_data(@ptrCast(&a_f32), &sh_a, 2, .float32);
        defer _ = m.mlx_array_free(a_arr);
        const w_arr = m.mlx_array_new_data(@ptrCast(&w_u32), &sh_w, 2, .uint32);
        defer _ = m.mlx_array_free(w_arr);
        const sc_arr = m.mlx_array_new_data(@ptrCast(&sc_u8), &sh_sc, 2, .uint8);
        defer _ = m.mlx_array_free(sc_arr);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(
            @as(c_int, 0),
            m.mlx_qqmm(&out, a_arr, w_arr, sc_arr, m.mlx_optional_int.some(32), m.mlx_optional_int.some(8), "mxfp8", empty, empty, s),
        );
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try elemSlice5ExpectShape(out, &sh_out);

        var left_ref: [M * K]f32 = undefined;
        var right_ref: [N * K]f32 = undefined;
        elemSlice5QqGroupsRef(&left_ref, &a_f32, null, null, null, 32, 8, .float32);
        elemSlice5QqGroupsRef(&right_ref, null, &w_u32, &sc_u8, null, 32, 8, .float32);

        const out_ptr = m.mlx_array_data_float32(out).?;
        for (0..M) |mi| {
            for (0..N) |ni| {
                var acc: f32 = 0.0;
                for (0..K) |j| acc = @mulAdd(f32, left_ref[mi * K + j], right_ref[ni * K + j], acc);
                try elemSlice5ExpectF32Bits(acc, out_ptr[mi * N + ni]);
            }
        }
    }

    // Case D: mlx_gather_qqmm (nvfp4, f32, permuted lhs/rhs batch indices + both l>=p[4] and r>=p[5] OOB -> NaN)
    {
        const LB: usize = 2;
        const RB: usize = 3;
        const G: usize = 5;
        const M: usize = 2;
        const N: usize = 4;
        const K: usize = 16;
        var rng: u64 = 0xaaaa_bbbb_cccc_0004;
        var a_f32: [LB * M * K]f32 = undefined;
        var w_f32: [RB * N * K]f32 = undefined;
        for (&a_f32) |*v| v.* = randUniform(&rng, -2.3, 2.3);
        for (&w_f32) |*v| v.* = randUniform(&rng, -2.3, 2.3);
        const li_data = [_]u32{ 1, 0, 1, 2, 0 }; // group 3: l=2 >= LB=2 -> NaN
        const ri_data = [_]u32{ 2, 1, 0, 1, 3 }; // group 4: r=3 >= RB=3 -> NaN

        const sh_a = [_]c_int{ LB, M, K };
        const sh_w = [_]c_int{ RB, N, K };
        const sh_idx = [_]c_int{G};
        const sh_out = [_]c_int{ G, M, N };

        const a_arr = m.mlx_array_new_data(@ptrCast(&a_f32), &sh_a, 3, .float32);
        defer _ = m.mlx_array_free(a_arr);
        const w_arr = m.mlx_array_new_data(@ptrCast(&w_f32), &sh_w, 3, .float32);
        defer _ = m.mlx_array_free(w_arr);
        const li_arr = m.mlx_array_new_data(@ptrCast(&li_data), &sh_idx, 1, .uint32);
        defer _ = m.mlx_array_free(li_arr);
        const ri_arr = m.mlx_array_new_data(@ptrCast(&ri_data), &sh_idx, 1, .uint32);
        defer _ = m.mlx_array_free(ri_arr);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(
            @as(c_int, 0),
            m.mlx_gather_qqmm(&out, a_arr, w_arr, empty, li_arr, ri_arr, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", empty, empty, false, s),
        );
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try elemSlice5ExpectShape(out, &sh_out);

        var left_ref: [LB * M * K]f32 = undefined;
        var right_ref: [RB * N * K]f32 = undefined;
        elemSlice5QqGroupsRef(&left_ref, &a_f32, null, null, null, 16, 4, .float32);
        elemSlice5QqGroupsRef(&right_ref, &w_f32, null, null, null, 16, 4, .float32);

        const out_ptr = m.mlx_array_data_float32(out).?;
        for (0..G) |g| {
            const l = li_data[g];
            const r = ri_data[g];
            for (0..M) |mi| {
                for (0..N) |ni| {
                    const oidx = (g * M + mi) * N + ni;
                    if (l >= LB or r >= RB) {
                        try std.testing.expect(std.math.isNan(out_ptr[oidx]));
                    } else {
                        var acc: f32 = 0.0;
                        for (0..K) |j| acc = @mulAdd(f32, left_ref[(l * M + mi) * K + j], right_ref[(r * N + ni) * K + j], acc);
                        try elemSlice5ExpectF32Bits(acc, out_ptr[oidx]);
                    }
                }
            }
        }
    }
}

