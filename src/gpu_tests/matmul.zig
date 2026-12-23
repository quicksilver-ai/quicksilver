//! Dense and quantized GEMM/GEMV parity and determinism (bf16GemmNt/Nn, Q4-G64, Q2-G64, qs_ops_matmul).
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_operands");
const kg_elem = @import("quickgroup_elem");
const common = @import("common.zig");
const handleMissingDevice = common.handleMissingDevice;

fn rngRange(rng: *test_operands.Rng, lo: f32, hi: f32) f32 {
    return lo + (rng.nextUnitF32() * 0.5 + 0.5) * (hi - lo);
}

test "gpu: bf16GemmNt (DFlash2 conv shape M=12, K=2048, N=512) & determinism" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x55aa_1234 });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    const d = try case.dims(.{ .M = 12, .K = 2048, .N = 512 });
    const M: usize = @intCast(d.M);
    const K: usize = @intCast(d.K);
    const N: usize = @intCast(d.N);

    const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .x, .fast_small_n_bm8) });
    const w = try case.input("w", .bfloat16, &.{ d.N, d.K }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .w, .fast_small_n_bm8) });
    const y1 = try case.output("y1", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });
    const y2 = try case.output("y2", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });

    inline for (.{ y1, y2 }) |dst| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, dst.tensor, .fast_lossless);
        enc.end();
        _ = try cb.commitAndWait();
    }

    try y1.expectSameAs(u16, y2);

    const xs = try x.logical(u16);
    const ws = try w.logical(u16);
    const want = try std.testing.allocator.alloc(u16, M * N);
    defer std.testing.allocator.free(want);
    const fl = try std.testing.allocator.alloc(f32, M * N);
    defer std.testing.allocator.free(fl);

    for (0..M) |m| {
        for (0..N) |n| {
            var acc: f64 = 0.0;
            var abs_sum: f64 = 0.0;
            for (0..K) |k| {
                const term = @as(f64, qs.bf16ToF32(xs[m * K + k])) *
                    @as(f64, qs.bf16ToF32(ws[n * K + k]));
                acc += term;
                abs_sum += @abs(term);
            }
            want[m * N + n] = qs.f32ToBf16(@floatCast(acc));
            fl[m * N + n] = test_operands.dotFloor(K, abs_sum);
        }
    }
    try y1.expectBf16Floors(want, fl, test_operands.BF16_1ULP_REL);
    try y2.expectBf16Floors(want, fl, test_operands.BF16_1ULP_REL);
    try case.finish();
}

test "gpu: q4G64Gemm (DFlash2 affine Q4-G64) exact parity & strict M=1 vs M=12 0-ULP row invariance" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0xfeed_face });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    const d = try case.dimsAllow(.{ .M = 12, .M1 = 1, .K = 256, .KW = 32, .N = 64, .NG64 = 4 }, .{ .one = &.{.M1} });
    const M: usize = @intCast(d.M);
    const K: usize = @intCast(d.K);
    const N: usize = @intCast(d.N);
    const NG64: usize = @intCast(d.NG64);

    var sc_rng = test_operands.Rng.init(0xfeed_0001);
    const sc_host = try std.testing.allocator.alloc(u16, N * NG64);
    defer std.testing.allocator.free(sc_host);
    for (sc_host) |*v| v.* = qs.f32ToBf16(0.01 + (sc_rng.nextUnitF32() + 1.0) * 0.02);

    const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .x, .fast_bm4) });
    const wq = try case.input("wq", .uint32, &.{ d.N, d.KW }, .{ .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .w_q, .fast_bm4) });
    const sc = try case.input("sc", .bfloat16, &.{ d.N, d.NG64 }, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .scales, .fast_bm4),
        .set = .{ .literal_u16 = sc_host },
    });
    const bi = try case.input("bi", .bfloat16, &.{ d.N, d.NG64 }, .{ .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .biases, .fast_bm4) });
    const y_batch = try case.output("y_batch", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .y, .fast_bm4) });
    const y_solo = try case.output("y_solo", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .y, .fast_base) });

    const x_row5 = try x.tensor.sliceDim0(5, 1);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.q4G64Gemm(ctx.dev, &ctx.pipelines, &enc, x.tensor, wq.tensor, sc.tensor, bi.tensor, y_batch.tensor, .fast_lossless);
    try qs.ops.q4G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_row5, wq.tensor, sc.tensor, bi.tensor, y_solo.tensor, .fast_lossless);
    enc.end();
    _ = try cb.commitAndWait();

    // Row 5 of M=12 MUST be 0-ULP bit-for-bit identical to solo M=1!
    const yb = try y_batch.logical(u16);
    const ys = try y_solo.logical(u16);
    try std.testing.expectEqualSlices(u16, yb[5 * N .. 6 * N], ys[0..N]);

    // Check numerical accuracy vs CPU FP64 dequant reference with analytical Higham floors.
    const xs = try x.logical(u16);
    const wqs = try wq.logical(u32);
    const scs = try sc.logical(u16);
    const bis = try bi.logical(u16);
    const want = try std.testing.allocator.alloc(u16, M * N);
    defer std.testing.allocator.free(want);
    const fl = try std.testing.allocator.alloc(f32, M * N);
    defer std.testing.allocator.free(fl);
    for (0..M) |m| {
        for (0..N) |n| {
            var acc: f64 = 0.0;
            var abs_sum: f64 = 0.0;
            for (0..K) |k| {
                const word = wqs[n * (K / 8) + (k / 8)];
                const nib: f64 = @floatFromInt((word >> @intCast((k % 8) * 4)) & 0xf);
                const g = k / 64;
                const s: f64 = qs.bf16ToF32(scs[n * NG64 + g]);
                const b: f64 = qs.bf16ToF32(bis[n * NG64 + g]);
                const term = @as(f64, qs.bf16ToF32(xs[m * K + k])) * (nib * s + b);
                acc += term;
                abs_sum += @abs(term);
            }
            want[m * N + n] = qs.f32ToBf16(@floatCast(acc));
            fl[m * N + n] = test_operands.dotFloor(K, abs_sum);
        }
    }
    try y_batch.expectBf16Floors(want, fl, test_operands.BF16_1ULP_REL);
    try y_solo.expectBf16Floors(want[5 * N .. 6 * N], fl[5 * N .. 6 * N], test_operands.BF16_1ULP_REL);
    try case.finish();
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
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x2222_cafe });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    // N=83 (non-multiple of 16 and 32) exercises partial tiles on both BM=4 and BM=8.
    const d = try case.dimsAllow(
        .{ .M = 8, .M7 = 7, .M4 = 4, .M1 = 1, .K = 256, .KW = 16, .N = 83, .NG64 = 4 },
        .{ .one = &.{.M1}, .equal = &.{.{ .M4, .NG64 }} },
    );
    const M: usize = @intCast(d.M);
    const K: usize = @intCast(d.K);
    const N: usize = @intCast(d.N);
    const NG64: usize = @intCast(d.NG64);

    var sc_rng = test_operands.Rng.init(0x2222_0001);
    const sc_host = try std.testing.allocator.alloc(u16, N * NG64);
    defer std.testing.allocator.free(sc_host);
    for (sc_host) |*v| v.* = qs.f32ToBf16(0.02 + (sc_rng.nextUnitF32() + 1.0) * 0.03);

    const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ops.q2_g64_gemm_contract, .x, .fast_bm4) });
    const wq = try case.input("wq", .uint32, &.{ d.N, d.KW }, .{ .layout = LS.fromContract(qs.ops.q2_g64_gemm_contract, .w_q, .fast_bm4) });
    const sc = try case.input("sc", .bfloat16, &.{ d.N, d.NG64 }, .{
        .layout = LS.fromContract(qs.ops.q2_g64_gemm_contract, .scales, .fast_bm4),
        .set = .{ .literal_u16 = sc_host },
    });
    const bi = try case.input("bi", .bfloat16, &.{ d.N, d.NG64 }, .{ .layout = LS.fromContract(qs.ops.q2_g64_gemm_contract, .biases, .fast_bm4) });

    const y_m8 = try case.output("y_m8", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ops.q2_g64_gemm_contract, .y, .fast_bm4) });
    const y_m7 = try case.output("y_m7", .bfloat16, &.{ d.M7, d.N }, .{ .layout = LS.fromContract(qs.ops.q2_g64_gemm_contract, .y, .fast_bm4) });
    const y_m4 = try case.output("y_m4", .bfloat16, &.{ d.M4, d.N }, .{ .layout = LS.fromContract(qs.ops.q2_g64_gemm_contract, .y, .fast_bm4) });
    const y_r0 = try case.output("y_r0", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(qs.ops.q2_g64_gemm_contract, .y, .fast_bm4) });
    const y_r3 = try case.output("y_r3", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(qs.ops.q2_g64_gemm_contract, .y, .fast_bm4) });
    const y_r6 = try case.output("y_r6", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(qs.ops.q2_g64_gemm_contract, .y, .fast_bm4) });
    const y_r7 = try case.output("y_r7", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(qs.ops.q2_g64_gemm_contract, .y, .fast_bm4) });
    const y_gen = try case.output("y_gen", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });

    const x_m7 = try x.tensor.sliceDim0(0, 7);
    const x_m4 = try x.tensor.sliceDim0(0, 4);
    const x_r0 = try x.tensor.sliceDim0(0, 1);
    const x_r3 = try x.tensor.sliceDim0(3, 1);
    const x_r6 = try x.tensor.sliceDim0(6, 1);
    const x_r7 = try x.tensor.sliceDim0(7, 1);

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
        .math_mode = qs.metal_units.primaryMode(.kg_elem_index_sort_quant),
    });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x.tensor, wq.tensor, sc.tensor, bi.tensor, y_m8.tensor, .fast_lossless);
    try qs.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_m7, wq.tensor, sc.tensor, bi.tensor, y_m7.tensor, .fast_lossless);
    try qs.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_m4, wq.tensor, sc.tensor, bi.tensor, y_m4.tensor, .fast_lossless);
    try qs.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_r0, wq.tensor, sc.tensor, bi.tensor, y_r0.tensor, .fast_lossless);
    try qs.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_r3, wq.tensor, sc.tensor, bi.tensor, y_r3.tensor, .fast_lossless);
    try qs.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_r6, wq.tensor, sc.tensor, bi.tensor, y_r6.tensor, .fast_lossless);
    try qs.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_r7, wq.tensor, sc.tensor, bi.tensor, y_r7.tensor, .fast_lossless);

    const tt = qs.op_contract.mintTestTicket();
    try enc.bindPipeline(tt, gen_pso);
    try enc.setTensorReadOnly(x.tensor, 0);
    try enc.setTensorReadOnly(wq.tensor, 1);
    try enc.setTensorReadOnly(sc.tensor, 2);
    try enc.setTensorReadOnly(bi.tensor, 3);
    try enc.setTensor(y_gen.tensor, 4);
    try enc.setValue(QsGatherMmParams, &gen_params, 5);
    try enc.launchThreadgroups(tt, .{ @intCast(M), (@as(u32, @intCast(N)) + 7) / 8, 1 }, .{ 64, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();

    // Strict 0-ULP bit-for-bit row invariance across M=1, M=4 (BM=4), M=7 (BM=8 partial), M=8 (BM=8 full).
    const ym8 = try y_m8.logical(u16);
    const ym7 = try y_m7.logical(u16);
    const ym4 = try y_m4.logical(u16);
    try std.testing.expectEqualSlices(u16, ym8[0 .. 7 * N], ym7[0 .. 7 * N]);
    try std.testing.expectEqualSlices(u16, ym8[0 .. 4 * N], ym4[0 .. 4 * N]);
    try std.testing.expectEqualSlices(u16, ym8[0 * N .. 1 * N], (try y_r0.logical(u16))[0..N]);
    try std.testing.expectEqualSlices(u16, ym8[3 * N .. 4 * N], (try y_r3.logical(u16))[0..N]);
    try std.testing.expectEqualSlices(u16, ym8[6 * N .. 7 * N], (try y_r6.logical(u16))[0..N]);
    try std.testing.expectEqualSlices(u16, ym8[7 * N .. 8 * N], (try y_r7.logical(u16))[0..N]);

    // Parity vs qs_qmm_affine_gen_bf16 and vs CPU FP64 dequant reference with analytical floors.
    const yg = try y_gen.logical(u16);
    const xs = try x.logical(u16);
    const wqs = try wq.logical(u32);
    const scs = try sc.logical(u16);
    const bis = try bi.logical(u16);
    const want = try std.testing.allocator.alloc(u16, M * N);
    defer std.testing.allocator.free(want);
    const fl = try std.testing.allocator.alloc(f32, M * N);
    defer std.testing.allocator.free(fl);
    for (0..M) |m| {
        for (0..N) |n| {
            var acc: f64 = 0.0;
            var abs_sum: f64 = 0.0;
            for (0..K) |k| {
                const word = wqs[n * (K / 16) + (k / 16)];
                const q: f64 = @floatFromInt((word >> @intCast((k % 16) * 2)) & 0x3);
                const g = k / 64;
                const s_val: f64 = qs.bf16ToF32(scs[n * NG64 + g]);
                const b_val: f64 = qs.bf16ToF32(bis[n * NG64 + g]);
                const term = @as(f64, qs.bf16ToF32(xs[m * K + k])) * (q * s_val + b_val);
                acc += term;
                abs_sum += @abs(term);
            }
            want[m * N + n] = qs.f32ToBf16(@floatCast(acc));
            fl[m * N + n] = test_operands.dotFloor(K, abs_sum);
            const got_u16 = ym8[m * N + n];
            const gen_u16 = yg[m * N + n];
            if (@abs(qs.bf16ToF32(gen_u16)) >= fl[m * N + n]) {
                try std.testing.expect(bf16UlpDiff(got_u16, gen_u16) <= 1);
            }
        }
    }
    try y_m8.expectBf16Floors(want, fl, test_operands.BF16_1ULP_REL);
    try y_m7.expectBf16Floors(want[0 .. 7 * N], fl[0 .. 7 * N], test_operands.BF16_1ULP_REL);
    try y_m4.expectBf16Floors(want[0 .. 4 * N], fl[0 .. 4 * N], test_operands.BF16_1ULP_REL);
    try y_r0.expectBf16Floors(want[0 * N .. 1 * N], fl[0 * N .. 1 * N], test_operands.BF16_1ULP_REL);
    try y_r3.expectBf16Floors(want[3 * N .. 4 * N], fl[3 * N .. 4 * N], test_operands.BF16_1ULP_REL);
    try y_r6.expectBf16Floors(want[6 * N .. 7 * N], fl[6 * N .. 7 * N], test_operands.BF16_1ULP_REL);
    try y_r7.expectBf16Floors(want[7 * N .. 8 * N], fl[7 * N .. 8 * N], test_operands.BF16_1ULP_REL);
    try y_gen.expectBf16Floors(want, fl, test_operands.BF16_1ULP_REL);

    // Verify `mlx_quantized_matmul` with group_size=64, bits=2 routes to `q2G64Gemm` 0-ULP identically.
    const m_api = qs.mlx;
    const s = m_api.mlx_default_gpu_stream_new();
    defer _ = m_api.mlx_stream_free(s);
    const ax = try case.mlxInput("ax", .bfloat16, &.{ d.M, d.K }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = xs } });
    const aw = try case.mlxInput("aw", .uint32, &.{ d.N, d.KW }, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = wqs } });
    const asc = try case.mlxInput("asc", .bfloat16, &.{ d.N, d.NG64 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = scs } });
    const abi = try case.mlxInput("abi", .bfloat16, &.{ d.N, d.NG64 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = bis } });
    var aout = m_api.mlx_array_new();
    defer _ = m_api.mlx_array_free(aout);
    try std.testing.expectEqual(
        @as(c_int, 0),
        m_api.mlx_quantized_matmul(&aout, ax.mlx_arr.?, aw.mlx_arr.?, asc.mlx_arr.?, abi.mlx_arr.?, true, m_api.mlx_optional_int.some(64), m_api.mlx_optional_int.some(2), "affine", s),
    );
    const mlx_out = m_api.mlx_array_data_bfloat16(aout).?[0 .. M * N];
    try std.testing.expectEqualSlices(u16, ym8[0 .. M * N], mlx_out);
    try case.finish();
}

test "gpu: bf16GemmNt & bf16GemmNn BM=8 exact parity & strict M=1 vs M=5 vs M=8 0-ULP row invariance" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const LS = test_operands.LayoutSpec;

    // Test both K=256 (K%64==0, 4x-unrolled NN) and K=40 (K%8==0, K%64!=0) with non-multiple-of-8 N=37.
    inline for (.{ 256, 40 }) |K_val| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x7711_aa22 ^ @as(u64, @intCast(K_val)) });
        defer case.deinit();

        const d = try case.dimsAllow(.{ .M = 8, .M5 = 5, .M1 = 1, .K = K_val, .N = 37 }, .{ .one = &.{.M1} });
        const M: usize = @intCast(d.M);
        const K: usize = @intCast(d.K);
        const N: usize = @intCast(d.N);

        const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .x, .fast_small_n_bm8) });
        const w_nt = try case.input("w_nt", .bfloat16, &.{ d.N, d.K }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .w, .fast_small_n_bm8) });
        const w_nt_s = try w_nt.logical(u16);
        const w_nn_host = try std.testing.allocator.alloc(u16, K * N);
        defer std.testing.allocator.free(w_nn_host);
        // Mirror w_nn[k, n] = w_nt[n, k] so NT and NN compute the same mathematical matrix product.
        for (0..K) |k| {
            for (0..N) |n| {
                w_nn_host[k * N + n] = w_nt_s[n * K + k];
            }
        }
        const w_nn = try case.input("w_nn", .bfloat16, &.{ d.K, d.N }, .{
            .layout = LS.fromContract(qs.ops.bf16_gemm_nn_contract, .w, .fast_bm8),
            .set = .{ .literal_u16 = w_nn_host },
        });

        const x_m5 = try x.tensor.sliceDim0(0, 5);
        const x_r0 = try x.tensor.sliceDim0(0, 1);
        const x_r4 = try x.tensor.sliceDim0(4, 1);
        const x_r7 = try x.tensor.sliceDim0(7, 1);

        const y_nt_m8 = try case.output("y_nt_m8", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });
        const y_nt_m5 = try case.output("y_nt_m5", .bfloat16, &.{ d.M5, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });
        const y_nt_r0 = try case.output("y_nt_r0", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });
        const y_nt_r4 = try case.output("y_nt_r4", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });
        const y_nt_r7 = try case.output("y_nt_r7", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });

        const y_nn_m8 = try case.output("y_nn_m8", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nn_contract, .y, .fast_bm8) });
        const y_nn_m5 = try case.output("y_nn_m5", .bfloat16, &.{ d.M5, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nn_contract, .y, .fast_bm8) });
        const y_nn_r0 = try case.output("y_nn_r0", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nn_contract, .y, .fast_bm8) });
        const y_nn_r4 = try case.output("y_nn_r4", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nn_contract, .y, .fast_bm8) });
        const y_nn_r7 = try case.output("y_nn_r7", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nn_contract, .y, .fast_bm8) });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x.tensor, w_nt.tensor, y_nt_m8.tensor, .fast_lossless);
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_m5, w_nt.tensor, y_nt_m5.tensor, .fast_lossless);
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_r0, w_nt.tensor, y_nt_r0.tensor, .fast_lossless);
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_r4, w_nt.tensor, y_nt_r4.tensor, .fast_lossless);
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_r7, w_nt.tensor, y_nt_r7.tensor, .fast_lossless);

        try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x.tensor, w_nn.tensor, y_nn_m8.tensor, .fast_lossless);
        try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x_m5, w_nn.tensor, y_nn_m5.tensor, .fast_lossless);
        try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x_r0, w_nn.tensor, y_nn_r0.tensor, .fast_lossless);
        try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x_r4, w_nn.tensor, y_nn_r4.tensor, .fast_lossless);
        try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x_r7, w_nn.tensor, y_nn_r7.tensor, .fast_lossless);
        enc.end();
        _ = try cb.commitAndWait();

        // Exact 0-ULP bit-for-bit row invariance across M=1, M=5, M=8 for BOTH NT and NN!
        const nt8 = try y_nt_m8.logical(u16);
        const nt5 = try y_nt_m5.logical(u16);
        try std.testing.expectEqualSlices(u16, nt8[0 .. 5 * N], nt5[0 .. 5 * N]);
        try std.testing.expectEqualSlices(u16, nt8[0 * N .. 1 * N], (try y_nt_r0.logical(u16))[0..N]);
        try std.testing.expectEqualSlices(u16, nt8[4 * N .. 5 * N], (try y_nt_r4.logical(u16))[0..N]);
        try std.testing.expectEqualSlices(u16, nt8[7 * N .. 8 * N], (try y_nt_r7.logical(u16))[0..N]);

        const nn8 = try y_nn_m8.logical(u16);
        const nn5 = try y_nn_m5.logical(u16);
        try std.testing.expectEqualSlices(u16, nn8[0 .. 5 * N], nn5[0 .. 5 * N]);
        try std.testing.expectEqualSlices(u16, nn8[0 * N .. 1 * N], (try y_nn_r0.logical(u16))[0..N]);
        try std.testing.expectEqualSlices(u16, nn8[4 * N .. 5 * N], (try y_nn_r4.logical(u16))[0..N]);
        try std.testing.expectEqualSlices(u16, nn8[7 * N .. 8 * N], (try y_nn_r7.logical(u16))[0..N]);

        // Numerical accuracy vs CPU FP64 reference with analytical floors.
        const xs = try x.logical(u16);
        const want = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(want);
        const fl = try std.testing.allocator.alloc(f32, M * N);
        defer std.testing.allocator.free(fl);
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                var abs_sum: f64 = 0.0;
                for (0..K) |k| {
                    const term = @as(f64, qs.bf16ToF32(xs[m * K + k])) *
                        @as(f64, qs.bf16ToF32(w_nt_s[n * K + k]));
                    acc += term;
                    abs_sum += @abs(term);
                }
                want[m * N + n] = qs.f32ToBf16(@floatCast(acc));
                fl[m * N + n] = test_operands.dotFloor(K, abs_sum);
            }
        }
        try y_nt_m8.expectBf16Floors(want, fl, test_operands.BF16_1ULP_REL);
        try y_nt_m5.expectBf16Floors(want[0 .. 5 * N], fl[0 .. 5 * N], test_operands.BF16_1ULP_REL);
        try y_nt_r0.expectBf16Floors(want[0 * N .. 1 * N], fl[0 * N .. 1 * N], test_operands.BF16_1ULP_REL);
        try y_nt_r4.expectBf16Floors(want[4 * N .. 5 * N], fl[4 * N .. 5 * N], test_operands.BF16_1ULP_REL);
        try y_nt_r7.expectBf16Floors(want[7 * N .. 8 * N], fl[7 * N .. 8 * N], test_operands.BF16_1ULP_REL);

        try y_nn_m8.expectBf16Floors(want, fl, test_operands.BF16_1ULP_REL);
        try y_nn_m5.expectBf16Floors(want[0 .. 5 * N], fl[0 .. 5 * N], test_operands.BF16_1ULP_REL);
        try y_nn_r0.expectBf16Floors(want[0 * N .. 1 * N], fl[0 * N .. 1 * N], test_operands.BF16_1ULP_REL);
        try y_nn_r4.expectBf16Floors(want[4 * N .. 5 * N], fl[4 * N .. 5 * N], test_operands.BF16_1ULP_REL);
        try y_nn_r7.expectBf16Floors(want[7 * N .. 8 * N], fl[7 * N .. 8 * N], test_operands.BF16_1ULP_REL);
        try case.finish();
    }
}

test "gpu: Wave 5 q4G64Gemm DFlash2 shapes (M=4,8 x N=256,512,2048 x K=2048) MathOrder fast_lossless & mlx parity + 0-ULP determinism" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const LS = test_operands.LayoutSpec;

    const K: i32 = 2048;
    const k_u: usize = @intCast(K);
    const ng64: i32 = K / 64;
    const ng64_u: usize = @intCast(ng64);
    const w_cols_u: usize = k_u / 8;

    // Include M=3 (m_len < 4 tail in `qs_q4_g64_gemm_bm4_bf16` at N=256) plus M=4, 8.
    const m_vals = [_]i32{ 3, 4, 8 };
    const n_vals = [_]i32{ 256, 512, 2048 };
    const orders = [_]qs.types.MathOrder{ .fast_lossless, .mlx };

    const ref_buf = try std.testing.allocator.alloc(u16, 8 * 2048);
    defer std.testing.allocator.free(ref_buf);
    const fl_buf = try std.testing.allocator.alloc(f32, 8 * 2048);
    defer std.testing.allocator.free(fl_buf);
    var w_row: [2048]f32 = undefined;

    for (m_vals, 0..) |M, mi| {
        const m_u: usize = @intCast(M);
        for (n_vals, 0..) |N, ni| {
            const n_u: usize = @intCast(N);
            const seed: u64 = 0x55a5_1122_3344_7788 ^ (@as(u64, mi) << 16) ^ @as(u64, ni);
            var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = seed });
            defer case.deinit();

            if (N == K) {
                _ = try case.dimsAllow(.{ .M = M, .N = N, .K = K, .KW = K / 8, .NG = ng64 }, .{ .equal = &.{.{ .N, .K }} });
            } else if (N == K / 8) {
                _ = try case.dimsAllow(.{ .M = M, .N = N, .K = K, .KW = K / 8, .NG = ng64 }, .{ .equal = &.{.{ .N, .KW }} });
            } else {
                _ = try case.dims(.{ .M = M, .N = N, .K = K, .KW = K / 8, .NG = ng64 });
            }

            var rng = test_operands.Rng.init(seed ^ 0x9999);
            const sc_host = try std.testing.allocator.alloc(u16, n_u * ng64_u);
            defer std.testing.allocator.free(sc_host);
            const bi_host = try std.testing.allocator.alloc(u16, n_u * ng64_u);
            defer std.testing.allocator.free(bi_host);
            for (sc_host, bi_host) |*sv, *bv| {
                const sf: f32 = 0.004 + (rng.nextUnitF32() + 1.0) * 0.006;
                sv.* = qs.f32ToBf16(sf);
                bv.* = qs.f32ToBf16(-7.5 * sf);
            }

            const x = try case.input("x", .bfloat16, &.{ M, K }, .{ .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .x, .mlx_qmm) });
            const wq = try case.input("wq", .uint32, &.{ N, K / 8 }, .{ .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .w_q, .mlx_qmm) });
            const sc = try case.input("sc", .bfloat16, &.{ N, ng64 }, .{
                .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .scales, .mlx_qmm),
                .set = .{ .literal_u16 = sc_host },
            });
            const bi = try case.input("bi", .bfloat16, &.{ N, ng64 }, .{
                .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .biases, .mlx_qmm),
                .set = .{ .literal_u16 = bi_host },
            });
            const y1 = try case.output("y1", .bfloat16, &.{ M, N }, .{ .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .y, .mlx_qmm) });
            const y2 = try case.output("y2", .bfloat16, &.{ M, N }, .{ .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .y, .mlx_qmm) });

            const xs = try x.logical(u16);
            const wqs = try wq.logical(u32);
            // Compute CPU FP32 reference + analytical floor once for this (M, N) shape.
            for (0..n_u) |n_idx| {
                for (0..k_u) |k_idx| {
                    const word = wqs[n_idx * w_cols_u + (k_idx >> 3)];
                    const nib: f32 = @floatFromInt((word >> @as(u5, @intCast((k_idx & 7) * 4))) & 0xf);
                    const g = k_idx >> 6;
                    const s_val = qs.bf16ToF32(sc_host[n_idx * ng64_u + g]);
                    const b_val = qs.bf16ToF32(bi_host[n_idx * ng64_u + g]);
                    w_row[k_idx] = nib * s_val + b_val;
                }
                for (0..m_u) |m_idx| {
                    var acc: f64 = 0.0;
                    var abs_sum: f64 = 0.0;
                    const x_row = xs[m_idx * k_u ..][0..k_u];
                    for (0..k_u) |k_idx| {
                        const term = @as(f64, qs.bf16ToF32(x_row[k_idx])) * @as(f64, w_row[k_idx]);
                        acc += term;
                        abs_sum += @abs(term);
                    }
                    ref_buf[m_idx * n_u + n_idx] = qs.f32ToBf16(@floatCast(acc));
                    fl_buf[m_idx * n_u + n_idx] = @floatCast((2.0 * @as(f64, test_operands.fp32Gamma(k_u)) + @as(f64, test_operands.BF16_1ULP_REL)) * abs_sum);
                }
            }

            for (orders) |ord| {
                for ([_]*test_operands.Operand{ y1, y2 }) |dst| {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.ops.q4G64Gemm(ctx.dev, &ctx.pipelines, &enc, x.tensor, wq.tensor, sc.tensor, bi.tensor, dst.tensor, ord);
                    enc.end();
                    _ = try cb.commitAndWait();
                }

                try y1.expectSameAs(u16, y2);
                try y1.expectBf16Floors(ref_buf[0 .. m_u * n_u], fl_buf[0 .. m_u * n_u], test_operands.BF16_2ULP_REL);
                try y2.expectBf16Floors(ref_buf[0 .. m_u * n_u], fl_buf[0 .. m_u * n_u], test_operands.BF16_2ULP_REL);
            }
            try case.finish();
        }
    }
}

test "gpu: Wave 5 bf16GemmNt MoE router shapes (M=4,8, N=256, K=2048) MathOrder fast_lossless & mlx parity + 0-ULP determinism" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const LS = test_operands.LayoutSpec;

    const N: i32 = 256;
    const K: i32 = 2048;
    const n_u: usize = @intCast(N);
    const k_u: usize = @intCast(K);
    const m_vals = [_]i32{ 4, 8 };
    const orders = [_]qs.types.MathOrder{ .fast_lossless, .mlx };

    const ref_buf = try std.testing.allocator.alloc(u16, 8 * 256);
    defer std.testing.allocator.free(ref_buf);
    const fl_buf = try std.testing.allocator.alloc(f32, 8 * 256);
    defer std.testing.allocator.free(fl_buf);

    for (m_vals, 0..) |M, mi| {
        const m_u: usize = @intCast(M);
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x7711_8822_9933_aa44 ^ @as(u64, mi) });
        defer case.deinit();
        _ = try case.dims(.{ .M = M, .N = N, .K = K });

        const x = try case.input("x", .bfloat16, &.{ M, K }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .x, .fast_small_n_bm8) });
        const w = try case.input("w", .bfloat16, &.{ N, K }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .w, .fast_small_n_bm8) });
        const y1 = try case.output("y1", .bfloat16, &.{ M, N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });
        const y2 = try case.output("y2", .bfloat16, &.{ M, N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });

        const xs = try x.logical(u16);
        const ws = try w.logical(u16);
        for (0..m_u) |m_idx| {
            const x_row = xs[m_idx * k_u ..][0..k_u];
            for (0..n_u) |n_idx| {
                const w_row = ws[n_idx * k_u ..][0..k_u];
                var acc: f64 = 0.0;
                var abs_sum: f64 = 0.0;
                for (0..k_u) |k_idx| {
                    const term = @as(f64, qs.bf16ToF32(x_row[k_idx])) * @as(f64, qs.bf16ToF32(w_row[k_idx]));
                    acc += term;
                    abs_sum += @abs(term);
                }
                ref_buf[m_idx * n_u + n_idx] = qs.f32ToBf16(@floatCast(acc));
                fl_buf[m_idx * n_u + n_idx] = test_operands.dotFloor(k_u, abs_sum);
            }
        }

        for (orders) |ord| {
            for ([_]*test_operands.Operand{ y1, y2 }) |dst| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, dst.tensor, ord);
                enc.end();
                _ = try cb.commitAndWait();
            }

            try y1.expectSameAs(u16, y2);
            try y1.expectBf16Floors(ref_buf[0 .. m_u * n_u], fl_buf[0 .. m_u * n_u], test_operands.BF16_1ULP_REL);
            try y2.expectBf16Floors(ref_buf[0 .. m_u * n_u], fl_buf[0 .. m_u * n_u], test_operands.BF16_1ULP_REL);
        }
        try case.finish();
    }

    // Batched `bf16GemvWideBatchedMlx` (batch=3, padded b_batch_stride) exercises `tid.z * p.mat_batch_stride`
    // in `qs_bf16_mlx_gemv_nt_wide_bf16`, which 2D `bf16GemmNt` always passes with batch=1.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x7711_8822_9933_bb01 });
        defer case.deinit();
        const db = try case.dims(.{ .B = 3, .M = 4, .N = 32, .K = 64 });
        const B_u: usize = @intCast(db.B);
        const M_u: usize = @intCast(db.M);
        const N_u: usize = @intCast(db.N);
        const K_u: usize = @intCast(db.K);

        const a = try case.input("a", .bfloat16, &.{ db.B, db.M, db.K }, .{ .layout = .default_inner_unit, .stride_align = 4 });
        const b = try case.input("b", .bfloat16, &.{ db.B, db.N, db.K }, .{ .layout = .default_inner_unit, .stride_align = 4 });
        const out = try case.output("out", .bfloat16, &.{ db.B, db.M * db.N }, .{ .layout = .default_inner_unit });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.gemvWideBatchedMlx(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            a.tensor,
            b.tensor,
            out.tensor,
            @intCast(B_u),
            @intCast(M_u),
            @intCast(N_u),
            @intCast(K_u),
            @intCast(a.tensor.strides[1]),
            @intCast(b.tensor.strides[1]),
            a.tensor.strides[0],
            b.tensor.strides[0],
            out.tensor.strides[0],
        );
        enc.end();
        _ = try cb.commitAndWait();

        const a_l = try a.logical(u16);
        const b_l = try b.logical(u16);
        const want = try std.testing.allocator.alloc(u16, B_u * M_u * N_u);
        defer std.testing.allocator.free(want);
        const want_fl = try std.testing.allocator.alloc(f32, B_u * M_u * N_u);
        defer std.testing.allocator.free(want_fl);
        for (0..B_u) |bi| {
            for (0..M_u) |mi| {
                for (0..N_u) |ni| {
                    var acc: f64 = 0.0;
                    var abs_sum: f64 = 0.0;
                    for (0..K_u) |ki| {
                        const term = @as(f64, qs.bf16ToF32(a_l[(bi * M_u + mi) * K_u + ki])) *
                            @as(f64, qs.bf16ToF32(b_l[(bi * N_u + ni) * K_u + ki]));
                        acc += term;
                        abs_sum += @abs(term);
                    }
                    want[(bi * M_u + mi) * N_u + ni] = qs.f32ToBf16(@floatCast(acc));
                    want_fl[(bi * M_u + mi) * N_u + ni] = test_operands.dotFloor(K_u, abs_sum);
                }
            }
        }
        try out.expectBf16Floors(want, want_fl, test_operands.BF16_1ULP_REL);
        try case.finish();
    }
}

test "gpu: Wave 6 bf16GemmNn small-N MoE router shapes (M=4,8 x N=256,512 x K=2048) MathOrder fast_lossless & mlx parity + 0-ULP determinism" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const LS = test_operands.LayoutSpec;

    const K: i32 = 2048;
    const k_u: usize = @intCast(K);
    // Include M=3 (m_len < 4 tail in `qs_bf16_gemm_nn_small_n_bm8`) plus M=4, 8.
    const m_vals = [_]i32{ 3, 4, 8 };
    const n_vals = [_]i32{ 256, 512 };
    const orders = [_]qs.types.MathOrder{ .fast_lossless, .mlx };

    const ref_buf = try std.testing.allocator.alloc(u16, 8 * 512);
    defer std.testing.allocator.free(ref_buf);
    const fl_buf = try std.testing.allocator.alloc(f32, 8 * 512);
    defer std.testing.allocator.free(fl_buf);

    for (m_vals, 0..) |M, mi| {
        const m_u: usize = @intCast(M);
        for (n_vals, 0..) |N, ni| {
            const n_u: usize = @intCast(N);
            var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6611_2233_4455_8899 ^ (@as(u64, mi) << 16) ^ @as(u64, ni) });
            defer case.deinit();
            _ = try case.dims(.{ .M = M, .N = N, .K = K });

            const x = try case.input("x", .bfloat16, &.{ M, K }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nn_contract, .x, .fast_small_n_bm8) });
            const w = try case.input("w", .bfloat16, &.{ K, N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nn_contract, .w, .fast_small_n_bm8) });
            const y1 = try case.output("y1", .bfloat16, &.{ M, N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nn_contract, .y, .fast_small_n_bm8) });
            const y2 = try case.output("y2", .bfloat16, &.{ M, N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nn_contract, .y, .fast_small_n_bm8) });

            const xs = try x.logical(u16);
            const ws = try w.logical(u16);
            for (0..m_u) |m_idx| {
                const x_row = xs[m_idx * k_u ..][0..k_u];
                for (0..n_u) |n_idx| {
                    var acc: f64 = 0.0;
                    var abs_sum: f64 = 0.0;
                    for (0..k_u) |k_idx| {
                        const term = @as(f64, qs.bf16ToF32(x_row[k_idx])) * @as(f64, qs.bf16ToF32(ws[k_idx * n_u + n_idx]));
                        acc += term;
                        abs_sum += @abs(term);
                    }
                    ref_buf[m_idx * n_u + n_idx] = qs.f32ToBf16(@floatCast(acc));
                    fl_buf[m_idx * n_u + n_idx] = test_operands.dotFloor(k_u, abs_sum);
                }
            }

            for (orders) |ord| {
                for ([_]*test_operands.Operand{ y1, y2 }) |dst| {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, dst.tensor, ord);
                    enc.end();
                    _ = try cb.commitAndWait();
                }

                try y1.expectSameAs(u16, y2);
                try y1.expectBf16Floors(ref_buf[0 .. m_u * n_u], fl_buf[0 .. m_u * n_u], test_operands.BF16_1ULP_REL);
                try y2.expectBf16Floors(ref_buf[0 .. m_u * n_u], fl_buf[0 .. m_u * n_u], test_operands.BF16_1ULP_REL);
            }
            try case.finish();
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

    // 1) qs_bf16_gemm_nt_bm8: M=11 (2..15, crosses 2 BM=8 blocks + tail), N=1035 (>1024 skips
    //    small_n_bm8, non-multiple of 8 exercises BN=8 tail), K=168 (K%8==0, 3 passes of k+=64u).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x7710_0001 });
        defer case.deinit();

        const d = try case.dims(.{ .M = 11, .N = 1035, .K = 168 });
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
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, y.tensor, .fast_lossless);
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
        try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, y.tensor, .fast_lossless);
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
        try qs.ops.bf16GemmNn(non_nax_dev, &ctx.pipelines, &enc, x.tensor, w.tensor, y.tensor, .fast_lossless);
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

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x7730_0001 });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    // M=65, N=67, K=135: M>64 & N>64 (not thin NAX), K>2*max(M,N) (split-K needed),
    // so zero-scratch `ops.bf16GemmNt` under MathOrder.mlx dispatches `qs_bf16_mlx_gemv_nt_m1_bf16`
    // even on NAX GPUs, exercising both n_iter=1 (128), leftover=7, and out_row>=N tail (67%4=3).
    const d = try case.dims(.{ .M = 65, .N = 67, .K = 135 });
    const M: usize = @intCast(d.M);
    const N: usize = @intCast(d.N);
    const K: usize = @intCast(d.K);
    try std.testing.expect(qs.mlx_nax_gemm.splitKScratchElemsFor(@intCast(M), @intCast(N), @intCast(K), true) > 0);

    const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .x, .mlx_gemv_m1) });
    const w = try case.input("w", .bfloat16, &.{ d.N, d.K }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .w, .mlx_gemv_m1) });
    const y_g = try case.output("y_g", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .mlx_gemv_m1) });
    // `bf16_gemv_mlx_contract` marks `.out` as `.strided` while `bf16GemvMlxDims` requires unit inner stride.
    const y_ref = try case.output("y_ref", .bfloat16, &.{ d.M, d.N }, .{ .layout = .default_inner_unit });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, y_g.tensor, .mlx);
    try qs.ops.bf16GemvMlx(ctx.dev, &ctx.pipelines, &enc, w.tensor, x.tensor, y_ref.tensor, @intCast(M), @intCast(K), @intCast(N), @intCast(K), @intCast(K), 0, y_ref.tensor.strides[0], false);
    enc.end();
    _ = try cb.commitAndWait();

    // 0-ULP bit-exact against row-by-row `bf16GemvMlx` (which matches Stock MLX 0.33.0 bit-for-bit).
    try y_g.expectSameAs(u16, y_ref);

    // Verify full host f64 matmul with analytical dotFloor so both GPU paths cannot share a bug.
    const xs = try x.logical(u16);
    const ws = try w.logical(u16);
    const want = try std.testing.allocator.alloc(u16, M * N);
    defer std.testing.allocator.free(want);
    const fl = try std.testing.allocator.alloc(f32, M * N);
    defer std.testing.allocator.free(fl);
    for (0..M) |m| {
        for (0..N) |n| {
            var acc: f64 = 0.0;
            var abs_sum: f64 = 0.0;
            for (0..K) |k| {
                const term = @as(f64, qs.bf16ToF32(xs[m * K + k])) * @as(f64, qs.bf16ToF32(ws[n * K + k]));
                acc += term;
                abs_sum += @abs(term);
            }
            want[m * N + n] = qs.f32ToBf16(@floatCast(acc));
            fl[m * N + n] = test_operands.dotFloor(K, abs_sum);
        }
    }
    try y_g.expectBf16Floors(want, fl, test_operands.BF16_1ULP_REL);
    try y_ref.expectBf16Floors(want, fl, test_operands.BF16_1ULP_REL);
    try case.finish();
}

test "gpu: op_contract GEMM/QMM strided inputs return InvalidShape without GPU writes and contiguous controls stay bit-exact" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const LS = test_operands.LayoutSpec;

    // 1. bf16GemmNt: strided x refused on fast_lossless and mlx; contiguous control uses M=14, N=12, K=320
    //    (m_len==8 + m_len==6 tail, K > 256 exercises `w_row + k + 256u` prefetch in `qs_bf16_gemm_nt_small_n_bm8`).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_3701 });
        defer case.deinit();
        const d = try case.dims(.{ .M = 14, .N = 12, .K = 320 });
        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);

        const x_strided = try case.input("x_strided", .bfloat16, &.{ d.M, d.K }, .{ .layout = .default_inner_unit });
        const x_contig = try case.input("x_contig", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .x, .fast_small_n_bm8) });
        const w_nk = try case.input("w_nk", .bfloat16, &.{ d.N, d.K }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .w, .fast_small_n_bm8) });
        const y_bad = try case.scratch("y_bad", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });
        const y_ok_fast = try case.output("y_ok_fast", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });
        const y_ok_mlx = try case.output("y_ok_mlx", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .mlx_gemv_wide) });

        const xc_h = try x_contig.logical(u16);
        const w_h = try w_nk.logical(u16);
        const want = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(want);
        const want_fl = try std.testing.allocator.alloc(f32, M * N);
        defer std.testing.allocator.free(want_fl);
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                var abs_sum: f64 = 0.0;
                for (0..K) |k| {
                    const term = @as(f64, qs.bf16ToF32(xc_h[m * K + k])) * @as(f64, qs.bf16ToF32(w_h[n * K + k]));
                    acc += term;
                    abs_sum += @abs(term);
                }
                want[m * N + n] = qs.f32ToBf16(@floatCast(acc));
                want_fl[m * N + n] = test_operands.dotFloor(K, abs_sum);
            }
        }

        const orders = [2]qs.types.MathOrder{ .fast_lossless, .mlx };
        const outs = [2]*test_operands.Operand{ y_ok_fast, y_ok_mlx };
        for (orders, outs) |ord, y_ok| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_strided.tensor, w_nk.tensor, y_bad.tensor, ord),
            );
            enc.end();
            _ = try cb.commitAndWait();
            for (y_bad.rawBytes()) |b| try std.testing.expectEqual(test_operands.OUTPUT_PAD_BYTE, b);

            var cb_ok = try ctx.beginCommandBuffer(true);
            var enc_ok = try cb_ok.beginCompute();
            try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc_ok, x_contig.tensor, w_nk.tensor, y_ok.tensor, ord);
            enc_ok.end();
            _ = try cb_ok.commitAndWait();
            try y_ok.expectBf16Floors(want, want_fl, test_operands.BF16_1ULP_REL);
        }

        // M=1, N=1 under .mlx routes to bf16DotProductMlx; strided x [1, K] with inner stride 2 must be refused.
        {
            const d1 = try case.dimsAllow(.{ .M1 = 1, .N1 = 1, .K = d.K }, .{ .one = &.{ .M1, .N1 }, .equal = &.{.{ .M1, .N1 }} });
            const w_1k = try case.input("w_1k", .bfloat16, &.{ d1.N1, d1.K }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .w, .mlx_dot) });
            const y_11 = try case.scratch("y_11", .bfloat16, &.{ d1.M1, d1.N1 }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .mlx_dot) });
            const x_m1_backing = try case.input("x_m1_bak", .bfloat16, &.{ d1.M1, d1.K * 2 }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .x, .mlx_dot) });
            var x_m1_strided = x_m1_backing.tensor;
            x_m1_strided.shape[1] = d1.K;
            x_m1_strided.strides[1] = 2;

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_m1_strided, w_1k.tensor, y_11.tensor, .mlx),
            );
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.bf16DotProductMlx(ctx.dev, &ctx.pipelines, &enc, x_m1_strided, w_1k.tensor, y_11.tensor, @intCast(K)),
            );
            enc.end();
            _ = try cb.commitAndWait();
            for (y_11.rawBytes()) |b| try std.testing.expectEqual(test_operands.OUTPUT_PAD_BYTE, b);

            var cb_f = try ctx.beginCommandBuffer(true);
            var enc_f = try cb_f.beginCompute();
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc_f, x_m1_strided, w_nk.tensor, y_bad.tensor, .fast_lossless),
            );
            enc_f.end();
            _ = try cb_f.commitAndWait();
        }
        try case.finish();
    }

    // 2. bf16GemmNn: strided x refused; contiguous control uses M=5, N=12, K=80 (K%8==0, K<128, K%32==16 != 0
    //    so `qs_bf16_gemm_nn_bm8` exercises the K-tail loop `w_col[k * stride_n]` and all 4 tile rows) +
    //    NAX multi-row-tile control (M=36 > 32 -> m_off > 0) + `matmulFusedBatched` with padded `ldd > N`.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_3702 });
        defer case.deinit();
        const d = try case.dims(.{ .M = 5, .N = 12, .K = 80 });
        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);

        const x_strided = try case.input("x_strided", .bfloat16, &.{ d.M, d.K }, .{ .layout = .default_inner_unit });
        const x_contig = try case.input("x_contig", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nn_contract, .x, .fast_bm8) });
        const w_kn = try case.input("w_kn", .bfloat16, &.{ d.K, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nn_contract, .w, .fast_bm8) });
        const y_bad = try case.scratch("y_bad", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nn_contract, .y, .fast_bm8) });
        const y_ok_fast = try case.output("y_ok_fast", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nn_contract, .y, .fast_bm8) });
        const y_ok_mlx = try case.output("y_ok_mlx", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nn_contract, .y, .mlx_nax) });

        const xc_h = try x_contig.logical(u16);
        const w_h = try w_kn.logical(u16);
        const want = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(want);
        const want_fl = try std.testing.allocator.alloc(f32, M * N);
        defer std.testing.allocator.free(want_fl);
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                var abs_sum: f64 = 0.0;
                for (0..K) |k| {
                    const term = @as(f64, qs.bf16ToF32(xc_h[m * K + k])) * @as(f64, qs.bf16ToF32(w_h[k * N + n]));
                    acc += term;
                    abs_sum += @abs(term);
                }
                want[m * N + n] = qs.f32ToBf16(@floatCast(acc));
                want_fl[m * N + n] = test_operands.dotFloor(K, abs_sum);
            }
        }

        const orders = [2]qs.types.MathOrder{ .fast_lossless, .mlx };
        const outs = [2]*test_operands.Operand{ y_ok_fast, y_ok_mlx };
        for (orders, outs) |ord, y_ok| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x_strided.tensor, w_kn.tensor, y_bad.tensor, ord),
            );
            enc.end();
            _ = try cb.commitAndWait();
            for (y_bad.rawBytes()) |b| try std.testing.expectEqual(test_operands.OUTPUT_PAD_BYTE, b);

            var cb_ok = try ctx.beginCommandBuffer(true);
            var enc_ok = try cb_ok.beginCompute();
            try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc_ok, x_contig.tensor, w_kn.tensor, y_ok.tensor, ord);
            enc_ok.end();
            _ = try cb_ok.commitAndWait();
            try y_ok.expectBf16Floors(want, want_fl, test_operands.BF16_1ULP_REL);
        }

        // NAX multi-row-tile (M=132 > BM=128/64/32 -> m_off > 0 in `qs_mlx_nax_gemm_thin.metal:117`
        // AND c_row > 0 in `qs_mlx_nax_gemm_fused.metal:47` across all Apple Silicon SKUs) +
        // `matmulFusedBatched` with padded `ldd > N` (pins `params->ldd`).
        if (ctx.dev.info.supportsNax()) {
            const dn = try case.dims(.{ .M = 132, .N = 40, .K = 64 });
            const Mn: usize = @intCast(dn.M);
            const Nn: usize = @intCast(dn.N);
            const Kn: usize = @intCast(dn.K);
            const xn = try case.input("xn", .bfloat16, &.{ dn.M, dn.K }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nn_contract, .x, .mlx_nax) });
            const wn = try case.input("wn", .bfloat16, &.{ dn.K, dn.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nn_contract, .w, .mlx_nax) });
            const yn = try case.output("yn", .bfloat16, &.{ dn.M, dn.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nn_contract, .y, .mlx_nax) });
            const y_pad = try case.output("y_pad", .bfloat16, &.{ dn.M, dn.N }, .{ .layout = .default_inner_unit, .stride_align = 8 });
            try std.testing.expect(y_pad.tensor.strides[0] > dn.N);

            var cb_n = try ctx.beginCommandBuffer(true);
            var enc_n = try cb_n.beginCompute();
            try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc_n, xn.tensor, wn.tensor, yn.tensor, .mlx);
            try qs.mlx_nax_gemm.matmulFusedBatched(
                ctx.dev,
                &ctx.pipelines,
                &enc_n,
                xn.tensor,
                wn.tensor,
                y_pad.tensor,
                1,
                @intCast(Mn),
                @intCast(Nn),
                @intCast(Kn),
                @intCast(Kn),
                @intCast(Nn),
                @intCast(y_pad.tensor.strides[0]),
                0,
                0,
                0,
                false,
                .mlx,
            );
            enc_n.end();
            _ = try cb_n.commitAndWait();

            const xn_l = try xn.logical(u16);
            const wn_l = try wn.logical(u16);
            const want_n = try std.testing.allocator.alloc(u16, Mn * Nn);
            defer std.testing.allocator.free(want_n);
            const want_n_fl = try std.testing.allocator.alloc(f32, Mn * Nn);
            defer std.testing.allocator.free(want_n_fl);
            for (0..Mn) |m| {
                for (0..Nn) |n| {
                    var acc: f64 = 0.0;
                    var abs_sum: f64 = 0.0;
                    for (0..Kn) |k| {
                        const term = @as(f64, qs.bf16ToF32(xn_l[m * Kn + k])) * @as(f64, qs.bf16ToF32(wn_l[k * Nn + n]));
                        acc += term;
                        abs_sum += @abs(term);
                    }
                    want_n[m * Nn + n] = qs.f32ToBf16(@floatCast(acc));
                    want_n_fl[m * Nn + n] = test_operands.dotFloor(Kn, abs_sum);
                }
            }
            try yn.expectBf16Floors(want_n, want_n_fl, test_operands.BF16_1ULP_REL);
            try y_pad.expectBf16Floors(want_n, want_n_fl, test_operands.BF16_1ULP_REL);
        }
        try case.finish();
    }

    // 3. q4G64GemmWithScratch & q2G64GemmWithScratch: strided x refused; contiguous controls use
    //    seeded per-row/per-group scales & biases across K=128 (2 groups -> pins `scales + n*ng64`
    //    and `scales + out_row*in_vec_size_g` in both fast_lossless and MLX Q4/Q2 paths).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_3703 });
        defer case.deinit();
        const d = try case.dims(.{ .M = 3, .N = 12, .K = 128, .KW4 = 16, .KW2 = 8, .NG = 2 });
        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);
        const NG: usize = @intCast(d.NG);

        var sc_rng = test_operands.Rng.init(0x5d9a_3799);
        const sc_host = try std.testing.allocator.alloc(u16, N * NG);
        defer std.testing.allocator.free(sc_host);
        for (sc_host) |*v| v.* = qs.f32ToBf16(0.05 + (sc_rng.nextUnitF32() + 1.0) * 0.20);

        const x_strided = try case.input("x_strided", .bfloat16, &.{ d.M, d.K }, .{ .layout = .default_inner_unit });
        const x_contig = try case.input("x_contig", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .x, .fast_bm4) });
        const w_q4 = try case.input("w_q4", .uint32, &.{ d.N, d.KW4 }, .{ .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .w_q, .fast_bm4) });
        const w_q2 = try case.input("w_q2", .uint32, &.{ d.N, d.KW2 }, .{ .layout = LS.fromContract(qs.ops.q2_g64_gemm_contract, .w_q, .fast_bm4) });
        const scales = try case.input("scales", .bfloat16, &.{ d.N, d.NG }, .{
            .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .scales, .fast_bm4),
            .set = .{ .literal_u16 = sc_host },
        });
        const biases = try case.input("biases", .bfloat16, &.{ d.N, d.NG }, .{
            .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .biases, .fast_bm4),
        });
        const y_bad = try case.scratch("y_bad", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .y, .fast_bm4) });
        const y_q4_fast = try case.output("y_q4_fast", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .y, .fast_bm4) });
        const y_q4_mlx = try case.output("y_q4_mlx", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .y, .mlx_qmm) });
        const y_q2_fast = try case.output("y_q2_fast", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ops.q2_g64_gemm_contract, .y, .fast_bm4) });
        const y_q2_mlx = try case.output("y_q2_mlx", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ops.q2_g64_gemm_contract, .y, .mlx_qmm) });

        const d1 = try case.dimsAllow(.{ .M1 = 1, .K = d.K }, .{ .one = &.{.M1} });
        const x_m1_bak = try case.input("x_m1_bak", .bfloat16, &.{ d1.M1, d.K * 2 }, .{ .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .x, .fast_base) });
        var x_m1_strided = x_m1_bak.tensor;
        x_m1_strided.shape[1] = d.K;
        x_m1_strided.strides[1] = 2;

        const xc_h = try x_contig.logical(u16);
        const w4_h = try w_q4.logical(u32);
        const w2_h = try w_q2.logical(u32);
        const sc_h = try scales.logical(u16);
        const bi_h = try biases.logical(u16);

        const want_q4 = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(want_q4);
        const fl_q4 = try std.testing.allocator.alloc(f32, M * N);
        defer std.testing.allocator.free(fl_q4);
        const want_q2 = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(want_q2);
        const fl_q2 = try std.testing.allocator.alloc(f32, M * N);
        defer std.testing.allocator.free(fl_q2);
        for (0..M) |m| {
            for (0..N) |n| {
                var acc4: f64 = 0.0;
                var abs4: f64 = 0.0;
                var acc2: f64 = 0.0;
                var abs2: f64 = 0.0;
                for (0..K) |k| {
                    const g = k / 64;
                    const s: f64 = qs.bf16ToF32(sc_h[n * NG + g]);
                    const b: f64 = qs.bf16ToF32(bi_h[n * NG + g]);
                    const xv: f64 = qs.bf16ToF32(xc_h[m * K + k]);
                    const q4: f64 = @floatFromInt((w4_h[n * (K / 8) + (k / 8)] >> @intCast((k % 8) * 4)) & 0xF);
                    const q2: f64 = @floatFromInt((w2_h[n * (K / 16) + (k / 16)] >> @intCast((k % 16) * 2)) & 0x3);
                    const t4 = xv * (q4 * s + b);
                    const t2 = xv * (q2 * s + b);
                    acc4 += t4;
                    abs4 += @abs(t4);
                    acc2 += t2;
                    abs2 += @abs(t2);
                }
                want_q4[m * N + n] = qs.f32ToBf16(@floatCast(acc4));
                fl_q4[m * N + n] = test_operands.dotFloor(K, abs4);
                want_q2[m * N + n] = qs.f32ToBf16(@floatCast(acc2));
                fl_q2[m * N + n] = test_operands.dotFloor(K, abs2);
            }
        }

        const orders = [2]qs.types.MathOrder{ .fast_lossless, .mlx };
        const q4_outs = [2]*test_operands.Operand{ y_q4_fast, y_q4_mlx };
        const q2_outs = [2]*test_operands.Operand{ y_q2_fast, y_q2_mlx };
        for (orders, q4_outs, q2_outs) |ord, yq4, yq2| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc, x_strided.tensor, w_q4.tensor, scales.tensor, biases.tensor, y_bad.tensor, null, ord),
            );
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc, x_m1_strided, w_q4.tensor, scales.tensor, biases.tensor, y_bad.tensor, null, ord),
            );
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.q2G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc, x_strided.tensor, w_q2.tensor, scales.tensor, biases.tensor, y_bad.tensor, null, ord),
            );
            enc.end();
            _ = try cb.commitAndWait();
            for (y_bad.rawBytes()) |b| try std.testing.expectEqual(test_operands.OUTPUT_PAD_BYTE, b);

            var cb_ok = try ctx.beginCommandBuffer(true);
            var enc_ok = try cb_ok.beginCompute();
            try qs.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc_ok, x_contig.tensor, w_q4.tensor, scales.tensor, biases.tensor, yq4.tensor, null, ord);
            try qs.ops.q2G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc_ok, x_contig.tensor, w_q2.tensor, scales.tensor, biases.tensor, yq2.tensor, null, ord);
            enc_ok.end();
            _ = try cb_ok.commitAndWait();
            try yq4.expectBf16Floors(want_q4, fl_q4, test_operands.BF16_1ULP_REL);
            try yq2.expectBf16Floors(want_q2, fl_q2, test_operands.BF16_1ULP_REL);
        }
        try case.finish();
    }

    // 4. bf16GemvMlx & bf16GemvWideBatchedMlx: raw-stride OOB batch_stride / ld refused without GPU writes,
    //    plus valid padded-`mat_ld` (`ld_b > K`, `batch = 2`, `N = 16`) control pinning `p.mat_ld` and `p.mat_batch_stride`.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_3704 });
        defer case.deinit();
        const d = try case.dims(.{ .B = 2, .M = 3, .N = 16, .K = 64 });
        const B_u: usize = @intCast(d.B);
        const M_u: usize = @intCast(d.M);
        const N_u: usize = @intCast(d.N);
        const K_u: usize = @intCast(d.K);

        const a_small = try case.input("a_small", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .x, .mlx_gemv_wide) });
        const b_small = try case.input("b_small", .bfloat16, &.{ d.N, d.K }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .w, .mlx_gemv_wide) });
        const y_bad = try case.scratch("y_bad", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .mlx_gemv_wide) });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ops.gemvWideBatchedMlx(ctx.dev, &ctx.pipelines, &enc, a_small.tensor, b_small.tensor, y_bad.tensor, 2, @intCast(M_u), @intCast(N_u), @intCast(K_u), @intCast(K_u), @intCast(K_u), 1024, 0, @intCast(M_u * N_u)),
        );
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ops.bf16GemvMlx(ctx.dev, &ctx.pipelines, &enc, b_small.tensor, a_small.tensor, y_bad.tensor, 1, @intCast(K_u), @intCast(N_u), 256, 0, 0, 0, false),
        );
        enc.end();
        _ = try cb.commitAndWait();
        for (y_bad.rawBytes()) |b| try std.testing.expectEqual(test_operands.OUTPUT_PAD_BYTE, b);

        // Positive padded-`mat_ld` control (`b.strides[1] > K`, `b.strides[0] > N * b.strides[1]`, poisoned input pads).
        const a_pad = try case.input("a_pad", .bfloat16, &.{ d.B, d.M, d.K }, .{ .layout = .default_inner_unit, .stride_align = 4 });
        const b_pad = try case.input("b_pad", .bfloat16, &.{ d.B, d.N, d.K }, .{ .layout = .default_inner_unit, .stride_align = 4 });
        try std.testing.expect(b_pad.tensor.strides[1] > d.K);
        const y_pad = try case.output("y_pad", .bfloat16, &.{ d.B, d.M * d.N }, .{ .layout = .default_inner_unit });

        var cb_ok = try ctx.beginCommandBuffer(true);
        var enc_ok = try cb_ok.beginCompute();
        try qs.ops.gemvWideBatchedMlx(
            ctx.dev,
            &ctx.pipelines,
            &enc_ok,
            a_pad.tensor,
            b_pad.tensor,
            y_pad.tensor,
            @intCast(B_u),
            @intCast(M_u),
            @intCast(N_u),
            @intCast(K_u),
            @intCast(a_pad.tensor.strides[1]),
            @intCast(b_pad.tensor.strides[1]),
            a_pad.tensor.strides[0],
            b_pad.tensor.strides[0],
            y_pad.tensor.strides[0],
        );
        enc_ok.end();
        _ = try cb_ok.commitAndWait();

        const al = try a_pad.logical(u16);
        const bl = try b_pad.logical(u16);
        const want = try std.testing.allocator.alloc(u16, B_u * M_u * N_u);
        defer std.testing.allocator.free(want);
        const want_fl = try std.testing.allocator.alloc(f32, B_u * M_u * N_u);
        defer std.testing.allocator.free(want_fl);
        for (0..B_u) |bi| {
            for (0..M_u) |mi| {
                for (0..N_u) |ni| {
                    var acc: f64 = 0.0;
                    var abs_sum: f64 = 0.0;
                    for (0..K_u) |ki| {
                        const term = @as(f64, qs.bf16ToF32(al[(bi * M_u + mi) * K_u + ki])) *
                            @as(f64, qs.bf16ToF32(bl[(bi * N_u + ni) * K_u + ki]));
                        acc += term;
                        abs_sum += @abs(term);
                    }
                    want[(bi * M_u + mi) * N_u + ni] = qs.f32ToBf16(@floatCast(acc));
                    want_fl[(bi * M_u + mi) * N_u + ni] = test_operands.dotFloor(K_u, abs_sum);
                }
            }
        }
        try y_pad.expectBf16Floors(want, want_fl, test_operands.BF16_1ULP_REL);
        try case.finish();
    }

    // 5. ext.llm.quantLinear: strided x refused across bf16_nt, bf16_nn, and q4_g64_affine.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_3705 });
        defer case.deinit();
        const d = try case.dims(.{ .M = 3, .N = 8, .K = 128, .KW = 16, .NG = 2 });
        const x_strided = try case.input("x_strided", .bfloat16, &.{ d.M, d.K }, .{ .layout = .default_inner_unit });
        const w_nt = try case.input("w_nt", .bfloat16, &.{ d.N, d.K }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .w, .fast_bm8) });
        const w_nn = try case.input("w_nn", .bfloat16, &.{ d.K, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nn_contract, .w, .fast_bm8) });
        const w_q4 = try case.input("w_q4", .uint32, &.{ d.N, d.KW }, .{ .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .w_q, .fast_bm4) });
        const scales = try case.input("scales", .bfloat16, &.{ d.N, d.NG }, .{ .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .scales, .fast_bm4) });
        const biases = try case.input("biases", .bfloat16, &.{ d.N, d.NG }, .{ .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .biases, .fast_bm4) });
        const y_bad = try case.scratch("y_bad", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .fast_bm8) });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ext.llm.quantLinear(ctx.dev, &ctx.pipelines, &enc, x_strided.tensor, .{ .format = .bf16_nt, .weight = w_nt.tensor }, y_bad.tensor, .fast_lossless),
        );
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ext.llm.quantLinear(ctx.dev, &ctx.pipelines, &enc, x_strided.tensor, .{ .format = .bf16_nn, .weight = w_nn.tensor }, y_bad.tensor, .fast_lossless),
        );
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ext.llm.quantLinear(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                x_strided.tensor,
                .{ .format = .q4_g64_affine, .weight = w_q4.tensor, .scales = scales.tensor, .biases = biases.tensor },
                y_bad.tensor,
                .fast_lossless,
            ),
        );
        enc.end();
        _ = try cb.commitAndWait();
        for (y_bad.rawBytes()) |b| try std.testing.expectEqual(test_operands.OUTPUT_PAD_BYTE, b);
        try case.finish();
    }

    // 6. ext.llm.rmsNormResidual & ext.llm.gdnStep live GPU strided-view regression checks + full CPU-ref controls.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_2c01 });
        defer case.deinit();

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
    const dt_tag: u8 = @backingInt(dt);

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

test "gpu: #667 qs_elem_matmul qs_interval_mm segmented matmul 0-ULP" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // Case 1: f32 A[5,11], B[11,7], segments[2,2,2] covering prefix, interior, clamped end>K, empty.
    // Non-dyadic seeded inputs ensure forward K summation order is observable.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x2026_0011 });
        defer case.deinit();
        const M: usize = 5;
        const K: usize = 11;
        const N: usize = 7;
        var rng = test_operands.Rng.init(0x2026_beef_0011_2233);
        var a_data: [M * K]f32 = undefined;
        var b_data: [K * N]f32 = undefined;
        for (&a_data) |*v| v.* = rngRange(&rng, -1.7, 1.7);
        for (&b_data) |*v| v.* = rngRange(&rng, -1.7, 1.7);
        const seg_data = [_]u32{ 0, 4, 3, 9, 7, 15, 6, 6 };
        const sh_out = [_]c_int{ 2, 2, M, N };

        const a_op = try case.mlxInput("a", .float32, &.{ M, K }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &a_data },
        });
        const b_op = try case.mlxInput("b", .float32, &.{ K, N }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &b_data },
        });
        const seg_op = try case.mlxInput("seg", .uint32, &.{ 2, 2, 2 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = &seg_data },
        });

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_segmented_mm(&out, a_op.mlx_arr.?, b_op.mlx_arr.?, seg_op.mlx_arr.?, s));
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
        try case.finish();
    }

    // Case 2: bf16 output promotion via finishFloat + i32 segment bounds.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x2026_0022 });
        defer case.deinit();
        const M: usize = 3;
        const K: usize = 9;
        const N: usize = 5;
        var rng = test_operands.Rng.init(0x2026_beef_4455_6677);
        var a_bf16: [M * K]u16 = undefined;
        var b_bf16: [K * N]u16 = undefined;
        for (&a_bf16) |*v| v.* = qs.f32ToBf16(rngRange(&rng, -1.7, 1.7));
        for (&b_bf16) |*v| v.* = qs.f32ToBf16(rngRange(&rng, -1.7, 1.7));
        const seg_i32 = [_]i32{ 1, 6, 4, 12 };
        const sh_out = [_]c_int{ 2, M, N };

        const a_op = try case.mlxInput("a", .bfloat16, &.{ M, K }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &a_bf16 },
        });
        const b_op = try case.mlxInput("b", .bfloat16, &.{ K, N }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &b_bf16 },
        });
        const seg_op = try case.mlxInput("seg", .int32, &.{ 2, 2 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i32 = &seg_i32 },
        });

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_segmented_mm(&out, a_op.mlx_arr.?, b_op.mlx_arr.?, seg_op.mlx_arr.?, s));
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
        try case.finish();
    }
}

test "gpu: #667 qs_elem_matmul qs_mask_mm block-masked matmul bs=32/64 0-ULP" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // Case 1: bs=32, batch=2, M=35, N=37, K=36 (2x2x2 non-multiple blocks), all 3 masks active
    // with non-dyadic float weights and NaN planted in every zero-masked block to prove zero-skip
    // and `(a*l)*(b*r)` product grouping + forward K summation order.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x9988_0001 });
        defer case.deinit();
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

        var rng = test_operands.Rng.init(0x9988_7766_5544_3321);
        for (a_data) |*v| v.* = rngRange(&rng, -1.7, 1.7);
        for (b_data) |*v| v.* = rngRange(&rng, -1.7, 1.7);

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

        const sh_out = [_]c_int{ B, M, N };

        const a_op = try case.mlxInput("a", .float32, &.{ B, M, K }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = a_data },
        });
        const b_op = try case.mlxInput("b", .float32, &.{ B, K, N }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = b_data },
        });
        const om_op = try case.mlxInput("om", .float32, &.{ B, BM, BN }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &om_data },
        });
        const lm_op = try case.mlxInput("lm", .float32, &.{ B, BM, BK }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &lm_data },
        });
        const rm_op = try case.mlxInput("rm", .float32, &.{ B, BK, BN }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &rm_data },
        });

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_block_masked_mm(&out, a_op.mlx_arr.?, b_op.mlx_arr.?, @intCast(BS), om_op.mlx_arr.?, lm_op.mlx_arr.?, rm_op.mlx_arr.?, s));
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
        try case.finish();
    }

    // Case 2: bs=64, 2D bf16, partial masks (only left mask active; outmask/right empty -> p[4]=0, p[6]=0).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1122_0002 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
        const M: usize = 5;
        const N: usize = 7;
        const K: usize = 68;
        const BS: usize = 64;
        var rng = test_operands.Rng.init(0x1122_3344_5566_7789);
        var a_bf16: [M * K]u16 = undefined;
        var b_bf16: [K * N]u16 = undefined;
        for (&a_bf16) |*v| v.* = qs.f32ToBf16(rngRange(&rng, -1.7, 1.7));
        for (&b_bf16) |*v| v.* = qs.f32ToBf16(rngRange(&rng, -1.7, 1.7));
        const lm_data = [_]f32{ 0.7, -1.3 };
        const sh_out = [_]c_int{ M, N };

        const a_op = try case.mlxInput("a", .bfloat16, &.{ M, K }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &a_bf16 },
        });
        const b_op = try case.mlxInput("b", .bfloat16, &.{ K, N }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &b_bf16 },
        });
        const lm_op = try case.mlxInput("lm", .float32, &.{ 1, 2 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &lm_data },
        });
        const empty = m.mlx_array_new();
        defer _ = m.mlx_array_free(empty);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_block_masked_mm(&out, a_op.mlx_arr.?, b_op.mlx_arr.?, @intCast(BS), empty, lm_op.mlx_arr.?, empty, s));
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
        try case.finish();
    }
}

test "gpu: #667 qs_elem_matmul qs_qq_groups and qs_qq_dot nvfp4/mxfp4/mxfp8 + gather 0-ULP" {
    // Host-dependent @llvm.fmuladd.f32 contraction in JIT-compiled qs_qq_dot (qs_elem_nn_sdpa.qk.hpp)
    // causes 2-ULP drift against the CPU @mulAdd reference on non-M5 / Apple Paravirtual GPUs.
    // Owning issue: #667 (introduced in #854). Listed in scripts/abi/parity-host-dependent.tsv
    // (kind=gpu_test); removed once qs_qq_* parity runs against stock MLX 0.33.0 on every runner (#544).
    {
        var dev = qs.Device.initBackend(.metal) catch |err| return handleMissingDevice(err);
        defer dev.deinit();
        try common.requireRecordedHostFamily(
            dev.info,
            "gpu_tests.matmul.test.gpu: #667 qs_elem_matmul qs_qq_groups and qs_qq_dot nvfp4/mxfp4/mxfp8 + gather 0-ULP",
        );
    }

    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const empty = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // Case A: nvfp4 mlx_qqmm (bf16, pre-quantized RHS + non-dyadic global scales gx/gw, zero LHS group)
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0xaaaa_0001 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
        const M: usize = 3;
        const N: usize = 5;
        const K: usize = 32;
        var rng = test_operands.Rng.init(0xaaaa_bbbb_cccc_0001);
        var a_bf16: [M * K]u16 = undefined;
        var a_f32: [M * K]f32 = undefined;
        for (0..M) |mi| {
            for (0..K) |j| {
                const v: f32 = if (mi == 1 and j < 16)
                    0.0
                else
                    rngRange(&rng, -3.7, 3.7);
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
        const sh_out = [_]c_int{ M, N };

        const a_op = try case.mlxInput("a", .bfloat16, &.{ M, K }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &a_bf16 },
        });
        const w_op = try case.mlxInput("w", .uint32, &.{ N, K / 8 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = &w_u32 },
        });
        const sc_op = try case.mlxInput("sc", .uint8, &.{ N, K / 16 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = &sc_u8 },
        });
        const gx_op = try case.mlxInput("gx", .float32, &.{1}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &gx_val },
        });
        const gw_op = try case.mlxInput("gw", .float32, &.{1}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &gw_val },
        });

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(
            @as(c_int, 0),
            m.mlx_qqmm(&out, a_op.mlx_arr.?, w_op.mlx_arr.?, sc_op.mlx_arr.?, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", gx_op.mlx_arr.?, gw_op.mlx_arr.?, s),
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
        try case.finish();
    }

    // Case B: mxfp4 mlx_qqmm (f16, float LHS + float RHS, size=32, bits=4, no global scales)
    // Group (mi=0, j=0..31) has max=6.0 -> raw=1.0 -> scale=1.0, so exact FP4 ties-to-even midpoints are hit.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0xaaaa_0002 });
        defer case.deinit();
        const M: usize = 2;
        const N: usize = 4;
        const K: usize = 64;
        var rng = test_operands.Rng.init(0xaaaa_bbbb_cccc_0002);
        var a_f16: [M * K]f16 = undefined;
        var w_f16: [N * K]f16 = undefined;
        var a_f32: [M * K]f32 = undefined;
        var w_f32: [N * K]f32 = undefined;
        const fp4_ties = [_]f32{ 6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 4.25 };
        for (0..M) |mi| {
            for (0..K) |j| {
                const raw_v: f32 = if (mi == 0 and j < fp4_ties.len) fp4_ties[j] else rngRange(&rng, -3.5, 3.5);
                const v: f16 = @floatCast(raw_v);
                a_f16[mi * K + j] = v;
                a_f32[mi * K + j] = @floatCast(v);
            }
        }
        for (0..N * K) |i| {
            const v: f16 = @floatCast(rngRange(&rng, -2.7, 2.7));
            w_f16[i] = v;
            w_f32[i] = @floatCast(v);
        }
        const sh_out = [_]c_int{ M, N };

        const a_op = try case.mlxInput("a", .float16, &.{ M, K }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = @ptrCast(&a_f16) },
        });
        const w_op = try case.mlxInput("w", .float16, &.{ N, K }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = @ptrCast(&w_f16) },
        });

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(
            @as(c_int, 0),
            m.mlx_qqmm(&out, a_op.mlx_arr.?, w_op.mlx_arr.?, empty, m.mlx_optional_int.some(32), m.mlx_optional_int.some(4), "mxfp4", empty, empty, s),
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
        try case.finish();
    }

    // Case C: mxfp8 mlx_qqmm (f32, float LHS + pre-quantized RHS):
    // - Non-dyadic seeded LHS exposes qs_qq_dot forward K summation order.
    // - Row 1 group 0 (j=0..31) is all zeros, directly guarding `scale == 0.f ? 0.f :` for bits==8.
    // - Group 1 (j=32..63) has strictly positive LHS and strictly positive E4M3 RHS codes on ni==2
    //   where sc_u8[2,1]==255, so dropping `scales[id]==255?NAN` yields +inf instead of NaN.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0xaaaa_0003 });
        defer case.deinit();
        const M: usize = 2;
        const N: usize = 3;
        const K: usize = 64;
        var rng = test_operands.Rng.init(0xaaaa_bbbb_cccc_0003);
        var a_f32: [M * K]f32 = undefined;
        for (0..M) |mi| {
            for (0..K) |j| {
                a_f32[mi * K + j] = if (mi == 1 and j < 32)
                    0.0
                else if (mi == 0 and j == 0)
                    1.0
                else if (j >= 32)
                    rngRange(&rng, 0.5, 1.5)
                else
                    rngRange(&rng, -1.0, 1.0);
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
        const sh_out = [_]c_int{ M, N };

        const a_op = try case.mlxInput("a", .float32, &.{ M, K }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &a_f32 },
        });
        const w_op = try case.mlxInput("w", .uint32, &.{ N, K / 4 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = &w_u32 },
        });
        const sc_op = try case.mlxInput("sc", .uint8, &.{ N, K / 32 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = &sc_u8 },
        });

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(
            @as(c_int, 0),
            m.mlx_qqmm(&out, a_op.mlx_arr.?, w_op.mlx_arr.?, sc_op.mlx_arr.?, m.mlx_optional_int.some(32), m.mlx_optional_int.some(8), "mxfp8", empty, empty, s),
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
        try case.finish();
    }

    // Case D: mlx_gather_qqmm (nvfp4, f32, permuted lhs/rhs batch indices + both l>=p[4] and r>=p[5] OOB -> NaN)
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0xaaaa_0004 });
        defer case.deinit();
        const LB: usize = 2;
        const RB: usize = 3;
        const G: usize = 5;
        const M: usize = 2;
        const N: usize = 4;
        const K: usize = 16;
        var rng = test_operands.Rng.init(0xaaaa_bbbb_cccc_0004);
        var a_f32: [LB * M * K]f32 = undefined;
        var w_f32: [RB * N * K]f32 = undefined;
        for (&a_f32) |*v| v.* = rngRange(&rng, -2.3, 2.3);
        for (&w_f32) |*v| v.* = rngRange(&rng, -2.3, 2.3);
        const li_data = [_]u32{ 1, 0, 1, 2, 0 }; // group 3: l=2 >= LB=2 -> NaN
        const ri_data = [_]u32{ 2, 1, 0, 1, 3 }; // group 4: r=3 >= RB=3 -> NaN

        const sh_out = [_]c_int{ G, M, N };

        const a_op = try case.mlxInput("a", .float32, &.{ LB, M, K }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &a_f32 },
        });
        const w_op = try case.mlxInput("w", .float32, &.{ RB, N, K }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &w_f32 },
        });
        const li_op = try case.mlxInput("li", .uint32, &.{G}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = &li_data },
        });
        const ri_op = try case.mlxInput("ri", .uint32, &.{G}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = &ri_data },
        });

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(
            @as(c_int, 0),
            m.mlx_gather_qqmm(&out, a_op.mlx_arr.?, w_op.mlx_arr.?, empty, li_op.mlx_arr.?, ri_op.mlx_arr.?, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", empty, empty, false, s),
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
        try case.finish();
    }
}

test "gpu: #1369 mlx_addmm adds the right elements of a column c sliced from a wider array" {
    // MLX 0.33.0 steps through this c by its last stride, 1 instead of 3 (`matmul.cpp:1408`), so
    // the expected values come from the CPU. All values are small integers: no rounding, no order.
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1369_0001 });
    defer case.deinit();
    const rows = 5;
    const inner = 7;
    const wide = 3;
    _ = try case.dimsAllow(.{ .rows = rows, .inner = inner, .wide = wide, .column = 1 }, .{ .one = &.{.column} });
    var a_data: [rows * inner]f32 = undefined;
    var b_data: [inner]f32 = undefined;
    var c_data: [rows * wide]f32 = undefined;
    for (&a_data, 0..) |*v, i| v.* = @floatFromInt(i % 11);
    for (&b_data, 0..) |*v, i| v.* = @floatFromInt(i + 1);
    for (&c_data, 0..) |*v, i| v.* = @floatFromInt(100 * (i + 1));
    const a = (try case.mlxInput("a", .float32, &.{ rows, inner }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &a_data } })).mlx_arr.?;
    const b = (try case.mlxInput("b", .float32, &.{ inner, 1 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &b_data } })).mlx_arr.?;
    const c_wide = (try case.mlxInput("c_wide", .float32, &.{ rows, wide }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &c_data } })).mlx_arr.?;
    var c = m.mlx_array_new();
    defer _ = m.mlx_array_free(c);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&c, c_wide, &[_]c_int{ 0, 1 }, 2, &[_]c_int{ rows, 2 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    for ([_]m.mlx_dtype{ .float32, .float16, .bfloat16 }) |dt| {
        var at = m.mlx_array_new();
        defer _ = m.mlx_array_free(at);
        var ct = m.mlx_array_new();
        defer _ = m.mlx_array_free(ct);
        var bt = m.mlx_array_new();
        defer _ = m.mlx_array_free(bt);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&at, a, dt, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&bt, b, dt, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&ct, c, dt, s));
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_addmm(&y, if (dt == .float32) c else ct, at, bt, 1.0, 1.0, s));
        var y32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(y32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&y32, y, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y32));
        const got = m.mlx_array_data_float32(y32).?;
        for (0..rows) |i| {
            var want: f32 = c_data[i * wide + 1];
            for (0..inner) |k| want += a_data[i * inner + k] * b_data[k];
            // bf16 has 8 significant bits, so its result is `want` rounded once.
            if (dt == .bfloat16) {
                try std.testing.expectApproxEqRel(want, got[i], 1.0 / 128.0);
            } else {
                try std.testing.expectEqual(want, got[i]);
            }
        }
    }
    try case.finish();
}

test "gpu: #579 f32 mlx_matmul of a strided view of a keeps its batch stride" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const cases = [_]struct { B: i32, M: i32, K: i32, N: i32, shared_b: bool }{
        // Shared b: the batch folds into 32 rows, too many for gemv_wide, so steel_gemm.
        .{ .B = 2, .M = 16, .K = 8, .N = 8, .shared_b = true },
        // K is not a multiple of 4, so not gemv_wide; the batch folds into 2 rows of steel_gemm.
        .{ .B = 2, .M = 1, .K = 6, .N = 8, .shared_b = true },
        // One row against its own b in each batch: gemv.
        .{ .B = 2, .M = 1, .K = 6, .N = 8, .shared_b = false },
    };
    inline for (cases, 0..) |tc, ci| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5790_0001 + @as(u64, ci) });
        defer case.deinit();

        const b_batches_i32: i32 = if (tc.shared_b) 1 else tc.B;
        const d = try case.dimsAllow(
            .{ .B = tc.B, .M = tc.M, .K = tc.K, .K2 = 2 * tc.K, .N = tc.N, .BB = b_batches_i32 },
            comptime switch (ci) {
                0 => .{ .one = &.{.BB}, .equal = &.{ .{ .M, .K2 }, .{ .K, .N } } },
                1 => .{ .one = &.{ .M, .BB }, .equal = &.{.{ .M, .BB }} },
                else => .{ .one = &.{.M}, .equal = &.{.{ .B, .BB }} },
            },
        );
        const B: usize = @intCast(d.B);
        const M: usize = @intCast(d.M);
        const K: usize = @intCast(d.K);
        const K2: usize = @intCast(d.K2);
        const N: usize = @intCast(d.N);
        const b_batches: usize = @intCast(d.BB);

        const a_buf = try std.testing.allocator.alloc(f32, B * M * K2);
        defer std.testing.allocator.free(a_buf);
        for (0..B) |bi| {
            for (0..M) |mi| {
                for (0..K2) |ki| {
                    const idx = (bi * M + mi) * K2 + ki;
                    // Distinct small integers per batch/row/col so any wrong batch stride fails immediately.
                    a_buf[idx] = if (ki % 2 == 0)
                        @floatFromInt(@as(i32, @intCast(((bi + 1) * 7 + mi * 3 + (ki / 2)) % 11)) - 5)
                    else
                        999.0;
                }
            }
        }
        const b_buf = try std.testing.allocator.alloc(f32, b_batches * N * K);
        defer std.testing.allocator.free(b_buf);
        for (0..b_batches) |bi| {
            for (0..N) |ni| {
                for (0..K) |ki| {
                    const idx = (bi * N + ni) * K + ki;
                    b_buf[idx] = @floatFromInt(@as(i32, @intCast(((bi + 2) * 5 + ni * 2 + ki) % 7)) - 3);
                }
            }
        }

        const a_raw_op = try case.mlxInput("a_raw", .float32, &.{ d.B, d.M, d.K2 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = a_buf },
        });
        const a_raw = a_raw_op.mlx_arr.?;
        var a_view = m.mlx_array_new();
        defer _ = m.mlx_array_free(a_view);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(
            &a_view,
            a_raw,
            &[_]c_int{ 0, 0, 0 },
            3,
            &[_]c_int{ d.B, d.M, d.K2 },
            3,
            &[_]c_int{ 1, 1, 2 },
            3,
            s,
        ));

        const b_raw_op = try case.mlxInput("b_raw", .float32, &.{ d.BB, d.N, d.K }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = b_buf },
        });
        const b_raw = b_raw_op.mlx_arr.?;
        var b_t = m.mlx_array_new();
        defer _ = m.mlx_array_free(b_t);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&b_t, b_raw, &[_]c_int{ 0, 2, 1 }, 3, s));

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&out, a_view, b_t, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));

        const got = m.mlx_array_data_float32(out).?;
        for (0..B) |bi| {
            const b_bi: usize = if (tc.shared_b) 0 else bi;
            for (0..M) |mi| {
                for (0..N) |ni| {
                    var acc: f32 = 0.0;
                    for (0..K) |ki| {
                        const av = a_buf[(bi * M + mi) * K2 + 2 * ki];
                        const bv = b_buf[(b_bi * N + ni) * K + ki];
                        acc += av * bv;
                    }
                    const oidx = (bi * M + mi) * N + ni;
                    try std.testing.expectEqual(acc, got[oidx]);
                }
            }
        }
        try case.finish();
    }
}

fn decodeE8M0Scale(e: u8) f64 {
    return std.math.ldexp(@as(f64, 1.0), @as(i32, e) - 127);
}

fn decodeFp4E2M1(nib: u4) f64 {
    const mag = [8]f64{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    const v = mag[nib & 7];
    return if ((nib & 8) != 0) -v else v;
}

fn decodeFp8E4M3(b: u8) f64 {
    const sign: f64 = if ((b & 0x80) != 0) -1.0 else 1.0;
    const exp: i32 = @intCast((b >> 3) & 0xf);
    const mant: u32 = b & 0x7;
    if (exp == 0) return sign * std.math.ldexp(@as(f64, @floatFromInt(mant)) / 8.0, -6);
    return sign * std.math.ldexp(1.0 + @as(f64, @floatFromInt(mant)) / 8.0, exp - 7);
}

test "gpu: #1000 non-NAX Stock MLX fp_quantized mxfp8/mxfp4 quantized_matmul (all 10 routes + #1000 shapes)" {
    const sr = qs.mlx.stock_route;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const CaseSpec = struct {
        mode: sr.QuantMode,
        dtype: sr.FloatDType,
        transpose: bool,
        m: u32,
        n: u32,
        k: u32,
        arch_gen: u32 = 16,
        arch_size: u8 = 's',
        want_kernel: []const u8,
    };

    const specs = [_]CaseSpec{
        // 1. qmv_quad (d=64, d=128)
        .{ .mode = .mxfp8, .dtype = .bfloat16, .transpose = true, .m = 1, .n = 64, .k = 64, .want_kernel = "mxfp8_qmv_quad_bfloat16_t_gs_32_b_8_d_64_batch_0" },
        .{ .mode = .mxfp4, .dtype = .float16, .transpose = true, .m = 1, .n = 64, .k = 128, .want_kernel = "mxfp4_qmv_quad_float16_t_gs_32_b_4_d_128_batch_0" },
        // 2. qmv_fast (pr_0 and pr_1)
        .{ .mode = .mxfp8, .dtype = .float32, .transpose = true, .m = 1, .n = 64, .k = 256, .want_kernel = "mxfp8_qmv_fast_float_gs_32_b_8_hgs_0_batch_0_pr_0_r_4" },
        .{ .mode = .mxfp4, .dtype = .bfloat16, .transpose = true, .m = 1, .n = 68, .k = 512, .want_kernel = "mxfp4_qmv_fast_bfloat16_t_gs_32_b_4_hgs_0_batch_0_pr_1_r_4" },
        // 3. qmv (non-fast K)
        .{ .mode = .mxfp8, .dtype = .float16, .transpose = true, .m = 1, .n = 64, .k = 160, .want_kernel = "mxfp8_qmv_float16_t_gs_32_b_8_hgs_0_batch_0_pr_0_r_4" },
        .{ .mode = .mxfp4, .dtype = .float32, .transpose = true, .m = 1, .n = 64, .k = 256, .want_kernel = "mxfp4_qmv_float_gs_32_b_4_hgs_0_batch_0_pr_0_r_4" },
        // 4. qmv_wide (kl_16, nv=4 and nv=3)
        .{ .mode = .mxfp8, .dtype = .bfloat16, .transpose = true, .m = 4, .n = 64, .k = 256, .want_kernel = "mxfp8_qmv_wide_bfloat16_t_gs_32_b_8_hgs_0_nv_4_kl_16_batch_0" },
        .{ .mode = .mxfp4, .dtype = .float16, .transpose = true, .m = 3, .n = 64, .k = 256, .want_kernel = "mxfp4_qmv_wide_float16_t_gs_32_b_4_hgs_0_nv_3_kl_16_batch_0" },
        // 5. qmv_mma (gen16 wk=8 tm=1 and gen14 wk=4 tm=2)
        .{ .mode = .mxfp8, .dtype = .bfloat16, .transpose = true, .m = 8, .n = 2048, .k = 2048, .arch_gen = 16, .want_kernel = "mxfp8_qmv_mma_bfloat16_t_gs_32_b_8_hgs_0_wk_8_bn_16_tm_1" },
        .{ .mode = .mxfp4, .dtype = .float16, .transpose = true, .m = 12, .n = 2048, .k = 2048, .arch_gen = 14, .want_kernel = "mxfp4_qmv_mma_float16_t_gs_32_b_4_hgs_0_wk_4_bn_16_tm_2" },
        // 6. qmm_t_splitk (+ steel_gemm_splitk_accum across bf16/f16/f32)
        .{ .mode = .mxfp8, .dtype = .bfloat16, .transpose = true, .m = 16, .n = 64, .k = 256, .want_kernel = "mxfp8_qmm_t_splitk_bfloat16_t_gs_32_b_8_hgs_0_alN_1_batch_0_bm_32_bn_32" },
        .{ .mode = .mxfp4, .dtype = .float16, .transpose = true, .m = 16, .n = 64, .k = 256, .want_kernel = "mxfp4_qmm_t_splitk_float16_t_gs_32_b_4_hgs_0_alN_1_batch_0_bm_32_bn_32" },
        .{ .mode = .mxfp8, .dtype = .float32, .transpose = true, .m = 16, .n = 64, .k = 256, .want_kernel = "mxfp8_qmm_t_splitk_float_gs_32_b_8_hgs_0_alN_1_batch_0_bm_32_bn_32" },
        // 7. qmm_t 32x32 (both #1000 shapes + unaligned N)
        .{ .mode = .mxfp8, .dtype = .bfloat16, .transpose = true, .m = 1920, .n = 1024, .k = 128, .want_kernel = "mxfp8_qmm_t_bfloat16_t_gs_32_b_8_hgs_0_alN_1_batch_0_bm_32_bn_32" },
        .{ .mode = .mxfp8, .dtype = .bfloat16, .transpose = true, .m = 1024, .n = 1280, .k = 64, .want_kernel = "mxfp8_qmm_t_bfloat16_t_gs_32_b_8_hgs_0_alN_1_batch_0_bm_32_bn_32" },
        .{ .mode = .mxfp4, .dtype = .bfloat16, .transpose = true, .m = 1024, .n = 516, .k = 64, .want_kernel = "mxfp4_qmm_t_bfloat16_t_gs_32_b_4_hgs_0_alN_0_batch_0_bm_32_bn_32" },
        // 8. qmm_t 64x64 Fp4HalfLoader
        .{ .mode = .mxfp4, .dtype = .float16, .transpose = true, .m = 256, .n = 2560, .k = 64, .want_kernel = "mxfp4_qmm_t_float16_t_gs_32_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64" },
        // 9. qmm_n (non-transposed matrix)
        .{ .mode = .mxfp8, .dtype = .bfloat16, .transpose = false, .m = 8, .n = 64, .k = 64, .want_kernel = "mxfp8_qmm_n_bfloat16_t_gs_32_b_8_hgs_0_alN_0_batch_0_bm_32_bn_32" },
        .{ .mode = .mxfp4, .dtype = .float32, .transpose = false, .m = 8, .n = 64, .k = 64, .want_kernel = "mxfp4_qmm_n_float_gs_32_b_4_hgs_0_alN_0_batch_0_bm_32_bn_32" },
        // 10. qvm + qvm_splitk (spk=8 bf16/f16 and spk=32 f32 with ragged final block)
        .{ .mode = .mxfp8, .dtype = .float16, .transpose = false, .m = 2, .n = 64, .k = 128, .want_kernel = "mxfp8_qvm_float16_t_gs_32_b_8_hgs_0_batch_0" },
        .{ .mode = .mxfp8, .dtype = .bfloat16, .transpose = false, .m = 1, .n = 64, .k = 1024, .want_kernel = "mxfp8_qvm_splitk_bfloat16_t_gs_32_b_8_hgs_0_spk_8" },
        .{ .mode = .mxfp8, .dtype = .float16, .transpose = false, .m = 1, .n = 64, .k = 1024, .want_kernel = "mxfp8_qvm_splitk_float16_t_gs_32_b_8_hgs_0_spk_8" },
        .{ .mode = .mxfp4, .dtype = .float32, .transpose = false, .m = 1, .n = 64, .k = 8224, .want_kernel = "mxfp4_qvm_splitk_float_gs_32_b_4_hgs_0_spk_32" },
    };

    inline for (specs, 0..) |tc, ci| {
        const bits: u32 = if (tc.mode == .mxfp8) 8 else 4;
        const gs: u32 = 32;

        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1000_0001 + @as(u64, ci) });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
        var rng = test_operands.Rng.init(0x1000_beef_0001 + @as(u64, ci));

        const w_rows: usize = if (tc.transpose) tc.n else tc.k;
        const q_axis: usize = if (tc.transpose) tc.k else tc.n;
        const w_cols_u32: usize = q_axis * bits / 32;
        const s_cols: usize = q_axis / gs;

        const w_host = try std.testing.allocator.alloc(u32, w_rows * w_cols_u32);
        defer std.testing.allocator.free(w_host);
        for (w_host) |*word| {
            var v: u32 = 0;
            if (tc.mode == .mxfp8) {
                for (0..4) |bi| {
                    // Valid finite E4M3fn codes in moderate exponent range (exp 4..8, avoiding NaN 0x7f/0xff).
                    const r = rng.nextU64();
                    const sign_bit: u8 = if ((r & 1) != 0) 0x80 else 0;
                    const exp_bits: u8 = @intCast(4 + ((r >> 1) % 5));
                    const mant_bits: u8 = @intCast((r >> 4) & 7);
                    const b: u8 = sign_bit | (exp_bits << 3) | mant_bits;
                    v |= @as(u32, b) << @intCast(bi * 8);
                }
            } else {
                v = @truncate(rng.nextU64());
            }
            word.* = v;
        }
        const s_host = try std.testing.allocator.alloc(u8, w_rows * s_cols);
        defer std.testing.allocator.free(s_host);
        for (s_host) |*sv| sv.* = @intCast(125 + (rng.nextU64() % 5)); // 0.25 .. 4.0

        const x_elems: usize = @as(usize, tc.m) * @as(usize, tc.k);
        const dt = comptime tc.dtype.toDType();
        const x_op = switch (dt) {
            .float32 => blk: {
                const buf = try std.testing.allocator.alloc(f32, x_elems);
                defer std.testing.allocator.free(buf);
                for (buf) |*xv| xv.* = rngRange(&rng, -1.5, 1.5);
                break :blk try case.input("x", .float32, &.{ @intCast(tc.m), @intCast(tc.k) }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = buf } });
            },
            .float16 => blk: {
                const buf = try std.testing.allocator.alloc(u16, x_elems);
                defer std.testing.allocator.free(buf);
                for (buf) |*xv| xv.* = @bitCast(@as(f16, @floatCast(rngRange(&rng, -1.5, 1.5))));
                break :blk try case.input("x", .float16, &.{ @intCast(tc.m), @intCast(tc.k) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = buf } });
            },
            .bfloat16 => blk: {
                const buf = try std.testing.allocator.alloc(u16, x_elems);
                defer std.testing.allocator.free(buf);
                for (buf) |*xv| xv.* = qs.f32ToBf16(rngRange(&rng, -1.5, 1.5));
                break :blk try case.input("x", .bfloat16, &.{ @intCast(tc.m), @intCast(tc.k) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = buf } });
            },
            else => unreachable,
        };
        const w_op = try case.input("w", .uint32, &.{ @intCast(w_rows), @intCast(w_cols_u32) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = w_host } });
        const s_op = try case.input("s", .uint8, &.{ @intCast(w_rows), @intCast(s_cols) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = s_host } });

        const route = sr.routeQmm(.{
            .mode = tc.mode,
            .dtype = tc.dtype,
            .bits = bits,
            .group_size = gs,
            .transpose = tc.transpose,
            .m = tc.m,
            .n = tc.n,
            .k = tc.k,
            .x_offset = x_op.tensor.byteOffset(),
            .w_offset = w_op.tensor.byteOffset(),
            .supports_nax = false,
            .arch_gen = tc.arch_gen,
            .arch_size = tc.arch_size,
            .gpu_cores = 16,
        });
        const plan = switch (route) {
            .stock => |p| p,
            .legacy_fallback => return error.TestUnexpectedResult,
        };
        try std.testing.expectEqualStrings(tc.want_kernel, plan.kernel_name.slice());

        const y_op = if (!plan.usesExternalQvmSplitKReduce())
            try case.output("y", dt, &.{ @intCast(tc.m), @intCast(tc.n) }, .{ .layout = .packed_no_contract })
        else
            null;
        const partials_op = if (plan.split_k > 1)
            try case.output("partials", if (plan.usesExternalQvmSplitKReduce()) dt else plan.partialDType(), &.{ @intCast(plan.split_k), @intCast(tc.m), @intCast(tc.n) }, .{ .layout = .packed_no_contract })
        else
            null;
        const out_tensor = if (y_op) |yo| yo.tensor else partials_op.?.tensor;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try sr.encodeQmm(
            &ctx,
            &enc,
            plan,
            x_op.tensor,
            w_op.tensor,
            s_op.tensor,
            s_op.tensor,
            if (partials_op) |p| p.tensor else null,
            out_tensor,
            tc.m,
            @intCast(tc.n),
            @intCast(tc.k),
        );
        enc.end();
        _ = try cb.commitAndWait();

        const x_log = switch (dt) {
            .float32 => try x_op.logical(f32),
            .float16 => try x_op.logical(f16),
            .bfloat16 => try x_op.logical(u16),
            else => unreachable,
        };
        const out_op = if (plan.usesExternalQvmSplitKReduce()) partials_op.? else y_op.?;
        const y_log = switch (dt) {
            .float32 => try out_op.logical(f32),
            .float16 => try out_op.logical(f16),
            .bfloat16 => try out_op.logical(u16),
            else => unreachable,
        };
        const tol: f64 = switch (dt) {
            .bfloat16 => 0.02,
            .float16 => 0.005,
            .float32 => 1e-4,
            else => unreachable,
        };

        // Check representative boundary rows/cols (first, mid, last, and partial-tile edges).
        const m_probes = [_]usize{ 0, tc.m / 2, tc.m - 1 };
        const n_probes = [_]usize{ 0, 1, 31, 32, tc.n / 2, tc.n - 1 };
        for (m_probes) |mi| {
            for (n_probes) |ni| {
                if (ni >= tc.n) continue;
                var ref: f64 = 0.0;
                var abs_sum: f64 = 0.0;
                for (0..tc.k) |ki| {
                    const xv: f64 = switch (dt) {
                        .float32 => @as(f64, x_log[mi * tc.k + ki]),
                        .float16 => @as(f64, @floatCast(x_log[mi * tc.k + ki])),
                        .bfloat16 => @as(f64, qs.bf16ToF32(x_log[mi * tc.k + ki])),
                        else => unreachable,
                    };
                    const wr = if (tc.transpose) ni else ki;
                    const wc = if (tc.transpose) ki else ni;
                    const sc = decodeE8M0Scale(s_host[wr * s_cols + (wc / gs)]);
                    const wv: f64 = if (tc.mode == .mxfp8) blk_w: {
                        const word = w_host[wr * w_cols_u32 + (wc / 4)];
                        const b: u8 = @intCast((word >> @intCast((wc % 4) * 8)) & 0xff);
                        break :blk_w decodeFp8E4M3(b) * sc;
                    } else blk_w: {
                        const word = w_host[wr * w_cols_u32 + (wc / 8)];
                        const nib: u4 = @intCast((word >> @intCast((wc % 8) * 4)) & 0xf);
                        break :blk_w decodeFp4E2M1(nib) * sc;
                    };
                    const term = xv * wv;
                    ref += term;
                    abs_sum += @abs(term);
                }
                const got: f64 = if (plan.usesExternalQvmSplitKReduce()) blk_g: {
                    var sum: f64 = 0.0;
                    const mn: usize = @as(usize, tc.m) * @as(usize, tc.n);
                    for (0..plan.split_k) |sk| {
                        const idx = sk * mn + mi * tc.n + ni;
                        sum += switch (dt) {
                            .float32 => @as(f64, y_log[idx]),
                            .float16 => @as(f64, @floatCast(y_log[idx])),
                            .bfloat16 => @as(f64, qs.bf16ToF32(y_log[idx])),
                            else => unreachable,
                        };
                    }
                    break :blk_g sum;
                } else blk_g: {
                    const idx = mi * tc.n + ni;
                    break :blk_g switch (dt) {
                        .float32 => @as(f64, y_log[idx]),
                        .float16 => @as(f64, @floatCast(y_log[idx])),
                        .bfloat16 => @as(f64, qs.bf16ToF32(y_log[idx])),
                        else => unreachable,
                    };
                };
                try std.testing.expect(std.math.isFinite(got));
                const err_bound = @max(tol * @max(@abs(ref), abs_sum * 1e-2), 1e-3);
                try std.testing.expectApproxEqAbs(ref, got, err_bound);
            }
        }
        if (y_op) |yo| {
            try yo.checkPads();
            yo.checked = true;
        }
        if (partials_op) |po| {
            try po.checkPads();
            po.checked = true;
        }
        try case.finish();
    }
}
