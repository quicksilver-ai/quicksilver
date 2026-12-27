//! Dense and quantized GEMM/GEMV parity and determinism (bf16GemmNt/Nn, Q4-G64, Q2-G64, qs_ops_matmul).
//! gpu_tests.zig imports this file.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const ops_host = @import("quickgroup_ops_host");
const quickmlx = @import("quickmlx");
const llm = @import("quickgroup_llm_host").llm;
const llm_ref = @import("qs_test_support").llm_ref;
const test_operands = @import("qs_test_support").test_operands;
const kg_elem = @import("quickgroup_elem");
const common = @import("qs_test_support").gpu_common;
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

    const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .x, .fast_small_n_bm8) });
    const w = try case.input("w", .bfloat16, &.{ d.N, d.K }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .w, .fast_small_n_bm8) });
    const y1 = try case.output("y1", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });
    const y2 = try case.output("y2", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });

    inline for (.{ y1, y2 }) |dst| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try ops_host.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, dst.tensor, .fast_lossless);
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

    const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .x, .fast_bm4) });
    const wq = try case.input("wq", .uint32, &.{ d.N, d.KW }, .{ .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .w_q, .fast_bm4) });
    const sc = try case.input("sc", .bfloat16, &.{ d.N, d.NG64 }, .{
        .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .scales, .fast_bm4),
        .set = .{ .literal_u16 = sc_host },
    });
    const bi = try case.input("bi", .bfloat16, &.{ d.N, d.NG64 }, .{ .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .biases, .fast_bm4) });
    const y_batch = try case.output("y_batch", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .y, .fast_bm4) });
    const y_solo = try case.output("y_solo", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .y, .fast_base) });

    const x_row5 = try x.tensor.sliceDim0(5, 1);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try ops_host.ops.q4G64Gemm(ctx.dev, &ctx.pipelines, &enc, x.tensor, wq.tensor, sc.tensor, bi.tensor, y_batch.tensor, .fast_lossless);
    try ops_host.ops.q4G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_row5, wq.tensor, sc.tensor, bi.tensor, y_solo.tensor, .fast_lossless);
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

    const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(ops_host.ops.q2_g64_gemm_contract, .x, .fast_bm4) });
    const wq = try case.input("wq", .uint32, &.{ d.N, d.KW }, .{ .layout = LS.fromContract(ops_host.ops.q2_g64_gemm_contract, .w_q, .fast_bm4) });
    const sc = try case.input("sc", .bfloat16, &.{ d.N, d.NG64 }, .{
        .layout = LS.fromContract(ops_host.ops.q2_g64_gemm_contract, .scales, .fast_bm4),
        .set = .{ .literal_u16 = sc_host },
    });
    const bi = try case.input("bi", .bfloat16, &.{ d.N, d.NG64 }, .{ .layout = LS.fromContract(ops_host.ops.q2_g64_gemm_contract, .biases, .fast_bm4) });

    const y_m8 = try case.output("y_m8", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(ops_host.ops.q2_g64_gemm_contract, .y, .fast_bm4) });
    const y_m7 = try case.output("y_m7", .bfloat16, &.{ d.M7, d.N }, .{ .layout = LS.fromContract(ops_host.ops.q2_g64_gemm_contract, .y, .fast_bm4) });
    const y_m4 = try case.output("y_m4", .bfloat16, &.{ d.M4, d.N }, .{ .layout = LS.fromContract(ops_host.ops.q2_g64_gemm_contract, .y, .fast_bm4) });
    const y_r0 = try case.output("y_r0", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(ops_host.ops.q2_g64_gemm_contract, .y, .fast_bm4) });
    const y_r3 = try case.output("y_r3", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(ops_host.ops.q2_g64_gemm_contract, .y, .fast_bm4) });
    const y_r6 = try case.output("y_r6", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(ops_host.ops.q2_g64_gemm_contract, .y, .fast_bm4) });
    const y_r7 = try case.output("y_r7", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(ops_host.ops.q2_g64_gemm_contract, .y, .fast_bm4) });

    const x_m7 = try x.tensor.sliceDim0(0, 7);
    const x_m4 = try x.tensor.sliceDim0(0, 4);
    const x_r0 = try x.tensor.sliceDim0(0, 1);
    const x_r3 = try x.tensor.sliceDim0(3, 1);
    const x_r6 = try x.tensor.sliceDim0(6, 1);
    const x_r7 = try x.tensor.sliceDim0(7, 1);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try ops_host.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x.tensor, wq.tensor, sc.tensor, bi.tensor, y_m8.tensor, .fast_lossless);
    try ops_host.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_m7, wq.tensor, sc.tensor, bi.tensor, y_m7.tensor, .fast_lossless);
    try ops_host.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_m4, wq.tensor, sc.tensor, bi.tensor, y_m4.tensor, .fast_lossless);
    try ops_host.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_r0, wq.tensor, sc.tensor, bi.tensor, y_r0.tensor, .fast_lossless);
    try ops_host.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_r3, wq.tensor, sc.tensor, bi.tensor, y_r3.tensor, .fast_lossless);
    try ops_host.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_r6, wq.tensor, sc.tensor, bi.tensor, y_r6.tensor, .fast_lossless);
    try ops_host.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_r7, wq.tensor, sc.tensor, bi.tensor, y_r7.tensor, .fast_lossless);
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

    // Parity vs CPU FP64 dequant reference with analytical floors.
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
        }
    }
    try y_m8.expectBf16Floors(want, fl, test_operands.BF16_1ULP_REL);
    try y_m7.expectBf16Floors(want[0 .. 7 * N], fl[0 .. 7 * N], test_operands.BF16_1ULP_REL);
    try y_m4.expectBf16Floors(want[0 .. 4 * N], fl[0 .. 4 * N], test_operands.BF16_1ULP_REL);
    try y_r0.expectBf16Floors(want[0 * N .. 1 * N], fl[0 * N .. 1 * N], test_operands.BF16_1ULP_REL);
    try y_r3.expectBf16Floors(want[3 * N .. 4 * N], fl[3 * N .. 4 * N], test_operands.BF16_1ULP_REL);
    try y_r6.expectBf16Floors(want[6 * N .. 7 * N], fl[6 * N .. 7 * N], test_operands.BF16_1ULP_REL);
    try y_r7.expectBf16Floors(want[7 * N .. 8 * N], fl[7 * N .. 8 * N], test_operands.BF16_1ULP_REL);

    // Verify `mlx_quantized_matmul` with group_size=64, bits=2 routes to `q2G64Gemm` 0-ULP identically.
    const m_api = quickmlx.mlx;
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

        const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .x, .fast_small_n_bm8) });
        const w_nt = try case.input("w_nt", .bfloat16, &.{ d.N, d.K }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .w, .fast_small_n_bm8) });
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
            .layout = LS.fromContract(ops_host.ops.bf16_gemm_nn_contract, .w, .fast_bm8),
            .set = .{ .literal_u16 = w_nn_host },
        });

        const x_m5 = try x.tensor.sliceDim0(0, 5);
        const x_r0 = try x.tensor.sliceDim0(0, 1);
        const x_r4 = try x.tensor.sliceDim0(4, 1);
        const x_r7 = try x.tensor.sliceDim0(7, 1);

        const y_nt_m8 = try case.output("y_nt_m8", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });
        const y_nt_m5 = try case.output("y_nt_m5", .bfloat16, &.{ d.M5, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });
        const y_nt_r0 = try case.output("y_nt_r0", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });
        const y_nt_r4 = try case.output("y_nt_r4", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });
        const y_nt_r7 = try case.output("y_nt_r7", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });

        const y_nn_m8 = try case.output("y_nn_m8", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nn_contract, .y, .fast_bm8) });
        const y_nn_m5 = try case.output("y_nn_m5", .bfloat16, &.{ d.M5, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nn_contract, .y, .fast_bm8) });
        const y_nn_r0 = try case.output("y_nn_r0", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nn_contract, .y, .fast_bm8) });
        const y_nn_r4 = try case.output("y_nn_r4", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nn_contract, .y, .fast_bm8) });
        const y_nn_r7 = try case.output("y_nn_r7", .bfloat16, &.{ d.M1, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nn_contract, .y, .fast_bm8) });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try ops_host.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x.tensor, w_nt.tensor, y_nt_m8.tensor, .fast_lossless);
        try ops_host.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_m5, w_nt.tensor, y_nt_m5.tensor, .fast_lossless);
        try ops_host.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_r0, w_nt.tensor, y_nt_r0.tensor, .fast_lossless);
        try ops_host.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_r4, w_nt.tensor, y_nt_r4.tensor, .fast_lossless);
        try ops_host.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_r7, w_nt.tensor, y_nt_r7.tensor, .fast_lossless);

        try ops_host.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x.tensor, w_nn.tensor, y_nn_m8.tensor, .fast_lossless);
        try ops_host.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x_m5, w_nn.tensor, y_nn_m5.tensor, .fast_lossless);
        try ops_host.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x_r0, w_nn.tensor, y_nn_r0.tensor, .fast_lossless);
        try ops_host.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x_r4, w_nn.tensor, y_nn_r4.tensor, .fast_lossless);
        try ops_host.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x_r7, w_nn.tensor, y_nn_r7.tensor, .fast_lossless);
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

test "gpu: Wave 5 q4G64Gemm DFlash2 shapes (M=4,8 x N=256,512,2048 x K=2048) MathOrder fast_lossless & mlx vs CPU f64 + 0-ULP determinism" {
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

            const x = try case.input("x", .bfloat16, &.{ M, K }, .{ .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .x, .mlx_qmm) });
            const wq = try case.input("wq", .uint32, &.{ N, K / 8 }, .{ .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .w_q, .mlx_qmm) });
            const sc = try case.input("sc", .bfloat16, &.{ N, ng64 }, .{
                .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .scales, .mlx_qmm),
                .set = .{ .literal_u16 = sc_host },
            });
            const bi = try case.input("bi", .bfloat16, &.{ N, ng64 }, .{
                .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .biases, .mlx_qmm),
                .set = .{ .literal_u16 = bi_host },
            });
            const y1 = try case.output("y1", .bfloat16, &.{ M, N }, .{ .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .y, .mlx_qmm) });
            const y2 = try case.output("y2", .bfloat16, &.{ M, N }, .{ .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .y, .mlx_qmm) });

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
                    try ops_host.ops.q4G64Gemm(ctx.dev, &ctx.pipelines, &enc, x.tensor, wq.tensor, sc.tensor, bi.tensor, dst.tensor, ord);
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

test "gpu: Wave 5 bf16GemmNt MoE router shapes (M=4,8, N=256, K=2048) MathOrder fast_lossless & mlx vs CPU f64 + 0-ULP determinism" {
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

        const x = try case.input("x", .bfloat16, &.{ M, K }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .x, .fast_small_n_bm8) });
        const w = try case.input("w", .bfloat16, &.{ N, K }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .w, .fast_small_n_bm8) });
        const y1 = try case.output("y1", .bfloat16, &.{ M, N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });
        const y2 = try case.output("y2", .bfloat16, &.{ M, N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });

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
                try ops_host.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, dst.tensor, ord);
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
        try ops_host.ops.gemvWideBatchedMlx(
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

test "gpu: Wave 6 bf16GemmNn small-N MoE router shapes (M=4,8 x N=256,512 x K=2048) MathOrder fast_lossless & mlx vs CPU f64 + 0-ULP determinism" {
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

            const x = try case.input("x", .bfloat16, &.{ M, K }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nn_contract, .x, .fast_small_n_bm8) });
            const w = try case.input("w", .bfloat16, &.{ K, N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nn_contract, .w, .fast_small_n_bm8) });
            const y1 = try case.output("y1", .bfloat16, &.{ M, N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nn_contract, .y, .fast_small_n_bm8) });
            const y2 = try case.output("y2", .bfloat16, &.{ M, N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nn_contract, .y, .fast_small_n_bm8) });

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
                    try ops_host.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, dst.tensor, ord);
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
            .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.bf16_gemm_nt_contract, .x, .fast_bm8),
        });
        const w = try case.input("w", .bfloat16, &.{ d.N, d.K }, .{
            .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.bf16_gemm_nt_contract, .w, .fast_bm8),
        });
        const y = try case.output("y", .bfloat16, &.{ d.M, d.N }, .{
            .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.bf16_gemm_nt_contract, .y, .fast_bm8),
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try ops_host.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, y.tensor, .fast_lossless);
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
            .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.bf16_gemm_nn_contract, .x, .fast_n1),
        });
        const w = try case.input("w", .bfloat16, &.{ d.K, d.N }, .{
            .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.bf16_gemm_nn_contract, .w, .fast_n1),
        });
        const y = try case.output("y", .bfloat16, &.{ d.M, d.N }, .{
            .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.bf16_gemm_nn_contract, .y, .fast_n1),
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try ops_host.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, y.tensor, .fast_lossless);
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
            .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.bf16_gemm_nn_contract, .x, .fast_tiled),
        });
        const w = try case.input("w", .bfloat16, &.{ d.K, d.N }, .{
            .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.bf16_gemm_nn_contract, .w, .fast_tiled),
        });
        const y = try case.output("y", .bfloat16, &.{ d.M, d.N }, .{
            .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.bf16_gemm_nn_contract, .y, .fast_tiled),
        });

        // Force portable non-NAX dispatch even on NAX-capable Apple Silicon.
        var non_nax_dev = ctx.dev;
        non_nax_dev.info.matrix_accel = .none;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try ops_host.ops.bf16GemmNn(non_nax_dev, &ctx.pipelines, &enc, x.tensor, w.tensor, y.tensor, .fast_lossless);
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
    try std.testing.expect(ops_host.mlx_nax_gemm.splitKScratchElemsFor(@intCast(M), @intCast(N), @intCast(K), true) > 0);

    const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .x, .mlx_gemv_m1) });
    const w = try case.input("w", .bfloat16, &.{ d.N, d.K }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .w, .mlx_gemv_m1) });
    const y_g = try case.output("y_g", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .y, .mlx_gemv_m1) });
    // `bf16_gemv_mlx_contract` marks `.out` as `.strided` while `bf16GemvMlxDims` requires unit inner stride.
    const y_ref = try case.output("y_ref", .bfloat16, &.{ d.M, d.N }, .{ .layout = .default_inner_unit });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try ops_host.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, y_g.tensor, .mlx);
    try ops_host.ops.bf16GemvMlx(ctx.dev, &ctx.pipelines, &enc, w.tensor, x.tensor, y_ref.tensor, @intCast(M), @intCast(K), @intCast(N), @intCast(K), @intCast(K), 0, y_ref.tensor.strides[0], false);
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
        const x_contig = try case.input("x_contig", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .x, .fast_small_n_bm8) });
        const w_nk = try case.input("w_nk", .bfloat16, &.{ d.N, d.K }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .w, .fast_small_n_bm8) });
        const y_bad = try case.scratch("y_bad", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });
        const y_ok_fast = try case.output("y_ok_fast", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .y, .fast_small_n_bm8) });
        const y_ok_mlx = try case.output("y_ok_mlx", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .y, .mlx_gemv_wide) });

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
                ops_host.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_strided.tensor, w_nk.tensor, y_bad.tensor, ord),
            );
            enc.end();
            _ = try cb.commitAndWait();
            for (y_bad.rawBytes()) |b| try std.testing.expectEqual(test_operands.OUTPUT_PAD_BYTE, b);

            var cb_ok = try ctx.beginCommandBuffer(true);
            var enc_ok = try cb_ok.beginCompute();
            try ops_host.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc_ok, x_contig.tensor, w_nk.tensor, y_ok.tensor, ord);
            enc_ok.end();
            _ = try cb_ok.commitAndWait();
            try y_ok.expectBf16Floors(want, want_fl, test_operands.BF16_1ULP_REL);
        }

        // M=1, N=1 under .mlx routes to bf16DotProductMlx; strided x [1, K] with inner stride 2 must be refused.
        {
            const d1 = try case.dimsAllow(.{ .M1 = 1, .N1 = 1, .K = d.K }, .{ .one = &.{ .M1, .N1 }, .equal = &.{.{ .M1, .N1 }} });
            const w_1k = try case.input("w_1k", .bfloat16, &.{ d1.N1, d1.K }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .w, .mlx_dot) });
            const y_11 = try case.scratch("y_11", .bfloat16, &.{ d1.M1, d1.N1 }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .y, .mlx_dot) });
            const x_m1_backing = try case.input("x_m1_bak", .bfloat16, &.{ d1.M1, d1.K * 2 }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .x, .mlx_dot) });
            var x_m1_strided = x_m1_backing.tensor;
            x_m1_strided.shape[1] = d1.K;
            x_m1_strided.strides[1] = 2;

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.InvalidShape,
                ops_host.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_m1_strided, w_1k.tensor, y_11.tensor, .mlx),
            );
            try std.testing.expectError(
                qs.Error.InvalidShape,
                ops_host.ops.bf16DotProductMlx(ctx.dev, &ctx.pipelines, &enc, x_m1_strided, w_1k.tensor, y_11.tensor, @intCast(K)),
            );
            enc.end();
            _ = try cb.commitAndWait();
            for (y_11.rawBytes()) |b| try std.testing.expectEqual(test_operands.OUTPUT_PAD_BYTE, b);

            var cb_f = try ctx.beginCommandBuffer(true);
            var enc_f = try cb_f.beginCompute();
            try std.testing.expectError(
                qs.Error.InvalidShape,
                ops_host.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc_f, x_m1_strided, w_nk.tensor, y_bad.tensor, .fast_lossless),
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
        const x_contig = try case.input("x_contig", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nn_contract, .x, .fast_bm8) });
        const w_kn = try case.input("w_kn", .bfloat16, &.{ d.K, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nn_contract, .w, .fast_bm8) });
        const y_bad = try case.scratch("y_bad", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nn_contract, .y, .fast_bm8) });
        const y_ok_fast = try case.output("y_ok_fast", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nn_contract, .y, .fast_bm8) });
        const y_ok_mlx = try case.output("y_ok_mlx", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nn_contract, .y, .mlx_nax) });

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
                ops_host.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x_strided.tensor, w_kn.tensor, y_bad.tensor, ord),
            );
            enc.end();
            _ = try cb.commitAndWait();
            for (y_bad.rawBytes()) |b| try std.testing.expectEqual(test_operands.OUTPUT_PAD_BYTE, b);

            var cb_ok = try ctx.beginCommandBuffer(true);
            var enc_ok = try cb_ok.beginCompute();
            try ops_host.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc_ok, x_contig.tensor, w_kn.tensor, y_ok.tensor, ord);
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
            const xn = try case.input("xn", .bfloat16, &.{ dn.M, dn.K }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nn_contract, .x, .mlx_nax) });
            const wn = try case.input("wn", .bfloat16, &.{ dn.K, dn.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nn_contract, .w, .mlx_nax) });
            const yn = try case.output("yn", .bfloat16, &.{ dn.M, dn.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nn_contract, .y, .mlx_nax) });
            const y_pad = try case.output("y_pad", .bfloat16, &.{ dn.M, dn.N }, .{ .layout = .default_inner_unit, .stride_align = 8 });
            try std.testing.expect(y_pad.tensor.strides[0] > dn.N);

            var cb_n = try ctx.beginCommandBuffer(true);
            var enc_n = try cb_n.beginCompute();
            try ops_host.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc_n, xn.tensor, wn.tensor, yn.tensor, .mlx);
            try ops_host.mlx_nax_gemm.matmulFusedBatched(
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
        const x_contig = try case.input("x_contig", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .x, .fast_bm4) });
        const w_q4 = try case.input("w_q4", .uint32, &.{ d.N, d.KW4 }, .{ .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .w_q, .fast_bm4) });
        const w_q2 = try case.input("w_q2", .uint32, &.{ d.N, d.KW2 }, .{ .layout = LS.fromContract(ops_host.ops.q2_g64_gemm_contract, .w_q, .fast_bm4) });
        const scales = try case.input("scales", .bfloat16, &.{ d.N, d.NG }, .{
            .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .scales, .fast_bm4),
            .set = .{ .literal_u16 = sc_host },
        });
        const biases = try case.input("biases", .bfloat16, &.{ d.N, d.NG }, .{
            .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .biases, .fast_bm4),
        });
        const y_bad = try case.scratch("y_bad", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .y, .fast_bm4) });
        const y_q4_fast = try case.output("y_q4_fast", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .y, .fast_bm4) });
        const y_q4_mlx = try case.output("y_q4_mlx", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .y, .mlx_qmm) });
        const y_q2_fast = try case.output("y_q2_fast", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(ops_host.ops.q2_g64_gemm_contract, .y, .fast_bm4) });
        const y_q2_mlx = try case.output("y_q2_mlx", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(ops_host.ops.q2_g64_gemm_contract, .y, .mlx_qmm) });

        const d1 = try case.dimsAllow(.{ .M1 = 1, .K = d.K }, .{ .one = &.{.M1} });
        const x_m1_bak = try case.input("x_m1_bak", .bfloat16, &.{ d1.M1, d.K * 2 }, .{ .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .x, .fast_base) });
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
                ops_host.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc, x_strided.tensor, w_q4.tensor, scales.tensor, biases.tensor, y_bad.tensor, null, ord),
            );
            try std.testing.expectError(
                qs.Error.InvalidShape,
                ops_host.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc, x_m1_strided, w_q4.tensor, scales.tensor, biases.tensor, y_bad.tensor, null, ord),
            );
            try std.testing.expectError(
                qs.Error.InvalidShape,
                ops_host.ops.q2G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc, x_strided.tensor, w_q2.tensor, scales.tensor, biases.tensor, y_bad.tensor, null, ord),
            );
            enc.end();
            _ = try cb.commitAndWait();
            for (y_bad.rawBytes()) |b| try std.testing.expectEqual(test_operands.OUTPUT_PAD_BYTE, b);

            var cb_ok = try ctx.beginCommandBuffer(true);
            var enc_ok = try cb_ok.beginCompute();
            try ops_host.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc_ok, x_contig.tensor, w_q4.tensor, scales.tensor, biases.tensor, yq4.tensor, null, ord);
            try ops_host.ops.q2G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc_ok, x_contig.tensor, w_q2.tensor, scales.tensor, biases.tensor, yq2.tensor, null, ord);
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

        const a_small = try case.input("a_small", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .x, .mlx_gemv_wide) });
        const b_small = try case.input("b_small", .bfloat16, &.{ d.N, d.K }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .w, .mlx_gemv_wide) });
        const y_bad = try case.scratch("y_bad", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .y, .mlx_gemv_wide) });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(
            qs.Error.InvalidShape,
            ops_host.ops.gemvWideBatchedMlx(ctx.dev, &ctx.pipelines, &enc, a_small.tensor, b_small.tensor, y_bad.tensor, 2, @intCast(M_u), @intCast(N_u), @intCast(K_u), @intCast(K_u), @intCast(K_u), 1024, 0, @intCast(M_u * N_u)),
        );
        try std.testing.expectError(
            qs.Error.InvalidShape,
            ops_host.ops.bf16GemvMlx(ctx.dev, &ctx.pipelines, &enc, b_small.tensor, a_small.tensor, y_bad.tensor, 1, @intCast(K_u), @intCast(N_u), 256, 0, 0, 0, false),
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
        try ops_host.ops.gemvWideBatchedMlx(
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
        const w_nt = try case.input("w_nt", .bfloat16, &.{ d.N, d.K }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .w, .fast_bm8) });
        const w_nn = try case.input("w_nn", .bfloat16, &.{ d.K, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nn_contract, .w, .fast_bm8) });
        const w_q4 = try case.input("w_q4", .uint32, &.{ d.N, d.KW }, .{ .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .w_q, .fast_bm4) });
        const scales = try case.input("scales", .bfloat16, &.{ d.N, d.NG }, .{ .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .scales, .fast_bm4) });
        const biases = try case.input("biases", .bfloat16, &.{ d.N, d.NG }, .{ .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .biases, .fast_bm4) });
        const y_bad = try case.scratch("y_bad", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(ops_host.ops.bf16_gemm_nt_contract, .y, .fast_bm8) });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(
            qs.Error.InvalidShape,
            llm.quantLinear(ctx.dev, &ctx.pipelines, &enc, x_strided.tensor, .{ .format = .bf16_nt, .weight = w_nt.tensor }, y_bad.tensor, .fast_lossless),
        );
        try std.testing.expectError(
            qs.Error.InvalidShape,
            llm.quantLinear(ctx.dev, &ctx.pipelines, &enc, x_strided.tensor, .{ .format = .bf16_nn, .weight = w_nn.tensor }, y_bad.tensor, .fast_lossless),
        );
        try std.testing.expectError(
            qs.Error.InvalidShape,
            llm.quantLinear(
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
        const x = try case.input("x", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(llm.rms_norm_residual_contract, .x, .metal) });
        const res = try case.input("res", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(llm.rms_norm_residual_contract, .residual, .metal) });
        const w_strided_backing = try case.input("w_strided", .bfloat16, &.{d.H * 2}, .{ .layout = LS.fromContract(llm.rms_norm_residual_contract, .weight, .metal) });
        var w_strided_t = w_strided_backing.tensor;
        w_strided_t.shape[0] = d.H;
        w_strided_t.strides[0] = 2;
        const w_contig = try case.input("w_contig", .bfloat16, &.{d.H}, .{ .layout = LS.fromContract(llm.rms_norm_residual_contract, .weight, .metal) });
        const x_out = try case.output("x_out", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(llm.rms_norm_residual_contract, .x_out, .metal) });
        const normed = try case.output("normed", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(llm.rms_norm_residual_contract, .normed, .metal) });

        var cb_bad = try ctx.beginCommandBuffer(true);
        var enc_bad = try cb_bad.beginCompute();
        try std.testing.expectError(
            qs.Error.InvalidShape,
            llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc_bad, x.tensor, res.tensor, w_strided_t, x_out.tensor, normed.tensor, 1e-5),
        );
        enc_bad.end();
        _ = try cb_bad.commitAndWait();
        for (x_out.rawBytes()) |b| try std.testing.expectEqual(test_operands.OUTPUT_PAD_BYTE, b);
        for (normed.rawBytes()) |b| try std.testing.expectEqual(test_operands.OUTPUT_PAD_BYTE, b);

        // Contiguous control executes cleanly and matches `llm_ref.rmsNormResidual` on every row & element.
        var cb_ok = try ctx.beginCommandBuffer(true);
        var enc_ok = try cb_ok.beginCompute();
        try llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc_ok, x.tensor, res.tensor, w_contig.tensor, x_out.tensor, normed.tensor, 1e-5);
        enc_ok.end();
        _ = try cb_ok.commitAndWait();

        const M_u: usize = @intCast(d.M);
        const H_u: usize = @intCast(d.H);
        const ref_xout = try std.testing.allocator.alloc(u16, M_u * H_u);
        defer std.testing.allocator.free(ref_xout);
        const ref_normed = try std.testing.allocator.alloc(u16, M_u * H_u);
        defer std.testing.allocator.free(ref_normed);
        try llm_ref.rmsNormResidual(try x.logical(u16), try res.logical(u16), try w_contig.logical(u16), ref_xout, ref_normed, M_u, H_u, 1e-5);
        try x_out.expectEqual(u16, ref_xout);
        try normed.expectBf16Rel(ref_normed, test_operands.BF16_2ULP_REL);
        try case.finish();
    }
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_2c02 });
        defer case.deinit();

        const d = try case.dims(.{ .B = 2, .H = 3, .DK = 8, .DV = 4 });
        const q = try case.input("q", .bfloat16, &.{ d.B, d.H, d.DK }, .{ .layout = LS.fromContract(llm.gdn_step_contract, .q, .metal) });
        const k = try case.input("k", .bfloat16, &.{ d.B, d.H, d.DK }, .{ .layout = LS.fromContract(llm.gdn_step_contract, .k, .metal) });
        const v = try case.input("v", .bfloat16, &.{ d.B, d.H, d.DV }, .{ .layout = LS.fromContract(llm.gdn_step_contract, .v, .metal) });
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
            .layout = LS.fromContract(llm.gdn_step_contract, .decay, .metal),
            .set = .{ .literal_f32 = &d_vals },
        });
        const b_contig = try case.input("b_contig", .float32, &.{ d.B, d.H }, .{
            .layout = LS.fromContract(llm.gdn_step_contract, .beta, .metal),
            .set = .{ .literal_f32 = &b_vals },
        });
        const state = try case.inout("state", .float32, &.{ d.B, d.H, d.DV, d.DK }, .{ .layout = LS.fromContract(llm.gdn_step_contract, .state, .metal) });
        const state_before = try std.testing.allocator.dupe(f32, try state.logical(f32));
        defer std.testing.allocator.free(state_before);
        const out = try case.output("out", .bfloat16, &.{ d.B, d.H, d.DV }, .{ .layout = LS.fromContract(llm.gdn_step_contract, .out, .metal) });

        var cb_bad = try ctx.beginCommandBuffer(true);
        var enc_bad = try cb_bad.beginCompute();
        try std.testing.expectError(
            qs.Error.InvalidShape,
            llm.gdnStep(ctx.dev, &ctx.pipelines, &enc_bad, q.tensor, k.tensor, v.tensor, d_strided.tensor, b_contig.tensor, state.tensor, out.tensor),
        );
        try std.testing.expectError(
            qs.Error.InvalidShape,
            llm.gdnStep(ctx.dev, &ctx.pipelines, &enc_bad, q.tensor, k.tensor, v.tensor, d_contig.tensor, b_strided.tensor, state.tensor, out.tensor),
        );
        enc_bad.end();
        _ = try cb_bad.commitAndWait();
        try std.testing.expectEqualSlices(f32, state_before, try state.logical(f32));
        for (out.rawBytes()) |b| try std.testing.expectEqual(test_operands.OUTPUT_PAD_BYTE, b);

        // Contiguous control executes cleanly and matches `llm_ref.gdnStep` on every element of `out` and `state`.
        var cb_ok = try ctx.beginCommandBuffer(true);
        var enc_ok = try cb_ok.beginCompute();
        try llm.gdnStep(ctx.dev, &ctx.pipelines, &enc_ok, q.tensor, k.tensor, v.tensor, d_contig.tensor, b_contig.tensor, state.tensor, out.tensor);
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
        try llm_ref.gdnStep(q_l, k_l, v_l, d_l, b_l, state_before, ref_out, B_u, H_u, DK_u, DV_u);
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

fn elemSlice5ExpectShape(arr: quickmlx.mlx.mlx_array, expected: []const c_int) !void {
    const m = quickmlx.mlx;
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

test "gpu: #667 segmented matmul 0-ULP" {
    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // Case 1: f32 A[5,11], B[11,7], segments[2,2,2] covering prefix, interior, suffix, empty.
    // Stock MLX 0.33.0 `steel_segmented_mm{,_nax}` assumes 0 <= start <= end <= K; 0-ULP parity
    // vs stock MLX is pinned in scripts/abi/parity-cases.tsv (`segmented_mm.*`).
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
        const seg_data = [_]u32{ 0, 4, 3, 9, 7, 11, 6, 6 };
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
            const end: usize = seg_data[2 * g + 1];
            for (0..M) |r| {
                for (0..N) |c| {
                    var acc: f32 = 0.0;
                    var j = start;
                    while (j < end) : (j += 1) {
                        acc = @mulAdd(f32, a_data[r * K + j], b_data[j * N + c], acc);
                    }
                    const got = out_ptr[(g * M + r) * N + c];
                    if (start == end) {
                        try elemSlice5ExpectF32Bits(0.0, got);
                    } else {
                        try std.testing.expectApproxEqAbs(acc, got, 2e-2);
                    }
                }
            }
        }
        try case.finish();
    }

    // Case 2: bf16 inputs + i32 segment bounds.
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
        const seg_i32 = [_]i32{ 1, 6, 4, 9 };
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
            const end: usize = @intCast(seg_i32[2 * g + 1]);
            for (0..M) |r| {
                for (0..N) |c| {
                    var acc: f32 = 0.0;
                    var j = start;
                    while (j < end) : (j += 1) {
                        acc = @mulAdd(f32, qs.bf16ToF32(a_bf16[r * K + j]), qs.bf16ToF32(b_bf16[j * N + c]), acc);
                    }
                    try std.testing.expectApproxEqAbs(acc, qs.bf16ToF32(out_ptr[(g * M + r) * N + c]), 1e-1);
                }
            }
        }
        try case.finish();
    }
}

test "gpu: #667 block-masked matmul bs=32/64 0-ULP" {
    const m = quickmlx.mlx;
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
                    const got = out_ptr[(g * M + r) * N + c];
                    if (om == 0.0) {
                        try elemSlice5ExpectF32Bits(0.0, got);
                    } else {
                        try std.testing.expectApproxEqAbs(acc * om, got, 1e-4);
                    }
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
                try std.testing.expectApproxEqAbs(acc, qs.bf16ToF32(out_ptr[r * N + c]), 2e-1);
            }
        }
        try case.finish();
    }
}

test "gpu: block_masked_mm masks broadcast like MLX broadcast_to: rank < 2 masks run, extra batch axes refused" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0xb10c_3a5c_0000_0001 });
    defer case.deinit();
    _ = try case.dimsAllow(
        .{ .A = 1, .B = 1, .C = 1 },
        .{ .one = &.{ .A, .B, .C }, .equal = &.{ .{ .A, .B }, .{ .A, .C }, .{ .B, .C } } },
    );

    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const n: usize = 32;
    const sh2 = [_]c_int{ n, n };
    const a_op = try case.mlxInput("a", .float32, &.{ n, n }, .{ .layout = .packed_no_contract });
    const b_op = try case.mlxInput("b", .float32, &.{ n, n }, .{ .layout = .packed_no_contract });
    const a = a_op.mlx_arr.?;
    const b = b_op.mlx_arr.?;
    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);

    const one_true = [_]bool{true};
    const om_2d = (try case.mlxInput("om_2d", .bool_, &.{ 1, 1 }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_bool = &one_true },
    })).mlx_arr.?;
    var ref = m.mlx_array_new();
    defer _ = m.mlx_array_free(ref);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_block_masked_mm(&ref, a, b, 32, om_2d, none, none, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ref));
    const ref_ptr = m.mlx_array_data_float32(ref).?;
    // Sanity-check the [1, 1] masked output against a direct CPU dot product.
    const a_host = try a_op.logical(f32);
    const b_host = try b_op.logical(f32);
    for (0..n) |r| {
        for (0..n) |c| {
            var acc: f32 = 0.0;
            for (0..n) |k| acc += a_host[r * n + k] * b_host[k * n + c];
            try std.testing.expectApproxEqAbs(acc, ref_ptr[r * n + c], 1e-3);
        }
    }

    // A `[1]` lhs mask (MLX: broadcast_to([1], [1, 1])) and a 0-D out mask, both true: bit-identical to `[1, 1]`.
    const lm_1d = (try case.mlxInput("lm_1d", .bool_, &.{1}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_bool = &one_true },
    })).mlx_arr.?;
    const om_0d = (try case.mlxScalar("om_0d", .bool_, .{ .literal_bool = &one_true })).mlx_arr.?;
    const cases = [_]struct { om: m.mlx_array, lm: m.mlx_array }{
        .{ .om = none, .lm = lm_1d },
        .{ .om = om_0d, .lm = none },
        .{ .om = om_0d, .lm = lm_1d },
    };
    for (cases) |c| {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_block_masked_mm(&out, a, b, 32, c.om, c.lm, none, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try elemSlice5ExpectShape(out, &sh2);
        const got = m.mlx_array_data_float32(out).?;
        for (0..n * n) |i| try std.testing.expectEqual(@as(u32, @bitCast(ref_ptr[i])), @as(u32, @bitCast(got[i])));
    }

    // A false `[1]` out mask zeroes every block.
    const one_false = [_]bool{false};
    const om_false = (try case.mlxInput("om_false", .bool_, &.{1}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_bool = &one_false },
    })).mlx_arr.?;
    {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_block_masked_mm(&out, a, b, 32, om_false, none, none, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        const got = m.mlx_array_data_float32(out).?;
        for (0..n * n) |i| try std.testing.expectEqual(@as(f32, 0.0), got[i]);
    }

    // Masks with more batch axes than a and b (2-D, so batch shape []) do not broadcast into
    // [tm, tn]: MLX's broadcast_to throws, even for leading axes of size 1.
    const two_true = [_]bool{ true, true };
    const lm_211 = (try case.mlxInput("lm_211", .bool_, &.{ 2, 1, 1 }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_bool = &two_true },
    })).mlx_arr.?;
    const om_111 = (try case.mlxInput("om_111", .bool_, &.{ 1, 1, 1 }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_bool = &one_true },
    })).mlx_arr.?;
    {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expect(m.mlx_block_masked_mm(&out, a, b, 32, none, lm_211, none, s) != 0);
        try std.testing.expect(m.mlx_block_masked_mm(&out, a, b, 32, om_111, none, none, s) != 0);
    }
    try case.finish();
}

test "gpu: #1468 mlx_qqmm and mlx_gather_qqmm on MLX 0.33.0 FP quantized kernels" {
    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const empty = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // Case A: nvfp4 mlx_qqmm (bf16, pre-quantized RHS + global scales gx/gw == 2688.0 so scale_enc == 1.0).
    // Exact dyadic values: x = 6.0 (or 3.0) in group 0 (0.0 in group 1) so amax/6 is exact in E4M3 (1.0 or 0.5),
    // w = +1.0 (nibble 2) or +2.0 (nibble 4) with scale 1.0 (E4M3 0x38).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1468_0001 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
        const M: usize = 3;
        const N: usize = 5;
        const K: usize = 32;
        var a_bf16: [M * K]u16 = @splat(0);
        const row_x = [_]f32{ 3.0, 0.0, 6.0 };
        for (0..M) |mi| {
            for (0..16) |j| a_bf16[mi * K + j] = qs.f32ToBf16(row_x[mi]);
        }
        var w_u32: [N * (K / 8)]u32 = @splat(0x2222_2222); // nibble 2 == +1.0
        for (0..N) |ni| w_u32[ni * 4 + 0] = if ((ni & 1) == 0) 0x2222_2222 else 0x4444_4444; // +1.0 or +2.0 for first 8 elems
        const sc_u8: [N * (K / 16)]u8 = @splat(0x38); // E4M3 1.0
        const gs_val = [_]f32{2688.0};

        const a_op = try case.mlxInput("a", .bfloat16, &.{ M, K }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &a_bf16 } });
        const w_op = try case.mlxInput("w", .uint32, &.{ N, K / 8 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &w_u32 } });
        const sc_op = try case.mlxInput("sc", .uint8, &.{ N, K / 16 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = &sc_u8 } });
        const gx_op = try case.mlxInput("gx", .float32, &.{1}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gs_val } });
        const gw_op = try case.mlxInput("gw", .float32, &.{1}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gs_val } });

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_qqmm(&out, a_op.mlx_arr.?, w_op.mlx_arr.?, sc_op.mlx_arr.?, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", gx_op.mlx_arr.?, gw_op.mlx_arr.?, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try elemSlice5ExpectShape(out, &[_]c_int{ M, N });

        const out_ptr = m.mlx_array_data_bfloat16(out).?;
        for (0..M) |mi| {
            const xv: f32 = row_x[mi];
            for (0..N) |ni| {
                const wsum: f32 = if ((ni & 1) == 0) 16.0 else 24.0;
                try std.testing.expectEqual(qs.f32ToBf16(xv * wsum), out_ptr[mi * N + ni]);
            }
        }
        try case.finish();
    }

    // Case B: mxfp4 mlx_qqmm (f16, float LHS + float RHS, K=64 -> qmv_quad, plus 1-D x squeeze).
    // Values in {3.0, 6.0, 12.0} have exact power-of-2 E8M0 scales (amax/6 in {0.5, 1.0, 2.0}).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1468_0002 });
        defer case.deinit();
        const M: usize = 2;
        const N: usize = 4;
        const K: usize = 64;
        var a_f16: [M * K]f16 = @splat(@as(f16, 3.0));
        for (0..K) |j| a_f16[K + j] = @as(f16, 6.0);
        const w_vals = [_]f32{ 3.0, 6.0, 12.0, -6.0 };
        var w_f16: [N * K]f16 = undefined;
        for (0..N) |ni| {
            const v: f16 = @floatCast(w_vals[ni]);
            for (0..K) |j| w_f16[ni * K + j] = v;
        }
        const a_op = try case.mlxInput("a", .float16, &.{ M, K }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = @ptrCast(&a_f16) } });
        const w_op = try case.mlxInput("w", .float16, &.{ N, K }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = @ptrCast(&w_f16) } });

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_qqmm(&out, a_op.mlx_arr.?, w_op.mlx_arr.?, empty, m.mlx_optional_int.some(32), m.mlx_optional_int.some(4), "mxfp4", empty, empty, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try elemSlice5ExpectShape(out, &[_]c_int{ M, N });
        const p = m.mlx_array_data_float16(out).?;
        for (0..M) |mi| {
            const xv: f32 = if (mi == 0) 3.0 else 6.0;
            for (0..N) |ni| {
                const exp: f16 = @floatCast(xv * w_vals[ni] * 64.0);
                try std.testing.expectEqual(@as(u16, @bitCast(exp)), @as(u16, @bitCast(p[mi * N + ni])));
            }
        }

        // 1-D x [K] -> [N]
        const a1_op = try case.mlxInput("a1", .float16, &.{K}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = @ptrCast(a_f16[0..K]) } });
        var out1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out1);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_qqmm(&out1, a1_op.mlx_arr.?, w_op.mlx_arr.?, empty, m.mlx_optional_int.some(32), m.mlx_optional_int.some(4), "mxfp4", empty, empty, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out1));
        try elemSlice5ExpectShape(out1, &[_]c_int{N});
        const p1 = m.mlx_array_data_float16(out1).?;
        for (0..N) |ni| {
            const exp: f16 = @floatCast(3.0 * w_vals[ni] * 64.0);
            try std.testing.expectEqual(@as(u16, @bitCast(exp)), @as(u16, @bitCast(p1[ni])));
        }
        try case.finish();
    }

    // Case C: mxfp8 mlx_qqmm (f32, pre-quantized RHS with E8M0=255 NaN propagation + zero LHS group).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1468_0003 });
        defer case.deinit();
        // Case C: mxfp8 mlx_qqmm (f32, pre-quantized RHS with E8M0=255 NaN propagation + zero LHS group).
        // Use 448.0 so amax/448 = 1.0 (exact E8M0=127, scale=1.0, E4M3=448.0 exact!).
        const M: usize = 2;
        const N: usize = 3;
        const K: usize = 64;
        var a_f32: [M * K]f32 = @splat(448.0);
        for (0..32) |j| a_f32[K + j] = 0.0;
        const w_u32: [N * (K / 4)]u32 = @splat(0x3838_3838); // E4M3 +1.0
        var sc_u8: [N * (K / 32)]u8 = @splat(127); // 2^0 = 1.0
        sc_u8[2 * 2 + 1] = 255; // NaN scale on row 2 group 1

        const a_op = try case.mlxInput("a", .float32, &.{ M, K }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &a_f32 } });
        const w_op = try case.mlxInput("w", .uint32, &.{ N, K / 4 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &w_u32 } });
        const sc_op = try case.mlxInput("sc", .uint8, &.{ N, K / 32 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = &sc_u8 } });

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_qqmm(&out, a_op.mlx_arr.?, w_op.mlx_arr.?, sc_op.mlx_arr.?, m.mlx_optional_int.some(32), m.mlx_optional_int.some(8), "mxfp8", empty, empty, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try elemSlice5ExpectShape(out, &[_]c_int{ M, N });
        const p = m.mlx_array_data_float32(out).?;
        try elemSlice5ExpectF32Bits(448.0 * 64.0, p[0]);
        try elemSlice5ExpectF32Bits(448.0 * 64.0, p[1]);
        try std.testing.expect(std.math.isNan(p[2]));
        try elemSlice5ExpectF32Bits(448.0 * 32.0, p[3]);
        try elemSlice5ExpectF32Bits(448.0 * 32.0, p[4]);
        try std.testing.expect(std.math.isNan(p[5]));
        try case.finish();
    }

    // Case D: mlx_gather_qqmm (nvfp4 float w with permuted indices + nvfp4 pre-quantized bf16 with global_scale + sorted_indices rhs path).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1468_0004 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
        const LB: usize = 2;
        const RB: usize = 3;
        const G: usize = 4;
        const M: usize = 2;
        const N: usize = 4;
        const K: usize = 16;
        const a_levels = [_]f32{ 3.0, 6.0 };
        const w_levels = [_]f32{ 3.0, 6.0, 12.0 };
        var a_f32: [LB * M * K]f32 = undefined;
        for (0..LB) |lb| for (0..M) |mi| for (0..K) |j| {
            a_f32[(lb * M + mi) * K + j] = a_levels[lb];
        };
        var w_f32: [RB * N * K]f32 = undefined;
        for (0..RB) |rb| for (0..N) |ni| for (0..K) |j| {
            w_f32[(rb * N + ni) * K + j] = w_levels[rb];
        };
        const li_data = [_]u32{ 1, 0, 1, 0 };
        const ri_data = [_]u32{ 2, 1, 0, 2 };

        const a_op = try case.mlxInput("a", .float32, &.{ LB, M, K }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &a_f32 } });
        const w_op = try case.mlxInput("w", .float32, &.{ RB, N, K }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &w_f32 } });
        const li_op = try case.mlxInput("li", .uint32, &.{G}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &li_data } });
        const ri_op = try case.mlxInput("ri", .uint32, &.{G}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &ri_data } });

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_gather_qqmm(&out, a_op.mlx_arr.?, w_op.mlx_arr.?, empty, li_op.mlx_arr.?, ri_op.mlx_arr.?, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", empty, empty, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try elemSlice5ExpectShape(out, &[_]c_int{ G, M, N });
        const p = m.mlx_array_data_float32(out).?;
        for (0..G) |g| {
            const want: f32 = a_levels[li_data[g]] * w_levels[ri_data[g]] * 16.0;
            for (0..M * N) |j| try elemSlice5ExpectF32Bits(want, p[g * M * N + j]);
        }

        // Sorted rhs path: B=16, E=2 (B/E=8 >= 4), M=1, bf16, pre-quantized nvfp4 + global_scale, K=64.
        const B2: usize = 16;
        const E2: usize = 2;
        const N2: usize = 8;
        const K2: usize = 64;
        const x2_bf: [B2 * K2]u16 = @splat(qs.f32ToBf16(6.0));
        var w2_u32: [E2 * N2 * (K2 / 8)]u32 = @splat(0x2222_2222); // +1.0 for expert 0
        for (N2 * (K2 / 8)..E2 * N2 * (K2 / 8)) |i| w2_u32[i] = 0x4444_4444; // +2.0 for expert 1
        const s2_u8: [E2 * N2 * (K2 / 16)]u8 = @splat(0x38); // 1.0
        var r2_idx: [B2]u32 = undefined;
        for (0..B2) |i| r2_idx[i] = if (i < 8) 0 else 1;
        const gs2 = [_]f32{2688.0};

        const x2_op = try case.mlxInput("x2", .bfloat16, &.{ B2, 1, K2 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &x2_bf } });
        const w2_op = try case.mlxInput("w2", .uint32, &.{ E2, N2, K2 / 8 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &w2_u32 } });
        const s2_op = try case.mlxInput("s2", .uint8, &.{ E2, N2, K2 / 16 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = &s2_u8 } });
        const r2_op = try case.mlxInput("r2", .uint32, &.{B2}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &r2_idx } });
        const g2_op = try case.mlxInput("g2", .float32, &.{1}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gs2 } });

        var out2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_gather_qqmm(&out2, x2_op.mlx_arr.?, w2_op.mlx_arr.?, s2_op.mlx_arr.?, empty, r2_op.mlx_arr.?, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", g2_op.mlx_arr.?, g2_op.mlx_arr.?, true, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out2));
        try elemSlice5ExpectShape(out2, &[_]c_int{ B2, 1, N2 });
        const p2 = m.mlx_array_data_bfloat16(out2).?;
        for (0..B2) |bi| {
            const want: u16 = qs.f32ToBf16(if (bi < 8) 384.0 else 768.0);
            for (0..N2) |ni| try std.testing.expectEqual(want, p2[bi * N2 + ni]);
        }

        // Empty-input parity with Stock MLX (#1468/#1484): M=0, N=0, K=0 for mlx_qqmm and mlx_gather_qqmm.
        {
            const def = m.mlx_optional_int.none();
            var x_m0 = m.mlx_array_new();
            defer _ = m.mlx_array_free(x_m0);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&x_m0, &[_]c_int{ 0, 64 }, 2, .bfloat16, s));
            var w_ok = m.mlx_array_new();
            defer _ = m.mlx_array_free(w_ok);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&w_ok, &[_]c_int{ 32, 64 }, 2, .bfloat16, s));
            var y_m0 = m.mlx_array_new();
            defer _ = m.mlx_array_free(y_m0);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_qqmm(&y_m0, x_m0, w_ok, empty, def, def, "mxfp4", empty, empty, s));
            try elemSlice5ExpectShape(y_m0, &[_]c_int{ 0, 32 });
            try std.testing.expectEqual(m.mlx_dtype.bfloat16, m.mlx_array_dtype(y_m0));

            var x_ok = m.mlx_array_new();
            defer _ = m.mlx_array_free(x_ok);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&x_ok, &[_]c_int{ 4, 64 }, 2, .float32, s));
            var w_n0 = m.mlx_array_new();
            defer _ = m.mlx_array_free(w_n0);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&w_n0, &[_]c_int{ 0, 64 }, 2, .float32, s));
            var y_n0 = m.mlx_array_new();
            defer _ = m.mlx_array_free(y_n0);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_qqmm(&y_n0, x_ok, w_n0, empty, def, def, "mxfp4", empty, empty, s));
            try elemSlice5ExpectShape(y_n0, &[_]c_int{ 4, 0 });

            var x_k0 = m.mlx_array_new();
            defer _ = m.mlx_array_free(x_k0);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&x_k0, &[_]c_int{ 4, 0 }, 2, .float32, s));
            var w_k0 = m.mlx_array_new();
            defer _ = m.mlx_array_free(w_k0);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&w_k0, &[_]c_int{ 32, 0 }, 2, .float32, s));
            var y_k0 = m.mlx_array_new();
            defer _ = m.mlx_array_free(y_k0);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_qqmm(&y_k0, x_k0, w_k0, empty, def, def, "mxfp4", empty, empty, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_k0));
            try elemSlice5ExpectShape(y_k0, &[_]c_int{ 4, 32 });
            for (0..4 * 32) |i| try elemSlice5ExpectF32Bits(0.0, m.mlx_array_data_float32(y_k0).?[i]);

            // gather_qqmm: M=0, empty indices [0], K=0, and float index refusal on empty output.
            var gx_m0 = m.mlx_array_new();
            defer _ = m.mlx_array_free(gx_m0);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&gx_m0, &[_]c_int{ 2, 0, 64 }, 3, .float32, s));
            var gw_ok = m.mlx_array_new();
            defer _ = m.mlx_array_free(gw_ok);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&gw_ok, &[_]c_int{ 3, 32, 64 }, 3, .float32, s));
            var gy_m0 = m.mlx_array_new();
            defer _ = m.mlx_array_free(gy_m0);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_gather_qqmm(&gy_m0, gx_m0, gw_ok, empty, li_op.mlx_arr.?, ri_op.mlx_arr.?, def, def, "mxfp4", empty, empty, false, s));
            try elemSlice5ExpectShape(gy_m0, &[_]c_int{ G, 0, 32 });

            var empty_idx = m.mlx_array_new();
            defer _ = m.mlx_array_free(empty_idx);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&empty_idx, &[_]c_int{0}, 1, .uint32, s));
            var gx_ok = m.mlx_array_new();
            defer _ = m.mlx_array_free(gx_ok);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&gx_ok, &[_]c_int{ 2, 2, 64 }, 3, .float32, s));
            var gy_ei = m.mlx_array_new();
            defer _ = m.mlx_array_free(gy_ei);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_gather_qqmm(&gy_ei, gx_ok, gw_ok, empty, empty_idx, empty_idx, def, def, "mxfp4", empty, empty, false, s));
            try elemSlice5ExpectShape(gy_ei, &[_]c_int{ 0, 2, 32 });

            var bad_idx = m.mlx_array_new();
            defer _ = m.mlx_array_free(bad_idx);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&bad_idx, &[_]c_int{0}, 1, .float32, s));
            var gy_bad = m.mlx_array_new();
            defer _ = m.mlx_array_free(gy_bad);
            try std.testing.expect(m.mlx_gather_qqmm(&gy_bad, gx_ok, gw_ok, empty, bad_idx, empty_idx, def, def, "mxfp4", empty, empty, false, s) != 0);
        }
        try case.finish();
    }
}

test "gpu: #1484 mlx_gather_qqmm per-expert global_scale_w (rhs + qmm matrix paths)" {
    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const empty = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty);
    const def: m.mlx_optional_int = .{ .value = 0, .has_value = false };

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1484_AA01 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .M = 1 }, .{ .one = &.{.M} });

    // E=3 experts, N=64, K=256 (matching test_gather_qqmm_global_scale_matrix_paths).
    const E: usize = 3;
    const N: usize = 64;
    const K: usize = 256;
    const gw_vals = [_]f32{ 2.0, 8.0, 20.0 };
    const gx_val = [_]f32{6.0};
    const gw_arr = (try case.mlxInput("gw_e", .float32, &.{E}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gw_vals } })).mlx_arr.?;
    const gx_arr = (try case.mlxInput("gx_s", .float32, &.{}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gx_val } })).mlx_arr.?;

    // Quantize identical weight slice across all E=3 experts without global_scale, then pass
    // distinct per-expert global_scale_w = [2.0, 8.0, 20.0]. Any bug collapsing global_scale_w
    // to scalar gw[0] diverges by 4x on expert 1 and 10x on expert 2.
    var w_f32: [N * K]f32 = undefined;
    for (0..N * K) |i| {
        const v: i32 = @as(i32, @intCast((i * 17 + 5) % 29)) - 14;
        w_f32[i] = @as(f32, @floatFromInt(v)) * 0.0625;
    }
    const w0_f32 = (try case.mlxInput("w0_f32", .float32, &.{ N, K }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &w_f32 } })).mlx_arr.?;
    var w0_bf16 = m.mlx_array_new();
    defer _ = m.mlx_array_free(w0_bf16);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&w0_bf16, w0_f32, .bfloat16, s));

    var qv0 = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(qv0);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&qv0, w0_bf16, def, def, "nvfp4", empty, s));
    var wq0 = m.mlx_array_new();
    var sc0 = m.mlx_array_new();
    defer {
        _ = m.mlx_array_free(wq0);
        _ = m.mlx_array_free(sc0);
    }
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq0, qv0, 0));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc0, qv0, 1));

    const wq_list = [_]m.mlx_array{ wq0, wq0, wq0 };
    const sc_list = [_]m.mlx_array{ sc0, sc0, sc0 };
    const wq_vec = m.mlx_vector_array_new_data(&wq_list, E);
    defer _ = m.mlx_vector_array_free(wq_vec);
    const sc_vec = m.mlx_vector_array_new_data(&sc_list, E);
    defer _ = m.mlx_vector_array_free(sc_vec);
    var w_q = m.mlx_array_new();
    var sc_w = m.mlx_array_new();
    defer {
        _ = m.mlx_array_free(w_q);
        _ = m.mlx_array_free(sc_w);
    }
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_stack_axis(&w_q, wq_vec, 0, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_stack_axis(&sc_w, sc_vec, 0, s));

    // Path 1: sorted RHS matrix path (B=24, M=1, K=256), identical activation rows across all 3 experts
    // so expert 1 outputs == 4x expert 0 and expert 2 outputs == 10x expert 0, and each matches 2-D mlx_qqmm.
    {
        var x_f32: [24 * K]f32 = undefined;
        for (0..24) |b_i| {
            const slot = b_i % 8;
            for (0..K) |ki| {
                const idx = slot * K + ki;
                x_f32[b_i * K + ki] = @as(f32, @floatFromInt(@as(i32, @intCast((idx * 13 + 7) % 23)) - 11)) * 0.125;
            }
        }
        const x_in = (try case.mlxInput("x_rhs", .float32, &.{ 24, 1, K }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &x_f32 } })).mlx_arr.?;
        var x_bf = m.mlx_array_new();
        defer _ = m.mlx_array_free(x_bf);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&x_bf, x_in, .bfloat16, s));
        var rhs_ids: [24]u32 = undefined;
        for (0..24) |i| rhs_ids[i] = @intCast(i / 8);
        const ri = (try case.mlxInput("ri_rhs", .uint32, &.{24}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &rhs_ids } })).mlx_arr.?;

        var actual = m.mlx_array_new();
        defer _ = m.mlx_array_free(actual);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_gather_qqmm(&actual, x_bf, w_q, sc_w, empty, ri, def, def, "nvfp4", gx_arr, gw_arr, true, s));

        var act_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(act_f32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&act_f32, actual, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(act_f32));
        const a_sl = m.mlx_array_data_float32(act_f32).?[0 .. 24 * N];

        // Compare each expert's 8 rows against direct 2-D mlx_qqmm with scalar gw_vals[e], and check
        // distinct per-expert scaling (4x for expert 1, 10x for expert 2 vs expert 0).
        const x_e0 = (try case.mlxInput("x_e0", .float32, &.{ 8, K }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = x_f32[0 .. 8 * K] } })).mlx_arr.?;
        var x_e0_bf = m.mlx_array_new();
        defer _ = m.mlx_array_free(x_e0_bf);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&x_e0_bf, x_e0, .bfloat16, s));

        for (0..E) |e| {
            var gs_e = m.mlx_array_new();
            defer _ = m.mlx_array_free(gs_e);
            const lo = [_]c_int{@intCast(e)};
            const hi = [_]c_int{@intCast(e + 1)};
            const st = [_]c_int{1};
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&gs_e, gw_arr, &lo, 1, &hi, 1, &st, 1, s));
            var ref_e = m.mlx_array_new();
            var ref_f32 = m.mlx_array_new();
            defer {
                _ = m.mlx_array_free(ref_e);
                _ = m.mlx_array_free(ref_f32);
            }
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_qqmm(&ref_e, x_e0_bf, wq0, sc0, def, def, "nvfp4", gx_arr, gs_e, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&ref_f32, ref_e, .float32, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ref_f32));
            const r_sl = m.mlx_array_data_float32(ref_f32).?[0 .. 8 * N];
            const got_e = a_sl[e * 8 * N .. (e + 1) * 8 * N];
            var max_ref: f32 = 1e-20;
            var max_err: f32 = 0;
            for (got_e, r_sl) |av, rv| {
                try std.testing.expect(std.math.isFinite(av));
                try std.testing.expect(std.math.isFinite(rv));
                max_ref = @max(max_ref, @abs(rv));
                max_err = @max(max_err, @abs(av - rv));
            }
            try std.testing.expect(max_ref > 1e-5);
            try std.testing.expect(max_err / max_ref < 3e-2);
        }
        // Verify expert 2 norm is ~10x expert 0 norm (confirming per-expert global_scale_w[e] indexing).
        var norm0: f64 = 0;
        var norm2: f64 = 0;
        for (0..8 * N) |i| {
            norm0 += @abs(@as(f64, a_sl[i]));
            norm2 += @abs(@as(f64, a_sl[2 * 8 * N + i]));
        }
        try std.testing.expectApproxEqRel(@as(f64, 10.0), norm2 / norm0, 0.05);
    }

    // Path 2: large-M gathered matrix path (B=4, M=64, K=256) + mismatched global_scale_w refusal.
    {
        const x_in = (try case.mlxInput("x_qmm", .bfloat16, &.{ 2, 64, K }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const li = (try case.mlxInput("li_qmm", .uint32, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &.{ 0, 1, 0, 1 } } })).mlx_arr.?;
        const ri = (try case.mlxInput("ri_qmm", .uint32, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &.{ 0, 1, 2, 0 } } })).mlx_arr.?;
        var actual = m.mlx_array_new();
        var act_f32 = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(actual);
            _ = m.mlx_array_free(act_f32);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_gather_qqmm(&actual, x_in, w_q, sc_w, li, ri, def, def, "nvfp4", gx_arr, gw_arr, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&act_f32, actual, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(act_f32));
        try elemSlice5ExpectShape(actual, &[_]c_int{ 4, 64, N });
        // Slot 0 (li=0, ri=0, gw=2.0) vs slot 2 (li=0, ri=2, gw=20.0): exact 10x ratio.
        const q_sl = m.mlx_array_data_float32(act_f32).?[0 .. 4 * 64 * N];
        var n0: f64 = 0;
        var n2: f64 = 0;
        for (0..64 * N) |i| {
            n0 += @abs(@as(f64, q_sl[i]));
            n2 += @abs(@as(f64, q_sl[2 * 64 * N + i]));
        }
        try std.testing.expectApproxEqRel(@as(f64, 10.0), n2 / n0, 0.05);

        // Mismatched global_scale_w shape [4] != E=3 must be refused.
        const bad_gw = (try case.mlxInput("gw_bad", .float32, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &.{ 1, 2, 3, 4 } } })).mlx_arr.?;
        var bad_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(bad_out);
        try std.testing.expect(m.mlx_gather_qqmm(&bad_out, x_in, w_q, sc_w, li, ri, def, def, "nvfp4", gx_arr, bad_gw, false, s) != 0);
    }

    try case.finish();
}

test "gpu: #1468 mlx_to_fp8 and mlx_from_fp8 via MLX unary kernels (contiguous, strided, empty)" {
    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1468_00F8 });
    defer case.deinit();

    // Transposed (col-contiguous) [2, 4] -> [4, 2] AND truly non-contiguous strided slice (step 2) roundtrip across f32, f16, bf16.
    const vals = [_]f32{ 0.0, -0.0, 0.5, 1.0, 1.5, -2.0, 4.0, 448.0 };
    const a_op = try case.mlxInput("a", .float32, &.{ 2, 4 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &vals } });
    var a_t = m.mlx_array_new();
    defer _ = m.mlx_array_free(a_t);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&a_t, a_op.mlx_arr.?, s));
    var a_strided = m.mlx_array_new();
    defer _ = m.mlx_array_free(a_strided);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&a_strided, a_op.mlx_arr.?, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 2, 4 }, 2, &[_]c_int{ 1, 2 }, 2, s));

    for ([_]m.mlx_dtype{ .float32, .float16, .bfloat16 }) |dt| {
        // Col-contiguous transposed view (output inherits col-contiguous strides like MLX)
        var x = m.mlx_array_new();
        defer _ = m.mlx_array_free(x);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&x, a_t, dt, s));
        var fp8 = m.mlx_array_new();
        defer _ = m.mlx_array_free(fp8);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_to_fp8(&fp8, x, s));
        var back = m.mlx_array_new();
        defer _ = m.mlx_array_free(back);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_from_fp8(&back, fp8, dt, s));
        var back_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(back_f32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&back_f32, back, .float32, s));
        var back_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(back_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&back_c, back_f32, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(back_c));
        try elemSlice5ExpectShape(back_c, &[_]c_int{ 4, 2 });
        const got = m.mlx_array_data_float32(back_c).?;
        for (0..4) |r| for (0..2) |c| {
            try elemSlice5ExpectF32Bits(vals[c * 4 + r], got[r * 2 + c]);
        };

        // Truly non-contiguous strided slice (gn1_ToFP8 / gn1_FromFP8)
        var xs = m.mlx_array_new();
        defer _ = m.mlx_array_free(xs);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&xs, a_strided, dt, s));
        var fp8_s = m.mlx_array_new();
        defer _ = m.mlx_array_free(fp8_s);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_to_fp8(&fp8_s, xs, s));
        var back_s = m.mlx_array_new();
        defer _ = m.mlx_array_free(back_s);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_from_fp8(&back_s, fp8_s, dt, s));
        var bs_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(bs_f32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&bs_f32, back_s, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(bs_f32));
        try elemSlice5ExpectShape(bs_f32, &[_]c_int{ 2, 2 });
        const got_s = m.mlx_array_data_float32(bs_f32).?;
        for (0..2) |r| for (0..2) |c| {
            try elemSlice5ExpectF32Bits(vals[r * 4 + c * 2], got_s[r * 2 + c]);
        };
    }

    // Empty input [0, 4] succeeds with empty uint8 / float output.
    var empty_f32 = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty_f32);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&empty_f32, &[_]c_int{ 0, 4 }, 2, .float32, s));
    var empty_fp8 = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty_fp8);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_to_fp8(&empty_fp8, empty_f32, s));
    try elemSlice5ExpectShape(empty_fp8, &[_]c_int{ 0, 4 });
    var empty_back = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty_back);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_from_fp8(&empty_back, empty_fp8, .bfloat16, s));
    try elemSlice5ExpectShape(empty_back, &[_]c_int{ 0, 4 });
    try case.finish();
}

test "gpu: #1369 mlx_addmm adds the right elements of a column c sliced from a wider array" {
    // MLX 0.33.0 steps through this c by its last stride, 1 instead of 3 (`matmul.cpp:1408`), so
    // the expected values come from the CPU. All values are small integers: no rounding, no order.
    const m = quickmlx.mlx;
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
    const m = quickmlx.mlx;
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

test "gpu: #667 quickgroup-nax qs_q4_g64_gemm_nax_smallm_bf16 and qs_q4_g64_mlx_qmv_nax_bf16 vs CPU f64" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try common.requireNax(ctx.dev.info, "#667 quickgroup-nax qs_q4_g64_gemm_nax_smallm_bf16");

    const LS = test_operands.LayoutSpec;
    const alloc = std.testing.allocator;

    // 1. qs_q4_g64_gemm_nax_smallm_bf16: M in [2..15], N >= 8192, K >= 64, .fast_lossless via ops.q4G64Gemm.
    {
        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x0667_4200 });
        defer case.deinit();
        const d = try case.dims(.{ .M = 5, .N = 8192, .K = 128, .KW = 16, .NG64 = 2 });
        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);
        const KW: usize = @intCast(d.KW);
        const NG: usize = @intCast(d.NG64);

        const sc_h = try alloc.alloc(u16, N * NG);
        defer alloc.free(sc_h);
        for (sc_h, 0..) |*v, i| v.* = qs.f32ToBf16(0.02 + 0.01 * @as(f32, @floatFromInt(i % 7)));

        const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{
            .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .x, .fast_nax_smallm),
        });
        const wq = try case.input("wq", .uint32, &.{ d.N, d.KW }, .{
            .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .w_q, .fast_nax_smallm),
        });
        const sc = try case.input("sc", .bfloat16, &.{ d.N, d.NG64 }, .{
            .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .scales, .fast_nax_smallm),
            .set = .{ .literal_u16 = sc_h },
        });
        const bi = try case.input("bi", .bfloat16, &.{ d.N, d.NG64 }, .{
            .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .biases, .fast_nax_smallm),
        });
        const y1 = try case.output("y1", .bfloat16, &.{ d.M, d.N }, .{
            .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .y, .fast_nax_smallm),
        });
        const y2 = try case.output("y2", .bfloat16, &.{ d.M, d.N }, .{
            .layout = LS.fromContract(ops_host.ops.q4_g64_gemm_contract, .y, .fast_nax_smallm),
        });

        for ([_]*test_operands.Operand{ y1, y2 }) |dst| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try ops_host.ops.q4G64Gemm(ctx.dev, &ctx.pipelines, &enc, x.tensor, wq.tensor, sc.tensor, bi.tensor, dst.tensor, .fast_lossless);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try y1.expectSameAs(u16, y2);

        const xs = try x.logical(u16);
        const wqs = try wq.logical(u32);
        const scs = try sc.logical(u16);
        const bis = try bi.logical(u16);
        const want = try alloc.alloc(u16, M * N);
        defer alloc.free(want);
        const fl = try alloc.alloc(f32, M * N);
        defer alloc.free(fl);
        for (0..N) |ni| {
            var w_row: [128]f32 = undefined;
            for (0..KW) |kw| {
                const word = wqs[ni * KW + kw];
                const g = (kw * 8) / 64;
                const s_v = qs.bf16ToF32(scs[ni * NG + g]);
                const b_v = qs.bf16ToF32(bis[ni * NG + g]);
                for (0..8) |sub| {
                    const nib: u32 = (word >> @intCast(sub * 4)) & 0xF;
                    w_row[kw * 8 + sub] = @as(f32, @floatFromInt(nib)) * s_v + b_v;
                }
            }
            for (0..M) |mi| {
                var acc: f64 = 0.0;
                var abs_sum: f64 = 0.0;
                for (0..K) |ki| {
                    const term = @as(f64, qs.bf16ToF32(xs[mi * K + ki])) * @as(f64, w_row[ki]);
                    acc += term;
                    abs_sum += @abs(term);
                }
                want[mi * N + ni] = qs.f32ToBf16(@floatCast(acc));
                fl[mi * N + ni] = @floatCast((2.0 * @as(f64, test_operands.fp32Gamma(K)) + @as(f64, test_operands.BF16_1ULP_REL)) * abs_sum);
            }
        }
        try y1.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
        try y2.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
        try case.finish();
    }

    // 2. qs_q4_g64_mlx_qmv_nax_bf16: M in (8..16], N >= 512 (%32==0), K >= 1024 (%128==0), 16B aligned.
    {
        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x0667_4201 });
        defer case.deinit();
        const d = try case.dims(.{ .M = 11, .N = 512, .K = 1024, .KW = 128, .NG64 = 16 });
        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);
        const KW: usize = @intCast(d.KW);
        const NG: usize = @intCast(d.NG64);

        const sc_h = try alloc.alloc(u16, N * NG);
        defer alloc.free(sc_h);
        for (sc_h, 0..) |*v, i| v.* = qs.f32ToBf16(0.015 + 0.005 * @as(f32, @floatFromInt(i % 5)));

        const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{
            .layout = LS.fromContract(ops_host.mlx_nax_qmm.q4_g64_mlx_contract, .x, .qmv_nax),
        });
        const wq = try case.input("wq", .uint32, &.{ d.N, d.KW }, .{
            .layout = LS.fromContract(ops_host.mlx_nax_qmm.q4_g64_mlx_contract, .w_q, .qmv_nax),
        });
        const sc = try case.input("sc", .bfloat16, &.{ d.N, d.NG64 }, .{
            .layout = LS.fromContract(ops_host.mlx_nax_qmm.q4_g64_mlx_contract, .scales, .qmv_nax),
            .set = .{ .literal_u16 = sc_h },
        });
        const bi = try case.input("bi", .bfloat16, &.{ d.N, d.NG64 }, .{
            .layout = LS.fromContract(ops_host.mlx_nax_qmm.q4_g64_mlx_contract, .biases, .qmv_nax),
        });
        const y1 = try case.output("y1", .bfloat16, &.{ d.M, d.N }, .{
            .layout = LS.fromContract(ops_host.mlx_nax_qmm.q4_g64_mlx_contract, .y, .qmv_nax),
        });
        const y2 = try case.output("y2", .bfloat16, &.{ d.M, d.N }, .{
            .layout = LS.fromContract(ops_host.mlx_nax_qmm.q4_g64_mlx_contract, .y, .qmv_nax),
        });

        for ([_]*test_operands.Operand{ y1, y2 }) |dst| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try ops_host.mlx_nax_qmm.q4G64Mlx(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                x.tensor,
                wq.tensor,
                sc.tensor,
                bi.tensor,
                dst.tensor,
                @intCast(d.M),
                @intCast(d.N),
                @intCast(d.K),
                null,
                ops_host.mlx_nax_qmm.DEFAULT_DISPATCH_MODE,
                .mlx,
            );
            enc.end();
            _ = try cb.commitAndWait();
        }
        try y1.expectSameAs(u16, y2);

        const xs = try x.logical(u16);
        const wqs = try wq.logical(u32);
        const scs = try sc.logical(u16);
        const bis = try bi.logical(u16);
        const want = try alloc.alloc(u16, M * N);
        defer alloc.free(want);
        const fl = try alloc.alloc(f32, M * N);
        defer alloc.free(fl);
        for (0..N) |ni| {
            var w_row: [1024]f32 = undefined;
            for (0..KW) |kw| {
                const word = wqs[ni * KW + kw];
                const g = (kw * 8) / 64;
                const s_v = qs.bf16ToF32(scs[ni * NG + g]);
                const b_v = qs.bf16ToF32(bis[ni * NG + g]);
                for (0..8) |sub| {
                    const nib: u32 = (word >> @intCast(sub * 4)) & 0xF;
                    w_row[kw * 8 + sub] = @as(f32, @floatFromInt(nib)) * s_v + b_v;
                }
            }
            for (0..M) |mi| {
                var acc: f64 = 0.0;
                var abs_sum: f64 = 0.0;
                for (0..K) |ki| {
                    const term = @as(f64, qs.bf16ToF32(xs[mi * K + ki])) * @as(f64, w_row[ki]);
                    acc += term;
                    abs_sum += @abs(term);
                }
                want[mi * N + ni] = qs.f32ToBf16(@floatCast(acc));
                fl[mi * N + ni] = @floatCast((2.0 * @as(f64, test_operands.fp32Gamma(K)) + @as(f64, test_operands.BF16_1ULP_REL)) * abs_sum);
            }
        }
        try y1.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
        try y2.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
        try case.finish();
    }

    // 3. Production quickgroup-nax kernels (`qs_fus__nax_bf16_gemm_nt_nax`,
    //    `qs_fus__nax_bf16_gemm_nn_nax`, `qs_fus__nax_q4_g64_gemm_nax_bf16`) vs CPU f64 + 0-ULP determinism.
    {
        const pso_nt = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, try ops_host.ops.naxOpBundle("qs_fus__nax_bf16_gemm_nt_nax", .fast_lossless, .native));
        const pso_nn = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, try ops_host.ops.naxOpBundle("qs_fus__nax_bf16_gemm_nn_nax", .fast_lossless, .native));
        const pso_q4 = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, try ops_host.ops.naxOpBundle("qs_fus__nax_q4_g64_gemm_nax_bf16", .fast_lossless, .native));
        const tt = qs.op_contract.mintTestTicket();

        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x0667_4202 });
        defer case.deinit();
        const d = try case.dims(.{ .M = 37, .N = 71, .K = 128, .KW = 16, .NG64 = 2 });
        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);
        const KW: usize = @intCast(d.KW);
        const NG: usize = @intCast(d.NG64);

        const sc_h = try alloc.alloc(u16, N * NG);
        defer alloc.free(sc_h);
        for (sc_h, 0..) |*v, i| v.* = qs.f32ToBf16(0.02 + 0.01 * @as(f32, @floatFromInt(i % 7)));

        const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{ .layout = .packed_no_contract });
        const w_nt = try case.input("w_nt", .bfloat16, &.{ d.N, d.K }, .{ .layout = .packed_no_contract });
        const w_nn = try case.input("w_nn", .bfloat16, &.{ d.K, d.N }, .{ .layout = .packed_no_contract });
        const wq = try case.input("wq", .uint32, &.{ d.N, d.KW }, .{ .layout = .packed_no_contract });
        const sc = try case.input("sc", .bfloat16, &.{ d.N, d.NG64 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = sc_h },
        });
        const bi = try case.input("bi", .bfloat16, &.{ d.N, d.NG64 }, .{ .layout = .packed_no_contract });

        const y_nt1 = try case.output("y_nt1", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
        const y_nt2 = try case.output("y_nt2", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
        const y_nn1 = try case.output("y_nn1", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
        const y_nn2 = try case.output("y_nn2", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
        const y_q41 = try case.output("y_q41", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
        const y_q42 = try case.output("y_q42", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });

        const params: ops_host.ops.QsGemmParams = .{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K), .swizzle_log = 0 };
        const tm: u32 = @intCast((M + 63) / 64);
        const tn: u32 = @intCast((N + 63) / 64);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        inline for (.{ y_nt1.tensor, y_nt2.tensor }) |dst| {
            try enc.bindPipeline(tt, pso_nt);
            try enc.setTensorReadOnly(x.tensor, 0);
            try enc.setTensorReadOnly(w_nt.tensor, 1);
            try enc.setTensor(dst, 2);
            try enc.setValue(ops_host.ops.QsGemmParams, &params, 3);
            try enc.launchThreadgroups(tt, .{ tm, tn, 1 }, .{ 128, 1, 1 });
        }
        inline for (.{ y_nn1.tensor, y_nn2.tensor }) |dst| {
            try enc.bindPipeline(tt, pso_nn);
            try enc.setTensorReadOnly(x.tensor, 0);
            try enc.setTensorReadOnly(w_nn.tensor, 1);
            try enc.setTensor(dst, 2);
            try enc.setValue(ops_host.ops.QsGemmParams, &params, 3);
            try enc.launchThreadgroups(tt, .{ tm, tn, 1 }, .{ 128, 1, 1 });
        }
        inline for (.{ y_q41.tensor, y_q42.tensor }) |dst| {
            try enc.bindPipeline(tt, pso_q4);
            try enc.setTensorReadOnly(x.tensor, 0);
            try enc.setTensorReadOnly(wq.tensor, 1);
            try enc.setTensorReadOnly(sc.tensor, 2);
            try enc.setTensorReadOnly(bi.tensor, 3);
            try enc.setTensor(dst, 4);
            try enc.setValue(ops_host.ops.QsGemmParams, &params, 5);
            try enc.launchThreadgroups(tt, .{ tm, tn, 1 }, .{ 128, 1, 1 });
        }
        enc.end();
        _ = try cb.commitAndWait();

        try y_nt1.expectSameAs(u16, y_nt2);
        try y_nn1.expectSameAs(u16, y_nn2);
        try y_q41.expectSameAs(u16, y_q42);

        const xs = try x.logical(u16);
        const wnts = try w_nt.logical(u16);
        const wnns = try w_nn.logical(u16);
        const wqs = try wq.logical(u32);
        const scs = try sc.logical(u16);
        const bis = try bi.logical(u16);

        const want_nt = try alloc.alloc(u16, M * N);
        defer alloc.free(want_nt);
        const fl_nt = try alloc.alloc(f32, M * N);
        defer alloc.free(fl_nt);
        const want_nn = try alloc.alloc(u16, M * N);
        defer alloc.free(want_nn);
        const fl_nn = try alloc.alloc(f32, M * N);
        defer alloc.free(fl_nn);
        const want_q4 = try alloc.alloc(u16, M * N);
        defer alloc.free(want_q4);
        const fl_q4 = try alloc.alloc(f32, M * N);
        defer alloc.free(fl_q4);

        const tol_scale: f64 = 2.0 * @as(f64, test_operands.fp32Gamma(K)) + @as(f64, test_operands.BF16_1ULP_REL);
        for (0..N) |ni| {
            var w_q4_row: [128]f32 = undefined;
            for (0..KW) |kw| {
                const word = wqs[ni * KW + kw];
                const g = (kw * 8) / 64;
                const s_v = qs.bf16ToF32(scs[ni * NG + g]);
                const b_v = qs.bf16ToF32(bis[ni * NG + g]);
                for (0..8) |sub| {
                    const nib: u32 = (word >> @intCast(sub * 4)) & 0xF;
                    w_q4_row[kw * 8 + sub] = qs.bf16ToF32(qs.f32ToBf16(@as(f32, @floatFromInt(nib)) * s_v + b_v));
                }
            }
            for (0..M) |mi| {
                var acc_nt: f64 = 0.0;
                var abs_nt: f64 = 0.0;
                var acc_nn: f64 = 0.0;
                var abs_nn: f64 = 0.0;
                var acc_q4: f64 = 0.0;
                var abs_q4: f64 = 0.0;
                for (0..K) |ki| {
                    const xv: f64 = qs.bf16ToF32(xs[mi * K + ki]);
                    const t_nt = xv * @as(f64, qs.bf16ToF32(wnts[ni * K + ki]));
                    acc_nt += t_nt;
                    abs_nt += @abs(t_nt);
                    const t_nn = xv * @as(f64, qs.bf16ToF32(wnns[ki * N + ni]));
                    acc_nn += t_nn;
                    abs_nn += @abs(t_nn);
                    const t_q4 = xv * @as(f64, w_q4_row[ki]);
                    acc_q4 += t_q4;
                    abs_q4 += @abs(t_q4);
                }
                want_nt[mi * N + ni] = qs.f32ToBf16(@floatCast(acc_nt));
                fl_nt[mi * N + ni] = @floatCast(tol_scale * abs_nt);
                want_nn[mi * N + ni] = qs.f32ToBf16(@floatCast(acc_nn));
                fl_nn[mi * N + ni] = @floatCast(tol_scale * abs_nn);
                want_q4[mi * N + ni] = qs.f32ToBf16(@floatCast(acc_q4));
                fl_q4[mi * N + ni] = @floatCast(tol_scale * abs_q4);
            }
        }
        try y_nt1.expectBf16Floors(want_nt, fl_nt, test_operands.BF16_2ULP_REL);
        try y_nt2.expectBf16Floors(want_nt, fl_nt, test_operands.BF16_2ULP_REL);
        try y_nn1.expectBf16Floors(want_nn, fl_nn, test_operands.BF16_2ULP_REL);
        try y_nn2.expectBf16Floors(want_nn, fl_nn, test_operands.BF16_2ULP_REL);
        try y_q41.expectBf16Floors(want_q4, fl_q4, test_operands.BF16_2ULP_REL);
        try y_q42.expectBf16Floors(want_q4, fl_q4, test_operands.BF16_2ULP_REL);
        try case.finish();
    }
}
