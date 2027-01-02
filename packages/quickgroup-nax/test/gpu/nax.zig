//! The NAX kernels of quickgroup-nax (quantized matmul, GEMM, SDPA) on Metal against f64 references on the CPU.
//! gpu_tests.zig imports this file.

const std = @import("std");
const qs = @import("quicksilver");
const ops_host = @import("quickgroup_ops_host");
const test_operands = @import("qs_test_support").test_operands;
const common = @import("qs_test_support").gpu_common;
const requireNax = common.requireNax;
const hostRefQ4G64 = common.hostRefQ4G64;

/// Host Q2-G64 reference + analytical per-element Higham floors matching `hostRefQ4G64`.
fn hostRefQ2G64(
    allocator: std.mem.Allocator,
    x_bf16: []const u16,
    w_q: []const u32,
    scales: []const u16,
    biases: []const u16,
    out: []u16,
    floors: []f32,
    M: usize,
    N: usize,
    K: usize,
) !void {
    @setRuntimeSafety(false);
    const ng64 = K / 64;
    const k_words = K / 16;
    const floor_coeff: f64 = 2.0 * @as(f64, test_operands.fp32Gamma(K)) + @as(f64, test_operands.BF16_1ULP_REL);

    const w_row = try allocator.alloc(f32, K);
    defer allocator.free(w_row);
    for (0..N) |n| {
        for (0..ng64) |g| {
            const s_val = qs.bf16ToF32(scales[n * ng64 + g]);
            const b_val = qs.bf16ToF32(biases[n * ng64 + g]);
            const base_k = g * 64;
            for (0..4) |w_off| {
                const word = w_q[n * k_words + g * 4 + w_off];
                inline for (0..16) |q_i| {
                    const q: f32 = @floatFromInt((word >> @as(u5, @intCast(q_i * 2))) & 0x3);
                    w_row[base_k + w_off * 16 + q_i] = q * s_val + b_val;
                }
            }
        }
        for (0..M) |m| {
            var acc: f64 = 0.0;
            var abs_sum: f64 = 0.0;
            const xr = x_bf16[m * K ..][0..K];
            for (0..K) |k| {
                const term = @as(f64, qs.bf16ToF32(xr[k])) * @as(f64, w_row[k]);
                acc += term;
                abs_sum += @abs(term);
            }
            out[m * N + n] = qs.f32ToBf16(@floatCast(acc));
            floors[m * N + n] = @floatCast(floor_coeff * abs_sum);
        }
    }
}

test "gpu: #667 quickgroup-nax qs_mlx_nax_qmm all 33 remaining Q4/Q2 kernels vs CPU f64" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "#667 quickgroup-nax qs_mlx_nax_qmm");
    const LS = test_operands.LayoutSpec;
    const qmm = ops_host.mlx_nax_qmm;
    const dev_class = qmm.detectDeviceClass(ctx.dev);
    const cores = qmm.gpuCoreCount(ctx.dev);

    const QmmSpec = struct {
        bits: u32,
        M: u32,
        N: u32,
        K: u32,
        x_unaligned2: bool,
        mode: qmm.QmmDispatchMode,
        expect_plan: qmm.DispatchPlan,
        expect_split_k_gt1: bool = false,
        expect_copy_x: bool = false,
        seed: u64,
    };

    // SKU-independent N for qmm_int_nax split_k=2: 1.5*cores <= tiles_n <= 2.0*cores with M=35 (tiles_m=1), K=512.
    const int_splitk_tiles_n: u32 = @max(@as(u32, 1), (3 * cores + 1) / 2);
    const int_splitk_N: u32 = int_splitk_tiles_n * 64;

    const specs = [_]QmmSpec{
        // Q4 & Q2 qmv_quad_d64 (edge N=67 non-multiple of 64)
        .{ .bits = 4, .M = 1, .N = 67, .K = 64, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_quad, .seed = 0x0667_5001 },
        .{ .bits = 2, .M = 1, .N = 67, .K = 64, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_quad, .seed = 0x0667_5002 },
        // Q4 & Q2 qmv_general (M=1, K%512!=0, edge N=37)
        .{ .bits = 4, .M = 1, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_general, .seed = 0x0667_5003 },
        .{ .bits = 2, .M = 1, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_general, .seed = 0x0667_5004 },
        // Q4 & Q2 qmv_fast (M=1, K%512==0, edge N=37)
        .{ .bits = 4, .M = 1, .N = 37, .K = 512, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_fast, .seed = 0x0667_5005 },
        .{ .bits = 2, .M = 1, .N = 37, .K = 512, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_fast, .seed = 0x0667_5006 },
        // Q4 qmv_wide_vec nv2,5,6,7 + unaligned u32_nv8
        .{ .bits = 4, .M = 2, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_5007 },
        .{ .bits = 4, .M = 5, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_5008 },
        .{ .bits = 4, .M = 6, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_5009 },
        .{ .bits = 4, .M = 7, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_500A },
        .{ .bits = 4, .M = 5, .N = 37, .K = 192, .x_unaligned2 = true, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_500B },
        // Q2 qmv_wide nv2..nv8 + unaligned u16_nv8
        .{ .bits = 2, .M = 2, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_500C },
        .{ .bits = 2, .M = 3, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_500D },
        .{ .bits = 2, .M = 4, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_500E },
        .{ .bits = 2, .M = 5, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_500F },
        .{ .bits = 2, .M = 6, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_5010 },
        .{ .bits = 2, .M = 7, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_5011 },
        .{ .bits = 2, .M = 8, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_5012 },
        .{ .bits = 2, .M = 5, .N = 37, .K = 192, .x_unaligned2 = true, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_5013 },
        // Q4 & Q2 qmm_nax_tgp bm32_aln0, bm32_aln1, bm64_aln0, bm64_aln1
        .{ .bits = 4, .M = 17, .N = 67, .K = 4160, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmm_nax_tgp, .seed = 0x0667_5014 },
        .{ .bits = 4, .M = 17, .N = 64, .K = 4160, .x_unaligned2 = true, .mode = .bf16, .expect_plan = .qmm_nax_tgp, .seed = 0x0667_5015 },
        .{ .bits = 4, .M = 35, .N = 67, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmm_nax_tgp, .seed = 0x0667_5016 },
        .{ .bits = 4, .M = 35, .N = 64, .K = 192, .x_unaligned2 = true, .mode = .bf16, .expect_plan = .qmm_nax_tgp, .seed = 0x0667_5017 },
        .{ .bits = 2, .M = 17, .N = 67, .K = 4160, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmm_nax_tgp, .seed = 0x0667_5018 },
        .{ .bits = 2, .M = 17, .N = 64, .K = 4160, .x_unaligned2 = true, .mode = .bf16, .expect_plan = .qmm_nax_tgp, .seed = 0x0667_5019 },
        .{ .bits = 2, .M = 35, .N = 67, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmm_nax_tgp, .seed = 0x0667_501A },
        .{ .bits = 2, .M = 35, .N = 64, .K = 192, .x_unaligned2 = true, .mode = .bf16, .expect_plan = .qmm_nax_tgp, .seed = 0x0667_501B },
        // Q2 qmm_nax_staged
        .{ .bits = 2, .M = 35, .N = 64, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmm_nax_staged, .seed = 0x0667_501C },
        // Q4 & Q2 qmm_splitk_nax + qs_mlx_bf16_copy + qs_mlx_qmm_splitk_accum_bf16_f32
        .{ .bits = 4, .M = 35, .N = 64, .K = 512, .x_unaligned2 = true, .mode = .bf16, .expect_plan = .qmm_splitk_nax, .expect_split_k_gt1 = true, .expect_copy_x = true, .seed = 0x0667_501D },
        .{ .bits = 2, .M = 35, .N = 64, .K = 512, .x_unaligned2 = true, .mode = .bf16, .expect_plan = .qmm_splitk_nax, .expect_split_k_gt1 = true, .expect_copy_x = true, .seed = 0x0667_501E },
        // Q4 qmm_int_nax split-K (qs_q4_g64_mlx_qmm_t_int_nax_splitk_bf16)
        .{ .bits = 4, .M = 35, .N = int_splitk_N, .K = 512, .x_unaligned2 = false, .mode = .int8_auto, .expect_plan = .qmm_int_nax, .expect_split_k_gt1 = true, .seed = 0x0667_501F },
    };

    for (specs) |sp| {
        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = sp.seed });
        defer case.deinit();

        const M: usize = sp.M;
        const N: usize = sp.N;
        const K: usize = sp.K;
        const pack: usize = 32 / sp.bits;
        const KW: usize = K / pack;
        const NG: usize = K / 64;

        const MNK = struct { M: i32, N: i32, K: i32 };
        const mnk: MNK = .{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
        const d = if (sp.M == 1)
            try case.dimsAllow(mnk, .{ .one = &.{.M} })
        else
            try case.dims(mnk);
        const kw_i32: i32 = @intCast(KW);
        const ng_i32: i32 = @intCast(NG);

        const sc_h = try alloc.alloc(u16, N * NG);
        defer alloc.free(sc_h);
        for (sc_h, 0..) |*v, i| v.* = qs.f32ToBf16(0.015 + 0.004 * @as(f32, @floatFromInt(i % 5)));

        const x_pad_len: i32 = @intCast(M * K + (if (sp.x_unaligned2) @as(usize, 1) else @as(usize, 0)));
        const x_op = try case.input("x", .bfloat16, if (sp.x_unaligned2) &.{x_pad_len} else &.{ d.M, d.K }, .{
            .layout = .packed_no_contract,
        });
        var x_ten = x_op.tensor;
        if (sp.x_unaligned2) {
            x_ten = try x_op.tensor.subviewBytes(2, M * K * 2);
            x_ten.ndim = 2;
            x_ten.shape[0] = d.M;
            x_ten.shape[1] = d.K;
            x_ten.strides[0] = d.K;
            x_ten.strides[1] = 1;
        }
        const wq_op = try case.input("wq", .uint32, &.{ d.N, kw_i32 }, .{
            .layout = .packed_no_contract,
        });
        const sc_op = try case.input("sc", .bfloat16, &.{ d.N, ng_i32 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = sc_h },
        });
        const bi_op = try case.input("bi", .bfloat16, &.{ d.N, ng_i32 }, .{
            .layout = .packed_no_contract,
        });
        const y1 = try case.output("y1", .bfloat16, &.{ d.M, d.N }, .{
            .layout = .packed_no_contract,
        });
        const y2 = try case.output("y2", .bfloat16, &.{ d.M, d.N }, .{
            .layout = .packed_no_contract,
        });

        const details = qmm.selectDispatchPlanDetailsWithMode(
            dev_class,
            ctx.dev.info.supportsNax(),
            cores,
            x_ten.byteOffset(),
            wq_op.tensor.byteOffset(),
            sc_op.tensor.byteOffset(),
            sp.M,
            sp.N,
            sp.K,
            sp.bits,
            sp.mode,
        );
        try std.testing.expectEqual(sp.expect_plan, details.plan);
        try std.testing.expectEqual(sp.expect_split_k_gt1, details.split_k > 1);
        try std.testing.expectEqual(sp.expect_copy_x, details.copy_x);

        const sb = qmm.scratchBytesNeededWithMode(
            ctx.dev,
            sp.M,
            sp.N,
            sp.K,
            sp.bits,
            x_ten.byteOffset(),
            wq_op.tensor.byteOffset(),
            sc_op.tensor.byteOffset(),
            sp.mode,
        );
        const scratch_ten: ?qs.Tensor = if (sb > 0) (try case.scratch("scratch", .uint8, &.{@intCast(sb)}, .{
            .layout = LS.packed_no_contract,
        })).tensor else null;

        for ([_]*test_operands.Operand{ y1, y2 }) |dst| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            if (sp.bits == 4) {
                try qmm.q4G64Mlx(ctx.dev, &ctx.pipelines, &enc, x_ten, wq_op.tensor, sc_op.tensor, bi_op.tensor, dst.tensor, sp.M, sp.N, sp.K, scratch_ten, sp.mode, .mlx);
            } else {
                try qmm.q2G64Mlx(ctx.dev, &ctx.pipelines, &enc, x_ten, wq_op.tensor, sc_op.tensor, bi_op.tensor, dst.tensor, sp.M, sp.N, sp.K, scratch_ten, .mlx);
            }
            enc.end();
            _ = try cb.commitAndWait();
        }
        try y1.expectSameAs(u16, y2);

        const xs_full = try x_op.logical(u16);
        const xs = if (sp.x_unaligned2) xs_full[1 .. 1 + M * K] else xs_full;
        const wqs = try wq_op.logical(u32);
        const scs = try sc_op.logical(u16);
        const bis = try bi_op.logical(u16);
        const want = try alloc.alloc(u16, M * N);
        defer alloc.free(want);
        const fl = try alloc.alloc(f32, M * N);
        defer alloc.free(fl);
        if (sp.bits == 4) {
            try hostRefQ4G64(alloc, xs, wqs, scs, bis, want, fl, M, N, K, sp.mode.int8Enabled());
        } else {
            try hostRefQ2G64(alloc, xs, wqs, scs, bis, want, fl, M, N, K);
        }
        try y1.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
        try y2.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
        try case.finish();
    }
}


/// Fast SIMD host BF16 GEMM reference (`Y[M, N] = X[M, K] @ W[K, N]` when `!tb` else `X[M, K] @ W[N, K]^T`)
/// with Higham analytical error floors (`2 * gamma_K * sum|x*w|`).
fn hostRefBf16Gemm(
    allocator: std.mem.Allocator,
    x_bf16: []const u16,
    w_bf16: []const u16,
    out: []u16,
    floors: []f32,
    M: usize,
    N: usize,
    K: usize,
    transpose_b: bool,
) !void {
    @setRuntimeSafety(false);
    const Vec8 = @Vector(8, f32);
    const k_pad = ((K + 7) / 8) * 8;
    const floor_coeff: f64 = 2.0 * @as(f64, test_operands.fp32Gamma(K));

    const x_f = try allocator.alloc(f32, M * k_pad);
    defer allocator.free(x_f);
    @memset(x_f, 0.0);
    for (0..M) |m| {
        for (0..K) |k| x_f[m * k_pad + k] = qs.bf16ToF32(x_bf16[m * K + k]);
    }

    const w_t = try allocator.alloc(f32, N * k_pad);
    defer allocator.free(w_t);
    @memset(w_t, 0.0);
    if (transpose_b) {
        for (0..N) |n| {
            for (0..K) |k| w_t[n * k_pad + k] = qs.bf16ToF32(w_bf16[n * K + k]);
        }
    } else {
        for (0..K) |k| {
            for (0..N) |n| w_t[n * k_pad + k] = qs.bf16ToF32(w_bf16[k * N + n]);
        }
    }

    for (0..M) |m| {
        const xr = x_f[m * k_pad ..][0..k_pad];
        for (0..N) |n| {
            const wr = w_t[n * k_pad ..][0..k_pad];
            var v_acc: Vec8 = @splat(0.0);
            var v_abs: Vec8 = @splat(0.0);
            var k: usize = 0;
            while (k < k_pad) : (k += 8) {
                const xv: Vec8 = xr[k..][0..8].*;
                const wv: Vec8 = wr[k..][0..8].*;
                v_acc = @mulAdd(Vec8, xv, wv, v_acc);
                v_abs += @abs(xv * wv);
            }
            out[m * N + n] = qs.f32ToBf16(@reduce(.Add, v_acc));
            floors[m * N + n] = @floatCast(floor_coeff * @as(f64, @reduce(.Add, v_abs)));
        }
    }
}

test "gpu: #667 quickgroup-nax qs_mlx_nax_gemm all 81 thin/fused/splitk kernels vs CPU f64" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "#667 quickgroup-nax qs_mlx_nax_gemm");
    const gemm = ops_host.mlx_nax_gemm;
    const LS = test_operands.LayoutSpec;

    // 1. All 8 thin kernels (sn in {1,2} x aligned_nk in {0,1} x {NN,NT}) + production fused & splitk end-to-end.
    const ProdCase = struct {
        M: u32,
        N: u32,
        K: u32,
        tb: bool,
        want_kind: gemm.DispatchKind,
        seed: u64,
    };
    const prod_cases = [_]ProdCase{
        // thin sn=1, ank=0 (NN, NT)
        .{ .M = 19, .N = 37, .K = 140, .tb = false, .want_kind = .thin, .seed = 0x0667_6001 },
        .{ .M = 19, .N = 37, .K = 140, .tb = true, .want_kind = .thin, .seed = 0x0667_6002 },
        // thin sn=1, ank=1 (NN, NT)
        .{ .M = 35, .N = 32, .K = 256, .tb = false, .want_kind = .thin, .seed = 0x0667_6003 },
        .{ .M = 35, .N = 32, .K = 256, .tb = true, .want_kind = .thin, .seed = 0x0667_6004 },
        // thin sn=2, ank=0 (NN, NT)
        .{ .M = 2051, .N = 37, .K = 140, .tb = false, .want_kind = .thin, .seed = 0x0667_6005 },
        .{ .M = 2051, .N = 37, .K = 140, .tb = true, .want_kind = .thin, .seed = 0x0667_6006 },
        // thin sn=2, ank=1 (NN, NT)
        .{ .M = 2048, .N = 64, .K = 128, .tb = false, .want_kind = .thin, .seed = 0x0667_6007 },
        .{ .M = 2048, .N = 64, .K = 128, .tb = true, .want_kind = .thin, .seed = 0x0667_6008 },
        // production selector splitk & fused end-to-end
        .{ .M = 67, .N = 69, .K = 525, .tb = false, .want_kind = .splitk, .seed = 0x0667_6009 },
        .{ .M = 67, .N = 69, .K = 525, .tb = true, .want_kind = .splitk, .seed = 0x0667_600A },
        .{ .M = 131, .N = 129, .K = 140, .tb = false, .want_kind = .fused, .seed = 0x0667_600B },
        .{ .M = 131, .N = 129, .K = 140, .tb = true, .want_kind = .fused, .seed = 0x0667_600C },
    };

    for (prod_cases) |pc| {
        try std.testing.expectEqual(pc.want_kind, gemm.selectKind(pc.M, pc.N, pc.K, pc.tb));
        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = pc.seed });
        defer case.deinit();
        const d = try case.dims(.{ .M = @as(i32, @intCast(pc.M)), .N = @as(i32, @intCast(pc.N)), .K = @as(i32, @intCast(pc.K)) });
        const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{ .layout = .packed_no_contract });
        const w = try case.input("w", .bfloat16, if (pc.tb) &.{ d.N, d.K } else &.{ d.K, d.N }, .{ .layout = .packed_no_contract });
        const y1 = try case.output("y1", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
        const y2 = try case.output("y2", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
        const sc_elems = gemm.splitKScratchElemsFor(pc.M, pc.N, pc.K, pc.tb);
        const sc_ten: ?qs.Tensor = if (sc_elems > 0) (try case.scratch("sc", .float32, &.{@intCast(sc_elems)}, .{ .layout = LS.packed_no_contract })).tensor else null;

        for ([_]*test_operands.Operand{ y1, y2 }) |dst| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try gemm.bf16GemmMlxNax(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, dst.tensor, sc_ten, pc.tb, .mlx);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try y1.expectSameAs(u16, y2);

        const M: usize = pc.M;
        const N: usize = pc.N;
        const K: usize = pc.K;
        const want = try alloc.alloc(u16, M * N);
        defer alloc.free(want);
        const fl = try alloc.alloc(f32, M * N);
        defer alloc.free(fl);
        try hostRefBf16Gemm(alloc, try x.logical(u16), try w.logical(u16), want, fl, M, N, K, pc.tb);
        try y1.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
        try y2.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
        try case.finish();
    }

    // 2. All 40 fused tile variants (5 FusedTileCfg x {NN,NT} x {am0,am1} x {an0,an1}).
    var seed_idx: u64 = 0x0667_6100;
    for (std.enums.values(gemm.FusedTileCfg)) |cfg| {
        const ti = gemm.fusedTileInfo(cfg);
        const K: u32 = ti.bk + 13;
        for ([_]bool{ false, true }) |tb| {
            for ([_]bool{ false, true }) |am| {
                for ([_]bool{ false, true }) |an| {
                    seed_idx += 1;
                    const M: u32 = if (am) ti.bm else ti.bm - 3;
                    const N: u32 = if (an) (if (ti.bn == ti.bm and am) 2 * ti.bn else ti.bn) else ti.bn - 5;
                    var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = seed_idx });
                    defer case.deinit();
                    const d = try case.dims(.{ .M = @as(i32, @intCast(M)), .N = @as(i32, @intCast(N)), .K = @as(i32, @intCast(K)) });
                    const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{ .layout = .packed_no_contract });
                    const w = try case.input("w", .bfloat16, if (tb) &.{ d.N, d.K } else &.{ d.K, d.N }, .{ .layout = .packed_no_contract });
                    const y1 = try case.output("y1", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
                    const y2 = try case.output("y2", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });

                    for ([_]*test_operands.Operand{ y1, y2 }) |dst| {
                        var cb = try ctx.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        try gemm.dispatchFusedTileForTest(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, dst.tensor, tb, cfg, .mlx);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    try y1.expectSameAs(u16, y2);

                    const want = try alloc.alloc(u16, @as(usize, M) * @as(usize, N));
                    defer alloc.free(want);
                    const fl = try alloc.alloc(f32, @as(usize, M) * @as(usize, N));
                    defer alloc.free(fl);
                    try hostRefBf16Gemm(alloc, try x.logical(u16), try w.logical(u16), want, fl, M, N, K, tb);
                    try y1.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
                    try y2.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
                    try case.finish();
                }
            }
        }
    }

    // 3. All 32 split-K tile variants (4 SplitkTileCfg x {NN,NT} x {am0,am1} x {an0,an1}) + splitk_accum.
    seed_idx = 0x0667_6200;
    const sk_K: u32 = 1041; // part_size = 1024, partitions = 2 on all SKUs (main bk loops + 17-elem K-tail)
    for (std.enums.values(gemm.SplitkTileCfg)) |cfg| {
        const ti = gemm.splitkTileInfo(cfg);
        for ([_]bool{ false, true }) |tb| {
            for ([_]bool{ false, true }) |am| {
                for ([_]bool{ false, true }) |an| {
                    seed_idx += 1;
                    const M: u32 = if (am) ti.bm else ti.bm - 3;
                    const N: u32 = if (an) (if (ti.bn == ti.bm and am) 2 * ti.bn else ti.bn) else ti.bn - 5;
                    var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = seed_idx });
                    defer case.deinit();
                    const d = try case.dims(.{ .M = @as(i32, @intCast(M)), .N = @as(i32, @intCast(N)), .K = @as(i32, @intCast(sk_K)) });
                    const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{ .layout = .packed_no_contract });
                    const w = try case.input("w", .bfloat16, if (tb) &.{ d.N, d.K } else &.{ d.K, d.N }, .{ .layout = .packed_no_contract });
                    const y1 = try case.output("y1", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
                    const y2 = try case.output("y2", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
                    const sc = try case.scratch("sc", .float32, &.{@intCast(2 * M * N)}, .{ .layout = LS.packed_no_contract });

                    for ([_]*test_operands.Operand{ y1, y2 }) |dst| {
                        var cb = try ctx.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        try gemm.dispatchSplitkTileForTest(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, dst.tensor, sc.tensor, tb, cfg, .mlx);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    try y1.expectSameAs(u16, y2);

                    const want = try alloc.alloc(u16, @as(usize, M) * @as(usize, N));
                    defer alloc.free(want);
                    const fl = try alloc.alloc(f32, @as(usize, M) * @as(usize, N));
                    defer alloc.free(fl);
                    try hostRefBf16Gemm(alloc, try x.logical(u16), try w.logical(u16), want, fl, M, N, sk_K, tb);
                    try y1.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
                    try y2.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
                    try case.finish();
                }
            }
        }
    }
}

test "gpu: #667 quickgroup-nax splitSdpaMlxNax D=64 and D=128 (causal + non-causal, GQA, ragged SK) vs CPU f64" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try common.requireNax(ctx.dev.info, "#667 quickgroup-nax splitSdpaMlxNax");

    const LS = test_operands.LayoutSpec;
    const alloc = std.testing.allocator;
    const B: i32 = 1;
    const HQ: i32 = 8;
    const HKV: i32 = 2;
    const SQ: i32 = 3;
    const SK: i32 = 521; // ragged non-multiple of tile, multi-block split-KV

    for ([_]i32{ 64, 128 }) |D| {
        for ([_]bool{ false, true }) |is_causal| {
            var case = try test_operands.Case.init(&ctx, alloc, .{
                .seed = 0x0667_4100 +% @as(u64, @intCast(D)) *% 17 +% @intFromBool(is_causal),
            });
            defer case.deinit();
            _ = try case.dimsAllow(.{ .B = B, .HQ = HQ, .HKV = HKV, .SQ = SQ, .SK = SK, .D = D }, .{ .one = &.{.B} });

            const sp = ops_host.mlx_sdpa_stock.planSplitNax(ctx.dev.info, @intCast(B), @intCast(HQ), @intCast(HKV), @intCast(SQ), @intCast(SK), @intCast(D));
            const blocks: i32 = @intCast(sp.blocks);

            const q = try case.input("q", .bfloat16, &.{ B, HQ, SQ, D }, .{
                .layout = LS.fromContract(ops_host.mlx_nax_sdpa.split_sdpa_nax_contract, .q, .metal_nax),
            });
            const k = try case.input("k", .bfloat16, &.{ B, HKV, SK, D }, .{
                .layout = LS.fromContract(ops_host.mlx_nax_sdpa.split_sdpa_nax_contract, .k, .metal_nax),
            });
            const v = try case.input("v", .bfloat16, &.{ B, HKV, SK, D }, .{
                .layout = LS.fromContract(ops_host.mlx_nax_sdpa.split_sdpa_nax_contract, .v, .metal_nax),
            });
            const partials = try case.scratch("partials", .float32, &.{ B, HQ, SQ, blocks, D }, .{
                .layout = LS.fromContract(ops_host.mlx_nax_sdpa.split_sdpa_nax_contract, .partials, .metal_nax),
            });
            const sums = try case.scratch("sums", .float32, &.{ B, HQ, SQ, blocks }, .{
                .layout = LS.fromContract(ops_host.mlx_nax_sdpa.split_sdpa_nax_contract, .sums, .metal_nax),
            });
            const maxs = try case.scratch("maxs", .float32, &.{ B, HQ, SQ, blocks }, .{
                .layout = LS.fromContract(ops_host.mlx_nax_sdpa.split_sdpa_nax_contract, .maxs, .metal_nax),
            });
            const o1 = try case.output("o1", .bfloat16, &.{ B, HQ, SQ, D }, .{
                .layout = LS.fromContract(ops_host.mlx_nax_sdpa.split_sdpa_nax_contract, .o, .metal_nax),
            });
            const o2 = try case.output("o2", .bfloat16, &.{ B, HQ, SQ, D }, .{
                .layout = LS.fromContract(ops_host.mlx_nax_sdpa.split_sdpa_nax_contract, .o, .metal_nax),
            });

            const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D))));
            for ([_]*test_operands.Operand{ o1, o2 }) |dst| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try ops_host.mlx_nax_sdpa.splitSdpaMlxNax(
                    ctx.dev,
                    &ctx.pipelines,
                    &enc,
                    q.tensor,
                    k.tensor,
                    v.tensor,
                    partials.tensor,
                    sums.tensor,
                    maxs.tensor,
                    dst.tensor,
                    scale,
                    is_causal,
                    .fast_lossless,
                );
                enc.end();
                _ = try cb.commitAndWait();
            }
            try o1.expectSameAs(u16, o2);

            const qs_h = try q.logical(u16);
            const ks_h = try k.logical(u16);
            const vs_h = try v.logical(u16);
            const hq_u: usize = @intCast(HQ);
            const hkv_u: usize = @intCast(HKV);
            const sq_u: usize = @intCast(SQ);
            const sk_u: usize = @intCast(SK);
            const d_u: usize = @intCast(D);
            const gqa: usize = hq_u / hkv_u;
            const want = try alloc.alloc(u16, hq_u * sq_u * d_u);
            defer alloc.free(want);
            const floors = try alloc.alloc(f32, hq_u * sq_u * d_u);
            defer alloc.free(floors);
            const scores = try alloc.alloc(f64, sk_u);
            defer alloc.free(scores);
            const weights = try alloc.alloc(f64, sk_u);
            defer alloc.free(weights);

            const q_off: usize = sk_u - sq_u;
            for (0..hq_u) |hi| {
                const kvh = hi / gqa;
                for (0..sq_u) |qi| {
                    const max_k = if (is_causal) q_off + qi + 1 else sk_u;
                    var mval: f64 = -std.math.inf(f64);
                    for (0..max_k) |ki| {
                        var dot: f64 = 0.0;
                        const qrow = qs_h[(hi * sq_u + qi) * d_u ..][0..d_u];
                        const krow = ks_h[(kvh * sk_u + ki) * d_u ..][0..d_u];
                        for (0..d_u) |di| dot += @as(f64, qs.bf16ToF32(qrow[di])) * @as(f64, qs.bf16ToF32(krow[di]));
                        const sc_v = dot * @as(f64, scale);
                        scores[ki] = sc_v;
                        if (sc_v > mval) mval = sc_v;
                    }
                    var denom: f64 = 0.0;
                    for (0..max_k) |ki| {
                        const w = @exp(scores[ki] - mval);
                        weights[ki] = w;
                        denom += w;
                    }
                    const inv_d = 1.0 / denom;
                    for (0..d_u) |di| {
                        var acc: f64 = 0.0;
                        var abs_acc: f64 = 0.0;
                        for (0..max_k) |ki| {
                            const p = weights[ki] * inv_d;
                            const vv: f64 = qs.bf16ToF32(vs_h[(kvh * sk_u + ki) * d_u + di]);
                            acc += p * vv;
                            abs_acc += p * @abs(vv);
                        }
                        const idx = (hi * sq_u + qi) * d_u + di;
                        want[idx] = qs.f32ToBf16(@floatCast(acc));
                        floors[idx] = @floatCast(@max(0.02, 4.0 * @as(f64, test_operands.BF16_1ULP_REL) * abs_acc));
                    }
                }
            }
            try o1.expectBf16Floors(want, floors, test_operands.BF16_2ULP_REL);
            try o2.expectBf16Floors(want, floors, test_operands.BF16_2ULP_REL);
            try case.finish();
        }
    }
}
