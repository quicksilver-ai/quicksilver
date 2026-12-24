//! quickgroup-nax-bf16 Metal 4.0 NAX GPU parity tests.
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_operands");
const common = @import("common.zig");
const checkOptionalNaxSection = common.checkOptionalNaxSection;
const fusionBufSlot = common.fusionBufSlot;
const fusionParamsSlot = common.fusionParamsSlot;

fn rngU32(rng: *test_operands.Rng) u32 {
    return @truncate(rng.nextU64() >> 32);
}

fn rngUniform(rng: *test_operands.Rng, lo: f32, hi: f32) f32 {
    const unit = (rng.nextUnitF32() + 1.0) * 0.5;
    return lo + (hi - lo) * unit;
}

fn liveSlice(op: *test_operands.Operand, comptime T: type) []T {
    const bytes = op.rawBytes()[op.layout.byte_offset .. op.layout.byte_offset + op.layout.logical_elems * @sizeOf(T)];
    return @alignCast(std.mem.bytesAsSlice(T, bytes));
}

fn markChecked(op: *test_operands.Operand) !void {
    try op.checkPads();
    op.checked = true;
}

test "nax_bf16: composable NaxBf16MatmulCore NT and NN parity vs qs_bf16_gemm_nax and f64 reference" {
    const nax_bf16 = @import("quickgroup_nax_bf16");
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_bf16 composable parity")) return;

    const pso_fus_nt = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_gemm_nt_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_gemm_nt_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_gemm_nt_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] nax_bf16 NT compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_fus_nn = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_gemm_nn_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_gemm_nn_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_gemm_nn_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] nax_bf16 NN compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    const pso_prod_nt = ctx.pipelines.getOrCompileBundle(ctx.dev, qs.ops.naxOpBundle("qs_bf16_gemm_nt_nax", .fast_lossless, .native)) catch |err| {
        std.debug.print("[quicksilver] qs_bf16_gemm_nt_nax compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_prod_nn = ctx.pipelines.getOrCompileBundle(ctx.dev, qs.ops.naxOpBundle("qs_bf16_gemm_nn_nax", .fast_lossless, .native)) catch |err| {
        std.debug.print("[quicksilver] qs_bf16_gemm_nn_nax compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    try std.testing.expectEqual(@as(u32, 32), pso_fus_nt.simd_width);
    try std.testing.expect(pso_fus_nt.max_tg_threads >= 128);
    try std.testing.expectEqual(@as(u32, 32), pso_fus_nn.simd_width);
    try std.testing.expect(pso_fus_nn.max_tg_threads >= 128);

    const ProdGemmParams = extern struct {
        M: u32,
        N: u32,
        K: u32,
        swizzle_log: u32,
    };

    const Shape = struct { m: u32, n: u32, k: u32 };
    const shapes = [_]Shape{
        .{ .m = 64, .n = 128, .k = 256 },
        .{ .m = 129, .n = 71, .k = 96 }, // multi-tile M > 64 + N tail
        .{ .m = 37, .n = 71, .k = 40 }, // K-tail (K % 32 != 0) + M/N tails
        .{ .m = 65, .n = 129, .k = 19 }, // multi-tile M & N + single partial K-tile (K < 32)
        .{ .m = 1, .n = 64, .k = 128 },
    };

    const tt = qs.op_contract.mintTestTicket();
    var rng = test_operands.Rng.init(0xBF16_0004_A5A5);
    const a = std.testing.allocator;

    for (shapes, 0..) |sh, si| {
        const M: usize = sh.m;
        const N: usize = sh.n;
        const K: usize = sh.k;

        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        const w_nt_h = try a.alloc(u16, N * K);
        defer a.free(w_nt_h);
        const w_nn_h = try a.alloc(u16, K * N);
        defer a.free(w_nn_h);
        for (x_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.25, 1.25));
        for (0..N) |n_idx| {
            for (0..K) |k_idx| {
                const wv = qs.f32ToBf16(rngUniform(&rng, -1.25, 1.25));
                w_nt_h[n_idx * K + k_idx] = wv;
                w_nn_h[k_idx * N + n_idx] = wv;
            }
        }

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_0100 + @as(u64, si) });
        defer case.deinit();
        if (M == 1) _ = try case.dimsAllow(.{ .M = 1 }, .{ .one = &.{.M} });

        const op_x = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_h },
        });
        const op_w_nt = try case.input("w_nt", .bfloat16, &.{ @intCast(N), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = w_nt_h },
        });
        const op_w_nn = try case.input("w_nn", .bfloat16, &.{ @intCast(K), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = w_nn_h },
        });

        const op_y_fus_nt = try case.output("y_fus_nt", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_fus_nt_det = try case.output("y_fus_nt_det", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_prod_nt = try case.output("y_prod_nt", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_fus_nn = try case.output("y_fus_nn", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_fus_nn_det = try case.output("y_fus_nn_det", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_prod_nn = try case.output("y_prod_nn", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        const fus_params: nax_bf16.NaxBf16GemmParams = .{ .m_dim = sh.m, .n_dim = sh.n, .k_dim = sh.k };
        const prod_params: ProdGemmParams = .{ .M = sh.m, .N = sh.n, .K = sh.k, .swizzle_log = 0 };
        const geom_nt = nax_bf16.launchGeometry(nax_bf16.graph_gemm_nt_bf16.single.matmul.tile_config, sh.m, sh.n);
        const geom_nn = nax_bf16.launchGeometry(nax_bf16.graph_gemm_nn_bf16.single.matmul.tile_config, sh.m, sh.n);
        const prod_tm = (sh.m + 63) / 64;
        const prod_tn = (sh.n + 63) / 64;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();

        // Composable NT (run 1 + determinism run 2)
        inline for (.{ op_y_fus_nt.tensor, op_y_fus_nt_det.tensor }) |dst| {
            try enc.bindPipeline(tt, pso_fus_nt);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_gemm_nt_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_w_nt.tensor, fusionBufSlot(nax_bf16.graph_gemm_nt_bf16.single, "w_in"));
            try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_gemm_nt_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &fus_params, fusionParamsSlot(nax_bf16.graph_gemm_nt_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom_nt.grid_x, geom_nt.grid_y, geom_nt.grid_z }, .{ geom_nt.tg_x, geom_nt.tg_y, geom_nt.tg_z });
        }

        // Production NT (`qs_bf16_gemm_nt_nax`)
        try enc.bindPipeline(tt, pso_prod_nt);
        try enc.setTensorReadOnly(op_x.tensor, 0);
        try enc.setTensorReadOnly(op_w_nt.tensor, 1);
        try enc.setTensor(op_y_prod_nt.tensor, 2);
        try enc.setValue(ProdGemmParams, &prod_params, 3);
        try enc.launchThreadgroups(tt, .{ prod_tm, prod_tn, 1 }, .{ 128, 1, 1 });

        // Composable NN (run 1 + determinism run 2)
        inline for (.{ op_y_fus_nn.tensor, op_y_fus_nn_det.tensor }) |dst| {
            try enc.bindPipeline(tt, pso_fus_nn);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_gemm_nn_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_w_nn.tensor, fusionBufSlot(nax_bf16.graph_gemm_nn_bf16.single, "w_in"));
            try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_gemm_nn_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &fus_params, fusionParamsSlot(nax_bf16.graph_gemm_nn_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom_nn.grid_x, geom_nn.grid_y, geom_nn.grid_z }, .{ geom_nn.tg_x, geom_nn.tg_y, geom_nn.tg_z });
        }

        // Production NN (`qs_bf16_gemm_nn_nax`)
        try enc.bindPipeline(tt, pso_prod_nn);
        try enc.setTensorReadOnly(op_x.tensor, 0);
        try enc.setTensorReadOnly(op_w_nn.tensor, 1);
        try enc.setTensor(op_y_prod_nn.tensor, 2);
        try enc.setValue(ProdGemmParams, &prod_params, 3);
        try enc.launchThreadgroups(tt, .{ prod_tm, prod_tn, 1 }, .{ 128, 1, 1 });

        enc.end();
        _ = try cb.commitAndWait();

        const got_fus_nt = try op_y_fus_nt.logical(u16);
        const got_fus_nt_det = try op_y_fus_nt_det.logical(u16);
        const got_prod_nt = try op_y_prod_nt.logical(u16);
        const got_fus_nn = try op_y_fus_nn.logical(u16);
        const got_fus_nn_det = try op_y_fus_nn_det.logical(u16);
        const got_prod_nn = try op_y_prod_nn.logical(u16);

        var max_err_nt: f64 = 0.0;
        var max_err_nn: f64 = 0.0;
        var nt_mismatch_prod: usize = 0;
        var nn_mismatch_prod: usize = 0;
        var nt_nn_mismatch: usize = 0;

        for (0..M) |m_idx| {
            for (0..N) |n_idx| {
                const idx = m_idx * N + n_idx;
                try std.testing.expectEqual(got_fus_nt[idx], got_fus_nt_det[idx]);
                try std.testing.expectEqual(got_fus_nn[idx], got_fus_nn_det[idx]);

                var ref64: f64 = 0.0;
                for (0..K) |k_idx| {
                    const xv: f64 = @floatCast(qs.bf16ToF32(x_h[m_idx * K + k_idx]));
                    const wv: f64 = @floatCast(qs.bf16ToF32(w_nt_h[n_idx * K + k_idx]));
                    ref64 += xv * wv;
                }
                const f_nt: f64 = @floatCast(qs.bf16ToF32(got_fus_nt[idx]));
                const f_nn: f64 = @floatCast(qs.bf16ToF32(got_fus_nn[idx]));
                const err_nt = @abs(f_nt - ref64);
                const err_nn = @abs(f_nn - ref64);
                if (err_nt > max_err_nt) max_err_nt = err_nt;
                if (err_nn > max_err_nn) max_err_nn = err_nn;

                // BF16 has 7-bit mantissa (1 ULP ~= 2^-7 = 0.0078125 * |ref|); verify <= 1.5 BF16 ULP vs f64.
                const tol = 0.012 * @abs(ref64) + 1.0e-3;
                try std.testing.expect(err_nt <= tol);
                try std.testing.expect(err_nn <= tol);

                if (got_fus_nt[idx] != got_prod_nt[idx]) nt_mismatch_prod += 1;
                if (got_fus_nn[idx] != got_prod_nn[idx]) nn_mismatch_prod += 1;
                if (got_fus_nt[idx] != got_fus_nn[idx]) nt_nn_mismatch += 1;
            }
        }
        std.debug.print(
            "[nax_bf16] shape=({d},{d},{d}) max_f64_err=(nt={e:.3}, nn={e:.3}) prod_bit_mismatches=(nt={d}, nn={d}) nt_vs_nn={d}\n",
            .{ M, N, K, max_err_nt, max_err_nn, nt_mismatch_prod, nn_mismatch_prod, nt_nn_mismatch },
        );
        // Composable NN matches `qs_bf16_gemm_nn_nax` bit-for-bit (0-ULP); NT matches `qs_bf16_gemm_nt_nax` bit-for-bit (0-ULP).
        try std.testing.expectEqual(@as(usize, 0), nn_mismatch_prod);
        try std.testing.expectEqual(@as(usize, 0), nt_mismatch_prod);
        try std.testing.expectEqual(@as(usize, 0), nt_nn_mismatch);
        try markChecked(op_y_fus_nt);
        try markChecked(op_y_fus_nt_det);
        try markChecked(op_y_prod_nt);
        try markChecked(op_y_fus_nn);
        try markChecked(op_y_fus_nn_det);
        try markChecked(op_y_prod_nn);
        try case.finish();
    }

    // Empty-shape safety: zero M, N, or K must early-return without touching output buffer.
    {
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_01F0 });
        defer case.deinit();
        const op_x = try case.input("x", .bfloat16, &.{ 4, 4 }, .{ .layout = .packed_no_contract });
        const op_w = try case.input("w", .bfloat16, &.{ 4, 4 }, .{ .layout = .packed_no_contract });
        const sentinel: u16 = qs.f32ToBf16(-42.0);
        const sentinel_arr: [16]u16 = @splat(sentinel);
        const op_y = try case.inout("y", .bfloat16, &.{ 4, 4 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &sentinel_arr },
        });
        const out_h = liveSlice(op_y, u16);

        for ([_]nax_bf16.NaxBf16GemmParams{
            .{ .m_dim = 0, .n_dim = 4, .k_dim = 4 },
            .{ .m_dim = 4, .n_dim = 0, .k_dim = 4 },
            .{ .m_dim = 4, .n_dim = 4, .k_dim = 0 },
        }) |empty_p| {
            @memset(out_h, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(tt, pso_fus_nt);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_gemm_nt_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_w.tensor, fusionBufSlot(nax_bf16.graph_gemm_nt_bf16.single, "w_in"));
            try enc.setTensor(op_y.tensor, fusionBufSlot(nax_bf16.graph_gemm_nt_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &empty_p, fusionParamsSlot(nax_bf16.graph_gemm_nt_bf16.single));
            try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            try op_y.expectEqual(u16, &sentinel_arr);
        }
        try case.finish();
    }
}

test "nax_bf16: composable MLX affine Q4_G64, Q8_G64, Q2_G64 parity vs f64 reference and qs_q4_g64_gemm_nax_bf16" {
    const nax_bf16 = @import("quickgroup_nax_bf16");
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_bf16 MLX affine parity")) return;

    const pso_q4 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_gemm_q4_g64_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_gemm_q4_g64_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_gemm_q4_g64_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] nax_bf16 Q4_G64 compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_q8 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_gemm_q8_g64_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_gemm_q8_g64_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_gemm_q8_g64_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] nax_bf16 Q8_G64 compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_q2 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_gemm_q2_g64_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_gemm_q2_g64_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_gemm_q2_g64_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] nax_bf16 Q2_G64 compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_prod_q4 = ctx.pipelines.getOrCompileBundle(ctx.dev, qs.ops.naxOpBundle("qs_q4_g64_gemm_nax_bf16", .fast_lossless, .native)) catch |err| {
        std.debug.print("[quicksilver] qs_q4_g64_gemm_nax_bf16 compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    inline for (.{ pso_q4, pso_q8, pso_q2 }) |pso| {
        try std.testing.expectEqual(@as(u32, 32), pso.simd_width);
        try std.testing.expect(pso.max_tg_threads >= 128);
    }

    const ProdGemmParams = extern struct {
        M: u32,
        N: u32,
        K: u32,
        swizzle_log: u32,
    };

    const Shape = struct { m: u32, n: u32, k: u32 };
    const shapes = [_]Shape{
        .{ .m = 64, .n = 128, .k = 256 },
        .{ .m = 129, .n = 71, .k = 256 }, // multi-tile M > 64 (m0 > 0) + N tail + multi-group K
        .{ .m = 37, .n = 71, .k = 192 }, // M/N tails + odd 3-group K
        .{ .m = 65, .n = 129, .k = 64 }, // multi-tile M & N + single-group K = 64 boundary
        .{ .m = 1, .n = 128, .k = 256 }, // decode M = 1
    };

    const tt = qs.op_contract.mintTestTicket();
    var rng = test_operands.Rng.init(0xAF1E_005A_C3C3);
    const a = std.testing.allocator;

    const Case = struct {
        label: []const u8,
        bits: u5,
        graph: @TypeOf(nax_bf16.graph_gemm_q4_g64_bf16),
    };
    const cases = [_]Case{
        .{ .label = "q4_g64", .bits = 4, .graph = nax_bf16.graph_gemm_q4_g64_bf16 },
        .{ .label = "q8_g64", .bits = 8, .graph = nax_bf16.graph_gemm_q8_g64_bf16 },
        .{ .label = "q2_g64", .bits = 2, .graph = nax_bf16.graph_gemm_q2_g64_bf16 },
    };
    const psos = [_]qs.Pipeline{ pso_q4, pso_q8, pso_q2 };

    inline for (cases, 0..) |cs, ci| {
        const pso = psos[ci];
        const pack: usize = @as(usize, 32) / @as(usize, cs.bits);
        const q_mask: u32 = (@as(u32, 1) << cs.bits) - 1;
        const scale_hi: f32 = if (cs.bits == 8) 0.012 else if (cs.bits == 4) 0.16 else 0.55;

        for (shapes, 0..) |sh, si| {
            const M: usize = sh.m;
            const N: usize = sh.n;
            const K: usize = sh.k;
            const words_per_row: usize = K / pack;
            const ng64: usize = K / 64;

            const x_h = try a.alloc(u16, M * K);
            defer a.free(x_h);
            const wq_h = try a.alloc(u32, N * words_per_row);
            defer a.free(wq_h);
            const ws_h = try a.alloc(u16, N * ng64);
            defer a.free(ws_h);
            const wb_h = try a.alloc(u16, N * ng64);
            defer a.free(wb_h);

            for (x_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
            for (wq_h) |*w| {
                w.* = rngU32(&rng);
            }
            for (ws_h) |*s| s.* = qs.f32ToBf16(rngUniform(&rng, 0.004, scale_hi));
            for (wb_h) |*b| b.* = qs.f32ToBf16(rngUniform(&rng, -0.45, 0.45));

            var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xAF1E_0200 + @as(u64, ci) * 32 + @as(u64, si) });
            defer case.deinit();
            if (M == 1 or ng64 == 1) _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });

            const op_x = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = x_h },
            });
            const op_wq = try case.input("w_q", .uint32, &.{ @intCast(N), @intCast(words_per_row) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u32 = wq_h },
            });
            const op_ws = try case.input("w_s", .bfloat16, &.{ @intCast(N), @intCast(ng64) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = ws_h },
            });
            const op_wb = try case.input("w_b", .bfloat16, &.{ @intCast(N), @intCast(ng64) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = wb_h },
            });
            const op_y_fus = try case.output("y_fus", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
            const op_y_fus_det = try case.output("y_fus_det", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
            const op_y_prod = try case.output("y_prod", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

            const fus_params: nax_bf16.NaxBf16GemmParams = .{ .m_dim = sh.m, .n_dim = sh.n, .k_dim = sh.k };
            const geom = nax_bf16.launchGeometry(cs.graph.single.matmul.tile_config, sh.m, sh.n);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();

            inline for (.{ op_y_fus.tensor, op_y_fus_det.tensor }) |dst| {
                try enc.bindPipeline(tt, pso);
                try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(cs.graph.single, "x_in"));
                try enc.setTensorReadOnly(op_wq.tensor, fusionBufSlot(cs.graph.single, "w_q"));
                try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(cs.graph.single, "w_scales"));
                try enc.setTensorReadOnly(op_wb.tensor, fusionBufSlot(cs.graph.single, "w_biases"));
                try enc.setTensor(dst, fusionBufSlot(cs.graph.single, "y_out"));
                try enc.setValue(nax_bf16.NaxBf16GemmParams, &fus_params, fusionParamsSlot(cs.graph.single));
                try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
            }

            if (cs.bits == 4) {
                const prod_params: ProdGemmParams = .{ .M = sh.m, .N = sh.n, .K = sh.k, .swizzle_log = 0 };
                const prod_tm = (sh.m + 63) / 64;
                const prod_tn = (sh.n + 63) / 64;
                try enc.bindPipeline(tt, pso_prod_q4);
                try enc.setTensorReadOnly(op_x.tensor, 0);
                try enc.setTensorReadOnly(op_wq.tensor, 1);
                try enc.setTensorReadOnly(op_ws.tensor, 2);
                try enc.setTensorReadOnly(op_wb.tensor, 3);
                try enc.setTensor(op_y_prod.tensor, 4);
                try enc.setValue(ProdGemmParams, &prod_params, 5);
                try enc.launchThreadgroups(tt, .{ prod_tm, prod_tn, 1 }, .{ 128, 1, 1 });
            }

            enc.end();
            _ = try cb.commitAndWait();

            const got_fus = try op_y_fus.logical(u16);
            const got_det = try op_y_fus_det.logical(u16);
            const got_prod = try op_y_prod.logical(u16);

            var max_err_f64: f64 = 0.0;
            var max_err_bf16w: f64 = 0.0;
            var max_err_prod: f64 = 0.0;
            var prod_bit_diffs: usize = 0;

            for (0..M) |m_idx| {
                for (0..N) |n_idx| {
                    const idx = m_idx * N + n_idx;
                    try std.testing.expectEqual(got_fus[idx], got_det[idx]);

                    var ref_f64: f64 = 0.0;
                    var ref_bf16w: f64 = 0.0;
                    var abs_dot: f64 = 0.0;
                    for (0..K) |k_idx| {
                        const xv: f64 = @floatCast(qs.bf16ToF32(x_h[m_idx * K + k_idx]));
                        const g_idx = k_idx >> 6;
                        const word = wq_h[n_idx * words_per_row + (k_idx / pack)];
                        const shift: u5 = @intCast((k_idx % pack) * @as(usize, cs.bits));
                        const q_u: u32 = (word >> shift) & q_mask;
                        const sf: f32 = qs.bf16ToF32(ws_h[n_idx * ng64 + g_idx]);
                        const bf: f32 = qs.bf16ToF32(wb_h[n_idx * ng64 + g_idx]);
                        const w_f32: f32 = @mulAdd(f32, @as(f32, @floatFromInt(q_u)), sf, bf);
                        const w_bf16: f64 = @floatCast(qs.bf16ToF32(qs.f32ToBf16(w_f32)));
                        const w_exact: f64 = @as(f64, @floatFromInt(q_u)) * @as(f64, @floatCast(sf)) + @as(f64, @floatCast(bf));
                        ref_f64 += xv * w_exact;
                        ref_bf16w += xv * w_bf16;
                        abs_dot += @abs(xv) * @abs(w_exact);
                    }

                    const got_f: f64 = @floatCast(qs.bf16ToF32(got_fus[idx]));
                    const err_f64 = @abs(got_f - ref_f64);
                    const err_bf16w = @abs(got_f - ref_bf16w);
                    if (err_f64 > max_err_f64) max_err_f64 = err_f64;
                    if (err_bf16w > max_err_bf16w) max_err_bf16w = err_bf16w;

                    // Tight BF16 tolerance vs staged-BF16-weight f64 reference (<= 1.5 BF16 ULP)
                    // and analytical BF16-rounding bound vs unrounded f64 dequant reference.
                    const tol_bf16w = 0.012 * @abs(ref_bf16w) + 1.5e-3;
                    const tol_f64 = 0.012 * @abs(ref_f64) + 0.004 * abs_dot + 2.0e-3;
                    try std.testing.expect(err_bf16w <= tol_bf16w);
                    try std.testing.expect(err_f64 <= tol_f64);

                    if (cs.bits == 4) {
                        const prod_f: f64 = @floatCast(qs.bf16ToF32(got_prod[idx]));
                        const err_prod = @abs(got_f - prod_f);
                        if (err_prod > max_err_prod) max_err_prod = err_prod;
                        if (got_fus[idx] != got_prod[idx]) prod_bit_diffs += 1;
                        const tol_prod = 0.012 * @abs(prod_f) + 2.0e-3;
                        try std.testing.expect(err_prod <= tol_prod);
                    }
                }
            }

            if (cs.bits == 4) {
                std.debug.print(
                    "[nax_bf16/{s}] shape=({d},{d},{d}) max_f64_err={e:.3} max_bf16w_err={e:.3} max_vs_prod={e:.3} prod_bit_diffs={d}\n",
                    .{ cs.label, M, N, K, max_err_f64, max_err_bf16w, max_err_prod, prod_bit_diffs },
                );
                try std.testing.expectEqual(@as(usize, 0), prod_bit_diffs);
            } else {
                std.debug.print(
                    "[nax_bf16/{s}] shape=({d},{d},{d}) max_f64_err={e:.3} max_bf16w_err={e:.3}\n",
                    .{ cs.label, M, N, K, max_err_f64, max_err_bf16w },
                );
            }
            try markChecked(op_y_fus);
            try markChecked(op_y_fus_det);
            try markChecked(op_y_prod);
            try case.finish();
        }
    }

    // Empty-shape & non-multiple-of-64 K safety: early-return without touching output buffer.
    {
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xAF1E_02F0 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });

        const op_x = try case.input("x", .bfloat16, &.{ 1, 64 }, .{ .layout = .packed_no_contract });
        const op_wq = try case.input("w_q", .uint32, &.{ 1, 64 }, .{ .layout = .packed_no_contract });
        const op_ws = try case.input("w_s", .bfloat16, &.{ 1, 64 }, .{ .layout = .packed_no_contract });
        const op_wb = try case.input("w_b", .bfloat16, &.{ 1, 64 }, .{ .layout = .packed_no_contract });
        const sentinel: u16 = qs.f32ToBf16(-37.5);
        const sentinel_arr: [16]u16 = @splat(sentinel);
        const op_y = try case.inout("y", .bfloat16, &.{ 4, 4 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &sentinel_arr },
        });
        const out_h = liveSlice(op_y, u16);

        inline for (cases, 0..) |cs, ci| {
            const pso = psos[ci];
            for ([_]nax_bf16.NaxBf16GemmParams{
                .{ .m_dim = 0, .n_dim = 4, .k_dim = 64 },
                .{ .m_dim = 4, .n_dim = 0, .k_dim = 64 },
                .{ .m_dim = 4, .n_dim = 4, .k_dim = 0 },
                .{ .m_dim = 4, .n_dim = 4, .k_dim = 32 },
                .{ .m_dim = 4, .n_dim = 4, .k_dim = 96 },
            }) |empty_p| {
                @memset(out_h, sentinel);
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(tt, pso);
                try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(cs.graph.single, "x_in"));
                try enc.setTensorReadOnly(op_wq.tensor, fusionBufSlot(cs.graph.single, "w_q"));
                try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(cs.graph.single, "w_scales"));
                try enc.setTensorReadOnly(op_wb.tensor, fusionBufSlot(cs.graph.single, "w_biases"));
                try enc.setTensor(op_y.tensor, fusionBufSlot(cs.graph.single, "y_out"));
                try enc.setValue(nax_bf16.NaxBf16GemmParams, &empty_p, fusionParamsSlot(cs.graph.single));
                try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
                try op_y.expectEqual(u16, &sentinel_arr);
            }
        }
        try case.finish();
    }
}

test "nax_bf16: swappable epilogues (residual, bias, silu) across dense NT and MLX Q4_G64 vs f64 reference" {
    const nax_bf16 = @import("quickgroup_nax_bf16");
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_bf16 swappable epilogues parity")) return;

    const pso_nt_res = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_gemm_nt_residual_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_gemm_nt_residual_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_gemm_nt_residual_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] nax_bf16 NT+residual compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_nt_bias = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_gemm_nt_bias_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_gemm_nt_bias_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_gemm_nt_bias_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] nax_bf16 NT+bias compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_q4_res = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_gemm_q4_g64_residual_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_gemm_q4_g64_residual_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_gemm_q4_g64_residual_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] nax_bf16 Q4_G64+residual compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_q4_silu = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_gemm_q4_g64_silu_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_gemm_q4_g64_silu_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_gemm_q4_g64_silu_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] nax_bf16 Q4_G64+silu compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    inline for (.{ pso_nt_res, pso_nt_bias, pso_q4_res, pso_q4_silu }) |pso| {
        try std.testing.expectEqual(@as(u32, 32), pso.simd_width);
        try std.testing.expect(pso.max_tg_threads >= 128);
    }

    const Shape = struct { m: u32, n: u32, k: u32 };
    const shapes = [_]Shape{
        .{ .m = 64, .n = 128, .k = 256 },
        .{ .m = 129, .n = 71, .k = 256 }, // multi-tile M > 64 (m0 > 0) + N tail + multi-group K
        .{ .m = 37, .n = 71, .k = 128 }, // M/N tails
        .{ .m = 65, .n = 129, .k = 64 }, // multi-tile M & N (m0 > 0, n0 > 0) + single-group K = 64 boundary
        .{ .m = 1, .n = 128, .k = 256 }, // decode M = 1
    };

    const tt = qs.op_contract.mintTestTicket();
    var rng = test_operands.Rng.init(0xE911_06AE_B4F1);
    const a = std.testing.allocator;

    // 1. Dense BF16 NT + ResidualAdd and Dense BF16 NT + BiasAdd.
    for (shapes, 0..) |sh, si| {
        const M: usize = sh.m;
        const N: usize = sh.n;
        const K: usize = sh.k;

        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        const w_h = try a.alloc(u16, N * K);
        defer a.free(w_h);
        const res_h = try a.alloc(u16, M * N);
        defer a.free(res_h);
        const bias_h = try a.alloc(u16, N);
        defer a.free(bias_h);

        for (x_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
        for (w_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -0.5, 0.5));
        for (res_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -2.0, 2.0));
        for (bias_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.5, 1.5));

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xE911_0300 + @as(u64, si) });
        defer case.deinit();
        if (M == 1) _ = try case.dimsAllow(.{ .M = 1 }, .{ .one = &.{.M} });

        const op_x = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_h },
        });
        const op_w = try case.input("w", .bfloat16, &.{ @intCast(N), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = w_h },
        });
        const op_res = try case.input("res", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = res_h },
        });
        const op_bias = try case.input("bias", .bfloat16, &.{@intCast(N)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = bias_h },
        });
        const op_y_res = try case.output("y_res", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_res_det = try case.output("y_res_det", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_bias = try case.output("y_bias", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_bias_det = try case.output("y_bias_det", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        const params: nax_bf16.NaxBf16GemmParams = .{ .m_dim = sh.m, .n_dim = sh.n, .k_dim = sh.k };
        const geom_res = nax_bf16.launchGeometry(nax_bf16.graph_gemm_nt_residual_bf16.single.matmul.tile_config, sh.m, sh.n);
        const geom_bias = nax_bf16.launchGeometry(nax_bf16.graph_gemm_nt_bias_bf16.single.matmul.tile_config, sh.m, sh.n);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        inline for (.{ op_y_res.tensor, op_y_res_det.tensor }) |dst| {
            try enc.bindPipeline(tt, pso_nt_res);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_gemm_nt_residual_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_w.tensor, fusionBufSlot(nax_bf16.graph_gemm_nt_residual_bf16.single, "w_in"));
            try enc.setTensorReadOnly(op_res.tensor, fusionBufSlot(nax_bf16.graph_gemm_nt_residual_bf16.single, "residual"));
            try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_gemm_nt_residual_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &params, fusionParamsSlot(nax_bf16.graph_gemm_nt_residual_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom_res.grid_x, geom_res.grid_y, geom_res.grid_z }, .{ geom_res.tg_x, geom_res.tg_y, geom_res.tg_z });
        }
        inline for (.{ op_y_bias.tensor, op_y_bias_det.tensor }) |dst| {
            try enc.bindPipeline(tt, pso_nt_bias);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_gemm_nt_bias_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_w.tensor, fusionBufSlot(nax_bf16.graph_gemm_nt_bias_bf16.single, "w_in"));
            try enc.setTensorReadOnly(op_bias.tensor, fusionBufSlot(nax_bf16.graph_gemm_nt_bias_bf16.single, "bias"));
            try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_gemm_nt_bias_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &params, fusionParamsSlot(nax_bf16.graph_gemm_nt_bias_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom_bias.grid_x, geom_bias.grid_y, geom_bias.grid_z }, .{ geom_bias.tg_x, geom_bias.tg_y, geom_bias.tg_z });
        }
        enc.end();
        _ = try cb.commitAndWait();

        const got_res = try op_y_res.logical(u16);
        const got_res_det = try op_y_res_det.logical(u16);
        const got_bias = try op_y_bias.logical(u16);
        const got_bias_det = try op_y_bias_det.logical(u16);

        var max_err_res: f64 = 0.0;
        var max_err_bias: f64 = 0.0;
        for (0..M) |m_idx| {
            for (0..N) |n_idx| {
                const idx = m_idx * N + n_idx;
                try std.testing.expectEqual(got_res[idx], got_res_det[idx]);
                try std.testing.expectEqual(got_bias[idx], got_bias_det[idx]);

                var dot_f64: f64 = 0.0;
                for (0..K) |k_idx| {
                    const xv: f64 = @floatCast(qs.bf16ToF32(x_h[m_idx * K + k_idx]));
                    const wv: f64 = @floatCast(qs.bf16ToF32(w_h[n_idx * K + k_idx]));
                    dot_f64 += xv * wv;
                }

                const ref_res = dot_f64 + @as(f64, @floatCast(qs.bf16ToF32(res_h[idx])));
                const got_res_f: f64 = @floatCast(qs.bf16ToF32(got_res[idx]));
                const err_res = @abs(got_res_f - ref_res);
                if (err_res > max_err_res) max_err_res = err_res;
                try std.testing.expect(err_res <= 0.012 * @abs(ref_res) + 1.5e-3);

                const ref_bias = dot_f64 + @as(f64, @floatCast(qs.bf16ToF32(bias_h[n_idx])));
                const got_bias_f: f64 = @floatCast(qs.bf16ToF32(got_bias[idx]));
                const err_bias = @abs(got_bias_f - ref_bias);
                if (err_bias > max_err_bias) max_err_bias = err_bias;
                try std.testing.expect(err_bias <= 0.012 * @abs(ref_bias) + 1.5e-3);
            }
        }
        std.debug.print(
            "[nax_bf16/nt_epilogues] shape=({d},{d},{d}) max_res_f64_err={e:.3} max_bias_f64_err={e:.3}\n",
            .{ M, N, K, max_err_res, max_err_bias },
        );
        try markChecked(op_y_res);
        try markChecked(op_y_res_det);
        try markChecked(op_y_bias);
        try markChecked(op_y_bias_det);
        try case.finish();
    }

    // 2. MLX Affine Q4_G64 + ResidualAdd and MLX Affine Q4_G64 + SiLU (cross-axis weight + store swap).
    for (shapes, 0..) |sh, si| {
        const M: usize = sh.m;
        const N: usize = sh.n;
        const K: usize = sh.k;
        const words_per_row: usize = K / 8;
        const ng64: usize = K / 64;

        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        const wq_h = try a.alloc(u32, N * words_per_row);
        defer a.free(wq_h);
        const ws_h = try a.alloc(u16, N * ng64);
        defer a.free(ws_h);
        const wb_h = try a.alloc(u16, N * ng64);
        defer a.free(wb_h);
        const res_h = try a.alloc(u16, M * N);
        defer a.free(res_h);

        for (x_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
        for (wq_h) |*w| w.* = rngU32(&rng);
        for (ws_h) |*s| s.* = qs.f32ToBf16(rngUniform(&rng, 0.004, 0.16));
        for (wb_h) |*b| b.* = qs.f32ToBf16(rngUniform(&rng, -0.45, 0.45));
        for (res_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -2.0, 2.0));

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xE911_0320 + @as(u64, si) });
        defer case.deinit();
        if (M == 1 or ng64 == 1) _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });

        const op_x = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_h },
        });
        const op_wq = try case.input("w_q", .uint32, &.{ @intCast(N), @intCast(words_per_row) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = wq_h },
        });
        const op_ws = try case.input("w_s", .bfloat16, &.{ @intCast(N), @intCast(ng64) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = ws_h },
        });
        const op_wb = try case.input("w_b", .bfloat16, &.{ @intCast(N), @intCast(ng64) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = wb_h },
        });
        const op_res = try case.input("res", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = res_h },
        });
        const op_y_res = try case.output("y_res", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_res_det = try case.output("y_res_det", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_silu = try case.output("y_silu", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_silu_det = try case.output("y_silu_det", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        const params: nax_bf16.NaxBf16GemmParams = .{ .m_dim = sh.m, .n_dim = sh.n, .k_dim = sh.k };
        const geom_res = nax_bf16.launchGeometry(nax_bf16.graph_gemm_q4_g64_residual_bf16.single.matmul.tile_config, sh.m, sh.n);
        const geom_silu = nax_bf16.launchGeometry(nax_bf16.graph_gemm_q4_g64_silu_bf16.single.matmul.tile_config, sh.m, sh.n);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        inline for (.{ op_y_res.tensor, op_y_res_det.tensor }) |dst| {
            try enc.bindPipeline(tt, pso_q4_res);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_wq.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "w_q"));
            try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "w_scales"));
            try enc.setTensorReadOnly(op_wb.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "w_biases"));
            try enc.setTensorReadOnly(op_res.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "residual"));
            try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &params, fusionParamsSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom_res.grid_x, geom_res.grid_y, geom_res.grid_z }, .{ geom_res.tg_x, geom_res.tg_y, geom_res.tg_z });
        }
        inline for (.{ op_y_silu.tensor, op_y_silu_det.tensor }) |dst| {
            try enc.bindPipeline(tt, pso_q4_silu);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_wq.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single, "w_q"));
            try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single, "w_scales"));
            try enc.setTensorReadOnly(op_wb.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single, "w_biases"));
            try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &params, fusionParamsSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom_silu.grid_x, geom_silu.grid_y, geom_silu.grid_z }, .{ geom_silu.tg_x, geom_silu.tg_y, geom_silu.tg_z });
        }
        enc.end();
        _ = try cb.commitAndWait();

        const got_res = try op_y_res.logical(u16);
        const got_res_det = try op_y_res_det.logical(u16);
        const got_silu = try op_y_silu.logical(u16);
        const got_silu_det = try op_y_silu_det.logical(u16);

        var max_res_f64: f64 = 0.0;
        var max_res_bf16w: f64 = 0.0;
        var max_silu_f64: f64 = 0.0;
        var max_silu_bf16w: f64 = 0.0;

        for (0..M) |m_idx| {
            for (0..N) |n_idx| {
                const idx = m_idx * N + n_idx;
                try std.testing.expectEqual(got_res[idx], got_res_det[idx]);
                try std.testing.expectEqual(got_silu[idx], got_silu_det[idx]);

                var dot_f64: f64 = 0.0;
                var dot_bf16w: f64 = 0.0;
                var abs_dot: f64 = 0.0;
                for (0..K) |k_idx| {
                    const xv: f64 = @floatCast(qs.bf16ToF32(x_h[m_idx * K + k_idx]));
                    const g_idx = k_idx >> 6;
                    const word = wq_h[n_idx * words_per_row + (k_idx >> 3)];
                    const shift: u5 = @intCast((k_idx & 7) * 4);
                    const q_u: u32 = (word >> shift) & 0xF;
                    const sf: f32 = qs.bf16ToF32(ws_h[n_idx * ng64 + g_idx]);
                    const bf: f32 = qs.bf16ToF32(wb_h[n_idx * ng64 + g_idx]);
                    const w_f32: f32 = @mulAdd(f32, @as(f32, @floatFromInt(q_u)), sf, bf);
                    const w_bf16: f64 = @floatCast(qs.bf16ToF32(qs.f32ToBf16(w_f32)));
                    const w_exact: f64 = @as(f64, @floatFromInt(q_u)) * @as(f64, @floatCast(sf)) + @as(f64, @floatCast(bf));
                    dot_f64 += xv * w_exact;
                    dot_bf16w += xv * w_bf16;
                    abs_dot += @abs(xv) * @abs(w_exact);
                }

                const rv: f64 = @floatCast(qs.bf16ToF32(res_h[idx]));
                const ref_res_f64 = dot_f64 + rv;
                const ref_res_bf16w = dot_bf16w + rv;
                const got_res_f: f64 = @floatCast(qs.bf16ToF32(got_res[idx]));
                const err_res_f64 = @abs(got_res_f - ref_res_f64);
                const err_res_bf16w = @abs(got_res_f - ref_res_bf16w);
                if (err_res_f64 > max_res_f64) max_res_f64 = err_res_f64;
                if (err_res_bf16w > max_res_bf16w) max_res_bf16w = err_res_bf16w;
                try std.testing.expect(err_res_bf16w <= 0.012 * @abs(ref_res_bf16w) + 1.5e-3);
                try std.testing.expect(err_res_f64 <= 0.012 * @abs(ref_res_f64) + 0.004 * abs_dot + 2.0e-3);

                const ref_silu_f64 = dot_f64 / (1.0 + @exp(-dot_f64));
                const ref_silu_bf16w = dot_bf16w / (1.0 + @exp(-dot_bf16w));
                const got_silu_f: f64 = @floatCast(qs.bf16ToF32(got_silu[idx]));
                const err_silu_f64 = @abs(got_silu_f - ref_silu_f64);
                const err_silu_bf16w = @abs(got_silu_f - ref_silu_bf16w);
                if (err_silu_f64 > max_silu_f64) max_silu_f64 = err_silu_f64;
                if (err_silu_bf16w > max_silu_bf16w) max_silu_bf16w = err_silu_bf16w;
                try std.testing.expect(err_silu_bf16w <= 0.012 * @abs(ref_silu_bf16w) + 2.0e-3);
                try std.testing.expect(err_silu_f64 <= 0.012 * @abs(ref_silu_f64) + 0.005 * abs_dot + 2.0e-3);
            }
        }
        std.debug.print(
            "[nax_bf16/q4_epilogues] shape=({d},{d},{d}) res=(f64={e:.3},bf16w={e:.3}) silu=(f64={e:.3},bf16w={e:.3})\n",
            .{ M, N, K, max_res_f64, max_res_bf16w, max_silu_f64, max_silu_bf16w },
        );
        try markChecked(op_y_res);
        try markChecked(op_y_res_det);
        try markChecked(op_y_silu);
        try markChecked(op_y_silu_det);
        try case.finish();
    }

    // 3. Empty-shape & invalid-K early return across all 4 composed graphs.
    {
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xE911_03F0 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });

        const op_x = try case.input("x", .bfloat16, &.{ 1, 64 }, .{ .layout = .packed_no_contract });
        const op_w = try case.input("w", .bfloat16, &.{ 1, 64 }, .{ .layout = .packed_no_contract });
        const op_wq = try case.input("w_q", .uint32, &.{ 1, 64 }, .{ .layout = .packed_no_contract });
        const op_ws = try case.input("w_s", .bfloat16, &.{ 1, 64 }, .{ .layout = .packed_no_contract });
        const op_wb = try case.input("w_b", .bfloat16, &.{ 1, 64 }, .{ .layout = .packed_no_contract });
        const op_res = try case.input("res", .bfloat16, &.{ 4, 4 }, .{ .layout = .packed_no_contract });
        const op_bias = try case.input("bias", .bfloat16, &.{16}, .{ .layout = .packed_no_contract });
        const sentinel: u16 = qs.f32ToBf16(-51.25);
        const sentinel_arr: [16]u16 = @splat(sentinel);
        const op_y = try case.inout("y", .bfloat16, &.{ 4, 4 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &sentinel_arr },
        });
        const out_h = liveSlice(op_y, u16);

        const empty_dense = [_]nax_bf16.NaxBf16GemmParams{
            .{ .m_dim = 0, .n_dim = 4, .k_dim = 64 },
            .{ .m_dim = 4, .n_dim = 0, .k_dim = 64 },
            .{ .m_dim = 4, .n_dim = 4, .k_dim = 0 },
        };
        for (empty_dense) |ep| {
            @memset(out_h, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(tt, pso_nt_res);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_gemm_nt_residual_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_w.tensor, fusionBufSlot(nax_bf16.graph_gemm_nt_residual_bf16.single, "w_in"));
            try enc.setTensorReadOnly(op_res.tensor, fusionBufSlot(nax_bf16.graph_gemm_nt_residual_bf16.single, "residual"));
            try enc.setTensor(op_y.tensor, fusionBufSlot(nax_bf16.graph_gemm_nt_residual_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &ep, fusionParamsSlot(nax_bf16.graph_gemm_nt_residual_bf16.single));
            try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            try op_y.expectEqual(u16, &sentinel_arr);

            @memset(out_h, sentinel);
            var cb2 = try ctx.beginCommandBuffer(true);
            var enc2 = try cb2.beginCompute();
            try enc2.bindPipeline(tt, pso_nt_bias);
            try enc2.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_gemm_nt_bias_bf16.single, "x_in"));
            try enc2.setTensorReadOnly(op_w.tensor, fusionBufSlot(nax_bf16.graph_gemm_nt_bias_bf16.single, "w_in"));
            try enc2.setTensorReadOnly(op_bias.tensor, fusionBufSlot(nax_bf16.graph_gemm_nt_bias_bf16.single, "bias"));
            try enc2.setTensor(op_y.tensor, fusionBufSlot(nax_bf16.graph_gemm_nt_bias_bf16.single, "y_out"));
            try enc2.setValue(nax_bf16.NaxBf16GemmParams, &ep, fusionParamsSlot(nax_bf16.graph_gemm_nt_bias_bf16.single));
            try enc2.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc2.end();
            _ = try cb2.commitAndWait();
            try op_y.expectEqual(u16, &sentinel_arr);
        }

        const empty_quant = [_]nax_bf16.NaxBf16GemmParams{
            .{ .m_dim = 0, .n_dim = 4, .k_dim = 64 },
            .{ .m_dim = 4, .n_dim = 0, .k_dim = 64 },
            .{ .m_dim = 4, .n_dim = 4, .k_dim = 0 },
            .{ .m_dim = 4, .n_dim = 4, .k_dim = 32 },
            .{ .m_dim = 4, .n_dim = 4, .k_dim = 96 },
        };
        for (empty_quant) |ep| {
            @memset(out_h, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(tt, pso_q4_res);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_wq.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "w_q"));
            try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "w_scales"));
            try enc.setTensorReadOnly(op_wb.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "w_biases"));
            try enc.setTensorReadOnly(op_res.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "residual"));
            try enc.setTensor(op_y.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &ep, fusionParamsSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single));
            try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            try op_y.expectEqual(u16, &sentinel_arr);

            @memset(out_h, sentinel);
            var cb2 = try ctx.beginCommandBuffer(true);
            var enc2 = try cb2.beginCompute();
            try enc2.bindPipeline(tt, pso_q4_silu);
            try enc2.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single, "x_in"));
            try enc2.setTensorReadOnly(op_wq.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single, "w_q"));
            try enc2.setTensorReadOnly(op_ws.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single, "w_scales"));
            try enc2.setTensorReadOnly(op_wb.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single, "w_biases"));
            try enc2.setTensor(op_y.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single, "y_out"));
            try enc2.setValue(nax_bf16.NaxBf16GemmParams, &ep, fusionParamsSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single));
            try enc2.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc2.end();
            _ = try cb2.commitAndWait();
            try op_y.expectEqual(u16, &sentinel_arr);
        }
        try case.finish();
    }
}

test "nax_bf16: swappable format loaders (FP8 E4M3, GGUF Q4_0, GGUF Q8_0, MXFP4 + e8m0=0 FTZ) GPU parity" {
    const nax_bf16 = @import("quickgroup_nax_bf16");
    const fusion_gen = @import("qs_fusion_generated");
    const qf = @import("quickformats");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_bf16 format loaders parity")) return;

    const pso_fp8 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_gemm_fp8_e4m3_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_gemm_fp8_e4m3_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_gemm_fp8_e4m3_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] nax_bf16 FP8 E4M3 compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_q4_0 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_gemm_q4_0_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_gemm_q4_0_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_gemm_q4_0_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] nax_bf16 Q4_0 compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_q8_0 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_gemm_q8_0_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_gemm_q8_0_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_gemm_q8_0_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] nax_bf16 Q8_0 compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_mxfp4 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_gemm_mxfp4_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_gemm_mxfp4_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_gemm_mxfp4_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] nax_bf16 MXFP4 compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    inline for (.{ pso_fp8, pso_q4_0, pso_q8_0, pso_mxfp4 }) |pso| {
        try std.testing.expectEqual(@as(u32, 32), pso.simd_width);
        try std.testing.expect(pso.max_tg_threads >= 128);
    }

    const Shape = struct { m: u32, n: u32, k: u32 };
    const shapes = [_]Shape{
        .{ .m = 64, .n = 128, .k = 256 },
        .{ .m = 129, .n = 71, .k = 256 }, // multi-tile M > 64 (m0 > 0) + N tail + multi-block K
        .{ .m = 37, .n = 71, .k = 96 }, // M/N tails + odd 3-block K (k_quantum = 32)
        .{ .m = 65, .n = 129, .k = 64 }, // multi-tile M > 64 & N > 128 + 2-block K = 64 boundary
        .{ .m = 1, .n = 64, .k = 128 }, // decode M = 1
    };

    const tt = qs.op_contract.mintTestTicket();
    var rng = test_operands.Rng.init(0xBF16_006A_5A5A);
    const a = std.testing.allocator;

    for (shapes, 0..) |sh, si| {
        const M: usize = sh.m;
        const N: usize = sh.n;
        const K: usize = sh.k;
        const k_blocks: usize = K / 32;

        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        for (x_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.25, 1.25));

        // Shared synthetic source float weights `[N, K]` quantized into all 4 formats.
        const w_src = try a.alloc(f32, N * K);
        defer a.free(w_src);
        for (0..N) |n_idx| {
            const row_gain: f32 = if ((n_idx & 3) == 0) 0.02 else 1.25;
            for (0..K) |k_idx| {
                w_src[n_idx * K + k_idx] = rngUniform(&rng, -row_gain, row_gain);
            }
        }

        // 1. FP8 E4M3 (row-major [N, K] u8 + per-row f32 scales[N])
        const w_fp8_h = try a.alloc(u8, N * K);
        defer a.free(w_fp8_h);
        const s_fp8_h = try a.alloc(f32, N);
        defer a.free(s_fp8_h);
        const w_ref_fp8 = try a.alloc(f32, N * K);
        defer a.free(w_ref_fp8);
        for (0..N) |n_idx| {
            var amax: f32 = 0.0;
            for (0..K) |k_idx| amax = @max(amax, @abs(w_src[n_idx * K + k_idx]));
            const scale: f32 = if (amax > 0.0) amax / 448.0 else 1.0;
            const inv_scale: f32 = 1.0 / scale;
            s_fp8_h[n_idx] = scale;
            for (0..K) |k_idx| {
                // Exercise E4M3 subnormals on the first 4 columns of every row.
                const qbyte: u8 = if (k_idx < 4)
                    @as(u8, @intCast((k_idx & 3) + 1)) | (if ((n_idx & 1) != 0) @as(u8, 0x80) else @as(u8, 0))
                else
                    qf.encodeFp8E4M3(w_src[n_idx * K + k_idx] * inv_scale);
                w_fp8_h[n_idx * K + k_idx] = qbyte;
                w_ref_fp8[n_idx * K + k_idx] = qf.decodeFp8E4M3(qbyte) * scale;
            }
        }

        // 2. GGUF Q4_0 (row-major [N, K/32] 18-byte blocks)
        const w_q4_h = try a.alloc(u8, N * k_blocks * 18);
        defer a.free(w_q4_h);
        const w_ref_q4 = try a.alloc(f32, N * K);
        defer a.free(w_ref_q4);
        for (0..N) |n_idx| {
            const row_bytes = w_q4_h[n_idx * k_blocks * 18 .. (n_idx + 1) * k_blocks * 18];
            _ = try qf.quantizeRow(.gguf_q4_0, w_src[n_idx * K .. (n_idx + 1) * K], row_bytes);
            try qf.dequantizeRow(.gguf_q4_0, row_bytes, w_ref_q4[n_idx * K .. (n_idx + 1) * K]);
        }

        // 3. GGUF Q8_0 (row-major [N, K/32] 34-byte blocks)
        const w_q8_h = try a.alloc(u8, N * k_blocks * 34);
        defer a.free(w_q8_h);
        const w_ref_q8 = try a.alloc(f32, N * K);
        defer a.free(w_ref_q8);
        for (0..N) |n_idx| {
            const row_bytes = w_q8_h[n_idx * k_blocks * 34 .. (n_idx + 1) * k_blocks * 34];
            _ = try qf.quantizeRow(.gguf_q8_0, w_src[n_idx * K .. (n_idx + 1) * K], row_bytes);
            try qf.dequantizeRow(.gguf_q8_0, row_bytes, w_ref_q8[n_idx * K .. (n_idx + 1) * K]);
        }

        // 4. OCP MXFP4 (row-major [N, K/32] 17-byte blocks: [0..15] packed nibbles low-first + [16] e8m0)
        const w_mx_h = try a.alloc(u8, N * k_blocks * 17);
        defer a.free(w_mx_h);
        const w_ref_mx = try a.alloc(f32, N * K);
        defer a.free(w_ref_mx);
        for (0..N) |n_idx| {
            const row_bytes = w_mx_h[n_idx * k_blocks * 17 .. (n_idx + 1) * k_blocks * 17];
            _ = try qf.quantizeRow(.mxfp4, w_src[n_idx * K .. (n_idx + 1) * K], row_bytes);
            try qf.dequantizeRow(.mxfp4, row_bytes, w_ref_mx[n_idx * K .. (n_idx + 1) * K]);
        }

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_0400 + @as(u64, si) });
        defer case.deinit();
        if (M == 1) _ = try case.dimsAllow(.{ .M = 1 }, .{ .one = &.{.M} });

        const op_x = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_h },
        });
        const op_w_fp8 = try case.input("w_fp8", .uint8, &.{@intCast(N * K)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = w_fp8_h },
        });
        const op_s_fp8 = try case.input("s_fp8", .float32, &.{@intCast(N)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = s_fp8_h },
        });
        const op_w_q4 = try case.input("w_q4", .uint8, &.{@intCast(N * k_blocks * 18)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = w_q4_h },
        });
        const op_w_q8 = try case.input("w_q8", .uint8, &.{@intCast(N * k_blocks * 34)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = w_q8_h },
        });
        const op_w_mx = try case.input("w_mx", .uint8, &.{@intCast(N * k_blocks * 17)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = w_mx_h },
        });

        const op_y_fp8_1 = try case.output("y_fp8_1", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_fp8_2 = try case.output("y_fp8_2", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_q4_1 = try case.output("y_q4_1", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_q4_2 = try case.output("y_q4_2", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_q8_1 = try case.output("y_q8_1", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_q8_2 = try case.output("y_q8_2", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_mx_1 = try case.output("y_mx_1", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_mx_2 = try case.output("y_mx_2", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        const fus_params: nax_bf16.NaxBf16GemmParams = .{ .m_dim = sh.m, .n_dim = sh.n, .k_dim = sh.k };
        const geom = nax_bf16.launchGeometry(nax_bf16.graph_gemm_q4_0_bf16.single.matmul.tile_config, sh.m, sh.n);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();

        inline for (.{ op_y_fp8_1.tensor, op_y_fp8_2.tensor }) |dst| {
            try enc.bindPipeline(tt, pso_fp8);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_gemm_fp8_e4m3_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_w_fp8.tensor, fusionBufSlot(nax_bf16.graph_gemm_fp8_e4m3_bf16.single, "w_fp8"));
            try enc.setTensorReadOnly(op_s_fp8.tensor, fusionBufSlot(nax_bf16.graph_gemm_fp8_e4m3_bf16.single, "w_scales"));
            try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_gemm_fp8_e4m3_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &fus_params, fusionParamsSlot(nax_bf16.graph_gemm_fp8_e4m3_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
        }
        inline for (.{ op_y_q4_1.tensor, op_y_q4_2.tensor }) |dst| {
            try enc.bindPipeline(tt, pso_q4_0);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_0_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_w_q4.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_0_bf16.single, "w_blocks"));
            try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_gemm_q4_0_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &fus_params, fusionParamsSlot(nax_bf16.graph_gemm_q4_0_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
        }
        inline for (.{ op_y_q8_1.tensor, op_y_q8_2.tensor }) |dst| {
            try enc.bindPipeline(tt, pso_q8_0);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_gemm_q8_0_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_w_q8.tensor, fusionBufSlot(nax_bf16.graph_gemm_q8_0_bf16.single, "w_blocks"));
            try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_gemm_q8_0_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &fus_params, fusionParamsSlot(nax_bf16.graph_gemm_q8_0_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
        }
        inline for (.{ op_y_mx_1.tensor, op_y_mx_2.tensor }) |dst| {
            try enc.bindPipeline(tt, pso_mxfp4);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_gemm_mxfp4_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_w_mx.tensor, fusionBufSlot(nax_bf16.graph_gemm_mxfp4_bf16.single, "w_blocks"));
            try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_gemm_mxfp4_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &fus_params, fusionParamsSlot(nax_bf16.graph_gemm_mxfp4_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
        }

        enc.end();
        _ = try cb.commitAndWait();

        const arms = .{
            .{ "fp8_e4m3", try op_y_fp8_1.logical(u16), try op_y_fp8_2.logical(u16), w_ref_fp8 },
            .{ "gguf_q4_0", try op_y_q4_1.logical(u16), try op_y_q4_2.logical(u16), w_ref_q4 },
            .{ "gguf_q8_0", try op_y_q8_1.logical(u16), try op_y_q8_2.logical(u16), w_ref_q8 },
            .{ "mxfp4", try op_y_mx_1.logical(u16), try op_y_mx_2.logical(u16), w_ref_mx },
        };

        inline for (arms) |arm| {
            const label = arm[0];
            const got1 = arm[1];
            const got2 = arm[2];
            const w_ref = arm[3];

            var max_abs_err: f64 = 0.0;
            var max_bf16_ref_err: f64 = 0.0;
            for (0..M) |m_idx| {
                for (0..N) |n_idx| {
                    const idx = m_idx * N + n_idx;
                    // Back-to-back determinism check (bit-identical).
                    try std.testing.expectEqual(got1[idx], got2[idx]);

                    var ref64: f64 = 0.0;
                    var ref64_bf16w: f64 = 0.0;
                    var l1_acc: f64 = 0.0;
                    for (0..K) |k_idx| {
                        const xv: f64 = @floatCast(qs.bf16ToF32(x_h[m_idx * K + k_idx]));
                        const w_f32: f32 = w_ref[n_idx * K + k_idx];
                        const wv: f64 = @floatCast(w_f32);
                        const wv_bf16: f64 = @floatCast(qs.bf16ToF32(qs.f32ToBf16(w_f32)));
                        ref64 += xv * wv;
                        ref64_bf16w += xv * wv_bf16;
                        l1_acc += @abs(xv * wv);
                    }
                    const got_f: f64 = @floatCast(qs.bf16ToF32(got1[idx]));
                    const abs_err = @abs(got_f - ref64);
                    const bf16_ref_err = @abs(got_f - ref64_bf16w);
                    if (abs_err > max_abs_err) max_abs_err = abs_err;
                    if (bf16_ref_err > max_bf16_ref_err) max_bf16_ref_err = bf16_ref_err;
                    // 1) Tight check vs exact f64(x * f32_dequant(w)).
                    const tol_f32w = 0.015 * @abs(ref64) + 0.006 * l1_acc + 1.0e-3;
                    try std.testing.expect(abs_err <= tol_f32w);
                    // 2) Exact 1.5-BF16-ULP check vs f64(x * bf16(f32_dequant(w))) (zero L1 slack).
                    const tol_bf16w = 0.012 * @abs(ref64_bf16w) + 1.0e-3;
                    try std.testing.expect(bf16_ref_err <= tol_bf16w);
                }
            }
            std.debug.print(
                "[nax_bf16_formats] {s} shape=({d},{d},{d}) max_f32w_err={e:.3} max_bf16w_err={e:.3}\n",
                .{ label, M, N, K, max_abs_err, max_bf16_ref_err },
            );
        }
        try markChecked(op_y_fp8_1);
        try markChecked(op_y_fp8_2);
        try markChecked(op_y_q4_1);
        try markChecked(op_y_q4_2);
        try markChecked(op_y_q8_1);
        try markChecked(op_y_q8_2);
        try markChecked(op_y_mx_1);
        try markChecked(op_y_mx_2);
        try case.finish();
    }

    // Dedicated FP8 E4M3 all-subnormal parity test:
    // Every weight is an E4M3 subnormal code in 0x01..0x07 (even rows, +(1..7)/512) or
    // 0x81..0x87 (odd rows, -(1..7)/512), paired with per-row scales in [32.0, 60.0] and positive
    // activations in {1.0, 1.5}. True outputs land in O(15..50) with both signs, so any decoder
    // that flushes E4M3 subnormals to zero produces got == 0 and max_abs_err >> 1.0.
    {
        const M: usize = 16;
        const N: usize = 64;
        const K: usize = 64;

        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        const w_fp8_h = try a.alloc(u8, N * K);
        defer a.free(w_fp8_h);
        const s_fp8_h = try a.alloc(f32, N);
        defer a.free(s_fp8_h);
        const w_ref_fp8 = try a.alloc(f32, N * K);
        defer a.free(w_ref_fp8);

        for (0..M) |m_idx| {
            for (0..K) |k_idx| {
                const xv: f32 = if (((m_idx + k_idx) & 1) == 0) 1.0 else 1.5;
                x_h[m_idx * K + k_idx] = qs.f32ToBf16(xv);
            }
        }
        for (0..N) |n_idx| {
            const scale: f32 = 32.0 + @as(f32, @floatFromInt(n_idx & 7)) * 4.0;
            const sign_mask: u8 = if ((n_idx & 1) != 0) 0x80 else 0x00;
            s_fp8_h[n_idx] = scale;
            for (0..K) |k_idx| {
                const mant: u8 = @intCast(((n_idx + k_idx) % 7) + 1); // 0x01..0x07
                const qbyte: u8 = sign_mask | mant;
                w_fp8_h[n_idx * K + k_idx] = qbyte;
                w_ref_fp8[n_idx * K + k_idx] = qf.decodeFp8E4M3(qbyte) * scale;
            }
        }

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_04A0 });
        defer case.deinit();
        const op_x = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_h },
        });
        const op_w_fp8 = try case.input("w_fp8", .uint8, &.{@intCast(N * K)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = w_fp8_h },
        });
        const op_s_fp8 = try case.input("s_fp8", .float32, &.{@intCast(N)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = s_fp8_h },
        });
        const op_y = try case.output("y", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const p: nax_bf16.NaxBf16GemmParams = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const geom = nax_bf16.launchGeometry(nax_bf16.graph_gemm_fp8_e4m3_bf16.single.matmul.tile_config, @intCast(M), @intCast(N));

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_fp8);
        try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_gemm_fp8_e4m3_bf16.single, "x_in"));
        try enc.setTensorReadOnly(op_w_fp8.tensor, fusionBufSlot(nax_bf16.graph_gemm_fp8_e4m3_bf16.single, "w_fp8"));
        try enc.setTensorReadOnly(op_s_fp8.tensor, fusionBufSlot(nax_bf16.graph_gemm_fp8_e4m3_bf16.single, "w_scales"));
        try enc.setTensor(op_y.tensor, fusionBufSlot(nax_bf16.graph_gemm_fp8_e4m3_bf16.single, "y_out"));
        try enc.setValue(nax_bf16.NaxBf16GemmParams, &p, fusionParamsSlot(nax_bf16.graph_gemm_fp8_e4m3_bf16.single));
        try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
        enc.end();
        _ = try cb.commitAndWait();

        const got = try op_y.logical(u16);
        var max_abs_err: f64 = 0.0;
        var min_abs_got: f64 = std.math.inf(f64);
        var mismatches: usize = 0;
        for (0..M) |m_idx| {
            for (0..N) |n_idx| {
                var ref64: f64 = 0.0;
                for (0..K) |k_idx| {
                    const xv: f64 = @floatCast(qs.bf16ToF32(x_h[m_idx * K + k_idx]));
                    const wv: f64 = @floatCast(w_ref_fp8[n_idx * K + k_idx]);
                    ref64 += xv * wv;
                }
                const got_f: f64 = @floatCast(qs.bf16ToF32(got[m_idx * N + n_idx]));
                try std.testing.expect(@abs(ref64) > 10.0);
                if (@abs(got_f) < min_abs_got) min_abs_got = @abs(got_f);
                const abs_err = @abs(got_f - ref64);
                if (abs_err > max_abs_err) max_abs_err = abs_err;
                const tol = 0.012 * @abs(ref64) + 1.0e-3;
                if (@abs(got_f) <= 10.0 or abs_err > tol) mismatches += 1;
            }
        }
        std.debug.print(
            "[nax_bf16_formats] fp8_e4m3 all-subnormal edge case shape=({d},{d},{d}) max_abs_err={e:.3} min_abs_got={e:.3} mismatches={d}\n",
            .{ M, N, K, max_abs_err, min_abs_got, mismatches },
        );
        try std.testing.expect(min_abs_got > 10.0);
        try std.testing.expectEqual(@as(usize, 0), mismatches);
        try markChecked(op_y);
        try case.finish();
    }

    // Dedicated MXFP4 e8m0 boundary parity test (#922 Ruling (b) / P1 / PR 1a):
    // - e8m0 == 0 (`2^-127` subnormal scale): Metal FP32 DAZ/FTZ flushes to 0.0, matching stock MLX 0.33.0.
    // - e8m0 == 1 (`2^-126` normal scale): codes >= 1.0 stay exact; code 1 (+-0.5) flushes to 0.0.
    // - e8m0 == 253 (`2^126`) and 254 (`2^127`): high-exponent finite scales match exact reference
    //   without overflow/truncation when paired with 2^-125 activations and finite E2M1 codes.
    // - e8m0 == 255 (`+qNaN`): propagates NaN to every output element.
    for ([_]u8{ 0, 1, 253, 254, 255 }) |test_e8m0| {
        const M: usize = 16;
        const N: usize = 64;
        const K: usize = 64;
        const k_blocks: usize = K / 32;

        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        const w_mx_h = try a.alloc(u8, N * k_blocks * 17);
        defer a.free(w_mx_h);
        const w_ref_mx = try a.alloc(f32, N * K);
        defer a.free(w_ref_mx);

        const x_base: f32 = if (test_e8m0 <= 1)
            @bitCast(@as(u32, (125 + 127) << 23)) // 2^+125
        else if (test_e8m0 == 253 or test_e8m0 == 254)
            @bitCast(@as(u32, (127 - 125) << 23)) // 2^-125
        else
            1.0;
        for (0..M) |m_idx| {
            for (0..K) |k_idx| {
                const scale_a: f32 = if (((m_idx + k_idx) & 1) == 0) 1.0 else 1.5;
                x_h[m_idx * K + k_idx] = qs.f32ToBf16(x_base * scale_a);
            }
        }
        const sc_f32 = qf.codecs.common.decodeE8M0(test_e8m0);
        for (0..N) |n_idx| {
            for (0..k_blocks) |b_idx| {
                const blk_off = (n_idx * k_blocks + b_idx) * 17;
                for (0..16) |byte_i| {
                    // For e8m0 <= 1: codes {1,4,5,6,7} (e8m0=1 exercises both subnormal +-0.5 FTZ and normal >=2.0).
                    // For e8m0 == 253: codes {1,2,3,4,5} ({0.5..3.0} * 2^126 <= 1.5*2^127, all finite in BF16).
                    // For e8m0 == 254: codes {1,2,3} ({0.5, 1.0, 1.5} * 2^127 <= 1.5*2^127, all finite in BF16).
                    // For e8m0 == 255: codes {0,1,2,3} (including 0 * qNaN = qNaN).
                    const c0: u8 = switch (test_e8m0) {
                        0 => @intCast(4 + ((n_idx + byte_i) & 3)),
                        1 => if ((byte_i & 3) == 0) 1 else @intCast(4 + ((n_idx + byte_i) & 3)),
                        253 => @intCast(1 + ((n_idx + byte_i) % 5)),
                        254 => @intCast(1 + ((n_idx + byte_i) % 3)),
                        else => @intCast((n_idx + byte_i) & 3),
                    };
                    const c1: u8 = switch (test_e8m0) {
                        0 => @intCast(4 + ((n_idx + byte_i + 1) & 3)),
                        1 => @intCast(4 + ((n_idx + byte_i + 1) & 3)),
                        253 => @intCast(1 + ((n_idx + byte_i + 1) % 5)),
                        254 => @intCast(1 + ((n_idx + byte_i + 1) % 3)),
                        else => @intCast((n_idx + byte_i + 1) & 3),
                    };
                    const sign_mask: u8 = if ((n_idx & 1) != 0) 0x8 else 0x0;
                    const n0 = c0 | sign_mask;
                    const n1 = c1 | sign_mask;
                    w_mx_h[blk_off + byte_i] = n0 | (n1 << 4);
                    w_ref_mx[n_idx * K + b_idx * 32 + byte_i * 2 + 0] = qf.codecs.common.ftzMulF32(qf.codecs.ocp_mx.E2M1_LUT[n0], sc_f32);
                    w_ref_mx[n_idx * K + b_idx * 32 + byte_i * 2 + 1] = qf.codecs.common.ftzMulF32(qf.codecs.ocp_mx.E2M1_LUT[n1], sc_f32);
                }
                w_mx_h[blk_off + 16] = test_e8m0;
            }
        }

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_04B0 });
        defer case.deinit();
        const op_x = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_h },
        });
        const op_w_mx = try case.input("w_mx", .uint8, &.{@intCast(N * k_blocks * 17)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = w_mx_h },
        });
        const op_y = try case.output("y", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const p: nax_bf16.NaxBf16GemmParams = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const geom = nax_bf16.launchGeometry(nax_bf16.graph_gemm_mxfp4_bf16.single.matmul.tile_config, @intCast(M), @intCast(N));

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_mxfp4);
        try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_gemm_mxfp4_bf16.single, "x_in"));
        try enc.setTensorReadOnly(op_w_mx.tensor, fusionBufSlot(nax_bf16.graph_gemm_mxfp4_bf16.single, "w_blocks"));
        try enc.setTensor(op_y.tensor, fusionBufSlot(nax_bf16.graph_gemm_mxfp4_bf16.single, "y_out"));
        try enc.setValue(nax_bf16.NaxBf16GemmParams, &p, fusionParamsSlot(nax_bf16.graph_gemm_mxfp4_bf16.single));
        try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
        enc.end();
        _ = try cb.commitAndWait();

        const got = try op_y.logical(u16);
        var max_abs_err: f64 = 0.0;
        for (0..M) |m_idx| {
            for (0..N) |n_idx| {
                var ref64: f64 = 0.0;
                for (0..K) |k_idx| {
                    const xv: f64 = @floatCast(qs.bf16ToF32(x_h[m_idx * K + k_idx]));
                    const wv: f64 = @floatCast(w_ref_mx[n_idx * K + k_idx]);
                    ref64 += xv * wv;
                }
                const got_f: f64 = @floatCast(qs.bf16ToF32(got[m_idx * N + n_idx]));
                if (test_e8m0 == 0) {
                    try std.testing.expectEqual(@as(f64, 0.0), ref64);
                    try std.testing.expectEqual(@as(f64, 0.0), got_f);
                } else if (test_e8m0 == 255) {
                    try std.testing.expect(std.math.isNan(ref64));
                    try std.testing.expect(std.math.isNan(got_f));
                } else {
                    try std.testing.expect(@abs(ref64) > 10.0);
                    try std.testing.expect(@abs(got_f) > 10.0);
                    const abs_err = @abs(got_f - ref64);
                    if (abs_err > max_abs_err) max_abs_err = abs_err;
                    try std.testing.expect(abs_err <= 0.015 * @abs(ref64) + 1.0e-3);
                }
            }
        }
        std.debug.print(
            "[nax_bf16_formats] mxfp4 e8m0={d} boundary edge case shape=({d},{d},{d}) max_abs_err={e:.3}\n",
            .{ test_e8m0, M, N, K, max_abs_err },
        );
        try markChecked(op_y);
        try case.finish();
    }

    // Empty-shape early-return safety across all four format-loader graphs (M=0, N=0, K=0).
    {
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_04F0 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });

        const op_x = try case.input("x", .bfloat16, &.{ 1, 32 }, .{ .layout = .packed_no_contract });
        const op_w = try case.input("w", .uint8, &.{64}, .{ .layout = .packed_no_contract });
        const op_s = try case.input("s", .float32, &.{4}, .{ .layout = .packed_no_contract });
        const sentinel: u16 = qs.f32ToBf16(-42.0);
        const sentinel_arr: [16]u16 = @splat(sentinel);
        const op_y = try case.inout("y", .bfloat16, &.{ 4, 4 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &sentinel_arr },
        });
        const out_h = liveSlice(op_y, u16);

        const empty_cases = [_]nax_bf16.NaxBf16GemmParams{
            .{ .m_dim = 0, .n_dim = 4, .k_dim = 32 },
            .{ .m_dim = 4, .n_dim = 0, .k_dim = 32 },
            .{ .m_dim = 4, .n_dim = 4, .k_dim = 0 },
        };

        for (empty_cases) |empty_p| {
            // FP8 E4M3
            @memset(out_h, sentinel);
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(tt, pso_fp8);
                try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_gemm_fp8_e4m3_bf16.single, "x_in"));
                try enc.setTensorReadOnly(op_w.tensor, fusionBufSlot(nax_bf16.graph_gemm_fp8_e4m3_bf16.single, "w_fp8"));
                try enc.setTensorReadOnly(op_s.tensor, fusionBufSlot(nax_bf16.graph_gemm_fp8_e4m3_bf16.single, "w_scales"));
                try enc.setTensor(op_y.tensor, fusionBufSlot(nax_bf16.graph_gemm_fp8_e4m3_bf16.single, "y_out"));
                try enc.setValue(nax_bf16.NaxBf16GemmParams, &empty_p, fusionParamsSlot(nax_bf16.graph_gemm_fp8_e4m3_bf16.single));
                try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
                try op_y.expectEqual(u16, &sentinel_arr);
            }

            // Q4_0, Q8_0, MXFP4
            inline for (.{
                .{ pso_q4_0, nax_bf16.graph_gemm_q4_0_bf16.single },
                .{ pso_q8_0, nax_bf16.graph_gemm_q8_0_bf16.single },
                .{ pso_mxfp4, nax_bf16.graph_gemm_mxfp4_bf16.single },
            }) |arm| {
                @memset(out_h, sentinel);
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(tt, arm[0]);
                try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(arm[1], "x_in"));
                try enc.setTensorReadOnly(op_w.tensor, fusionBufSlot(arm[1], "w_blocks"));
                try enc.setTensor(op_y.tensor, fusionBufSlot(arm[1], "y_out"));
                try enc.setValue(nax_bf16.NaxBf16GemmParams, &empty_p, fusionParamsSlot(arm[1]));
                try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
                try op_y.expectEqual(u16, &sentinel_arr);
            }
        }
        try case.finish();
    }
}

test "nax_bf16: FP8-Block128 (2D 128x128 scales) GPU parity across M>64 non-aligned and multi-block scales" {
    const nax_bf16 = @import("quickgroup_nax_bf16");
    const fusion_gen = @import("qs_fusion_generated");
    const qf = @import("quickformats");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_bf16 fp8-block128 parity")) return;

    const pso_fp8_b128 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_gemm_fp8_b128_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_gemm_fp8_b128_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_gemm_fp8_b128_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] nax_bf16 FP8-Block128 compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    try std.testing.expectEqual(@as(u32, 32), pso_fp8_b128.simd_width);
    try std.testing.expect(pso_fp8_b128.max_tg_threads >= 128);

    const Shape = struct { m: u32, n: u32, k: u32 };
    const shapes = [_]Shape{
        .{ .m = 64, .n = 256, .k = 256 }, // aligned 2x2 scale blocks
        .{ .m = 73, .n = 135, .k = 192 }, // M>64 non-aligned, N & K crossing 128-boundary (2x2 scale blocks)
        .{ .m = 129, .n = 257, .k = 288 }, // M>128 multi-tile, N & K crossing 256-boundary (3x3 scale blocks)
        .{ .m = 1, .n = 192, .k = 256 }, // decode M=1, 2x2 scale blocks
    };

    const tt = qs.op_contract.mintTestTicket();
    var rng = test_operands.Rng.init(0xBF16_B128_4242);
    const a = std.testing.allocator;

    for (shapes, 0..) |sh, si| {
        const M: usize = sh.m;
        const N: usize = sh.n;
        const K: usize = sh.k;
        const nb_n: usize = (N + 127) / 128;
        const nb_k: usize = (K + 127) / 128;

        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        const w_fp8_h = try a.alloc(u8, N * K);
        defer a.free(w_fp8_h);
        const s_fp8_h = try a.alloc(f32, nb_n * nb_k);
        defer a.free(s_fp8_h);
        for (x_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.1, 1.1));

        const w_ref = try a.alloc(f32, N * K);
        defer a.free(w_ref);

        for (0..nb_n) |bn_i| {
            for (0..nb_k) |bk_i| {
                // Distinct per-(bn, bk) block scale so any scale-block mis-indexing fails immediately.
                const blk_gain: f32 = 0.08 + 0.41 * @as(f32, @floatFromInt(bn_i)) + 0.67 * @as(f32, @floatFromInt(bk_i));
                const sc: f32 = blk_gain / 448.0;
                s_fp8_h[bn_i * nb_k + bk_i] = sc;
                const inv_sc: f32 = 1.0 / sc;
                const n_start = bn_i * 128;
                const n_end = @min(n_start + 128, N);
                const k_start = bk_i * 128;
                const k_end = @min(k_start + 128, K);
                for (n_start..n_end) |ni| {
                    for (k_start..k_end) |ki| {
                        const qb: u8 = if (ki < 4)
                            @as(u8, @intCast((ki & 3) + 1)) | (if ((ni & 1) != 0) @as(u8, 0x80) else @as(u8, 0))
                        else
                            qf.encodeFp8E4M3(rngUniform(&rng, -blk_gain, blk_gain) * inv_sc);
                        w_fp8_h[ni * K + ki] = qb;
                        w_ref[ni * K + ki] = qf.decodeFp8E4M3(qb) * sc;
                    }
                }
            }
        }

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_0500 + @as(u64, si) });
        defer case.deinit();
        if (M == 1 or nb_n * nb_k == 1) _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });

        const op_x = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_h },
        });
        const op_w = try case.input("w_fp8", .uint8, &.{@intCast(N * K)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = w_fp8_h },
        });
        const op_s = try case.input("s_fp8", .float32, &.{@intCast(nb_n * nb_k)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = s_fp8_h },
        });
        const op_y1 = try case.output("y1", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y2 = try case.output("y2", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        const p: nax_bf16.NaxBf16GemmParams = .{ .m_dim = sh.m, .n_dim = sh.n, .k_dim = sh.k };
        const geom = nax_bf16.launchGeometry(nax_bf16.graph_gemm_fp8_b128_bf16.single.matmul.tile_config, sh.m, sh.n);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        inline for (.{ op_y1.tensor, op_y2.tensor }) |dst| {
            try enc.bindPipeline(tt, pso_fp8_b128);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_gemm_fp8_b128_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_w.tensor, fusionBufSlot(nax_bf16.graph_gemm_fp8_b128_bf16.single, "w_fp8"));
            try enc.setTensorReadOnly(op_s.tensor, fusionBufSlot(nax_bf16.graph_gemm_fp8_b128_bf16.single, "w_scales"));
            try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_gemm_fp8_b128_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &p, fusionParamsSlot(nax_bf16.graph_gemm_fp8_b128_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
        }
        enc.end();
        _ = try cb.commitAndWait();

        const got1 = try op_y1.logical(u16);
        try op_y2.expectEqual(u16, got1);

        var max_abs: f64 = 0.0;
        for (0..M) |mi| {
            for (0..N) |ni| {
                var acc: f64 = 0.0;
                for (0..K) |ki| {
                    acc += @as(f64, @floatCast(qs.bf16ToF32(x_h[mi * K + ki]))) * @as(f64, @floatCast(w_ref[ni * K + ki]));
                }
                const got_f: f64 = @floatCast(qs.bf16ToF32(got1[mi * N + ni]));
                const err = @abs(got_f - acc);
                if (err > max_abs) max_abs = err;
                try std.testing.expect(err <= 0.015 * @abs(acc) + 0.08);
            }
        }
        std.debug.print(
            "[nax_bf16_fp8_b128] shape=({d},{d},{d}) blocks=({d}x{d}) max_abs_err={e:.3}\n",
            .{ M, N, K, nb_n, nb_k, max_abs },
        );
        try markChecked(op_y1);
        try case.finish();
    }

    // Empty-shape early-return safety (M=0, N=0, K=0).
    {
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_05F0 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });

        const op_x = try case.input("x", .bfloat16, &.{ 1, 32 }, .{ .layout = .packed_no_contract });
        const op_w = try case.input("w", .uint8, &.{64}, .{ .layout = .packed_no_contract });
        const op_s = try case.input("s", .float32, &.{4}, .{ .layout = .packed_no_contract });
        const sentinel: u16 = qs.f32ToBf16(-37.5);
        const sentinel_arr: [16]u16 = @splat(sentinel);
        const op_y = try case.inout("y", .bfloat16, &.{ 4, 4 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &sentinel_arr },
        });
        const out_h = liveSlice(op_y, u16);
        for ([_]nax_bf16.NaxBf16GemmParams{
            .{ .m_dim = 0, .n_dim = 4, .k_dim = 32 },
            .{ .m_dim = 4, .n_dim = 0, .k_dim = 32 },
            .{ .m_dim = 4, .n_dim = 4, .k_dim = 0 },
        }) |empty_p| {
            @memset(out_h, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(tt, pso_fp8_b128);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_gemm_fp8_b128_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_w.tensor, fusionBufSlot(nax_bf16.graph_gemm_fp8_b128_bf16.single, "w_fp8"));
            try enc.setTensorReadOnly(op_s.tensor, fusionBufSlot(nax_bf16.graph_gemm_fp8_b128_bf16.single, "w_scales"));
            try enc.setTensor(op_y.tensor, fusionBufSlot(nax_bf16.graph_gemm_fp8_b128_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &empty_p, fusionParamsSlot(nax_bf16.graph_gemm_fp8_b128_bf16.single));
            try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            try op_y.expectEqual(u16, &sentinel_arr);
        }
        try case.finish();
    }
}

test "nax_bf16: narrow BM=16 in-TG Split-K decode core GPU parity across M=1,5,16,17 and all 6 graphs" {
    const nax_bf16 = @import("quickgroup_nax_bf16");
    const fusion_gen = @import("qs_fusion_generated");
    const qf = @import("quickformats");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_bf16 narrow decode parity")) return;

    const pso_nt = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_narrow_nt_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_narrow_nt_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_narrow_nt_bf16_metal_math_mode,
    });
    const pso_nt_res = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_narrow_nt_residual_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_narrow_nt_residual_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_narrow_nt_residual_bf16_metal_math_mode,
    });
    const pso_q4 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_narrow_q4_g64_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_narrow_q4_g64_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_narrow_q4_g64_bf16_metal_math_mode,
    });
    const pso_q4_silu = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_math_mode,
    });
    const pso_fp8 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_narrow_fp8_b128_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_narrow_fp8_b128_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_narrow_fp8_b128_bf16_metal_math_mode,
    });
    const pso_mx = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_narrow_mxfp4_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_narrow_mxfp4_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_narrow_mxfp4_bf16_metal_math_mode,
    });
    inline for (.{ pso_nt, pso_nt_res, pso_q4, pso_q4_silu, pso_fp8, pso_mx }) |pso| {
        try std.testing.expectEqual(@as(u32, 32), pso.simd_width);
        try std.testing.expect(pso.max_tg_threads >= 128);
    }

    const Shape = struct { m: u32, n: u32, k: u32 };
    const shapes = [_]Shape{
        .{ .m = 1, .n = 192, .k = 256 }, // single-row decode, even k_steps=8
        .{ .m = 5, .n = 135, .k = 192 }, // partial sub-tile M=5, non-aligned N=135, 2x2 FP8 blocks
        .{ .m = 16, .n = 128, .k = 256 }, // exact single BM=16 tile
        .{ .m = 17, .n = 71, .k = 192 }, // multi-tile M=17 (> BM=16) + N tail
    };

    const tt = qs.op_contract.mintTestTicket();
    var rng = test_operands.Rng.init(0xBF16_1616_D00D);
    const a = std.testing.allocator;

    for (shapes, 0..) |sh, si| {
        const M: usize = sh.m;
        const N: usize = sh.n;
        const K: usize = sh.k;
        const nb_n: usize = (N + 127) / 128;
        const nb_k: usize = (K + 127) / 128;
        const words_q4: usize = K / 8;
        const ng64: usize = K / 64;
        const k_blocks32: usize = K / 32;

        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        const w_bf_h = try a.alloc(u16, N * K);
        defer a.free(w_bf_h);
        const res_h = try a.alloc(u16, M * N);
        defer a.free(res_h);
        const wq4_h = try a.alloc(u32, N * words_q4);
        defer a.free(wq4_h);
        const sq4_h = try a.alloc(u16, N * ng64);
        defer a.free(sq4_h);
        const bq4_h = try a.alloc(u16, N * ng64);
        defer a.free(bq4_h);
        const wfp8_h = try a.alloc(u8, N * K);
        defer a.free(wfp8_h);
        const sfp8_h = try a.alloc(f32, nb_n * nb_k);
        defer a.free(sfp8_h);
        const wmx_h = try a.alloc(u8, N * k_blocks32 * 17);
        defer a.free(wmx_h);

        for (x_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
        for (w_bf_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
        for (res_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.5, 1.5));
        for (wq4_h) |*v| v.* = rngU32(&rng);
        for (sq4_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, 0.008, 0.14));
        for (bq4_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -0.35, 0.35));

        const w_ref_fp8 = try a.alloc(f32, N * K);
        defer a.free(w_ref_fp8);
        for (0..nb_n) |bn_i| {
            for (0..nb_k) |bk_i| {
                const blk_gain: f32 = 0.12 + 0.35 * @as(f32, @floatFromInt(bn_i)) + 0.53 * @as(f32, @floatFromInt(bk_i));
                const sc: f32 = blk_gain / 448.0;
                sfp8_h[bn_i * nb_k + bk_i] = sc;
                const inv_sc: f32 = 1.0 / sc;
                for (bn_i * 128..@min((bn_i + 1) * 128, N)) |ni| {
                    for (bk_i * 128..@min((bk_i + 1) * 128, K)) |ki| {
                        const qb = qf.encodeFp8E4M3(rngUniform(&rng, -blk_gain, blk_gain) * inv_sc);
                        wfp8_h[ni * K + ki] = qb;
                        w_ref_fp8[ni * K + ki] = qf.decodeFp8E4M3(qb) * sc;
                    }
                }
            }
        }

        const w_src_mx = try a.alloc(f32, N * K);
        defer a.free(w_src_mx);
        for (w_src_mx) |*v| v.* = rngUniform(&rng, -1.25, 1.25);
        const w_ref_mx = try a.alloc(f32, N * K);
        defer a.free(w_ref_mx);
        for (0..N) |ni| {
            const row_b = wmx_h[ni * k_blocks32 * 17 .. (ni + 1) * k_blocks32 * 17];
            _ = try qf.quantizeRow(.mxfp4, w_src_mx[ni * K .. (ni + 1) * K], row_b);
            try qf.dequantizeRow(.mxfp4, row_b, w_ref_mx[ni * K .. (ni + 1) * K]);
        }

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_0600 + @as(u64, si) });
        defer case.deinit();
        if (M == 1 or nb_n * nb_k == 1) _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });

        const op_x = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_h },
        });
        const op_w_bf = try case.input("w_bf", .bfloat16, &.{ @intCast(N), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = w_bf_h },
        });
        const op_res = try case.input("res", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = res_h },
        });
        const op_w_q4 = try case.input("w_q4", .uint32, &.{ @intCast(N), @intCast(words_q4) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = wq4_h },
        });
        const op_s_q4 = try case.input("s_q4", .bfloat16, &.{ @intCast(N), @intCast(ng64) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = sq4_h },
        });
        const op_b_q4 = try case.input("b_q4", .bfloat16, &.{ @intCast(N), @intCast(ng64) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = bq4_h },
        });
        const op_w_fp8 = try case.input("w_fp8", .uint8, &.{@intCast(N * K)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = wfp8_h },
        });
        const op_s_fp8 = try case.input("s_fp8", .float32, &.{@intCast(nb_n * nb_k)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = sfp8_h },
        });
        const op_w_mx = try case.input("w_mx", .uint8, &.{@intCast(N * k_blocks32 * 17)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = wmx_h },
        });

        const op_y_nt1 = try case.output("y_nt1", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_nt2 = try case.output("y_nt2", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_res = try case.output("y_res", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_q4_1 = try case.output("y_q4_1", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_q4_2 = try case.output("y_q4_2", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_silu = try case.output("y_silu", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_fp8 = try case.output("y_fp8", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_mx = try case.output("y_mx", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        const p: nax_bf16.NaxBf16GemmParams = .{ .m_dim = sh.m, .n_dim = sh.n, .k_dim = sh.k };
        const geom = nax_bf16.narrowLaunchGeometry(nax_bf16.graph_narrow_nt_bf16.single.matmul.tile_config, sh.m, sh.n);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        inline for (.{ op_y_nt1.tensor, op_y_nt2.tensor }) |dst| {
            try enc.bindPipeline(tt, pso_nt);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_narrow_nt_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_w_bf.tensor, fusionBufSlot(nax_bf16.graph_narrow_nt_bf16.single, "w_in"));
            try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_narrow_nt_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &p, fusionParamsSlot(nax_bf16.graph_narrow_nt_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
        }
        {
            try enc.bindPipeline(tt, pso_nt_res);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_narrow_nt_residual_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_w_bf.tensor, fusionBufSlot(nax_bf16.graph_narrow_nt_residual_bf16.single, "w_in"));
            try enc.setTensorReadOnly(op_res.tensor, fusionBufSlot(nax_bf16.graph_narrow_nt_residual_bf16.single, "residual"));
            try enc.setTensor(op_y_res.tensor, fusionBufSlot(nax_bf16.graph_narrow_nt_residual_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &p, fusionParamsSlot(nax_bf16.graph_narrow_nt_residual_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
        }
        inline for (.{ op_y_q4_1.tensor, op_y_q4_2.tensor }) |dst| {
            try enc.bindPipeline(tt, pso_q4);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_narrow_q4_g64_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_w_q4.tensor, fusionBufSlot(nax_bf16.graph_narrow_q4_g64_bf16.single, "w_q"));
            try enc.setTensorReadOnly(op_s_q4.tensor, fusionBufSlot(nax_bf16.graph_narrow_q4_g64_bf16.single, "w_scales"));
            try enc.setTensorReadOnly(op_b_q4.tensor, fusionBufSlot(nax_bf16.graph_narrow_q4_g64_bf16.single, "w_biases"));
            try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_narrow_q4_g64_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &p, fusionParamsSlot(nax_bf16.graph_narrow_q4_g64_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
        }
        {
            try enc.bindPipeline(tt, pso_q4_silu);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_narrow_q4_g64_silu_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_w_q4.tensor, fusionBufSlot(nax_bf16.graph_narrow_q4_g64_silu_bf16.single, "w_q"));
            try enc.setTensorReadOnly(op_s_q4.tensor, fusionBufSlot(nax_bf16.graph_narrow_q4_g64_silu_bf16.single, "w_scales"));
            try enc.setTensorReadOnly(op_b_q4.tensor, fusionBufSlot(nax_bf16.graph_narrow_q4_g64_silu_bf16.single, "w_biases"));
            try enc.setTensor(op_y_silu.tensor, fusionBufSlot(nax_bf16.graph_narrow_q4_g64_silu_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &p, fusionParamsSlot(nax_bf16.graph_narrow_q4_g64_silu_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
        }
        {
            try enc.bindPipeline(tt, pso_fp8);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_narrow_fp8_b128_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_w_fp8.tensor, fusionBufSlot(nax_bf16.graph_narrow_fp8_b128_bf16.single, "w_fp8"));
            try enc.setTensorReadOnly(op_s_fp8.tensor, fusionBufSlot(nax_bf16.graph_narrow_fp8_b128_bf16.single, "w_scales"));
            try enc.setTensor(op_y_fp8.tensor, fusionBufSlot(nax_bf16.graph_narrow_fp8_b128_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &p, fusionParamsSlot(nax_bf16.graph_narrow_fp8_b128_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
        }
        {
            try enc.bindPipeline(tt, pso_mx);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_narrow_mxfp4_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_w_mx.tensor, fusionBufSlot(nax_bf16.graph_narrow_mxfp4_bf16.single, "w_blocks"));
            try enc.setTensor(op_y_mx.tensor, fusionBufSlot(nax_bf16.graph_narrow_mxfp4_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &p, fusionParamsSlot(nax_bf16.graph_narrow_mxfp4_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
        }
        enc.end();
        _ = try cb.commitAndWait();

        const got_nt1 = try op_y_nt1.logical(u16);
        const got_res = try op_y_res.logical(u16);
        const got_q4_1 = try op_y_q4_1.logical(u16);
        const got_silu = try op_y_silu.logical(u16);
        const got_fp8 = try op_y_fp8.logical(u16);
        const got_mx = try op_y_mx.logical(u16);

        // Deterministic in-TG Split-K=2 reduction: back-to-back runs must be bit-exact.
        try op_y_nt2.expectEqual(u16, got_nt1);
        try op_y_q4_2.expectEqual(u16, got_q4_1);

        for (0..M) |mi| {
            for (0..N) |ni| {
                var acc_bf: f64 = 0.0;
                var acc_q4: f64 = 0.0;
                var acc_fp8: f64 = 0.0;
                var acc_mx: f64 = 0.0;
                for (0..K) |ki| {
                    const xv: f64 = @floatCast(qs.bf16ToF32(x_h[mi * K + ki]));
                    acc_bf += xv * @as(f64, @floatCast(qs.bf16ToF32(w_bf_h[ni * K + ki])));
                    const wword = wq4_h[ni * words_q4 + (ki >> 3)];
                    const nib: f64 = @floatFromInt((wword >> @intCast((ki & 7) * 4)) & 0xF);
                    const g_idx = ni * ng64 + (ki >> 6);
                    const wq4_f: f64 = @floatCast(qs.bf16ToF32(qs.f32ToBf16(
                        @as(f32, @floatCast(nib)) * qs.bf16ToF32(sq4_h[g_idx]) + qs.bf16ToF32(bq4_h[g_idx]),
                    )));
                    acc_q4 += xv * wq4_f;
                    acc_fp8 += xv * @as(f64, @floatCast(w_ref_fp8[ni * K + ki]));
                    acc_mx += xv * @as(f64, @floatCast(w_ref_mx[ni * K + ki]));
                }
                const rv: f64 = @floatCast(qs.bf16ToF32(res_h[mi * N + ni]));
                const ref_res = acc_bf + rv;
                const ref_silu = acc_q4 / (1.0 + @exp(-acc_q4));

                try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(got_nt1[mi * N + ni]))) - acc_bf) <= 0.015 * @abs(acc_bf) + 0.08);
                try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(got_res[mi * N + ni]))) - ref_res) <= 0.015 * @abs(ref_res) + 0.08);
                try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(got_q4_1[mi * N + ni]))) - acc_q4) <= 0.015 * @abs(acc_q4) + 0.08);
                try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(got_silu[mi * N + ni]))) - ref_silu) <= 0.015 * @abs(ref_silu) + 0.08);
                try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(got_fp8[mi * N + ni]))) - acc_fp8) <= 0.015 * @abs(acc_fp8) + 0.08);
                try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(got_mx[mi * N + ni]))) - acc_mx) <= 0.015 * @abs(acc_mx) + 0.08);
            }
        }
        std.debug.print("[nax_bf16_narrow] all 6 graphs passed shape=({d},{d},{d})\n", .{ M, N, K });
        try markChecked(op_y_nt1);
        try markChecked(op_y_res);
        try markChecked(op_y_q4_1);
        try markChecked(op_y_silu);
        try markChecked(op_y_fp8);
        try markChecked(op_y_mx);
        try case.finish();
    }

    // Odd k_steps (K=160 -> 5 k_steps, K=32 -> 1 k_step) on TGP-staged Split-K=2 + K-tail (K=19, K=40) on direct NT.
    for ([_]Shape{
        .{ .m = 5, .n = 71, .k = 160 }, // odd 5 k_steps on FP8-B128 Split-K=2
        .{ .m = 17, .n = 64, .k = 32 }, // single k_step=1 on Split-K=2 (sg_k=1 idle)
    }, 0..) |sh, si| {
        const M: usize = sh.m;
        const N: usize = sh.n;
        const K: usize = sh.k;
        const nb_n: usize = (N + 127) / 128;
        const nb_k: usize = (K + 127) / 128;
        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        const w_h = try a.alloc(u8, N * K);
        defer a.free(w_h);
        const s_h = try a.alloc(f32, nb_n * nb_k);
        defer a.free(s_h);
        for (x_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
        const w_ref = try a.alloc(f32, N * K);
        defer a.free(w_ref);
        for (0..nb_n) |bn_i| {
            for (0..nb_k) |bk_i| {
                const sc: f32 = (0.25 + 0.5 * @as(f32, @floatFromInt(bk_i))) / 448.0;
                s_h[bn_i * nb_k + bk_i] = sc;
                for (bn_i * 128..@min((bn_i + 1) * 128, N)) |ni| {
                    for (bk_i * 128..@min((bk_i + 1) * 128, K)) |ki| {
                        const qb = qf.encodeFp8E4M3(rngUniform(&rng, -0.5, 0.5) / sc);
                        w_h[ni * K + ki] = qb;
                        w_ref[ni * K + ki] = qf.decodeFp8E4M3(qb) * sc;
                    }
                }
            }
        }
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_0620 + @as(u64, si) });
        defer case.deinit();
        if (nb_n * nb_k == 1) _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
        const op_x = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_h },
        });
        const op_w = try case.input("w_fp8", .uint8, &.{@intCast(N * K)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = w_h },
        });
        const op_s = try case.input("s_fp8", .float32, &.{@intCast(nb_n * nb_k)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = s_h },
        });
        const op_y = try case.output("y", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const p: nax_bf16.NaxBf16GemmParams = .{ .m_dim = sh.m, .n_dim = sh.n, .k_dim = sh.k };
        const geom = nax_bf16.narrowLaunchGeometry(nax_bf16.graph_narrow_fp8_b128_bf16.single.matmul.tile_config, sh.m, sh.n);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_fp8);
        try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_narrow_fp8_b128_bf16.single, "x_in"));
        try enc.setTensorReadOnly(op_w.tensor, fusionBufSlot(nax_bf16.graph_narrow_fp8_b128_bf16.single, "w_fp8"));
        try enc.setTensorReadOnly(op_s.tensor, fusionBufSlot(nax_bf16.graph_narrow_fp8_b128_bf16.single, "w_scales"));
        try enc.setTensor(op_y.tensor, fusionBufSlot(nax_bf16.graph_narrow_fp8_b128_bf16.single, "y_out"));
        try enc.setValue(nax_bf16.NaxBf16GemmParams, &p, fusionParamsSlot(nax_bf16.graph_narrow_fp8_b128_bf16.single));
        try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
        enc.end();
        _ = try cb.commitAndWait();
        const got = try op_y.logical(u16);
        for (0..M) |mi| {
            for (0..N) |ni| {
                var acc: f64 = 0.0;
                for (0..K) |ki| acc += @as(f64, @floatCast(qs.bf16ToF32(x_h[mi * K + ki]))) * @as(f64, @floatCast(w_ref[ni * K + ki]));
                try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(got[mi * N + ni]))) - acc) <= 0.015 * @abs(acc) + 0.08);
            }
        }
        try markChecked(op_y);
        try case.finish();
    }

    // Direct NT narrow K-tail check (K % 32 != 0, including K < 32).
    for ([_]Shape{
        .{ .m = 5, .n = 71, .k = 40 },
        .{ .m = 17, .n = 71, .k = 19 },
    }, 0..) |sh, si| {
        const M: usize = sh.m;
        const N: usize = sh.n;
        const K: usize = sh.k;
        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        const w_h = try a.alloc(u16, N * K);
        defer a.free(w_h);
        for (x_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
        for (w_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_0640 + @as(u64, si) });
        defer case.deinit();
        const op_x = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_h },
        });
        const op_w = try case.input("w", .bfloat16, &.{ @intCast(N), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = w_h },
        });
        const op_y = try case.output("y", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const p: nax_bf16.NaxBf16GemmParams = .{ .m_dim = sh.m, .n_dim = sh.n, .k_dim = sh.k };
        const geom = nax_bf16.narrowLaunchGeometry(nax_bf16.graph_narrow_nt_bf16.single.matmul.tile_config, sh.m, sh.n);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_nt);
        try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_narrow_nt_bf16.single, "x_in"));
        try enc.setTensorReadOnly(op_w.tensor, fusionBufSlot(nax_bf16.graph_narrow_nt_bf16.single, "w_in"));
        try enc.setTensor(op_y.tensor, fusionBufSlot(nax_bf16.graph_narrow_nt_bf16.single, "y_out"));
        try enc.setValue(nax_bf16.NaxBf16GemmParams, &p, fusionParamsSlot(nax_bf16.graph_narrow_nt_bf16.single));
        try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
        enc.end();
        _ = try cb.commitAndWait();
        const got = try op_y.logical(u16);
        for (0..M) |mi| {
            for (0..N) |ni| {
                var acc: f64 = 0.0;
                for (0..K) |ki| acc += @as(f64, @floatCast(qs.bf16ToF32(x_h[mi * K + ki]))) * @as(f64, @floatCast(qs.bf16ToF32(w_h[ni * K + ki])));
                try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(got[mi * N + ni]))) - acc) <= 0.015 * @abs(acc) + 0.08);
            }
        }
        try markChecked(op_y);
        try case.finish();
    }
}

test "nax_bf16: MoE grouped-GEMM and weighted scatter-add GPU parity across empty, partial, and multi-tile experts" {
    const nax_bf16 = @import("quickgroup_nax_bf16");
    const fusion_gen = @import("qs_fusion_generated");
    const qf = @import("quickformats");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_bf16 moe grouped-gemm parity")) return;

    const pso_moe_nt = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_moe_nt_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_moe_nt_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_moe_nt_bf16_metal_math_mode,
    });
    const pso_moe_nt_sc = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_moe_nt_scatter_f32_metal_fn,
        .msl_source = fusion_gen.nax_bf16_moe_nt_scatter_f32_metal_msl,
        .math_mode = fusion_gen.nax_bf16_moe_nt_scatter_f32_metal_math_mode,
    });
    const pso_moe_q4 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_moe_q4_g64_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_moe_q4_g64_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_moe_q4_g64_bf16_metal_math_mode,
    });
    const pso_moe_q4_sc = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_moe_q4_g64_scatter_f32_metal_fn,
        .msl_source = fusion_gen.nax_bf16_moe_q4_g64_scatter_f32_metal_msl,
        .math_mode = fusion_gen.nax_bf16_moe_q4_g64_scatter_f32_metal_math_mode,
    });
    const pso_moe_fp8 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_moe_fp8_b128_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_moe_fp8_b128_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_moe_fp8_b128_bf16_metal_math_mode,
    });
    const pso_moe_mx = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_moe_mxfp4_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_moe_mxfp4_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_moe_mxfp4_bf16_metal_math_mode,
    });
    const pso_moe_mx_sc = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_moe_mxfp4_scatter_f32_metal_fn,
        .msl_source = fusion_gen.nax_bf16_moe_mxfp4_scatter_f32_metal_msl,
        .math_mode = fusion_gen.nax_bf16_moe_mxfp4_scatter_f32_metal_math_mode,
    });
    inline for (.{ pso_moe_nt, pso_moe_nt_sc, pso_moe_q4, pso_moe_q4_sc, pso_moe_fp8, pso_moe_mx, pso_moe_mx_sc }) |pso| {
        try std.testing.expectEqual(@as(u32, 32), pso.simd_width);
        try std.testing.expect(pso.max_tg_threads >= 128);
    }

    // Exercise empty (0), single-row partial (1), exact BM=32 tile (32), middle empty (0),
    // multi-tile > BM=32 (45), and second-half partial (17) experts in one dispatch.
    const E: usize = 6;
    const expert_counts = [E]u32{ 0, 1, 32, 0, 45, 17 };
    const total_assign: usize = 95;
    const num_tokens: usize = 48;
    const N: usize = 135; // non-aligned across 128-boundary (nb_n = 2)
    const K: usize = 256; // nb_k = 2, ng64 = 4, k_blocks32 = 8
    const nb_n: usize = (N + 127) / 128;
    const nb_k: usize = (K + 127) / 128;
    const words_q4: usize = K / 8;
    const ng64: usize = K / 64;
    const k_blocks32: usize = K / 32;
    const max_m_tiles: u32 = 2; // ceil(45 / 32) == 2

    const a = std.testing.allocator;
    const tt = qs.op_contract.mintTestTicket();
    var rng = test_operands.Rng.init(0xBF16_0E0E_7777);

    const offsets_h = try a.alloc(u32, E + 1);
    defer a.free(offsets_h);
    const tok_idx_h = try a.alloc(u32, total_assign);
    defer a.free(tok_idx_h);
    const rw_h = try a.alloc(f32, total_assign);
    defer a.free(rw_h);
    const x_h = try a.alloc(u16, num_tokens * K);
    defer a.free(x_h);
    const w_bf_h = try a.alloc(u16, E * N * K);
    defer a.free(w_bf_h);
    const wq4_h = try a.alloc(u32, E * N * words_q4);
    defer a.free(wq4_h);
    const sq4_h = try a.alloc(u16, E * N * ng64);
    defer a.free(sq4_h);
    const bq4_h = try a.alloc(u16, E * N * ng64);
    defer a.free(bq4_h);
    const wfp8_h = try a.alloc(u8, E * N * K);
    defer a.free(wfp8_h);
    const sfp8_h = try a.alloc(f32, E * nb_n * nb_k);
    defer a.free(sfp8_h);
    const wmx_h = try a.alloc(u8, E * N * k_blocks32 * 17);
    defer a.free(wmx_h);
    const sc_zeros = try a.alloc(f32, num_tokens * N);
    defer a.free(sc_zeros);
    @memset(sc_zeros, 0.0);

    offsets_h[0] = 0;
    for (0..E) |e| offsets_h[e + 1] = offsets_h[e] + expert_counts[e];
    try std.testing.expectEqual(@as(u32, @intCast(total_assign)), offsets_h[E]);

    // Route tokens across experts so many tokens hit multiple experts (testing atomic scatter-add accumulation).
    for (0..total_assign) |row| {
        tok_idx_h[row] = @intCast((row * 7 + 3) % num_tokens);
        rw_h[row] = rngUniform(&rng, 0.15, 0.85);
    }
    for (x_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -0.9, 0.9));
    for (w_bf_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -0.85, 0.85));
    for (wq4_h) |*v| v.* = rngU32(&rng);
    for (sq4_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, 0.008, 0.12));
    for (bq4_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -0.3, 0.3));

    const w_ref_fp8 = try a.alloc(f32, E * N * K);
    defer a.free(w_ref_fp8);
    for (0..E) |e| {
        for (0..nb_n) |bn_i| {
            for (0..nb_k) |bk_i| {
                const blk_gain: f32 = 0.1 + 0.19 * @as(f32, @floatFromInt(e)) + 0.31 * @as(f32, @floatFromInt(bn_i)) + 0.43 * @as(f32, @floatFromInt(bk_i));
                const sc: f32 = blk_gain / 448.0;
                sfp8_h[(e * nb_n + bn_i) * nb_k + bk_i] = sc;
                const inv_sc: f32 = 1.0 / sc;
                for (bn_i * 128..@min((bn_i + 1) * 128, N)) |ni| {
                    for (bk_i * 128..@min((bk_i + 1) * 128, K)) |ki| {
                        const qb = qf.encodeFp8E4M3(rngUniform(&rng, -blk_gain, blk_gain) * inv_sc);
                        const idx = (e * N + ni) * K + ki;
                        wfp8_h[idx] = qb;
                        w_ref_fp8[idx] = qf.decodeFp8E4M3(qb) * sc;
                    }
                }
            }
        }
    }

    const w_src_mx = try a.alloc(f32, E * N * K);
    defer a.free(w_src_mx);
    for (w_src_mx) |*v| v.* = rngUniform(&rng, -0.95, 0.95);
    const w_ref_mx = try a.alloc(f32, E * N * K);
    defer a.free(w_ref_mx);
    for (0..E * N) |row_i| {
        const rb = wmx_h[row_i * k_blocks32 * 17 .. (row_i + 1) * k_blocks32 * 17];
        _ = try qf.quantizeRow(.mxfp4, w_src_mx[row_i * K .. (row_i + 1) * K], rb);
        try qf.dequantizeRow(.mxfp4, rb, w_ref_mx[row_i * K .. (row_i + 1) * K]);
    }

    var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_0700 });
    defer case.deinit();
    const op_off = try case.input("expert_offsets", .uint32, &.{@intCast(E + 1)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u32 = offsets_h },
    });
    const op_tok = try case.input("token_indices", .uint32, &.{@intCast(total_assign)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u32 = tok_idx_h },
    });
    const op_rw = try case.input("route_weights", .float32, &.{@intCast(total_assign)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = rw_h },
    });
    const op_x = try case.input("x", .bfloat16, &.{ @intCast(num_tokens), @intCast(K) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = x_h },
    });
    const op_w_bf = try case.input("w_bf", .bfloat16, &.{ @intCast(E * N), @intCast(K) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = w_bf_h },
    });
    const op_w_q4 = try case.input("w_q4", .uint32, &.{ @intCast(E * N), @intCast(words_q4) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u32 = wq4_h },
    });
    const op_s_q4 = try case.input("s_q4", .bfloat16, &.{ @intCast(E * N), @intCast(ng64) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = sq4_h },
    });
    const op_b_q4 = try case.input("b_q4", .bfloat16, &.{ @intCast(E * N), @intCast(ng64) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = bq4_h },
    });
    const op_w_fp8 = try case.input("w_fp8", .uint8, &.{@intCast(E * N * K)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u8 = wfp8_h },
    });
    const op_s_fp8 = try case.input("s_fp8", .float32, &.{@intCast(E * nb_n * nb_k)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = sfp8_h },
    });
    const op_w_mx = try case.input("w_mx", .uint8, &.{@intCast(E * N * k_blocks32 * 17)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u8 = wmx_h },
    });

    const op_y_nt1 = try case.output("y_nt1", .bfloat16, &.{ @intCast(total_assign), @intCast(N) }, .{ .layout = .packed_no_contract });
    const op_y_nt2 = try case.output("y_nt2", .bfloat16, &.{ @intCast(total_assign), @intCast(N) }, .{ .layout = .packed_no_contract });
    const op_y_nt_sc = try case.inout("y_nt_sc", .float32, &.{ @intCast(num_tokens), @intCast(N) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = sc_zeros },
    });
    const op_y_q4 = try case.output("y_q4", .bfloat16, &.{ @intCast(total_assign), @intCast(N) }, .{ .layout = .packed_no_contract });
    const op_y_q4_sc = try case.inout("y_q4_sc", .float32, &.{ @intCast(num_tokens), @intCast(N) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = sc_zeros },
    });
    const op_y_fp8 = try case.output("y_fp8", .bfloat16, &.{ @intCast(total_assign), @intCast(N) }, .{ .layout = .packed_no_contract });
    const op_y_mx = try case.output("y_mx", .bfloat16, &.{ @intCast(total_assign), @intCast(N) }, .{ .layout = .packed_no_contract });
    const op_y_mx_sc = try case.inout("y_mx_sc", .float32, &.{ @intCast(num_tokens), @intCast(N) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = sc_zeros },
    });

    const p: nax_bf16.NaxBf16MoeParams = .{
        .num_experts = @intCast(E),
        .total_assignments = @intCast(total_assign),
        .n_dim = @intCast(N),
        .k_dim = @intCast(K),
    };
    const geom = nax_bf16.moeLaunchGeometry(nax_bf16.graph_moe_nt_bf16.single.matmul.tile_config, @intCast(N), max_m_tiles, @intCast(E));

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    inline for (.{ op_y_nt1.tensor, op_y_nt2.tensor }) |dst| {
        try enc.bindPipeline(tt, pso_moe_nt);
        try enc.setTensorReadOnly(op_off.tensor, fusionBufSlot(nax_bf16.graph_moe_nt_bf16.single, "expert_offsets"));
        try enc.setTensorReadOnly(op_tok.tensor, fusionBufSlot(nax_bf16.graph_moe_nt_bf16.single, "token_indices"));
        try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_moe_nt_bf16.single, "x_in"));
        try enc.setTensorReadOnly(op_w_bf.tensor, fusionBufSlot(nax_bf16.graph_moe_nt_bf16.single, "w_in"));
        try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_moe_nt_bf16.single, "y_out"));
        try enc.setValue(nax_bf16.NaxBf16MoeParams, &p, fusionParamsSlot(nax_bf16.graph_moe_nt_bf16.single));
        try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
    }
    {
        try enc.bindPipeline(tt, pso_moe_nt_sc);
        try enc.setTensorReadOnly(op_off.tensor, fusionBufSlot(nax_bf16.graph_moe_nt_scatter_f32.single, "expert_offsets"));
        try enc.setTensorReadOnly(op_tok.tensor, fusionBufSlot(nax_bf16.graph_moe_nt_scatter_f32.single, "token_indices"));
        try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_moe_nt_scatter_f32.single, "x_in"));
        try enc.setTensorReadOnly(op_w_bf.tensor, fusionBufSlot(nax_bf16.graph_moe_nt_scatter_f32.single, "w_in"));
        try enc.setTensorReadOnly(op_tok.tensor, fusionBufSlot(nax_bf16.graph_moe_nt_scatter_f32.single, "scatter_indices"));
        try enc.setTensorReadOnly(op_rw.tensor, fusionBufSlot(nax_bf16.graph_moe_nt_scatter_f32.single, "route_weights"));
        try enc.setTensor(op_y_nt_sc.tensor, fusionBufSlot(nax_bf16.graph_moe_nt_scatter_f32.single, "y_out"));
        try enc.setValue(nax_bf16.NaxBf16MoeParams, &p, fusionParamsSlot(nax_bf16.graph_moe_nt_scatter_f32.single));
        try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
    }
    {
        try enc.bindPipeline(tt, pso_moe_q4);
        try enc.setTensorReadOnly(op_off.tensor, fusionBufSlot(nax_bf16.graph_moe_q4_g64_bf16.single, "expert_offsets"));
        try enc.setTensorReadOnly(op_tok.tensor, fusionBufSlot(nax_bf16.graph_moe_q4_g64_bf16.single, "token_indices"));
        try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_moe_q4_g64_bf16.single, "x_in"));
        try enc.setTensorReadOnly(op_w_q4.tensor, fusionBufSlot(nax_bf16.graph_moe_q4_g64_bf16.single, "w_q"));
        try enc.setTensorReadOnly(op_s_q4.tensor, fusionBufSlot(nax_bf16.graph_moe_q4_g64_bf16.single, "w_scales"));
        try enc.setTensorReadOnly(op_b_q4.tensor, fusionBufSlot(nax_bf16.graph_moe_q4_g64_bf16.single, "w_biases"));
        try enc.setTensor(op_y_q4.tensor, fusionBufSlot(nax_bf16.graph_moe_q4_g64_bf16.single, "y_out"));
        try enc.setValue(nax_bf16.NaxBf16MoeParams, &p, fusionParamsSlot(nax_bf16.graph_moe_q4_g64_bf16.single));
        try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
    }
    {
        try enc.bindPipeline(tt, pso_moe_q4_sc);
        try enc.setTensorReadOnly(op_off.tensor, fusionBufSlot(nax_bf16.graph_moe_q4_g64_scatter_f32.single, "expert_offsets"));
        try enc.setTensorReadOnly(op_tok.tensor, fusionBufSlot(nax_bf16.graph_moe_q4_g64_scatter_f32.single, "token_indices"));
        try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_moe_q4_g64_scatter_f32.single, "x_in"));
        try enc.setTensorReadOnly(op_w_q4.tensor, fusionBufSlot(nax_bf16.graph_moe_q4_g64_scatter_f32.single, "w_q"));
        try enc.setTensorReadOnly(op_s_q4.tensor, fusionBufSlot(nax_bf16.graph_moe_q4_g64_scatter_f32.single, "w_scales"));
        try enc.setTensorReadOnly(op_b_q4.tensor, fusionBufSlot(nax_bf16.graph_moe_q4_g64_scatter_f32.single, "w_biases"));
        try enc.setTensorReadOnly(op_tok.tensor, fusionBufSlot(nax_bf16.graph_moe_q4_g64_scatter_f32.single, "scatter_indices"));
        try enc.setTensorReadOnly(op_rw.tensor, fusionBufSlot(nax_bf16.graph_moe_q4_g64_scatter_f32.single, "route_weights"));
        try enc.setTensor(op_y_q4_sc.tensor, fusionBufSlot(nax_bf16.graph_moe_q4_g64_scatter_f32.single, "y_out"));
        try enc.setValue(nax_bf16.NaxBf16MoeParams, &p, fusionParamsSlot(nax_bf16.graph_moe_q4_g64_scatter_f32.single));
        try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
    }
    {
        try enc.bindPipeline(tt, pso_moe_fp8);
        try enc.setTensorReadOnly(op_off.tensor, fusionBufSlot(nax_bf16.graph_moe_fp8_b128_bf16.single, "expert_offsets"));
        try enc.setTensorReadOnly(op_tok.tensor, fusionBufSlot(nax_bf16.graph_moe_fp8_b128_bf16.single, "token_indices"));
        try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_moe_fp8_b128_bf16.single, "x_in"));
        try enc.setTensorReadOnly(op_w_fp8.tensor, fusionBufSlot(nax_bf16.graph_moe_fp8_b128_bf16.single, "w_fp8"));
        try enc.setTensorReadOnly(op_s_fp8.tensor, fusionBufSlot(nax_bf16.graph_moe_fp8_b128_bf16.single, "w_scales"));
        try enc.setTensor(op_y_fp8.tensor, fusionBufSlot(nax_bf16.graph_moe_fp8_b128_bf16.single, "y_out"));
        try enc.setValue(nax_bf16.NaxBf16MoeParams, &p, fusionParamsSlot(nax_bf16.graph_moe_fp8_b128_bf16.single));
        try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
    }
    {
        try enc.bindPipeline(tt, pso_moe_mx);
        try enc.setTensorReadOnly(op_off.tensor, fusionBufSlot(nax_bf16.graph_moe_mxfp4_bf16.single, "expert_offsets"));
        try enc.setTensorReadOnly(op_tok.tensor, fusionBufSlot(nax_bf16.graph_moe_mxfp4_bf16.single, "token_indices"));
        try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_moe_mxfp4_bf16.single, "x_in"));
        try enc.setTensorReadOnly(op_w_mx.tensor, fusionBufSlot(nax_bf16.graph_moe_mxfp4_bf16.single, "w_blocks"));
        try enc.setTensor(op_y_mx.tensor, fusionBufSlot(nax_bf16.graph_moe_mxfp4_bf16.single, "y_out"));
        try enc.setValue(nax_bf16.NaxBf16MoeParams, &p, fusionParamsSlot(nax_bf16.graph_moe_mxfp4_bf16.single));
        try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
    }
    {
        try enc.bindPipeline(tt, pso_moe_mx_sc);
        try enc.setTensorReadOnly(op_off.tensor, fusionBufSlot(nax_bf16.graph_moe_mxfp4_scatter_f32.single, "expert_offsets"));
        try enc.setTensorReadOnly(op_tok.tensor, fusionBufSlot(nax_bf16.graph_moe_mxfp4_scatter_f32.single, "token_indices"));
        try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_moe_mxfp4_scatter_f32.single, "x_in"));
        try enc.setTensorReadOnly(op_w_mx.tensor, fusionBufSlot(nax_bf16.graph_moe_mxfp4_scatter_f32.single, "w_blocks"));
        try enc.setTensorReadOnly(op_tok.tensor, fusionBufSlot(nax_bf16.graph_moe_mxfp4_scatter_f32.single, "scatter_indices"));
        try enc.setTensorReadOnly(op_rw.tensor, fusionBufSlot(nax_bf16.graph_moe_mxfp4_scatter_f32.single, "route_weights"));
        try enc.setTensor(op_y_mx_sc.tensor, fusionBufSlot(nax_bf16.graph_moe_mxfp4_scatter_f32.single, "y_out"));
        try enc.setValue(nax_bf16.NaxBf16MoeParams, &p, fusionParamsSlot(nax_bf16.graph_moe_mxfp4_scatter_f32.single));
        try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
    }
    enc.end();
    _ = try cb.commitAndWait();

    const got_nt1 = try op_y_nt1.logical(u16);
    const got_nt2 = try op_y_nt2.logical(u16);
    const got_nt_sc = try op_y_nt_sc.logical(f32);
    const got_q4 = try op_y_q4.logical(u16);
    const got_q4_sc = try op_y_q4_sc.logical(f32);
    const got_fp8 = try op_y_fp8.logical(u16);
    const got_mx = try op_y_mx.logical(u16);
    const got_mx_sc = try op_y_mx_sc.logical(f32);

    // Grouped BF16 MoE output is strictly deterministic across repeated runs.
    try std.testing.expectEqualSlices(u16, got_nt1, got_nt2);

    const ref_nt_sc = try a.alloc(f64, num_tokens * N);
    defer a.free(ref_nt_sc);
    const ref_q4_sc = try a.alloc(f64, num_tokens * N);
    defer a.free(ref_q4_sc);
    const ref_mx_sc = try a.alloc(f64, num_tokens * N);
    defer a.free(ref_mx_sc);
    @memset(ref_nt_sc, 0.0);
    @memset(ref_q4_sc, 0.0);
    @memset(ref_mx_sc, 0.0);

    for (0..E) |e| {
        const rs: usize = offsets_h[e];
        const re: usize = offsets_h[e + 1];
        for (rs..re) |srow| {
            const tok: usize = tok_idx_h[srow];
            const rw: f64 = @floatCast(rw_h[srow]);
            for (0..N) |ni| {
                const en_row = e * N + ni;
                var acc_bf: f64 = 0.0;
                var acc_q4: f64 = 0.0;
                var acc_fp8: f64 = 0.0;
                var acc_mx: f64 = 0.0;
                for (0..K) |ki| {
                    const xv: f64 = @floatCast(qs.bf16ToF32(x_h[tok * K + ki]));
                    acc_bf += xv * @as(f64, @floatCast(qs.bf16ToF32(w_bf_h[en_row * K + ki])));
                    const wword = wq4_h[en_row * words_q4 + (ki >> 3)];
                    const nib: f64 = @floatFromInt((wword >> @intCast((ki & 7) * 4)) & 0xF);
                    const g_idx = en_row * ng64 + (ki >> 6);
                    const wq4_f: f64 = @floatCast(qs.bf16ToF32(qs.f32ToBf16(
                        @as(f32, @floatCast(nib)) * qs.bf16ToF32(sq4_h[g_idx]) + qs.bf16ToF32(bq4_h[g_idx]),
                    )));
                    acc_q4 += xv * wq4_f;
                    acc_fp8 += xv * @as(f64, @floatCast(w_ref_fp8[en_row * K + ki]));
                    acc_mx += xv * @as(f64, @floatCast(w_ref_mx[en_row * K + ki]));
                }
                try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(got_nt1[srow * N + ni]))) - acc_bf) <= 0.015 * @abs(acc_bf) + 0.08);
                try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(got_q4[srow * N + ni]))) - acc_q4) <= 0.015 * @abs(acc_q4) + 0.08);
                try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(got_fp8[srow * N + ni]))) - acc_fp8) <= 0.015 * @abs(acc_fp8) + 0.08);
                try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(got_mx[srow * N + ni]))) - acc_mx) <= 0.015 * @abs(acc_mx) + 0.08);

                ref_nt_sc[tok * N + ni] += acc_bf * rw;
                ref_q4_sc[tok * N + ni] += acc_q4 * rw;
                ref_mx_sc[tok * N + ni] += acc_mx * rw;
            }
        }
    }

    for (0..num_tokens * N) |i| {
        try std.testing.expect(@abs(@as(f64, @floatCast(got_nt_sc[i])) - ref_nt_sc[i]) <= 0.015 * @abs(ref_nt_sc[i]) + 0.08);
        try std.testing.expect(@abs(@as(f64, @floatCast(got_q4_sc[i])) - ref_q4_sc[i]) <= 0.015 * @abs(ref_q4_sc[i]) + 0.08);
        try std.testing.expect(@abs(@as(f64, @floatCast(got_mx_sc[i])) - ref_mx_sc[i]) <= 0.015 * @abs(ref_mx_sc[i]) + 0.08);
    }

    // Empty-assignment early-return safety (total_assignments = 0 must leave output untouched).
    {
        const sentinel: u16 = qs.f32ToBf16(-23.5);
        @memset(liveSlice(op_y_nt1, u16), sentinel);
        const empty_p: nax_bf16.NaxBf16MoeParams = .{
            .num_experts = @intCast(E),
            .total_assignments = 0,
            .n_dim = @intCast(N),
            .k_dim = @intCast(K),
        };
        var cb_e = try ctx.beginCommandBuffer(true);
        var enc_e = try cb_e.beginCompute();
        try enc_e.bindPipeline(tt, pso_moe_nt);
        try enc_e.setTensorReadOnly(op_off.tensor, fusionBufSlot(nax_bf16.graph_moe_nt_bf16.single, "expert_offsets"));
        try enc_e.setTensorReadOnly(op_tok.tensor, fusionBufSlot(nax_bf16.graph_moe_nt_bf16.single, "token_indices"));
        try enc_e.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_moe_nt_bf16.single, "x_in"));
        try enc_e.setTensorReadOnly(op_w_bf.tensor, fusionBufSlot(nax_bf16.graph_moe_nt_bf16.single, "w_in"));
        try enc_e.setTensor(op_y_nt1.tensor, fusionBufSlot(nax_bf16.graph_moe_nt_bf16.single, "y_out"));
        try enc_e.setValue(nax_bf16.NaxBf16MoeParams, &empty_p, fusionParamsSlot(nax_bf16.graph_moe_nt_bf16.single));
        try enc_e.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 128, 1, 1 });
        enc_e.end();
        _ = try cb_e.commitAndWait();
        const got_empty = try op_y_nt1.logical(u16);
        for (got_empty) |v| try std.testing.expectEqual(sentinel, v);
    }
    try markChecked(op_y_nt1);
    try markChecked(op_y_nt2);
    try markChecked(op_y_nt_sc);
    try markChecked(op_y_q4);
    try markChecked(op_y_q4_sc);
    try markChecked(op_y_fp8);
    try markChecked(op_y_mx);
    try markChecked(op_y_mx_sc);
    try case.finish();
    std.debug.print(
        "[nax_bf16_moe] all 7 MoE graphs passed E={d} counts={any} total={d} N={d} K={d}\n",
        .{ E, expert_counts, total_assign, N, K },
    );
}

test "nax_bf16: typed runtime dispatch and live Metal PSO occupancy-floor gate across all 31 graphs" {
    const nax_bf16 = @import("quickgroup_nax_bf16");
    const fusion_gen = @import("qs_fusion_generated");
    const qf = @import("quickformats");
    const disp = nax_bf16.dispatch;

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_bf16 typed runtime dispatch")) return;

    // 1. Live PSO occupancy-floor gate across all 31 supported compositions.
    try std.testing.expectEqual(@as(usize, 31), disp.SUPPORTED_COMPOSITIONS.len);
    for (disp.SUPPORTED_COMPOSITIONS) |sel| {
        const compiled = disp.compileAndValidatePipeline(ctx.dev, &ctx.pipelines, sel) catch |err| {
            std.debug.print("[quicksilver] nax_bf16 dispatch compile/occupancy error ({s}): {s}\n", .{ sel.kernel_symbol, qs.lastError() });
            return err;
        };
        const static_tg_bytes = compiled.metrics.static_tg_memory_bytes orelse return error.StaticTgMemoryUnknown;
        std.debug.print(
            "[nax_bf16_dispatch] pso={s} max_tg={d} simd={d} static_tg_bytes={d}\n",
            .{
                sel.kernel_symbol,
                compiled.metrics.max_total_threads_per_threadgroup,
                compiled.metrics.thread_execution_width,
                static_tg_bytes,
            },
        );
        try std.testing.expectEqual(@as(u32, 32), compiled.metrics.thread_execution_width);
        try std.testing.expect(compiled.metrics.max_total_threads_per_threadgroup >= 128);
        try std.testing.expect(static_tg_bytes <= disp.MAX_STATIC_TG_SRAM_BYTES);
        switch (sel.core_kind) {
            .matmul_bm64 => {
                const want: u32 = if (sel.uses_tgp_staging) 10240 else 0;
                try std.testing.expectEqual(want, static_tg_bytes);
            },
            .narrow_bm16 => {
                const want: u32 = if (sel.uses_tgp_staging) 10240 else 4096;
                try std.testing.expectEqual(want, static_tg_bytes);
            },
            .moe_bm32 => {
                const want: u32 = if (sel.uses_tgp_staging) 15360 else 5120;
                try std.testing.expectEqual(want, static_tg_bytes);
            },
        }
    }

    const a = std.testing.allocator;
    const Shape = struct { m: u32, n: u32, k: u32 };
    var rng = test_operands.Rng.init(0xD15A_006B_9A21);

    // 2. Standard BM=64: Dense BF16 NT + Bias epilogue via unified runtime dispatch API.
    for ([_]Shape{
        .{ .m = 64, .n = 128, .k = 128 },
        .{ .m = 37, .n = 71, .k = 96 },
        .{ .m = 1, .n = 64, .k = 64 },
    }, 0..) |sh, si| {
        const M: usize = sh.m;
        const N: usize = sh.n;
        const K: usize = sh.k;

        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        const w_h = try a.alloc(u16, N * K);
        defer a.free(w_h);
        const b_h = try a.alloc(u16, N);
        defer a.free(b_h);
        for (x_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
        for (w_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
        for (b_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -0.5, 0.5));

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_0800 + @as(u64, si) });
        defer case.deinit();
        if (M == 1) _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
        const op_x = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_h },
        });
        const op_w = try case.input("w", .bfloat16, &.{ @intCast(N), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = w_h },
        });
        const op_b = try case.input("b", .bfloat16, &.{@intCast(N)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = b_h },
        });
        const op_y1 = try case.output("y1", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y2 = try case.output("y2", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const r1 = try disp.encode(ctx.dev, &ctx.pipelines, &enc, .matmul_bm64, op_x.tensor, .{ .dense_bf16_nt = .{ .weight = op_w.tensor } }, .{ .bias_add = .{ .bias = op_b.tensor } }, op_y1.tensor);
        const r2 = try disp.encode(ctx.dev, &ctx.pipelines, &enc, .matmul_bm64, op_x.tensor, .{ .dense_bf16_nt = .{ .weight = op_w.tensor } }, .{ .bias_add = .{ .bias = op_b.tensor } }, op_y2.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual([3]u32{ 32, 4, 1 }, r1.plan.tg);
        try std.testing.expectEqual([3]u32{ (sh.n + 63) / 64, (sh.m + 63) / 64, 1 }, r1.plan.grid);
        try std.testing.expectEqual(r1.metrics, r2.metrics);

        const got1 = try op_y1.logical(u16);
        const got2 = try op_y2.logical(u16);
        for (0..M) |m_idx| {
            for (0..N) |n_idx| {
                const idx = m_idx * N + n_idx;
                try std.testing.expectEqual(got1[idx], got2[idx]);
                var ref64: f64 = @floatCast(qs.bf16ToF32(b_h[n_idx]));
                for (0..K) |k_idx| {
                    ref64 += @as(f64, @floatCast(qs.bf16ToF32(x_h[m_idx * K + k_idx]))) *
                        @as(f64, @floatCast(qs.bf16ToF32(w_h[n_idx * K + k_idx])));
                }
                const err = @abs(@as(f64, @floatCast(qs.bf16ToF32(got1[idx]))) - ref64);
                try std.testing.expect(err <= 0.012 * @abs(ref64) + 1.5e-3);
            }
        }
        try markChecked(op_y1);
        try markChecked(op_y2);
        try case.finish();
    }

    // 3. Standard BM=64: MLX Q4_G64 + Residual (0-ULP bit-exact vs direct dispatch) + FP8-B128 + Q4_0 + MXFP4.
    {
        const pso_ref = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_q4_g64_residual_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_q4_g64_residual_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_q4_g64_residual_bf16_metal_math_mode,
        });
        const tt = qs.op_contract.mintTestTicket();
        const M: usize = 37;
        const N: usize = 135;
        const K: usize = 192;
        const words_per_row: usize = K / 8;
        const ng64: usize = K / 64;
        const k_blocks: usize = K / 32;
        const nb_n: usize = (N + 127) / 128;
        const nb_k: usize = (K + 127) / 128;

        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        const wq_h = try a.alloc(u32, N * words_per_row);
        defer a.free(wq_h);
        const ws_h = try a.alloc(u16, N * ng64);
        defer a.free(ws_h);
        const wb_h = try a.alloc(u16, N * ng64);
        defer a.free(wb_h);
        const res_h = try a.alloc(u16, M * N);
        defer a.free(res_h);
        const wfp8_h = try a.alloc(u8, N * K);
        defer a.free(wfp8_h);
        const sfp8_h = try a.alloc(f32, nb_n * nb_k);
        defer a.free(sfp8_h);
        const wq40_h = try a.alloc(u8, N * k_blocks * 18);
        defer a.free(wq40_h);
        const wmx_h = try a.alloc(u8, N * k_blocks * 17);
        defer a.free(wmx_h);

        for (x_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
        for (wq_h) |*w| w.* = rngU32(&rng);
        for (ws_h) |*s| s.* = qs.f32ToBf16(rngUniform(&rng, 0.004, 0.16));
        for (wb_h) |*b| b.* = qs.f32ToBf16(rngUniform(&rng, -0.45, 0.45));
        for (res_h) |*r| r.* = qs.f32ToBf16(rngUniform(&rng, -2.0, 2.0));

        const w_ref_fp8 = try a.alloc(f32, N * K);
        defer a.free(w_ref_fp8);
        for (0..nb_n) |bn_i| {
            for (0..nb_k) |bk_i| {
                const sc: f32 = (0.2 + 0.3 * @as(f32, @floatFromInt(bn_i)) + 0.4 * @as(f32, @floatFromInt(bk_i))) / 448.0;
                sfp8_h[bn_i * nb_k + bk_i] = sc;
                for (bn_i * 128..@min((bn_i + 1) * 128, N)) |ni| {
                    for (bk_i * 128..@min((bk_i + 1) * 128, K)) |ki| {
                        const qb = qf.encodeFp8E4M3(rngUniform(&rng, -0.5, 0.5) / sc);
                        wfp8_h[ni * K + ki] = qb;
                        w_ref_fp8[ni * K + ki] = qf.decodeFp8E4M3(qb) * sc;
                    }
                }
            }
        }

        const w_src = try a.alloc(f32, N * K);
        defer a.free(w_src);
        for (w_src) |*w| w.* = rngUniform(&rng, -1.25, 1.25);
        const w_ref_q40 = try a.alloc(f32, N * K);
        defer a.free(w_ref_q40);
        const w_ref_mx = try a.alloc(f32, N * K);
        defer a.free(w_ref_mx);
        for (0..N) |ni| {
            const q40_row = wq40_h[ni * k_blocks * 18 .. (ni + 1) * k_blocks * 18];
            _ = try qf.quantizeRow(.gguf_q4_0, w_src[ni * K .. (ni + 1) * K], q40_row);
            try qf.dequantizeRow(.gguf_q4_0, q40_row, w_ref_q40[ni * K .. (ni + 1) * K]);
            const mx_row = wmx_h[ni * k_blocks * 17 .. (ni + 1) * k_blocks * 17];
            _ = try qf.quantizeRow(.mxfp4, w_src[ni * K .. (ni + 1) * K], mx_row);
            try qf.dequantizeRow(.mxfp4, mx_row, w_ref_mx[ni * K .. (ni + 1) * K]);
        }

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_0810 });
        defer case.deinit();
        const op_x = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_h },
        });
        const op_w_q = try case.input("w_q", .uint32, &.{ @intCast(N), @intCast(words_per_row) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = wq_h },
        });
        const op_w_s = try case.input("w_s", .bfloat16, &.{ @intCast(N), @intCast(ng64) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = ws_h },
        });
        const op_w_b = try case.input("w_b", .bfloat16, &.{ @intCast(N), @intCast(ng64) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = wb_h },
        });
        const op_res = try case.input("res", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = res_h },
        });
        const op_w_fp8 = try case.input("w_fp8", .uint8, &.{ @intCast(N), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = wfp8_h },
        });
        const op_s_fp8 = try case.input("s_fp8", .float32, &.{ @intCast(nb_n), @intCast(nb_k) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = sfp8_h },
        });
        const op_w_q40 = try case.input("w_q40", .uint8, &.{ @intCast(N), @intCast(k_blocks * 18) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = wq40_h },
        });
        const op_w_mx = try case.input("w_mx", .uint8, &.{@intCast(N * k_blocks * 17)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = wmx_h },
        });
        const op_y_disp = try case.output("y_disp", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_ref = try case.output("y_ref", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_fp8 = try case.output("y_fp8", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_q40 = try case.output("y_q40", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_mx = try case.output("y_mx", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        const ref_params: nax_bf16.NaxBf16GemmParams = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const ref_geom = nax_bf16.launchGeometry(nax_bf16.graph_gemm_q4_g64_residual_bf16.single.matmul.tile_config, @intCast(M), @intCast(N));

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const r_q4 = try disp.encode(ctx.dev, &ctx.pipelines, &enc, .matmul_bm64, op_x.tensor, .{ .mlx_q4_g64 = .{ .qweight = op_w_q.tensor, .scales = op_w_s.tensor, .biases = op_w_b.tensor } }, .{ .residual_add = .{ .residual = op_res.tensor } }, op_y_disp.tensor);
        try enc.bindPipeline(tt, pso_ref);
        try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "x_in"));
        try enc.setTensorReadOnly(op_w_q.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "w_q"));
        try enc.setTensorReadOnly(op_w_s.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "w_scales"));
        try enc.setTensorReadOnly(op_w_b.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "w_biases"));
        try enc.setTensorReadOnly(op_res.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "residual"));
        try enc.setTensor(op_y_ref.tensor, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "y_out"));
        try enc.setValue(nax_bf16.NaxBf16GemmParams, &ref_params, fusionParamsSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single));
        try enc.launchThreadgroups(tt, .{ ref_geom.grid_x, ref_geom.grid_y, ref_geom.grid_z }, .{ ref_geom.tg_x, ref_geom.tg_y, ref_geom.tg_z });

        const r_fp8 = try disp.encode(ctx.dev, &ctx.pipelines, &enc, .matmul_bm64, op_x.tensor, .{ .fp8_block128 = .{ .qweight = op_w_fp8.tensor, .scales = op_s_fp8.tensor } }, .none, op_y_fp8.tensor);
        const r_q40 = try disp.encode(ctx.dev, &ctx.pipelines, &enc, .matmul_bm64, op_x.tensor, .{ .gguf_q4_0 = .{ .blocks = op_w_q40.tensor } }, .none, op_y_q40.tensor);
        const r_mx = try disp.encode(ctx.dev, &ctx.pipelines, &enc, .matmul_bm64, op_x.tensor, .{ .mxfp4 = .{ .blocks = op_w_mx.tensor } }, .none, op_y_mx.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        inline for (.{ r_q4, r_fp8, r_q40, r_mx }) |r| {
            try std.testing.expectEqual(@as(?u32, 10240), r.metrics.static_tg_memory_bytes);
            try std.testing.expect(r.metrics.max_total_threads_per_threadgroup >= 128);
        }
        const got_ref = try op_y_ref.logical(u16);
        const got_disp = try op_y_disp.logical(u16);
        const got_fp8 = try op_y_fp8.logical(u16);
        const got_q40 = try op_y_q40.logical(u16);
        const got_mx = try op_y_mx.logical(u16);
        try std.testing.expectEqualSlices(u16, got_ref, got_disp);

        inline for (.{
            .{ got_fp8, w_ref_fp8 },
            .{ got_q40, w_ref_q40 },
            .{ got_mx, w_ref_mx },
        }) |arm| {
            for (0..M) |mi| {
                for (0..N) |ni| {
                    var ref_bf16w: f64 = 0.0;
                    for (0..K) |ki| {
                        ref_bf16w += @as(f64, @floatCast(qs.bf16ToF32(x_h[mi * K + ki]))) *
                            @as(f64, @floatCast(qs.bf16ToF32(qs.f32ToBf16(arm[1][ni * K + ki]))));
                    }
                    const got_f: f64 = @floatCast(qs.bf16ToF32(arm[0][mi * N + ni]));
                    try std.testing.expect(@abs(got_f - ref_bf16w) <= 0.012 * @abs(ref_bf16w) + 1.5e-3);
                }
            }
        }
        try markChecked(op_y_disp);
        try markChecked(op_y_ref);
        try markChecked(op_y_fp8);
        try markChecked(op_y_q40);
        try markChecked(op_y_mx);
        try case.finish();
    }

    // 4. Narrow BM=16 Split-K=2 decode via unified runtime dispatch API (M=5, N=135, K=192).
    {
        const M: usize = 5;
        const N: usize = 135;
        const K: usize = 192;
        const words_q4: usize = K / 8;
        const ng64: usize = K / 64;
        const nb_n: usize = (N + 127) / 128;
        const nb_k: usize = (K + 127) / 128;

        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        const wq4_h = try a.alloc(u32, N * words_q4);
        defer a.free(wq4_h);
        const sq4_h = try a.alloc(u16, N * ng64);
        defer a.free(sq4_h);
        const bq4_h = try a.alloc(u16, N * ng64);
        defer a.free(bq4_h);
        const wfp8_h = try a.alloc(u8, N * K);
        defer a.free(wfp8_h);
        const sfp8_h = try a.alloc(f32, nb_n * nb_k);
        defer a.free(sfp8_h);
        for (x_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
        for (wq4_h) |*v| v.* = rngU32(&rng);
        for (sq4_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, 0.008, 0.14));
        for (bq4_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -0.35, 0.35));

        const w_ref_fp8 = try a.alloc(f32, N * K);
        defer a.free(w_ref_fp8);
        for (0..nb_n) |bn_i| {
            for (0..nb_k) |bk_i| {
                const sc: f32 = (0.18 + 0.37 * @as(f32, @floatFromInt(bn_i)) + 0.49 * @as(f32, @floatFromInt(bk_i))) / 448.0;
                sfp8_h[bn_i * nb_k + bk_i] = sc;
                for (bn_i * 128..@min((bn_i + 1) * 128, N)) |ni| {
                    for (bk_i * 128..@min((bk_i + 1) * 128, K)) |ki| {
                        const qb = qf.encodeFp8E4M3(rngUniform(&rng, -0.5, 0.5) / sc);
                        wfp8_h[ni * K + ki] = qb;
                        w_ref_fp8[ni * K + ki] = qf.decodeFp8E4M3(qb) * sc;
                    }
                }
            }
        }

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_0820 });
        defer case.deinit();
        const op_x = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_h },
        });
        const op_w_q4 = try case.input("w_q4", .uint32, &.{ @intCast(N), @intCast(words_q4) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = wq4_h },
        });
        const op_s_q4 = try case.input("s_q4", .bfloat16, &.{ @intCast(N), @intCast(ng64) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = sq4_h },
        });
        const op_b_q4 = try case.input("b_q4", .bfloat16, &.{ @intCast(N), @intCast(ng64) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = bq4_h },
        });
        const op_w_fp8 = try case.input("w_fp8", .uint8, &.{ @intCast(N), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = wfp8_h },
        });
        const op_s_fp8 = try case.input("s_fp8", .float32, &.{ @intCast(nb_n), @intCast(nb_k) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = sfp8_h },
        });
        const op_y_silu1 = try case.output("y_silu1", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_silu2 = try case.output("y_silu2", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_fp8 = try case.output("y_fp8", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const rn1 = try disp.encode(ctx.dev, &ctx.pipelines, &enc, .narrow_bm16, op_x.tensor, .{ .mlx_q4_g64 = .{ .qweight = op_w_q4.tensor, .scales = op_s_q4.tensor, .biases = op_b_q4.tensor } }, .silu, op_y_silu1.tensor);
        const rn2 = try disp.encode(ctx.dev, &ctx.pipelines, &enc, .narrow_bm16, op_x.tensor, .{ .mlx_q4_g64 = .{ .qweight = op_w_q4.tensor, .scales = op_s_q4.tensor, .biases = op_b_q4.tensor } }, .silu, op_y_silu2.tensor);
        const rn_fp8 = try disp.encode(ctx.dev, &ctx.pipelines, &enc, .narrow_bm16, op_x.tensor, .{ .fp8_block128 = .{ .qweight = op_w_fp8.tensor, .scales = op_s_fp8.tensor } }, .none, op_y_fp8.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual([3]u32{ 3, 1, 1 }, rn1.plan.grid);
        try std.testing.expectEqual(rn1.metrics, rn2.metrics);
        try std.testing.expectEqual(@as(?u32, 10240), rn_fp8.metrics.static_tg_memory_bytes);
        const got_silu = try op_y_silu1.logical(u16);
        const got_silu2 = try op_y_silu2.logical(u16);
        const got_fp8 = try op_y_fp8.logical(u16);
        try std.testing.expectEqualSlices(u16, got_silu, got_silu2);

        for (0..M) |mi| {
            for (0..N) |ni| {
                var acc_q4: f64 = 0.0;
                var acc_fp8: f64 = 0.0;
                for (0..K) |ki| {
                    const xv: f64 = @floatCast(qs.bf16ToF32(x_h[mi * K + ki]));
                    const wword = wq4_h[ni * words_q4 + (ki >> 3)];
                    const nib: f64 = @floatFromInt((wword >> @intCast((ki & 7) * 4)) & 0xF);
                    const g_idx = ni * ng64 + (ki >> 6);
                    const wq4_f: f64 = @floatCast(qs.bf16ToF32(qs.f32ToBf16(
                        @as(f32, @floatCast(nib)) * qs.bf16ToF32(sq4_h[g_idx]) + qs.bf16ToF32(bq4_h[g_idx]),
                    )));
                    acc_q4 += xv * wq4_f;
                    acc_fp8 += xv * @as(f64, @floatCast(w_ref_fp8[ni * K + ki]));
                }
                const ref_silu = acc_q4 / (1.0 + @exp(-acc_q4));
                try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(got_silu[mi * N + ni]))) - ref_silu) <= 0.015 * @abs(ref_silu) + 0.08);
                try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(got_fp8[mi * N + ni]))) - acc_fp8) <= 0.015 * @abs(acc_fp8) + 0.08);
            }
        }
        try markChecked(op_y_silu1);
        try markChecked(op_y_silu2);
        try markChecked(op_y_fp8);
        try case.finish();
    }

    // 5. MoE BM=32 grouped-GEMM and weighted scatter-add via unified `disp.encodeMoe`.
    //    Includes both multi-expert skew (`{ 0, 1, 35, 12 }`, total=48) and single-expert
    //    skew (`{ 0, 0, 35, 0 }`, total=35) pre-filled with a sentinel so any dropped tail
    //    row (> 32) would fail immediately; `grid_y = ceil(total_assignments / 32) == 2` is
    //    derived automatically from `total_assignments`.
    inline for (.{
        .{ [4]u32{ 0, 1, 35, 12 }, @as(usize, 48), @as(u64, 0) },
        .{ [4]u32{ 0, 0, 35, 0 }, @as(usize, 35), @as(u64, 1) },
    }) |moe_case| {
        const E: usize = 4;
        const expert_counts = moe_case[0];
        const total_assign: usize = moe_case[1];
        const num_tokens: usize = 24;
        const N: usize = 135;
        const K: usize = 128;
        const k_blocks: usize = K / 32;

        const off_h = try a.alloc(u32, E + 1);
        defer a.free(off_h);
        const tok_h = try a.alloc(u32, total_assign);
        defer a.free(tok_h);
        const rw_h = try a.alloc(f32, total_assign);
        defer a.free(rw_h);
        const x_h = try a.alloc(u16, num_tokens * K);
        defer a.free(x_h);
        const wmx_h = try a.alloc(u8, E * N * k_blocks * 17);
        defer a.free(wmx_h);
        // Pre-fill grouped output with non-zero sentinel to catch any skipped tail rows.
        const grp_sentinel = try a.alloc(u16, total_assign * N);
        defer a.free(grp_sentinel);
        @memset(grp_sentinel, qs.f32ToBf16(-77.5));
        const sc_zeros = try a.alloc(f32, num_tokens * N);
        defer a.free(sc_zeros);
        @memset(sc_zeros, 0.0);

        off_h[0] = 0;
        for (0..E) |e| off_h[e + 1] = off_h[e] + expert_counts[e];
        for (0..total_assign) |r| {
            tok_h[r] = @intCast((r * 5 + 1) % num_tokens);
            rw_h[r] = rngUniform(&rng, 0.2, 0.8);
        }
        for (x_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -0.9, 0.9));

        const w_src = try a.alloc(f32, E * N * K);
        defer a.free(w_src);
        for (w_src) |*v| v.* = rngUniform(&rng, -0.95, 0.95);
        const w_ref_mx = try a.alloc(f32, E * N * K);
        defer a.free(w_ref_mx);
        for (0..E * N) |row_i| {
            const rb = wmx_h[row_i * k_blocks * 17 .. (row_i + 1) * k_blocks * 17];
            _ = try qf.quantizeRow(.mxfp4, w_src[row_i * K .. (row_i + 1) * K], rb);
            try qf.dequantizeRow(.mxfp4, rb, w_ref_mx[row_i * K .. (row_i + 1) * K]);
        }

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_0830 + moe_case[2] });
        defer case.deinit();
        const op_off = try case.input("expert_offsets", .uint32, &.{@intCast(E + 1)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = off_h },
        });
        const op_tok = try case.input("token_indices", .uint32, &.{@intCast(total_assign)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = tok_h },
        });
        const op_rw = try case.input("route_weights", .float32, &.{@intCast(total_assign)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = rw_h },
        });
        const op_x = try case.input("x", .bfloat16, &.{ @intCast(num_tokens), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_h },
        });
        const op_w_mx = try case.input("w_mx", .uint8, &.{ @intCast(E), @intCast(N), @intCast(k_blocks * 17) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = wmx_h },
        });
        const op_y_grp = try case.inout("y_grp", .bfloat16, &.{ @intCast(total_assign), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = grp_sentinel },
        });
        const op_y_sc = try case.inout("y_sc", .float32, &.{ @intCast(num_tokens), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = sc_zeros },
        });

        const routing: disp.MoeRoutingSpec = .{
            .expert_offsets = op_off.tensor,
            .token_indices = op_tok.tensor,
            .num_experts = @intCast(E),
            .total_assignments = @intCast(total_assign),
        };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const rm_grp = try disp.encodeMoe(ctx.dev, &ctx.pipelines, &enc, routing, op_x.tensor, .{ .mxfp4 = .{ .blocks = op_w_mx.tensor } }, .none, op_y_grp.tensor);
        const rm_sc = try disp.encodeMoe(ctx.dev, &ctx.pipelines, &enc, routing, op_x.tensor, .{ .mxfp4 = .{ .blocks = op_w_mx.tensor } }, .{ .moe_weighted_scatter_f32 = .{ .scatter_indices = op_tok.tensor, .route_weights = op_rw.tensor } }, op_y_sc.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual([3]u32{ 3, 2, 4 }, rm_grp.plan.grid);
        try std.testing.expectEqual([3]u32{ 3, 2, 4 }, rm_sc.plan.grid);
        try std.testing.expectEqual(@as(?u32, 15360), rm_grp.metrics.static_tg_memory_bytes);
        try std.testing.expectEqual(@as(?u32, 15360), rm_sc.metrics.static_tg_memory_bytes);

        const got_grp = try op_y_grp.logical(u16);
        const got_sc = try op_y_sc.logical(f32);
        const ref_sc = try a.alloc(f64, num_tokens * N);
        defer a.free(ref_sc);
        @memset(ref_sc, 0.0);

        for (0..E) |e| {
            for (off_h[e]..off_h[e + 1]) |srow| {
                const tok: usize = tok_h[srow];
                const rw: f64 = @floatCast(rw_h[srow]);
                for (0..N) |ni| {
                    var acc: f64 = 0.0;
                    for (0..K) |ki| {
                        acc += @as(f64, @floatCast(qs.bf16ToF32(x_h[tok * K + ki]))) *
                            @as(f64, @floatCast(w_ref_mx[(e * N + ni) * K + ki]));
                    }
                    try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(got_grp[srow * N + ni]))) - acc) <= 0.015 * @abs(acc) + 0.08);
                    ref_sc[tok * N + ni] += acc * rw;
                }
            }
        }
        for (0..num_tokens * N) |i| {
            try std.testing.expect(@abs(@as(f64, @floatCast(got_sc[i])) - ref_sc[i]) <= 0.015 * @abs(ref_sc[i]) + 0.08);
        }
        try markChecked(op_y_grp);
        try markChecked(op_y_sc);
        try case.finish();
    }

    // 6. Fail-closed runtime refusal checks on live encoder (dense, narrow, and MoE).
    {
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_0840 });
        defer case.deinit();
        const op_x = try case.input("x", .bfloat16, &.{ 16, 32 }, .{ .layout = .packed_no_contract });
        const op_x_bad_k = try case.input("x_bad_k", .bfloat16, &.{ 16, 16 }, .{ .layout = .packed_no_contract });
        const op_w = try case.input("w", .uint8, &.{64 * 18}, .{ .layout = .packed_no_contract });
        const op_b = try case.input("b", .bfloat16, &.{64}, .{ .layout = .packed_no_contract });
        const op_y = try case.output("y", .bfloat16, &.{ 16, 64 }, .{ .layout = .packed_no_contract });
        const op_off = try case.input("expert_offsets", .uint32, &.{2}, .{ .layout = .packed_no_contract });
        const op_tok = try case.input("token_indices", .uint32, &.{4}, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(
            error.UnsupportedComposition,
            disp.encode(ctx.dev, &ctx.pipelines, &enc, .matmul_bm64, op_x.tensor, .{ .gguf_q4_0 = .{ .blocks = op_w.tensor } }, .{ .bias_add = .{ .bias = op_b.tensor } }, op_y.tensor),
        );
        try std.testing.expectError(
            error.UnsupportedComposition,
            disp.encode(ctx.dev, &ctx.pipelines, &enc, .moe_bm32, op_x.tensor, .{ .gguf_q4_0 = .{ .blocks = op_w.tensor } }, .none, op_y.tensor),
        );
        try std.testing.expectError(
            error.InvalidShape,
            disp.encode(ctx.dev, &ctx.pipelines, &enc, .matmul_bm64, op_x_bad_k.tensor, .{ .gguf_q4_0 = .{ .blocks = op_w.tensor } }, .none, op_y.tensor),
        );
        try std.testing.expectError(
            error.UnsupportedComposition,
            disp.encodeMoe(ctx.dev, &ctx.pipelines, &enc, .{
                .expert_offsets = op_off.tensor,
                .token_indices = op_tok.tensor,
                .num_experts = 1,
                .total_assignments = 4,
            }, op_x.tensor, .{ .gguf_q4_0 = .{ .blocks = op_w.tensor } }, .none, op_y.tensor),
        );
        enc.end();
        cb.release();
        try markChecked(op_y);
        try case.finish();
    }
    std.debug.print("[nax_bf16_dispatch] all 31 PSOs occupancy-gated and dense/narrow/MoE runtime dispatch passed\n", .{});
}

fn splitMxfp4FromInterleaved(interleaved: []const u8, nibbles_out: []u8, scales_out: []u8) void {
    const num_blocks = scales_out.len;
    std.debug.assert(interleaved.len == num_blocks * 17);
    std.debug.assert(nibbles_out.len == num_blocks * 16);
    for (0..num_blocks) |b| {
        @memcpy(nibbles_out[b * 16 .. (b + 1) * 16], interleaved[b * 17 .. b * 17 + 16]);
        scales_out[b] = interleaved[b * 17 + 16];
    }
}

test "gpu: nax_bf16 zero-copy split mxfp4 (u8 & u32 nibbles) 0-ULP bit-exact parity vs interleaved across dense, narrow, and skewed MoE" {
    const nax_bf16 = @import("quickgroup_nax_bf16");
    const disp = nax_bf16.dispatch;

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_bf16 split MXFP4 0-ULP parity")) return;

    // 1. Live PSO occupancy-floor gate for all 4 new nax_bf16 split-MXFP4 PSOs.
    const split_ids = [_]disp.GraphId{
        .gemm_mxfp4_split_bf16,
        .narrow_mxfp4_split_bf16,
        .moe_mxfp4_split_bf16,
        .moe_mxfp4_split_scatter_f32,
    };
    for (split_ids) |gid| {
        const sel = disp.SUPPORTED_COMPOSITIONS[@backingInt(gid)];
        const compiled = try disp.compileAndValidatePipeline(ctx.dev, &ctx.pipelines, sel);
        const static_tg_bytes = compiled.metrics.static_tg_memory_bytes orelse return error.StaticTgMemoryUnknown;
        try std.testing.expectEqual(@as(u32, 32), compiled.metrics.thread_execution_width);
        try std.testing.expect(compiled.metrics.max_total_threads_per_threadgroup >= 128);
        try std.testing.expect(static_tg_bytes <= disp.MAX_STATIC_TG_SRAM_BYTES);
        const want_sram: u32 = if (sel.core_kind == .moe_bm32) 15360 else 10240;
        try std.testing.expectEqual(want_sram, static_tg_bytes);
    }

    const a = std.testing.allocator;
    var rng = test_operands.Rng.init(0xBF16_5F17_44F4);

    // 2. Dense (BM=64) & Narrow (BM=16 Split-K=2): normal + explicit e8m0 = {0, 127, 254, 255} edge cases.
    const Case = struct { core: disp.CoreKind, m: usize, n: usize, k: usize, edge_e8m0: bool };
    const cases = [_]Case{
        .{ .core = .matmul_bm64, .m = 64, .n = 128, .k = 128, .edge_e8m0 = false },
        .{ .core = .matmul_bm64, .m = 37, .n = 71, .k = 96, .edge_e8m0 = false },
        .{ .core = .matmul_bm64, .m = 65, .n = 129, .k = 160, .edge_e8m0 = false },
        .{ .core = .matmul_bm64, .m = 16, .n = 32, .k = 64, .edge_e8m0 = true },
        .{ .core = .narrow_bm16, .m = 1, .n = 71, .k = 160, .edge_e8m0 = false },
        .{ .core = .narrow_bm16, .m = 5, .n = 135, .k = 96, .edge_e8m0 = false },
        .{ .core = .narrow_bm16, .m = 17, .n = 71, .k = 128, .edge_e8m0 = false },
        .{ .core = .narrow_bm16, .m = 5, .n = 32, .k = 64, .edge_e8m0 = true },
    };

    for (cases, 0..) |tc, ci| {
        const M = tc.m;
        const N = tc.n;
        const K = tc.k;
        const nb = K / 32;

        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        const blk_h = try a.alloc(u8, N * nb * 17);
        defer a.free(blk_h);
        const nib_h = try a.alloc(u8, N * (K / 2));
        defer a.free(nib_h);
        const nib_u32_h = try a.alloc(u32, N * (K / 8));
        defer a.free(nib_u32_h);
        const scl_h = try a.alloc(u8, N * nb);
        defer a.free(scl_h);

        if (tc.edge_e8m0) {
            // Moderate activations for e8m0={0,127,254,255}; row 0..3 pick varied magnitudes so e8m0=0 and e8m0=254 produce finite nonzero BF16!
            for (0..M) |mi| {
                const mag: f32 = switch (mi & 3) {
                    0 => @floatCast(std.math.ldexp(@as(f64, 1.0), 115)), // brings e8m0=0 (~2^-126) into normal BF16
                    1 => 1.0,
                    2 => @floatCast(std.math.ldexp(@as(f64, 1.0), -115)), // keeps e8m0=254 (2^127) finite in BF16
                    else => 0.5,
                };
                for (0..K) |ki| {
                    x_h[mi * K + ki] = qs.f32ToBf16(rngUniform(&rng, 0.25, 1.0) * mag);
                }
            }
            const edge_scales = [_]u8{ 0, 1, 127, 254, 255 };
            for (0..N) |ni| {
                const e8 = edge_scales[ni % edge_scales.len];
                for (0..nb) |g| {
                    const off = (ni * nb + g) * 17;
                    for (0..16) |bi| {
                        // Use nibble codes 4..7 for e8m0={0,1} and codes 1..2 ({0.5, 1.0})
                        // for e8m0=254 so e2m1 * 2^127 stays finite in BF16 (max ~1.992 * 2^127).
                        blk_h[off + bi] = if (e8 == 0 or e8 == 1)
                            0x74
                        else if (e8 == 254)
                            0x21
                        else
                            @as(u8, @truncate(rngU32(&rng)));
                    }
                    blk_h[off + 16] = e8;
                }
            }
        } else {
            for (x_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.25, 1.25));
            for (0..N * nb) |bi| {
                const off = bi * 17;
                for (0..16) |j| blk_h[off + j] = @as(u8, @truncate(rngU32(&rng)));
                blk_h[off + 16] = @as(u8, 122 + @as(u8, @intCast(rngU32(&rng) % 9)));
            }
        }
        splitMxfp4FromInterleaved(blk_h, nib_h, scl_h);
        for (0..nib_u32_h.len) |wi| {
            nib_u32_h[wi] = std.mem.readInt(u32, nib_h[wi * 4 ..][0..4], .little);
        }

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_0900 + @as(u64, ci) });
        defer case.deinit();
        if (M == 1) _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
        const op_x = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_h },
        });
        const op_w_blk = try case.input("w_blk", .uint8, &.{ @intCast(N), @intCast(nb * 17) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = blk_h },
        });
        const op_w_nib_u8 = try case.input("w_nib_u8", .uint8, &.{ @intCast(N), @intCast(K / 2) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = nib_h },
        });
        const op_w_nib_u32 = try case.input("w_nib_u32", .uint32, &.{ @intCast(N), @intCast(K / 8) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = nib_u32_h },
        });
        const op_w_scl = try case.input("w_scl", .uint8, &.{ @intCast(N), @intCast(nb) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = scl_h },
        });
        const op_y_ref = try case.output("y_ref", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_u8 = try case.output("y_u8", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_u32 = try case.output("y_u32", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, tc.core, op_x.tensor, .{ .mxfp4 = .{ .blocks = op_w_blk.tensor } }, .none, op_y_ref.tensor);
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, tc.core, op_x.tensor, .{ .mxfp4_split = .{ .nibbles = op_w_nib_u8.tensor, .scales = op_w_scl.tensor } }, .none, op_y_u8.tensor);
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, tc.core, op_x.tensor, .{ .mxfp4_split = .{ .nibbles = op_w_nib_u32.tensor, .scales = op_w_scl.tensor } }, .none, op_y_u32.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        const g_ref = try op_y_ref.logical(u16);
        const g_u8 = try op_y_u8.logical(u16);
        const g_u32 = try op_y_u32.logical(u16);
        try std.testing.expectEqualSlices(u16, g_ref, g_u8);
        try std.testing.expectEqualSlices(u16, g_ref, g_u32);
        if (tc.edge_e8m0) {
            // Confirm e8m0=0 flushes to 0.0 (Metal DAZ/FTZ matching stock MLX P1), e8m0=1 is finite nonzero on row 0,
            // e8m0=254 is finite nonzero on row 2, and e8m0=255 propagates NaN.
            try std.testing.expectEqual(@as(f32, 0.0), qs.bf16ToF32(g_u8[0 * N + 0]));
            try std.testing.expect(qs.bf16ToF32(g_u8[0 * N + 1]) != 0.0 and !std.math.isNan(qs.bf16ToF32(g_u8[0 * N + 1])));
            try std.testing.expect(qs.bf16ToF32(g_u8[2 * N + 3]) != 0.0 and !std.math.isNan(qs.bf16ToF32(g_u8[2 * N + 3])));
            try std.testing.expect(std.math.isNan(qs.bf16ToF32(g_u8[1 * N + 4])));
        }
        try markChecked(op_y_ref);
        try markChecked(op_y_u8);
        try markChecked(op_y_u32);
        try case.finish();
    }

    // 3. Skewed MoE (BM=32): grouped BF16 (incl. e8m0={0,127,254,255}) & weighted scatter F32 (0-ULP bit-exact).
    {
        const E: usize = 4;
        const expert_counts = [4]u32{ 0, 1, 35, 12 };
        const total_assign: usize = 48;
        const num_tokens: usize = 48; // unique token per assignment -> deterministic 0-ULP scatter-add too!
        const N: usize = 135;
        const K: usize = 128;
        const nb: usize = K / 32;

        const off_h = try a.alloc(u32, E + 1);
        defer a.free(off_h);
        const tok_h = try a.alloc(u32, total_assign);
        defer a.free(tok_h);
        const rw_h = try a.alloc(f32, total_assign);
        defer a.free(rw_h);
        const x_h = try a.alloc(u16, num_tokens * K);
        defer a.free(x_h);
        const blk_h = try a.alloc(u8, E * N * nb * 17);
        defer a.free(blk_h);
        const nib_h = try a.alloc(u8, E * N * (K / 2));
        defer a.free(nib_h);
        const nib_u32_h = try a.alloc(u32, E * N * (K / 8));
        defer a.free(nib_u32_h);
        const scl_h = try a.alloc(u8, E * N * nb);
        defer a.free(scl_h);

        off_h[0] = 0;
        for (0..E) |e| off_h[e + 1] = off_h[e] + expert_counts[e];
        for (0..total_assign) |r| {
            tok_h[r] = @intCast(r);
            rw_h[r] = rngUniform(&rng, 0.2, 0.8);
        }
        for (x_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -0.9, 0.9));
        for (0..E * N) |row_i| {
            const col_i = row_i % N;
            for (0..nb) |g| {
                const off = (row_i * nb + g) * 17;
                for (0..16) |j| blk_h[off + j] = @as(u8, @truncate(rngU32(&rng)));
                // Inject e8m0 = {0, 127, 254, 255} on the first 4 columns of every expert!
                blk_h[off + 16] = switch (col_i) {
                    0 => 0,
                    1 => 127,
                    2 => 254,
                    3 => 255,
                    else => @as(u8, 123 + @as(u8, @intCast(rngU32(&rng) % 7))),
                };
            }
        }
        splitMxfp4FromInterleaved(blk_h, nib_h, scl_h);
        for (0..nib_u32_h.len) |wi| {
            nib_u32_h[wi] = std.mem.readInt(u32, nib_h[wi * 4 ..][0..4], .little);
        }

        const grp_sentinel = try a.alloc(u16, total_assign * N);
        defer a.free(grp_sentinel);
        @memset(grp_sentinel, qs.f32ToBf16(-55.0));
        const sc_zeros = try a.alloc(f32, num_tokens * N);
        defer a.free(sc_zeros);
        @memset(sc_zeros, 0.0);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_0910 });
        defer case.deinit();
        const op_off = try case.input("expert_offsets", .uint32, &.{@intCast(E + 1)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = off_h },
        });
        const op_tok = try case.input("token_indices", .uint32, &.{@intCast(total_assign)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = tok_h },
        });
        const op_rw = try case.input("route_weights", .float32, &.{@intCast(total_assign)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = rw_h },
        });
        const op_x = try case.input("x", .bfloat16, &.{ @intCast(num_tokens), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_h },
        });
        const op_w_blk = try case.input("w_blk", .uint8, &.{ @intCast(E), @intCast(N), @intCast(nb * 17) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = blk_h },
        });
        const op_w_nib_u8 = try case.input("w_nib_u8", .uint8, &.{ @intCast(E), @intCast(N), @intCast(K / 2) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = nib_h },
        });
        const op_w_nib_u32 = try case.input("w_nib_u32", .uint32, &.{ @intCast(E), @intCast(N), @intCast(K / 8) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = nib_u32_h },
        });
        const op_w_scl = try case.input("w_scl", .uint8, &.{ @intCast(E), @intCast(N), @intCast(nb) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = scl_h },
        });
        const op_y_grp_ref = try case.inout("y_grp_ref", .bfloat16, &.{ @intCast(total_assign), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = grp_sentinel },
        });
        const op_y_grp_u8 = try case.inout("y_grp_u8", .bfloat16, &.{ @intCast(total_assign), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = grp_sentinel },
        });
        const op_y_grp_u32 = try case.inout("y_grp_u32", .bfloat16, &.{ @intCast(total_assign), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = grp_sentinel },
        });
        const op_y_sc_ref = try case.inout("y_sc_ref", .float32, &.{ @intCast(num_tokens), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = sc_zeros },
        });
        const op_y_sc_u32 = try case.inout("y_sc_u32", .float32, &.{ @intCast(num_tokens), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = sc_zeros },
        });

        const routing: disp.MoeRoutingSpec = .{
            .expert_offsets = op_off.tensor,
            .token_indices = op_tok.tensor,
            .num_experts = @intCast(E),
            .total_assignments = @intCast(total_assign),
        };
        const sc_epi: disp.EpilogueSpec = .{ .moe_weighted_scatter_f32 = .{ .scatter_indices = op_tok.tensor, .route_weights = op_rw.tensor } };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try disp.encodeMoe(ctx.dev, &ctx.pipelines, &enc, routing, op_x.tensor, .{ .mxfp4 = .{ .blocks = op_w_blk.tensor } }, .none, op_y_grp_ref.tensor);
        _ = try disp.encodeMoe(ctx.dev, &ctx.pipelines, &enc, routing, op_x.tensor, .{ .mxfp4_split = .{ .nibbles = op_w_nib_u8.tensor, .scales = op_w_scl.tensor } }, .none, op_y_grp_u8.tensor);
        _ = try disp.encodeMoe(ctx.dev, &ctx.pipelines, &enc, routing, op_x.tensor, .{ .mxfp4_split = .{ .nibbles = op_w_nib_u32.tensor, .scales = op_w_scl.tensor } }, .none, op_y_grp_u32.tensor);
        _ = try disp.encodeMoe(ctx.dev, &ctx.pipelines, &enc, routing, op_x.tensor, .{ .mxfp4 = .{ .blocks = op_w_blk.tensor } }, sc_epi, op_y_sc_ref.tensor);
        _ = try disp.encodeMoe(ctx.dev, &ctx.pipelines, &enc, routing, op_x.tensor, .{ .mxfp4_split = .{ .nibbles = op_w_nib_u32.tensor, .scales = op_w_scl.tensor } }, sc_epi, op_y_sc_u32.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        const grp_ref = try op_y_grp_ref.logical(u16);
        const grp_u8 = try op_y_grp_u8.logical(u16);
        const grp_u32 = try op_y_grp_u32.logical(u16);
        try std.testing.expectEqualSlices(u16, grp_ref, grp_u8);
        try std.testing.expectEqualSlices(u16, grp_ref, grp_u32);
        // Column 3 (e8m0=255) must propagate NaN on every active row.
        for (0..total_assign) |r| {
            try std.testing.expect(std.math.isNan(qs.bf16ToF32(grp_u32[r * N + 3])));
        }
        const sc_ref = try op_y_sc_ref.logical(f32);
        const sc_u32 = try op_y_sc_u32.logical(f32);
        const sc_ref_bits = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(sc_ref));
        const sc_u32_bits = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(sc_u32));
        try std.testing.expectEqualSlices(u32, sc_ref_bits, sc_u32_bits);
        try markChecked(op_y_grp_ref);
        try markChecked(op_y_grp_u8);
        try markChecked(op_y_grp_u32);
        try markChecked(op_y_sc_ref);
        try markChecked(op_y_sc_u32);
        try case.finish();
    }
    std.debug.print("[nax_bf16_mxfp4_split] 0-ULP bit-exact parity + occupancy gate passed across dense, narrow, and skewed MoE\n", .{});
}

test "gpu: #922 PR 4 NaxBf16SiluStore interior tile on unaligned shape matches edge tile and MLX bf16 silu bit-for-bit" {
    const nax_bf16 = @import("quickgroup_nax_bf16");
    const disp = nax_bf16.dispatch;

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_bf16 NaxBf16SiluStore interior tile")) return;

    const a = std.testing.allocator;
    const K: usize = 64;
    const N: usize = 65; // unaligned N (BN=64 -> col 0..63 full tile, col 64 edge tile)
    const words_per_row: usize = K / 8;
    const ng64: usize = K / 64;

    // 65 distinct exact BF16 accumulators covering -100, -85, negative/positive decimals,
    // and bf16 sweep values where single-rounded f32 silu differs from MLX's per-op bf16 silu.
    var acc_bits: [N]u16 = undefined;
    const edge_vals = [_]u16{
        0xC2C8, // -100.0
        0xC2AA, // -85.0
        0xC120, // -10.0
        0xC0A0, // -5.0
        0xC000, // -2.0
        0xBF80, // -1.0
        0xBF00, // -0.5
        0x0000, // +0.0
        0x3F00, // +0.5
        0x3F80, // +1.0
        0x4000, // +2.0
    };
    for (0..N) |col| {
        if (col < edge_vals.len) {
            acc_bits[col] = edge_vals[col];
        } else {
            const off: u16 = @intCast(col - edge_vals.len);
            // Sweep positive and negative bf16 values in [0.5, 4.0) / [-4.0, -0.5).
            acc_bits[col] = if ((off & 1) == 0) (0x3F01 +% off) else (0xBF01 +% off);
        }
    }

    // Exact Stock MLX bf16 SiLU reference (matching `qs_silu_mlx_bf16`):
    //   y = bf16(1 / bf16(1 + bf16(exp(bf16(|x|))))); sig = x < 0 ? y : bf16(1 - y); silu = bf16(x * sig).
    var want_silu: [N]u16 = undefined;
    for (0..N) |col| {
        const xf = qs.bf16ToF32(acc_bits[col]);
        const ax = qs.bf16ToF32(qs.f32ToBf16(@abs(xf)));
        const ex = qs.bf16ToF32(qs.f32ToBf16(@exp(ax)));
        const den = qs.bf16ToF32(qs.f32ToBf16(1.0 + ex));
        const y = qs.bf16ToF32(qs.f32ToBf16(1.0 / den));
        const sig_u16 = if (xf < 0.0) qs.f32ToBf16(y) else qs.f32ToBf16(1.0 - y);
        want_silu[col] = qs.f32ToBf16(xf * qs.bf16ToF32(sig_u16));
    }

    // Exercise BOTH matmul_bm64 (M=65 -> BM=64 interior rows 0..63 vs edge row 64)
    // and narrow_bm16 (M=17 -> BM=16 interior rows 0..15 vs edge row 16).
    const cases = [_]struct { ck: disp.CoreKind, m: usize, bm: usize }{
        .{ .ck = .matmul_bm64, .m = 65, .bm = 64 },
        .{ .ck = .narrow_bm16, .m = 17, .bm = 16 },
    };

    for (cases, 0..) |tc, ci| {
        const M = tc.m;
        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        @memset(x_h, 0);
        // Every row has X[m, 0] = 1.0, X[m, 1..63] = 0.0 -> dot(X[m], W[n]) == w_biases[n, 0] exactly!
        for (0..M) |m_idx| x_h[m_idx * K] = 0x3F80;

        const wq_h = try a.alloc(u32, N * words_per_row);
        defer a.free(wq_h);
        @memset(wq_h, 0);
        const ws_h = try a.alloc(u16, N * ng64);
        defer a.free(ws_h);
        @memset(ws_h, 0);
        const wb_h = try a.alloc(u16, N * ng64);
        defer a.free(wb_h);
        @memcpy(wb_h, &acc_bits);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x9224_0100 + @as(u64, ci) });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });

        const op_x = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_h },
        });
        const op_wq = try case.input("w_q", .uint32, &.{ @intCast(N), @intCast(words_per_row) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = wq_h },
        });
        const op_ws = try case.input("w_s", .bfloat16, &.{ @intCast(N), @intCast(ng64) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = ws_h },
        });
        const op_wb = try case.input("w_b", .bfloat16, &.{ @intCast(N), @intCast(ng64) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = wb_h },
        });
        const op_y = try case.output("y_silu", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{
            .layout = .packed_no_contract,
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try disp.encode(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            tc.ck,
            op_x.tensor,
            .{ .mlx_q4_g64 = .{ .qweight = op_wq.tensor, .scales = op_ws.tensor, .biases = op_wb.tensor } },
            .silu,
            op_y.tensor,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const got = try op_y.logical(u16);
        const edge_row = tc.bm; // row 64 (matmul_bm64) or row 16 (narrow_bm16): partial edge tile (:249)
        // Interior row 0 (full interior tile :231) MUST equal edge row bit-for-bit and match Stock MLX bf16 SiLU.
        for (0..N) |col| {
            const got_edge = got[edge_row * N + col];
            const got_interior = got[0 * N + col];
            try std.testing.expectEqual(want_silu[col], got_edge);
            try std.testing.expectEqual(got_edge, got_interior);
        }
        try markChecked(op_y);
        try case.finish();
    }
}
