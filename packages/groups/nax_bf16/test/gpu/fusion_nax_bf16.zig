//! quickgroup-nax-bf16 Metal 4.0 NAX GPU parity tests (6 Step.linear graphs).
//! gpu_tests.zig imports this file.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const test_operands = @import("qs_test_support").test_operands;
const common = @import("qs_test_support").gpu_common;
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

test "nax_bf16: swappable epilogues (residual, bias, silu) across dense NT and MLX Q4_G64 vs f64 reference" {
    const nax_bf16 = @import("quickgroup_nax_bf16");
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_bf16 swappable epilogues parity")) return;

    const pso_nt_res = catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_gemm_nt_residual_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_gemm_nt_residual_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_gemm_nt_residual_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] nax_bf16 NT+residual compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_nt_bias = catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_gemm_nt_bias_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_gemm_nt_bias_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_gemm_nt_bias_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] nax_bf16 NT+bias compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_q4_res = catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_gemm_q4_g64_residual_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_gemm_q4_g64_residual_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_gemm_q4_g64_residual_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] nax_bf16 Q4_G64+residual compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_q4_silu = catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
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

test "nax_bf16: narrow BM=16 in-TG Split-K decode core GPU parity across M=1,5,16,17" {
    const nax_bf16 = @import("quickgroup_nax_bf16");
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_bf16 narrow decode parity")) return;

    const pso_nt_res = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_narrow_nt_residual_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_narrow_nt_residual_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_narrow_nt_residual_bf16_metal_math_mode,
    });
    const pso_q4_silu = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_math_mode,
    });
    inline for (.{ pso_nt_res, pso_q4_silu }) |pso| {
        try std.testing.expectEqual(@as(u32, 32), pso.simd_width);
        try std.testing.expect(pso.max_tg_threads >= 128);
    }

    const Shape = struct { m: u32, n: u32, k: u32 };
    const shapes = [_]Shape{
        .{ .m = 1, .n = 192, .k = 256 }, // single-row decode, even k_steps=8
        .{ .m = 5, .n = 135, .k = 192 }, // partial sub-tile M=5, non-aligned N=135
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
        const words_q4: usize = K / 8;
        const ng64: usize = K / 64;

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

        for (x_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
        for (w_bf_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
        for (res_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.5, 1.5));
        for (wq4_h) |*v| v.* = rngU32(&rng);
        for (sq4_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, 0.008, 0.14));
        for (bq4_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -0.35, 0.35));

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_0600 + @as(u64, si) });
        defer case.deinit();
        if (M == 1) _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });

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

        const op_y_res1 = try case.output("y_res1", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_res2 = try case.output("y_res2", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_silu1 = try case.output("y_silu1", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_silu2 = try case.output("y_silu2", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        const p: nax_bf16.NaxBf16GemmParams = .{ .m_dim = sh.m, .n_dim = sh.n, .k_dim = sh.k };
        const geom = nax_bf16.narrowLaunchGeometry(nax_bf16.graph_narrow_nt_residual_bf16.single.matmul.tile_config, sh.m, sh.n);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        inline for (.{ op_y_res1.tensor, op_y_res2.tensor }) |dst| {
            try enc.bindPipeline(tt, pso_nt_res);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_narrow_nt_residual_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_w_bf.tensor, fusionBufSlot(nax_bf16.graph_narrow_nt_residual_bf16.single, "w_in"));
            try enc.setTensorReadOnly(op_res.tensor, fusionBufSlot(nax_bf16.graph_narrow_nt_residual_bf16.single, "residual"));
            try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_narrow_nt_residual_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &p, fusionParamsSlot(nax_bf16.graph_narrow_nt_residual_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
        }
        inline for (.{ op_y_silu1.tensor, op_y_silu2.tensor }) |dst| {
            try enc.bindPipeline(tt, pso_q4_silu);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_narrow_q4_g64_silu_bf16.single, "x_in"));
            try enc.setTensorReadOnly(op_w_q4.tensor, fusionBufSlot(nax_bf16.graph_narrow_q4_g64_silu_bf16.single, "w_q"));
            try enc.setTensorReadOnly(op_s_q4.tensor, fusionBufSlot(nax_bf16.graph_narrow_q4_g64_silu_bf16.single, "w_scales"));
            try enc.setTensorReadOnly(op_b_q4.tensor, fusionBufSlot(nax_bf16.graph_narrow_q4_g64_silu_bf16.single, "w_biases"));
            try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_narrow_q4_g64_silu_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &p, fusionParamsSlot(nax_bf16.graph_narrow_q4_g64_silu_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
        }
        enc.end();
        _ = try cb.commitAndWait();

        const got_res = try op_y_res1.logical(u16);
        const got_silu = try op_y_silu1.logical(u16);
        try op_y_res2.expectEqual(u16, got_res);
        try op_y_silu2.expectEqual(u16, got_silu);

        for (0..M) |mi| {
            for (0..N) |ni| {
                var acc_bf: f64 = 0.0;
                var acc_q4: f64 = 0.0;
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
                }
                const rv: f64 = @floatCast(qs.bf16ToF32(res_h[mi * N + ni]));
                const ref_res = acc_bf + rv;
                const ref_silu = acc_q4 / (1.0 + @exp(-acc_q4));

                try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(got_res[mi * N + ni]))) - ref_res) <= 0.015 * @abs(ref_res) + 0.08);
                try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(got_silu[mi * N + ni]))) - ref_silu) <= 0.015 * @abs(ref_silu) + 0.08);
            }
        }
        try markChecked(op_y_res1);
        try markChecked(op_y_silu1);
        try case.finish();
    }

    // Direct NT+residual narrow K-tail check (K % 32 != 0, including K < 32).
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
        const res_h = try a.alloc(u16, M * N);
        defer a.free(res_h);
        for (x_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
        for (w_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
        for (res_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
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
        const op_res = try case.input("res", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = res_h },
        });
        const op_y = try case.output("y", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const p: nax_bf16.NaxBf16GemmParams = .{ .m_dim = sh.m, .n_dim = sh.n, .k_dim = sh.k };
        const geom = nax_bf16.narrowLaunchGeometry(nax_bf16.graph_narrow_nt_residual_bf16.single.matmul.tile_config, sh.m, sh.n);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_nt_res);
        try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(nax_bf16.graph_narrow_nt_residual_bf16.single, "x_in"));
        try enc.setTensorReadOnly(op_w.tensor, fusionBufSlot(nax_bf16.graph_narrow_nt_residual_bf16.single, "w_in"));
        try enc.setTensorReadOnly(op_res.tensor, fusionBufSlot(nax_bf16.graph_narrow_nt_residual_bf16.single, "residual"));
        try enc.setTensor(op_y.tensor, fusionBufSlot(nax_bf16.graph_narrow_nt_residual_bf16.single, "y_out"));
        try enc.setValue(nax_bf16.NaxBf16GemmParams, &p, fusionParamsSlot(nax_bf16.graph_narrow_nt_residual_bf16.single));
        try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
        enc.end();
        _ = try cb.commitAndWait();
        const got = try op_y.logical(u16);
        for (0..M) |mi| {
            for (0..N) |ni| {
                var acc: f64 = @floatCast(qs.bf16ToF32(res_h[mi * N + ni]));
                for (0..K) |ki| acc += @as(f64, @floatCast(qs.bf16ToF32(x_h[mi * K + ki]))) * @as(f64, @floatCast(qs.bf16ToF32(w_h[ni * K + ki])));
                try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(got[mi * N + ni]))) - acc) <= 0.015 * @abs(acc) + 0.08);
            }
        }
        try markChecked(op_y);
        try case.finish();
    }
}

test "nax_bf16: typed runtime dispatch and live Metal PSO occupancy-floor gate across all 6 graphs" {
    const nax_bf16 = @import("quickgroup_nax_bf16");
    const fusion_gen = @import("qs_fusion_generated");
    const disp = nax_bf16.dispatch;

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_bf16 typed runtime dispatch")) return;

    // 1. Live PSO occupancy-floor gate across all 6 supported compositions.
    try std.testing.expectEqual(@as(usize, 6), disp.SUPPORTED_COMPOSITIONS.len);
    for (disp.SUPPORTED_COMPOSITIONS) |sel| {
        const compiled = disp.compileAndValidatePipeline(ctx.dev, &ctx.pipelines, sel) catch |err| {
            std.debug.print("[quicksilver] nax_bf16 dispatch compile/occupancy error ({s}): {s}\n", .{ sel.kernel_symbol, qs.lastError() });
            return err;
        };
        const static_tg_bytes = compiled.metrics.static_tg_memory_bytes orelse return error.StaticTgMemoryUnknown;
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
        }
    }

    const a = std.testing.allocator;
    const Shape = struct { m: u32, n: u32, k: u32 };
    var rng = test_operands.Rng.init(0xD15A_006B_9A21);

    // 2. Standard BM=64: Dense BF16 NT + Bias and NT + Residual via unified runtime dispatch API.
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
        const r_h = try a.alloc(u16, M * N);
        defer a.free(r_h);
        for (x_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
        for (w_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
        for (b_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -0.5, 0.5));
        for (r_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));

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
        const op_r = try case.input("r", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = r_h },
        });
        const op_y1 = try case.output("y1", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y2 = try case.output("y2", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_yr = try case.output("yr", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const r1 = try disp.encode(ctx.dev, &ctx.pipelines, &enc, .matmul_bm64, op_x.tensor, .{ .dense_bf16_nt = .{ .weight = op_w.tensor } }, .{ .bias_add = .{ .bias = op_b.tensor } }, op_y1.tensor);
        const r2 = try disp.encode(ctx.dev, &ctx.pipelines, &enc, .matmul_bm64, op_x.tensor, .{ .dense_bf16_nt = .{ .weight = op_w.tensor } }, .{ .bias_add = .{ .bias = op_b.tensor } }, op_y2.tensor);
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, .matmul_bm64, op_x.tensor, .{ .dense_bf16_nt = .{ .weight = op_w.tensor } }, .{ .residual_add = .{ .residual = op_r.tensor } }, op_yr.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual([3]u32{ 32, 4, 1 }, r1.plan.tg);
        try std.testing.expectEqual([3]u32{ (sh.n + 63) / 64, (sh.m + 63) / 64, 1 }, r1.plan.grid);
        try std.testing.expectEqual(r1.metrics, r2.metrics);

        const got1 = try op_y1.logical(u16);
        const got2 = try op_y2.logical(u16);
        const gotr = try op_yr.logical(u16);
        for (0..M) |m_idx| {
            for (0..N) |n_idx| {
                const idx = m_idx * N + n_idx;
                try std.testing.expectEqual(got1[idx], got2[idx]);
                var dot64: f64 = 0.0;
                for (0..K) |k_idx| {
                    dot64 += @as(f64, @floatCast(qs.bf16ToF32(x_h[m_idx * K + k_idx]))) *
                        @as(f64, @floatCast(qs.bf16ToF32(w_h[n_idx * K + k_idx])));
                }
                const ref_b = dot64 + @as(f64, @floatCast(qs.bf16ToF32(b_h[n_idx])));
                const ref_r = dot64 + @as(f64, @floatCast(qs.bf16ToF32(r_h[idx])));
                try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(got1[idx]))) - ref_b) <= 0.012 * @abs(ref_b) + 1.5e-3);
                try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(gotr[idx]))) - ref_r) <= 0.012 * @abs(ref_r) + 1.5e-3);
            }
        }
        try markChecked(op_y1);
        try markChecked(op_y2);
        try markChecked(op_yr);
        try case.finish();
    }

    // 3. Standard BM=64: MLX Q4_G64 + Residual (0-ULP bit-exact vs direct dispatch).
    {
        const pso_ref = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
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
        for (res_h) |*r| r.* = qs.f32ToBf16(rngUniform(&rng, -2.0, 2.0));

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
        const op_y_disp = try case.output("y_disp", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_ref = try case.output("y_ref", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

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
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(?u32, 10240), r_q4.metrics.static_tg_memory_bytes);
        try std.testing.expect(r_q4.metrics.max_total_threads_per_threadgroup >= 128);
        const got_ref = try op_y_ref.logical(u16);
        const got_disp = try op_y_disp.logical(u16);
        try std.testing.expectEqualSlices(u16, got_ref, got_disp);
        try markChecked(op_y_disp);
        try markChecked(op_y_ref);
        try case.finish();
    }

    // 4. Narrow BM=16 Split-K=2 decode via unified runtime dispatch API (M=5, N=135, K=192).
    {
        const M: usize = 5;
        const N: usize = 135;
        const K: usize = 192;
        const words_q4: usize = K / 8;
        const ng64: usize = K / 64;

        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        const w_h = try a.alloc(u16, N * K);
        defer a.free(w_h);
        const res_h = try a.alloc(u16, M * N);
        defer a.free(res_h);
        const wq4_h = try a.alloc(u32, N * words_q4);
        defer a.free(wq4_h);
        const sq4_h = try a.alloc(u16, N * ng64);
        defer a.free(sq4_h);
        const bq4_h = try a.alloc(u16, N * ng64);
        defer a.free(bq4_h);
        for (x_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
        for (w_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
        for (res_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -1.0, 1.0));
        for (wq4_h) |*v| v.* = rngU32(&rng);
        for (sq4_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, 0.008, 0.14));
        for (bq4_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -0.35, 0.35));

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_0820 });
        defer case.deinit();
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
        const op_y_silu1 = try case.output("y_silu1", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_silu2 = try case.output("y_silu2", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_res = try case.output("y_res", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const rn1 = try disp.encode(ctx.dev, &ctx.pipelines, &enc, .narrow_bm16, op_x.tensor, .{ .mlx_q4_g64 = .{ .qweight = op_w_q4.tensor, .scales = op_s_q4.tensor, .biases = op_b_q4.tensor } }, .silu, op_y_silu1.tensor);
        const rn2 = try disp.encode(ctx.dev, &ctx.pipelines, &enc, .narrow_bm16, op_x.tensor, .{ .mlx_q4_g64 = .{ .qweight = op_w_q4.tensor, .scales = op_s_q4.tensor, .biases = op_b_q4.tensor } }, .silu, op_y_silu2.tensor);
        const rn_res = try disp.encode(ctx.dev, &ctx.pipelines, &enc, .narrow_bm16, op_x.tensor, .{ .dense_bf16_nt = .{ .weight = op_w.tensor } }, .{ .residual_add = .{ .residual = op_res.tensor } }, op_y_res.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual([3]u32{ 3, 1, 1 }, rn1.plan.grid);
        try std.testing.expectEqual(rn1.metrics, rn2.metrics);
        try std.testing.expectEqual(@as(?u32, 4096), rn_res.metrics.static_tg_memory_bytes);
        const got_silu = try op_y_silu1.logical(u16);
        const got_silu2 = try op_y_silu2.logical(u16);
        const got_res = try op_y_res.logical(u16);
        try std.testing.expectEqualSlices(u16, got_silu, got_silu2);

        for (0..M) |mi| {
            for (0..N) |ni| {
                var acc_q4: f64 = 0.0;
                var acc_bf: f64 = @floatCast(qs.bf16ToF32(res_h[mi * N + ni]));
                for (0..K) |ki| {
                    const xv: f64 = @floatCast(qs.bf16ToF32(x_h[mi * K + ki]));
                    acc_bf += xv * @as(f64, @floatCast(qs.bf16ToF32(w_h[ni * K + ki])));
                    const wword = wq4_h[ni * words_q4 + (ki >> 3)];
                    const nib: f64 = @floatFromInt((wword >> @intCast((ki & 7) * 4)) & 0xF);
                    const g_idx = ni * ng64 + (ki >> 6);
                    const wq4_f: f64 = @floatCast(qs.bf16ToF32(qs.f32ToBf16(
                        @as(f32, @floatCast(nib)) * qs.bf16ToF32(sq4_h[g_idx]) + qs.bf16ToF32(bq4_h[g_idx]),
                    )));
                    acc_q4 += xv * wq4_f;
                }
                const ref_silu = acc_q4 / (1.0 + @exp(-acc_q4));
                try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(got_silu[mi * N + ni]))) - ref_silu) <= 0.015 * @abs(ref_silu) + 0.08);
                try std.testing.expect(@abs(@as(f64, @floatCast(qs.bf16ToF32(got_res[mi * N + ni]))) - acc_bf) <= 0.015 * @abs(acc_bf) + 0.08);
            }
        }
        try markChecked(op_y_silu1);
        try markChecked(op_y_silu2);
        try markChecked(op_y_res);
        try case.finish();
    }

    // 5. Fail-closed runtime refusal checks on live encoder.
    {
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0xBF16_0840 });
        defer case.deinit();
        const op_x = try case.input("x", .bfloat16, &.{ 16, 128 }, .{ .layout = .packed_no_contract });
        const op_x_bad_k = try case.input("x_bad_k", .bfloat16, &.{ 16, 32 }, .{ .layout = .packed_no_contract });
        const op_wq = try case.input("wq", .uint32, &.{ 64, 16 }, .{ .layout = .packed_no_contract });
        const op_ws = try case.input("ws", .bfloat16, &.{ 64, 2 }, .{ .layout = .packed_no_contract });
        const op_wb = try case.input("wb", .bfloat16, &.{ 64, 2 }, .{ .layout = .packed_no_contract });
        const op_b = try case.input("b", .bfloat16, &.{64}, .{ .layout = .packed_no_contract });
        const op_y = try case.output("y", .bfloat16, &.{ 16, 64 }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(
            error.UnsupportedComposition,
            disp.encode(ctx.dev, &ctx.pipelines, &enc, .matmul_bm64, op_x.tensor, .{ .mlx_q4_g64 = .{ .qweight = op_wq.tensor, .scales = op_ws.tensor, .biases = op_wb.tensor } }, .{ .bias_add = .{ .bias = op_b.tensor } }, op_y.tensor),
        );
        try std.testing.expectError(
            error.InvalidShape,
            disp.encode(ctx.dev, &ctx.pipelines, &enc, .matmul_bm64, op_x_bad_k.tensor, .{ .mlx_q4_g64 = .{ .qweight = op_wq.tensor, .scales = op_ws.tensor, .biases = op_wb.tensor } }, .silu, op_y.tensor),
        );
        enc.end();
        cb.release();
        try markChecked(op_y);
        try case.finish();
    }
    std.debug.print("[nax_bf16_dispatch] all 6 PSOs occupancy-gated and dense/narrow runtime dispatch passed\n", .{});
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
            acc_bits[col] = if ((off & 1) == 0) (0x3F01 +% off) else (0xBF01 +% off);
        }
    }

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

    const cases = [_]struct { ck: disp.CoreKind, m: usize, bm: usize }{
        .{ .ck = .matmul_bm64, .m = 65, .bm = 64 },
        .{ .ck = .narrow_bm16, .m = 17, .bm = 16 },
    };

    for (cases, 0..) |tc, ci| {
        const M = tc.m;
        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        @memset(x_h, 0);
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
        const edge_row = tc.bm;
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
