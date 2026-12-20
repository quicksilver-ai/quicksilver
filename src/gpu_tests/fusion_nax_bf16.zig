//! quickgroup-nax-bf16 Metal 4.0 NAX GPU parity tests.
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const common = @import("common.zig");
const checkOptionalNaxSection = common.checkOptionalNaxSection;
const lcgNext = common.lcgNext;
const randUniform = common.randUniform;
const fusionBufSlot = common.fusionBufSlot;
const fusionParamsSlot = common.fusionParamsSlot;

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

    const pso_prod_nt = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "qs_bf16_gemm_nt_nax",
        .msl_source = qs.ops.NAX_OPS_MSL,
        .math_mode = .fast,
    }) catch |err| {
        std.debug.print("[quicksilver] qs_bf16_gemm_nt_nax compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_prod_nn = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "qs_bf16_gemm_nn_nax",
        .msl_source = qs.ops.NAX_OPS_MSL,
        .math_mode = .fast,
    }) catch |err| {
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
        .{ .m = 37, .n = 71, .k = 40 },  // K-tail (K % 32 != 0) + M/N tails
        .{ .m = 65, .n = 129, .k = 19 }, // multi-tile M & N + single partial K-tile (K < 32)
        .{ .m = 1, .n = 64, .k = 128 },
    };

    const tt = qs.op_contract.mintTestTicket();
    var st: u64 = 0xBF16_0004_A5A5;

    for (shapes) |sh| {
        const M: usize = sh.m;
        const N: usize = sh.n;
        const K: usize = sh.k;

        var bx = try qs.Buffer.alloc(ctx.dev, M * K * 2);
        defer bx.deinit();
        var bw_nt = try qs.Buffer.alloc(ctx.dev, N * K * 2);
        defer bw_nt.deinit();
        var bw_nn = try qs.Buffer.alloc(ctx.dev, K * N * 2);
        defer bw_nn.deinit();

        var by_fus_nt = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_fus_nt.deinit();
        var by_fus_nt_det = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_fus_nt_det.deinit();
        var by_prod_nt = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_prod_nt.deinit();

        var by_fus_nn = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_fus_nn.deinit();
        var by_fus_nn_det = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_fus_nn_det.deinit();
        var by_prod_nn = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_prod_nn.deinit();

        const x_h = bx.sliceAs(u16, M * K).?;
        const w_nt_h = bw_nt.sliceAs(u16, N * K).?;
        const w_nn_h = bw_nn.sliceAs(u16, K * N).?;
        for (x_h) |*v| v.* = qs.f32ToBf16(randUniform(&st, -1.25, 1.25));
        for (0..N) |n_idx| {
            for (0..K) |k_idx| {
                const wv = qs.f32ToBf16(randUniform(&st, -1.25, 1.25));
                w_nt_h[n_idx * K + k_idx] = wv;
                w_nn_h[k_idx * N + n_idx] = wv;
            }
        }

        const tx = try bx.asTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
        const tw_nt = try bw_nt.asTensor(&.{ @intCast(N), @intCast(K) }, .bfloat16);
        const tw_nn = try bw_nn.asTensor(&.{ @intCast(K), @intCast(N) }, .bfloat16);
        const ty_fus_nt = try by_fus_nt.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_fus_nt_det = try by_fus_nt_det.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_prod_nt = try by_prod_nt.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_fus_nn = try by_fus_nn.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_fus_nn_det = try by_fus_nn_det.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_prod_nn = try by_prod_nn.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        const fus_params: nax_bf16.NaxBf16GemmParams = .{ .m_dim = sh.m, .n_dim = sh.n, .k_dim = sh.k };
        const prod_params: ProdGemmParams = .{ .M = sh.m, .N = sh.n, .K = sh.k, .swizzle_log = 0 };
        const geom_nt = nax_bf16.launchGeometry(nax_bf16.graph_gemm_nt_bf16.single.matmul.tile_config, sh.m, sh.n);
        const geom_nn = nax_bf16.launchGeometry(nax_bf16.graph_gemm_nn_bf16.single.matmul.tile_config, sh.m, sh.n);
        const prod_tm = (sh.m + 63) / 64;
        const prod_tn = (sh.n + 63) / 64;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();

        // Composable NT (run 1 + determinism run 2)
        inline for (.{ ty_fus_nt, ty_fus_nt_det }) |dst| {
            try enc.bindPipeline(tt, pso_fus_nt);
            try enc.setTensorReadOnly(tx, fusionBufSlot(nax_bf16.graph_gemm_nt_bf16.single, "x_in"));
            try enc.setTensorReadOnly(tw_nt, fusionBufSlot(nax_bf16.graph_gemm_nt_bf16.single, "w_in"));
            try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_gemm_nt_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &fus_params, fusionParamsSlot(nax_bf16.graph_gemm_nt_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom_nt.grid_x, geom_nt.grid_y, geom_nt.grid_z }, .{ geom_nt.tg_x, geom_nt.tg_y, geom_nt.tg_z });
        }

        // Production NT (`qs_bf16_gemm_nt_nax`)
        try enc.bindPipeline(tt, pso_prod_nt);
        try enc.setTensorReadOnly(tx, 0);
        try enc.setTensorReadOnly(tw_nt, 1);
        try enc.setTensor(ty_prod_nt, 2);
        try enc.setValue(ProdGemmParams, &prod_params, 3);
        try enc.launchThreadgroups(tt, .{ prod_tm, prod_tn, 1 }, .{ 128, 1, 1 });

        // Composable NN (run 1 + determinism run 2)
        inline for (.{ ty_fus_nn, ty_fus_nn_det }) |dst| {
            try enc.bindPipeline(tt, pso_fus_nn);
            try enc.setTensorReadOnly(tx, fusionBufSlot(nax_bf16.graph_gemm_nn_bf16.single, "x_in"));
            try enc.setTensorReadOnly(tw_nn, fusionBufSlot(nax_bf16.graph_gemm_nn_bf16.single, "w_in"));
            try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_gemm_nn_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &fus_params, fusionParamsSlot(nax_bf16.graph_gemm_nn_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom_nn.grid_x, geom_nn.grid_y, geom_nn.grid_z }, .{ geom_nn.tg_x, geom_nn.tg_y, geom_nn.tg_z });
        }

        // Production NN (`qs_bf16_gemm_nn_nax`)
        try enc.bindPipeline(tt, pso_prod_nn);
        try enc.setTensorReadOnly(tx, 0);
        try enc.setTensorReadOnly(tw_nn, 1);
        try enc.setTensor(ty_prod_nn, 2);
        try enc.setValue(ProdGemmParams, &prod_params, 3);
        try enc.launchThreadgroups(tt, .{ prod_tm, prod_tn, 1 }, .{ 128, 1, 1 });

        enc.end();
        _ = try cb.commitAndWait();

        const got_fus_nt = by_fus_nt.sliceAs(u16, M * N).?;
        const got_fus_nt_det = by_fus_nt_det.sliceAs(u16, M * N).?;
        const got_prod_nt = by_prod_nt.sliceAs(u16, M * N).?;
        const got_fus_nn = by_fus_nn.sliceAs(u16, M * N).?;
        const got_fus_nn_det = by_fus_nn_det.sliceAs(u16, M * N).?;
        const got_prod_nn = by_prod_nn.sliceAs(u16, M * N).?;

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
    }

    // Empty-shape safety: zero M, N, or K must early-return without touching output buffer.
    {
        var bx = try qs.Buffer.alloc(ctx.dev, 16 * 2);
        defer bx.deinit();
        var bw = try qs.Buffer.alloc(ctx.dev, 16 * 2);
        defer bw.deinit();
        var by = try qs.Buffer.alloc(ctx.dev, 16 * 2);
        defer by.deinit();
        const tx = try bx.asTensor(&.{ 4, 4 }, .bfloat16);
        const tw = try bw.asTensor(&.{ 4, 4 }, .bfloat16);
        const ty = try by.asTensor(&.{ 4, 4 }, .bfloat16);
        const out_h = by.sliceAs(u16, 16).?;
        const sentinel: u16 = qs.f32ToBf16(-42.0);

        for ([_]nax_bf16.NaxBf16GemmParams{
            .{ .m_dim = 0, .n_dim = 4, .k_dim = 4 },
            .{ .m_dim = 4, .n_dim = 0, .k_dim = 4 },
            .{ .m_dim = 4, .n_dim = 4, .k_dim = 0 },
        }) |empty_p| {
            @memset(out_h, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(tt, pso_fus_nt);
            try enc.setTensorReadOnly(tx, fusionBufSlot(nax_bf16.graph_gemm_nt_bf16.single, "x_in"));
            try enc.setTensorReadOnly(tw, fusionBufSlot(nax_bf16.graph_gemm_nt_bf16.single, "w_in"));
            try enc.setTensor(ty, fusionBufSlot(nax_bf16.graph_gemm_nt_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &empty_p, fusionParamsSlot(nax_bf16.graph_gemm_nt_bf16.single));
            try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            for (out_h) |v| try std.testing.expectEqual(sentinel, v);
        }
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
    const pso_prod_q4 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "qs_q4_g64_gemm_nax_bf16",
        .msl_source = qs.ops.NAX_OPS_MSL,
        .math_mode = .fast,
    }) catch |err| {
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
        .{ .m = 37, .n = 71, .k = 192 },  // M/N tails + odd 3-group K
        .{ .m = 65, .n = 129, .k = 64 },  // multi-tile M & N + single-group K = 64 boundary
        .{ .m = 1, .n = 128, .k = 256 },  // decode M = 1
    };

    const tt = qs.op_contract.mintTestTicket();
    var st: u64 = 0xAF1E_005A_C3C3;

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

        for (shapes) |sh| {
            const M: usize = sh.m;
            const N: usize = sh.n;
            const K: usize = sh.k;
            const words_per_row: usize = K / pack;
            const ng64: usize = K / 64;

            var bx = try qs.Buffer.alloc(ctx.dev, M * K * 2);
            defer bx.deinit();
            var bw_q = try qs.Buffer.alloc(ctx.dev, N * words_per_row * 4);
            defer bw_q.deinit();
            var bw_s = try qs.Buffer.alloc(ctx.dev, N * ng64 * 2);
            defer bw_s.deinit();
            var bw_b = try qs.Buffer.alloc(ctx.dev, N * ng64 * 2);
            defer bw_b.deinit();

            var by_fus = try qs.Buffer.alloc(ctx.dev, M * N * 2);
            defer by_fus.deinit();
            var by_fus_det = try qs.Buffer.alloc(ctx.dev, M * N * 2);
            defer by_fus_det.deinit();
            var by_prod = try qs.Buffer.alloc(ctx.dev, M * N * 2);
            defer by_prod.deinit();

            const x_h = bx.sliceAs(u16, M * K).?;
            const wq_h = bw_q.sliceAs(u32, N * words_per_row).?;
            const ws_h = bw_s.sliceAs(u16, N * ng64).?;
            const wb_h = bw_b.sliceAs(u16, N * ng64).?;

            for (x_h) |*v| v.* = qs.f32ToBf16(randUniform(&st, -1.0, 1.0));
            for (wq_h) |*w| {
                w.* = lcgNext(&st);
            }
            for (ws_h) |*s| s.* = qs.f32ToBf16(randUniform(&st, 0.004, scale_hi));
            for (wb_h) |*b| b.* = qs.f32ToBf16(randUniform(&st, -0.45, 0.45));

            const tx = try bx.asTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
            const tw_q = try bw_q.asTensor(&.{ @intCast(N), @intCast(words_per_row) }, .uint32);
            const tw_s = try bw_s.asTensor(&.{ @intCast(N), @intCast(ng64) }, .bfloat16);
            const tw_b = try bw_b.asTensor(&.{ @intCast(N), @intCast(ng64) }, .bfloat16);
            const ty_fus = try by_fus.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
            const ty_fus_det = try by_fus_det.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
            const ty_prod = try by_prod.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

            const fus_params: nax_bf16.NaxBf16GemmParams = .{ .m_dim = sh.m, .n_dim = sh.n, .k_dim = sh.k };
            const geom = nax_bf16.launchGeometry(cs.graph.single.matmul.tile_config, sh.m, sh.n);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();

            inline for (.{ ty_fus, ty_fus_det }) |dst| {
                try enc.bindPipeline(tt, pso);
                try enc.setTensorReadOnly(tx, fusionBufSlot(cs.graph.single, "x_in"));
                try enc.setTensorReadOnly(tw_q, fusionBufSlot(cs.graph.single, "w_q"));
                try enc.setTensorReadOnly(tw_s, fusionBufSlot(cs.graph.single, "w_scales"));
                try enc.setTensorReadOnly(tw_b, fusionBufSlot(cs.graph.single, "w_biases"));
                try enc.setTensor(dst, fusionBufSlot(cs.graph.single, "y_out"));
                try enc.setValue(nax_bf16.NaxBf16GemmParams, &fus_params, fusionParamsSlot(cs.graph.single));
                try enc.launchThreadgroups(tt, .{ geom.grid_x, geom.grid_y, geom.grid_z }, .{ geom.tg_x, geom.tg_y, geom.tg_z });
            }

            if (cs.bits == 4) {
                const prod_params: ProdGemmParams = .{ .M = sh.m, .N = sh.n, .K = sh.k, .swizzle_log = 0 };
                const prod_tm = (sh.m + 63) / 64;
                const prod_tn = (sh.n + 63) / 64;
                try enc.bindPipeline(tt, pso_prod_q4);
                try enc.setTensorReadOnly(tx, 0);
                try enc.setTensorReadOnly(tw_q, 1);
                try enc.setTensorReadOnly(tw_s, 2);
                try enc.setTensorReadOnly(tw_b, 3);
                try enc.setTensor(ty_prod, 4);
                try enc.setValue(ProdGemmParams, &prod_params, 5);
                try enc.launchThreadgroups(tt, .{ prod_tm, prod_tn, 1 }, .{ 128, 1, 1 });
            }

            enc.end();
            _ = try cb.commitAndWait();

            const got_fus = by_fus.sliceAs(u16, M * N).?;
            const got_det = by_fus_det.sliceAs(u16, M * N).?;
            const got_prod = by_prod.sliceAs(u16, M * N).?;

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
        }
    }

    // Empty-shape & non-multiple-of-64 K safety: early-return without touching output buffer.
    {
        var bx = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer bx.deinit();
        var bw_q = try qs.Buffer.alloc(ctx.dev, 64 * 4);
        defer bw_q.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer bw_s.deinit();
        var bw_b = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer bw_b.deinit();
        var by = try qs.Buffer.alloc(ctx.dev, 16 * 2);
        defer by.deinit();

        const tx = try bx.asTensor(&.{ 1, 64 }, .bfloat16);
        const tw_q = try bw_q.asTensor(&.{ 1, 64 }, .uint32);
        const tw_s = try bw_s.asTensor(&.{ 1, 64 }, .bfloat16);
        const tw_b = try bw_b.asTensor(&.{ 1, 64 }, .bfloat16);
        const ty = try by.asTensor(&.{ 4, 4 }, .bfloat16);
        const out_h = by.sliceAs(u16, 16).?;
        const sentinel: u16 = qs.f32ToBf16(-37.5);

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
                try enc.setTensorReadOnly(tx, fusionBufSlot(cs.graph.single, "x_in"));
                try enc.setTensorReadOnly(tw_q, fusionBufSlot(cs.graph.single, "w_q"));
                try enc.setTensorReadOnly(tw_s, fusionBufSlot(cs.graph.single, "w_scales"));
                try enc.setTensorReadOnly(tw_b, fusionBufSlot(cs.graph.single, "w_biases"));
                try enc.setTensor(ty, fusionBufSlot(cs.graph.single, "y_out"));
                try enc.setValue(nax_bf16.NaxBf16GemmParams, &empty_p, fusionParamsSlot(cs.graph.single));
                try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
                for (out_h) |v| try std.testing.expectEqual(sentinel, v);
            }
        }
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
    var st: u64 = 0xE911_06AE_B4F1;

    // 1. Dense BF16 NT + ResidualAdd and Dense BF16 NT + BiasAdd.
    for (shapes) |sh| {
        const M: usize = sh.m;
        const N: usize = sh.n;
        const K: usize = sh.k;

        var bx = try qs.Buffer.alloc(ctx.dev, M * K * 2);
        defer bx.deinit();
        var bw = try qs.Buffer.alloc(ctx.dev, N * K * 2);
        defer bw.deinit();
        var bres = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer bres.deinit();
        var bbias = try qs.Buffer.alloc(ctx.dev, N * 2);
        defer bbias.deinit();
        var by_res = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_res.deinit();
        var by_res_det = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_res_det.deinit();
        var by_bias = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_bias.deinit();
        var by_bias_det = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_bias_det.deinit();

        const x_h = bx.sliceAs(u16, M * K).?;
        const w_h = bw.sliceAs(u16, N * K).?;
        const res_h = bres.sliceAs(u16, M * N).?;
        const bias_h = bbias.sliceAs(u16, N).?;

        for (x_h) |*v| v.* = qs.f32ToBf16(randUniform(&st, -1.0, 1.0));
        for (w_h) |*v| v.* = qs.f32ToBf16(randUniform(&st, -0.5, 0.5));
        for (res_h) |*v| v.* = qs.f32ToBf16(randUniform(&st, -2.0, 2.0));
        for (bias_h) |*v| v.* = qs.f32ToBf16(randUniform(&st, -1.5, 1.5));

        const tx = try bx.asTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
        const tw = try bw.asTensor(&.{ @intCast(N), @intCast(K) }, .bfloat16);
        const tres = try bres.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const tbias = try bbias.asTensor(&.{@intCast(N)}, .bfloat16);
        const ty_res = try by_res.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_res_det = try by_res_det.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_bias = try by_bias.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_bias_det = try by_bias_det.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        const params: nax_bf16.NaxBf16GemmParams = .{ .m_dim = sh.m, .n_dim = sh.n, .k_dim = sh.k };
        const geom_res = nax_bf16.launchGeometry(nax_bf16.graph_gemm_nt_residual_bf16.single.matmul.tile_config, sh.m, sh.n);
        const geom_bias = nax_bf16.launchGeometry(nax_bf16.graph_gemm_nt_bias_bf16.single.matmul.tile_config, sh.m, sh.n);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        inline for (.{ ty_res, ty_res_det }) |dst| {
            try enc.bindPipeline(tt, pso_nt_res);
            try enc.setTensorReadOnly(tx, fusionBufSlot(nax_bf16.graph_gemm_nt_residual_bf16.single, "x_in"));
            try enc.setTensorReadOnly(tw, fusionBufSlot(nax_bf16.graph_gemm_nt_residual_bf16.single, "w_in"));
            try enc.setTensorReadOnly(tres, fusionBufSlot(nax_bf16.graph_gemm_nt_residual_bf16.single, "residual"));
            try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_gemm_nt_residual_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &params, fusionParamsSlot(nax_bf16.graph_gemm_nt_residual_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom_res.grid_x, geom_res.grid_y, geom_res.grid_z }, .{ geom_res.tg_x, geom_res.tg_y, geom_res.tg_z });
        }
        inline for (.{ ty_bias, ty_bias_det }) |dst| {
            try enc.bindPipeline(tt, pso_nt_bias);
            try enc.setTensorReadOnly(tx, fusionBufSlot(nax_bf16.graph_gemm_nt_bias_bf16.single, "x_in"));
            try enc.setTensorReadOnly(tw, fusionBufSlot(nax_bf16.graph_gemm_nt_bias_bf16.single, "w_in"));
            try enc.setTensorReadOnly(tbias, fusionBufSlot(nax_bf16.graph_gemm_nt_bias_bf16.single, "bias"));
            try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_gemm_nt_bias_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &params, fusionParamsSlot(nax_bf16.graph_gemm_nt_bias_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom_bias.grid_x, geom_bias.grid_y, geom_bias.grid_z }, .{ geom_bias.tg_x, geom_bias.tg_y, geom_bias.tg_z });
        }
        enc.end();
        _ = try cb.commitAndWait();

        const got_res = by_res.sliceAs(u16, M * N).?;
        const got_res_det = by_res_det.sliceAs(u16, M * N).?;
        const got_bias = by_bias.sliceAs(u16, M * N).?;
        const got_bias_det = by_bias_det.sliceAs(u16, M * N).?;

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
    }

    // 2. MLX Affine Q4_G64 + ResidualAdd and MLX Affine Q4_G64 + SiLU (cross-axis weight + store swap).
    for (shapes) |sh| {
        const M: usize = sh.m;
        const N: usize = sh.n;
        const K: usize = sh.k;
        const words_per_row: usize = K / 8;
        const ng64: usize = K / 64;

        var bx = try qs.Buffer.alloc(ctx.dev, M * K * 2);
        defer bx.deinit();
        var bw_q = try qs.Buffer.alloc(ctx.dev, N * words_per_row * 4);
        defer bw_q.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, N * ng64 * 2);
        defer bw_s.deinit();
        var bw_b = try qs.Buffer.alloc(ctx.dev, N * ng64 * 2);
        defer bw_b.deinit();
        var bres = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer bres.deinit();

        var by_res = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_res.deinit();
        var by_res_det = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_res_det.deinit();
        var by_silu = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_silu.deinit();
        var by_silu_det = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_silu_det.deinit();

        const x_h = bx.sliceAs(u16, M * K).?;
        const wq_h = bw_q.sliceAs(u32, N * words_per_row).?;
        const ws_h = bw_s.sliceAs(u16, N * ng64).?;
        const wb_h = bw_b.sliceAs(u16, N * ng64).?;
        const res_h = bres.sliceAs(u16, M * N).?;

        for (x_h) |*v| v.* = qs.f32ToBf16(randUniform(&st, -1.0, 1.0));
        for (wq_h) |*w| w.* = lcgNext(&st);
        for (ws_h) |*s| s.* = qs.f32ToBf16(randUniform(&st, 0.004, 0.16));
        for (wb_h) |*b| b.* = qs.f32ToBf16(randUniform(&st, -0.45, 0.45));
        for (res_h) |*v| v.* = qs.f32ToBf16(randUniform(&st, -2.0, 2.0));

        const tx = try bx.asTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
        const tw_q = try bw_q.asTensor(&.{ @intCast(N), @intCast(words_per_row) }, .uint32);
        const tw_s = try bw_s.asTensor(&.{ @intCast(N), @intCast(ng64) }, .bfloat16);
        const tw_b = try bw_b.asTensor(&.{ @intCast(N), @intCast(ng64) }, .bfloat16);
        const tres = try bres.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_res = try by_res.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_res_det = try by_res_det.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_silu = try by_silu.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_silu_det = try by_silu_det.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        const params: nax_bf16.NaxBf16GemmParams = .{ .m_dim = sh.m, .n_dim = sh.n, .k_dim = sh.k };
        const geom_res = nax_bf16.launchGeometry(nax_bf16.graph_gemm_q4_g64_residual_bf16.single.matmul.tile_config, sh.m, sh.n);
        const geom_silu = nax_bf16.launchGeometry(nax_bf16.graph_gemm_q4_g64_silu_bf16.single.matmul.tile_config, sh.m, sh.n);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        inline for (.{ ty_res, ty_res_det }) |dst| {
            try enc.bindPipeline(tt, pso_q4_res);
            try enc.setTensorReadOnly(tx, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "x_in"));
            try enc.setTensorReadOnly(tw_q, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "w_q"));
            try enc.setTensorReadOnly(tw_s, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "w_scales"));
            try enc.setTensorReadOnly(tw_b, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "w_biases"));
            try enc.setTensorReadOnly(tres, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "residual"));
            try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &params, fusionParamsSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom_res.grid_x, geom_res.grid_y, geom_res.grid_z }, .{ geom_res.tg_x, geom_res.tg_y, geom_res.tg_z });
        }
        inline for (.{ ty_silu, ty_silu_det }) |dst| {
            try enc.bindPipeline(tt, pso_q4_silu);
            try enc.setTensorReadOnly(tx, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single, "x_in"));
            try enc.setTensorReadOnly(tw_q, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single, "w_q"));
            try enc.setTensorReadOnly(tw_s, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single, "w_scales"));
            try enc.setTensorReadOnly(tw_b, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single, "w_biases"));
            try enc.setTensor(dst, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &params, fusionParamsSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single));
            try enc.launchThreadgroups(tt, .{ geom_silu.grid_x, geom_silu.grid_y, geom_silu.grid_z }, .{ geom_silu.tg_x, geom_silu.tg_y, geom_silu.tg_z });
        }
        enc.end();
        _ = try cb.commitAndWait();

        const got_res = by_res.sliceAs(u16, M * N).?;
        const got_res_det = by_res_det.sliceAs(u16, M * N).?;
        const got_silu = by_silu.sliceAs(u16, M * N).?;
        const got_silu_det = by_silu_det.sliceAs(u16, M * N).?;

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
    }

    // 3. Empty-shape & invalid-K early return across all 4 composed graphs.
    {
        var bx = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer bx.deinit();
        var bw = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer bw.deinit();
        var bw_q = try qs.Buffer.alloc(ctx.dev, 64 * 4);
        defer bw_q.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer bw_s.deinit();
        var bw_b = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer bw_b.deinit();
        var bres = try qs.Buffer.alloc(ctx.dev, 16 * 2);
        defer bres.deinit();
        var bbias = try qs.Buffer.alloc(ctx.dev, 16 * 2);
        defer bbias.deinit();
        var by = try qs.Buffer.alloc(ctx.dev, 16 * 2);
        defer by.deinit();

        const tx = try bx.asTensor(&.{ 1, 64 }, .bfloat16);
        const tw = try bw.asTensor(&.{ 1, 64 }, .bfloat16);
        const tw_q = try bw_q.asTensor(&.{ 1, 64 }, .uint32);
        const tw_s = try bw_s.asTensor(&.{ 1, 64 }, .bfloat16);
        const tw_b = try bw_b.asTensor(&.{ 1, 64 }, .bfloat16);
        const tres = try bres.asTensor(&.{ 4, 4 }, .bfloat16);
        const tbias = try bbias.asTensor(&.{16}, .bfloat16);
        const ty = try by.asTensor(&.{ 4, 4 }, .bfloat16);
        const out_h = by.sliceAs(u16, 16).?;
        const sentinel: u16 = qs.f32ToBf16(-51.25);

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
            try enc.setTensorReadOnly(tx, fusionBufSlot(nax_bf16.graph_gemm_nt_residual_bf16.single, "x_in"));
            try enc.setTensorReadOnly(tw, fusionBufSlot(nax_bf16.graph_gemm_nt_residual_bf16.single, "w_in"));
            try enc.setTensorReadOnly(tres, fusionBufSlot(nax_bf16.graph_gemm_nt_residual_bf16.single, "residual"));
            try enc.setTensor(ty, fusionBufSlot(nax_bf16.graph_gemm_nt_residual_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &ep, fusionParamsSlot(nax_bf16.graph_gemm_nt_residual_bf16.single));
            try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            for (out_h) |v| try std.testing.expectEqual(sentinel, v);

            @memset(out_h, sentinel);
            var cb2 = try ctx.beginCommandBuffer(true);
            var enc2 = try cb2.beginCompute();
            try enc2.bindPipeline(tt, pso_nt_bias);
            try enc2.setTensorReadOnly(tx, fusionBufSlot(nax_bf16.graph_gemm_nt_bias_bf16.single, "x_in"));
            try enc2.setTensorReadOnly(tw, fusionBufSlot(nax_bf16.graph_gemm_nt_bias_bf16.single, "w_in"));
            try enc2.setTensorReadOnly(tbias, fusionBufSlot(nax_bf16.graph_gemm_nt_bias_bf16.single, "bias"));
            try enc2.setTensor(ty, fusionBufSlot(nax_bf16.graph_gemm_nt_bias_bf16.single, "y_out"));
            try enc2.setValue(nax_bf16.NaxBf16GemmParams, &ep, fusionParamsSlot(nax_bf16.graph_gemm_nt_bias_bf16.single));
            try enc2.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc2.end();
            _ = try cb2.commitAndWait();
            for (out_h) |v| try std.testing.expectEqual(sentinel, v);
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
            try enc.setTensorReadOnly(tx, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "x_in"));
            try enc.setTensorReadOnly(tw_q, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "w_q"));
            try enc.setTensorReadOnly(tw_s, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "w_scales"));
            try enc.setTensorReadOnly(tw_b, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "w_biases"));
            try enc.setTensorReadOnly(tres, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "residual"));
            try enc.setTensor(ty, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single, "y_out"));
            try enc.setValue(nax_bf16.NaxBf16GemmParams, &ep, fusionParamsSlot(nax_bf16.graph_gemm_q4_g64_residual_bf16.single));
            try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            for (out_h) |v| try std.testing.expectEqual(sentinel, v);

            @memset(out_h, sentinel);
            var cb2 = try ctx.beginCommandBuffer(true);
            var enc2 = try cb2.beginCompute();
            try enc2.bindPipeline(tt, pso_q4_silu);
            try enc2.setTensorReadOnly(tx, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single, "x_in"));
            try enc2.setTensorReadOnly(tw_q, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single, "w_q"));
            try enc2.setTensorReadOnly(tw_s, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single, "w_scales"));
            try enc2.setTensorReadOnly(tw_b, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single, "w_biases"));
            try enc2.setTensor(ty, fusionBufSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single, "y_out"));
            try enc2.setValue(nax_bf16.NaxBf16GemmParams, &ep, fusionParamsSlot(nax_bf16.graph_gemm_q4_g64_silu_bf16.single));
            try enc2.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc2.end();
            _ = try cb2.commitAndWait();
            for (out_h) |v| try std.testing.expectEqual(sentinel, v);
        }
    }
}
