//! quickgroup-fusion device-mode smoke, NAX fused GEMMs and PR 1b class-A rows.
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_operands");
const common = @import("common.zig");
const requireNax = common.requireNax;
const fusionBufSlot = common.fusionBufSlot;
const fusionParamsSlot = common.fusionParamsSlot;

fn fwht256Ref(v: *[256]f32) void {
    var step: usize = 1;
    while (step < 256) : (step <<= 1) {
        var i: usize = 0;
        while (i < 256) : (i += step * 2) {
            for (0..step) |j| {
                const a = v[i + j];
                const b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    const inv: f32 = @bitCast(@as(u32, 0x3D800000));
    for (v) |*x| x.* *= inv;
}

fn rneClampI8(x: f32) i8 {
    const lower = @floor(x);
    const frac = x - lower;
    const base_i: i32 = @intFromFloat(lower);
    const rne_i: i32 = if (frac > 0.5 or (frac == 0.5 and (@mod(base_i, 2) != 0))) base_i + 1 else base_i;
    return @intCast(std.math.clamp(rne_i, -127, 127));
}

fn bf16MidpointSlack(v_f32: f32, err_f32: f64) f64 {
    const rounded: f64 = qs.bf16ToF32(qs.f32ToBf16(v_f32));
    const half_ulp: f64 = 0.5 * @as(f64, test_operands.BF16_1ULP_REL) * @abs(rounded);
    const dist_to_mid: f64 = @abs(half_ulp - @abs(@as(f64, v_f32) - rounded));
    return if (dist_to_mid <= err_f32) @as(f64, test_operands.BF16_1ULP_REL) * @abs(rounded) else 0.0;
}

test "gpu: quickgroup-fusion device-mode smoke (MapCore identity/scaled + RopeCore empty slot)" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0xF052_1A00 });
    defer case.deinit();

    // Math mode comes directly from each generated matrix entry (`pipelineMathMode(math_order, group)`).
    const pso_id = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.smoke_map_identity_metal_fn,
        .msl_source = fusion_gen.smoke_map_identity_metal_msl,
        .math_mode = fusion_gen.smoke_map_identity_metal_math_mode,
    });
    const pso_sc = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.smoke_map_scaled_metal_fn,
        .msl_source = fusion_gen.smoke_map_scaled_metal_msl,
        .math_mode = fusion_gen.smoke_map_scaled_metal_math_mode,
    });
    const pso_rope = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.smoke_rope_empty_metal_fn,
        .msl_source = fusion_gen.smoke_rope_empty_metal_msl,
        .math_mode = fusion_gen.smoke_rope_empty_metal_math_mode,
    });
    try std.testing.expectEqual(qs.types.MathMode.fast, pso_id.math_mode);
    try std.testing.expectEqual(qs.types.MathMode.fast, pso_sc.math_mode);
    try std.testing.expectEqual(qs.types.MathMode.fast, pso_rope.math_mode);

    // Non-multiple-of-64 count exercises threadgroup tail predication (`idx >= total_elems`).
    const d = try case.dims(.{ .N = 1000 });
    const n: usize = @intCast(d.N);
    var rng = test_operands.Rng.init(0xF052_1A01);
    const x_host = try std.testing.allocator.alloc(u16, n);
    defer std.testing.allocator.free(x_host);
    for (x_host, 0..) |*v, i| {
        v.* = switch (i) {
            0 => 0x0000, // +0.0
            1 => 0x8000, // -0.0 (preserved by identity; tests signed-zero fidelity)
            2 => 0x0001, // smallest positive bf16 subnormal (FP32 FTZ on Apple GPU mul)
            3 => 0x8001, // smallest negative bf16 subnormal (FP32 FTZ on Apple GPU mul)
            else => qs.f32ToBf16(rng.nextUnitF32() * 16.0),
        };
    }

    const x_op = try case.input("x_in", .bfloat16, &.{d.N}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = x_host },
    });
    const y_id = try case.output("y_id", .bfloat16, &.{d.N}, .{ .layout = .packed_no_contract });
    const y_sc = try case.output("y_sc", .bfloat16, &.{d.N}, .{ .layout = .packed_no_contract });
    const y_rope = try case.output("y_rope", .bfloat16, &.{d.N}, .{ .layout = .packed_no_contract });

    const p_id: g.SmokeMapIdentityParams = .{ .total_elems = @intCast(n) };
    const scale: f32 = 1.75;
    const p_sc: g.SmokeMapScaledParams = .{ .total_elems = @intCast(n), .scale = scale };
    const p_rope: g.SmokeRopeEmptyParams = .{ .total_elems = @intCast(n) };

    const tt = qs.op_contract.mintTestTicket();
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();

    // 1. Identity MapCore (empty chains): buffer & Params slots derived from RootAbiLayout.
    try enc.bindPipeline(tt, pso_id);
    try enc.setTensorReadOnly(x_op.tensor, fusionBufSlot(g.graph_smoke_map_identity.single, "x_in"));
    try enc.setTensor(y_id.tensor, fusionBufSlot(g.graph_smoke_map_identity.single, "out_buf"));
    try enc.setValue(g.SmokeMapIdentityParams, &p_id, fusionParamsSlot(g.graph_smoke_map_identity.single));
    try enc.launchThreadgroups(tt, .{ @intCast((n + 63) / 64), 1, 1 }, .{ 64, 1, 1 });

    // 2. Chained ScaleF32Hook <- Bf16ElemLoader MapCore.
    try enc.bindPipeline(tt, pso_sc);
    try enc.setTensorReadOnly(x_op.tensor, fusionBufSlot(g.graph_smoke_map_scaled.single, "x_in"));
    try enc.setTensor(y_sc.tensor, fusionBufSlot(g.graph_smoke_map_scaled.single, "out_buf"));
    try enc.setValue(g.SmokeMapScaledParams, &p_sc, fusionParamsSlot(g.graph_smoke_map_scaled.single));
    try enc.launchThreadgroups(tt, .{ @intCast((n + 63) / 64), 1, 1 }, .{ 64, 1, 1 });

    // 3. RopeCore with empty optional `.epilogue = null` slot.
    try enc.bindPipeline(tt, pso_rope);
    try enc.setTensorReadOnly(x_op.tensor, fusionBufSlot(g.graph_smoke_rope_empty.single, "q_in"));
    try enc.setTensor(y_rope.tensor, fusionBufSlot(g.graph_smoke_rope_empty.single, "q_out"));
    try enc.setValue(g.SmokeRopeEmptyParams, &p_rope, fusionParamsSlot(g.graph_smoke_rope_empty.single));
    try enc.launchThreadgroups(tt, .{ @intCast((n + 63) / 64), 1, 1 }, .{ 64, 1, 1 });

    enc.end();
    _ = try cb.commitAndWait();

    // Verify 0-ULP bit-for-bit parity on all three generated kernels.
    try y_id.expectEqual(u16, x_host);
    try y_rope.expectEqual(u16, x_host);

    // Normal values (indices >= 4) and +/-0.0 match CPU RNE bit-for-bit.
    // Inputs 2 and 3 are BF16 subnormals (0x0001 / 0x8001) whose FP32 multiply follows the probed GPU mode:
    // `.ftz` flushes to 0x0000; `.ieee_subnormals` keeps exact IEEE RNE (`0x0001 * 1.75 -> 0x0002`, `0x8001 * 1.75 -> 0x8002`).
    const fp32_mode = try common.probeFp32SubnormalMode(&ctx, qs.op_contract.mintTestTicket());
    const want_sc = try std.testing.allocator.alloc(u16, n);
    defer std.testing.allocator.free(want_sc);
    for (0..n) |i| {
        want_sc[i] = if (fp32_mode == .ftz and (i == 2 or i == 3))
            0x0000
        else
            qs.f32ToBf16(qs.bf16ToF32(x_host[i]) * scale);
    }
    try y_sc.expectUlp(u16, want_sc, 0);
    // Exact signed-zero / subnormal check on indices 0..3 and normal elements 4..n.
    const got_sc = try y_sc.logical(u16);
    try std.testing.expectEqual(@as(u16, 0x0000), got_sc[0]);
    try std.testing.expectEqual(@as(u16, 0x8000), got_sc[1]);
    try std.testing.expectEqual(want_sc[2], got_sc[2]);
    if (fp32_mode == .ieee_subnormals) {
        try std.testing.expectEqual(want_sc[3], got_sc[3]);
    }
    try std.testing.expectEqualSlices(u16, want_sc[4..], got_sc[4..]);
    try case.finish();
}

test "gpu: quickgroup-fusion NAX fused GEMMs (LIN-04 B256F, B/R, Split-K=2 + MOE-11 SwiGLU/FWHT256/Quant)" {
    const g = @import("quickgroup_nax_int8").graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "quickgroup-fusion NAX fused GEMMs");

    const pso_b256f = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_b256f_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_b256f_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_b256f_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX b256f compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_b256f_128x64 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_b256f_128x64_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_b256f_128x64_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_b256f_128x64_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX b256f 128x64 compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_br = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_br_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_br_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_br_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX b/r compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_sk1 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_b256f_splitk2_s1_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_b256f_splitk2_s1_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_b256f_splitk2_s1_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX splitk s1 compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_sk2 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_b256f_splitk2_s2_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_b256f_splitk2_s2_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_b256f_splitk2_s2_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX splitk s2 compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_moe11 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_swiglu_fwht_quant_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_swiglu_fwht_quant_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_swiglu_fwht_quant_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX moe11 compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    // Verify Metal 4.0 NAX PSO occupancy, SIMD width, and compiled D4 math mode (`.mlx_safe` / MTLMathModeSafe + contraction ON).
    try std.testing.expectEqual(@as(u32, 32), pso_b256f.simd_width);
    try std.testing.expect(pso_b256f.max_tg_threads >= 256);
    try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso_b256f.math_mode);
    try std.testing.expectEqual(@as(u32, 32), pso_b256f_128x64.simd_width);
    try std.testing.expect(pso_b256f_128x64.max_tg_threads >= 256);
    try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso_b256f_128x64.math_mode);
    try std.testing.expectEqual(@as(u32, 32), pso_br.simd_width);
    try std.testing.expect(pso_br.max_tg_threads >= 256);
    try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso_br.math_mode);
    try std.testing.expectEqual(@as(u32, 32), pso_sk1.simd_width);
    try std.testing.expect(pso_sk1.max_tg_threads >= 256);
    try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso_sk1.math_mode);
    try std.testing.expectEqual(@as(u32, 32), pso_sk2.simd_width);
    try std.testing.expect(pso_sk2.max_tg_threads >= 64);
    try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso_sk2.math_mode);
    try std.testing.expectEqual(@as(u32, 32), pso_moe11.simd_width);
    try std.testing.expect(pso_moe11.max_tg_threads >= 256);
    try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso_moe11.math_mode);

    // ── 1 & 2: LIN-04 B256F (WROW=0) and B/R (WROW=1) with non-tile-multiple M=96, N=192, K=1024 ──
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0xF054_0A11 });
        defer case.deinit();

        const d = try case.dims(.{ .M = 96, .N = 192, .K = 1024, .FG = 256, .NB = 4 });
        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);
        const FG: usize = @intCast(d.FG);
        const NB: usize = @intCast(d.NB);

        const x_q = try case.input("x_q", .int8, &.{ d.M, d.K }, .{ .layout = .packed_no_contract });
        const w_q = try case.input("w_q", .int8, &.{ d.N, d.K }, .{ .layout = .packed_no_contract });

        var s_rng = test_operands.Rng.init(0xF054_0A12);
        const xs_host = try std.testing.allocator.alloc(f32, NB * M);
        defer std.testing.allocator.free(xs_host);
        for (xs_host) |*v| v.* = 0.002 + (s_rng.nextUnitF32() + 1.0) * 0.019;
        const ws_host = try std.testing.allocator.alloc(f32, NB * N);
        defer std.testing.allocator.free(ws_host);
        for (ws_host) |*v| v.* = 0.002 + (s_rng.nextUnitF32() + 1.0) * 0.019;
        const wsr_host = try std.testing.allocator.alloc(f32, N);
        defer std.testing.allocator.free(wsr_host);
        for (wsr_host) |*v| v.* = 0.002 + (s_rng.nextUnitF32() + 1.0) * 0.019;

        const x_s = try case.input("x_s", .float32, &.{ d.NB, d.M }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs_host },
        });
        const w_s = try case.input("w_s", .float32, &.{ d.NB, d.N }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = ws_host },
        });
        const w_sr = try case.input("w_sr", .float32, &.{d.N}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = wsr_host },
        });
        const y_b256f = try case.output("y_b256f", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
        const y_b256f_128x64 = try case.output("y_b256f_128x64", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
        const y_br = try case.output("y_br", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });

        const p1: g.NaxGemmI8B256fBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const p1_128x64: g.NaxGemmI8B256f128x64Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const p2: g.NaxGemmI8BrBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_b256f);
        try enc.setTensorReadOnly(x_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "x_q"));
        try enc.setTensorReadOnly(w_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "w_q"));
        try enc.setTensorReadOnly(x_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "x_s"));
        try enc.setTensorReadOnly(w_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "w_s"));
        try enc.setTensor(y_b256f.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8B256fBf16Params, &p1, fusionParamsSlot(g.graph_nax_gemm_i8_b256f_bf16.single));
        const lin04_tiles = ((M + 63) / 64) * ((N + 127) / 128);
        try enc.launchThreadgroups(tt, .{ @intCast(lin04_tiles), 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_b256f_128x64);
        try enc.setTensorReadOnly(x_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "x_q"));
        try enc.setTensorReadOnly(w_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "w_q"));
        try enc.setTensorReadOnly(x_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "x_s"));
        try enc.setTensorReadOnly(w_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "w_s"));
        try enc.setTensor(y_b256f_128x64.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8B256f128x64Bf16Params, &p1_128x64, fusionParamsSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single));
        const lin04_128x64_tiles = ((M + 127) / 128) * ((N + 63) / 64);
        try enc.launchThreadgroups(tt, .{ @intCast(lin04_128x64_tiles), 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_br);
        try enc.setTensorReadOnly(x_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "x_q"));
        try enc.setTensorReadOnly(w_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "w_q"));
        try enc.setTensorReadOnly(x_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "x_s"));
        try enc.setTensorReadOnly(w_sr.tensor, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "w_s"));
        try enc.setTensor(y_br.tensor, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8BrBf16Params, &p2, fusionParamsSlot(g.graph_nax_gemm_i8_br_bf16.single));
        try enc.launchThreadgroups(tt, .{ @intCast(lin04_tiles), 1, 1 }, .{ 256, 1, 1 });

        enc.end();
        _ = try cb.commitAndWait();

        const xq = try x_q.logical(i8);
        const wq = try w_q.logical(i8);
        const want_b256f = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(want_b256f);
        const want_br = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(want_br);
        for (0..M) |m| {
            for (0..N) |n| {
                var acc_b256f: f32 = 0.0;
                var acc_br: f32 = 0.0;
                for (0..NB) |blk| {
                    var dot: i32 = 0;
                    const k0 = blk * FG;
                    for (0..FG) |kk| {
                        dot += @as(i32, xq[m * K + k0 + kk]) * @as(i32, wq[n * K + k0 + kk]);
                    }
                    const dot_f: f32 = @floatFromInt(dot);
                    acc_b256f = @mulAdd(f32, dot_f, xs_host[blk * M + m] * ws_host[blk * N + n], acc_b256f);
                    acc_br = @mulAdd(f32, dot_f, xs_host[blk * M + m], acc_br);
                }
                want_b256f[m * N + n] = qs.f32ToBf16(acc_b256f);
                want_br[m * N + n] = qs.f32ToBf16(acc_br * wsr_host[n]);
            }
        }
        try y_b256f.expectEqual(u16, want_b256f);
        try y_b256f_128x64.expectSameAs(u16, y_b256f);
        try y_b256f_128x64.expectEqual(u16, want_b256f);
        try y_br.expectEqual(u16, want_br);
        try case.finish();
    }

    // ── 3: LIN-04 X7 TwoStage Split-K=2 (M=96, N=192, K=2048 -> Stage 1 partials -> Stage 2 reduce) ──
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0xF054_0B11 });
        defer case.deinit();

        const d = try case.dims(.{ .M = 96, .N = 192, .K = 2048, .FG = 256, .SPLIT = 2, .NB = 8, .NB_S = 4 });
        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);
        const FG: usize = @intCast(d.FG);
        const SPLIT: usize = @intCast(d.SPLIT);
        const NB: usize = @intCast(d.NB);
        const NB_S: usize = @intCast(d.NB_S);

        const x_q = try case.input("x_q", .int8, &.{ d.M, d.K }, .{ .layout = .packed_no_contract });
        const w_q = try case.input("w_q", .int8, &.{ d.N, d.K }, .{ .layout = .packed_no_contract });
        var s_rng = test_operands.Rng.init(0xF054_0B12);
        const xs_host = try std.testing.allocator.alloc(f32, NB * M);
        defer std.testing.allocator.free(xs_host);
        for (xs_host) |*v| v.* = 0.002 + (s_rng.nextUnitF32() + 1.0) * 0.019;
        const ws_host = try std.testing.allocator.alloc(f32, NB * N);
        defer std.testing.allocator.free(ws_host);
        for (ws_host) |*v| v.* = 0.002 + (s_rng.nextUnitF32() + 1.0) * 0.019;

        const x_s = try case.input("x_s", .float32, &.{ d.NB, d.M }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs_host },
        });
        const w_s = try case.input("w_s", .float32, &.{ d.NB, d.N }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = ws_host },
        });
        const y_part = try case.output("y_part", .float32, &.{ @intCast(SPLIT * M), d.N }, .{ .layout = .packed_no_contract });
        const y_out = try case.output("y_out", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });

        const s1 = g.graph_nax_gemm_i8_b256f_splitk2.two_stage.stage1;
        const s2 = g.graph_nax_gemm_i8_b256f_splitk2.two_stage.stage2;
        const ps1: g.NaxGemmI8B256fSplitK2S1Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const ps2: g.NaxGemmI8B256fSplitK2S2Params = .{ .total_elems = @intCast(M * N), .split_k = @intCast(SPLIT) };

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_sk1);
        try enc.setTensorReadOnly(x_q.tensor, fusionBufSlot(s1, "x_q"));
        try enc.setTensorReadOnly(w_q.tensor, fusionBufSlot(s1, "w_q"));
        try enc.setTensorReadOnly(x_s.tensor, fusionBufSlot(s1, "x_s"));
        try enc.setTensorReadOnly(w_s.tensor, fusionBufSlot(s1, "w_s"));
        try enc.setTensor(y_part.tensor, fusionBufSlot(s1, "y_part"));
        try enc.setValue(g.NaxGemmI8B256fSplitK2S1Params, &ps1, fusionParamsSlot(s1));
        const sk_tiles = ((M + 63) / 64) * ((N + 127) / 128) * SPLIT;
        try enc.launchThreadgroups(tt, .{ @intCast(sk_tiles), 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_sk2);
        try enc.setTensorReadOnly(y_part.tensor, fusionBufSlot(s2, "part_in"));
        try enc.setTensor(y_out.tensor, fusionBufSlot(s2, "out_buf"));
        try enc.setValue(g.NaxGemmI8B256fSplitK2S2Params, &ps2, fusionParamsSlot(s2));
        try enc.launchThreadgroups(tt, .{ @intCast((M * N + 63) / 64), 1, 1 }, .{ 64, 1, 1 });

        enc.end();
        _ = try cb.commitAndWait();

        const xq = try x_q.logical(i8);
        const wq = try w_q.logical(i8);
        const want_part = try std.testing.allocator.alloc(f32, SPLIT * M * N);
        defer std.testing.allocator.free(want_part);
        const want_sk = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(want_sk);
        for (0..M) |m| {
            for (0..N) |n| {
                var p0: f32 = 0.0;
                var p1_acc: f32 = 0.0;
                for (0..NB_S) |blk| {
                    var d0: i32 = 0;
                    var d1: i32 = 0;
                    const k0 = blk * FG;
                    const k1 = (NB_S + blk) * FG;
                    for (0..FG) |kk| {
                        d0 += @as(i32, xq[m * K + k0 + kk]) * @as(i32, wq[n * K + k0 + kk]);
                        d1 += @as(i32, xq[m * K + k1 + kk]) * @as(i32, wq[n * K + k1 + kk]);
                    }
                    p0 = @mulAdd(f32, @as(f32, @floatFromInt(d0)), xs_host[blk * M + m] * ws_host[blk * N + n], p0);
                    p1_acc = @mulAdd(f32, @as(f32, @floatFromInt(d1)), xs_host[(NB_S + blk) * M + m] * ws_host[(NB_S + blk) * N + n], p1_acc);
                }
                want_part[0 * M * N + m * N + n] = p0;
                want_part[1 * M * N + m * N + n] = p1_acc;
                want_sk[m * N + n] = qs.f32ToBf16(p0 + p1_acc);
            }
        }
        try y_part.expectEqual(f32, want_part);
        try y_out.expectEqual(u16, want_sk);
        try case.finish();
    }

    // ── 4: MOE-11 Paired Gate/Up + B256F fold + SwiGLU + Splitmix64 + FWHT256 + INT8 Quant ──
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0xF054_0C11 });
        defer case.deinit();

        const d = try case.dims(.{ .M = 40, .INTER = 512, .K = 1024, .FG = 256, .KG = 4, .NB_I = 2 });
        const M: usize = @intCast(d.M);
        const INTER: usize = @intCast(d.INTER);
        const K: usize = @intCast(d.K);
        const FG: usize = @intCast(d.FG);
        const KG: usize = @intCast(d.KG);
        const NB_I: usize = @intCast(d.NB_I);
        const floor_s: f32 = 1e-12;

        const x_q = try case.input("x_q", .int8, &.{ d.M, d.K }, .{ .layout = .packed_no_contract });
        const w_gu = try case.input("w_gu", .int8, &.{ @intCast(2 * INTER), d.K }, .{ .layout = .packed_no_contract });
        var s_rng = test_operands.Rng.init(0xF054_0C12);
        const xs_host = try std.testing.allocator.alloc(f32, KG * M);
        defer std.testing.allocator.free(xs_host);
        for (xs_host) |*v| v.* = 0.002 + (s_rng.nextUnitF32() + 1.0) * 0.009;
        const wsgu_host = try std.testing.allocator.alloc(f32, KG * 2 * INTER);
        defer std.testing.allocator.free(wsgu_host);
        for (wsgu_host) |*v| v.* = 0.002 + (s_rng.nextUnitF32() + 1.0) * 0.009;

        const x_s = try case.input("x_s", .float32, &.{ d.KG, d.M }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs_host },
        });
        const ws_gu = try case.input("ws_gu", .float32, &.{ d.KG, @intCast(2 * INTER) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = wsgu_host },
        });
        const act_s = try case.output("act_s", .float32, &.{ d.NB_I, d.M }, .{ .layout = .packed_no_contract });
        const act_q = try case.output("act_q", .int8, &.{ d.M, d.INTER }, .{ .layout = .packed_no_contract });

        const pm: g.NaxGemmI8SwigluFwhtQuantParams = .{
            .m_dim = @intCast(M),
            .n_dim = @intCast(INTER),
            .k_dim = @intCast(K),
            .floor_s = floor_s,
        };

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_moe11);
        try enc.setTensorReadOnly(x_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "x_q"));
        try enc.setTensorReadOnly(w_gu.tensor, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "w_gu"));
        try enc.setTensorReadOnly(x_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "x_s"));
        try enc.setTensorReadOnly(ws_gu.tensor, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "ws_gu"));
        try enc.setTensor(act_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "act_s"));
        try enc.setTensor(act_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "act_q"));
        try enc.setValue(g.NaxGemmI8SwigluFwhtQuantParams, &pm, fusionParamsSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single));
        const grid_x = ((M + 31) / 32) * NB_I;
        try enc.launchThreadgroups(tt, .{ @intCast(grid_x), 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const xq = try x_q.logical(i8);
        const wgu = try w_gu.logical(i8);
        const want_s = try std.testing.allocator.alloc(f32, NB_I * M);
        defer std.testing.allocator.free(want_s);
        const want_q = try std.testing.allocator.alloc(i8, M * INTER);
        defer std.testing.allocator.free(want_q);
        for (0..M) |m| {
            for (0..NB_I) |bi| {
                const n_base = bi * 256;
                var vec: [256]f32 = undefined;
                for (0..256) |c_idx| {
                    const col = n_base + c_idx;
                    var ag: f32 = 0.0;
                    var au: f32 = 0.0;
                    for (0..KG) |blk| {
                        var dg: i32 = 0;
                        var du: i32 = 0;
                        const k0 = blk * FG;
                        for (0..FG) |kk| {
                            const xv: i32 = xq[m * K + k0 + kk];
                            dg += xv * @as(i32, wgu[col * K + k0 + kk]);
                            du += xv * @as(i32, wgu[(INTER + col) * K + k0 + kk]);
                        }
                        const s_x = xs_host[blk * M + m];
                        const s_wg = wsgu_host[blk * (2 * INTER) + col];
                        const s_wu = wsgu_host[blk * (2 * INTER) + INTER + col];
                        ag = @mulAdd(f32, @as(f32, @floatFromInt(dg)), s_x * s_wg, ag);
                        au = @mulAdd(f32, @as(f32, @floatFromInt(du)), s_x * s_wu, au);
                    }
                    const sw = (ag / (1.0 + @exp(-ag))) * au;
                    vec[c_idx] = sw * @import("quickgroup_fusion").graphs.splitmix64Sign(@intCast(col));
                }
                fwht256Ref(&vec);
                var amax: f32 = 0.0;
                for (vec) |v| amax = @max(amax, @abs(v));
                const ref_sv = @max(amax / 127.0, floor_s);
                want_s[bi * M + m] = ref_sv;
                const inv_sv = 1.0 / ref_sv;
                for (0..256) |c_idx| {
                    want_q[m * INTER + n_base + c_idx] = rneClampI8(vec[c_idx] * inv_sv);
                }
            }
        }
        // Allow <= 2 ULP on act_s for metal::exp vs host @exp; <= 1 quantization bin at ties on act_q.
        try act_s.expectUlp(f32, want_s, 2);
        try act_q.expectI8Tol(want_q, 1);
        try case.finish();
    }

    // ── 5: LIN-02 Narrow NAX INT8 B256F (32x64x256 NSG=4, row-major [M, K/256] scales, M=24, N=192, K=1024) ──
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0xF054_0D11 });
        defer case.deinit();

        const pso_narrow = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.nax_gemm_i8_narrow_b256f_bf16_metal_fn,
            .msl_source = fusion_gen.nax_gemm_i8_narrow_b256f_bf16_metal_msl,
            .math_mode = fusion_gen.nax_gemm_i8_narrow_b256f_bf16_metal_math_mode,
        }) catch |err| {
            std.debug.print("[quicksilver] NAX narrow compile error: {s}\n", .{qs.lastError()});
            return err;
        };
        try std.testing.expectEqual(@as(u32, 32), pso_narrow.simd_width);
        try std.testing.expect(pso_narrow.max_tg_threads >= 128);
        try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso_narrow.math_mode);

        const d = try case.dims(.{ .M = 24, .N = 192, .K = 1024, .FG = 256, .NB = 4 });
        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);
        const FG: usize = @intCast(d.FG);
        const NB: usize = @intCast(d.NB);

        const x_q = try case.input("x_q", .int8, &.{ d.M, d.K }, .{ .layout = .packed_no_contract });
        const w_q = try case.input("w_q", .int8, &.{ d.N, d.K }, .{ .layout = .packed_no_contract });
        var s_rng = test_operands.Rng.init(0xF054_0D12);
        const xs_host = try std.testing.allocator.alloc(f32, M * NB);
        defer std.testing.allocator.free(xs_host);
        for (xs_host) |*v| v.* = 0.002 + (s_rng.nextUnitF32() + 1.0) * 0.019;
        const ws_host = try std.testing.allocator.alloc(f32, N * NB);
        defer std.testing.allocator.free(ws_host);
        for (ws_host) |*v| v.* = 0.002 + (s_rng.nextUnitF32() + 1.0) * 0.019;

        const x_s = try case.input("x_s", .float32, &.{ d.M, d.NB }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs_host },
        });
        const w_s = try case.input("w_s", .float32, &.{ d.N, d.NB }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = ws_host },
        });
        const y_out = try case.output("y_out", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });

        const tt = qs.op_contract.mintTestTicket();
        const pn: g.NaxGemmI8NarrowB256fBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_narrow);
        try enc.setTensorReadOnly(x_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_b256f_bf16.single, "x_q"));
        try enc.setTensorReadOnly(w_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_b256f_bf16.single, "w_q"));
        try enc.setTensorReadOnly(x_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_b256f_bf16.single, "x_s"));
        try enc.setTensorReadOnly(w_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_b256f_bf16.single, "w_s"));
        try enc.setTensor(y_out.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_b256f_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8NarrowB256fBf16Params, &pn, fusionParamsSlot(g.graph_nax_gemm_i8_narrow_b256f_bf16.single));
        try enc.launchThreadgroups(tt, .{ @intCast((N + 63) / 64), @intCast((M + 31) / 32), 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const xq = try x_q.logical(i8);
        const wq = try w_q.logical(i8);
        const want_n = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(want_n);
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f32 = 0.0;
                for (0..NB) |blk| {
                    var dot: i32 = 0;
                    const k0 = blk * FG;
                    for (0..FG) |kk| {
                        dot += @as(i32, xq[m * K + k0 + kk]) * @as(i32, wq[n * K + k0 + kk]);
                    }
                    acc = @mulAdd(f32, @as(f32, @floatFromInt(dot)), xs_host[m * NB + blk] * ws_host[n * NB + blk], acc);
                }
                want_n[m * N + n] = qs.f32ToBf16(acc);
            }
        }
        try y_out.expectEqual(u16, want_n);
        try case.finish();
    }

    // ── 6: LIN-03 W8A16 NAX GEMV/GEMM (16x64x256 NSG=4 CB=2 KS=2, bf16 x_rot x int8 w_q -> bf16, M=24, N=204 partial-32 tail, K=1024) ──
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_3601 });
        defer case.deinit();

        const pso_w8a16 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.nax_w8a16_b256f_bf16_metal_fn,
            .msl_source = fusion_gen.nax_w8a16_b256f_bf16_metal_msl,
            .math_mode = fusion_gen.nax_w8a16_b256f_bf16_metal_math_mode,
        }) catch |err| {
            std.debug.print("[quicksilver] NAX W8A16 compile error: {s}\n", .{qs.lastError()});
            return err;
        };
        try std.testing.expectEqual(@as(u32, 32), pso_w8a16.simd_width);
        try std.testing.expect(pso_w8a16.max_tg_threads >= 128);
        try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso_w8a16.math_mode);

        // N=204 leaves a 12-column partial 32-col tail (204 = 6*32 + 12) so `NaxW8a16Core`
        // `(N - col0 < 32) ? (N - col0) : 32` is exercised and checked against output pads.
        const d = try case.dims(.{ .M = 24, .N = 204, .K = 1024, .FG = 256, .NB = 4 });
        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);
        const FG: usize = @intCast(d.FG);
        const NB: usize = @intCast(d.NB);

        // Raw fusion-gen Metal kernel binds row-major packed buffers (no op_contract).
        const x_rot = try case.input("x_rot", .bfloat16, &.{ d.M, d.K }, .{ .layout = .packed_no_contract });
        const w_q = try case.input("w_q", .int8, &.{ d.N, d.K }, .{ .layout = .packed_no_contract });
        var s_rng = test_operands.Rng.init(0x5d9a_3602);
        const ws_host = try std.testing.allocator.alloc(f32, NB * N);
        defer std.testing.allocator.free(ws_host);
        for (ws_host) |*v| v.* = 0.002 + (s_rng.nextUnitF32() + 1.0) * 0.019;
        const w_s = try case.input("w_s", .float32, &.{ d.NB, d.N }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = ws_host },
        });
        const y_out = try case.output("y_out", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
        const y_out_ks4 = try case.output("y_out_ks4", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });

        const tt = qs.op_contract.mintTestTicket();
        const pw: g.NaxW8a16B256fBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_w8a16);
        try enc.setTensorReadOnly(x_rot.tensor, fusionBufSlot(g.graph_nax_w8a16_b256f_bf16.single, "x_rot"));
        try enc.setTensorReadOnly(w_q.tensor, fusionBufSlot(g.graph_nax_w8a16_b256f_bf16.single, "w_q"));
        try enc.setTensorReadOnly(w_s.tensor, fusionBufSlot(g.graph_nax_w8a16_b256f_bf16.single, "w_s"));
        try enc.setTensor(y_out.tensor, fusionBufSlot(g.graph_nax_w8a16_b256f_bf16.single, "y_out"));
        try enc.setValue(g.NaxW8a16B256fBf16Params, &pw, fusionParamsSlot(g.graph_nax_w8a16_b256f_bf16.single));
        try enc.launchThreadgroups(tt, .{ @intCast((N + 63) / 64), @intCast((M + 15) / 16), 1 }, .{ 128, 1, 1 });

        const pso_w8a16_ks4 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.nax_w8a16_b256f_bn32_ks4_bf16_metal_fn,
            .msl_source = fusion_gen.nax_w8a16_b256f_bn32_ks4_bf16_metal_msl,
            .math_mode = fusion_gen.nax_w8a16_b256f_bn32_ks4_bf16_metal_math_mode,
        }) catch |err| {
            std.debug.print("[quicksilver] NAX W8A16 ks4 compile error: {s}\n", .{qs.lastError()});
            return err;
        };
        try std.testing.expectEqual(@as(u32, 32), pso_w8a16_ks4.simd_width);
        try std.testing.expect(pso_w8a16_ks4.max_tg_threads >= 128);
        try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso_w8a16_ks4.math_mode);
        const pw4: g.NaxW8a16B256fBn32Ks4Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        try enc.bindPipeline(tt, pso_w8a16_ks4);
        try enc.setTensorReadOnly(x_rot.tensor, fusionBufSlot(g.graph_nax_w8a16_b256f_bn32_ks4_bf16.single, "x_rot"));
        try enc.setTensorReadOnly(w_q.tensor, fusionBufSlot(g.graph_nax_w8a16_b256f_bn32_ks4_bf16.single, "w_q"));
        try enc.setTensorReadOnly(w_s.tensor, fusionBufSlot(g.graph_nax_w8a16_b256f_bn32_ks4_bf16.single, "w_s"));
        try enc.setTensor(y_out_ks4.tensor, fusionBufSlot(g.graph_nax_w8a16_b256f_bn32_ks4_bf16.single, "y_out"));
        try enc.setValue(g.NaxW8a16B256fBn32Ks4Bf16Params, &pw4, fusionParamsSlot(g.graph_nax_w8a16_b256f_bn32_ks4_bf16.single));
        try enc.launchThreadgroups(tt, .{ @intCast((N + 31) / 32), @intCast((M + 15) / 16), 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const xrot = try x_rot.logical(u16);
        const wq = try w_q.logical(i8);
        const ref_w = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_w);
        const w_floors = try std.testing.allocator.alloc(f32, M * N);
        defer std.testing.allocator.free(w_floors);
        const gamma_fg: f64 = test_operands.fp32Gamma(FG);
        const gamma_nb: f64 = test_operands.fp32Gamma(NB);
        for (0..M) |m| {
            for (0..N) |n| {
                var acc0: f32 = 0.0;
                var acc1: f32 = 0.0;
                var abs_blk_err: f64 = 0.0;
                var abs_total: f64 = 0.0;
                for (0..NB) |blk| {
                    var dot: f64 = 0.0;
                    var dot_abs: f64 = 0.0;
                    const k0 = blk * FG;
                    for (0..FG) |kk| {
                        const term = @as(f64, qs.bf16ToF32(xrot[m * K + k0 + kk])) * @as(f64, @floatFromInt(wq[n * K + k0 + kk]));
                        dot += term;
                        dot_abs += @abs(term);
                    }
                    const ws_val: f64 = ws_host[blk * N + n];
                    // Every int8 value in [-128, 127] is exact in bf16 and every bf16*bf16 product
                    // is exact in fp32, so the per-block NAX accumulation error is bounded by
                    // fp32Gamma(FG) * dot_abs * |ws_val|.
                    abs_blk_err += gamma_fg * dot_abs * @abs(ws_val);
                    abs_total += @abs(dot * ws_val);
                    const dot_f: f32 = @floatCast(dot);
                    if (blk < NB / 2) {
                        acc0 = @mulAdd(f32, dot_f, ws_host[blk * N + n], acc0);
                    } else {
                        acc1 = @mulAdd(f32, dot_f, ws_host[blk * N + n], acc1);
                    }
                }
                ref_w[m * N + n] = qs.f32ToBf16(acc0 + acc1);
                w_floors[m * N + n] = @floatCast(abs_blk_err + gamma_nb * abs_total);
            }
        }
        try y_out.expectBf16Floors(ref_w, w_floors, test_operands.BF16_1ULP_REL);
        try y_out_ks4.expectBf16Floors(ref_w, w_floors, test_operands.BF16_1ULP_REL);
        try case.finish();
    }
}

test "gpu: quickgroup-fusion PR 1b class-A rows (DRF-04..07, ATT-02, ATT-04, EPI-01)" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
    const fgen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // ── 1. DRF-04: SwiGLU on split gate/up BF16 ──
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0xF052_1B01 });
        defer case.deinit();

        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.drf04_swiglu_metal_fn,
            .msl_source = fgen.drf04_swiglu_metal_msl,
            .math_mode = fgen.drf04_swiglu_metal_math_mode,
        });
        const d = try case.dims(.{ .B = 3, .INTER = 6144 });
        const b_tok: usize = @intCast(d.B);
        const inter: usize = @intCast(d.INTER);
        const total = b_tok * inter;

        var rng = test_operands.Rng.init(0xF052_1B02);
        const gu_host = try std.testing.allocator.alloc(u16, b_tok * 2 * inter);
        defer std.testing.allocator.free(gu_host);
        for (gu_host) |*x| x.* = qs.f32ToBf16(rng.nextUnitF32() * 4.0);

        const gu_op = try case.input("gu", .bfloat16, &.{@intCast(b_tok * 2 * inter)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = gu_host },
        });
        const act_op = try case.output("act", .bfloat16, &.{@intCast(total)}, .{ .layout = .packed_no_contract });

        const p: g.Drf04SwigluParams = .{ .total_elems = @intCast(total), .inter = @intCast(inter) };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensorReadOnly(gu_op.tensor, fusionBufSlot(g.graph_drf04_swiglu.single, "gu"));
        try enc.setTensor(act_op.tensor, fusionBufSlot(g.graph_drf04_swiglu.single, "act"));
        try enc.setValue(g.Drf04SwigluParams, &p, fusionParamsSlot(g.graph_drf04_swiglu.single));
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast((total + 255) / 256), 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const want = try std.testing.allocator.alloc(u16, total);
        defer std.testing.allocator.free(want);
        for (0..b_tok) |t| {
            for (0..inter) |c_i| {
                const gv = qs.bf16ToF32(gu_host[t * 2 * inter + c_i]);
                const uv = qs.bf16ToF32(gu_host[t * 2 * inter + inter + c_i]);
                want[t * inter + c_i] = qs.f32ToBf16((gv / (1.0 + @exp(-gv))) * uv);
            }
        }
        try act_op.expectUlp(u16, want, 1);
        try case.finish();
    }

    // ── 2. EPI-01: attnGateMulRot (Fwht256Core + TransposedAttnGateLoader -> SplitmixSignHook + StoreBf16RowElem) ──
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0xF052_1B11 });
        defer case.deinit();

        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.epi01_attn_gate_mul_rot_metal_fn,
            .msl_source = fgen.epi01_attn_gate_mul_rot_metal_msl,
            .math_mode = fgen.epi01_attn_gate_mul_rot_metal_math_mode,
        });
        // Distinct m_rows != h_count catches k_idx/group_idx dim swaps in Fwht256Core (P110).
        const d = try case.dims(.{ .m_rows = 3, .h_count = 5, .D = 256 });
        const m_rows: usize = @intCast(d.m_rows);
        const h_count: usize = @intCast(d.h_count);
        const q_stride: usize = h_count * 512 + 128;

        const attn_op = try case.input("attn_out", .bfloat16, &.{@intCast(h_count * m_rows * 256)}, .{ .layout = .packed_no_contract });
        const qp_op = try case.input("q_proj", .bfloat16, &.{@intCast(m_rows * q_stride)}, .{ .layout = .packed_no_contract });
        const out_op = try case.output("x_rot", .bfloat16, &.{@intCast(m_rows * h_count * 256)}, .{ .layout = .packed_no_contract });

        const p: g.Epi01AttnGateMulRotParams = .{
            .m_rows = @intCast(m_rows),
            .h_count = @intCast(h_count),
            .q_stride = @intCast(q_stride),
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensorReadOnly(attn_op.tensor, fusionBufSlot(g.graph_epi01_attn_gate_mul_rot.single, "attn_out"));
        try enc.setTensorReadOnly(qp_op.tensor, fusionBufSlot(g.graph_epi01_attn_gate_mul_rot.single, "q_proj"));
        try enc.setTensor(out_op.tensor, fusionBufSlot(g.graph_epi01_attn_gate_mul_rot.single, "x_rot"));
        try enc.setValue(g.Epi01AttnGateMulRotParams, &p, fusionParamsSlot(g.graph_epi01_attn_gate_mul_rot.single));
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast(h_count), @intCast(m_rows), 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const attn_s = try attn_op.logical(u16);
        const qp_s = try qp_op.logical(u16);
        const want = try std.testing.allocator.alloc(u16, m_rows * h_count * 256);
        defer std.testing.allocator.free(want);
        const floors = try std.testing.allocator.alloc(f32, m_rows * h_count * 256);
        defer std.testing.allocator.free(floors);
        const fwht_factor: f64 = (@as(f64, test_operands.fp32Gamma(8)) + 16.0 * test_operands.FP32_U) / 16.0;
        for (0..m_rows) |m| {
            for (0..h_count) |h| {
                var blk: [256]f32 = undefined;
                var sum_abs: f64 = 0.0;
                for (0..256) |k| {
                    const a = qs.bf16ToF32(attn_s[(h * m_rows + m) * 256 + k]);
                    const gv = qs.bf16ToF32(qp_s[m * q_stride + h * 512 + 256 + k]);
                    const sig = 1.0 / (1.0 + @exp(-gv));
                    blk[k] = a * sig * g.splitmix64Sign(@intCast(h * 256 + k));
                    sum_abs += @abs(@as(f64, blk[k]));
                }
                fwht256Ref(&blk);
                const blk_floor: f32 = @floatCast(fwht_factor * sum_abs);
                for (0..256) |k| {
                    want[m * h_count * 256 + h * 256 + k] = qs.f32ToBf16(blk[k]);
                    floors[m * h_count * 256 + h * 256 + k] = blk_floor;
                }
            }
        }
        try out_op.expectBf16Floors(want, floors, test_operands.BF16_1ULP_REL);
        try case.finish();
    }

    // ── 3. ATT-04: RowQuantCore (out=f32, scales) + StoreQuantI8 (out=i8, q_out) ──
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0xF052_1B21 });
        defer case.deinit();

        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.att04_row_quant_i8_metal_fn,
            .msl_source = fgen.att04_row_quant_i8_metal_msl,
            .math_mode = fgen.att04_row_quant_i8_metal_math_mode,
        });
        // Non-multiple of 4 TG rows exercises row-tail predication; include an all-zero row for eps floor.
        const d = try case.dims(.{ .num_rows = 29, .D = 128 });
        const num_rows: usize = @intCast(d.num_rows);
        var rng = test_operands.Rng.init(0xF052_1B22);
        const x_host = try std.testing.allocator.alloc(u16, num_rows * 128);
        defer std.testing.allocator.free(x_host);
        for (0..num_rows) |r| {
            for (0..128) |c_i| {
                x_host[r * 128 + c_i] = if (r == num_rows - 1) 0x0000 else qs.f32ToBf16(rng.nextUnitF32() * 10.0);
            }
        }

        const x_op = try case.input("x_in", .bfloat16, &.{@intCast(num_rows * 128)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_host },
        });
        const sc_op = try case.output("scales", .float32, &.{d.num_rows}, .{ .layout = .packed_no_contract });
        const q_op = try case.output("q_out", .int8, &.{@intCast(num_rows * 128)}, .{ .layout = .packed_no_contract });

        const eps: f32 = 1e-20;
        const p: g.Att04RowQuantI8Params = .{ .num_rows = @intCast(num_rows), .use_divide = 1, .eps = eps };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensor(sc_op.tensor, fusionBufSlot(g.graph_att04_row_quant_i8.single, "scales"));
        try enc.setTensorReadOnly(x_op.tensor, fusionBufSlot(g.graph_att04_row_quant_i8.single, "x_in"));
        try enc.setTensor(q_op.tensor, fusionBufSlot(g.graph_att04_row_quant_i8.single, "q_out"));
        try enc.setValue(g.Att04RowQuantI8Params, &p, fusionParamsSlot(g.graph_att04_row_quant_i8.single));
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast((num_rows + 3) / 4), 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const want_sc = try std.testing.allocator.alloc(f32, num_rows);
        defer std.testing.allocator.free(want_sc);
        const want_q = try std.testing.allocator.alloc(i8, num_rows * 128);
        defer std.testing.allocator.free(want_q);
        for (0..num_rows) |r| {
            var amax: f32 = 0.0;
            for (0..128) |c_i| amax = @max(amax, @abs(qs.bf16ToF32(x_host[r * 128 + c_i])));
            const sc = @max(amax, eps) / 127.0;
            want_sc[r] = sc;
            for (0..128) |c_i| {
                want_q[r * 128 + c_i] = rneClampI8(qs.bf16ToF32(x_host[r * 128 + c_i]) / sc);
            }
        }
        try sc_op.expectEqual(f32, want_sc);
        try q_op.expectEqual(i8, want_q);
        try case.finish();
    }

    // ── 4. ATT-02: IdxQNormRopeCore (posarr + offset modes, partial RoPE=64, intermediate bf16 round) ──
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0xF052_1B31 });
        defer case.deinit();

        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.att02_idx_q_norm_rope_metal_fn,
            .msl_source = fgen.att02_idx_q_norm_rope_metal_msl,
            .math_mode = fgen.att02_idx_q_norm_rope_metal_math_mode,
        });
        const d = try case.dims(.{ .n_q = 7, .H = 4, .D = 128, .qk_stride = 1024 });
        const n_q: usize = @intCast(d.n_q);
        const qk_stride: usize = @intCast(d.qk_stride);

        const qk_op = try case.input("qk_in", .bfloat16, &.{@intCast(n_q * qk_stride)}, .{ .layout = .packed_no_contract });
        const qn_op = try case.input("q_norm", .bfloat16, &.{d.D}, .{ .layout = .packed_no_contract });
        const pos_op = try case.indices("pos_arr", &.{d.n_q}, .{ .lo = 10, .hi = 500, .layout = .packed_no_contract });
        const out_pos = try case.output("idx_q_out_pos", .bfloat16, &.{@intCast(4 * n_q * 128)}, .{ .layout = .packed_no_contract });
        const out_off = try case.output("idx_q_out_off", .bfloat16, &.{@intCast(4 * n_q * 128)}, .{ .layout = .packed_no_contract });

        const eps: f32 = 1e-6;
        const theta: f32 = 10_000_000.0;
        const rope_off: usize = @intCast(try case.offset("rope_off", 257, 512));
        const p: g.Att02IdxQNormRopeParams = .{
            .n_q = @intCast(n_q),
            .rope_dims = 64,
            .use_offset = 0,
            .offset = 0,
            .rope_theta = theta,
            .eps = eps,
            .qk_stride = @intCast(qk_stride),
        };
        const p_off: g.Att02IdxQNormRopeParams = .{
            .n_q = @intCast(n_q),
            .rope_dims = 64,
            .use_offset = 1,
            .offset = @intCast(rope_off),
            .rope_theta = theta,
            .eps = eps,
            .qk_stride = @intCast(qk_stride),
        };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensorReadOnly(qn_op.tensor, fusionBufSlot(g.graph_att02_idx_q_norm_rope.single, "q_norm"));
        try enc.setTensorReadOnly(pos_op.tensor, fusionBufSlot(g.graph_att02_idx_q_norm_rope.single, "pos_arr"));
        try enc.setTensorReadOnly(qk_op.tensor, fusionBufSlot(g.graph_att02_idx_q_norm_rope.single, "qk_in"));
        try enc.setTensor(out_pos.tensor, fusionBufSlot(g.graph_att02_idx_q_norm_rope.single, "idx_q_out"));
        try enc.setValue(g.Att02IdxQNormRopeParams, &p, fusionParamsSlot(g.graph_att02_idx_q_norm_rope.single));
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast(n_q), 1, 1 }, .{ 128, 1, 1 });

        try enc.setTensor(out_off.tensor, fusionBufSlot(g.graph_att02_idx_q_norm_rope.single, "idx_q_out"));
        try enc.setValue(g.Att02IdxQNormRopeParams, &p_off, fusionParamsSlot(g.graph_att02_idx_q_norm_rope.single));
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast(n_q), 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const qk_s = try qk_op.logical(u16);
        const qn_s = try qn_op.logical(u16);
        const pos_s = try pos_op.logical(i32);

        const want_pos = try std.testing.allocator.alloc(u16, 4 * n_q * 128);
        defer std.testing.allocator.free(want_pos);
        const floors_pos = try std.testing.allocator.alloc(f32, 4 * n_q * 128);
        defer std.testing.allocator.free(floors_pos);
        const want_off = try std.testing.allocator.alloc(u16, 4 * n_q * 128);
        defer std.testing.allocator.free(want_off);
        const floors_off = try std.testing.allocator.alloc(f32, 4 * n_q * 128);
        defer std.testing.allocator.free(floors_off);

        for (0..n_q) |r| {
            for (0..4) |h| {
                var vals_base: [128]f32 = undefined;
                var inter_err: [128]f64 = undefined;
                var ss: f32 = 0.0;
                for (0..128) |di| {
                    vals_base[di] = qs.bf16ToF32(qk_s[r * qk_stride + h * 128 + di]);
                    ss += vals_base[di] * vals_base[di];
                }
                const inv_rms = 1.0 / @sqrt(ss * (1.0 / 128.0) + eps);
                for (0..128) |di| {
                    const pre_bf = (vals_base[di] * inv_rms) * qs.bf16ToF32(qn_s[di]);
                    const norm_e: f64 = test_operands.rmsNormFloor(128, pre_bf);
                    inter_err[di] = bf16MidpointSlack(pre_bf, norm_e);
                    vals_base[di] = qs.bf16ToF32(qs.f32ToBf16(pre_bf));
                }

                for (0..2) |mode_idx| {
                    var vals = vals_base;
                    var row_floors: [128]f32 = undefined;
                    for (0..128) |di| row_floors[di] = @floatCast(inter_err[di]);
                    const pos_f: f32 = if (mode_idx == 0)
                        @floatFromInt(pos_s[r])
                    else
                        @floatFromInt(rope_off + r);
                    for (0..32) |lane| {
                        const inv_freq = std.math.exp2((-@as(f32, @floatFromInt(2 * lane)) / 64.0) * @log2(theta));
                        const ang = pos_f * inv_freq;
                        const cs = @cos(ang);
                        const sn = @sin(ang);
                        const v0 = vals[lane];
                        const v1 = vals[lane + 32];
                        vals[lane] = v0 * cs - v1 * sn;
                        vals[lane + 32] = v0 * sn + v1 * cs;
                        const e0 = inter_err[lane] * @abs(@as(f64, cs)) + inter_err[lane + 32] * @abs(@as(f64, sn)) +
                            @as(f64, test_operands.ropePairFloor(v0, v1, @abs(@as(f64, ang))));
                        const e1 = inter_err[lane] * @abs(@as(f64, sn)) + inter_err[lane + 32] * @abs(@as(f64, cs)) +
                            @as(f64, test_operands.ropePairFloor(v1, v0, @abs(@as(f64, ang))));
                        row_floors[lane] = @floatCast(e0);
                        row_floors[lane + 32] = @floatCast(e1);
                    }
                    const dst_w = if (mode_idx == 0) want_pos else want_off;
                    const dst_f = if (mode_idx == 0) floors_pos else floors_off;
                    for (0..128) |di| {
                        dst_w[(h * n_q + r) * 128 + di] = qs.f32ToBf16(vals[di]);
                        dst_f[(h * n_q + r) * 128 + di] = row_floors[di];
                    }
                }
            }
        }
        try out_pos.expectBf16Floors(want_pos, floors_pos, test_operands.BF16_1ULP_REL);
        try out_off.expectBf16Floors(want_off, floors_off, test_operands.BF16_1ULP_REL);
        try case.finish();
    }

    // ── 5 & 6. DRF-05 (QKV split batch) & DRF-06 (KV split, unified, ring + OOB guards) ──
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0xF052_1B41 });
        defer case.deinit();

        const pso_qkv = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.drf05_qkv_norm_rope_metal_fn,
            .msl_source = fgen.drf05_qkv_norm_rope_metal_msl,
            .math_mode = fgen.drf05_qkv_norm_rope_metal_math_mode,
        });
        const pso_kv_s = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.drf06_kv_norm_rope_split_metal_fn,
            .msl_source = fgen.drf06_kv_norm_rope_split_metal_msl,
            .math_mode = fgen.drf06_kv_norm_rope_split_metal_math_mode,
        });
        const pso_kv_u = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.drf06_kv_norm_rope_unified_metal_fn,
            .msl_source = fgen.drf06_kv_norm_rope_unified_metal_msl,
            .math_mode = fgen.drf06_kv_norm_rope_unified_metal_math_mode,
        });
        const pso_kv_r = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.drf06_kv_norm_rope_ring_metal_fn,
            .msl_source = fgen.drf06_kv_norm_rope_ring_metal_msl,
            .math_mode = fgen.drf06_kv_norm_rope_ring_metal_math_mode,
        });

        const d = try case.dims(.{ .B = 3, .seq_len = 4, .hq = 16, .hkv = 2, .D = 128, .ring_cap = 11 });
        const batch: usize = @intCast(d.B);
        const seq_len: usize = @intCast(d.seq_len);
        const hq: usize = @intCast(d.hq);
        const hkv: usize = @intCast(d.hkv);
        const d_dim: usize = @intCast(d.D);
        const ring_cap: usize = @intCast(d.ring_cap);
        const nh = hq + 2 * hkv;
        const ring_head_wrap: usize = 9; // wraps 9, 10, 0, 1 mod 11

        const in_op = try case.input("packed_in", .bfloat16, &.{@intCast(batch * seq_len * nh * d_dim)}, .{ .layout = .packed_no_contract });
        const kv_in_op = try case.input("kv_packed_in", .bfloat16, &.{@intCast(seq_len * 2 * hkv * d_dim)}, .{ .layout = .packed_no_contract });
        const qn_op = try case.input("q_norm", .bfloat16, &.{d.D}, .{ .layout = .packed_no_contract });
        const kn_op = try case.input("k_norm", .bfloat16, &.{d.D}, .{ .layout = .packed_no_contract });
        const pos_op = try case.indices("pos_arr", &.{d.seq_len}, .{ .lo = 10, .hi = 200, .layout = .packed_no_contract });

        const qo_op = try case.output("q_out", .bfloat16, &.{@intCast(batch * hq * seq_len * d_dim)}, .{ .layout = .packed_no_contract });
        const ko_op = try case.output("k_out", .bfloat16, &.{@intCast(batch * hkv * seq_len * d_dim)}, .{ .layout = .packed_no_contract });
        const vo_op = try case.output("v_out", .bfloat16, &.{@intCast(batch * hkv * seq_len * d_dim)}, .{ .layout = .packed_no_contract });

        const kvs_k_op = try case.output("kvs_k", .bfloat16, &.{@intCast(hkv * seq_len * d_dim)}, .{ .layout = .packed_no_contract });
        const kvs_v_op = try case.output("kvs_v", .bfloat16, &.{@intCast(hkv * seq_len * d_dim)}, .{ .layout = .packed_no_contract });
        const kvu_op = try case.output("kv_unified", .bfloat16, &.{@intCast(2 * hkv * seq_len * d_dim)}, .{ .layout = .packed_no_contract });
        const ring_elems: usize = 2 * hkv * ring_cap * d_dim;
        const beef_init = try std.testing.allocator.alloc(u16, ring_elems);
        defer std.testing.allocator.free(beef_init);
        @memset(beef_init, 0xBEEF);
        const kvr_op = try case.inout("kv_ring", .bfloat16, &.{@intCast(ring_elems)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = beef_init },
        });
        const rmeta_wrap = [_]i32{ @intCast(ring_head_wrap), @intCast(seq_len), @intCast(ring_cap) };
        const rmeta_op = try case.input("ring_meta", .int32, &.{3}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i32 = &rmeta_wrap },
        });

        const log_theta = @log(@as(f32, 1_000_000.0));
        const p5: g.Drf05QkvNormRopeParams = .{
            .hq = @intCast(hq),
            .hkv = @intCast(hkv),
            .seq_len = @intCast(seq_len),
            .head_dim = @intCast(d_dim),
            .pos_is_array = 0,
            .trad = 0,
            .eps = 1e-6,
            .log_theta = log_theta,
        };
        const p6: g.Drf06KvNormRopeUnifiedParams = .{
            .hq = 0,
            .hkv = @intCast(hkv),
            .seq_len = @intCast(seq_len),
            .head_dim = @intCast(d_dim),
            .pos_is_array = 1,
            .trad = 0,
            .eps = 1e-6,
            .log_theta = log_theta,
        };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_qkv);
        try enc.setTensorReadOnly(qn_op.tensor, fusionBufSlot(g.graph_drf05_qkv_norm_rope.single, "q_norm"));
        try enc.setTensorReadOnly(kn_op.tensor, fusionBufSlot(g.graph_drf05_qkv_norm_rope.single, "k_norm"));
        try enc.setTensorReadOnly(pos_op.tensor, fusionBufSlot(g.graph_drf05_qkv_norm_rope.single, "pos_arr"));
        try enc.setTensorReadOnly(in_op.tensor, fusionBufSlot(g.graph_drf05_qkv_norm_rope.single, "packed_in"));
        try enc.setTensor(qo_op.tensor, fusionBufSlot(g.graph_drf05_qkv_norm_rope.single, "q_out"));
        try enc.setTensor(ko_op.tensor, fusionBufSlot(g.graph_drf05_qkv_norm_rope.single, "k_out"));
        try enc.setTensor(vo_op.tensor, fusionBufSlot(g.graph_drf05_qkv_norm_rope.single, "v_out"));
        try enc.setValue(g.Drf05QkvNormRopeParams, &p5, fusionParamsSlot(g.graph_drf05_qkv_norm_rope.single));
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, @intCast(seq_len), @intCast(batch * nh) }, .{ 32, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_kv_s);
        try enc.setTensorReadOnly(kn_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_split.single, "q_norm"));
        try enc.setTensorReadOnly(kn_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_split.single, "k_norm"));
        try enc.setTensorReadOnly(pos_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_split.single, "pos_arr"));
        try enc.setTensorReadOnly(kv_in_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_split.single, "packed_in"));
        try enc.setTensor(kvs_k_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_split.single, "k_out"));
        try enc.setTensor(kvs_v_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_split.single, "v_out"));
        try enc.setValue(g.Drf06KvNormRopeSplitParams, &p6, fusionParamsSlot(g.graph_drf06_kv_norm_rope_split.single));
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, @intCast(seq_len), @intCast(2 * hkv) }, .{ 32, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_kv_u);
        try enc.setTensorReadOnly(kn_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_unified.single, "q_norm"));
        try enc.setTensorReadOnly(kn_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_unified.single, "k_norm"));
        try enc.setTensorReadOnly(pos_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_unified.single, "pos_arr"));
        try enc.setTensorReadOnly(kv_in_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_unified.single, "packed_in"));
        try enc.setTensor(kvu_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_unified.single, "kv_out"));
        try enc.setValue(g.Drf06KvNormRopeUnifiedParams, &p6, fusionParamsSlot(g.graph_drf06_kv_norm_rope_unified.single));
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, @intCast(seq_len), @intCast(2 * hkv) }, .{ 32, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_kv_r);
        try enc.setTensorReadOnly(kn_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "q_norm"));
        try enc.setTensorReadOnly(kn_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "k_norm"));
        try enc.setTensorReadOnly(pos_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "pos_arr"));
        try enc.setTensorReadOnly(kv_in_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "packed_in"));
        try enc.setTensorReadOnly(rmeta_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "ring_meta"));
        try enc.setTensor(kvr_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "kv_ring"));
        try enc.setValue(g.Drf06KvNormRopeRingParams, &p6, fusionParamsSlot(g.graph_drf06_kv_norm_rope_ring.single));
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, @intCast(seq_len), @intCast(2 * hkv) }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const in_s = try in_op.logical(u16);
        const kv_in_s = try kv_in_op.logical(u16);
        const qn_s = try qn_op.logical(u16);
        const kn_s = try kn_op.logical(u16);
        const pos_s = try pos_op.logical(i32);

        // V pass-through in DRF-05 must be 0-ULP bit-identical.
        const want_v = try std.testing.allocator.alloc(u16, batch * hkv * seq_len * d_dim);
        defer std.testing.allocator.free(want_v);
        for (0..batch) |bi| {
            for (0..hkv) |vh| {
                for (0..seq_len) |t| {
                    for (0..d_dim) |di| {
                        const src_off = ((bi * seq_len + t) * nh + (hq + hkv + vh)) * d_dim + di;
                        const dst_off = ((bi * hkv + vh) * seq_len + t) * d_dim + di;
                        want_v[dst_off] = in_s[src_off];
                    }
                }
            }
        }
        try vo_op.expectEqual(u16, want_v);

        // DRF-05 Q/K analytical host reference.
        const want_q = try std.testing.allocator.alloc(u16, batch * hq * seq_len * d_dim);
        defer std.testing.allocator.free(want_q);
        const floors_q = try std.testing.allocator.alloc(f32, batch * hq * seq_len * d_dim);
        defer std.testing.allocator.free(floors_q);
        const want_k = try std.testing.allocator.alloc(u16, batch * hkv * seq_len * d_dim);
        defer std.testing.allocator.free(want_k);
        const floors_k = try std.testing.allocator.alloc(f32, batch * hkv * seq_len * d_dim);
        defer std.testing.allocator.free(floors_k);
        const half_d = d_dim / 2;
        for (0..batch) |bi| {
            for (0..hq + hkv) |gh| {
                const is_q = gh < hq;
                const nw = if (is_q) qn_s else kn_s;
                const dst_w = if (is_q) want_q else want_k;
                const dst_f = if (is_q) floors_q else floors_k;
                const h_local = if (is_q) gh else (gh - hq);
                const h_cnt = if (is_q) hq else hkv;
                for (0..seq_len) |t| {
                    var ss: f32 = 0.0;
                    for (0..d_dim) |di| {
                        const v = qs.bf16ToF32(in_s[((bi * seq_len + t) * nh + gh) * d_dim + di]);
                        ss += v * v;
                    }
                    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(d_dim)) + 1e-6);
                    const pos: f32 = @floatFromInt(pos_s[bi] + @as(i32, @intCast(t)));
                    const base_o = ((bi * h_cnt + h_local) * seq_len + t) * d_dim;
                    for (0..half_d) |i| {
                        const a = qs.bf16ToF32(in_s[((bi * seq_len + t) * nh + gh) * d_dim + i]) * inv * qs.bf16ToF32(nw[i]);
                        const bv = qs.bf16ToF32(in_s[((bi * seq_len + t) * nh + gh) * d_dim + i + half_d]) * inv * qs.bf16ToF32(nw[i + half_d]);
                        const freq = @exp(-log_theta * (2.0 * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(d_dim))));
                        const ang = pos * freq;
                        const ca = @cos(ang);
                        const sa = @sin(ang);
                        const ea: f64 = test_operands.rmsNormFloor(d_dim, a);
                        const eb: f64 = test_operands.rmsNormFloor(d_dim, bv);
                        dst_w[base_o + i] = qs.f32ToBf16(a * ca - bv * sa);
                        dst_w[base_o + i + half_d] = qs.f32ToBf16(bv * ca + a * sa);
                        dst_f[base_o + i] = @floatCast(ea * @abs(@as(f64, ca)) + eb * @abs(@as(f64, sa)) +
                            @as(f64, test_operands.ropePairFloor(a, bv, @abs(@as(f64, ang)))));
                        dst_f[base_o + i + half_d] = @floatCast(eb * @abs(@as(f64, ca)) + ea * @abs(@as(f64, sa)) +
                            @as(f64, test_operands.ropePairFloor(bv, a, @abs(@as(f64, ang)))));
                    }
                }
            }
        }
        try qo_op.expectBf16Floors(want_q, floors_q, test_operands.BF16_1ULP_REL);
        try ko_op.expectBf16Floors(want_k, floors_k, test_operands.BF16_1ULP_REL);

        // DRF-06 unified full host reference, plus bit-exact parity of split and ring against unified.
        const want_kvu = try std.testing.allocator.alloc(u16, 2 * hkv * seq_len * d_dim);
        defer std.testing.allocator.free(want_kvu);
        const floors_kvu = try std.testing.allocator.alloc(f32, 2 * hkv * seq_len * d_dim);
        defer std.testing.allocator.free(floors_kvu);
        for (0..hkv) |kh| {
            for (0..seq_len) |t| {
                var ss: f32 = 0.0;
                for (0..d_dim) |di| {
                    const v = qs.bf16ToF32(kv_in_s[(t * (2 * hkv) + kh) * d_dim + di]);
                    ss += v * v;
                }
                const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(d_dim)) + 1e-6);
                const pos: f32 = @floatFromInt(pos_s[t]);
                const base_k = (kh * seq_len + t) * d_dim;
                const base_v = ((hkv + kh) * seq_len + t) * d_dim;
                for (0..half_d) |i| {
                    const a = qs.bf16ToF32(kv_in_s[(t * (2 * hkv) + kh) * d_dim + i]) * inv * qs.bf16ToF32(kn_s[i]);
                    const bv = qs.bf16ToF32(kv_in_s[(t * (2 * hkv) + kh) * d_dim + i + half_d]) * inv * qs.bf16ToF32(kn_s[i + half_d]);
                    const freq = @exp(-log_theta * (2.0 * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(d_dim))));
                    const ang = pos * freq;
                    const ca = @cos(ang);
                    const sa = @sin(ang);
                    const ea: f64 = test_operands.rmsNormFloor(d_dim, a);
                    const eb: f64 = test_operands.rmsNormFloor(d_dim, bv);
                    want_kvu[base_k + i] = qs.f32ToBf16(a * ca - bv * sa);
                    want_kvu[base_k + i + half_d] = qs.f32ToBf16(bv * ca + a * sa);
                    floors_kvu[base_k + i] = @floatCast(ea * @abs(@as(f64, ca)) + eb * @abs(@as(f64, sa)) +
                        @as(f64, test_operands.ropePairFloor(a, bv, @abs(@as(f64, ang)))));
                    floors_kvu[base_k + i + half_d] = @floatCast(eb * @abs(@as(f64, ca)) + ea * @abs(@as(f64, sa)) +
                        @as(f64, test_operands.ropePairFloor(bv, a, @abs(@as(f64, ang)))));
                }
                for (0..d_dim) |di| {
                    want_kvu[base_v + di] = kv_in_s[(t * (2 * hkv) + (hkv + kh)) * d_dim + di];
                    floors_kvu[base_v + di] = 0.0;
                }
            }
        }
        try kvu_op.expectBf16Floors(want_kvu, floors_kvu, test_operands.BF16_1ULP_REL);

        // Verify DRF-06 split against the pure host reference AND 0-ULP GPU parity against unified.
        const got_u = try kvu_op.logical(u16);
        try kvs_k_op.expectBf16Floors(want_kvu[0 .. hkv * seq_len * d_dim], floors_kvu[0 .. hkv * seq_len * d_dim], test_operands.BF16_1ULP_REL);
        try kvs_v_op.expectEqual(u16, want_kvu[hkv * seq_len * d_dim ..]);
        try std.testing.expectEqualSlices(u16, got_u[0 .. hkv * seq_len * d_dim], try kvs_k_op.logical(u16));
        try std.testing.expectEqualSlices(u16, got_u[hkv * seq_len * d_dim ..], try kvs_v_op.logical(u16));

        const want_ring_ref = try std.testing.allocator.alloc(u16, ring_elems);
        defer std.testing.allocator.free(want_ring_ref);
        const floors_ring = try std.testing.allocator.alloc(f32, ring_elems);
        defer std.testing.allocator.free(floors_ring);
        @memset(want_ring_ref, 0xBEEF);
        @memset(floors_ring, 0.0);
        for (0..2 * hkv) |gh| {
            for (0..seq_len) |t| {
                const rpos = (ring_head_wrap + t) % ring_cap;
                @memcpy(
                    want_ring_ref[(gh * ring_cap + rpos) * d_dim ..][0..d_dim],
                    want_kvu[(gh * seq_len + t) * d_dim ..][0..d_dim],
                );
                @memcpy(
                    floors_ring[(gh * ring_cap + rpos) * d_dim ..][0..d_dim],
                    floors_kvu[(gh * seq_len + t) * d_dim ..][0..d_dim],
                );
            }
        }
        try kvr_op.expectBf16Floors(want_ring_ref, floors_ring, test_operands.BF16_1ULP_REL);
        const got_r = try kvr_op.logical(u16);
        for (0..2 * hkv) |gh| {
            for (0..seq_len) |t| {
                const rpos = (ring_head_wrap + t) % ring_cap;
                try std.testing.expectEqualSlices(
                    u16,
                    got_u[(gh * seq_len + t) * d_dim ..][0..d_dim],
                    got_r[(gh * ring_cap + rpos) * d_dim ..][0..d_dim],
                );
            }
        }

        // KvRingStore OOB guard regressions (Case A: ring_head=-1; Case B: 2*ring_cap-1; Case C: ring_cap=0).
        const oob_cases = [_]struct { name: []const u8, meta: [3]i32 }{
            .{ .name = "ring_neg", .meta = .{ -1, @intCast(seq_len), @intCast(ring_cap) } },
            .{ .name = "ring_ovf", .meta = .{ @intCast(2 * ring_cap - 1), @intCast(seq_len), @intCast(ring_cap) } },
            .{ .name = "ring_zero", .meta = .{ 0, @intCast(seq_len), 0 } },
        };
        for (oob_cases, 0..) |oc, ci| {
            const g_ring = try case.inout(oc.name, .bfloat16, &.{@intCast(ring_elems)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = beef_init },
            });
            const m_op = try case.input("rmeta_oob", .int32, &.{3}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_i32 = &oc.meta },
            });
            var cb_g = try ctx.beginCommandBuffer(true);
            var enc_g = try cb_g.beginCompute();
            try enc_g.bindPipeline(qs.op_contract.mintTestTicket(), pso_kv_r);
            try enc_g.setTensorReadOnly(kn_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "q_norm"));
            try enc_g.setTensorReadOnly(kn_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "k_norm"));
            try enc_g.setTensorReadOnly(pos_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "pos_arr"));
            try enc_g.setTensorReadOnly(kv_in_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "packed_in"));
            try enc_g.setTensorReadOnly(m_op.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "ring_meta"));
            try enc_g.setTensor(g_ring.tensor, fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "kv_ring"));
            try enc_g.setValue(g.Drf06KvNormRopeRingParams, &p6, fusionParamsSlot(g.graph_drf06_kv_norm_rope_ring.single));
            try enc_g.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, @intCast(seq_len), @intCast(2 * hkv) }, .{ 32, 1, 1 });
            enc_g.end();
            _ = try cb_g.commitAndWait();

            @memset(want_ring_ref, 0xBEEF);
            @memset(floors_ring, 0.0);
            if (ci == 0) {
                for (0..2 * hkv) |gh| {
                    for (1..seq_len) |t| {
                        @memcpy(
                            want_ring_ref[(gh * ring_cap + (t - 1)) * d_dim ..][0..d_dim],
                            want_kvu[(gh * seq_len + t) * d_dim ..][0..d_dim],
                        );
                        @memcpy(
                            floors_ring[(gh * ring_cap + (t - 1)) * d_dim ..][0..d_dim],
                            floors_kvu[(gh * seq_len + t) * d_dim ..][0..d_dim],
                        );
                    }
                }
                try g_ring.expectBf16Floors(want_ring_ref, floors_ring, test_operands.BF16_1ULP_REL);
                const got_g = try g_ring.logical(u16);
                for (0..2 * hkv) |gh| {
                    for (1..seq_len) |t| {
                        try std.testing.expectEqualSlices(
                            u16,
                            got_u[(gh * seq_len + t) * d_dim ..][0..d_dim],
                            got_g[(gh * ring_cap + (t - 1)) * d_dim ..][0..d_dim],
                        );
                    }
                    for (seq_len - 1..ring_cap) |rpos| {
                        for (0..d_dim) |di| try std.testing.expectEqual(@as(u16, 0xBEEF), got_g[(gh * ring_cap + rpos) * d_dim + di]);
                    }
                }
            } else if (ci == 1) {
                for (0..2 * hkv) |gh| {
                    @memcpy(
                        want_ring_ref[(gh * ring_cap + (ring_cap - 1)) * d_dim ..][0..d_dim],
                        want_kvu[(gh * seq_len + 0) * d_dim ..][0..d_dim],
                    );
                    @memcpy(
                        floors_ring[(gh * ring_cap + (ring_cap - 1)) * d_dim ..][0..d_dim],
                        floors_kvu[(gh * seq_len + 0) * d_dim ..][0..d_dim],
                    );
                }
                try g_ring.expectBf16Floors(want_ring_ref, floors_ring, test_operands.BF16_1ULP_REL);
                const got_g = try g_ring.logical(u16);
                for (0..2 * hkv) |gh| {
                    for (0..ring_cap - 1) |rpos| {
                        for (0..d_dim) |di| try std.testing.expectEqual(@as(u16, 0xBEEF), got_g[(gh * ring_cap + rpos) * d_dim + di]);
                    }
                    try std.testing.expectEqualSlices(
                        u16,
                        got_u[(gh * seq_len + 0) * d_dim ..][0..d_dim],
                        got_g[(gh * ring_cap + (ring_cap - 1)) * d_dim ..][0..d_dim],
                    );
                }
            } else {
                try g_ring.expectEqual(u16, want_ring_ref);
            }
        }
        try case.finish();
    }

    // ── 7. DRF-07: RingCopyCore (ring_write_batch + dep sync + pool_export_row + pool_import_row P116) ──
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0xF052_1B51 });
        defer case.deinit();

        const pso_sync = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.drf07_ring_copy_sync_metal_fn,
            .msl_source = fgen.drf07_ring_copy_sync_metal_msl,
            .math_mode = fgen.drf07_ring_copy_sync_metal_math_mode,
        });
        const pso_exp = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.drf07_ring_export_metal_fn,
            .msl_source = fgen.drf07_ring_export_metal_msl,
            .math_mode = fgen.drf07_ring_export_metal_math_mode,
        });
        const pso_imp = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.drf07_pool_import_metal_fn,
            .msl_source = fgen.drf07_pool_import_metal_msl,
            .math_mode = fgen.drf07_pool_import_metal_math_mode,
        });

        // Distinct cap=3, hkv=2, m_acc=4, src_cap=9 != ring_cap=13, d_dim=128 exercises all DRF-07 strides (P116).
        const d = try case.dimsAllow(.{ .cap = 3, .hkv = 2, .m_acc = 4, .src_cap = 9, .ring_cap = 13, .d_dim = 128, .ONE = 1 }, .{ .one = &.{.ONE} });
        const cap: usize = @intCast(d.cap);
        const hkv: usize = @intCast(d.hkv);
        const m_acc: usize = @intCast(d.m_acc);
        const src_cap: usize = @intCast(d.src_cap);
        const ring_cap: usize = @intCast(d.ring_cap);
        const d_dim: usize = @intCast(d.d_dim);

        const src_op = try case.input("src_kv", .bfloat16, &.{@intCast(2 * hkv * m_acc * d_dim)}, .{ .layout = .packed_no_contract });
        const imp_src_op = try case.input("imp_src_kv", .bfloat16, &.{@intCast(2 * hkv * src_cap * d_dim)}, .{ .layout = .packed_no_contract });
        const pool_elems = cap * 2 * hkv * ring_cap * d_dim;
        const pool_init = try std.testing.allocator.alloc(u16, pool_elems);
        defer std.testing.allocator.free(pool_init);
        @memset(pool_init, 0x3C00);
        const pool_op = try case.inout("dst_pool", .bfloat16, &.{@intCast(pool_elems)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = pool_init },
        });
        const exp_op = try case.output("exp_kv", .bfloat16, &.{@intCast(2 * hkv * ring_cap * d_dim)}, .{ .layout = .packed_no_contract });

        // Row 0 -> (pool=1, pos=11), Row 1 -> (pool=1, pos=12), Row 2 -> (pool=1, pos=0), Row 3 -> tombstone (-1, 0).
        const wmeta_lit = [_]i32{ 1, 11, 1, 12, 1, 0, -1, 0 };
        const wmeta_op = try case.input("wmeta", .int32, &.{@intCast(m_acc * 2)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i32 = &wmeta_lit },
        });
        // Export pool row 1 starting at head=11, len=3, ring_cap=13 -> slots 0..2 match src 0..2, slots 3..12 are 0.
        const emeta_lit = [_]i32{ 1, 11, 3, @intCast(ring_cap) };
        const emeta_op = try case.input("emeta", .int32, &.{4}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i32 = &emeta_lit },
        });
        // Mode 1 (pool_import_row, P116): non-zero dst_row=2, wrapped src_head=6, src_len=5, src_cap=9 != ring_cap=13.
        const imp_dst_row: usize = 2;
        const imp_src_head: usize = 6;
        const imp_src_len: usize = 5;
        const imeta_lit = [_]i32{
            @intCast(imp_dst_row),
            @intCast(imp_src_head),
            @intCast(imp_src_len),
            @intCast(src_cap),
            @intCast(ring_cap),
        };
        const imeta_op = try case.input("imeta", .int32, &.{5}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i32 = &imeta_lit },
        });
        const dep_init = [_]i32{41};
        const sync_init = [_]i32{0};
        const dep_op = try case.inout("dep", .int32, &.{d.ONE}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i32 = &dep_init },
        });
        const sync_op = try case.inout("sync_out", .int32, &.{d.ONE}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i32 = &sync_init },
        });

        const pw: g.Drf07RingCopySyncParams = .{
            .d_dim = @intCast(d_dim),
            .hkv = @intCast(hkv),
            .m_limit = @intCast(m_acc),
            .ring_cap = @intCast(ring_cap),
            .mode = 0,
        };
        const pe: g.Drf07RingExportParams = .{
            .d_dim = @intCast(d_dim),
            .hkv = @intCast(hkv),
            .m_limit = @intCast(ring_cap),
            .ring_cap = @intCast(ring_cap),
            .mode = 2,
        };
        const pi: g.Drf07PoolImportParams = .{
            .d_dim = @intCast(d_dim),
            .hkv = @intCast(hkv),
            .m_limit = @intCast(ring_cap),
            .ring_cap = @intCast(ring_cap),
            .mode = 1,
        };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_sync);
        try enc.setTensorReadOnly(wmeta_op.tensor, fusionBufSlot(g.graph_drf07_ring_copy_sync.single, "ring_meta"));
        try enc.setTensorReadOnly(src_op.tensor, fusionBufSlot(g.graph_drf07_ring_copy_sync.single, "src_kv"));
        try enc.setTensor(pool_op.tensor, fusionBufSlot(g.graph_drf07_ring_copy_sync.single, "dst_kv"));
        try enc.setTensorReadOnly(dep_op.tensor, fusionBufSlot(g.graph_drf07_ring_copy_sync.single, "dep"));
        try enc.setTensor(sync_op.tensor, fusionBufSlot(g.graph_drf07_ring_copy_sync.single, "sync_out"));
        try enc.setValue(g.Drf07RingCopySyncParams, &pw, fusionParamsSlot(g.graph_drf07_ring_copy_sync.single));
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, @intCast(2 * hkv), @intCast(m_acc) }, .{ @intCast(d_dim), 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_exp);
        try enc.setTensorReadOnly(emeta_op.tensor, fusionBufSlot(g.graph_drf07_ring_export.single, "ring_meta"));
        try enc.setTensorReadOnly(pool_op.tensor, fusionBufSlot(g.graph_drf07_ring_export.single, "src_kv"));
        try enc.setTensor(exp_op.tensor, fusionBufSlot(g.graph_drf07_ring_export.single, "dst_kv"));
        try enc.setValue(g.Drf07RingExportParams, &pe, fusionParamsSlot(g.graph_drf07_ring_export.single));
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, @intCast(2 * hkv), @intCast(ring_cap) }, .{ @intCast(d_dim), 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_imp);
        try enc.setTensorReadOnly(imeta_op.tensor, fusionBufSlot(g.graph_drf07_pool_import.single, "ring_meta"));
        try enc.setTensorReadOnly(imp_src_op.tensor, fusionBufSlot(g.graph_drf07_pool_import.single, "src_kv"));
        try enc.setTensor(pool_op.tensor, fusionBufSlot(g.graph_drf07_pool_import.single, "dst_kv"));
        try enc.setTensorReadOnly(sync_op.tensor, fusionBufSlot(g.graph_drf07_pool_import.single, "dep"));
        try enc.setTensor(dep_op.tensor, fusionBufSlot(g.graph_drf07_pool_import.single, "sync_out"));
        try enc.setValue(g.Drf07PoolImportParams, &pi, fusionParamsSlot(g.graph_drf07_pool_import.single));
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, @intCast(2 * hkv), @intCast(ring_cap) }, .{ @intCast(d_dim), 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try sync_op.expectEqual(i32, &.{42});
        try dep_op.expectEqual(i32, &.{43});

        const src_s = try src_op.logical(u16);
        const imp_src_s = try imp_src_op.logical(u16);
        const want_exp = try std.testing.allocator.alloc(u16, 2 * hkv * ring_cap * d_dim);
        defer std.testing.allocator.free(want_exp);
        @memset(want_exp, 0);
        for (0..2 * hkv) |kh| {
            for (0..3) |t| {
                @memcpy(
                    want_exp[(kh * ring_cap + t) * d_dim ..][0..d_dim],
                    src_s[(kh * m_acc + t) * d_dim ..][0..d_dim],
                );
            }
        }
        try exp_op.expectEqual(u16, want_exp);

        const want_pool = try std.testing.allocator.alloc(u16, pool_elems);
        defer std.testing.allocator.free(want_pool);
        @memset(want_pool, 0x3C00);
        // Mode 0 writes into pool row 1 at positions 11, 12, 0.
        const w_pos = [_]usize{ 11, 12, 0 };
        for (0..2 * hkv) |kh| {
            for (w_pos, 0..) |pos_dst, t| {
                @memcpy(
                    want_pool[((1 * 2 * hkv + kh) * ring_cap + pos_dst) * d_dim ..][0..d_dim],
                    src_s[(kh * m_acc + t) * d_dim ..][0..d_dim],
                );
            }
            // Mode 1 imports wrapped rows (6, 7, 8, 0, 1 mod src_cap=9) into pool row 2 slots 0..4.
            for (0..imp_src_len) |t| {
                const sp = (imp_src_head + t) % src_cap;
                @memcpy(
                    want_pool[((imp_dst_row * 2 * hkv + kh) * ring_cap + t) * d_dim ..][0..d_dim],
                    imp_src_s[(kh * src_cap + sp) * d_dim ..][0..d_dim],
                );
            }
        }
        try pool_op.expectEqual(u16, want_pool);
        try case.finish();
    }
}


test "gpu: #667 quickgroup-fusion qs_fus__smoke_map_typed_smem_tidx 0-ULP vs CPU ref" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
    const fusion_gen = @import("qs_fusion_generated");
    const TypedSmemParams = kg_fusion.params.HostParamsType(g.graph_smoke_map_typed_smem_tidx.single);

    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x0667_8001 });
    defer case.deinit();

    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.smoke_map_typed_smem_tidx_metal_fn,
        .msl_source = fusion_gen.smoke_map_typed_smem_tidx_metal_msl,
        .math_mode = fusion_gen.smoke_map_typed_smem_tidx_metal_math_mode,
    });

    // Non-multiple-of-32 element count exercises TG tail predication (`idx >= total_elems`).
    const d = try case.dims(.{ .N = 109 });
    const n: usize = @intCast(d.N);
    var rng = test_operands.Rng.init(0x0667_8002);
    const x_host = try alloc.alloc(u16, n);
    defer alloc.free(x_host);
    for (x_host, 0..) |*v, i| {
        v.* = switch (i) {
            0 => 0x0000,
            1 => 0x8000,
            else => qs.f32ToBf16(rng.nextUnitF32() * 8.0),
        };
    }

    const x_op = try case.input("x_in", .bfloat16, &.{d.N}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = x_host },
    });
    const y1 = try case.output("y1", .bfloat16, &.{d.N}, .{ .layout = .packed_no_contract });
    const y2 = try case.output("y2", .bfloat16, &.{d.N}, .{ .layout = .packed_no_contract });

    const p: TypedSmemParams = .{ .total_elems = @intCast(n) };
    const tt = qs.op_contract.mintTestTicket();
    for ([_]*test_operands.Operand{ y1, y2 }) |dst| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso);
        try enc.setTensorReadOnly(x_op.tensor, fusionBufSlot(g.graph_smoke_map_typed_smem_tidx.single, "x_in"));
        try enc.setTensor(dst.tensor, fusionBufSlot(g.graph_smoke_map_typed_smem_tidx.single, "out_buf"));
        try enc.setValue(TypedSmemParams, &p, fusionParamsSlot(g.graph_smoke_map_typed_smem_tidx.single));
        try enc.launchThreadgroups(tt, .{ @intCast((n + 31) / 32), 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }
    try y1.expectSameAs(u16, y2);

    const want = try alloc.alloc(u16, n);
    defer alloc.free(want);
    for (0..n) |i| {
        const peer: usize = (i ^ 1) & 31;
        const mix: f32 = 9.0 * @as(f32, @floatFromInt(peer));
        want[i] = qs.f32ToBf16(qs.bf16ToF32(x_host[i]) + mix);
    }
    try y1.expectEqual(u16, want);
    try y2.expectEqual(u16, want);
    try case.finish();
}

test "gpu: #577 DRF-07 RingKvStore pins bf16 sNaN payloads (0x7f81/0xff81) bit-identically across modes 0/1/2" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
    const fgen = @import("qs_fusion_generated");

    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x0577_DF07 });
    defer case.deinit();

    const pso_sync = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fgen.drf07_ring_copy_sync_metal_fn,
        .msl_source = fgen.drf07_ring_copy_sync_metal_msl,
        .math_mode = fgen.drf07_ring_copy_sync_metal_math_mode,
    });
    const pso_exp = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fgen.drf07_ring_export_metal_fn,
        .msl_source = fgen.drf07_ring_export_metal_msl,
        .math_mode = fgen.drf07_ring_export_metal_math_mode,
    });
    const pso_imp = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fgen.drf07_pool_import_metal_fn,
        .msl_source = fgen.drf07_pool_import_metal_msl,
        .math_mode = fgen.drf07_pool_import_metal_math_mode,
    });

    const d = try case.dimsAllow(.{ .cap = 3, .hkv = 2, .m_acc = 4, .src_cap = 9, .ring_cap = 13, .d_dim = 128, .ONE = 1 }, .{ .one = &.{.ONE} });
    const cap: usize = @intCast(d.cap);
    const hkv: usize = @intCast(d.hkv);
    const m_acc: usize = @intCast(d.m_acc);
    const src_cap: usize = @intCast(d.src_cap);
    const ring_cap: usize = @intCast(d.ring_cap);
    const d_dim: usize = @intCast(d.d_dim);

    // Signaling-NaN bf16 payloads (0x7f81..0x7fbf, 0xff81..0xffbf) are quietened to
    // 0x7fc1..0x7fff / 0xffc1..0xffff by any bf16 -> f32 -> bf16 conversion; raw 16-bit
    // copy in RingKvStore must preserve every single bit identically across modes 0, 1, and 2.
    const special_bits = [_]u16{
        0x7f81, // +sNaN minimal payload (quietens to 0x7fc1 on f32 round-trip)
        0x7f82, // +sNaN payload 2
        0x7fbf, // +sNaN maximal payload
        0xff81, // -sNaN minimal payload (quietens to 0xffc1 on f32 round-trip)
        0xffbf, // -sNaN maximal payload
        0x7fc1, // +qNaN with payload
        0xffc1, // -qNaN with payload
        0x7f80, // +Inf
        0xff80, // -Inf
        0x0001, // +min subnormal
        0x8001, // -min subnormal
        0x0000, // +0
        0x8000, // -0
    };

    const src_elems = 2 * hkv * m_acc * d_dim;
    const src_host = try alloc.alloc(u16, src_elems);
    defer alloc.free(src_host);
    for (src_host, 0..) |*v, i| v.* = special_bits[i % special_bits.len];

    const imp_elems = 2 * hkv * src_cap * d_dim;
    const imp_host = try alloc.alloc(u16, imp_elems);
    defer alloc.free(imp_host);
    for (imp_host, 0..) |*v, i| v.* = special_bits[(i + 3) % special_bits.len];

    const src_op = try case.input("src_kv_snan", .bfloat16, &.{@intCast(src_elems)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = src_host },
    });
    const imp_src_op = try case.input("imp_src_kv_snan", .bfloat16, &.{@intCast(imp_elems)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = imp_host },
    });
    const pool_elems = cap * 2 * hkv * ring_cap * d_dim;
    const pool_init = try alloc.alloc(u16, pool_elems);
    defer alloc.free(pool_init);
    @memset(pool_init, 0x3C00);
    const pool_op = try case.inout("dst_pool_snan", .bfloat16, &.{@intCast(pool_elems)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = pool_init },
    });
    const exp_op = try case.output("exp_kv_snan", .bfloat16, &.{@intCast(2 * hkv * ring_cap * d_dim)}, .{ .layout = .packed_no_contract });

    const wmeta_lit = [_]i32{ 1, 11, 1, 12, 1, 0, -1, 0 };
    const wmeta_op = try case.input("wmeta_snan", .int32, &.{@intCast(m_acc * 2)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_i32 = &wmeta_lit },
    });
    const emeta_lit = [_]i32{ 1, 11, 3, @intCast(ring_cap) };
    const emeta_op = try case.input("emeta_snan", .int32, &.{4}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_i32 = &emeta_lit },
    });
    const imp_dst_row: usize = 2;
    const imp_src_head: usize = 6;
    const imp_src_len: usize = 5;
    const imeta_lit = [_]i32{
        @intCast(imp_dst_row),
        @intCast(imp_src_head),
        @intCast(imp_src_len),
        @intCast(src_cap),
        @intCast(ring_cap),
    };
    const imeta_op = try case.input("imeta_snan", .int32, &.{5}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_i32 = &imeta_lit },
    });
    const dep_init = [_]i32{7};
    const sync_init = [_]i32{0};
    const dep_op = try case.inout("dep_snan", .int32, &.{d.ONE}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_i32 = &dep_init },
    });
    const sync_op = try case.inout("sync_out_snan", .int32, &.{d.ONE}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_i32 = &sync_init },
    });

    const pw: g.Drf07RingCopySyncParams = .{
        .d_dim = @intCast(d_dim),
        .hkv = @intCast(hkv),
        .m_limit = @intCast(m_acc),
        .ring_cap = @intCast(ring_cap),
        .mode = 0,
    };
    const pe: g.Drf07RingExportParams = .{
        .d_dim = @intCast(d_dim),
        .hkv = @intCast(hkv),
        .m_limit = @intCast(ring_cap),
        .ring_cap = @intCast(ring_cap),
        .mode = 2,
    };
    const pi: g.Drf07PoolImportParams = .{
        .d_dim = @intCast(d_dim),
        .hkv = @intCast(hkv),
        .m_limit = @intCast(ring_cap),
        .ring_cap = @intCast(ring_cap),
        .mode = 1,
    };

    const tt = qs.op_contract.mintTestTicket();
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(tt, pso_sync);
    try enc.setTensorReadOnly(wmeta_op.tensor, fusionBufSlot(g.graph_drf07_ring_copy_sync.single, "ring_meta"));
    try enc.setTensorReadOnly(src_op.tensor, fusionBufSlot(g.graph_drf07_ring_copy_sync.single, "src_kv"));
    try enc.setTensor(pool_op.tensor, fusionBufSlot(g.graph_drf07_ring_copy_sync.single, "dst_kv"));
    try enc.setTensorReadOnly(dep_op.tensor, fusionBufSlot(g.graph_drf07_ring_copy_sync.single, "dep"));
    try enc.setTensor(sync_op.tensor, fusionBufSlot(g.graph_drf07_ring_copy_sync.single, "sync_out"));
    try enc.setValue(g.Drf07RingCopySyncParams, &pw, fusionParamsSlot(g.graph_drf07_ring_copy_sync.single));
    try enc.launchThreadgroups(tt, .{ 1, @intCast(2 * hkv), @intCast(m_acc) }, .{ @intCast(d_dim), 1, 1 });

    try enc.bindPipeline(tt, pso_exp);
    try enc.setTensorReadOnly(emeta_op.tensor, fusionBufSlot(g.graph_drf07_ring_export.single, "ring_meta"));
    try enc.setTensorReadOnly(pool_op.tensor, fusionBufSlot(g.graph_drf07_ring_export.single, "src_kv"));
    try enc.setTensor(exp_op.tensor, fusionBufSlot(g.graph_drf07_ring_export.single, "dst_kv"));
    try enc.setValue(g.Drf07RingExportParams, &pe, fusionParamsSlot(g.graph_drf07_ring_export.single));
    try enc.launchThreadgroups(tt, .{ 1, @intCast(2 * hkv), @intCast(ring_cap) }, .{ @intCast(d_dim), 1, 1 });

    try enc.bindPipeline(tt, pso_imp);
    try enc.setTensorReadOnly(imeta_op.tensor, fusionBufSlot(g.graph_drf07_pool_import.single, "ring_meta"));
    try enc.setTensorReadOnly(imp_src_op.tensor, fusionBufSlot(g.graph_drf07_pool_import.single, "src_kv"));
    try enc.setTensor(pool_op.tensor, fusionBufSlot(g.graph_drf07_pool_import.single, "dst_kv"));
    try enc.setTensorReadOnly(sync_op.tensor, fusionBufSlot(g.graph_drf07_pool_import.single, "dep"));
    try enc.setTensor(dep_op.tensor, fusionBufSlot(g.graph_drf07_pool_import.single, "sync_out"));
    try enc.setValue(g.Drf07PoolImportParams, &pi, fusionParamsSlot(g.graph_drf07_pool_import.single));
    try enc.launchThreadgroups(tt, .{ 1, @intCast(2 * hkv), @intCast(ring_cap) }, .{ @intCast(d_dim), 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();

    try sync_op.expectEqual(i32, &.{8});
    try dep_op.expectEqual(i32, &.{9});

    const want_exp = try alloc.alloc(u16, 2 * hkv * ring_cap * d_dim);
    defer alloc.free(want_exp);
    @memset(want_exp, 0);
    for (0..2 * hkv) |kh| {
        for (0..3) |t| {
            @memcpy(
                want_exp[(kh * ring_cap + t) * d_dim ..][0..d_dim],
                src_host[(kh * m_acc + t) * d_dim ..][0..d_dim],
            );
        }
    }
    try exp_op.expectEqual(u16, want_exp);

    const want_pool = try alloc.alloc(u16, pool_elems);
    defer alloc.free(want_pool);
    @memset(want_pool, 0x3C00);
    const w_pos = [_]usize{ 11, 12, 0 };
    for (0..2 * hkv) |kh| {
        for (w_pos, 0..) |pos_dst, t| {
            @memcpy(
                want_pool[((1 * 2 * hkv + kh) * ring_cap + pos_dst) * d_dim ..][0..d_dim],
                src_host[(kh * m_acc + t) * d_dim ..][0..d_dim],
            );
        }
        for (0..imp_src_len) |t| {
            const sp = (imp_src_head + t) % src_cap;
            @memcpy(
                want_pool[((imp_dst_row * 2 * hkv + kh) * ring_cap + t) * d_dim ..][0..d_dim],
                imp_host[(kh * src_cap + sp) * d_dim ..][0..d_dim],
            );
        }
    }
    try pool_op.expectEqual(u16, want_pool);
    // Explicitly assert the leading sNaN sentinel (0x7f81) was NOT quietened to 0x7fc1.
    try std.testing.expectEqual(@as(u16, 0x7f81), (try exp_op.logical(u16))[0]);
    try case.finish();
}

var g_bundle_fc_metallib_buf: [131072]u8 = undefined;

test "gpu: quickgroup-fusion fn_const_params specialization, fallback, cache isolation, and AOT metallib rt_jit=0" {
    const kg_common = @import("quickgroup_common");
    const kg_fusion = @import("quickgroup_fusion");
    const fc_probe_metallib = @import("fc_probe_metallib");
    const g = kg_fusion.graphs;

    var ctx = qs.Context.initBackend(std.testing.allocator, .metal) catch |err| return common.handleMissingDevice(err);
    defer ctx.deinit();

    // 1. Assemble an opt-in fn_const_params KGDAG unit from `smoke_map_scaled` with ONLY
    //    `total_elems` promoted to a Metal function constant (`scale` stays a runtime param).
    const fc_root = comptime g.graph_smoke_map_scaled.single.withFnConstParams(&.{"total_elems"});
    const fc_abi = comptime kg_fusion.params.deriveRootAbiLayout(fc_root, .metal);
    const abi_body = try kg_fusion.codegen.emitRootHeaderBody(std.testing.allocator, fc_root, fc_abi, .fast_lossless, .metal);
    defer std.testing.allocator.free(abi_body);
    const dev_body = try kg_fusion.codegen.emitDeviceKernelBody(std.testing.allocator, fc_root, fc_abi, .fast_lossless, .metal);
    defer std.testing.allocator.free(dev_body);
    const msl_src = try kg_common.assemblePortableUnits(std.testing.allocator, &.{
        .{ .name = "qs_kernel.h", .source = kg_common.QS_KERNEL_HEADER },
        .{ .name = "smoke_map_scaled_fc_metal.hpp", .source = abi_body },
        .{ .name = "fusion/map_core.qkh.hpp", .source = @embedFile("fusion_map_core_qkh") },
        .{ .name = "fusion/smoke_bf16_hooks.qkh.hpp", .source = @embedFile("fusion_smoke_bf16_hooks_qkh") },
        .{ .name = "smoke_map_scaled_fc_metal.qk.hpp", .source = dev_body },
    });
    defer std.testing.allocator.free(msl_src);

    var fc_64: qs.FnConstants = .{};
    try kg_fusion.params.putFnConst(fc_root, "total_elems", &fc_64, @as(u32, 64));
    var fc_128: qs.FnConstants = .{};
    try kg_fusion.params.putFnConst(fc_root, "total_elems", &fc_128, @as(u32, 128));

    const pso_64 = try ctx.pipelines.getOrCompileFc(ctx.dev, msl_src, "qs_fus__smoke_map_scaled", .fast, &fc_64);
    const pso_128 = try ctx.pipelines.getOrCompileFc(ctx.dev, msl_src, "qs_fus__smoke_map_scaled", .fast, &fc_128);
    const pso_none = try ctx.pipelines.getOrCompileFc(ctx.dev, msl_src, "qs_fus__smoke_map_scaled", .fast, &.none);
    try std.testing.expect(pso_64.raw != pso_128.raw);
    try std.testing.expect(pso_64.raw != pso_none.raw);
    try std.testing.expect(pso_128.raw != pso_none.raw);

    // Core-headers-before-ABI-header assembly (used by downstream fusion generators) must
    // also compile cleanly on Metal via `codegen.assembleMetalShader` without downstream
    // `#undef QS_PARAM_REF` workarounds.
    const msl_core_first = try kg_fusion.codegen.assembleMetalShader(std.testing.allocator, fc_abi, .{
        .prefix = "",
        .qs_kernel_h = kg_common.QS_KERNEL_HEADER,
        .extra_headers = @embedFile("fusion_smoke_bf16_hooks_qkh"),
        .core_headers = @embedFile("fusion_map_core_qkh"),
        .abi_hdr = abi_body,
        .dev_body = dev_body,
    });
    defer std.testing.allocator.free(msl_core_first);
    const pso_cf_64 = try ctx.pipelines.getOrCompileFc(ctx.dev, msl_core_first, "qs_fus__smoke_map_scaled", .fast, &fc_64);
    try std.testing.expect(pso_cf_64.has_fn_consts);

    // Unknown function constant index must fail closed.
    var fc_bad: qs.FnConstants = .{};
    try fc_bad.putUint32(7, 42);
    try std.testing.expectError(
        qs.Error.PipelineCompileFailed,
        ctx.pipelines.getOrCompileFc(ctx.dev, msl_src, "qs_fus__smoke_map_scaled", .fast, &fc_bad),
    );

    const n_max: usize = 128;
    const scale: f32 = 2.0;
    const sentinel: u16 = 0x5A5A;
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1695_FC01 });
    defer case.deinit();

    var x_host: [n_max]u16 = undefined;
    for (&x_host, 0..) |*v, i| {
        v.* = qs.f32ToBf16(@as(f32, @floatFromInt(i + 1)) * 0.25);
    }
    const sentinel_buf: [n_max]u16 = @splat(sentinel);
    const x_op = try case.input("fc_x_in", .bfloat16, &.{@intCast(n_max)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = &x_host },
    });
    const y_64_op = try case.inout("fc_y_64", .bfloat16, &.{@intCast(n_max)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = &sentinel_buf },
    });
    const y_128_op = try case.inout("fc_y_128", .bfloat16, &.{@intCast(n_max)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = &sentinel_buf },
    });
    const y_none_op = try case.inout("fc_y_none", .bfloat16, &.{@intCast(n_max)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = &sentinel_buf },
    });

    const tt = qs.op_contract.mintTestTicket();
    const slot_x = fusionBufSlot(fc_root, "x_in");
    const slot_out = fusionBufSlot(fc_root, "out_buf");

    // Host bind guard: if a token/element count (total_elems) is promoted to a function constant
    // at load time (pso_64 -> 64), binding a request whose Params carries a different total_elems
    // (128) MUST be refused with Error.FnConstParamMismatch instead of silently running on 64.
    const p_64: g.SmokeMapScaledParams = .{ .total_elems = 64, .scale = scale };
    const p_128: g.SmokeMapScaledParams = .{ .total_elems = 128, .scale = scale };
    const p_96: g.SmokeMapScaledParams = .{ .total_elems = 96, .scale = scale };
    const bundle_fc: qs.KernelBundle = .{
        .fn_name_z = "qs_fus__smoke_map_scaled",
        .msl_source = msl_src,
        .math_mode = .fast,
    };
    const pso_b64 = try ctx.pipelines.getOrCompileBundleFc(ctx.dev, bundle_fc, &fc_64);
    var fc_unprepared: qs.FnConstants = .{};
    try kg_fusion.params.putFnConst(fc_root, "total_elems", &fc_unprepared, @as(u32, 32));
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        // 1a. Plain enc.bindPipeline MUST refuse specialized pso_64; mismatched M=128 against
        //     pso_64 (compiled for M=64) MUST fail closed via bindSpecialized & requireAndBindSpecialized.
        try std.testing.expectError(qs.Error.UnvalidatedDispatch, enc.bindPipeline(tt, pso_64));
        try std.testing.expectError(
            qs.Error.FnConstParamMismatch,
            kg_fusion.params.bindSpecialized(fc_root, &enc, tt, pso_64, &p_128),
        );
        try std.testing.expectError(
            qs.Error.FnConstParamMismatch,
            kg_fusion.params.requireAndBindSpecialized(fc_root, ctx.dev, &ctx.pipelines, &enc, tt, bundle_fc, &fc_64, &p_128),
        );
        // 1b. Request-path requireAndBindSpecialized MUST refuse unprepared M=32 with zero compiles.
        const rt_before_req = ctx.dev.runtimeCompileCount();
        try std.testing.expectError(
            qs.Error.PipelineNotPrepared,
            kg_fusion.params.requireAndBindSpecialized(fc_root, ctx.dev, &ctx.pipelines, &enc, tt, bundle_fc, &fc_unprepared, &p_64),
        );
        try std.testing.expectEqual(rt_before_req, ctx.dev.runtimeCompileCount());

        // 1c. Matching M=64 via requireAndBindSpecialized succeeds and writes only elements 0..63.
        const bound_b64 = try kg_fusion.params.requireAndBindSpecialized(fc_root, ctx.dev, &ctx.pipelines, &enc, tt, bundle_fc, &fc_64, &p_64);
        try std.testing.expectEqual(pso_b64.raw, bound_b64.raw);
        try enc.setTensorReadOnly(x_op.tensor, slot_x);
        try enc.setTensor(y_64_op.tensor, slot_out);
        try enc.launchThreadgroups(tt, .{ 2, 1, 1 }, .{ 64, 1, 1 });

        // 1d. Matching M=128 via bindSpecialized succeeds.
        try kg_fusion.params.bindSpecialized(fc_root, &enc, tt, pso_128, &p_128);
        try enc.setTensorReadOnly(x_op.tensor, slot_x);
        try enc.setTensor(y_128_op.tensor, slot_out);
        try enc.launchThreadgroups(tt, .{ 2, 1, 1 }, .{ 64, 1, 1 });

        // 1e. Unspecialized fallback (pso_none) accepts any runtime M=96 via bindSpecialized.
        try kg_fusion.params.bindSpecialized(fc_root, &enc, tt, pso_none, &p_96);
        try enc.setTensorReadOnly(x_op.tensor, slot_x);
        try enc.setTensor(y_none_op.tensor, slot_out);
        try enc.launchThreadgroups(tt, .{ 2, 1, 1 }, .{ 64, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }

    var want_128: [n_max]u16 = undefined;
    var want_64: [n_max]u16 = undefined;
    var want_none: [n_max]u16 = undefined;
    for (0..n_max) |i| {
        const w = qs.f32ToBf16(qs.bf16ToF32(x_host[i]) * scale);
        want_128[i] = w;
        want_64[i] = if (i < 64) w else sentinel;
        want_none[i] = if (i < 96) w else sentinel;
    }
    try y_128_op.expectEqual(u16, &want_128);
    try y_64_op.expectEqual(u16, &want_64);
    try y_none_op.expectEqual(u16, &want_none);

    // 2. AOT prebuilt .metallib specialization via getOrCompileBundleFc with zero runtime JIT (rt_jit == 0).
    if (comptime fc_probe_metallib.precompile_enabled and fc_probe_metallib.entries.len >= 1) {
        const probe_bytes = fc_probe_metallib.entries[0].metallib;
        try std.testing.expect(probe_bytes.len <= g_bundle_fc_metallib_buf.len);
        @memcpy(g_bundle_fc_metallib_buf[0..probe_bytes.len], probe_bytes);
        const owned = g_bundle_fc_metallib_buf[0..probe_bytes.len];
        const fake_src = "// qs-aot-bundle-fc-test-unit\n";
        const lv = ctx.dev.info.api_version;
        const manifest = [_]qs.PrecompiledEntry{
            qs.PrecompiledEntry.init(qs.metal_units.sourceSha256(fake_src), lv, .fast),
        };
        try ctx.dev.registerPrecompiledLibrary(owned, &manifest);

        const bundle: qs.KernelBundle = .{
            .fn_name_z = "fc_opt_k",
            .msl_source = fake_src,
            .math_mode = .fast,
        };
        var fc_a: qs.FnConstants = .{};
        try fc_a.putUint32(5, 10);
        var fc_b: qs.FnConstants = .{};
        try fc_b.putUint32(5, 42);

        const rt_before = ctx.dev.runtimeCompileCount();
        const pa = try ctx.pipelines.getOrCompileBundleFc(ctx.dev, bundle, &fc_a);
        const pb = try ctx.pipelines.getOrCompileBundleFc(ctx.dev, bundle, &fc_b);
        const p0 = try ctx.pipelines.getOrCompileBundleFc(ctx.dev, bundle, &.none);
        try std.testing.expectEqual(rt_before, ctx.dev.runtimeCompileCount());
        try std.testing.expect(pa.raw != pb.raw and pa.raw != p0.raw and pb.raw != p0.raw);
        try std.testing.expectEqual(pa.raw, ctx.pipelines.findBundleFc(ctx.dev, bundle, &fc_a).?.raw);
        try std.testing.expectEqual(pb.raw, ctx.pipelines.findBundleFc(ctx.dev, bundle, &fc_b).?.raw);

        const out_a_op = try case.output("fc_out_a", .uint32, &.{1}, .{ .layout = .packed_no_contract });
        const out_b_op = try case.output("fc_out_b", .uint32, &.{1}, .{ .layout = .packed_no_contract });
        const out_0_op = try case.output("fc_out_0", .uint32, &.{1}, .{ .layout = .packed_no_contract });
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(qs.Error.UnvalidatedDispatch, enc.bindPipeline(tt, pa));
        try enc.bindSpecializedPipeline(tt, pa, &fc_a);
        try enc.setTensor(out_a_op.tensor, 0);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        try enc.bindSpecializedPipeline(tt, pb, &fc_b);
        try enc.setTensor(out_b_op.tensor, 0);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        try enc.bindPipeline(tt, p0);
        try enc.setTensor(out_0_op.tensor, 0);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
        try out_a_op.expectEqual(u32, &.{25});
        try out_b_op.expectEqual(u32, &.{57});
        try out_0_op.expectEqual(u32, &.{15});
    }
    try case.finish();
}
