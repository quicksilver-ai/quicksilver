//! quickgroup-fusion device-mode smoke, NAX fused GEMMs and PR 1b class-A rows.
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const common = @import("common.zig");
const checkOptionalNaxSection = common.checkOptionalNaxSection;
const requireNax = common.requireNax;
const lcgNext = common.lcgNext;
const randUniform = common.randUniform;

fn fusionBufSlot(comptime root: anytype, comptime name: []const u8) u32 {
    return comptime blk: {
        const kg_fusion = @import("quickgroup_fusion");
        const abi = kg_fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("unknown fusion buffer operand: " ++ name);
    };
}

fn fusionParamsSlot(comptime root: anytype) u32 {
    return comptime blk: {
        const kg_fusion = @import("quickgroup_fusion");
        const abi = kg_fusion.params.deriveRootAbiLayout(root, .metal);
        break :blk abi.params_buffer_index;
    };
}

test "gpu: quickgroup-fusion device-mode smoke (MapCore identity/scaled + RopeCore empty slot)" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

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
    const n: usize = 1000;
    var bx = try qs.Buffer.alloc(ctx.dev, n * 2);
    defer bx.deinit();
    var by_id = try qs.Buffer.alloc(ctx.dev, n * 2);
    defer by_id.deinit();
    var by_sc = try qs.Buffer.alloc(ctx.dev, n * 2);
    defer by_sc.deinit();
    var by_rope = try qs.Buffer.alloc(ctx.dev, n * 2);
    defer by_rope.deinit();

    const x_u16 = bx.sliceAs(u16, n).?;
    var st: u64 = 0xF052_1A00;
    for (x_u16, 0..) |*v, i| {
        v.* = switch (i) {
            0 => 0x0000, // +0.0
            1 => 0x8000, // -0.0 (preserved by identity; tests signed-zero fidelity)
            2 => 0x0001, // smallest positive bf16 subnormal (FP32 FTZ on Apple GPU mul)
            3 => 0x8001, // smallest negative bf16 subnormal (FP32 FTZ on Apple GPU mul)
            else => qs.f32ToBf16(randUniform(&st, -16.0, 16.0)),
        };
    }

    const tx = try bx.asTensor(&.{@intCast(n)}, .bfloat16);
    const ty_id = try by_id.asTensor(&.{@intCast(n)}, .bfloat16);
    const ty_sc = try by_sc.asTensor(&.{@intCast(n)}, .bfloat16);
    const ty_rope = try by_rope.asTensor(&.{@intCast(n)}, .bfloat16);

    const p_id: g.SmokeMapIdentityParams = .{ .total_elems = @intCast(n) };
    const scale: f32 = 1.75;
    const p_sc: g.SmokeMapScaledParams = .{ .total_elems = @intCast(n), .scale = scale };
    const p_rope: g.SmokeRopeEmptyParams = .{ .total_elems = @intCast(n) };

    const tt = qs.op_contract.mintTestTicket();
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();

    // 1. Identity MapCore (empty chains): buffer & Params slots derived from RootAbiLayout.
    try enc.bindPipeline(tt, pso_id);
    try enc.setTensorReadOnly(tx, fusionBufSlot(g.graph_smoke_map_identity.single, "x_in"));
    try enc.setTensor(ty_id, fusionBufSlot(g.graph_smoke_map_identity.single, "out_buf"));
    try enc.setValue(g.SmokeMapIdentityParams, &p_id, fusionParamsSlot(g.graph_smoke_map_identity.single));
    try enc.launchThreadgroups(tt, .{ @intCast((n + 63) / 64), 1, 1 }, .{ 64, 1, 1 });

    // 2. Chained ScaleF32Hook <- Bf16ElemLoader MapCore.
    try enc.bindPipeline(tt, pso_sc);
    try enc.setTensorReadOnly(tx, fusionBufSlot(g.graph_smoke_map_scaled.single, "x_in"));
    try enc.setTensor(ty_sc, fusionBufSlot(g.graph_smoke_map_scaled.single, "out_buf"));
    try enc.setValue(g.SmokeMapScaledParams, &p_sc, fusionParamsSlot(g.graph_smoke_map_scaled.single));
    try enc.launchThreadgroups(tt, .{ @intCast((n + 63) / 64), 1, 1 }, .{ 64, 1, 1 });

    // 3. RopeCore with empty optional `.epilogue = null` slot.
    try enc.bindPipeline(tt, pso_rope);
    try enc.setTensorReadOnly(tx, fusionBufSlot(g.graph_smoke_rope_empty.single, "q_in"));
    try enc.setTensor(ty_rope, fusionBufSlot(g.graph_smoke_rope_empty.single, "q_out"));
    try enc.setValue(g.SmokeRopeEmptyParams, &p_rope, fusionParamsSlot(g.graph_smoke_rope_empty.single));
    try enc.launchThreadgroups(tt, .{ @intCast((n + 63) / 64), 1, 1 }, .{ 64, 1, 1 });

    enc.end();
    _ = try cb.commitAndWait();

    // Verify 0-ULP bit-for-bit parity on all three generated kernels.
    const got_id = by_id.sliceAs(u16, n).?;
    const got_sc = by_sc.sliceAs(u16, n).?;
    const got_rope = by_rope.sliceAs(u16, n).?;
    try std.testing.expectEqualSlices(u16, x_u16, got_id);
    try std.testing.expectEqualSlices(u16, x_u16, got_rope);

    // Normal values (indices >= 4) and +/-0.0 match CPU RNE bit-for-bit.
    // Inputs 2 and 3 are BF16 subnormals whose FP32 multiply reflects Apple GPU flush-to-zero (MSL §7.4).
    for (0..n) |i| {
        const xf = qs.bf16ToF32(x_u16[i]);
        const expected = if (i == 2 or i == 3)
            qs.f32ToBf16(0.0 * scale)
        else
            qs.f32ToBf16(xf * scale);
        if (i == 3) {
            try std.testing.expect(got_sc[i] == 0x8000 or got_sc[i] == 0x0000);
        } else {
            try std.testing.expectEqual(expected, got_sc[i]);
        }
    }
}

fn splitmixSignNeg(k: u64) bool {
    var z: u64 = k +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return (z & 1) != 0;
}

fn fwht256CpuRef(v: *[256]f32) void {
    var bit: usize = 1;
    while (bit < 256) : (bit <<= 1) {
        var i: usize = 0;
        while (i < 256) : (i += 1) {
            if ((i & bit) == 0) {
                const a = v[i];
                const b = v[i | bit];
                v[i] = a + b;
                v[i | bit] = a - b;
            }
        }
    }
    const inv_s256: f32 = @bitCast(@as(u32, 0x3D800000));
    for (v) |*x| x.* *= inv_s256;
}

test "gpu: quickgroup-fusion NAX fused GEMMs (LIN-04 B256F, B/R, Split-K=2 + MOE-11 SwiGLU/FWHT256/Quant)" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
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

    var st: u64 = 0xF054_0A11;

    // ── 1 & 2: LIN-04 B256F (WROW=0) and B/R (WROW=1) with non-tile-multiple M=96, N=192, K=1024 ──
    {
        const M: usize = 96;
        const N: usize = 192;
        const K: usize = 1024;
        const FG: usize = 256;
        const NB: usize = K / FG;

        var bx_q = try qs.Buffer.alloc(ctx.dev, M * K);
        defer bx_q.deinit();
        var bw_q = try qs.Buffer.alloc(ctx.dev, N * K);
        defer bw_q.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, NB * M * 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, NB * N * 4);
        defer bw_s.deinit();
        var bw_sr = try qs.Buffer.alloc(ctx.dev, N * 4);
        defer bw_sr.deinit();
        var by_b256f = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_b256f.deinit();
        var by_b256f_128x64 = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_b256f_128x64.deinit();
        var by_br = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_br.deinit();

        const xq = bx_q.sliceAs(i8, M * K).?;
        const wq = bw_q.sliceAs(i8, N * K).?;
        const xs = bx_s.sliceAs(f32, NB * M).?;
        const ws = bw_s.sliceAs(f32, NB * N).?;
        const wsr = bw_sr.sliceAs(f32, N).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (xs) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (wsr) |*v| v.* = randUniform(&st, 0.002, 0.04);

        const tx_q = try bx_q.asTensor(&.{ @intCast(M), @intCast(K) }, .int8);
        const tw_q = try bw_q.asTensor(&.{ @intCast(N), @intCast(K) }, .int8);
        const tx_s = try bx_s.asTensor(&.{ @intCast(NB), @intCast(M) }, .float32);
        const tw_s = try bw_s.asTensor(&.{ @intCast(NB), @intCast(N) }, .float32);
        const tw_sr = try bw_sr.asTensor(&.{@intCast(N)}, .float32);
        const ty_b256f = try by_b256f.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_br = try by_br.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        const p1: g.NaxGemmI8B256fBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const p2: g.NaxGemmI8BrBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_b256f);
        try enc.setTensorReadOnly(tx_q, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "x_q"));
        try enc.setTensorReadOnly(tw_q, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "w_q"));
        try enc.setTensorReadOnly(tx_s, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "x_s"));
        try enc.setTensorReadOnly(tw_s, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "w_s"));
        try enc.setTensor(ty_b256f, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8B256fBf16Params, &p1, fusionParamsSlot(g.graph_nax_gemm_i8_b256f_bf16.single));
        const lin04_tiles = ((M + 63) / 64) * ((N + 127) / 128);
        try enc.launchThreadgroups(tt, .{ @intCast(lin04_tiles), 1, 1 }, .{ 256, 1, 1 });

        const ty_b256f_128x64 = try by_b256f_128x64.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const p1_128x64: g.NaxGemmI8B256f128x64Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        try enc.bindPipeline(tt, pso_b256f_128x64);
        try enc.setTensorReadOnly(tx_q, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "x_q"));
        try enc.setTensorReadOnly(tw_q, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "w_q"));
        try enc.setTensorReadOnly(tx_s, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "x_s"));
        try enc.setTensorReadOnly(tw_s, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "w_s"));
        try enc.setTensor(ty_b256f_128x64, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8B256f128x64Bf16Params, &p1_128x64, fusionParamsSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single));
        const lin04_128x64_tiles = ((M + 127) / 128) * ((N + 63) / 64);
        try enc.launchThreadgroups(tt, .{ @intCast(lin04_128x64_tiles), 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_br);
        try enc.setTensorReadOnly(tx_q, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "x_q"));
        try enc.setTensorReadOnly(tw_q, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "w_q"));
        try enc.setTensorReadOnly(tx_s, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "x_s"));
        try enc.setTensorReadOnly(tw_sr, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "w_s"));
        try enc.setTensor(ty_br, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8BrBf16Params, &p2, fusionParamsSlot(g.graph_nax_gemm_i8_br_bf16.single));
        try enc.launchThreadgroups(tt, .{ @intCast(lin04_tiles), 1, 1 }, .{ 256, 1, 1 });

        enc.end();
        _ = try cb.commitAndWait();

        const got_b256f = by_b256f.sliceAs(u16, M * N).?;
        const got_b256f_128x64 = by_b256f_128x64.sliceAs(u16, M * N).?;
        const got_br = by_br.sliceAs(u16, M * N).?;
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
                    acc_b256f = @mulAdd(f32, dot_f, xs[blk * M + m] * ws[blk * N + n], acc_b256f);
                    acc_br = @mulAdd(f32, dot_f, xs[blk * M + m], acc_br);
                }
                try std.testing.expectEqual(qs.f32ToBf16(acc_b256f), got_b256f[m * N + n]);
                try std.testing.expectEqual(got_b256f[m * N + n], got_b256f_128x64[m * N + n]);
                try std.testing.expectEqual(qs.f32ToBf16(acc_br * wsr[n]), got_br[m * N + n]);
            }
        }
    }

    // ── 3: LIN-04 X7 TwoStage Split-K=2 (M=96, N=192, K=2048 -> Stage 1 partials -> Stage 2 reduce) ──
    {
        const M: usize = 96;
        const N: usize = 192;
        const K: usize = 2048;
        const FG: usize = 256;
        const SPLIT: usize = 2;
        const NB: usize = K / FG;
        const NB_S: usize = NB / SPLIT;

        var bx_q = try qs.Buffer.alloc(ctx.dev, M * K);
        defer bx_q.deinit();
        var bw_q = try qs.Buffer.alloc(ctx.dev, N * K);
        defer bw_q.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, NB * M * 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, NB * N * 4);
        defer bw_s.deinit();
        var by_part = try qs.Buffer.alloc(ctx.dev, SPLIT * M * N * 4);
        defer by_part.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_out.deinit();

        const xq = bx_q.sliceAs(i8, M * K).?;
        const wq = bw_q.sliceAs(i8, N * K).?;
        const xs = bx_s.sliceAs(f32, NB * M).?;
        const ws = bw_s.sliceAs(f32, NB * N).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (xs) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);

        const tx_q = try bx_q.asTensor(&.{ @intCast(M), @intCast(K) }, .int8);
        const tw_q = try bw_q.asTensor(&.{ @intCast(N), @intCast(K) }, .int8);
        const tx_s = try bx_s.asTensor(&.{ @intCast(NB), @intCast(M) }, .float32);
        const tw_s = try bw_s.asTensor(&.{ @intCast(NB), @intCast(N) }, .float32);
        const ty_part = try by_part.asTensor(&.{ @intCast(SPLIT * M), @intCast(N) }, .float32);
        const ty_out = try by_out.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        const s1 = g.graph_nax_gemm_i8_b256f_splitk2.two_stage.stage1;
        const s2 = g.graph_nax_gemm_i8_b256f_splitk2.two_stage.stage2;
        const ps1: g.NaxGemmI8B256fSplitK2S1Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const ps2: g.NaxGemmI8B256fSplitK2S2Params = .{ .total_elems = @intCast(M * N), .split_k = @intCast(SPLIT) };

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_sk1);
        try enc.setTensorReadOnly(tx_q, fusionBufSlot(s1, "x_q"));
        try enc.setTensorReadOnly(tw_q, fusionBufSlot(s1, "w_q"));
        try enc.setTensorReadOnly(tx_s, fusionBufSlot(s1, "x_s"));
        try enc.setTensorReadOnly(tw_s, fusionBufSlot(s1, "w_s"));
        try enc.setTensor(ty_part, fusionBufSlot(s1, "y_part"));
        try enc.setValue(g.NaxGemmI8B256fSplitK2S1Params, &ps1, fusionParamsSlot(s1));
        const sk_tiles = ((M + 63) / 64) * ((N + 127) / 128) * SPLIT;
        try enc.launchThreadgroups(tt, .{ @intCast(sk_tiles), 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_sk2);
        try enc.setTensorReadOnly(ty_part, fusionBufSlot(s2, "part_in"));
        try enc.setTensor(ty_out, fusionBufSlot(s2, "out_buf"));
        try enc.setValue(g.NaxGemmI8B256fSplitK2S2Params, &ps2, fusionParamsSlot(s2));
        try enc.launchThreadgroups(tt, .{ @intCast((M * N + 63) / 64), 1, 1 }, .{ 64, 1, 1 });

        enc.end();
        _ = try cb.commitAndWait();

        const got_sk = by_out.sliceAs(u16, M * N).?;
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
                    p0 = @mulAdd(f32, @as(f32, @floatFromInt(d0)), xs[blk * M + m] * ws[blk * N + n], p0);
                    p1_acc = @mulAdd(f32, @as(f32, @floatFromInt(d1)), xs[(NB_S + blk) * M + m] * ws[(NB_S + blk) * N + n], p1_acc);
                }
                try std.testing.expectEqual(qs.f32ToBf16(p0 + p1_acc), got_sk[m * N + n]);
            }
        }
    }

    // ── 4: MOE-11 Paired Gate/Up + B256F fold + SwiGLU + Splitmix64 + FWHT256 + INT8 Quant ──
    {
        const M: usize = 40; // partial second row tile (BM=32 -> 32 + 8)
        const INTER: usize = 512; // 2 blocks of 256
        const K: usize = 1024;
        const FG: usize = 256;
        const KG: usize = K / FG;
        const NB_I: usize = INTER / 256;
        const floor_s: f32 = 1e-12;

        var bx_q = try qs.Buffer.alloc(ctx.dev, M * K);
        defer bx_q.deinit();
        var bw_gu = try qs.Buffer.alloc(ctx.dev, 2 * INTER * K);
        defer bw_gu.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, KG * M * 4);
        defer bx_s.deinit();
        var bws_gu = try qs.Buffer.alloc(ctx.dev, KG * 2 * INTER * 4);
        defer bws_gu.deinit();
        var bact_s = try qs.Buffer.alloc(ctx.dev, NB_I * M * 4);
        defer bact_s.deinit();
        var bact_q = try qs.Buffer.alloc(ctx.dev, M * INTER);
        defer bact_q.deinit();

        const xq = bx_q.sliceAs(i8, M * K).?;
        const wgu = bw_gu.sliceAs(i8, 2 * INTER * K).?;
        const xs = bx_s.sliceAs(f32, KG * M).?;
        const wsgu = bws_gu.sliceAs(f32, KG * 2 * INTER).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (wgu) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (xs) |*v| v.* = randUniform(&st, 0.002, 0.02);
        for (wsgu) |*v| v.* = randUniform(&st, 0.002, 0.02);

        const tx_q = try bx_q.asTensor(&.{ @intCast(M), @intCast(K) }, .int8);
        const tw_gu = try bw_gu.asTensor(&.{ @intCast(2 * INTER), @intCast(K) }, .int8);
        const tx_s = try bx_s.asTensor(&.{ @intCast(KG), @intCast(M) }, .float32);
        const tws_gu = try bws_gu.asTensor(&.{ @intCast(KG), @intCast(2 * INTER) }, .float32);
        const tact_s = try bact_s.asTensor(&.{ @intCast(NB_I), @intCast(M) }, .float32);
        const tact_q = try bact_q.asTensor(&.{ @intCast(M), @intCast(INTER) }, .int8);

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
        try enc.setTensorReadOnly(tx_q, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "x_q"));
        try enc.setTensorReadOnly(tw_gu, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "w_gu"));
        try enc.setTensorReadOnly(tx_s, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "x_s"));
        try enc.setTensorReadOnly(tws_gu, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "ws_gu"));
        try enc.setTensor(tact_s, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "act_s"));
        try enc.setTensor(tact_q, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "act_q"));
        try enc.setValue(g.NaxGemmI8SwigluFwhtQuantParams, &pm, fusionParamsSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single));
        const grid_x = ((M + 31) / 32) * NB_I;
        try enc.launchThreadgroups(tt, .{ @intCast(grid_x), 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const got_s = bact_s.sliceAs(f32, NB_I * M).?;
        const got_q = bact_q.sliceAs(i8, M * INTER).?;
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
                        const s_x = xs[blk * M + m];
                        const s_wg = wsgu[blk * (2 * INTER) + col];
                        const s_wu = wsgu[blk * (2 * INTER) + INTER + col];
                        ag = @mulAdd(f32, @as(f32, @floatFromInt(dg)), s_x * s_wg, ag);
                        au = @mulAdd(f32, @as(f32, @floatFromInt(du)), s_x * s_wu, au);
                    }
                    const sw = (ag / (1.0 + @exp(-ag))) * au;
                    vec[c_idx] = if (splitmixSignNeg(@intCast(col))) -sw else sw;
                }
                fwht256CpuRef(&vec);
                var amax: f32 = 0.0;
                for (vec) |v| amax = @max(amax, @abs(v));
                const ref_sv = @max(amax / 127.0, floor_s);
                const got_sv = got_s[bi * M + m];
                // Allow <= 2 ULP on act_s for metal::exp vs host @exp; verify exact quantization parity.
                const ref_bits: u32 = @bitCast(ref_sv);
                const got_bits: u32 = @bitCast(got_sv);
                const ulp_diff = if (ref_bits > got_bits) ref_bits - got_bits else got_bits - ref_bits;
                try std.testing.expect(ulp_diff <= 2);

                const inv_sv = 1.0 / got_sv;
                for (0..256) |c_idx| {
                    const q_ref: i8 = @intFromFloat(std.math.clamp(@round(vec[c_idx] * inv_sv), -127.0, 127.0));
                    const q_got = got_q[m * INTER + n_base + c_idx];
                    const q_diff = @abs(@as(i32, q_got) - @as(i32, q_ref));
                    try std.testing.expect(q_diff <= 1);
                }
            }
        }
    }

    // ── 5: LIN-02 Narrow NAX INT8 B256F (32x64x256 NSG=4, row-major [M, K/256] scales, M=24, N=192, K=1024) ──
    {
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

        const M: usize = 24; // decode verify batch M in 16..32, partial BM=32 tile
        const N: usize = 192;
        const K: usize = 1024;
        const FG: usize = 256;
        const NB: usize = K / FG;

        var bx_q = try qs.Buffer.alloc(ctx.dev, M * K);
        defer bx_q.deinit();
        var bw_q = try qs.Buffer.alloc(ctx.dev, N * K);
        defer bw_q.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, M * NB * 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, N * NB * 4);
        defer bw_s.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_out.deinit();

        const xq = bx_q.sliceAs(i8, M * K).?;
        const wq = bw_q.sliceAs(i8, N * K).?;
        const xs = bx_s.sliceAs(f32, M * NB).?;
        const ws = bw_s.sliceAs(f32, N * NB).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (xs) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);

        const tx_q = try bx_q.asTensor(&.{ @intCast(M), @intCast(K) }, .int8);
        const tw_q = try bw_q.asTensor(&.{ @intCast(N), @intCast(K) }, .int8);
        const tx_s = try bx_s.asTensor(&.{ @intCast(M), @intCast(NB) }, .float32);
        const tw_s = try bw_s.asTensor(&.{ @intCast(N), @intCast(NB) }, .float32);
        const ty_out = try by_out.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        const tt = qs.op_contract.mintTestTicket();
        const pn: g.NaxGemmI8NarrowB256fBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_narrow);
        try enc.setTensorReadOnly(tx_q, fusionBufSlot(g.graph_nax_gemm_i8_narrow_b256f_bf16.single, "x_q"));
        try enc.setTensorReadOnly(tw_q, fusionBufSlot(g.graph_nax_gemm_i8_narrow_b256f_bf16.single, "w_q"));
        try enc.setTensorReadOnly(tx_s, fusionBufSlot(g.graph_nax_gemm_i8_narrow_b256f_bf16.single, "x_s"));
        try enc.setTensorReadOnly(tw_s, fusionBufSlot(g.graph_nax_gemm_i8_narrow_b256f_bf16.single, "w_s"));
        try enc.setTensor(ty_out, fusionBufSlot(g.graph_nax_gemm_i8_narrow_b256f_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8NarrowB256fBf16Params, &pn, fusionParamsSlot(g.graph_nax_gemm_i8_narrow_b256f_bf16.single));
        try enc.launchThreadgroups(tt, .{ @intCast((N + 63) / 64), @intCast((M + 31) / 32), 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const got_n = by_out.sliceAs(u16, M * N).?;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f32 = 0.0;
                for (0..NB) |blk| {
                    var dot: i32 = 0;
                    const k0 = blk * FG;
                    for (0..FG) |kk| {
                        dot += @as(i32, xq[m * K + k0 + kk]) * @as(i32, wq[n * K + k0 + kk]);
                    }
                    acc = @mulAdd(f32, @as(f32, @floatFromInt(dot)), xs[m * NB + blk] * ws[n * NB + blk], acc);
                }
                try std.testing.expectEqual(qs.f32ToBf16(acc), got_n[m * N + n]);
            }
        }
    }

    // ── 6: LIN-03 W8A16 NAX GEMV/GEMM (16x64x256 NSG=4 CB=2 KS=2, bf16 x_rot x int8 w_q -> bf16, M=24, N=192, K=1024) ──
    {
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

        const M: usize = 24;
        const N: usize = 192;
        const K: usize = 1024;
        const FG: usize = 256;
        const NB: usize = K / FG;

        var bx_rot = try qs.Buffer.alloc(ctx.dev, M * K * 2);
        defer bx_rot.deinit();
        var bw_q = try qs.Buffer.alloc(ctx.dev, N * K);
        defer bw_q.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, NB * N * 4);
        defer bw_s.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_out.deinit();

        const xrot = bx_rot.sliceAs(u16, M * K).?;
        const wq = bw_q.sliceAs(i8, N * K).?;
        const ws = bw_s.sliceAs(f32, NB * N).?;
        for (xrot) |*v| v.* = qs.f32ToBf16(randUniform(&st, -2.0, 2.0));
        for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);

        const tx_rot = try bx_rot.asTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
        const tw_q = try bw_q.asTensor(&.{ @intCast(N), @intCast(K) }, .int8);
        const tw_s = try bw_s.asTensor(&.{ @intCast(NB), @intCast(N) }, .float32);
        const ty_out = try by_out.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        const tt = qs.op_contract.mintTestTicket();
        const pw: g.NaxW8a16B256fBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_w8a16);
        try enc.setTensorReadOnly(tx_rot, fusionBufSlot(g.graph_nax_w8a16_b256f_bf16.single, "x_rot"));
        try enc.setTensorReadOnly(tw_q, fusionBufSlot(g.graph_nax_w8a16_b256f_bf16.single, "w_q"));
        try enc.setTensorReadOnly(tw_s, fusionBufSlot(g.graph_nax_w8a16_b256f_bf16.single, "w_s"));
        try enc.setTensor(ty_out, fusionBufSlot(g.graph_nax_w8a16_b256f_bf16.single, "y_out"));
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
        var by_out_ks4 = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_out_ks4.deinit();
        const ty_out_ks4 = try by_out_ks4.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const pw4: g.NaxW8a16B256fBn32Ks4Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        try enc.bindPipeline(tt, pso_w8a16_ks4);
        try enc.setTensorReadOnly(tx_rot, fusionBufSlot(g.graph_nax_w8a16_b256f_bn32_ks4_bf16.single, "x_rot"));
        try enc.setTensorReadOnly(tw_q, fusionBufSlot(g.graph_nax_w8a16_b256f_bn32_ks4_bf16.single, "w_q"));
        try enc.setTensorReadOnly(tw_s, fusionBufSlot(g.graph_nax_w8a16_b256f_bn32_ks4_bf16.single, "w_s"));
        try enc.setTensor(ty_out_ks4, fusionBufSlot(g.graph_nax_w8a16_b256f_bn32_ks4_bf16.single, "y_out"));
        try enc.setValue(g.NaxW8a16B256fBn32Ks4Bf16Params, &pw4, fusionParamsSlot(g.graph_nax_w8a16_b256f_bn32_ks4_bf16.single));
        try enc.launchThreadgroups(tt, .{ @intCast((N + 31) / 32), @intCast((M + 15) / 16), 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const got_w = by_out.sliceAs(u16, M * N).?;
        const got_w4 = by_out_ks4.sliceAs(u16, M * N).?;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc0: f32 = 0.0;
                var acc1: f32 = 0.0;
                for (0..NB) |blk| {
                    var dot: f64 = 0.0;
                    const k0 = blk * FG;
                    for (0..FG) |kk| {
                        dot += @as(f64, qs.bf16ToF32(xrot[m * K + k0 + kk])) * @as(f64, @floatFromInt(wq[n * K + k0 + kk]));
                    }
                    const dot_f: f32 = @floatCast(dot);
                    if (blk < NB / 2) {
                        acc0 = @mulAdd(f32, dot_f, ws[blk * N + n], acc0);
                    } else {
                        acc1 = @mulAdd(f32, dot_f, ws[blk * N + n], acc1);
                    }
                }
                const ref = qs.bf16ToF32(qs.f32ToBf16(acc0 + acc1));
                const got = qs.bf16ToF32(got_w[m * N + n]);
                const got4 = qs.bf16ToF32(got_w4[m * N + n]);
                const tol = @max(@as(f32, 0.05), @abs(ref) * 0.02);
                try std.testing.expect(@abs(got - ref) <= tol);
                try std.testing.expect(@abs(got4 - ref) <= tol);
            }
        }
    }
}

fn splitmixSignRef(k: u64) f32 {
    var z: u64 = k +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return if ((z & 1) == 0) 1.0 else -1.0;
}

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

test "gpu: quickgroup-fusion PR 1b class-A rows (DRF-04..07, ATT-02, ATT-04, EPI-01)" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
    const fgen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var st: u64 = 0xF052_1B00;

    // ── 1. DRF-04: SwiGLU on split gate/up BF16 ──
    {
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.drf04_swiglu_metal_fn,
            .msl_source = fgen.drf04_swiglu_metal_msl,
            .math_mode = fgen.drf04_swiglu_metal_math_mode,
        });
        const b_tok: usize = 2;
        const inter: usize = 6144;
        const total = b_tok * inter;
        var b_gu = try qs.Buffer.alloc(ctx.dev, b_tok * 2 * inter * 2);
        defer b_gu.deinit();
        var b_act = try qs.Buffer.alloc(ctx.dev, total * 2);
        defer b_act.deinit();
        const gu_s = b_gu.sliceAs(u16, b_tok * 2 * inter).?;
        for (gu_s) |*x| x.* = qs.f32ToBf16(randUniform(&st, -4.0, 4.0));

        const p: g.Drf04SwigluParams = .{ .total_elems = @intCast(total), .inter = @intCast(inter) };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setTensorReadOnly(try b_gu.asTensor(&.{@intCast(b_tok * 2 * inter)}, .bfloat16), fusionBufSlot(g.graph_drf04_swiglu.single, "gu"));
        try enc.setTensor(try b_act.asTensor(&.{@intCast(total)}, .bfloat16), fusionBufSlot(g.graph_drf04_swiglu.single, "act"));
        try enc.setValue(g.Drf04SwigluParams, &p, fusionParamsSlot(g.graph_drf04_swiglu.single));
        try enc.dispatchThreadgroups(.{ @intCast((total + 255) / 256), 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const got = b_act.sliceAs(u16, total).?;
        for (0..b_tok) |t| {
            for (0..inter) |c_i| {
                const gv = qs.bf16ToF32(gu_s[t * 2 * inter + c_i]);
                const uv = qs.bf16ToF32(gu_s[t * 2 * inter + inter + c_i]);
                const ref = (gv / (1.0 + @exp(-gv))) * uv;
                const got_f = qs.bf16ToF32(got[t * inter + c_i]);
                try std.testing.expect(@abs(got_f - ref) <= @max(1e-2, 2e-2 * @abs(ref)));
            }
        }
    }

    // ── 2. EPI-01: attnGateMulRot (Fwht256Core + TransposedAttnGateLoader -> SplitmixSignHook + StoreBf16RowElem) ──
    {
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.epi01_attn_gate_mul_rot_metal_fn,
            .msl_source = fgen.epi01_attn_gate_mul_rot_metal_msl,
            .math_mode = fgen.epi01_attn_gate_mul_rot_metal_math_mode,
        });
        const h_count: usize = 4;
        const m_rows: usize = 4;
        const q_stride: usize = h_count * 512 + 128;
        var b_attn = try qs.Buffer.alloc(ctx.dev, h_count * m_rows * 256 * 2);
        defer b_attn.deinit();
        var b_qp = try qs.Buffer.alloc(ctx.dev, m_rows * q_stride * 2);
        defer b_qp.deinit();
        var b_out = try qs.Buffer.alloc(ctx.dev, m_rows * h_count * 256 * 2);
        defer b_out.deinit();
        const attn_s = b_attn.sliceAs(u16, h_count * m_rows * 256).?;
        const qp_s = b_qp.sliceAs(u16, m_rows * q_stride).?;
        for (attn_s) |*x| x.* = qs.f32ToBf16(randUniform(&st, -2.0, 2.0));
        for (qp_s) |*x| x.* = qs.f32ToBf16(randUniform(&st, -3.0, 3.0));

        const p: g.Epi01AttnGateMulRotParams = .{
            .m_rows = @intCast(m_rows),
            .h_count = @intCast(h_count),
            .q_stride = @intCast(q_stride),
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setTensorReadOnly(try b_attn.asTensor(&.{@intCast(attn_s.len)}, .bfloat16), fusionBufSlot(g.graph_epi01_attn_gate_mul_rot.single, "attn_out"));
        try enc.setTensorReadOnly(try b_qp.asTensor(&.{@intCast(qp_s.len)}, .bfloat16), fusionBufSlot(g.graph_epi01_attn_gate_mul_rot.single, "q_proj"));
        try enc.setTensor(try b_out.asTensor(&.{@intCast(m_rows * h_count * 256)}, .bfloat16), fusionBufSlot(g.graph_epi01_attn_gate_mul_rot.single, "x_rot"));
        try enc.setValue(g.Epi01AttnGateMulRotParams, &p, fusionParamsSlot(g.graph_epi01_attn_gate_mul_rot.single));
        try enc.dispatchThreadgroups(.{ @intCast(h_count), @intCast(m_rows), 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const got = b_out.sliceAs(u16, m_rows * h_count * 256).?;
        for (0..m_rows) |m| {
            for (0..h_count) |h| {
                var blk: [256]f32 = undefined;
                for (0..256) |k| {
                    const a = qs.bf16ToF32(attn_s[(h * m_rows + m) * 256 + k]);
                    const gv = qs.bf16ToF32(qp_s[m * q_stride + h * 512 + 256 + k]);
                    const sig = 1.0 / (1.0 + @exp(-gv));
                    blk[k] = a * sig * splitmixSignRef(@intCast(h * 256 + k));
                }
                fwht256Ref(&blk);
                for (0..256) |k| {
                    const got_f = qs.bf16ToF32(got[m * h_count * 256 + h * 256 + k]);
                    try std.testing.expect(@abs(got_f - blk[k]) <= @max(2e-2, 2e-2 * @abs(blk[k])));
                }
            }
        }
    }

    // ── 3. ATT-04: RowQuantCore (out=f32, scales) + StoreQuantI8 (out=i8, q_out) ──
    {
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.att04_row_quant_i8_metal_fn,
            .msl_source = fgen.att04_row_quant_i8_metal_msl,
            .math_mode = fgen.att04_row_quant_i8_metal_math_mode,
        });
        const num_rows: usize = 32;
        var b_x = try qs.Buffer.alloc(ctx.dev, num_rows * 128 * 2);
        defer b_x.deinit();
        var b_q = try qs.Buffer.alloc(ctx.dev, num_rows * 128);
        defer b_q.deinit();
        var b_sc = try qs.Buffer.alloc(ctx.dev, num_rows * 4);
        defer b_sc.deinit();
        const x_s = b_x.sliceAs(u16, num_rows * 128).?;
        for (x_s) |*x| x.* = qs.f32ToBf16(randUniform(&st, -10.0, 10.0));

        const eps: f32 = 1e-20;
        const p: g.Att04RowQuantI8Params = .{ .num_rows = @intCast(num_rows), .use_divide = 1, .eps = eps };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setTensor(try b_sc.asTensor(&.{@intCast(num_rows)}, .float32), fusionBufSlot(g.graph_att04_row_quant_i8.single, "scales"));
        try enc.setTensorReadOnly(try b_x.asTensor(&.{@intCast(x_s.len)}, .bfloat16), fusionBufSlot(g.graph_att04_row_quant_i8.single, "x_in"));
        try enc.setTensor(try b_q.asTensor(&.{@intCast(num_rows * 128)}, .int8), fusionBufSlot(g.graph_att04_row_quant_i8.single, "q_out"));
        try enc.setValue(g.Att04RowQuantI8Params, &p, fusionParamsSlot(g.graph_att04_row_quant_i8.single));
        try enc.dispatchThreadgroups(.{ @intCast((num_rows + 3) / 4), 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const got_q = b_q.sliceAs(i8, num_rows * 128).?;
        const got_sc = b_sc.sliceAs(f32, num_rows).?;
        for (0..num_rows) |r| {
            var amax: f32 = 0.0;
            for (0..128) |c_i| amax = @max(amax, @abs(qs.bf16ToF32(x_s[r * 128 + c_i])));
            const sc = @max(amax, eps) / 127.0;
            try std.testing.expectEqual(@as(u32, @bitCast(sc)), @as(u32, @bitCast(got_sc[r])));
            for (0..128) |c_i| {
                const v = qs.bf16ToF32(x_s[r * 128 + c_i]) / sc;
                const rq = std.math.clamp(@as(i32, @intFromFloat(@round(v))), -127, 127);
                try std.testing.expect(@abs(@as(i32, got_q[r * 128 + c_i]) - rq) <= 1);
            }
        }
    }

    // ── 4. ATT-02: IdxQNormRopeCore (posarr + offset modes, partial RoPE=64, intermediate bf16 round) ──
    {
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.att02_idx_q_norm_rope_metal_fn,
            .msl_source = fgen.att02_idx_q_norm_rope_metal_msl,
            .math_mode = fgen.att02_idx_q_norm_rope_metal_math_mode,
        });
        const n_q: usize = 8;
        const qk_stride: usize = 1024;
        var b_qk = try qs.Buffer.alloc(ctx.dev, n_q * qk_stride * 2);
        defer b_qk.deinit();
        var b_qn = try qs.Buffer.alloc(ctx.dev, 128 * 2);
        defer b_qn.deinit();
        var b_pos = try qs.Buffer.alloc(ctx.dev, n_q * 4);
        defer b_pos.deinit();
        var b_out = try qs.Buffer.alloc(ctx.dev, 4 * n_q * 128 * 2);
        defer b_out.deinit();
        const qk_s = b_qk.sliceAs(u16, n_q * qk_stride).?;
        const qn_s = b_qn.sliceAs(u16, 128).?;
        const pos_s = b_pos.sliceAs(i32, n_q).?;
        for (qk_s) |*x| x.* = qs.f32ToBf16(randUniform(&st, -2.0, 2.0));
        for (qn_s) |*x| x.* = qs.f32ToBf16(randUniform(&st, 0.5, 1.5));
        for (pos_s, 0..) |*x, i| x.* = @intCast(100 + i * 3);

        const eps: f32 = 1e-6;
        const theta: f32 = 10_000_000.0;
        const p: g.Att02IdxQNormRopeParams = .{
            .n_q = @intCast(n_q),
            .rope_dims = 64,
            .use_offset = 0,
            .offset = 0,
            .rope_theta = theta,
            .eps = eps,
            .qk_stride = @intCast(qk_stride),
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setTensorReadOnly(try b_qn.asTensor(&.{128}, .bfloat16), fusionBufSlot(g.graph_att02_idx_q_norm_rope.single, "q_norm"));
        try enc.setTensorReadOnly(try b_pos.asTensor(&.{@intCast(n_q)}, .int32), fusionBufSlot(g.graph_att02_idx_q_norm_rope.single, "pos_arr"));
        try enc.setTensorReadOnly(try b_qk.asTensor(&.{@intCast(qk_s.len)}, .bfloat16), fusionBufSlot(g.graph_att02_idx_q_norm_rope.single, "qk_in"));
        try enc.setTensor(try b_out.asTensor(&.{@intCast(4 * n_q * 128)}, .bfloat16), fusionBufSlot(g.graph_att02_idx_q_norm_rope.single, "idx_q_out"));
        try enc.setValue(g.Att02IdxQNormRopeParams, &p, fusionParamsSlot(g.graph_att02_idx_q_norm_rope.single));
        try enc.dispatchThreadgroups(.{ @intCast(n_q), 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const got = b_out.sliceAs(u16, 4 * n_q * 128).?;
        for (0..n_q) |r| {
            for (0..4) |h| {
                var vals: [128]f32 = undefined;
                var ss: f32 = 0.0;
                for (0..128) |d| {
                    vals[d] = qs.bf16ToF32(qk_s[r * qk_stride + h * 128 + d]);
                    ss += vals[d] * vals[d];
                }
                const inv_rms = 1.0 / @sqrt(ss * (1.0 / 128.0) + eps);
                for (0..128) |d| {
                    vals[d] = qs.bf16ToF32(qs.f32ToBf16((vals[d] * inv_rms) * qs.bf16ToF32(qn_s[d])));
                }
                for (0..32) |lane| {
                    const inv_freq = std.math.exp2((-@as(f32, @floatFromInt(2 * lane)) / 64.0) * @log2(theta));
                    const ang = @as(f32, @floatFromInt(pos_s[r])) * inv_freq;
                    const cs = @cos(ang);
                    const sn = @sin(ang);
                    const r0 = vals[lane] * cs - vals[lane + 32] * sn;
                    const r1 = vals[lane] * sn + vals[lane + 32] * cs;
                    vals[lane] = r0;
                    vals[lane + 32] = r1;
                }
                for (0..128) |d| {
                    const got_f = qs.bf16ToF32(got[(h * n_q + r) * 128 + d]);
                    try std.testing.expect(@abs(got_f - vals[d]) <= @max(2e-2, 2e-2 * @abs(vals[d])));
                }
            }
        }
        // Also verify ATT-02 offset mode (`use_offset = 1`, `offset = 256`).
        const p_off: g.Att02IdxQNormRopeParams = .{
            .n_q = @intCast(n_q),
            .rope_dims = 64,
            .use_offset = 1,
            .offset = 256,
            .rope_theta = theta,
            .eps = eps,
            .qk_stride = @intCast(qk_stride),
        };
        var cb_off = try ctx.beginCommandBuffer(true);
        var enc_off = try cb_off.beginCompute();
        enc_off.setPipeline(pso);
        try enc_off.setTensorReadOnly(try b_qn.asTensor(&.{128}, .bfloat16), fusionBufSlot(g.graph_att02_idx_q_norm_rope.single, "q_norm"));
        try enc_off.setTensorReadOnly(try b_pos.asTensor(&.{@intCast(n_q)}, .int32), fusionBufSlot(g.graph_att02_idx_q_norm_rope.single, "pos_arr"));
        try enc_off.setTensorReadOnly(try b_qk.asTensor(&.{@intCast(qk_s.len)}, .bfloat16), fusionBufSlot(g.graph_att02_idx_q_norm_rope.single, "qk_in"));
        try enc_off.setTensor(try b_out.asTensor(&.{@intCast(4 * n_q * 128)}, .bfloat16), fusionBufSlot(g.graph_att02_idx_q_norm_rope.single, "idx_q_out"));
        try enc_off.setValue(g.Att02IdxQNormRopeParams, &p_off, fusionParamsSlot(g.graph_att02_idx_q_norm_rope.single));
        try enc_off.dispatchThreadgroups(.{ @intCast(n_q), 1, 1 }, .{ 128, 1, 1 });
        enc_off.end();
        _ = try cb_off.commitAndWait();
        const got_off = b_out.sliceAs(u16, 4 * n_q * 128).?;
        for (0..n_q) |r| {
            for (0..4) |h| {
                var vals: [128]f32 = undefined;
                var ss: f32 = 0.0;
                for (0..128) |d| {
                    vals[d] = qs.bf16ToF32(qk_s[r * qk_stride + h * 128 + d]);
                    ss += vals[d] * vals[d];
                }
                const inv_rms = 1.0 / @sqrt(ss * (1.0 / 128.0) + eps);
                for (0..128) |d| vals[d] = qs.bf16ToF32(qs.f32ToBf16((vals[d] * inv_rms) * qs.bf16ToF32(qn_s[d])));
                for (0..32) |lane| {
                    const inv_freq = std.math.exp2((-@as(f32, @floatFromInt(2 * lane)) / 64.0) * @log2(theta));
                    const ang = @as(f32, @floatFromInt(256 + r)) * inv_freq;
                    const cs = @cos(ang);
                    const sn = @sin(ang);
                    const r0 = vals[lane] * cs - vals[lane + 32] * sn;
                    const r1 = vals[lane] * sn + vals[lane + 32] * cs;
                    vals[lane] = r0;
                    vals[lane + 32] = r1;
                }
                for (0..128) |d| {
                    const got_f = qs.bf16ToF32(got_off[(h * n_q + r) * 128 + d]);
                    try std.testing.expect(@abs(got_f - vals[d]) <= @max(2e-2, 2e-2 * @abs(vals[d])));
                }
            }
        }
    }

    // ── 5 & 6. DRF-05 (QKV split batch) & DRF-06 (KV split, unified, ring) ──
    {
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

        const batch: usize = 2;
        const seq_len: usize = 4;
        const hq: usize = 16;
        const hkv: usize = 2;
        const d_dim: usize = 128;
        const nh = hq + 2 * hkv;
        var b_in = try qs.Buffer.alloc(ctx.dev, batch * seq_len * nh * d_dim * 2);
        defer b_in.deinit();
        var b_qn = try qs.Buffer.alloc(ctx.dev, d_dim * 2);
        defer b_qn.deinit();
        var b_kn = try qs.Buffer.alloc(ctx.dev, d_dim * 2);
        defer b_kn.deinit();
        var b_pos = try qs.Buffer.alloc(ctx.dev, seq_len * 4);
        defer b_pos.deinit();
        var b_qo = try qs.Buffer.alloc(ctx.dev, batch * hq * seq_len * d_dim * 2);
        defer b_qo.deinit();
        var b_ko = try qs.Buffer.alloc(ctx.dev, batch * hkv * seq_len * d_dim * 2);
        defer b_ko.deinit();
        var b_vo = try qs.Buffer.alloc(ctx.dev, batch * hkv * seq_len * d_dim * 2);
        defer b_vo.deinit();

        const in_s = b_in.sliceAs(u16, batch * seq_len * nh * d_dim).?;
        const qn_s = b_qn.sliceAs(u16, d_dim).?;
        const kn_s = b_kn.sliceAs(u16, d_dim).?;
        const pos_s = b_pos.sliceAs(i32, seq_len).?;
        for (in_s) |*x| x.* = qs.f32ToBf16(randUniform(&st, -2.0, 2.0));
        for (qn_s) |*x| x.* = qs.f32ToBf16(randUniform(&st, 0.5, 1.5));
        for (kn_s) |*x| x.* = qs.f32ToBf16(randUniform(&st, 0.5, 1.5));
        for (pos_s, 0..) |*x, i| x.* = @intCast(10 + i * 5);

        const p5: g.Drf05QkvNormRopeParams = .{
            .hq = @intCast(hq),
            .hkv = @intCast(hkv),
            .seq_len = @intCast(seq_len),
            .head_dim = @intCast(d_dim),
            .pos_is_array = 0,
            .trad = 0,
            .eps = 1e-6,
            .log_theta = @log(@as(f32, 1_000_000.0)),
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso_qkv);
        try enc.setTensorReadOnly(try b_qn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf05_qkv_norm_rope.single, "q_norm"));
        try enc.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf05_qkv_norm_rope.single, "k_norm"));
        try enc.setTensorReadOnly(try b_pos.asTensor(&.{@intCast(seq_len)}, .int32), fusionBufSlot(g.graph_drf05_qkv_norm_rope.single, "pos_arr"));
        try enc.setTensorReadOnly(try b_in.asTensor(&.{@intCast(in_s.len)}, .bfloat16), fusionBufSlot(g.graph_drf05_qkv_norm_rope.single, "packed_in"));
        try enc.setTensor(try b_qo.asTensor(&.{@intCast(batch * hq * seq_len * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf05_qkv_norm_rope.single, "q_out"));
        try enc.setTensor(try b_ko.asTensor(&.{@intCast(batch * hkv * seq_len * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf05_qkv_norm_rope.single, "k_out"));
        try enc.setTensor(try b_vo.asTensor(&.{@intCast(batch * hkv * seq_len * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf05_qkv_norm_rope.single, "v_out"));
        try enc.setValue(g.Drf05QkvNormRopeParams, &p5, fusionParamsSlot(g.graph_drf05_qkv_norm_rope.single));
        try enc.dispatchThreadgroups(.{ 1, @intCast(seq_len), @intCast(batch * nh) }, .{ 32, 1, 1 });

        // DRF-06 split + unified + ring (wrapping at ring_cap = 8 with ring_head = 6, seq_len = 4).
        const ring_cap: usize = 8;
        var b_kvs_k = try qs.Buffer.alloc(ctx.dev, hkv * seq_len * d_dim * 2);
        defer b_kvs_k.deinit();
        var b_kvs_v = try qs.Buffer.alloc(ctx.dev, hkv * seq_len * d_dim * 2);
        defer b_kvs_v.deinit();
        var b_kvu = try qs.Buffer.alloc(ctx.dev, 2 * hkv * seq_len * d_dim * 2);
        defer b_kvu.deinit();
        var b_kvr = try qs.Buffer.alloc(ctx.dev, 2 * hkv * ring_cap * d_dim * 2);
        defer b_kvr.deinit();
        var b_rmeta = try qs.Buffer.alloc(ctx.dev, 3 * 4);
        defer b_rmeta.deinit();
        const rmeta_s = b_rmeta.sliceAs(i32, 3).?;
        rmeta_s[0] = 6; // ring_head
        rmeta_s[1] = @intCast(seq_len);
        rmeta_s[2] = @intCast(ring_cap);

        const p6: g.Drf06KvNormRopeUnifiedParams = .{
            .hq = 0,
            .hkv = @intCast(hkv),
            .seq_len = @intCast(seq_len),
            .head_dim = @intCast(d_dim),
            .pos_is_array = 1,
            .trad = 0,
            .eps = 1e-6,
            .log_theta = @log(@as(f32, 1_000_000.0)),
        };
        enc.setPipeline(pso_kv_s);
        try enc.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_split.single, "q_norm"));
        try enc.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_split.single, "k_norm"));
        try enc.setTensorReadOnly(try b_pos.asTensor(&.{@intCast(seq_len)}, .int32), fusionBufSlot(g.graph_drf06_kv_norm_rope_split.single, "pos_arr"));
        try enc.setTensorReadOnly(try b_in.asTensor(&.{@intCast(seq_len * 2 * hkv * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_split.single, "packed_in"));
        try enc.setTensor(try b_kvs_k.asTensor(&.{@intCast(hkv * seq_len * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_split.single, "k_out"));
        try enc.setTensor(try b_kvs_v.asTensor(&.{@intCast(hkv * seq_len * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_split.single, "v_out"));
        try enc.setValue(g.Drf06KvNormRopeSplitParams, &p6, fusionParamsSlot(g.graph_drf06_kv_norm_rope_split.single));
        try enc.dispatchThreadgroups(.{ 1, @intCast(seq_len), @intCast(2 * hkv) }, .{ 32, 1, 1 });

        enc.setPipeline(pso_kv_u);
        try enc.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_unified.single, "q_norm"));
        try enc.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_unified.single, "k_norm"));
        try enc.setTensorReadOnly(try b_pos.asTensor(&.{@intCast(seq_len)}, .int32), fusionBufSlot(g.graph_drf06_kv_norm_rope_unified.single, "pos_arr"));
        try enc.setTensorReadOnly(try b_in.asTensor(&.{@intCast(seq_len * 2 * hkv * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_unified.single, "packed_in"));
        try enc.setTensor(try b_kvu.asTensor(&.{@intCast(2 * hkv * seq_len * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_unified.single, "kv_out"));
        try enc.setValue(g.Drf06KvNormRopeUnifiedParams, &p6, fusionParamsSlot(g.graph_drf06_kv_norm_rope_unified.single));
        try enc.dispatchThreadgroups(.{ 1, @intCast(seq_len), @intCast(2 * hkv) }, .{ 32, 1, 1 });

        enc.setPipeline(pso_kv_r);
        try enc.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "q_norm"));
        try enc.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "k_norm"));
        try enc.setTensorReadOnly(try b_pos.asTensor(&.{@intCast(seq_len)}, .int32), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "pos_arr"));
        try enc.setTensorReadOnly(try b_in.asTensor(&.{@intCast(seq_len * 2 * hkv * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "packed_in"));
        try enc.setTensorReadOnly(try b_rmeta.asTensor(&.{3}, .int32), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "ring_meta"));
        try enc.setTensor(try b_kvr.asTensor(&.{@intCast(2 * hkv * ring_cap * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "kv_ring"));
        try enc.setValue(g.Drf06KvNormRopeRingParams, &p6, fusionParamsSlot(g.graph_drf06_kv_norm_rope_ring.single));
        try enc.dispatchThreadgroups(.{ 1, @intCast(seq_len), @intCast(2 * hkv) }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        // V pass-through in DRF-05 must be 0-ULP bit-identical!
        const got_v = b_vo.sliceAs(u16, batch * hkv * seq_len * d_dim).?;
        for (0..batch) |bi| {
            for (0..hkv) |vh| {
                for (0..seq_len) |t| {
                    for (0..d_dim) |d| {
                        const src_off = ((bi * seq_len + t) * nh + (hq + hkv + vh)) * d_dim + d;
                        const dst_off = ((bi * hkv + vh) * seq_len + t) * d_dim + d;
                        try std.testing.expectEqual(in_s[src_off], got_v[dst_off]);
                    }
                }
            }
        }
        // DRF-05 Q/K CPU reference parity check.
        const got_q = b_qo.sliceAs(u16, batch * hq * seq_len * d_dim).?;
        const got_k = b_ko.sliceAs(u16, batch * hkv * seq_len * d_dim).?;
        for (0..batch) |bi| {
            for (0..hq + hkv) |gh| {
                const is_q = gh < hq;
                const nw = if (is_q) qn_s else kn_s;
                for (0..seq_len) |t| {
                    var ss: f32 = 0.0;
                    for (0..d_dim) |d| {
                        const v = qs.bf16ToF32(in_s[((bi * seq_len + t) * nh + gh) * d_dim + d]);
                        ss += v * v;
                    }
                    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(d_dim)) + 1e-6);
                    const pos: f32 = @floatFromInt(pos_s[bi] + @as(i32, @intCast(t)));
                    const half_d = d_dim / 2;
                    for (0..half_d) |i| {
                        const a = qs.bf16ToF32(in_s[((bi * seq_len + t) * nh + gh) * d_dim + i]) * inv * qs.bf16ToF32(nw[i]);
                        const bv = qs.bf16ToF32(in_s[((bi * seq_len + t) * nh + gh) * d_dim + i + half_d]) * inv * qs.bf16ToF32(nw[i + half_d]);
                        const freq = @exp(-@log(@as(f32, 1_000_000.0)) * (2.0 * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(d_dim))));
                        const ang = pos * freq;
                        const ca = @cos(ang);
                        const sa = @sin(ang);
                        const r0 = a * ca - bv * sa;
                        const r1 = bv * ca + a * sa;
                        const out_slice = if (is_q) got_q else got_k;
                        const h_local = if (is_q) gh else (gh - hq);
                        const h_cnt = if (is_q) hq else hkv;
                        const base_o = ((bi * h_cnt + h_local) * seq_len + t) * d_dim;
                        try std.testing.expect(@abs(qs.bf16ToF32(out_slice[base_o + i]) - r0) <= @max(2e-2, 2e-2 * @abs(r0)));
                        try std.testing.expect(@abs(qs.bf16ToF32(out_slice[base_o + i + half_d]) - r1) <= @max(2e-2, 2e-2 * @abs(r1)));
                    }
                }
            }
        }
        // DRF-06 split and ring-write must match DRF-06 unified 0-ULP bit-for-bit!
        const got_sk = b_kvs_k.sliceAs(u16, hkv * seq_len * d_dim).?;
        const got_sv = b_kvs_v.sliceAs(u16, hkv * seq_len * d_dim).?;
        const got_u = b_kvu.sliceAs(u16, 2 * hkv * seq_len * d_dim).?;
        const got_r = b_kvr.sliceAs(u16, 2 * hkv * ring_cap * d_dim).?;
        try std.testing.expectEqualSlices(u16, got_u[0 .. hkv * seq_len * d_dim], got_sk);
        try std.testing.expectEqualSlices(u16, got_u[hkv * seq_len * d_dim ..], got_sv);
        for (0..2 * hkv) |gh| {
            for (0..seq_len) |t| {
                const rpos = (6 + t) % ring_cap;
                for (0..d_dim) |d| {
                    try std.testing.expectEqual(
                        got_u[(gh * seq_len + t) * d_dim + d],
                        got_r[(gh * ring_cap + rpos) * d_dim + d],
                    );
                }
            }
        }

        // KvRingStore OOB guard regression: matches served RingCopyCore mode 3 (`qs_ring_dst_pos`).
        {
            const guard_elems: usize = 512;
            const ring_elems: usize = 2 * hkv * ring_cap * d_dim;
            var b_kvr_g = try qs.Buffer.alloc(ctx.dev, (ring_elems + guard_elems) * 2);
            defer b_kvr_g.deinit();
            const g_slice = b_kvr_g.sliceAs(u16, ring_elems + guard_elems).?;

            // Case A: ring_head = -1, seq_len = 4, ring_cap = 8 -> row 0 (pos = -1) is skipped,
            // rows 1..3 wrap to positions 0..2 bit-identically to got_u, slots 3..7 and trailing guard stay 0xBEEF.
            @memset(g_slice, 0xBEEF);
            const rmeta_g = b_rmeta.sliceAs(i32, 3).?;
            rmeta_g[0] = -1;
            rmeta_g[1] = @intCast(seq_len);
            rmeta_g[2] = @intCast(ring_cap);
            var cb_neg = try ctx.beginCommandBuffer(true);
            var enc_neg = try cb_neg.beginCompute();
            enc_neg.setPipeline(pso_kv_r);
            try enc_neg.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "q_norm"));
            try enc_neg.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "k_norm"));
            try enc_neg.setTensorReadOnly(try b_pos.asTensor(&.{@intCast(seq_len)}, .int32), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "pos_arr"));
            try enc_neg.setTensorReadOnly(try b_in.asTensor(&.{@intCast(seq_len * 2 * hkv * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "packed_in"));
            try enc_neg.setTensorReadOnly(try b_rmeta.asTensor(&.{3}, .int32), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "ring_meta"));
            try enc_neg.setTensor(try b_kvr_g.asTensor(&.{@intCast(ring_elems + guard_elems)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "kv_ring"));
            try enc_neg.setValue(g.Drf06KvNormRopeRingParams, &p6, fusionParamsSlot(g.graph_drf06_kv_norm_rope_ring.single));
            try enc_neg.dispatchThreadgroups(.{ 1, @intCast(seq_len), @intCast(2 * hkv) }, .{ 32, 1, 1 });
            enc_neg.end();
            _ = try cb_neg.commitAndWait();
            for (0..2 * hkv) |gh| {
                for (1..seq_len) |t| {
                    const rpos = t - 1;
                    for (0..d_dim) |d| {
                        try std.testing.expectEqual(
                            got_u[(gh * seq_len + t) * d_dim + d],
                            g_slice[(gh * ring_cap + rpos) * d_dim + d],
                        );
                    }
                }
                for (seq_len - 1..ring_cap) |rpos| {
                    for (0..d_dim) |d| {
                        try std.testing.expectEqual(@as(u16, 0xBEEF), g_slice[(gh * ring_cap + rpos) * d_dim + d]);
                    }
                }
            }
            for (g_slice[ring_elems..]) |v| try std.testing.expectEqual(@as(u16, 0xBEEF), v);

            // Case B: ring_head = 2*ring_cap - 1 (15) -> row 0 lands at slot 7; rows 1..3 overflow past
            // ring_cap and must not touch trailing guard sentinels or the next head's leading slots.
            @memset(g_slice, 0xBEEF);
            rmeta_g[0] = @intCast(2 * ring_cap - 1);
            rmeta_g[1] = @intCast(seq_len);
            rmeta_g[2] = @intCast(ring_cap);
            var cb_ov = try ctx.beginCommandBuffer(true);
            var enc_ov = try cb_ov.beginCompute();
            enc_ov.setPipeline(pso_kv_r);
            try enc_ov.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "q_norm"));
            try enc_ov.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "k_norm"));
            try enc_ov.setTensorReadOnly(try b_pos.asTensor(&.{@intCast(seq_len)}, .int32), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "pos_arr"));
            try enc_ov.setTensorReadOnly(try b_in.asTensor(&.{@intCast(seq_len * 2 * hkv * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "packed_in"));
            try enc_ov.setTensorReadOnly(try b_rmeta.asTensor(&.{3}, .int32), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "ring_meta"));
            try enc_ov.setTensor(try b_kvr_g.asTensor(&.{@intCast(ring_elems + guard_elems)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "kv_ring"));
            try enc_ov.setValue(g.Drf06KvNormRopeRingParams, &p6, fusionParamsSlot(g.graph_drf06_kv_norm_rope_ring.single));
            try enc_ov.dispatchThreadgroups(.{ 1, @intCast(seq_len), @intCast(2 * hkv) }, .{ 32, 1, 1 });
            enc_ov.end();
            _ = try cb_ov.commitAndWait();
            for (0..2 * hkv) |gh| {
                // Slots 0..ring_cap-2 must remain untouched sentinel (catches head gh-1 overflowing into head gh slots 0..2).
                for (0..ring_cap - 1) |rpos| {
                    for (0..d_dim) |d| {
                        try std.testing.expectEqual(@as(u16, 0xBEEF), g_slice[(gh * ring_cap + rpos) * d_dim + d]);
                    }
                }
                // Row 0 wraps once from 15 to slot 7.
                for (0..d_dim) |d| {
                    try std.testing.expectEqual(
                        got_u[(gh * seq_len + 0) * d_dim + d],
                        g_slice[(gh * ring_cap + (ring_cap - 1)) * d_dim + d],
                    );
                }
            }
            for (g_slice[ring_elems..]) |v| try std.testing.expectEqual(@as(u16, 0xBEEF), v);

            // Case C: ring_cap = 0 -> must write nothing anywhere.
            @memset(g_slice, 0xBEEF);
            rmeta_g[0] = 0;
            rmeta_g[1] = @intCast(seq_len);
            rmeta_g[2] = 0;
            var cb_z = try ctx.beginCommandBuffer(true);
            var enc_z = try cb_z.beginCompute();
            enc_z.setPipeline(pso_kv_r);
            try enc_z.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "q_norm"));
            try enc_z.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "k_norm"));
            try enc_z.setTensorReadOnly(try b_pos.asTensor(&.{@intCast(seq_len)}, .int32), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "pos_arr"));
            try enc_z.setTensorReadOnly(try b_in.asTensor(&.{@intCast(seq_len * 2 * hkv * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "packed_in"));
            try enc_z.setTensorReadOnly(try b_rmeta.asTensor(&.{3}, .int32), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "ring_meta"));
            try enc_z.setTensor(try b_kvr_g.asTensor(&.{@intCast(ring_elems + guard_elems)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "kv_ring"));
            try enc_z.setValue(g.Drf06KvNormRopeRingParams, &p6, fusionParamsSlot(g.graph_drf06_kv_norm_rope_ring.single));
            try enc_z.dispatchThreadgroups(.{ 1, @intCast(seq_len), @intCast(2 * hkv) }, .{ 32, 1, 1 });
            enc_z.end();
            _ = try cb_z.commitAndWait();
            for (g_slice) |v| try std.testing.expectEqual(@as(u16, 0xBEEF), v);
        }
    }

    // ── 7. DRF-07: RingCopyCore (ring_write_batch + dep sync + pool_export_row zero-fill) ──
    {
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
        const cap: usize = 2;
        const hkv: usize = 2;
        const ring_cap: usize = 8;
        const d_dim: usize = 128;
        const m_acc: usize = 4;

        var b_src = try qs.Buffer.alloc(ctx.dev, 2 * hkv * m_acc * d_dim * 2);
        defer b_src.deinit();
        var b_pool = try qs.Buffer.alloc(ctx.dev, cap * 2 * hkv * ring_cap * d_dim * 2);
        defer b_pool.deinit();
        var b_exp = try qs.Buffer.alloc(ctx.dev, 2 * hkv * ring_cap * d_dim * 2);
        defer b_exp.deinit();
        var b_wmeta = try qs.Buffer.alloc(ctx.dev, m_acc * 2 * 4);
        defer b_wmeta.deinit();
        var b_emeta = try qs.Buffer.alloc(ctx.dev, 4 * 4);
        defer b_emeta.deinit();
        var b_dep = try qs.Buffer.alloc(ctx.dev, 4);
        defer b_dep.deinit();
        var b_sync = try qs.Buffer.alloc(ctx.dev, 4);
        defer b_sync.deinit();

        const src_s = b_src.sliceAs(u16, 2 * hkv * m_acc * d_dim).?;
        const pool_s = b_pool.sliceAs(u16, cap * 2 * hkv * ring_cap * d_dim).?;
        for (src_s, 0..) |*x, i| x.* = @intCast((i % 997) + 1);
        @memset(pool_s, 0x3C00);
        const wmeta = b_wmeta.sliceAs(i32, m_acc * 2).?;
        // Row 0 -> (pool=1, pos=6), Row 1 -> (pool=1, pos=7), Row 2 -> (pool=1, pos=0), Row 3 -> tombstone (-1, 0).
        wmeta[0] = 1;
        wmeta[1] = 6;
        wmeta[2] = 1;
        wmeta[3] = 7;
        wmeta[4] = 1;
        wmeta[5] = 0;
        wmeta[6] = -1;
        wmeta[7] = 0;
        b_dep.sliceAs(i32, 1).?[0] = 41;
        b_sync.sliceAs(i32, 1).?[0] = 0;

        // Export pool row 1 starting at head=6, len=3, ring_cap=8 -> slots 0..2 match src 0..2, slots 3..7 are 0!
        const emeta = b_emeta.sliceAs(i32, 4).?;
        emeta[0] = 1;
        emeta[1] = 6;
        emeta[2] = 3;
        emeta[3] = @intCast(ring_cap);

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

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso_sync);
        try enc.setTensorReadOnly(try b_wmeta.asTensor(&.{@intCast(m_acc * 2)}, .int32), fusionBufSlot(g.graph_drf07_ring_copy_sync.single, "ring_meta"));
        try enc.setTensorReadOnly(try b_src.asTensor(&.{@intCast(src_s.len)}, .bfloat16), fusionBufSlot(g.graph_drf07_ring_copy_sync.single, "src_kv"));
        try enc.setTensor(try b_pool.asTensor(&.{@intCast(pool_s.len)}, .bfloat16), fusionBufSlot(g.graph_drf07_ring_copy_sync.single, "dst_kv"));
        try enc.setTensorReadOnly(try b_dep.asTensor(&.{1}, .int32), fusionBufSlot(g.graph_drf07_ring_copy_sync.single, "dep"));
        try enc.setTensor(try b_sync.asTensor(&.{1}, .int32), fusionBufSlot(g.graph_drf07_ring_copy_sync.single, "sync_out"));
        try enc.setValue(g.Drf07RingCopySyncParams, &pw, fusionParamsSlot(g.graph_drf07_ring_copy_sync.single));
        try enc.dispatchThreadgroups(.{ 1, @intCast(2 * hkv), @intCast(m_acc) }, .{ @intCast(d_dim), 1, 1 });

        enc.setPipeline(pso_exp);
        try enc.setTensorReadOnly(try b_emeta.asTensor(&.{4}, .int32), fusionBufSlot(g.graph_drf07_ring_export.single, "ring_meta"));
        try enc.setTensorReadOnly(try b_pool.asTensor(&.{@intCast(pool_s.len)}, .bfloat16), fusionBufSlot(g.graph_drf07_ring_export.single, "src_kv"));
        try enc.setTensor(try b_exp.asTensor(&.{@intCast(2 * hkv * ring_cap * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf07_ring_export.single, "dst_kv"));
        try enc.setValue(g.Drf07RingExportParams, &pe, fusionParamsSlot(g.graph_drf07_ring_export.single));
        try enc.dispatchThreadgroups(.{ 1, @intCast(2 * hkv), @intCast(ring_cap) }, .{ @intCast(d_dim), 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        // DepSyncEpilogue (out=i32) must have bumped 41 -> 42!
        try std.testing.expectEqual(@as(i32, 42), b_sync.sliceAs(i32, 1).?[0]);
        const got_exp = b_exp.sliceAs(u16, 2 * hkv * ring_cap * d_dim).?;
        for (0..2 * hkv) |kh| {
            for (0..ring_cap) |t| {
                for (0..d_dim) |d| {
                    const got_bits = got_exp[(kh * ring_cap + t) * d_dim + d];
                    if (t < 3) {
                        const exp_bits = src_s[(kh * m_acc + t) * d_dim + d];
                        try std.testing.expectEqual(exp_bits, got_bits);
                    } else {
                        try std.testing.expectEqual(@as(u16, 0), got_bits);
                    }
                }
            }
        }
        // Also verify DRF-07 mode=1 (`pool_import_row`): import 3 wrapped rows from b_exp (src_head=0, src_len=3, src_cap=8) into pool row 0.
        var b_imeta = try qs.Buffer.alloc(ctx.dev, 5 * 4);
        defer b_imeta.deinit();
        const imeta = b_imeta.sliceAs(i32, 5).?;
        imeta[0] = 0; // dst_row
        imeta[1] = 0; // src_head
        imeta[2] = 3; // src_len
        imeta[3] = @intCast(ring_cap); // src_cap
        imeta[4] = @intCast(ring_cap); // ring_cap
        const pso_imp = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.drf07_pool_import_metal_fn,
            .msl_source = fgen.drf07_pool_import_metal_msl,
            .math_mode = fgen.drf07_pool_import_metal_math_mode,
        });
        const pi: g.Drf07PoolImportParams = .{
            .d_dim = @intCast(d_dim),
            .hkv = @intCast(hkv),
            .m_limit = @intCast(ring_cap),
            .ring_cap = @intCast(ring_cap),
            .mode = 1,
        };
        var cb_imp = try ctx.beginCommandBuffer(true);
        var enc_imp = try cb_imp.beginCompute();
        enc_imp.setPipeline(pso_imp);
        try enc_imp.setTensorReadOnly(try b_imeta.asTensor(&.{5}, .int32), fusionBufSlot(g.graph_drf07_pool_import.single, "ring_meta"));
        try enc_imp.setTensorReadOnly(try b_exp.asTensor(&.{@intCast(2 * hkv * ring_cap * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf07_pool_import.single, "src_kv"));
        try enc_imp.setTensor(try b_pool.asTensor(&.{@intCast(pool_s.len)}, .bfloat16), fusionBufSlot(g.graph_drf07_pool_import.single, "dst_kv"));
        try enc_imp.setTensorReadOnly(try b_sync.asTensor(&.{1}, .int32), fusionBufSlot(g.graph_drf07_pool_import.single, "dep"));
        try enc_imp.setTensor(try b_dep.asTensor(&.{1}, .int32), fusionBufSlot(g.graph_drf07_pool_import.single, "sync_out"));
        try enc_imp.setValue(g.Drf07PoolImportParams, &pi, fusionParamsSlot(g.graph_drf07_pool_import.single));
        try enc_imp.dispatchThreadgroups(.{ 1, @intCast(2 * hkv), @intCast(ring_cap) }, .{ @intCast(d_dim), 1, 1 });
        enc_imp.end();
        _ = try cb_imp.commitAndWait();

        try std.testing.expectEqual(@as(i32, 43), b_dep.sliceAs(i32, 1).?[0]);
        for (0..2 * hkv) |kh| {
            for (0..3) |t| {
                for (0..d_dim) |d| {
                    try std.testing.expectEqual(
                        src_s[(kh * m_acc + t) * d_dim + d],
                        pool_s[((0 * 2 * hkv + kh) * ring_cap + t) * d_dim + d],
                    );
                }
            }
        }
    }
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

test "gpu: nax_int8 swappable in-TGP HINT4L_G16 loader bit-exact vs 2-pass unpack + INT8 NAX GEMM" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 HINT4L_G16 GPU parity")) return;

    const pso_unpack = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.qwen4_moe19_unpack_hint4l_g16_v4_3_metal_fn,
        .msl_source = fusion_gen.qwen4_moe19_unpack_hint4l_g16_v4_3_metal_msl,
        .math_mode = fusion_gen.qwen4_moe19_unpack_hint4l_g16_v4_3_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] HINT4L unpack compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_ref_gemm = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_b256f_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_b256f_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_b256f_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX b256f ref compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_hint4l = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_int8_gemm_hint4l_g16_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_gemm_hint4l_g16_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_gemm_hint4l_g16_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX HINT4L_G16 compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    try std.testing.expectEqual(@as(u32, 32), pso_hint4l.simd_width);
    try std.testing.expect(pso_hint4l.max_tg_threads >= 128);

    const Shape = struct { m: usize, n: usize, k: usize };
    const shapes = [_]Shape{
        .{ .m = 64, .n = 128, .k = 512 }, // aligned
        .{ .m = 37, .n = 71, .k = 256 }, // unaligned M and N
        .{ .m = 1, .n = 64, .k = 256 }, // narrow M=1
        .{ .m = 64, .n = 64, .k = 1536 }, // multi-chunk K (NB=6 > SG_B=4)
        .{ .m = 129, .n = 71, .k = 256 }, // multi-tile M > 64 (m0 > 0) + unaligned N
        .{ .m = 200, .n = 130, .k = 1280 }, // multi-tile M > 64 (m0 > 0) + multi-chunk K (NB=5)
    };

    var st: u64 = 0x4147_16A0;
    const unpack_root = g.graph_qwen4_moe19_unpack_hint4l_g16_v4_3.single;
    const ref_root = g.graph_nax_gemm_i8_b256f_bf16.single;
    const hint4l_root = g.graph_nax_int8_gemm_hint4l_g16_bf16.single;

    for (shapes) |sh| {
        const M = sh.m;
        const N = sh.n;
        const K = sh.k;
        const NB = K / 256;

        var bx_q = try qs.Buffer.alloc(ctx.dev, M * K);
        defer bx_q.deinit();
        var bw_packed = try qs.Buffer.alloc(ctx.dev, N * (K / 2));
        defer bw_packed.deinit();
        var bmscales = try qs.Buffer.alloc(ctx.dev, N * NB * 8);
        defer bmscales.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, NB * M * 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, NB * N * 4);
        defer bw_s.deinit();
        var bw_unpacked = try qs.Buffer.alloc(ctx.dev, N * K);
        defer bw_unpacked.deinit();
        var by_ref = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_ref.deinit();
        var by_tgp = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_tgp.deinit();
        var by_det = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_det.deinit();

        const xq = bx_q.sliceAs(i8, M * K).?;
        const wp = bw_packed.sliceAs(u8, N * (K / 2)).?;
        const ms = bmscales.sliceAs(u64, N * NB).?;
        const xs = bx_s.sliceAs(f32, NB * M).?;
        const ws = bw_s.sliceAs(f32, NB * N).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (wp) |*v| {
            st = st *% 6364136223846793005 +% 1442695040888963407;
            v.* = @truncate(st >> 56);
        }
        for (ms) |*v| {
            st = st *% 6364136223846793005 +% 1442695040888963407;
            v.* = st;
        }
        for (xs) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);

        const tx_q = try bx_q.asTensor(&.{ @intCast(M), @intCast(K) }, .int8);
        const tw_packed = try bw_packed.asTensor(&.{ @intCast(N), @intCast(K / 2) }, .uint8);
        const tmscales = try bmscales.asTensor(&.{ @intCast(N), @intCast(NB) }, .uint64);
        const tx_s = try bx_s.asTensor(&.{ @intCast(NB), @intCast(M) }, .float32);
        const tw_s = try bw_s.asTensor(&.{ @intCast(NB), @intCast(N) }, .float32);
        const tw_unpacked = try bw_unpacked.asTensor(&.{ @intCast(N), @intCast(K) }, .int8);
        const ty_ref = try by_ref.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_tgp = try by_tgp.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_det = try by_det.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        // Pass 1: 2-pass DRAM reference (HINT4L unpack -> INT8 NAX GEMM).
        {
            const total_chunks16: u32 = @intCast(N * (K / 16));
            const unpack_tgs: u32 = (total_chunks16 + (256 * 32 - 1)) / (256 * 32);
            const p_unpack: g.Qwen4Moe19UnpackHint4lG16V43Params = .{ .total_chunks16 = total_chunks16 };
            const p_ref: g.NaxGemmI8B256fBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_unpack);
            try enc.setTensorReadOnly(tw_packed, fusionBufSlot(unpack_root, "w_packed"));
            try enc.setTensorReadOnly(tmscales, fusionBufSlot(unpack_root, "mscales"));
            try enc.setTensor(tw_unpacked, fusionBufSlot(unpack_root, "q_out"));
            try enc.setValue(g.Qwen4Moe19UnpackHint4lG16V43Params, &p_unpack, fusionParamsSlot(unpack_root));
            try enc.dispatchThreadgroups(.{ unpack_tgs, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            var cb2 = try ctx.beginCommandBuffer(true);
            var enc2 = try cb2.beginCompute();
            enc2.setPipeline(pso_ref_gemm);
            try enc2.setTensorReadOnly(tx_q, fusionBufSlot(ref_root, "x_q"));
            try enc2.setTensorReadOnly(tw_unpacked, fusionBufSlot(ref_root, "w_q"));
            try enc2.setTensorReadOnly(tx_s, fusionBufSlot(ref_root, "x_s"));
            try enc2.setTensorReadOnly(tw_s, fusionBufSlot(ref_root, "w_s"));
            try enc2.setTensor(ty_ref, fusionBufSlot(ref_root, "y_out"));
            try enc2.setValue(g.NaxGemmI8B256fBf16Params, &p_ref, fusionParamsSlot(ref_root));
            const ref_tiles = ((M + 63) / 64) * ((N + 127) / 128);
            try enc2.dispatchThreadgroups(.{ @intCast(ref_tiles), 1, 1 }, .{ 256, 1, 1 });
            enc2.end();
            _ = try cb2.commitAndWait();
        }

        // Pass 2: 1-pass swappable in-TGP HINT4L_G16 loader (run twice for determinism).
        {
            const p_tgp: g.NaxInt8GemmHint4lG16Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
            const tgp_tiles = ((M + 63) / 64) * ((N + 63) / 64);

            for ([_]qs.Tensor{ ty_tgp, ty_det }) |dst_y| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(pso_hint4l);
                try enc.setTensorReadOnly(tx_q, fusionBufSlot(hint4l_root, "x_q"));
                try enc.setTensorReadOnly(tw_packed, fusionBufSlot(hint4l_root, "w_packed"));
                try enc.setTensorReadOnly(tmscales, fusionBufSlot(hint4l_root, "mscales"));
                try enc.setTensorReadOnly(tx_s, fusionBufSlot(hint4l_root, "x_s"));
                try enc.setTensorReadOnly(tw_s, fusionBufSlot(hint4l_root, "w_s"));
                try enc.setTensor(dst_y, fusionBufSlot(hint4l_root, "y_out"));
                try enc.setValue(g.NaxInt8GemmHint4lG16Bf16Params, &p_tgp, fusionParamsSlot(hint4l_root));
                try enc.dispatchThreadgroups(.{ @intCast(tgp_tiles), 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }

        const got_ref = by_ref.sliceAs(u16, M * N).?;
        const got_tgp = by_tgp.sliceAs(u16, M * N).?;
        const got_det = by_det.sliceAs(u16, M * N).?;
        var mismatches: usize = 0;
        for (0..M * N) |idx| {
            if (got_tgp[idx] != got_ref[idx]) mismatches += 1;
            try std.testing.expectEqual(got_tgp[idx], got_det[idx]);
        }
        try std.testing.expectEqual(@as(usize, 0), mismatches);
    }

    // Empty-shape safety: M=0, N=0, K=0 must early-return without touching output.
    {
        var bx_q = try qs.Buffer.alloc(ctx.dev, 256);
        defer bx_q.deinit();
        var bw_packed = try qs.Buffer.alloc(ctx.dev, 128);
        defer bw_packed.deinit();
        var bmscales = try qs.Buffer.alloc(ctx.dev, 8);
        defer bmscales.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, 4);
        defer bw_s.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer by_out.deinit();

        const y_h = by_out.sliceAs(u16, 64).?;
        const sentinel: u16 = qs.f32ToBf16(-77.0);
        for ([_]g.NaxInt8GemmHint4lG16Bf16Params{
            .{ .m_dim = 0, .n_dim = 64, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 0, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 64, .k_dim = 0 },
        }) |empty_p| {
            @memset(y_h, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_hint4l);
            try enc.setBufferHeld(bx_q.raw, bx_q.ownerHold().?, 0, fusionBufSlot(hint4l_root, "x_q"));
            try enc.setBufferHeld(bw_packed.raw, bw_packed.ownerHold().?, 0, fusionBufSlot(hint4l_root, "w_packed"));
            try enc.setBufferHeld(bmscales.raw, bmscales.ownerHold().?, 0, fusionBufSlot(hint4l_root, "mscales"));
            try enc.setBufferHeld(bx_s.raw, bx_s.ownerHold().?, 0, fusionBufSlot(hint4l_root, "x_s"));
            try enc.setBufferHeld(bw_s.raw, bw_s.ownerHold().?, 0, fusionBufSlot(hint4l_root, "w_s"));
            try enc.setBufferHeld(by_out.raw, by_out.ownerHold().?, 0, fusionBufSlot(hint4l_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmHint4lG16Bf16Params, &empty_p, fusionParamsSlot(hint4l_root));
            try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            for (y_h) |v| try std.testing.expectEqual(sentinel, v);
        }
    }
}

test "gpu: nax_int8 swappable in-TGP HINT8_H256 packed loader bit-exact vs unpacked INT8 NAX GEMM" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 HINT8_H256 GPU parity")) return;

    const pso_ref_gemm = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_b256f_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_b256f_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_b256f_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX b256f ref compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_hint8 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_int8_gemm_hint8_packed_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_gemm_hint8_packed_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_gemm_hint8_packed_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX HINT8_H256 compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    try std.testing.expectEqual(@as(u32, 32), pso_hint8.simd_width);
    try std.testing.expect(pso_hint8.max_tg_threads >= 128);

    const Shape = struct { m: usize, n: usize, k: usize };
    const shapes = [_]Shape{
        .{ .m = 64, .n = 128, .k = 512 }, // aligned
        .{ .m = 37, .n = 71, .k = 256 }, // unaligned M and N
        .{ .m = 1, .n = 64, .k = 256 }, // narrow M=1
        .{ .m = 64, .n = 64, .k = 1536 }, // multi-chunk K (NB=6 > SG_B=4)
        .{ .m = 129, .n = 71, .k = 256 }, // multi-tile M > 64 (m0 > 0) + unaligned N
        .{ .m = 200, .n = 130, .k = 1280 }, // multi-tile M > 64 (m0 > 0) + multi-chunk K (NB=5)
    };

    var st: u64 = 0x8256_C0DE;
    const ref_root = g.graph_nax_gemm_i8_b256f_bf16.single;
    const hint8_root = g.graph_nax_int8_gemm_hint8_packed_bf16.single;

    for (shapes) |sh| {
        const M = sh.m;
        const N = sh.n;
        const K = sh.k;
        const NB = K / 256;
        const packed_bytes = N * NB * 260;

        var bx_q = try qs.Buffer.alloc(ctx.dev, M * K);
        defer bx_q.deinit();
        var bw_q = try qs.Buffer.alloc(ctx.dev, N * K);
        defer bw_q.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, NB * M * 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, NB * N * 4);
        defer bw_s.deinit();
        var bw_packed = try qs.Buffer.alloc(ctx.dev, packed_bytes);
        defer bw_packed.deinit();
        var by_ref = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_ref.deinit();
        var by_tgp = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_tgp.deinit();
        var by_det = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_det.deinit();

        const xq = bx_q.sliceAs(i8, M * K).?;
        const wq = bw_q.sliceAs(i8, N * K).?;
        const xs = bx_s.sliceAs(f32, NB * M).?;
        const ws = bw_s.sliceAs(f32, NB * N).?;
        const wp = bw_packed.sliceAs(u8, packed_bytes).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (xs) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);

        // Pack into 260-byte HINT8_H256 blocks: [N, K/256] x (256B i8 + 4B LE f32 scale).
        for (0..N) |n| {
            for (0..NB) |blk| {
                const off = (n * NB + blk) * 260;
                const src_q = wq[n * K + blk * 256 .. n * K + (blk + 1) * 256];
                for (0..256) |kk| {
                    wp[off + kk] = @bitCast(src_q[kk]);
                }
                const s_bits: u32 = @bitCast(ws[blk * N + n]);
                std.mem.writeInt(u32, wp[off + 256 ..][0..4], s_bits, .little);
            }
        }

        const tx_q = try bx_q.asTensor(&.{ @intCast(M), @intCast(K) }, .int8);
        const tw_q = try bw_q.asTensor(&.{ @intCast(N), @intCast(K) }, .int8);
        const tx_s = try bx_s.asTensor(&.{ @intCast(NB), @intCast(M) }, .float32);
        const tw_s = try bw_s.asTensor(&.{ @intCast(NB), @intCast(N) }, .float32);
        const tw_packed = try bw_packed.asTensor(&.{@intCast(packed_bytes)}, .int8);
        const ty_ref = try by_ref.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_tgp = try by_tgp.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_det = try by_det.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        // Reference: unpacked INT8 NAX GEMM.
        {
            const p_ref: g.NaxGemmI8B256fBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
            const ref_tiles = ((M + 63) / 64) * ((N + 127) / 128);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_ref_gemm);
            try enc.setTensorReadOnly(tx_q, fusionBufSlot(ref_root, "x_q"));
            try enc.setTensorReadOnly(tw_q, fusionBufSlot(ref_root, "w_q"));
            try enc.setTensorReadOnly(tx_s, fusionBufSlot(ref_root, "x_s"));
            try enc.setTensorReadOnly(tw_s, fusionBufSlot(ref_root, "w_s"));
            try enc.setTensor(ty_ref, fusionBufSlot(ref_root, "y_out"));
            try enc.setValue(g.NaxGemmI8B256fBf16Params, &p_ref, fusionParamsSlot(ref_root));
            try enc.dispatchThreadgroups(.{ @intCast(ref_tiles), 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        // Swappable in-TGP HINT8_H256 packed loader (run twice for determinism).
        {
            const p_tgp: g.NaxInt8GemmHint8PackedBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
            const tgp_tiles = ((M + 63) / 64) * ((N + 63) / 64);

            for ([_]qs.Tensor{ ty_tgp, ty_det }) |dst_y| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(pso_hint8);
                try enc.setTensorReadOnly(tx_q, fusionBufSlot(hint8_root, "x_q"));
                try enc.setTensorReadOnly(tw_packed, fusionBufSlot(hint8_root, "w_packed"));
                try enc.setTensorReadOnly(tx_s, fusionBufSlot(hint8_root, "x_s"));
                try enc.setTensor(dst_y, fusionBufSlot(hint8_root, "y_out"));
                try enc.setValue(g.NaxInt8GemmHint8PackedBf16Params, &p_tgp, fusionParamsSlot(hint8_root));
                try enc.dispatchThreadgroups(.{ @intCast(tgp_tiles), 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }

        const got_ref = by_ref.sliceAs(u16, M * N).?;
        const got_tgp = by_tgp.sliceAs(u16, M * N).?;
        const got_det = by_det.sliceAs(u16, M * N).?;
        var mismatches: usize = 0;
        for (0..M * N) |idx| {
            if (got_tgp[idx] != got_ref[idx]) mismatches += 1;
            try std.testing.expectEqual(got_tgp[idx], got_det[idx]);
        }
        try std.testing.expectEqual(@as(usize, 0), mismatches);
    }

    // Empty-shape safety: M=0, N=0, K=0 must early-return without touching output.
    {
        var bx_q = try qs.Buffer.alloc(ctx.dev, 256);
        defer bx_q.deinit();
        var bw_packed = try qs.Buffer.alloc(ctx.dev, 260);
        defer bw_packed.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, 4);
        defer bx_s.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer by_out.deinit();

        const y_h = by_out.sliceAs(u16, 64).?;
        const sentinel: u16 = qs.f32ToBf16(-77.0);
        for ([_]g.NaxInt8GemmHint8PackedBf16Params{
            .{ .m_dim = 0, .n_dim = 64, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 0, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 64, .k_dim = 0 },
        }) |empty_p| {
            @memset(y_h, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_hint8);
            try enc.setBufferHeld(bx_q.raw, bx_q.ownerHold().?, 0, fusionBufSlot(hint8_root, "x_q"));
            try enc.setBufferHeld(bw_packed.raw, bw_packed.ownerHold().?, 0, fusionBufSlot(hint8_root, "w_packed"));
            try enc.setBufferHeld(bx_s.raw, bx_s.ownerHold().?, 0, fusionBufSlot(hint8_root, "x_s"));
            try enc.setBufferHeld(by_out.raw, by_out.ownerHold().?, 0, fusionBufSlot(hint8_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmHint8PackedBf16Params, &empty_p, fusionParamsSlot(hint8_root));
            try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            for (y_h) |v| try std.testing.expectEqual(sentinel, v);
        }
    }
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

test "gpu: nax_int8 native INT8 GGUF Q8_0 (FG=32) loader vs f64 reference" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 GGUF Q8_0 GPU parity")) return;

    const pso_q80 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_int8_gemm_q8_0_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_gemm_q8_0_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_gemm_q8_0_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX Q8_0 compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    try std.testing.expectEqual(@as(u32, 32), pso_q80.simd_width);
    try std.testing.expect(pso_q80.max_tg_threads >= 128);

    const Shape = struct { m: usize, n: usize, k: usize };
    const shapes = [_]Shape{
        .{ .m = 64, .n = 128, .k = 256 }, // aligned (NB=8 > SG_B=4)
        .{ .m = 37, .n = 71, .k = 128 }, // unaligned M and N (NB=4 == SG_B)
        .{ .m = 1, .n = 64, .k = 256 }, // narrow M=1
        .{ .m = 64, .n = 64, .k = 512 }, // multi-chunk K (NB=16)
        .{ .m = 19, .n = 33, .k = 96 }, // odd NB=3 < SG_B=4
        .{ .m = 129, .n = 71, .k = 256 }, // multi-tile M > 64 (m0 > 0) + unaligned N
        .{ .m = 200, .n = 130, .k = 512 }, // multi-tile M > 64 (m0 > 0) + multi-chunk K (NB=16)
    };

    var st: u64 = 0x0080_3412;
    const q80_root = g.graph_nax_int8_gemm_q8_0_bf16.single;

    for (shapes) |sh| {
        const M = sh.m;
        const N = sh.n;
        const K = sh.k;
        const NB = K / 32;
        const packed_bytes = N * NB * 34;

        var bx_q = try qs.Buffer.alloc(ctx.dev, M * K);
        defer bx_q.deinit();
        var bw_packed = try qs.Buffer.alloc(ctx.dev, packed_bytes);
        defer bw_packed.deinit();
        var bx_scale = try qs.Buffer.alloc(ctx.dev, M * NB * 4);
        defer bx_scale.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_out.deinit();
        var by_det = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_det.deinit();

        const xq = bx_q.sliceAs(i8, M * K).?;
        const wp = bw_packed.sliceAs(u8, packed_bytes).?;
        const xs = bx_scale.sliceAs(f32, M * NB).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (xs) |*v| v.* = randUniform(&st, 0.002, 0.04);

        const dw_host = try std.testing.allocator.alloc(f16, N * NB);
        defer std.testing.allocator.free(dw_host);
        const wq_host = try std.testing.allocator.alloc(i8, N * K);
        defer std.testing.allocator.free(wq_host);

        for (0..N) |n| {
            for (0..NB) |grp| {
                const d_f16: f16 = @floatCast(randUniform(&st, 0.002, 0.04));
                dw_host[n * NB + grp] = d_f16;
                const d_bits: u16 = @bitCast(d_f16);
                const off = (n * NB + grp) * 34;
                std.mem.writeInt(u16, wp[off..][0..2], d_bits, .little);
                for (0..32) |j| {
                    const qv: i8 = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
                    wq_host[n * K + grp * 32 + j] = qv;
                    wp[off + 2 + j] = @bitCast(qv);
                }
            }
        }

        const tx_q = try bx_q.asTensor(&.{ @intCast(M), @intCast(K) }, .int8);
        const tw_packed = try bw_packed.asTensor(&.{@intCast(packed_bytes)}, .int8);
        const tx_scale = try bx_scale.asTensor(&.{ @intCast(M), @intCast(NB) }, .float32);
        const ty_out = try by_out.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_det = try by_det.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        const p_q80: g.NaxInt8GemmQ80Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const tgp_tiles = ((M + 63) / 64) * ((N + 63) / 64);

        for ([_]qs.Tensor{ ty_out, ty_det }) |dst_y| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_q80);
            try enc.setTensorReadOnly(tx_q, fusionBufSlot(q80_root, "x_q"));
            try enc.setTensorReadOnly(tw_packed, fusionBufSlot(q80_root, "w_packed"));
            try enc.setTensorReadOnly(tx_scale, fusionBufSlot(q80_root, "x_scale"));
            try enc.setTensor(dst_y, fusionBufSlot(q80_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmQ80Bf16Params, &p_q80, fusionParamsSlot(q80_root));
            try enc.dispatchThreadgroups(.{ @intCast(tgp_tiles), 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const got = by_out.sliceAs(u16, M * N).?;
        const det = by_det.sliceAs(u16, M * N).?;
        var max_ulp: u32 = 0;
        var nonzero_ulp: usize = 0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc_f64: f64 = 0.0;
                for (0..NB) |grp| {
                    var dot_i32: i32 = 0;
                    const x_base = m * K + grp * 32;
                    const w_base = n * K + grp * 32;
                    for (0..32) |j| {
                        dot_i32 += @as(i32, xq[x_base + j]) * @as(i32, wq_host[w_base + j]);
                    }
                    const x_s_f64: f64 = @floatCast(xs[m * NB + grp]);
                    const w_s_f64: f64 = @floatCast(dw_host[n * NB + grp]);
                    acc_f64 += x_s_f64 * w_s_f64 * @as(f64, @floatFromInt(dot_i32));
                }
                const ref_bf16 = qs.f32ToBf16(@floatCast(acc_f64));
                const idx = m * N + n;
                try std.testing.expectEqual(got[idx], det[idx]);
                const ulp = bf16UlpDiff(got[idx], ref_bf16);
                if (ulp > max_ulp) max_ulp = ulp;
                if (ulp > 0) nonzero_ulp += 1;
                try std.testing.expect(ulp <= 1);
            }
        }
        try std.testing.expect(max_ulp <= 1);
        try std.testing.expect(nonzero_ulp <= @max(@as(usize, 2), (M * N) / 100));
    }

    // Empty-shape safety: M=0, N=0, K=0 must early-return without touching output.
    {
        var bx_q = try qs.Buffer.alloc(ctx.dev, 32);
        defer bx_q.deinit();
        var bw_packed = try qs.Buffer.alloc(ctx.dev, 34);
        defer bw_packed.deinit();
        var bx_scale = try qs.Buffer.alloc(ctx.dev, 4);
        defer bx_scale.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer by_out.deinit();

        const y_h = by_out.sliceAs(u16, 64).?;
        const sentinel: u16 = qs.f32ToBf16(-77.0);
        for ([_]g.NaxInt8GemmQ80Bf16Params{
            .{ .m_dim = 0, .n_dim = 64, .k_dim = 128 },
            .{ .m_dim = 64, .n_dim = 0, .k_dim = 128 },
            .{ .m_dim = 64, .n_dim = 64, .k_dim = 0 },
        }) |empty_p| {
            @memset(y_h, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_q80);
            try enc.setBufferHeld(bx_q.raw, bx_q.ownerHold().?, 0, fusionBufSlot(q80_root, "x_q"));
            try enc.setBufferHeld(bw_packed.raw, bw_packed.ownerHold().?, 0, fusionBufSlot(q80_root, "w_packed"));
            try enc.setBufferHeld(bx_scale.raw, bx_scale.ownerHold().?, 0, fusionBufSlot(q80_root, "x_scale"));
            try enc.setBufferHeld(by_out.raw, by_out.ownerHold().?, 0, fusionBufSlot(q80_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmQ80Bf16Params, &empty_p, fusionParamsSlot(q80_root));
            try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            for (y_h) |v| try std.testing.expectEqual(sentinel, v);
        }
    }
}

test "gpu: nax_int8 swappable residual-add epilogue on HINT4L_G16 vs f64 reference" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 HINT4L_G16 residual GPU parity")) return;

    const pso_unpack = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.qwen4_moe19_unpack_hint4l_g16_v4_3_metal_fn,
        .msl_source = fusion_gen.qwen4_moe19_unpack_hint4l_g16_v4_3_metal_msl,
        .math_mode = fusion_gen.qwen4_moe19_unpack_hint4l_g16_v4_3_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] HINT4L unpack compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_res = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_int8_gemm_hint4l_g16_residual_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_gemm_hint4l_g16_residual_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_gemm_hint4l_g16_residual_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX HINT4L_G16 residual compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    try std.testing.expectEqual(@as(u32, 32), pso_res.simd_width);
    try std.testing.expect(pso_res.max_tg_threads >= 128);

    const Shape = struct { m: usize, n: usize, k: usize };
    const shapes = [_]Shape{
        .{ .m = 64, .n = 128, .k = 256 }, // aligned
        .{ .m = 37, .n = 71, .k = 256 }, // unaligned M and N
        .{ .m = 1, .n = 64, .k = 256 }, // narrow M=1
        .{ .m = 64, .n = 64, .k = 512 }, // multi-chunk K (NB=2)
        .{ .m = 64, .n = 64, .k = 1280 }, // multi-chunk K (NB=5 > SG_B=4)
        .{ .m = 129, .n = 71, .k = 256 }, // multi-tile M > 64 (m0 > 0) + unaligned N
        .{ .m = 200, .n = 130, .k = 512 }, // multi-tile M > 64 (m0 > 0) + multi-chunk K (NB=2)
    };

    var st: u64 = 0x5E51_D0A1;
    const unpack_root = g.graph_qwen4_moe19_unpack_hint4l_g16_v4_3.single;
    const res_root = g.graph_nax_int8_gemm_hint4l_g16_residual_bf16.single;

    for (shapes) |sh| {
        const M = sh.m;
        const N = sh.n;
        const K = sh.k;
        const NB = K / 256;

        var bx_q = try qs.Buffer.alloc(ctx.dev, M * K);
        defer bx_q.deinit();
        var bw_packed = try qs.Buffer.alloc(ctx.dev, N * (K / 2));
        defer bw_packed.deinit();
        var bmscales = try qs.Buffer.alloc(ctx.dev, N * NB * 8);
        defer bmscales.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, NB * M * 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, NB * N * 4);
        defer bw_s.deinit();
        var bres = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer bres.deinit();
        var bw_unpacked = try qs.Buffer.alloc(ctx.dev, N * K);
        defer bw_unpacked.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_out.deinit();
        var by_det = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_det.deinit();

        const xq = bx_q.sliceAs(i8, M * K).?;
        const wp = bw_packed.sliceAs(u8, N * (K / 2)).?;
        const ms = bmscales.sliceAs(u64, N * NB).?;
        const xs = bx_s.sliceAs(f32, NB * M).?;
        const ws = bw_s.sliceAs(f32, NB * N).?;
        const res_h = bres.sliceAs(u16, M * N).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (wp) |*v| {
            st = st *% 6364136223846793005 +% 1442695040888963407;
            v.* = @truncate(st >> 56);
        }
        for (ms) |*v| {
            st = st *% 6364136223846793005 +% 1442695040888963407;
            v.* = st;
        }
        for (xs) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (res_h) |*v| v.* = qs.f32ToBf16(randUniform(&st, -4.0, 4.0));

        const tx_q = try bx_q.asTensor(&.{ @intCast(M), @intCast(K) }, .int8);
        const tw_packed = try bw_packed.asTensor(&.{ @intCast(N), @intCast(K / 2) }, .uint8);
        const tmscales = try bmscales.asTensor(&.{ @intCast(N), @intCast(NB) }, .uint64);
        const tx_s = try bx_s.asTensor(&.{ @intCast(NB), @intCast(M) }, .float32);
        const tw_s = try bw_s.asTensor(&.{ @intCast(NB), @intCast(N) }, .float32);
        const tres = try bres.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const tw_unpacked = try bw_unpacked.asTensor(&.{ @intCast(N), @intCast(K) }, .int8);
        const ty_out = try by_out.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_det = try by_det.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        // Unpack HINT4L_G16 weights once for CPU f64 reference calculation.
        {
            const total_chunks16: u32 = @intCast(N * (K / 16));
            const unpack_tgs: u32 = (total_chunks16 + (256 * 32 - 1)) / (256 * 32);
            const p_unpack: g.Qwen4Moe19UnpackHint4lG16V43Params = .{ .total_chunks16 = total_chunks16 };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_unpack);
            try enc.setTensorReadOnly(tw_packed, fusionBufSlot(unpack_root, "w_packed"));
            try enc.setTensorReadOnly(tmscales, fusionBufSlot(unpack_root, "mscales"));
            try enc.setTensor(tw_unpacked, fusionBufSlot(unpack_root, "q_out"));
            try enc.setValue(g.Qwen4Moe19UnpackHint4lG16V43Params, &p_unpack, fusionParamsSlot(unpack_root));
            try enc.dispatchThreadgroups(.{ unpack_tgs, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        // Run fused HINT4L_G16 + ResidualAdd epilogue twice for determinism.
        {
            const p_res: g.NaxInt8GemmHint4lG16ResidualBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
            const tgp_tiles = ((M + 63) / 64) * ((N + 63) / 64);

            for ([_]qs.Tensor{ ty_out, ty_det }) |dst_y| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(pso_res);
                try enc.setTensorReadOnly(tx_q, fusionBufSlot(res_root, "x_q"));
                try enc.setTensorReadOnly(tw_packed, fusionBufSlot(res_root, "w_packed"));
                try enc.setTensorReadOnly(tmscales, fusionBufSlot(res_root, "mscales"));
                try enc.setTensorReadOnly(tx_s, fusionBufSlot(res_root, "x_s"));
                try enc.setTensorReadOnly(tw_s, fusionBufSlot(res_root, "w_s"));
                try enc.setTensorReadOnly(tres, fusionBufSlot(res_root, "residual"));
                try enc.setTensor(dst_y, fusionBufSlot(res_root, "y_out"));
                try enc.setValue(g.NaxInt8GemmHint4lG16ResidualBf16Params, &p_res, fusionParamsSlot(res_root));
                try enc.dispatchThreadgroups(.{ @intCast(tgp_tiles), 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }

        const wq = bw_unpacked.sliceAs(i8, N * K).?;
        const got = by_out.sliceAs(u16, M * N).?;
        const det = by_det.sliceAs(u16, M * N).?;
        var max_ulp: u32 = 0;
        var nonzero_ulp: usize = 0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc_f64: f64 = 0.0;
                for (0..NB) |grp| {
                    var dot_i32: i32 = 0;
                    const x_base = m * K + grp * 256;
                    const w_base = n * K + grp * 256;
                    for (0..256) |j| {
                        dot_i32 += @as(i32, xq[x_base + j]) * @as(i32, wq[w_base + j]);
                    }
                    acc_f64 += @as(f64, xs[grp * M + m]) * @as(f64, ws[grp * N + n]) * @as(f64, @floatFromInt(dot_i32));
                }
                const idx = m * N + n;
                acc_f64 += @as(f64, qs.bf16ToF32(res_h[idx]));
                const ref_bf16 = qs.f32ToBf16(@floatCast(acc_f64));
                try std.testing.expectEqual(got[idx], det[idx]);
                const ulp = bf16UlpDiff(got[idx], ref_bf16);
                if (ulp > max_ulp) max_ulp = ulp;
                if (ulp > 0) nonzero_ulp += 1;
                try std.testing.expect(ulp <= 1);
            }
        }
        try std.testing.expect(max_ulp <= 1);
        try std.testing.expect(nonzero_ulp <= @max(@as(usize, 2), (M * N) / 100));
    }

    // Empty-shape safety: M=0, N=0, K=0 must early-return without touching output.
    {
        var bx_q = try qs.Buffer.alloc(ctx.dev, 256);
        defer bx_q.deinit();
        var bw_packed = try qs.Buffer.alloc(ctx.dev, 128);
        defer bw_packed.deinit();
        var bmscales = try qs.Buffer.alloc(ctx.dev, 8);
        defer bmscales.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, 4);
        defer bw_s.deinit();
        var bres = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer bres.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer by_out.deinit();

        const y_h = by_out.sliceAs(u16, 64).?;
        const sentinel: u16 = qs.f32ToBf16(-77.0);
        for ([_]g.NaxInt8GemmHint4lG16ResidualBf16Params{
            .{ .m_dim = 0, .n_dim = 64, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 0, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 64, .k_dim = 0 },
        }) |empty_p| {
            @memset(y_h, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_res);
            try enc.setBufferHeld(bx_q.raw, bx_q.ownerHold().?, 0, fusionBufSlot(res_root, "x_q"));
            try enc.setBufferHeld(bw_packed.raw, bw_packed.ownerHold().?, 0, fusionBufSlot(res_root, "w_packed"));
            try enc.setBufferHeld(bmscales.raw, bmscales.ownerHold().?, 0, fusionBufSlot(res_root, "mscales"));
            try enc.setBufferHeld(bx_s.raw, bx_s.ownerHold().?, 0, fusionBufSlot(res_root, "x_s"));
            try enc.setBufferHeld(bw_s.raw, bw_s.ownerHold().?, 0, fusionBufSlot(res_root, "w_s"));
            try enc.setBufferHeld(bres.raw, bres.ownerHold().?, 0, fusionBufSlot(res_root, "residual"));
            try enc.setBufferHeld(by_out.raw, by_out.ownerHold().?, 0, fusionBufSlot(res_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmHint4lG16ResidualBf16Params, &empty_p, fusionParamsSlot(res_root));
            try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            for (y_h) |v| try std.testing.expectEqual(sentinel, v);
        }
    }
}

test "gpu: nax_int8 swappable bias-add epilogue on direct B256f vs f64 reference" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 B256f bias GPU parity")) return;

    const pso_bias = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_int8_gemm_b256f_bias_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_gemm_b256f_bias_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_gemm_b256f_bias_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX B256f bias compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    try std.testing.expectEqual(@as(u32, 32), pso_bias.simd_width);
    try std.testing.expect(pso_bias.max_tg_threads >= 256);

    const Shape = struct { m: usize, n: usize, k: usize };
    const shapes = [_]Shape{
        .{ .m = 64, .n = 128, .k = 256 }, // aligned
        .{ .m = 37, .n = 71, .k = 256 }, // unaligned M and N
        .{ .m = 1, .n = 64, .k = 256 }, // narrow M=1
        .{ .m = 64, .n = 64, .k = 512 }, // multi-chunk K (NB=2)
        .{ .m = 64, .n = 128, .k = 2560 }, // multi-chunk K (NB=10 > SG_B=8)
        .{ .m = 129, .n = 71, .k = 256 }, // multi-tile M > 64 (m0 > 0) + unaligned N
        .{ .m = 200, .n = 130, .k = 512 }, // multi-tile M > 64 (m0 > 0) + multi-chunk K (NB=2)
    };

    var st: u64 = 0xB1A5_256F;
    const bias_root = g.graph_nax_int8_gemm_b256f_bias_bf16.single;

    for (shapes) |sh| {
        const M = sh.m;
        const N = sh.n;
        const K = sh.k;
        const NB = K / 256;

        var bx_q = try qs.Buffer.alloc(ctx.dev, M * K);
        defer bx_q.deinit();
        var bw_q = try qs.Buffer.alloc(ctx.dev, N * K);
        defer bw_q.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, NB * M * 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, NB * N * 4);
        defer bw_s.deinit();
        var bbias = try qs.Buffer.alloc(ctx.dev, N * 2);
        defer bbias.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_out.deinit();
        var by_det = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_det.deinit();

        const xq = bx_q.sliceAs(i8, M * K).?;
        const wq = bw_q.sliceAs(i8, N * K).?;
        const xs = bx_s.sliceAs(f32, NB * M).?;
        const ws = bw_s.sliceAs(f32, NB * N).?;
        const bias_h = bbias.sliceAs(u16, N).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (xs) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (bias_h) |*v| v.* = qs.f32ToBf16(randUniform(&st, -4.0, 4.0));

        const tx_q = try bx_q.asTensor(&.{ @intCast(M), @intCast(K) }, .int8);
        const tw_q = try bw_q.asTensor(&.{ @intCast(N), @intCast(K) }, .int8);
        const tx_s = try bx_s.asTensor(&.{ @intCast(NB), @intCast(M) }, .float32);
        const tw_s = try bw_s.asTensor(&.{ @intCast(NB), @intCast(N) }, .float32);
        const tbias = try bbias.asTensor(&.{@intCast(N)}, .bfloat16);
        const ty_out = try by_out.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_det = try by_det.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        const p_bias: g.NaxInt8GemmB256fBiasBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const tiles = ((M + 63) / 64) * ((N + 127) / 128);

        for ([_]qs.Tensor{ ty_out, ty_det }) |dst_y| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_bias);
            try enc.setTensorReadOnly(tx_q, fusionBufSlot(bias_root, "x_q"));
            try enc.setTensorReadOnly(tw_q, fusionBufSlot(bias_root, "w_q"));
            try enc.setTensorReadOnly(tx_s, fusionBufSlot(bias_root, "x_s"));
            try enc.setTensorReadOnly(tw_s, fusionBufSlot(bias_root, "w_s"));
            try enc.setTensorReadOnly(tbias, fusionBufSlot(bias_root, "bias"));
            try enc.setTensor(dst_y, fusionBufSlot(bias_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmB256fBiasBf16Params, &p_bias, fusionParamsSlot(bias_root));
            try enc.dispatchThreadgroups(.{ @intCast(tiles), 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const got = by_out.sliceAs(u16, M * N).?;
        const det = by_det.sliceAs(u16, M * N).?;
        var max_ulp: u32 = 0;
        var nonzero_ulp: usize = 0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc_f64: f64 = 0.0;
                for (0..NB) |grp| {
                    var dot_i32: i32 = 0;
                    const x_base = m * K + grp * 256;
                    const w_base = n * K + grp * 256;
                    for (0..256) |j| {
                        dot_i32 += @as(i32, xq[x_base + j]) * @as(i32, wq[w_base + j]);
                    }
                    acc_f64 += @as(f64, xs[grp * M + m]) * @as(f64, ws[grp * N + n]) * @as(f64, @floatFromInt(dot_i32));
                }
                acc_f64 += @as(f64, qs.bf16ToF32(bias_h[n]));
                const ref_bf16 = qs.f32ToBf16(@floatCast(acc_f64));
                const idx = m * N + n;
                try std.testing.expectEqual(got[idx], det[idx]);
                const ulp = bf16UlpDiff(got[idx], ref_bf16);
                if (ulp > max_ulp) max_ulp = ulp;
                if (ulp > 0) nonzero_ulp += 1;
                try std.testing.expect(ulp <= 1);
            }
        }
        try std.testing.expect(max_ulp <= 1);
        try std.testing.expect(nonzero_ulp <= @max(@as(usize, 2), (M * N) / 100));
    }

    // Empty-shape safety: M=0, N=0, K=0 must early-return without touching output.
    {
        var bx_q = try qs.Buffer.alloc(ctx.dev, 256);
        defer bx_q.deinit();
        var bw_q = try qs.Buffer.alloc(ctx.dev, 256);
        defer bw_q.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, 4);
        defer bw_s.deinit();
        var bbias = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer bbias.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer by_out.deinit();

        const y_h = by_out.sliceAs(u16, 64).?;
        const sentinel: u16 = qs.f32ToBf16(-77.0);
        for ([_]g.NaxInt8GemmB256fBiasBf16Params{
            .{ .m_dim = 0, .n_dim = 64, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 0, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 64, .k_dim = 0 },
        }) |empty_p| {
            @memset(y_h, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_bias);
            try enc.setBufferHeld(bx_q.raw, bx_q.ownerHold().?, 0, fusionBufSlot(bias_root, "x_q"));
            try enc.setBufferHeld(bw_q.raw, bw_q.ownerHold().?, 0, fusionBufSlot(bias_root, "w_q"));
            try enc.setBufferHeld(bx_s.raw, bx_s.ownerHold().?, 0, fusionBufSlot(bias_root, "x_s"));
            try enc.setBufferHeld(bw_s.raw, bw_s.ownerHold().?, 0, fusionBufSlot(bias_root, "w_s"));
            try enc.setBufferHeld(bbias.raw, bbias.ownerHold().?, 0, fusionBufSlot(bias_root, "bias"));
            try enc.setBufferHeld(by_out.raw, by_out.ownerHold().?, 0, fusionBufSlot(bias_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmB256fBiasBf16Params, &empty_p, fusionParamsSlot(bias_root));
            try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            for (y_h) |v| try std.testing.expectEqual(sentinel, v);
        }
    }
}
