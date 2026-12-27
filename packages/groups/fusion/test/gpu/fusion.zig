//! quickgroup-fusion device-mode smoke and kept NAX fused GEMMs.
//! gpu_tests.zig imports this file.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const test_operands = @import("qs_test_support").test_operands;
const common = @import("qs_test_support").gpu_common;
const requireNax = common.requireNax;
const fusionBufSlot = common.fusionBufSlot;
const fusionParamsSlot = common.fusionParamsSlot;

test "gpu: quickgroup-fusion device-mode smoke (MapCore identity/scaled + RopeCore empty slot)" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0xF052_1A00 });
    defer case.deinit();

    // Math mode comes directly from each generated matrix entry (`pipelineMathMode(math_order, group)`).
    const pso_id = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = fusion_gen.smoke_map_identity_metal_fn,
        .msl_source = fusion_gen.smoke_map_identity_metal_msl,
        .math_mode = fusion_gen.smoke_map_identity_metal_math_mode,
    });
    const pso_sc = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = fusion_gen.smoke_map_scaled_metal_fn,
        .msl_source = fusion_gen.smoke_map_scaled_metal_msl,
        .math_mode = fusion_gen.smoke_map_scaled_metal_math_mode,
    });
    const pso_rope = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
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

test "gpu: quickgroup-fusion NAX fused GEMMs (LIN-04 B256F + LIN-03 W8A16)" {
    const g = @import("quickgroup_nax_int8").graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "quickgroup-fusion NAX fused GEMMs");

    const pso_b256f = catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_b256f_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_b256f_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_b256f_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX b256f compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    try std.testing.expectEqual(@as(u32, 32), pso_b256f.simd_width);
    try std.testing.expect(pso_b256f.max_tg_threads >= 256);
    try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso_b256f.math_mode);

    // ── 1: LIN-04 B256F with non-tile-multiple M=96, N=192, K=1024 ──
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

        const x_s = try case.input("x_s", .float32, &.{ d.NB, d.M }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs_host },
        });
        const w_s = try case.input("w_s", .float32, &.{ d.NB, d.N }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = ws_host },
        });
        const y_b256f = try case.output("y_b256f", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });

        const p1: g.NaxGemmI8B256fBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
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
        enc.end();
        _ = try cb.commitAndWait();

        const xq = try x_q.logical(i8);
        const wq = try w_q.logical(i8);
        const want_b256f = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(want_b256f);
        for (0..M) |m| {
            for (0..N) |n| {
                var acc_b256f: f32 = 0.0;
                for (0..NB) |blk| {
                    var dot: i32 = 0;
                    const k0 = blk * FG;
                    for (0..FG) |kk| {
                        dot += @as(i32, xq[m * K + k0 + kk]) * @as(i32, wq[n * K + k0 + kk]);
                    }
                    const dot_f: f32 = @floatFromInt(dot);
                    acc_b256f = @mulAdd(f32, dot_f, xs_host[blk * M + m] * ws_host[blk * N + n], acc_b256f);
                }
                want_b256f[m * N + n] = qs.f32ToBf16(acc_b256f);
            }
        }
        try y_b256f.expectEqual(u16, want_b256f);
        try case.finish();
    }

    // ── 2: LIN-03 W8A16 NAX GEMV/GEMM (16x64x256 NSG=4 CB=2 KS=2, bf16 x_rot x int8 w_q -> bf16, M=24, N=204 partial-32 tail, K=1024) ──
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_3601 });
        defer case.deinit();

        const pso_w8a16 = catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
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

        const d = try case.dims(.{ .M = 24, .N = 204, .K = 1024, .FG = 256, .NB = 4 });
        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);
        const FG: usize = @intCast(d.FG);
        const NB: usize = @intCast(d.NB);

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

    const pso = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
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
    const pso_b64 = try catalog.precompiled_catalog.compileUnitBundleFc(&ctx.pipelines, ctx.dev, bundle_fc, &fc_64);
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
        const rt_mark_req = ctx.dev.markRuntimeCompiles();
        try std.testing.expectError(
            qs.Error.PipelineNotPrepared,
            kg_fusion.params.requireAndBindSpecialized(fc_root, ctx.dev, &ctx.pipelines, &enc, tt, bundle_fc, &fc_unprepared, &p_64),
        );
        try std.testing.expectEqual(@as(u64, 0), try ctx.dev.runtimeCompileCountForName(rt_mark_req, "qs_fus__smoke_map_scaled"));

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
            qs.PrecompiledEntry.init(catalog.metal_units.sourceSha256(fake_src), lv, .fast),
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

        const rt_mark = ctx.dev.markRuntimeCompiles();
        const pa = try catalog.precompiled_catalog.compileUnitBundleFc(&ctx.pipelines, ctx.dev, bundle, &fc_a);
        const pb = try catalog.precompiled_catalog.compileUnitBundleFc(&ctx.pipelines, ctx.dev, bundle, &fc_b);
        const p0 = try catalog.precompiled_catalog.compileUnitBundleFc(&ctx.pipelines, ctx.dev, bundle, &.none);
        try std.testing.expectEqual(@as(u64, 0), try ctx.dev.runtimeCompileCountForName(rt_mark, "fc_opt_k"));
        try std.testing.expect(pa.raw != pb.raw and pa.raw != p0.raw and pb.raw != p0.raw);
        try std.testing.expectEqual(pa.raw, ctx.pipelines.findBundleFc(ctx.dev, bundle, &fc_a).?.raw);
        try std.testing.expectEqual(pb.raw, ctx.pipelines.findBundleFc(ctx.dev, bundle, &fc_b).?.raw);

        const out_n: usize = 16;
        const out_sentinel: u32 = 0xDEAD_BEEF;
        const out_init: [out_n]u32 = @splat(out_sentinel);
        const out_a_op = try case.inout("fc_out_a", .uint32, &.{@intCast(out_n)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = &out_init },
        });
        const out_b_op = try case.inout("fc_out_b", .uint32, &.{@intCast(out_n)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = &out_init },
        });
        const out_0_op = try case.inout("fc_out_0", .uint32, &.{@intCast(out_n)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = &out_init },
        });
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
        var want_a: [out_n]u32 = @splat(out_sentinel);
        var want_b: [out_n]u32 = @splat(out_sentinel);
        var want_0: [out_n]u32 = @splat(out_sentinel);
        want_a[0] = 25;
        want_b[0] = 57;
        want_0[0] = 15;
        try out_a_op.expectEqual(u32, &want_a);
        try out_b_op.expectEqual(u32, &want_b);
        try out_0_op.expectEqual(u32, &want_0);
    }
    try case.finish();
}
