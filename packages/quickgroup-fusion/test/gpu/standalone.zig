//! The standalone RDNA kernels of quickgroup-fusion (routing, decode, Qwen4 helpers) on Metal against their CPU references.
//! gpu_tests.zig imports this file.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const test_operands = @import("qs_test_support").test_operands;

test "gpu: quickgroup-fusion standalone RDNA routing kernels bit-exact parity vs rdna_routing_ref" {
    const allocator = std.testing.allocator;
    const kg_fusion = @import("quickgroup_fusion");
    const ref = kg_fusion.rdna_routing_ref;
    const fbits = struct {
        fn f(bits: u32) f32 {
            return @bitCast(bits);
        }
        fn u(val: f32) u32 {
            return @bitCast(val);
        }
    };

    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const pso_group = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_fusion_pf_gemm_moe_group_u32",
        .msl_source = ref.standalone_msl.MOE_GROUP_DEDUP_MSL,
        .math_mode = .precise,
    });
    const pso_dedup = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_fusion_moe_dedup_u32",
        .msl_source = ref.standalone_msl.MOE_GROUP_DEDUP_MSL,
        .math_mode = .precise,
    });
    const pso_toph = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_fusion_head_pick_toph_f32",
        .msl_source = ref.standalone_msl.HEAD_PICK_MSL,
        .math_mode = .precise,
    });
    const pso_top4 = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_fusion_head_pick_top4x64_f32",
        .msl_source = ref.standalone_msl.HEAD_PICK_MSL,
        .math_mode = .precise,
    });

    const pos_zero = fbits.f(0x0000_0000);
    const neg_zero = fbits.f(0x8000_0000);
    const pos_sub = fbits.f(0x0000_0001);
    const neg_sub = fbits.f(0x8000_0001);
    const pos_inf = fbits.f(0x7f80_0000);
    const neg_inf = fbits.f(0xff80_0000);
    const qnan_a = fbits.f(0x7fc0_0001);
    const qnan_b = fbits.f(0xffc0_0007);
    const snan = fbits.f(0x7f80_0001);

    // 1. `qs_fusion_pf_gemm_moe_group_u32` (C=1, 33, 512; K=8; E=256; bit-exact weights + M-tile lists)
    {
        const special_w = [_]f32{ neg_zero, pos_zero, pos_sub, neg_sub, qnan_a, neg_inf, pos_inf, 0.375 };
        var rng = test_operands.Rng.init(0x5153_4750_554d_4f45);

        for ([_]struct { c: u32, k: u32, e: u32 }{
            .{ .c = 1, .k = 1, .e = 1 },
            .{ .c = 33, .k = 8, .e = 32 },
            .{ .c = 512, .k = 8, .e = 256 },
        }, 0..) |tc, ti| {
            const total: usize = @as(usize, tc.c) * @as(usize, tc.k);
            const ids = try allocator.alloc(u32, total);
            defer allocator.free(ids);
            const w = try allocator.alloc(f32, total);
            defer allocator.free(w);

            for (0..tc.c) |tok| {
                var picked: [8]u32 = undefined;
                for (0..tc.k) |ki| {
                    var cand: u32 = @intCast((tok * 13 + ki * 7 + @as(usize, @intCast(rng.nextU64() % tc.e))) % tc.e);
                    while (true) {
                        var dup = false;
                        for (0..ki) |pj| {
                            if (picked[pj] == cand) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) break;
                        cand = @intCast((cand + 1) % tc.e);
                    }
                    picked[ki] = cand;
                    ids[tok * @as(usize, tc.k) + ki] = cand;
                    w[tok * @as(usize, tc.k) + ki] = special_w[(tok + ki) % special_w.len];
                }
            }

            const t16_cap: usize = (@as(usize, tc.e) + total / 16 + 1) * 4;
            const t32_cap: usize = (@as(usize, tc.e) + total / 32 + 1) * 4;
            const ref_einfo = try allocator.alloc(u32, 2 * @as(usize, tc.e));
            defer allocator.free(ref_einfo);
            const ref_st = try allocator.alloc(u32, total);
            defer allocator.free(ref_st);
            const ref_sw = try allocator.alloc(f32, total);
            defer allocator.free(ref_sw);
            const ref_ts = try allocator.alloc(u32, total);
            defer allocator.free(ref_ts);
            var ref_tc: [2]u32 = .{ 0, 0 };
            const ref_t16 = try allocator.alloc(u32, t16_cap);
            defer allocator.free(ref_t16);
            const ref_t32 = try allocator.alloc(u32, t32_cap);
            defer allocator.free(ref_t32);
            @memset(ref_t16, 0);
            @memset(ref_t32, 0);

            try ref.pfGemmMoeGroup(ids, w, ref_einfo, ref_st, ref_sw, ref_ts, &ref_tc, ref_t16, ref_t32, tc.c, tc.k, tc.e);

            var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0100 + @as(u64, ti) });
            defer case.deinit();
            if (total == 1) {
                _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
            }
            const op_ids = try case.input("ids", .uint32, &.{@intCast(total)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u32 = ids },
            });
            const op_w = try case.input("w", .float32, &.{@intCast(total)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = w },
            });
            const op_einfo = try case.output("einfo", .uint32, &.{@intCast(2 * @as(usize, tc.e))}, .{ .layout = .packed_no_contract });
            const op_st = try case.output("st", .uint32, &.{@intCast(total)}, .{ .layout = .packed_no_contract });
            const op_sw = try case.output("sw", .float32, &.{@intCast(total)}, .{ .layout = .packed_no_contract });
            const op_ts = try case.output("ts", .uint32, &.{@intCast(total)}, .{ .layout = .packed_no_contract });
            const op_tc = try case.output("tc", .uint32, &.{2}, .{ .layout = .packed_no_contract });
            const op_t16 = try case.output("t16", .uint32, &.{@intCast(t16_cap)}, .{ .layout = .packed_no_contract });
            const op_t32 = try case.output("t32", .uint32, &.{@intCast(t32_cap)}, .{ .layout = .packed_no_contract });

            const params: ref.MoeGroupParams = .{ .C = tc.c, .K = tc.k, .E = tc.e, ._pad = 0 };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_group);
            try enc.setTensorReadOnly(op_ids.tensor, 0);
            try enc.setTensorReadOnly(op_w.tensor, 1);
            try enc.setTensor(op_einfo.tensor, 2);
            try enc.setTensor(op_st.tensor, 3);
            try enc.setTensor(op_sw.tensor, 4);
            try enc.setTensor(op_ts.tensor, 5);
            try enc.setTensor(op_tc.tensor, 6);
            try enc.setTensor(op_t16.tensor, 7);
            try enc.setTensor(op_t32.tensor, 8);
            try enc.setValue(ref.MoeGroupParams, &params, 9);
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            try op_einfo.expectEqual(u32, ref_einfo);
            try op_st.expectEqual(u32, ref_st);
            try op_ts.expectEqual(u32, ref_ts);
            const got_sw = try op_sw.logical(f32);
            for (0..total) |i| try std.testing.expectEqual(fbits.u(ref_sw[i]), fbits.u(got_sw[i]));
            try op_sw.checkPads();
            op_sw.checked = true;
            try op_tc.expectEqual(u32, &ref_tc);
            const got_t16 = try op_t16.logical(u32);
            try std.testing.expectEqualSlices(u32, ref_t16[0 .. @as(usize, ref_tc[0]) * 4], got_t16[0 .. @as(usize, ref_tc[0]) * 4]);
            try op_t16.checkPads();
            op_t16.checked = true;
            const got_t32 = try op_t32.logical(u32);
            try std.testing.expectEqualSlices(u32, ref_t32[0 .. @as(usize, ref_tc[1]) * 4], got_t32[0 .. @as(usize, ref_tc[1]) * 4]);
            try op_t32.checkPads();
            op_t32.checked = true;
            try case.finish();
        }
    }

    // 2. `qs_fusion_moe_dedup_u32` (B=4/K=4 incl. 0xffffffff + B=8/K=8 full 64 pairs)
    {
        const topk = [_]u32{
            200, 5,   0xffff_ffff, 0,
            0,   200, 12,          5,
            99,  0,   5,           12,
            12,  99,  0xffff_ffff, 200,
        };
        var ref_uids: [64]u32 = undefined;
        var ref_umask: [64]u32 = undefined;
        var ref_uslots: [64]u32 = undefined;
        var ref_ucnt: u32 = 0;
        try ref.moeDedup(&topk, &ref_uids, &ref_umask, &ref_uslots, &ref_ucnt, 4, 4, 64);

        {
            var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0200 });
            defer case.deinit();
            _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
            const op_in = try case.input("topk", .uint32, &.{@intCast(topk.len)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u32 = &topk },
            });
            const op_uids = try case.output("uids", .uint32, &.{64}, .{ .layout = .packed_no_contract });
            const op_umask = try case.output("umask", .uint32, &.{64}, .{ .layout = .packed_no_contract });
            const op_uslots = try case.output("uslots", .uint32, &.{64}, .{ .layout = .packed_no_contract });
            const op_ucnt = try case.output("ucnt", .uint32, &.{1}, .{ .layout = .packed_no_contract });

            const params: ref.MoeDedupParams = .{ .B = 4, .K = 4, .out_cap = 64, ._pad = 0 };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_dedup);
            try enc.setTensorReadOnly(op_in.tensor, 0);
            try enc.setTensor(op_uids.tensor, 1);
            try enc.setTensor(op_umask.tensor, 2);
            try enc.setTensor(op_uslots.tensor, 3);
            try enc.setTensor(op_ucnt.tensor, 4);
            try enc.setValue(ref.MoeDedupParams, &params, 5);
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            try op_ucnt.expectEqual(u32, &.{ref_ucnt});
            try op_uids.expectEqual(u32, &ref_uids);
            try op_umask.expectEqual(u32, &ref_umask);
            try op_uslots.expectEqual(u32, &ref_uslots);
            try case.finish();
        }

        // B=8, K=8 full 64-pair dispatch: >32 unique IDs (exercises `j += 32` store stride) with
        // cross-token overlaps across tokens 0..7 (exercises mask bits 4..7 and slot nibbles 4..7).
        var topk8: [64]u32 = undefined;
        for (0..8) |t| {
            // Slots 0..1: shared across tokens (slot 0 shared by all 8 tokens, slot 1 shared by t and t^4).
            topk8[t * 8 + 0] = 500;
            topk8[t * 8 + 1] = @intCast(510 + (t & 3));
            // Slots 2..6: 5 unique IDs per token => 40 per-token IDs (total 45 unique IDs > 32).
            for (0..5) |s| {
                topk8[t * 8 + 2 + s] = @intCast(100 + (7 - t) * 10 + (4 - s));
            }
            // Slot 7: mix of shared ID on odd tokens and invalid padding on even tokens.
            topk8[t * 8 + 7] = if ((t & 1) == 0) 0xffff_ffff else 777;
        }
        try ref.moeDedup(&topk8, &ref_uids, &ref_umask, &ref_uslots, &ref_ucnt, 8, 8, 64);
        try std.testing.expect(ref_ucnt > 32);

        {
            var case8 = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0201 });
            defer case8.deinit();
            _ = try case8.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
            const op_in8 = try case8.input("topk8", .uint32, &.{@intCast(topk8.len)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u32 = &topk8 },
            });
            const op_uids8 = try case8.output("uids", .uint32, &.{64}, .{ .layout = .packed_no_contract });
            const op_umask8 = try case8.output("umask", .uint32, &.{64}, .{ .layout = .packed_no_contract });
            const op_uslots8 = try case8.output("uslots", .uint32, &.{64}, .{ .layout = .packed_no_contract });
            const op_ucnt8 = try case8.output("ucnt", .uint32, &.{1}, .{ .layout = .packed_no_contract });

            const params8: ref.MoeDedupParams = .{ .B = 8, .K = 8, .out_cap = 64, ._pad = 0 };
            var cb8 = try ctx.beginCommandBuffer(true);
            var enc8 = try cb8.beginCompute();
            try enc8.bindPipeline(qs.op_contract.mintTestTicket(), pso_dedup);
            try enc8.setTensorReadOnly(op_in8.tensor, 0);
            try enc8.setTensor(op_uids8.tensor, 1);
            try enc8.setTensor(op_umask8.tensor, 2);
            try enc8.setTensor(op_uslots8.tensor, 3);
            try enc8.setTensor(op_ucnt8.tensor, 4);
            try enc8.setValue(ref.MoeDedupParams, &params8, 5);
            try enc8.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 32, 1, 1 });
            enc8.end();
            _ = try cb8.commitAndWait();

            try op_ucnt8.expectEqual(u32, &.{ref_ucnt});
            try op_uids8.expectEqual(u32, &ref_uids);
            try op_umask8.expectEqual(u32, &ref_umask);
            try op_uslots8.expectEqual(u32, &ref_uslots);
            try case8.finish();
        }
    }

    // 3. `qs_fusion_head_pick_toph_f32` (ties, -0/+0, NaN, +/-inf, subnormals, n_chunks=10 & 1940)
    {
        const pv = [_]f32{ qnan_a, neg_zero, pos_inf, neg_inf, neg_sub, pos_sub, pos_zero, pos_inf, neg_inf, snan };
        const pi = [_]u32{ 100, 101, 102, 103, 104, 105, 106, 107, 108, 109 };
        var ref_hc: [10]u32 = undefined;
        var ref_hr: [10]u32 = undefined;
        try ref.headPickTopH(&pv, &pi, &ref_hc, &ref_hr, 1, 10, 10);

        {
            var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0300 });
            defer case.deinit();
            const op_pv = try case.input("pv", .float32, &.{@intCast(pv.len)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = &pv },
            });
            const op_pi = try case.input("pi", .uint32, &.{@intCast(pi.len)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u32 = &pi },
            });
            const op_hc = try case.output("hc", .uint32, &.{10}, .{ .layout = .packed_no_contract });
            const op_hr = try case.output("hr", .uint32, &.{10}, .{ .layout = .packed_no_contract });

            const params: ref.HeadPickTopHParams = .{ .B = 1, .n_chunks = 10, .H = 10, ._pad = 0 };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_toph);
            try enc.setTensorReadOnly(op_pv.tensor, 0);
            try enc.setTensorReadOnly(op_pi.tensor, 1);
            try enc.setTensor(op_hc.tensor, 2);
            try enc.setTensor(op_hr.tensor, 3);
            try enc.setValue(ref.HeadPickTopHParams, &params, 4);
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 64, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            try op_hc.expectEqual(u32, &ref_hc);
            try op_hr.expectEqual(u32, &ref_hr);
            try case.finish();
        }

        // Large case: B=2, n_chunks=1940, H=32 with dense specials mix.
        const specials = [_]f32{ qnan_a, qnan_b, snan, neg_inf, -50.0, neg_sub, neg_zero, pos_zero, pos_sub, 1.5, 1.5, pos_inf };
        var rng = test_operands.Rng.init(0x5153_4750_5554_4f50);
        const pv_big = try allocator.alloc(f32, 2 * 1940);
        defer allocator.free(pv_big);
        const pi_big = try allocator.alloc(u32, 2 * 1940);
        defer allocator.free(pi_big);
        const ref_hc_big = try allocator.alloc(u32, 2 * 32);
        defer allocator.free(ref_hc_big);
        const ref_hr_big = try allocator.alloc(u32, 2 * 32);
        defer allocator.free(ref_hr_big);
        for (0..2 * 1940) |i| {
            pv_big[i] = specials[@intCast(rng.nextU64() % specials.len)];
            pi_big[i] = @intCast(i * 3 + 7);
        }
        try ref.headPickTopH(pv_big, pi_big, ref_hc_big, ref_hr_big, 2, 1940, 32);

        {
            var case2 = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0301 });
            defer case2.deinit();
            const op_pvb = try case2.input("pv_big", .float32, &.{@intCast(pv_big.len)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = pv_big },
            });
            const op_pib = try case2.input("pi_big", .uint32, &.{@intCast(pi_big.len)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u32 = pi_big },
            });
            const op_hcb = try case2.output("hc_big", .uint32, &.{2 * 32}, .{ .layout = .packed_no_contract });
            const op_hrb = try case2.output("hr_big", .uint32, &.{2 * 32}, .{ .layout = .packed_no_contract });

            const params_b: ref.HeadPickTopHParams = .{ .B = 2, .n_chunks = 1940, .H = 32, ._pad = 0 };
            var cb2 = try ctx.beginCommandBuffer(true);
            var enc2 = try cb2.beginCompute();
            try enc2.bindPipeline(qs.op_contract.mintTestTicket(), pso_toph);
            try enc2.setTensorReadOnly(op_pvb.tensor, 0);
            try enc2.setTensorReadOnly(op_pib.tensor, 1);
            try enc2.setTensor(op_hcb.tensor, 2);
            try enc2.setTensor(op_hrb.tensor, 3);
            try enc2.setValue(ref.HeadPickTopHParams, &params_b, 4);
            try enc2.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 2, 1, 1 }, .{ 64, 1, 1 });
            enc2.end();
            _ = try cb2.commitAndWait();

            try op_hcb.expectEqual(u32, ref_hc_big);
            try op_hrb.expectEqual(u32, ref_hr_big);
            try case2.finish();
        }
    }

    // 4. `qs_fusion_head_pick_top4x64_f32` (draft-only 64x4: ties, -0/+0, NaN, +/-inf, n_chunks=70 & 512)
    {
        for ([_]u32{ 70, 512 }, 0..) |nc, ni| {
            const pv = try allocator.alloc(f32, nc);
            defer allocator.free(pv);
            const pi = try allocator.alloc(u32, nc);
            defer allocator.free(pi);
            @memset(pv, -100.0);
            for (0..nc) |i| pi[i] = @intCast(1000 + i);
            pv[0] = qnan_a;
            pv[1] = snan;
            pv[64] = neg_zero;
            pv[65] = neg_sub;
            if (nc >= 512) {
                pv[128] = pos_inf;
                pv[192] = pos_sub;
                pv[256] = pos_zero;
                pv[320] = pos_inf;
                pv[384] = neg_inf;
                pv[448] = 10.0;
            }

            var ref_out: [256]u32 = undefined;
            try ref.headPickTop4x64(pv, pi, &ref_out, 1, nc);

            var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0400 + @as(u64, ni) });
            defer case.deinit();
            const op_pv = try case.input("pv", .float32, &.{@intCast(nc)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = pv },
            });
            const op_pi = try case.input("pi", .uint32, &.{@intCast(nc)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u32 = pi },
            });
            const op_out = try case.output("out", .uint32, &.{256}, .{ .layout = .packed_no_contract });

            const params: ref.HeadPickTop4x64Params = .{ .B = 1, .n_chunks = nc };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_top4);
            try enc.setTensorReadOnly(op_pv.tensor, 0);
            try enc.setTensorReadOnly(op_pi.tensor, 1);
            try enc.setTensor(op_out.tensor, 2);
            try enc.setValue(ref.HeadPickTop4x64Params, &params, 3);
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 64, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            try op_out.expectEqual(u32, &ref_out);
            try case.finish();
        }
    }
}

test "gpu: rdna_decode_ops (gdn_norm_gate_q8, ple_conv_add, hc_comb_norm_q8) parity" {
    const allocator = std.testing.allocator;
    const ref = @import("quickgroup_fusion").rdna_decode_ops_ref;

    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const pso_gdn = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_fusion_gdn_norm_gate_q8_f32",
        .msl_source = ref.standalone_msl.RDNA_DECODE_OPS_MSL,
        .math_mode = .precise,
    });
    const pso_ple = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_fusion_ple_conv_add_f32",
        .msl_source = ref.standalone_msl.RDNA_DECODE_OPS_MSL,
        .math_mode = .precise,
    });
    const pso_hc = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_fusion_hc_comb_norm_q8_f32",
        .msl_source = ref.standalone_msl.RDNA_DECODE_OPS_MSL,
        .math_mode = .precise,
    });

    var rng = test_operands.Rng.init(0x5153_4750_5552_444e);

    // 1. `qs_fusion_gdn_norm_gate_q8_f32`
    {
        const B: u32 = 2;
        const H: u32 = 4;
        const out_stride: u32 = 1024;
        const out_off: u32 = 128;
        const z_stride: u32 = 768;
        const q8_stride: u32 = H * 4 * 40;

        const out_in = try allocator.alloc(f32, B * out_stride);
        defer allocator.free(out_in);
        const z_in = try allocator.alloc(f32, B * z_stride);
        defer allocator.free(z_in);
        var ssm_norm: [128]f32 = undefined;
        const ref_q8 = try allocator.alloc(u8, B * q8_stride);
        defer allocator.free(ref_q8);
        for (out_in) |*v| v.* = rng.nextUnitF32() * 1.5;
        for (z_in) |*v| v.* = rng.nextUnitF32() * 2.0;
        for (&ssm_norm) |*v| v.* = 0.5 + @abs(rng.nextUnitF32());

        const params: ref.GdnNormGateQ8Params = .{
            .B = B,
            .v_heads = H,
            .out_row_stride_elems = out_stride,
            .out_offset_elems = out_off,
            .z_row_stride_elems = z_stride,
            .out_q8_row_stride_bytes = q8_stride,
            .eps = 1e-6,
            ._pad = 0,
        };
        try ref.gdnNormGateQ8Ref(out_in, &ssm_norm, z_in, ref_q8, params);

        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0201 });
        defer case.deinit();
        const op_out = try case.input("out_in", .float32, &.{@intCast(out_in.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = out_in } });
        const op_norm = try case.input("ssm_norm", .float32, &.{@intCast(ssm_norm.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &ssm_norm } });
        const op_z = try case.input("z_in", .float32, &.{@intCast(z_in.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = z_in } });
        const op_q8 = try case.output("out_q8", .uint8, &.{@intCast(ref_q8.len)}, .{ .layout = .packed_no_contract });

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_gdn);
        try enc.setTensorReadOnly(op_out.tensor, 0);
        try enc.setTensorReadOnly(op_norm.tensor, 1);
        try enc.setTensorReadOnly(op_z.tensor, 2);
        try enc.setTensor(op_q8.tensor, 3);
        try enc.setValue(ref.GdnNormGateQ8Params, &params, 4);
        try enc.launchThreadgroups(tt, .{ B * H, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try op_q8.expectEqual(u8, ref_q8);
        try case.finish();
    }

    // 2. `qs_fusion_ple_conv_add_f32` (B=8 checkpoints)
    {
        const B: u32 = 8;
        const ch: u32 = 512;
        const hidden_ref = try allocator.alloc(f32, B * ch);
        defer allocator.free(hidden_ref);
        const hidden_init = try allocator.alloc(f32, B * ch);
        defer allocator.free(hidden_init);
        const gated = try allocator.alloc(f32, B * ch);
        defer allocator.free(gated);
        const normed = try allocator.alloc(f32, B * ch);
        defer allocator.free(normed);
        const hist_in = try allocator.alloc(f32, 9 * ch);
        defer allocator.free(hist_in);
        const w_f16 = try allocator.alloc(u16, 4 * ch);
        defer allocator.free(w_f16);
        const hist_ref = try allocator.alloc(f32, B * 9 * ch);
        defer allocator.free(hist_ref);

        for (hidden_init) |*v| v.* = rng.nextUnitF32();
        @memcpy(hidden_ref, hidden_init);
        for (gated) |*v| v.* = rng.nextUnitF32();
        for (normed) |*v| v.* = rng.nextUnitF32();
        for (hist_in) |*v| v.* = rng.nextUnitF32();
        for (w_f16) |*w| {
            const fh: f16 = @floatCast(rng.nextUnitF32() * 0.75);
            w.* = @bitCast(fh);
        }

        const params: ref.PleConvAddParams = .{ .B = B, .channels = ch, .write_checkpoints = 1, ._pad = 0 };
        try ref.pleConvAddRef(hidden_ref, gated, normed, hist_in, w_f16, hist_ref, params);

        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0202 });
        defer case.deinit();
        const op_hid = try case.inout("hidden", .float32, &.{@intCast(hidden_init.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = hidden_init } });
        const op_gate = try case.input("gated", .float32, &.{@intCast(gated.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = gated } });
        const op_norm = try case.input("normed", .float32, &.{@intCast(normed.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = normed } });
        const op_hin = try case.input("hist_in", .float32, &.{@intCast(hist_in.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = hist_in } });
        const op_w = try case.input("w_f16", .uint16, &.{@intCast(w_f16.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = w_f16 } });
        const op_hout = try case.output("hist_out", .float32, &.{@intCast(hist_ref.len)}, .{ .layout = .packed_no_contract });

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_ple);
        try enc.setTensor(op_hid.tensor, 0);
        try enc.setTensorReadOnly(op_gate.tensor, 1);
        try enc.setTensorReadOnly(op_norm.tensor, 2);
        try enc.setTensorReadOnly(op_hin.tensor, 3);
        try enc.setTensorReadOnly(op_w.tensor, 4);
        try enc.setTensor(op_hout.tensor, 5);
        try enc.setValue(ref.PleConvAddParams, &params, 6);
        try enc.launchThreadgroups(tt, .{ (ch + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try op_hid.expectEqual(f32, hidden_ref);
        try op_hout.expectEqual(f32, hist_ref);
        try case.finish();
    }

    // 3. `qs_fusion_hc_comb_norm_q8_f32` (with shared expert)
    {
        const B: u32 = 2;
        const D: u32 = 2048;
        const res_ref = try allocator.alloc(f32, B * 4 * D);
        defer allocator.free(res_ref);
        const res_init = try allocator.alloc(f32, B * 4 * D);
        defer allocator.free(res_init);
        const blk_out = try allocator.alloc(f32, B * D);
        defer allocator.free(blk_out);
        const inj = try allocator.alloc(f32, B * 512);
        defer allocator.free(inj);
        const sh_out = try allocator.alloc(f32, B * D);
        defer allocator.free(sh_out);
        const sh_gate = try allocator.alloc(f32, B * 4);
        defer allocator.free(sh_gate);
        const nw = try allocator.alloc(f32, 4 * D);
        defer allocator.free(nw);
        const xn_ref = try allocator.alloc(f32, B * 4 * D);
        defer allocator.free(xn_ref);
        const q8_ref = try allocator.alloc(u8, B * 4 * 64 * 40);
        defer allocator.free(q8_ref);

        for (res_init) |*v| v.* = rng.nextUnitF32();
        @memcpy(res_ref, res_init);
        for (blk_out) |*v| v.* = rng.nextUnitF32() * 0.75;
        for (inj) |*v| v.* = rng.nextUnitF32() * 1.5;
        for (sh_out) |*v| v.* = rng.nextUnitF32() * 0.75;
        for (sh_gate) |*v| v.* = rng.nextUnitF32();
        for (nw) |*v| v.* = 0.5 + @abs(rng.nextUnitF32());

        const params: ref.HcCombNormQ8Params = .{
            .B = B,
            .dim = D,
            .inject_stride_elems = 512,
            .shexp_gate_stride_elems = 4,
            .has_shexp = 1,
            .eps = 1e-6,
            ._pad0 = 0,
            ._pad1 = 0,
        };
        try ref.hcCombNormQ8Ref(res_ref, blk_out, inj, sh_out, sh_gate, nw, xn_ref, q8_ref, params);

        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0203 });
        defer case.deinit();
        const op_res = try case.inout("res_hc", .float32, &.{@intCast(res_init.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = res_init } });
        const op_blk = try case.input("blk_out", .float32, &.{@intCast(blk_out.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = blk_out } });
        const op_inj = try case.input("inject", .float32, &.{@intCast(inj.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = inj } });
        const op_sho = try case.input("shexp_out", .float32, &.{@intCast(sh_out.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = sh_out } });
        const op_shg = try case.input("shexp_gate", .float32, &.{@intCast(sh_gate.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = sh_gate } });
        const op_nw = try case.input("next_norm_w", .float32, &.{@intCast(nw.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = nw } });
        const op_xn = try case.output("out_xn", .float32, &.{@intCast(xn_ref.len)}, .{ .layout = .packed_no_contract });
        const op_q8 = try case.output("out_q8", .uint8, &.{@intCast(q8_ref.len)}, .{ .layout = .packed_no_contract });

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_hc);
        try enc.setTensor(op_res.tensor, 0);
        try enc.setTensorReadOnly(op_blk.tensor, 1);
        try enc.setTensorReadOnly(op_inj.tensor, 2);
        try enc.setTensorReadOnly(op_sho.tensor, 3);
        try enc.setTensorReadOnly(op_shg.tensor, 4);
        try enc.setTensorReadOnly(op_nw.tensor, 5);
        try enc.setTensor(op_xn.tensor, 6);
        try enc.setTensor(op_q8.tensor, 7);
        try enc.setValue(ref.HcCombNormQ8Params, &params, 8);
        try enc.launchThreadgroups(tt, .{ B * 4, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try op_res.expectEqual(f32, res_ref);
        try op_xn.expectEqual(f32, xn_ref);
        try op_q8.expectEqual(u8, q8_ref);
        try case.finish();
    }
}

test "gpu: rdna_qwen4_aux (all 16 portable Qwen4 Form A ops) parity" {
    const allocator = std.testing.allocator;
    const ref = @import("quickgroup_fusion").rdna_qwen4_aux_ref;
    const msl = ref.standalone_msl.RDNA_QWEN4_AUX_MSL;

    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const pso_init_hc = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_init_hc_f32", .msl_source = msl, .math_mode = .precise });
    const pso_hc_norm = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_hc_norm_q8_f32", .msl_source = msl, .math_mode = .precise });
    const pso_hc_premix = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_hc_pre_mix_q8_f32", .msl_source = msl, .math_mode = .precise });
    const pso_scale_silu = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_scale_silu_q8_f32", .msl_source = msl, .math_mode = .precise });
    const pso_conv4 = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_conv4_silu_f32", .msl_source = msl, .math_mode = .precise });
    const pso_ple_gate = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_ple_gate_f32", .msl_source = msl, .math_mode = .precise });
    const pso_qk_rope = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_qsa_qk_rope_f32", .msl_source = msl, .math_mode = .precise });
    const pso_iprep = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_qsa_iprep_f32", .msl_source = msl, .math_mode = .precise });
    const pso_pool = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_qsa_pool_f16", .msl_source = msl, .math_mode = .precise });
    const pso_router = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_moe_router_f32", .msl_source = msl, .math_mode = .precise });
    const pso_swiglu = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_swiglu_q8_f32", .msl_source = msl, .math_mode = .precise });
    const pso_rowdot = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_rowdot_f32", .msl_source = msl, .math_mode = .precise });
    const pso_gemv_bf16 = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_gemv_bf16_f32", .msl_source = msl, .math_mode = .precise });
    const pso_gemv_f32 = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_gemv_f32_f32", .msl_source = msl, .math_mode = .precise });
    const pso_rmsnorm = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_rmsnorm_q8_f32", .msl_source = msl, .math_mode = .precise });
    const pso_df_rope = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_df_qk_norm_rope_f32", .msl_source = msl, .math_mode = .precise });
    const pso_copy_strided = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_copy_strided_f32", .msl_source = msl, .math_mode = .precise });

    var rng = test_operands.Rng.init(0x5153_4750_5541_5558);

    // 1-4. init_hc -> hc_norm_q8 (dim=512 > 256, both write_q8=1 & 0) -> hc_pre_mix_q8 (wg > 0) -> scale_silu_q8 (n_elems=96 < 256)
    {
        const B: u32 = 2;
        const D: u32 = 512;
        const emb = try allocator.alloc(f32, B * D);
        defer allocator.free(emb);
        const w_hc = try allocator.alloc(f32, 4 * D);
        defer allocator.free(w_hc);
        const gate = try allocator.alloc(f32, B * 4 * D);
        defer allocator.free(gate);
        for (emb) |*v| v.* = rng.nextUnitF32();
        for (w_hc) |*v| v.* = 0.5 + @abs(rng.nextUnitF32());
        for (gate) |*v| v.* = rng.nextUnitF32() * 1.5;

        const p1: ref.InitHcParams = .{ .B = B, .dim = D };
        const p2: ref.HcNormQ8Params = .{ .B = B, .dim = D, .write_q8 = 1, .eps = 1e-6 };
        const p2_noq8: ref.HcNormQ8Params = .{ .B = B, .dim = D, .write_q8 = 0, .eps = 1e-6 };
        const p3: ref.HcPreMixQ8Params = .{ .B = B, .dim = D };
        const p4: ref.ScaleSiluQ8Params = .{ .B = B, .in_stride_elems = D, .n_elems = 96 };

        const exp_hc = try allocator.alloc(f32, B * 4 * D);
        defer allocator.free(exp_hc);
        const exp_xn = try allocator.alloc(f32, B * 4 * D);
        defer allocator.free(exp_xn);
        const exp_xn_noq8 = try allocator.alloc(f32, B * 4 * D);
        defer allocator.free(exp_xn_noq8);
        const exp_xn_q8 = try allocator.alloc(u8, B * 4 * (D / 32) * 40);
        defer allocator.free(exp_xn_q8);
        const exp_cur = try allocator.alloc(f32, B * D);
        defer allocator.free(exp_cur);
        const exp_cur_q8 = try allocator.alloc(u8, B * (D / 32) * 40);
        defer allocator.free(exp_cur_q8);
        const exp_lo_q8 = try allocator.alloc(u8, B * (96 / 32) * 40);
        defer allocator.free(exp_lo_q8);

        try ref.initHcRef(exp_hc, emb, p1);
        try ref.hcNormQ8Ref(exp_xn, exp_hc, w_hc, exp_xn_q8, p2);
        try ref.hcNormQ8Ref(exp_xn_noq8, exp_hc, w_hc, null, p2_noq8);
        try ref.hcPreMixQ8Ref(exp_cur, exp_xn, gate, exp_cur_q8, p3);
        try ref.scaleSiluQ8Ref(exp_lo_q8, exp_cur, p4);

        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0301 });
        defer case.deinit();
        const op_emb = try case.input("emb", .float32, &.{@intCast(emb.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = emb } });
        const op_w = try case.input("w_hc", .float32, &.{@intCast(w_hc.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = w_hc } });
        const op_gate = try case.input("gate", .float32, &.{@intCast(gate.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = gate } });
        const op_hc = try case.output("hc", .float32, &.{@intCast(exp_hc.len)}, .{ .layout = .packed_no_contract });
        const op_xn = try case.output("xn", .float32, &.{@intCast(exp_xn.len)}, .{ .layout = .packed_no_contract });
        const op_xn_noq8 = try case.output("xn_noq8", .float32, &.{@intCast(exp_xn_noq8.len)}, .{ .layout = .packed_no_contract });
        const op_xn_q8 = try case.output("xn_q8", .uint8, &.{@intCast(exp_xn_q8.len)}, .{ .layout = .packed_no_contract });
        const op_cur = try case.output("cur", .float32, &.{@intCast(exp_cur.len)}, .{ .layout = .packed_no_contract });
        const op_cur_q8 = try case.output("cur_q8", .uint8, &.{@intCast(exp_cur_q8.len)}, .{ .layout = .packed_no_contract });
        const op_lo_q8 = try case.output("lo_q8", .uint8, &.{@intCast(exp_lo_q8.len)}, .{ .layout = .packed_no_contract });

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_init_hc);
        try enc.setTensor(op_hc.tensor, 0);
        try enc.setTensorReadOnly(op_emb.tensor, 1);
        try enc.setValue(ref.InitHcParams, &p1, 2);
        try enc.launchThreadgroups(tt, .{ (B * D + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
        enc.memoryBarrierBuffers();

        try enc.bindPipeline(tt, pso_hc_norm);
        try enc.setTensor(op_xn.tensor, 0);
        try enc.setTensorReadOnly(op_hc.tensor, 1);
        try enc.setTensorReadOnly(op_w.tensor, 2);
        try enc.setTensor(op_xn_q8.tensor, 3);
        try enc.setValue(ref.HcNormQ8Params, &p2, 4);
        try enc.launchThreadgroups(tt, .{ B * 4, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_hc_norm);
        try enc.setTensor(op_xn_noq8.tensor, 0);
        try enc.setTensorReadOnly(op_hc.tensor, 1);
        try enc.setTensorReadOnly(op_w.tensor, 2);
        try enc.setTensor(op_xn_q8.tensor, 3);
        try enc.setValue(ref.HcNormQ8Params, &p2_noq8, 4);
        try enc.launchThreadgroups(tt, .{ B * 4, 1, 1 }, .{ 256, 1, 1 });
        enc.memoryBarrierBuffers();

        try enc.bindPipeline(tt, pso_hc_premix);
        try enc.setTensor(op_cur.tensor, 0);
        try enc.setTensorReadOnly(op_xn.tensor, 1);
        try enc.setTensorReadOnly(op_gate.tensor, 2);
        try enc.setTensor(op_cur_q8.tensor, 3);
        try enc.setValue(ref.HcPreMixQ8Params, &p3, 4);
        try enc.launchThreadgroups(tt, .{ B * (D / 256), 1, 1 }, .{ 256, 1, 1 });
        enc.memoryBarrierBuffers();

        try enc.bindPipeline(tt, pso_scale_silu);
        try enc.setTensor(op_lo_q8.tensor, 0);
        try enc.setTensorReadOnly(op_cur.tensor, 1);
        try enc.setValue(ref.ScaleSiluQ8Params, &p4, 2);
        try enc.launchThreadgroups(tt, .{ B, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try op_hc.expectEqual(f32, exp_hc);
        try op_xn.expectEqual(f32, exp_xn);
        try op_xn_noq8.expectEqual(f32, exp_xn_noq8);
        try op_xn_q8.expectEqual(u8, exp_xn_q8);
        try op_cur.expectEqual(f32, exp_cur);
        try op_cur_q8.expectEqual(u8, exp_cur_q8);
        try op_lo_q8.expectEqual(u8, exp_lo_q8);
        try case.finish();
    }

    // 5-15. Exact bit-for-bit parity covering ALL previously untested branches (A1-A5, not-blocking #4)
    {
        const C: u32 = 320; // > 256 -> multi-TG conv4
        const IN_STRIDE: u32 = 384; // > C -> strided QKVZ input (A2)
        const qin = try allocator.alloc(f32, 4 * IN_STRIDE);
        defer allocator.free(qin);
        const st_in = try allocator.alloc(f32, 3 * C);
        defer allocator.free(st_in);
        const cw = try allocator.alloc(f32, 4 * C);
        defer allocator.free(cw);
        for (qin) |*v| v.* = rng.nextUnitF32();
        for (st_in) |*v| v.* = rng.nextUnitF32();
        for (cw) |*v| v.* = rng.nextUnitF32() * 0.75;

        const pg_k = try allocator.alloc(f32, 4 * 512);
        defer allocator.free(pg_k);
        const pg_q = try allocator.alloc(f32, 4 * 512);
        defer allocator.free(pg_q);
        const pg_v = try allocator.alloc(f32, 512);
        defer allocator.free(pg_v);
        for (pg_k) |*v| v.* = rng.nextUnitF32();
        for (pg_q) |*v| v.* = rng.nextUnitF32();
        for (pg_v) |*v| v.* = rng.nextUnitF32();

        const qf = try allocator.alloc(f32, 2 * 8192);
        defer allocator.free(qf);
        const ki = try allocator.alloc(f32, 2 * 512);
        defer allocator.free(ki);
        const vi = try allocator.alloc(f32, 2 * 512);
        defer allocator.free(vi);
        var norm256: [256]f32 = @splat(1.0);
        for (&norm256, 0..) |*v, i| v.* = 0.75 + @as(f32, @floatFromInt(i & 7)) * 0.05;
        for (qf) |*v| v.* = rng.nextUnitF32();
        for (ki) |*v| v.* = rng.nextUnitF32();
        for (vi) |*v| v.* = rng.nextUnitF32();

        // B=12 tokens (3 pooled blocks), pool runs first_block=1, n_blocks=2
        const iqk = try allocator.alloc(f32, 12 * 640);
        defer allocator.free(iqk);
        for (iqk) |*v| v.* = rng.nextUnitF32();

        var rlog: [2 * 256]f32 = undefined;
        for (&rlog) |*v| v.* = rng.nextUnitF32() * 3.0;

        // SwiGLU: 300 elems (% 256 != 0 -> exercises A5 non-divergent Q8 barrier path!)
        const sw_g = try allocator.alloc(f32, 300);
        defer allocator.free(sw_g);
        const sw_u = try allocator.alloc(f32, 300);
        defer allocator.free(sw_u);
        for (sw_g) |*v| v.* = rng.nextUnitF32();
        for (sw_u) |*v| v.* = rng.nextUnitF32();

        // RowDot: B=2, K=512 (> 256), out_stride=4 (> 1)
        const rdx = try allocator.alloc(f32, 2 * 512);
        defer allocator.free(rdx);
        const rdw = try allocator.alloc(f32, 512);
        defer allocator.free(rdw);
        for (rdx) |*v| v.* = rng.nextUnitF32();
        for (rdw) |*v| v.* = rng.nextUnitF32();

        var gw: [16 * 64]u16 = undefined;
        var gx: [2 * 64]f32 = undefined;
        for (&gw) |*w| {
            const bits: u32 = @bitCast(rng.nextUnitF32());
            w.* = @intCast(bits >> 16);
        }
        for (&gx) |*v| v.* = rng.nextUnitF32();

        // RMSNorm: B=2, dim=512, both write_q8=1 and write_q8=0
        const rn_x = try allocator.alloc(f32, 2 * 512);
        defer allocator.free(rn_x);
        const rn_w = try allocator.alloc(f32, 512);
        defer allocator.free(rn_w);
        for (rn_x) |*v| v.* = rng.nextUnitF32();
        for (rn_w) |*v| v.* = 0.5 + @abs(rng.nextUnitF32());

        // DFlash-2: BOTH mode=0 (in-place Q/K, A3!) and mode=1 (KV ring inject)
        const df0_q = try allocator.alloc(f32, 16 * 128);
        defer allocator.free(df0_q);
        const df0_k = try allocator.alloc(f32, 2 * 128);
        defer allocator.free(df0_k);
        const df1_q = try allocator.alloc(f32, 16 * 128);
        defer allocator.free(df1_q);
        const df1_k = try allocator.alloc(f32, 2 * 128);
        defer allocator.free(df1_k);
        const df1_v = try allocator.alloc(f32, 2 * 128);
        defer allocator.free(df1_v);
        for (df0_q) |*v| v.* = rng.nextUnitF32();
        for (df0_k) |*v| v.* = rng.nextUnitF32();
        for (df1_q) |*v| v.* = rng.nextUnitF32();
        for (df1_k) |*v| v.* = rng.nextUnitF32();
        for (df1_v) |*v| v.* = rng.nextUnitF32();

        const pc1: ref.Conv4SiluParams = .{ .B = 4, .channels = C, .write_checkpoints = 1, .in_row_stride = IN_STRIDE, .out_row_stride = C };
        const pc0: ref.Conv4SiluParams = .{ .B = 4, .channels = C, .write_checkpoints = 0, .in_row_stride = IN_STRIDE, .out_row_stride = C };
        const ppg: ref.PleGateParams = .{ .B = 1, .dim = 512 };
        const pqr: ref.QsaQkRopeParams = .{ .B = 2, .pos0 = 1, .rope_theta = 1e7, .eps = 1e-6 };
        const pip: ref.QsaIprepParams = .{ .B = 12, .pos0 = 0, .rope_theta = 1e7, .eps = 1e-6 };
        const ppl: ref.QsaPoolF16Params = .{ .first_block = 1, .n_blocks = 2, .rope_theta = 1e7, .eps = 1e-6 };
        const prt: ref.MoeRouterParams = .{ .B = 2 };
        const psw0: ref.SwigluQ8Params = .{ .n_elems = 300, .write_q8 = 0 };
        const psw1: ref.SwigluQ8Params = .{ .n_elems = 300, .write_q8 = 1 };
        const prd: ref.RowDotParams = .{ .B = 2, .K = 512, .out_stride_elems = 4 };
        const pgv: ref.GemvBf16Params = .{ .B = 2, .M = 16, .K = 64, .y_stride_elems = 16, .x_stride_elems = 64 };
        const prn1: ref.RmsNormQ8Params = .{ .B = 2, .dim = 512, .write_q8 = 1, .eps = 1e-6 };
        const prn0: ref.RmsNormQ8Params = .{ .B = 2, .dim = 512, .write_q8 = 0, .eps = 1e-6 };
        const pdf0: ref.DfQkNormRopeParams = .{ .B = 1, .pos0 = 7, .mode = 0, .rope_theta = 1e7, .eps = 1e-6 };
        const pdf1: ref.DfQkNormRopeParams = .{ .B = 1, .pos0 = 3, .mode = 1, .rope_theta = 1e7, .eps = 1e-6 };

        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0302 });
        defer case.deinit();
        const op_qin = try case.input("qin", .float32, &.{@intCast(qin.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = qin } });
        const op_qout1 = try case.output("qout1", .float32, &.{@intCast(4 * C)}, .{ .layout = .packed_no_contract });
        const op_qout0 = try case.output("qout0", .float32, &.{@intCast(4 * C)}, .{ .layout = .packed_no_contract });
        const op_stin = try case.input("stin", .float32, &.{@intCast(st_in.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = st_in } });
        const op_cw = try case.input("cw", .float32, &.{@intCast(cw.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = cw } });
        const op_stout1 = try case.output("stout1", .float32, &.{@intCast(4 * 3 * C)}, .{ .layout = .packed_no_contract });
        const op_stout0 = try case.output("stout0", .float32, &.{@intCast(3 * C)}, .{ .layout = .packed_no_contract });

        const op_pgo = try case.output("pgo", .float32, &.{4 * 512}, .{ .layout = .packed_no_contract });
        const op_pgk = try case.input("pgk", .float32, &.{@intCast(pg_k.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = pg_k } });
        const op_pgq = try case.input("pgq", .float32, &.{@intCast(pg_q.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = pg_q } });
        const op_pgv = try case.input("pgv", .float32, &.{@intCast(pg_v.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = pg_v } });

        const op_qo = try case.output("qo", .float32, &.{2 * 4096}, .{ .layout = .packed_no_contract });
        const op_go = try case.output("go", .float32, &.{2 * 4096}, .{ .layout = .packed_no_contract });
        const op_qf = try case.input("qf", .float32, &.{@intCast(qf.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = qf } });
        const op_ki = try case.input("ki", .float32, &.{@intCast(ki.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = ki } });
        const op_vi = try case.input("vi", .float32, &.{@intCast(vi.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = vi } });
        const zeros_kv = try allocator.alloc(f32, 4 * 512);
        defer allocator.free(zeros_kv);
        @memset(zeros_kv, 0.0);
        const op_kc = try case.inout("kc", .float32, &.{4 * 512}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = zeros_kv } });
        const op_vc = try case.inout("vc", .float32, &.{4 * 512}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = zeros_kv } });
        const op_n256 = try case.input("n256", .float32, &.{256}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &norm256 } });

        const op_iqk = try case.input("iqk", .float32, &.{@intCast(iqk.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = iqk } });
        const op_iqo = try case.output("iqo", .float32, &.{12 * 512}, .{ .layout = .packed_no_contract });
        const op_ikc = try case.output("ikc", .float32, &.{12 * 128}, .{ .layout = .packed_no_contract });
        var zeros_ip16: [3 * 128]u16 = @splat(0);
        const op_ip16 = try case.inout("ip16", .uint16, &.{3 * 128}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &zeros_ip16 } });

        const op_rids = try case.output("rids", .uint32, &.{2 * 8}, .{ .layout = .packed_no_contract });
        const op_rw = try case.output("rw", .float32, &.{2 * 8}, .{ .layout = .packed_no_contract });
        const op_rlog = try case.input("rlog", .float32, &.{2 * 256}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &rlog } });

        const op_swg = try case.input("swg", .float32, &.{300}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = sw_g } });
        const op_swu = try case.input("swu", .float32, &.{300}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = sw_u } });
        const op_swf = try case.output("swf", .float32, &.{300}, .{ .layout = .packed_no_contract });
        const op_swq = try case.output("swq", .uint8, &.{10 * 40}, .{ .layout = .packed_no_contract });

        var zeros_rd: [8]f32 = @splat(0.0);
        const op_rdx = try case.input("rdx", .float32, &.{2 * 512}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = rdx } });
        const op_rdw = try case.input("rdw", .float32, &.{512}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = rdw } });
        const op_rdo = try case.inout("rdo", .float32, &.{8}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &zeros_rd } });

        const op_gw = try case.input("gw", .uint16, &.{@intCast(gw.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &gw } });
        const op_gx = try case.input("gx", .float32, &.{@intCast(gx.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gx } });
        const op_gy = try case.output("gy", .float32, &.{2 * 16}, .{ .layout = .packed_no_contract });

        var gwf: [16 * 64]f32 = undefined;
        var gxf: [11 * 72]f32 = undefined;
        var gyf_init: [11 * 20]f32 = @splat(-7.25);
        for (&gwf) |*v| v.* = rng.nextUnitF32();
        for (&gxf) |*v| v.* = rng.nextUnitF32();
        const pgvf: ref.GemvBf16Params = .{ .B = 11, .M = 16, .K = 64, .x_stride_elems = 72, .y_stride_elems = 20 };
        const op_gwf = try case.input("gwf", .float32, &.{@intCast(gwf.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gwf } });
        const op_gxf = try case.input("gxf", .float32, &.{@intCast(gxf.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gxf } });
        const op_gyf = try case.inout("gyf", .float32, &.{11 * 20}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gyf_init } });

        // B == 1 fast path + tail coverage (K = 295 = 2*128 main loop + 39 non-multiple-of-32 tail)
        var gw_b1: [16 * 295]u16 = undefined;
        var gwf_b1: [16 * 295]f32 = undefined;
        var gx_b1: [295]f32 = undefined;
        for (&gw_b1) |*v| v.* = @as(u16, @truncate(@as(u32, @bitCast(rng.nextUnitF32())) >> 16));
        for (&gwf_b1) |*v| v.* = rng.nextUnitF32();
        for (&gx_b1) |*v| v.* = rng.nextUnitF32();
        const pgv_b1: ref.GemvBf16Params = .{ .B = 1, .M = 16, .K = 295, .x_stride_elems = 295, .y_stride_elems = 16 };
        const op_gw_b1 = try case.input("gw_b1", .uint16, &.{@intCast(gw_b1.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &gw_b1 } });
        const op_gwf_b1 = try case.input("gwf_b1", .float32, &.{@intCast(gwf_b1.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gwf_b1 } });
        const op_gx_b1 = try case.input("gx_b1", .float32, &.{@intCast(gx_b1.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gx_b1 } });
        const op_gy_b1 = try case.output("gy_b1", .float32, &.{16}, .{ .layout = .packed_no_contract });
        const op_gyf_b1 = try case.output("gyf_b1", .float32, &.{16}, .{ .layout = .packed_no_contract });

        const op_rnx = try case.input("rnx", .float32, &.{2 * 512}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = rn_x } });
        const op_rnw = try case.input("rnw", .float32, &.{512}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = rn_w } });
        const op_rno1 = try case.output("rno1", .float32, &.{2 * 512}, .{ .layout = .packed_no_contract });
        const op_rno0 = try case.output("rno0", .float32, &.{2 * 512}, .{ .layout = .packed_no_contract });
        const op_rnq = try case.output("rnq", .uint8, &.{2 * 16 * 40}, .{ .layout = .packed_no_contract });

        const zeros_ring = try allocator.alloc(f32, 2048 * 2 * 128);
        defer allocator.free(zeros_ring);
        @memset(zeros_ring, 0.0);
        const op_df0q = try case.inout("df0q", .float32, &.{@intCast(df0_q.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = df0_q } });
        const op_df0k = try case.inout("df0k", .float32, &.{@intCast(df0_k.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = df0_k } });
        const op_df1q = try case.input("df1q", .float32, &.{@intCast(df1_q.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = df1_q } });
        const op_df1k = try case.input("df1k", .float32, &.{@intCast(df1_k.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = df1_k } });
        const op_df1v = try case.input("df1v", .float32, &.{@intCast(df1_v.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = df1_v } });
        const op_dfkr = try case.inout("dfkr", .float32, &.{2048 * 2 * 128}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = zeros_ring } });
        const op_dfvr = try case.inout("dfvr", .float32, &.{2048 * 2 * 128}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = zeros_ring } });

        var cp_src: [3 * 352]f32 = @splat(9999.0);
        var cp_dst_init: [3 * 640]f32 = @splat(-77.5);
        for (0..3) |r| {
            for (0..300) |c| cp_src[r * 352 + c] = rng.nextUnitF32();
        }
        const pcp: ref.CopyStridedParams = .{ .B = 3, .cols = 300, .src_stride = 352, .dst_stride = 640 };
        const op_cpsrc = try case.input("cpsrc", .float32, &.{3 * 352}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &cp_src } });
        const op_cpdst = try case.inout("cpdst", .float32, &.{3 * 640}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &cp_dst_init } });

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();

        try enc.bindPipeline(tt, pso_conv4);
        try enc.setTensor(op_qout1.tensor, 0);
        try enc.setTensorReadOnly(op_qin.tensor, 1);
        try enc.setTensorReadOnly(op_stin.tensor, 2);
        try enc.setTensorReadOnly(op_cw.tensor, 3);
        try enc.setTensor(op_stout1.tensor, 4);
        try enc.setValue(ref.Conv4SiluParams, &pc1, 5);
        try enc.launchThreadgroups(tt, .{ (C + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_conv4);
        try enc.setTensor(op_qout0.tensor, 0);
        try enc.setTensorReadOnly(op_qin.tensor, 1);
        try enc.setTensorReadOnly(op_stin.tensor, 2);
        try enc.setTensorReadOnly(op_cw.tensor, 3);
        try enc.setTensor(op_stout0.tensor, 4);
        try enc.setValue(ref.Conv4SiluParams, &pc0, 5);
        try enc.launchThreadgroups(tt, .{ (C + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_ple_gate);
        try enc.setTensor(op_pgo.tensor, 0);
        try enc.setTensorReadOnly(op_pgk.tensor, 1);
        try enc.setTensorReadOnly(op_pgq.tensor, 2);
        try enc.setTensorReadOnly(op_pgv.tensor, 3);
        try enc.setValue(ref.PleGateParams, &ppg, 4);
        try enc.launchThreadgroups(tt, .{ 4, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_qk_rope);
        try enc.setTensor(op_qo.tensor, 0);
        try enc.setTensor(op_go.tensor, 1);
        try enc.setTensorReadOnly(op_qf.tensor, 2);
        try enc.setTensorReadOnly(op_ki.tensor, 3);
        try enc.setTensorReadOnly(op_vi.tensor, 4);
        try enc.setTensor(op_kc.tensor, 5);
        try enc.setTensor(op_vc.tensor, 6);
        try enc.setTensorReadOnly(op_n256.tensor, 7);
        try enc.setTensorReadOnly(op_n256.tensor, 8);
        try enc.setValue(ref.QsaQkRopeParams, &pqr, 9);
        try enc.launchThreadgroups(tt, .{ 2 * 18, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_iprep);
        try enc.setTensorReadOnly(op_iqk.tensor, 0);
        try enc.setTensor(op_iqo.tensor, 1);
        try enc.setTensor(op_ikc.tensor, 2);
        try enc.setTensorReadOnly(op_n256.tensor, 3);
        try enc.setValue(ref.QsaIprepParams, &pip, 4);
        try enc.launchThreadgroups(tt, .{ 12 * 5, 1, 1 }, .{ 128, 1, 1 });
        enc.memoryBarrierBuffers();

        try enc.bindPipeline(tt, pso_pool);
        try enc.setTensor(op_ip16.tensor, 0);
        try enc.setTensorReadOnly(op_ikc.tensor, 1);
        try enc.setTensorReadOnly(op_n256.tensor, 2);
        try enc.setValue(ref.QsaPoolF16Params, &ppl, 3);
        try enc.launchThreadgroups(tt, .{ 2, 1, 1 }, .{ 128, 1, 1 });

        try enc.bindPipeline(tt, pso_router);
        try enc.setTensor(op_rids.tensor, 0);
        try enc.setTensor(op_rw.tensor, 1);
        try enc.setTensorReadOnly(op_rlog.tensor, 2);
        try enc.setValue(ref.MoeRouterParams, &prt, 3);
        try enc.launchThreadgroups(tt, .{ 2, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_swiglu);
        try enc.setTensor(op_swf.tensor, 0);
        try enc.setTensorReadOnly(op_swg.tensor, 1);
        try enc.setTensorReadOnly(op_swu.tensor, 2);
        try enc.setTensor(op_swq.tensor, 3);
        try enc.setValue(ref.SwigluQ8Params, &psw0, 4);
        try enc.launchThreadgroups(tt, .{ (300 + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_swiglu);
        try enc.setTensor(op_swf.tensor, 0);
        try enc.setTensorReadOnly(op_swg.tensor, 1);
        try enc.setTensorReadOnly(op_swu.tensor, 2);
        try enc.setTensor(op_swq.tensor, 3);
        try enc.setValue(ref.SwigluQ8Params, &psw1, 4);
        try enc.launchThreadgroups(tt, .{ (300 + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_rowdot);
        try enc.setTensor(op_rdo.tensor, 0);
        try enc.setTensorReadOnly(op_rdx.tensor, 1);
        try enc.setTensorReadOnly(op_rdw.tensor, 2);
        try enc.setValue(ref.RowDotParams, &prd, 3);
        try enc.launchThreadgroups(tt, .{ 2, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_gemv_bf16);
        try enc.setTensor(op_gy.tensor, 0);
        try enc.setTensorReadOnly(op_gw.tensor, 1);
        try enc.setTensorReadOnly(op_gx.tensor, 2);
        try enc.setValue(ref.GemvBf16Params, &pgv, 3);
        try enc.launchThreadgroups(tt, .{ 16, 1, 1 }, .{ 32, 1, 1 });

        try enc.bindPipeline(tt, pso_gemv_f32);
        try enc.setTensor(op_gyf.tensor, 0);
        try enc.setTensorReadOnly(op_gwf.tensor, 1);
        try enc.setTensorReadOnly(op_gxf.tensor, 2);
        try enc.setValue(ref.GemvBf16Params, &pgvf, 3);
        try enc.launchThreadgroups(tt, .{ 16, 1, 1 }, .{ 32, 1, 1 });

        try enc.bindPipeline(tt, pso_gemv_bf16);
        try enc.setTensor(op_gy_b1.tensor, 0);
        try enc.setTensorReadOnly(op_gw_b1.tensor, 1);
        try enc.setTensorReadOnly(op_gx_b1.tensor, 2);
        try enc.setValue(ref.GemvBf16Params, &pgv_b1, 3);
        try enc.launchThreadgroups(tt, .{ 16, 1, 1 }, .{ 32, 1, 1 });

        try enc.bindPipeline(tt, pso_gemv_f32);
        try enc.setTensor(op_gyf_b1.tensor, 0);
        try enc.setTensorReadOnly(op_gwf_b1.tensor, 1);
        try enc.setTensorReadOnly(op_gx_b1.tensor, 2);
        try enc.setValue(ref.GemvBf16Params, &pgv_b1, 3);
        try enc.launchThreadgroups(tt, .{ 16, 1, 1 }, .{ 32, 1, 1 });

        try enc.bindPipeline(tt, pso_rmsnorm);
        try enc.setTensor(op_rno1.tensor, 0);
        try enc.setTensorReadOnly(op_rnx.tensor, 1);
        try enc.setTensorReadOnly(op_rnw.tensor, 2);
        try enc.setTensor(op_rnq.tensor, 3);
        try enc.setValue(ref.RmsNormQ8Params, &prn1, 4);
        try enc.launchThreadgroups(tt, .{ 2, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_rmsnorm);
        try enc.setTensor(op_rno0.tensor, 0);
        try enc.setTensorReadOnly(op_rnx.tensor, 1);
        try enc.setTensorReadOnly(op_rnw.tensor, 2);
        try enc.setTensor(op_rnq.tensor, 3);
        try enc.setValue(ref.RmsNormQ8Params, &prn0, 4);
        try enc.launchThreadgroups(tt, .{ 2, 1, 1 }, .{ 256, 1, 1 });

        // DFlash-2 mode=0 (in-place Q & K, 18 heads/tok)
        try enc.bindPipeline(tt, pso_df_rope);
        try enc.setTensor(op_df0q.tensor, 0);
        try enc.setTensor(op_df0k.tensor, 1);
        try enc.setTensorReadOnly(op_df1v.tensor, 2);
        try enc.setTensor(op_dfkr.tensor, 3);
        try enc.setTensor(op_dfvr.tensor, 4);
        try enc.setTensorReadOnly(op_n256.tensor, 5);
        try enc.setTensorReadOnly(op_n256.tensor, 6);
        try enc.setValue(ref.DfQkNormRopeParams, &pdf0, 7);
        try enc.launchThreadgroups(tt, .{ 18, 1, 1 }, .{ 128, 1, 1 });

        // DFlash-2 mode=1 (absorb K/V into 2048 ring, 2 heads/tok)
        try enc.bindPipeline(tt, pso_df_rope);
        try enc.setTensorReadOnly(op_df1q.tensor, 0);
        try enc.setTensorReadOnly(op_df1k.tensor, 1);
        try enc.setTensorReadOnly(op_df1v.tensor, 2);
        try enc.setTensor(op_dfkr.tensor, 3);
        try enc.setTensor(op_dfvr.tensor, 4);
        try enc.setTensorReadOnly(op_n256.tensor, 5);
        try enc.setTensorReadOnly(op_n256.tensor, 6);
        try enc.setValue(ref.DfQkNormRopeParams, &pdf1, 7);
        try enc.launchThreadgroups(tt, .{ 2, 1, 1 }, .{ 128, 1, 1 });

        // 2D strided F32 copy (non-multiple-of-256 cols=300, padded src_stride 352 -> dst_stride 640)
        try enc.bindPipeline(tt, pso_copy_strided);
        try enc.setTensor(op_cpdst.tensor, 0);
        try enc.setTensorReadOnly(op_cpsrc.tensor, 1);
        try enc.setValue(ref.CopyStridedParams, &pcp, 2);
        try enc.launchThreadgroups(tt, .{ 3 * ((300 + 255) / 256), 1, 1 }, .{ 256, 1, 1 });

        enc.end();
        _ = try cb.commitAndWait();

        const exp_qout1 = try allocator.alloc(f32, 4 * C);
        defer allocator.free(exp_qout1);
        const exp_qout0 = try allocator.alloc(f32, 4 * C);
        defer allocator.free(exp_qout0);
        const exp_st1 = try allocator.alloc(f32, 4 * 3 * C);
        defer allocator.free(exp_st1);
        const exp_st0 = try allocator.alloc(f32, 3 * C);
        defer allocator.free(exp_st0);
        try ref.conv4SiluRef(exp_qout1, qin, st_in, cw, exp_st1, pc1);
        try ref.conv4SiluRef(exp_qout0, qin, st_in, cw, exp_st0, pc0);
        try op_qout1.expectEqual(f32, exp_qout1);
        try op_qout0.expectEqual(f32, exp_qout0);
        try op_stout1.expectEqual(f32, exp_st1);
        try op_stout0.expectEqual(f32, exp_st0);

        const exp_pg = try allocator.alloc(f32, 4 * 512);
        defer allocator.free(exp_pg);
        try ref.pleGateRef(exp_pg, pg_k, pg_q, pg_v, ppg);
        try op_pgo.expectEqual(f32, exp_pg);

        const exp_qo = try allocator.alloc(f32, 2 * 4096);
        defer allocator.free(exp_qo);
        const exp_go = try allocator.alloc(f32, 2 * 4096);
        defer allocator.free(exp_go);
        const exp_kc = try allocator.dupe(f32, zeros_kv);
        defer allocator.free(exp_kc);
        const exp_vc = try allocator.dupe(f32, zeros_kv);
        defer allocator.free(exp_vc);
        try ref.qsaQkRopeRef(exp_qo, exp_go, qf, ki, vi, exp_kc, exp_vc, &norm256, &norm256, pqr);
        try op_qo.expectEqual(f32, exp_qo);
        try op_go.expectEqual(f32, exp_go);
        try op_kc.expectEqual(f32, exp_kc);
        try op_vc.expectEqual(f32, exp_vc);

        const exp_iqo = try allocator.alloc(f32, 12 * 512);
        defer allocator.free(exp_iqo);
        const exp_ikc = try allocator.alloc(f32, 12 * 128);
        defer allocator.free(exp_ikc);
        var exp_ip16: [3 * 128]u16 = @splat(0);
        try ref.qsaIprepRef(iqk, exp_iqo, exp_ikc, &norm256, pip);
        try ref.qsaPoolF16Ref(&exp_ip16, exp_ikc, &norm256, ppl);
        try op_iqo.expectEqual(f32, exp_iqo);
        try op_ikc.expectEqual(f32, exp_ikc);
        try op_ip16.expectEqual(u16, &exp_ip16);

        var exp_rids: [2 * 8]u32 = undefined;
        var exp_rw: [2 * 8]f32 = undefined;
        try ref.moeRouterRef(&exp_rids, &exp_rw, &rlog, prt);
        try op_rids.expectEqual(u32, &exp_rids);
        try op_rw.expectEqual(f32, &exp_rw);

        var exp_sw: [300]f32 = undefined;
        var exp_swq: [10 * 40]u8 = undefined;
        try ref.swigluQ8Ref(&exp_sw, sw_g, sw_u, null, psw0);
        try ref.swigluQ8Ref(null, sw_g, sw_u, &exp_swq, psw1);
        try op_swf.expectEqual(f32, &exp_sw);
        try op_swq.expectEqual(u8, &exp_swq);

        var exp_rd: [8]f32 = @splat(0.0);
        try ref.rowDotRef(&exp_rd, rdx, rdw, prd);
        try op_rdo.expectEqual(f32, &exp_rd);

        var exp_gy: [2 * 16]f32 = undefined;
        try ref.gemvBf16Ref(&exp_gy, &gw, &gx, pgv);
        try op_gy.expectEqual(f32, &exp_gy);

        var exp_gyf: [11 * 20]f32 = @splat(-7.25);
        try ref.gemvF32Ref(&exp_gyf, &gwf, &gxf, pgvf);
        try op_gyf.expectEqual(f32, &exp_gyf);

        var exp_gy_b1: [16]f32 = undefined;
        try ref.gemvBf16Ref(&exp_gy_b1, &gw_b1, &gx_b1, pgv_b1);
        try op_gy_b1.expectEqual(f32, &exp_gy_b1);

        var exp_gyf_b1: [16]f32 = undefined;
        try ref.gemvF32Ref(&exp_gyf_b1, &gwf_b1, &gx_b1, pgv_b1);
        try op_gyf_b1.expectEqual(f32, &exp_gyf_b1);

        const exp_rn1 = try allocator.alloc(f32, 2 * 512);
        defer allocator.free(exp_rn1);
        const exp_rn0 = try allocator.alloc(f32, 2 * 512);
        defer allocator.free(exp_rn0);
        const exp_rnq = try allocator.alloc(u8, 2 * 16 * 40);
        defer allocator.free(exp_rnq);
        try ref.rmsNormQ8Ref(exp_rn1, rn_x, rn_w, exp_rnq, prn1);
        try ref.rmsNormQ8Ref(exp_rn0, rn_x, rn_w, null, prn0);
        try op_rno1.expectEqual(f32, exp_rn1);
        try op_rno0.expectEqual(f32, exp_rn0);
        try op_rnq.expectEqual(u8, exp_rnq);

        const exp_df0q = try allocator.dupe(f32, df0_q);
        defer allocator.free(exp_df0q);
        const exp_df0k = try allocator.dupe(f32, df0_k);
        defer allocator.free(exp_df0k);
        const exp_df_kr = try allocator.dupe(f32, zeros_ring);
        defer allocator.free(exp_df_kr);
        const exp_df_vr = try allocator.dupe(f32, zeros_ring);
        defer allocator.free(exp_df_vr);
        try ref.dfQkNormRopeRef(exp_df0q, exp_df0k, df1_v, exp_df_kr, exp_df_vr, &norm256, &norm256, pdf0);
        try ref.dfQkNormRopeRef(df1_q, df1_k, df1_v, exp_df_kr, exp_df_vr, &norm256, &norm256, pdf1);
        try op_df0q.expectEqual(f32, exp_df0q);
        try op_df0k.expectEqual(f32, exp_df0k);
        try op_dfkr.expectEqual(f32, exp_df_kr);
        try op_dfvr.expectEqual(f32, exp_df_vr);

        var exp_cpdst = cp_dst_init;
        try ref.copyStridedF32Ref(&exp_cpdst, &cp_src, pcp);
        try op_cpdst.expectEqual(f32, &exp_cpdst);
        try case.finish();
    }
}

test "gpu: rdna_qwen4_aux (#389) QSA llama.cpp RoPE parity at small and large positions" {
    const allocator = std.testing.allocator;
    const ref = @import("quickgroup_fusion").rdna_qwen4_aux_ref;
    const msl = ref.standalone_msl.RDNA_QWEN4_AUX_MSL;

    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const pso_qk_rope = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_qsa_qk_rope_f32", .msl_source = msl, .math_mode = .precise });
    const pso_iprep = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_qsa_iprep_f32", .msl_source = msl, .math_mode = .precise });
    const pso_pool = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_qsa_pool_f16", .msl_source = msl, .math_mode = .precise });

    const norm256: [256]f32 = @splat(1.0);
    const max_pos: u32 = 16384;

    const qf = try allocator.alloc(f32, 8192);
    defer allocator.free(qf);
    @memset(qf, 0.0);
    const ki = try allocator.alloc(f32, 512);
    defer allocator.free(ki);
    const vi = try allocator.alloc(f32, 512);
    defer allocator.free(vi);
    @memset(vi, 0.0);
    for (0..16) |h| {
        for (0..32) |i| {
            qf[h * 512 + i] = 1.25;
            qf[h * 512 + 32 + i] = -0.75;
        }
        for (64..256) |i| qf[h * 512 + i] = 0.5;
    }
    for (0..2) |h| {
        for (0..32) |i| {
            ki[h * 256 + i] = 1.25;
            ki[h * 256 + 32 + i] = -0.75;
        }
        for (64..256) |i| ki[h * 256 + i] = 0.5;
    }

    const iqk = try allocator.alloc(f32, 4 * 640);
    defer allocator.free(iqk);
    for (0..4) |t| {
        for (0..5) |h| {
            for (0..32) |i| {
                iqk[(t * 5 + h) * 128 + i] = 1.25;
                iqk[(t * 5 + h) * 128 + 32 + i] = -0.75;
            }
            for (64..128) |i| iqk[(t * 5 + h) * 128 + i] = 0.5;
        }
    }

    const zeros_kv = try allocator.alloc(f32, (max_pos + 1) * 512);
    defer allocator.free(zeros_kv);
    @memset(zeros_kv, 0.0);
    const zeros_ik = try allocator.alloc(f32, (max_pos + 4) * 128);
    defer allocator.free(zeros_ik);
    @memset(zeros_ik, 0.0);
    const zeros_ip = try allocator.alloc(u16, (max_pos / 4 + 1) * 128);
    defer allocator.free(zeros_ip);
    @memset(zeros_ip, 0);

    var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0389 });
    defer case.deinit();
    const op_qf = try case.input("qf", .float32, &.{8192}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = qf } });
    const op_ki = try case.input("ki", .float32, &.{512}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = ki } });
    const op_vi = try case.input("vi", .float32, &.{512}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = vi } });
    const op_n256 = try case.input("n256", .float32, &.{256}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &norm256 } });
    const op_qo = try case.output("qo", .float32, &.{4096}, .{ .layout = .packed_no_contract });
    const op_go = try case.output("go", .float32, &.{4096}, .{ .layout = .packed_no_contract });
    const op_kc = try case.inout("kc", .float32, &.{@intCast(zeros_kv.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = zeros_kv } });
    const op_vc = try case.inout("vc", .float32, &.{@intCast(zeros_kv.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = zeros_kv } });

    const op_iqk = try case.input("iqk", .float32, &.{4 * 640}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = iqk } });
    const op_iqo = try case.output("iqo", .float32, &.{4 * 512}, .{ .layout = .packed_no_contract });
    const op_ikc = try case.inout("ikc", .float32, &.{@intCast(zeros_ik.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = zeros_ik } });
    const op_ip16 = try case.inout("ip16", .uint16, &.{@intCast(zeros_ip.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = zeros_ip } });

    const pqr: ref.QsaQkRopeParams = .{ .B = 1, .pos0 = max_pos, .rope_theta = ref.QSA_ROPE_THETA, .eps = 1.0e-6 };
    const pip: ref.QsaIprepParams = .{ .B = 4, .pos0 = max_pos, .rope_theta = ref.QSA_ROPE_THETA, .eps = 1.0e-6 };
    const ppl: ref.QsaPoolF16Params = .{ .first_block = max_pos / 4, .n_blocks = 1, .rope_theta = ref.QSA_ROPE_THETA, .eps = 1.0e-6 };

    const tt = qs.op_contract.mintTestTicket();
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();

    try enc.bindPipeline(tt, pso_qk_rope);
    try enc.setTensor(op_qo.tensor, 0);
    try enc.setTensor(op_go.tensor, 1);
    try enc.setTensorReadOnly(op_qf.tensor, 2);
    try enc.setTensorReadOnly(op_ki.tensor, 3);
    try enc.setTensorReadOnly(op_vi.tensor, 4);
    try enc.setTensor(op_kc.tensor, 5);
    try enc.setTensor(op_vc.tensor, 6);
    try enc.setTensorReadOnly(op_n256.tensor, 7);
    try enc.setTensorReadOnly(op_n256.tensor, 8);
    try enc.setValue(ref.QsaQkRopeParams, &pqr, 9);
    try enc.launchThreadgroups(tt, .{ 18, 1, 1 }, .{ 256, 1, 1 });

    try enc.bindPipeline(tt, pso_iprep);
    try enc.setTensorReadOnly(op_iqk.tensor, 0);
    try enc.setTensor(op_iqo.tensor, 1);
    try enc.setTensor(op_ikc.tensor, 2);
    try enc.setTensorReadOnly(op_n256.tensor, 3);
    try enc.setValue(ref.QsaIprepParams, &pip, 4);
    try enc.launchThreadgroups(tt, .{ 4 * 5, 1, 1 }, .{ 128, 1, 1 });
    enc.memoryBarrierBuffers();

    try enc.bindPipeline(tt, pso_pool);
    try enc.setTensor(op_ip16.tensor, 0);
    try enc.setTensorReadOnly(op_ikc.tensor, 1);
    try enc.setTensorReadOnly(op_n256.tensor, 2);
    try enc.setValue(ref.QsaPoolF16Params, &ppl, 3);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 128, 1, 1 });

    enc.end();
    _ = try cb.commitAndWait();

    const exp_qo = try allocator.alloc(f32, 4096);
    defer allocator.free(exp_qo);
    const exp_go = try allocator.alloc(f32, 4096);
    defer allocator.free(exp_go);
    const exp_kc = try allocator.dupe(f32, zeros_kv);
    defer allocator.free(exp_kc);
    const exp_vc = try allocator.dupe(f32, zeros_kv);
    defer allocator.free(exp_vc);
    try ref.qsaQkRopeRef(exp_qo, exp_go, qf, ki, vi, exp_kc, exp_vc, &norm256, &norm256, pqr);
    try op_qo.expectEqual(f32, exp_qo);
    try op_go.expectEqual(f32, exp_go);
    try op_kc.expectEqual(f32, exp_kc);
    try op_vc.expectEqual(f32, exp_vc);

    const exp_iqo = try allocator.alloc(f32, 4 * 512);
    defer allocator.free(exp_iqo);
    const exp_ikc = try allocator.dupe(f32, zeros_ik);
    defer allocator.free(exp_ikc);
    const exp_ip16 = try allocator.dupe(u16, zeros_ip);
    defer allocator.free(exp_ip16);
    try ref.qsaIprepRef(iqk, exp_iqo, exp_ikc, &norm256, pip);
    try ref.qsaPoolF16Ref(exp_ip16, exp_ikc, &norm256, ppl);
    try op_iqo.expectEqual(f32, exp_iqo);
    try op_ikc.expectEqual(f32, exp_ikc);
    try op_ip16.expectEqual(u16, exp_ip16);

    try case.finish();
}

test "gpu: rdna_qwen4_aux (#389) DFlash2 MLX RoPE parity at small and large positions" {
    const allocator = std.testing.allocator;
    const ref = @import("quickgroup_fusion").rdna_qwen4_aux_ref;
    const msl = ref.standalone_msl.RDNA_QWEN4_AUX_MSL;

    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const pso_df_rope = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_fusion_df_qk_norm_rope_f32",
        .msl_source = msl,
        .math_mode = .precise,
    });

    // Live MLX 0.33.0 reference kernels (`rmsbfloat16` -> `rope_bfloat16`) on the same GPU
    // so parity is anchored against stock MLX, never against our own CPU reference alone.
    var rope_fc: qs.FnConstants = .none;
    try rope_fc.putBool(1, true); // forward
    try rope_fc.putBool(2, false); // traditional
    try rope_fc.putBool(3, false); // hs_transpose
    const pso_mlx_rms = try catalog.precompiled_catalog.compileUnitFc(
        &ctx.pipelines,
        ctx.dev,
        .msl,
        catalog.metal_units.get(.kg_ops_rms_norm_mlx).source,
        "rmsbfloat16",
        .mlx_stock,
        &.none,
    );
    const pso_mlx_rope = try catalog.precompiled_catalog.compileUnitFc(
        &ctx.pipelines,
        ctx.dev,
        .msl,
        catalog.metal_units.get(.kg_ops_rope_mlx).source,
        "rope_bfloat16",
        .mlx_stock,
        &rope_fc,
    );

    const B: u32 = 8;
    const D: u32 = 128;
    const HQ: u32 = 16;
    const HKV: u32 = 2;
    const eps: f32 = 1.0e-6;
    const log2_theta: f32 = @log2(ref.QSA_ROPE_THETA);

    var rng = test_operands.Rng.init(0xdf20_0389_5153);

    var q_norm_bf: [D]u16 = undefined;
    var k_norm_bf: [D]u16 = undefined;
    var q_norm_f32: [D]f32 = undefined;
    var k_norm_f32: [D]f32 = undefined;
    for (0..D) |i| {
        q_norm_bf[i] = ref.auxF32ToBf16Rne(0.25 + 1.75 * @abs(rng.nextUnitF32()));
        k_norm_bf[i] = ref.auxF32ToBf16Rne(0.25 + 1.75 * @abs(rng.nextUnitF32()));
        q_norm_f32[i] = ref.auxBf16ToF32(q_norm_bf[i]);
        k_norm_f32[i] = ref.auxBf16ToF32(k_norm_bf[i]);
    }

    const q_in_f32 = try allocator.alloc(f32, B * HQ * D);
    defer allocator.free(q_in_f32);
    const k_in_f32 = try allocator.alloc(f32, B * HKV * D);
    defer allocator.free(k_in_f32);
    const v_in_f32 = try allocator.alloc(f32, B * HKV * D);
    defer allocator.free(v_in_f32);
    // MLX expects [heads, B, D] BF16 layout for `rmsbfloat16` + `rope_bfloat16`.
    const q_mlx_in = try allocator.alloc(u16, HQ * B * D);
    defer allocator.free(q_mlx_in);
    const k_mlx_in = try allocator.alloc(u16, HKV * B * D);
    defer allocator.free(k_mlx_in);

    for (0..B) |t| {
        for (0..HQ) |h| {
            for (0..D) |i| {
                const bf = ref.auxF32ToBf16Rne(4.0 * rng.nextUnitF32());
                q_in_f32[(t * HQ + h) * D + i] = ref.auxBf16ToF32(bf);
                q_mlx_in[(h * B + t) * D + i] = bf;
            }
        }
        for (0..HKV) |h| {
            for (0..D) |i| {
                const bf = ref.auxF32ToBf16Rne(4.0 * rng.nextUnitF32());
                k_in_f32[(t * HKV + h) * D + i] = ref.auxBf16ToF32(bf);
                k_mlx_in[(h * B + t) * D + i] = bf;
                v_in_f32[(t * HKV + h) * D + i] = rng.nextUnitF32();
            }
        }
    }

    const zeros_ring = try allocator.alloc(f32, 2048 * HKV * D);
    defer allocator.free(zeros_ring);
    @memset(zeros_ring, 0.0);

    const tt = qs.op_contract.mintTestTicket();
    for ([_]u32{ 0, 17, 1023, 17_720, 131_072, 262_000, 1_048_576 }) |pos0| {
        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0xdf20_0389 +% pos0 });
        defer case.deinit();
        const op_q0 = try case.inout("q0", .float32, &.{B * HQ * D}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = q_in_f32 } });
        const op_k0 = try case.inout("k0", .float32, &.{B * HKV * D}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = k_in_f32 } });
        const op_q1 = try case.input("q1", .float32, &.{B * HQ * D}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = q_in_f32 } });
        const op_k1 = try case.input("k1", .float32, &.{B * HKV * D}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = k_in_f32 } });
        const op_v = try case.input("v", .float32, &.{B * HKV * D}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = v_in_f32 } });
        const op_kr = try case.inout("kr", .float32, &.{@intCast(zeros_ring.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = zeros_ring } });
        const op_vr = try case.inout("vr", .float32, &.{@intCast(zeros_ring.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = zeros_ring } });
        const op_qn = try case.input("qn", .float32, &.{D}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &q_norm_f32 } });
        const op_kn = try case.input("kn", .float32, &.{D}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &k_norm_f32 } });

        const op_mq_in = try case.input("mq_in", .bfloat16, &.{ HQ, B, D }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = q_mlx_in } });
        const op_mk_in = try case.input("mk_in", .bfloat16, &.{ HKV, B, D }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = k_mlx_in } });
        const op_mq_w = try case.input("mq_w", .bfloat16, &.{D}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &q_norm_bf } });
        const op_mk_w = try case.input("mk_w", .bfloat16, &.{D}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &k_norm_bf } });
        const op_mq_norm = try case.scratch("mq_norm", .bfloat16, &.{ HQ, B, D }, .{ .layout = .packed_no_contract });
        const op_mk_norm = try case.scratch("mk_norm", .bfloat16, &.{ HKV, B, D }, .{ .layout = .packed_no_contract });
        const op_mq_out = try case.output("mq_out", .bfloat16, &.{ HQ, B, D }, .{ .layout = .packed_no_contract });
        const op_mk_out = try case.output("mk_out", .bfloat16, &.{ HKV, B, D }, .{ .layout = .packed_no_contract });

        const pm0: ref.DfQkNormRopeParams = .{ .B = B, .pos0 = pos0, .mode = 0, .rope_theta = ref.QSA_ROPE_THETA, .eps = eps };
        const pm1: ref.DfQkNormRopeParams = .{ .B = B, .pos0 = pos0, .mode = 1, .rope_theta = ref.QSA_ROPE_THETA, .eps = eps };
        const offset: i32 = @intCast(pos0);
        const strides = [3]i64{ @as(i64, B) * D, D, 1 };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();

        // 1. Our kernel: mode=0 (draft Q/K) and mode=1 (context K/V -> ring)
        try enc.bindPipeline(tt, pso_df_rope);
        try enc.setTensor(op_q0.tensor, 0);
        try enc.setTensor(op_k0.tensor, 1);
        try enc.setTensorReadOnly(op_v.tensor, 2);
        try enc.setTensor(op_kr.tensor, 3);
        try enc.setTensor(op_vr.tensor, 4);
        try enc.setTensorReadOnly(op_qn.tensor, 5);
        try enc.setTensorReadOnly(op_kn.tensor, 6);
        try enc.setValue(ref.DfQkNormRopeParams, &pm0, 7);
        try enc.launchThreadgroups(tt, .{ B * (HQ + HKV), 1, 1 }, .{ D, 1, 1 });
        enc.memoryBarrierBuffers();

        try enc.setTensorReadOnly(op_q1.tensor, 0);
        try enc.setTensorReadOnly(op_k1.tensor, 1);
        try enc.setTensorReadOnly(op_v.tensor, 2);
        try enc.setTensor(op_kr.tensor, 3);
        try enc.setTensor(op_vr.tensor, 4);
        try enc.setTensorReadOnly(op_qn.tensor, 5);
        try enc.setTensorReadOnly(op_kn.tensor, 6);
        try enc.setValue(ref.DfQkNormRopeParams, &pm1, 7);
        try enc.launchThreadgroups(tt, .{ B * HKV, 1, 1 }, .{ D, 1, 1 });

        // 2. Stock MLX 0.33.0: rmsbfloat16 -> rope_bfloat16 for both Q (16 heads) and K (2 heads)
        try enc.bindPipeline(tt, pso_mlx_rms);
        try enc.setTensorReadOnly(op_mq_in.tensor, 0);
        try enc.setTensorReadOnly(op_mq_w.tensor, 1);
        try enc.setTensor(op_mq_norm.tensor, 2);
        try enc.setValue(f32, &eps, 3);
        try enc.setValue(u32, &D, 4);
        try enc.setValue(u32, &@as(u32, 1), 5);
        try enc.launchThreadgroups(tt, .{ HQ * B, 1, 1 }, .{ 32, 1, 1 });

        try enc.setTensorReadOnly(op_mk_in.tensor, 0);
        try enc.setTensorReadOnly(op_mk_w.tensor, 1);
        try enc.setTensor(op_mk_norm.tensor, 2);
        try enc.setValue(f32, &eps, 3);
        try enc.setValue(u32, &D, 4);
        try enc.setValue(u32, &@as(u32, 1), 5);
        try enc.launchThreadgroups(tt, .{ HKV * B, 1, 1 }, .{ 32, 1, 1 });
        enc.memoryBarrierBuffers();

        try enc.bindSpecializedPipeline(tt, pso_mlx_rope, &rope_fc);
        try enc.setTensorReadOnly(op_mq_norm.tensor, 0);
        try enc.setTensor(op_mq_out.tensor, 1);
        try enc.setValue(i32, &offset, 2);
        try enc.setValue(f32, &@as(f32, 1.0), 3);
        try enc.setValue([3]i64, &strides, 4);
        try enc.setValue([3]i64, &strides, 5);
        try enc.setValue(i64, &@as(i64, 0), 6);
        try enc.setValue(i32, &@as(i32, @intCast(HQ)), 7);
        try enc.setValue(f32, &log2_theta, 10);
        try enc.launchThreads(tt, .{ D / 2, B, (HQ + 3) / 4 }, .{ 32, 8, 1 });

        try enc.setTensorReadOnly(op_mk_norm.tensor, 0);
        try enc.setTensor(op_mk_out.tensor, 1);
        try enc.setValue(i32, &offset, 2);
        try enc.setValue(f32, &@as(f32, 1.0), 3);
        try enc.setValue([3]i64, &strides, 4);
        try enc.setValue([3]i64, &strides, 5);
        try enc.setValue(i64, &@as(i64, 0), 6);
        try enc.setValue(i32, &@as(i32, @intCast(HKV)), 7);
        try enc.setValue(f32, &log2_theta, 10);
        try enc.launchThreads(tt, .{ D / 2, B, (HKV + 3) / 4 }, .{ 32, 8, 1 });

        enc.end();
        _ = try cb.commitAndWait();

        // Check 1: 0-ULP bit-exact parity vs CPU reference
        const exp_q0 = try allocator.dupe(f32, q_in_f32);
        defer allocator.free(exp_q0);
        const exp_k0 = try allocator.dupe(f32, k_in_f32);
        defer allocator.free(exp_k0);
        const exp_kr = try allocator.dupe(f32, zeros_ring);
        defer allocator.free(exp_kr);
        const exp_vr = try allocator.dupe(f32, zeros_ring);
        defer allocator.free(exp_vr);
        try ref.dfQkNormRopeRef(exp_q0, exp_k0, v_in_f32, exp_kr, exp_vr, &q_norm_f32, &k_norm_f32, pm0);
        try ref.dfQkNormRopeRef(q_in_f32, k_in_f32, v_in_f32, exp_kr, exp_vr, &q_norm_f32, &k_norm_f32, pm1);
        try op_q0.expectEqual(f32, exp_q0);
        try op_k0.expectEqual(f32, exp_k0);
        try op_kr.expectEqual(f32, exp_kr);
        try op_vr.expectEqual(f32, exp_vr);

        // Check 2: Direct GPU bit-exact parity vs Stock MLX 0.33.0 (`rmsbfloat16` + `rope_bfloat16`)
        const exp_mq_bf = try allocator.alloc(u16, HQ * B * D);
        defer allocator.free(exp_mq_bf);
        const exp_mk_bf = try allocator.alloc(u16, HKV * B * D);
        defer allocator.free(exp_mk_bf);
        const got_q0 = op_q0.tensor.hostSlice(f32).?;
        const got_k0 = op_k0.tensor.hostSlice(f32).?;
        const got_kr = op_kr.tensor.hostSlice(f32).?;
        for (0..B) |t| {
            for (0..HQ) |h| {
                for (0..D) |i| {
                    const bits: u32 = @bitCast(got_q0[(t * HQ + h) * D + i]);
                    try std.testing.expectEqual(@as(u16, 0), @as(u16, @truncate(bits)));
                    exp_mq_bf[(h * B + t) * D + i] = @intCast(bits >> 16);
                }
            }
            const slot: usize = (@as(usize, pos0) + t) & 2047;
            for (0..HKV) |h| {
                for (0..D) |i| {
                    const k0_bits: u32 = @bitCast(got_k0[(t * HKV + h) * D + i]);
                    const kr_bits: u32 = @bitCast(got_kr[(slot * HKV + h) * D + i]);
                    try std.testing.expectEqual(k0_bits, kr_bits);
                    try std.testing.expectEqual(@as(u16, 0), @as(u16, @truncate(k0_bits)));
                    exp_mk_bf[(h * B + t) * D + i] = @intCast(k0_bits >> 16);
                }
            }
        }
        try op_mq_out.expectEqual(u16, exp_mq_bf);
        try op_mk_out.expectEqual(u16, exp_mk_bf);
        try case.finish();
    }
}
