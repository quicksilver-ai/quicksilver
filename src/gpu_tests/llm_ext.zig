//! ext.llm and quickllm.llm.Step parity against llm_ref (L1.3, L1.4).
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const quickllm = @import("quickllm");
const test_operands = @import("qs_test_support").test_operands;
const common = @import("qs_test_support").gpu_common;

test "gpu: ext.llm fused primitives (rmsNormResidual, swiglu, ropePagedKv + pagedGqa, moeRouteTopK, greedyArgmax, gdnStep, DoubleBufferedScheduler)" {
    const ext = qs.ext;
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var sched = try ext.DoubleBufferedScheduler(quickllm.llm.Step).initWithContext(&ctx, 16 * 1024 * 1024);
    defer sched.deinit();

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_2101 });
    defer case.deinit();

    const ticket = try sched.beginRound();
    const LS = test_operands.LayoutSpec;

    // 1. rmsNormResidual (M=4, H=256): seeded non-uniform x, res, nw.
    const d_rm = try case.dims(.{ .M = 4, .H = 256 });
    const x = try case.input("rm_x", .bfloat16, &.{ d_rm.M, d_rm.H }, .{ .layout = LS.fromContract(ext.llm.rms_norm_residual_contract, .x, .metal) });
    const res = try case.input("rm_res", .bfloat16, &.{ d_rm.M, d_rm.H }, .{ .layout = LS.fromContract(ext.llm.rms_norm_residual_contract, .residual, .metal) });
    const nw = try case.input("rm_nw", .bfloat16, &.{d_rm.H}, .{ .layout = LS.fromContract(ext.llm.rms_norm_residual_contract, .weight, .metal) });
    const x_out = try case.output("rm_xout", .bfloat16, &.{ d_rm.M, d_rm.H }, .{ .layout = LS.fromContract(ext.llm.rms_norm_residual_contract, .x_out, .metal) });
    const normed = try case.output("rm_normed", .bfloat16, &.{ d_rm.M, d_rm.H }, .{ .layout = LS.fromContract(ext.llm.rms_norm_residual_contract, .normed, .metal) });

    // 2. fusedSwiglu (M=4, 2*I=128 -> I=64): seeded non-uniform rows.
    const d_sw = try case.dims(.{ .M = 4, .I2 = 128, .I = 64 });
    const gu = try case.input("sw_gu", .bfloat16, &.{ d_sw.M, d_sw.I2 }, .{ .layout = LS.fromContract(ext.llm.fused_gate_up_contract, .gate_up, .metal) });
    const act = try case.output("sw_act", .bfloat16, &.{ d_sw.M, d_sw.I }, .{ .layout = LS.fromContract(ext.llm.fused_gate_up_contract, .out, .metal) });

    // 3. moeRouteTopK (M=3, E=16, K=4): seeded non-uniform rows (distinct top-k per row).
    const d_moe = try case.dims(.{ .M = 3, .E = 16, .K = 4 });
    const moe_logits = try case.input("moe_logits", .bfloat16, &.{ d_moe.M, d_moe.E }, .{ .layout = LS.fromContract(ext.llm.moe_route_topk_contract, .logits, .metal_f32) });
    const moe_ids = try case.output("moe_ids", .int32, &.{ d_moe.M, d_moe.K }, .{ .layout = LS.fromContract(ext.llm.moe_route_topk_contract, .out_ids, .metal_f32) });
    const moe_w = try case.output("moe_w", .float32, &.{ d_moe.M, d_moe.K }, .{ .layout = LS.fromContract(ext.llm.moe_route_topk_contract, .out_weights, .metal_f32) });

    // 4. greedyArgmax (B=3, V=1024): seeded non-uniform logits + explicit tie at row 0 (100 vs 500 -> must pick 100).
    const d_arg = try case.dims(.{ .B = 3, .V = 1024 });
    var lm_seed_rng = test_operands.Rng.init(0x5d9a_2104);
    const lm_host = try std.testing.allocator.alloc(u16, @intCast(d_arg.B * d_arg.V));
    defer std.testing.allocator.free(lm_host);
    for (lm_host) |*v| v.* = qs.f32ToBf16(lm_seed_rng.nextUnitF32() * 2.0);
    lm_host[100] = qs.f32ToBf16(6.5);
    lm_host[500] = qs.f32ToBf16(6.5);
    lm_host[1024 + 777] = qs.f32ToBf16(8.0);
    lm_host[2048 + 313] = qs.f32ToBf16(9.25);
    const lm_logits = try case.input("lm_logits", .bfloat16, &.{ d_arg.B, d_arg.V }, .{
        .layout = LS.fromContract(ext.llm.greedy_argmax_contract, .logits, .metal_bf16),
        .set = .{ .literal_u16 = lm_host },
    });
    const arg_ids = try case.output("arg_ids", .int32, &.{d_arg.B}, .{ .layout = LS.fromContract(ext.llm.greedy_argmax_contract, .out_ids, .metal_bf16) });
    const arg_vals = try case.output("arg_vals", .float32, &.{d_arg.B}, .{ .layout = LS.fromContract(ext.llm.greedy_argmax_contract, .out_vals, .metal_bf16) });

    // 5. Ledger-backed KvPool + Step.ropePagedAppend + Step.pagedAttention via DoubleBufferedScheduler:
    //    B=2, SQ=3, HQ=8, HKV=4, D=64, page_size=5, num_pages=7.
    const kv_d = try case.dims(.{ .B = 2, .SQ = 3, .HQ = 8, .HKV = 4, .D = 64, .PS = 5, .NP = 7 });
    const kv_B: usize = @intCast(kv_d.B);
    const kv_SQ: usize = @intCast(kv_d.SQ);
    const kv_HQ: usize = @intCast(kv_d.HQ);
    const kv_HKV: usize = @intCast(kv_d.HKV);
    const kv_D: usize = @intCast(kv_d.D);
    const kv_PS: usize = @intCast(kv_d.PS);
    const kv_NP: usize = @intCast(kv_d.NP);
    const kv_M: usize = kv_B * kv_SQ;
    const total_slots: usize = kv_NP * kv_PS;

    var kv_ledger = try qs.kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = @intCast(kv_NP),
        .page_size = @intCast(kv_PS),
        .bytes_per_page = try quickllm.kv_pool.KvPool.bytesPerPage(.{ .num_layers = 1, .num_kv_heads = @intCast(kv_HKV), .head_dim = @intCast(kv_D) }, @intCast(kv_PS)),
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer kv_ledger.deinit();
    var kv_pool = try quickllm.kv_pool.KvPool.init(std.testing.allocator, &ctx, &kv_ledger, .{
        .num_layers = 1,
        .num_kv_heads = @intCast(kv_HKV),
        .head_dim = @intCast(kv_D),
    });
    defer kv_pool.deinit();

    // Open a dummy sequence holding page 0 so batch 0/1 receive non-zero physical pages.
    const dummy_seq = try kv_pool.open();
    {
        var prep = try quickllm.llm.Step.begin(&ctx, ticket.arena);
        defer prep.deinit();
        const dt = [_]i32{ 901, 902, 903 };
        _ = try prep.bindKv(&kv_pool, &.{.{ .seq = dummy_seq, .append = 3, .tokens = &dt }}, .{});
        try prep.submit();
        _ = try prep.wait();
    }
    const seq0 = try kv_pool.open();
    const seq1 = try kv_pool.open();

    const qkv = try case.input("kv_qkv", .bfloat16, &.{ @intCast(kv_M), @intCast((kv_HQ + 2 * kv_HKV) * kv_D) }, .{ .layout = .packed_no_contract });
    const pos = try case.indices("kv_pos", &.{@intCast(kv_M)}, .{
        .lo = 1,
        .hi = 31,
        .layout = .packed_no_contract,
    });

    // 6. gdnStep (B=2, H=3, DK=32, DV=36): seeded non-uniform q, k, v, decay, beta, and initial state.
    const d_gdn = try case.dims(.{ .B = 2, .H = 3, .DK = 32, .DV = 36 });
    const gq = try case.input("gdn_q", .bfloat16, &.{ d_gdn.B, d_gdn.H, d_gdn.DK }, .{ .layout = LS.fromContract(ext.llm.gdn_step_contract, .q, .metal) });
    const gk = try case.input("gdn_k", .bfloat16, &.{ d_gdn.B, d_gdn.H, d_gdn.DK }, .{ .layout = LS.fromContract(ext.llm.gdn_step_contract, .k, .metal) });
    const gv = try case.input("gdn_v", .bfloat16, &.{ d_gdn.B, d_gdn.H, d_gdn.DV }, .{ .layout = LS.fromContract(ext.llm.gdn_step_contract, .v, .metal) });
    var gdn_rng = test_operands.Rng.init(0x5d9a_2106);
    var gdec_vals: [6]f32 = undefined;
    var gbeta_vals: [6]f32 = undefined;
    for (&gdec_vals, &gbeta_vals) |*dv, *bv| {
        dv.* = 0.35 + (gdn_rng.nextUnitF32() + 1.0) * 0.25;
        bv.* = 0.15 + (gdn_rng.nextUnitF32() + 1.0) * 0.30;
    }
    const gdec = try case.input("gdn_dec", .float32, &.{ d_gdn.B, d_gdn.H }, .{
        .layout = LS.fromContract(ext.llm.gdn_step_contract, .decay, .metal),
        .set = .{ .literal_f32 = &gdec_vals },
    });
    const gbeta = try case.input("gdn_beta", .float32, &.{ d_gdn.B, d_gdn.H }, .{
        .layout = LS.fromContract(ext.llm.gdn_step_contract, .beta, .metal),
        .set = .{ .literal_f32 = &gbeta_vals },
    });
    const gstate = try case.inout("gdn_state", .float32, &.{ d_gdn.B, d_gdn.H, d_gdn.DV, d_gdn.DK }, .{ .layout = LS.fromContract(ext.llm.gdn_step_contract, .state, .metal) });
    const gstate_ref = try std.testing.allocator.dupe(f32, try gstate.logical(f32));
    defer std.testing.allocator.free(gstate_ref);
    const gout = try case.output("gdn_out", .bfloat16, &.{ d_gdn.B, d_gdn.H, d_gdn.DV }, .{ .layout = LS.fromContract(ext.llm.gdn_step_contract, .out, .metal) });

    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x.tensor, res.tensor, nw.tensor, x_out.tensor, normed.tensor, 1e-6);
        try ext.llm.fusedSwiglu(ctx.dev, &ctx.pipelines, &enc, gu.tensor, act.tensor);
        try ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, moe_logits.tensor, null, moe_ids.tensor, moe_w.tensor, .{ .top_k = @intCast(d_moe.K) });
        try ext.llm.greedyArgmax(ctx.dev, &ctx.pipelines, &enc, lm_logits.tensor, arg_ids.tensor, arg_vals.tensor);
        try ext.llm.gdnStep(ctx.dev, &ctx.pipelines, &enc, gq.tensor, gk.tensor, gv.tensor, gdec.tensor, gbeta.tensor, gstate.tensor, gout.tensor);
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Submit KvPool Step through DoubleBufferedScheduler.submitAsync(*Step) + waitSlot(ticket.slot).
    var step = try quickllm.llm.Step.begin(&ctx, ticket.arena);
    defer step.deinit();
    const toks0 = [_]i32{ 1, 2, 3 };
    const toks1 = [_]i32{ 11, 12, 13 };
    const lease = try step.bindKv(&kv_pool, &.{
        .{ .seq = seq0, .append = @intCast(kv_SQ), .tokens = &toks0 },
        .{ .seq = seq1, .append = @intCast(kv_SQ), .tokens = &toks1 },
    }, .{});
    const kv_MP: usize = lease.view.max_pages;
    const slots_saved = try std.testing.allocator.dupe(i32, lease.view.slot_mapping);
    defer std.testing.allocator.free(slots_saved);
    const bt_saved = try std.testing.allocator.dupe(i32, lease.view.block_tables);
    defer std.testing.allocator.free(bt_saved);
    const sl_saved = try std.testing.allocator.dupe(i32, lease.view.seq_lens);
    defer std.testing.allocator.free(sl_saved);

    const q_rot_t = try step.ropePagedAppend(lease, 0, qkv.tensor, null, null, pos.tensor, .{
        .hq = @intCast(kv_HQ),
        .rope_dims = @intCast(kv_D),
    });
    const q_rot_4d = try step.view(q_rot_t, &.{ kv_d.B, kv_d.SQ, kv_d.HQ, kv_d.D });
    const attn_out_t = try step.pagedAttention(lease, 0, q_rot_4d, .{
        .scale = 1.0 / 8.0,
        .is_causal = true,
    });
    try sched.submitAsync(ticket, &step);
    _ = try sched.waitSlot(ticket.slot);
    try std.testing.expectEqual(@as(u32, 0), kv_ledger.stats().active_leases);
    try std.testing.expectEqual(@as(u32, @intCast(kv_SQ)), try kv_ledger.seqLen(seq0));
    try std.testing.expectEqual(@as(u32, @intCast(kv_SQ)), try kv_ledger.seqLen(seq1));

    // Verify EVERY element of EVERY output against independent `qs.llm_ref` CPU references
    // using analytical Higham floors (no hand-picked constant tolerances).
    // 1. rmsNormResidual
    const ref_xout = try std.testing.allocator.alloc(u16, @intCast(d_rm.M * d_rm.H));
    defer std.testing.allocator.free(ref_xout);
    const ref_normed = try std.testing.allocator.alloc(u16, @intCast(d_rm.M * d_rm.H));
    defer std.testing.allocator.free(ref_normed);
    try ref.rmsNormResidual(try x.logical(u16), try res.logical(u16), try nw.logical(u16), ref_xout, ref_normed, @intCast(d_rm.M), @intCast(d_rm.H), 1e-6);
    try x_out.expectEqual(u16, ref_xout);
    try normed.expectBf16Rel(ref_normed, BF16_2ULP_REL);

    // 2. fusedSwiglu (elementwise silu(g) * u: floor 0, 1 BF16 ULP relative)
    const ref_act = try std.testing.allocator.alloc(u16, @intCast(d_sw.M * d_sw.I));
    defer std.testing.allocator.free(ref_act);
    try ref.gated(try gu.logical(u16), ref_act, @intCast(d_sw.M), @intCast(d_sw.I), .silu);
    try act.expectBf16Rel(ref_act, BF16_1ULP_REL);

    // 3. moeRouteTopK (8u FP32 relative on non-negative softmax weights)
    const ref_mids = try std.testing.allocator.alloc(i32, @intCast(d_moe.M * d_moe.K));
    defer std.testing.allocator.free(ref_mids);
    const ref_mw = try std.testing.allocator.alloc(f32, @intCast(d_moe.M * d_moe.K));
    defer std.testing.allocator.free(ref_mw);
    try ref.moeRouteTopK(try moe_logits.logical(u16), null, ref_mids, ref_mw, @intCast(d_moe.M), @intCast(d_moe.E), .{ .top_k = @intCast(d_moe.K) });
    try moe_ids.expectEqual(i32, ref_mids);
    try moe_w.expectF32Rel(ref_mw, test_operands.MOE_ROUTE_F32_REL);

    // 4. greedyArgmax (including row 0 tie-break: 100, NOT 500, and arg_vals checked!)
    const ref_aids = try std.testing.allocator.alloc(i32, @intCast(d_arg.B));
    defer std.testing.allocator.free(ref_aids);
    const ref_avals = try std.testing.allocator.alloc(f32, @intCast(d_arg.B));
    defer std.testing.allocator.free(ref_avals);
    try ref.greedyArgmax(u16, try lm_logits.logical(u16), ref_aids, ref_avals, @intCast(d_arg.B), @intCast(d_arg.V));
    try std.testing.expectEqual(@as(i32, 100), ref_aids[0]);
    try std.testing.expectEqual(@as(i32, 777), ref_aids[1]);
    try arg_ids.expectEqual(i32, ref_aids);
    try arg_vals.expectEqual(f32, ref_avals);

    // 5. ropePagedAppend + pagedAttention via KvPool (analytical RoPE and attention floors)
    const qkv_s = try qkv.logical(u16);
    const pos_s = try pos.logical(i32);
    const k_pool_ref = try std.testing.allocator.alloc(u16, total_slots * kv_HKV * kv_D);
    defer std.testing.allocator.free(k_pool_ref);
    @memset(k_pool_ref, 0);
    const v_pool_ref = try std.testing.allocator.alloc(u16, total_slots * kv_HKV * kv_D);
    defer std.testing.allocator.free(v_pool_ref);
    @memset(v_pool_ref, 0);
    const ref_qrot = try std.testing.allocator.alloc(u16, kv_M * kv_HQ * kv_D);
    defer std.testing.allocator.free(ref_qrot);
    try ref.ropePagedKvAppend(
        qkv_s,
        null,
        null,
        pos_s,
        slots_saved,
        ref_qrot,
        k_pool_ref,
        v_pool_ref,
        kv_M,
        total_slots,
        .{ .hq = @intCast(kv_HQ), .hkv = @intCast(kv_HKV), .head_dim = @intCast(kv_D), .rope_dims = @intCast(kv_D) },
    );
    const qrot_floors = try std.testing.allocator.alloc(f32, kv_M * kv_HQ * kv_D);
    defer std.testing.allocator.free(qrot_floors);
    {
        const log_theta: f64 = @log(@as(f64, 10000.0));
        for (0..kv_M) |mi| {
            const row = qkv_s[mi * (kv_HQ + 2 * kv_HKV) * kv_D ..][0 .. (kv_HQ + 2 * kv_HKV) * kv_D];
            const pos_f: f64 = @floatFromInt(pos_s[mi]);
            for (0..kv_HQ) |hi| {
                const src = row[hi * kv_D ..][0..kv_D];
                for (0..kv_D) |dd| {
                    qrot_floors[(mi * kv_HQ + hi) * kv_D + dd] = ropeDimsFloor(src, null, dd, kv_D, false, pos_f, log_theta);
                }
            }
        }
    }
    for (ref_qrot, q_rot_t.hostSlice(u16).?, qrot_floors) |want_q, got_q, fl| {
        try expectBf16Near(want_q, got_q, fl, BF16_2ULP_REL);
    }
    const ref_attn = try std.testing.allocator.alloc(u16, kv_B * kv_SQ * kv_HQ * kv_D);
    defer std.testing.allocator.free(ref_attn);
    try ref.pagedGqaAttention(
        ref_qrot,
        k_pool_ref,
        v_pool_ref,
        bt_saved,
        sl_saved,
        ref_attn,
        kv_B,
        kv_SQ,
        kv_HQ,
        kv_HKV,
        kv_D,
        kv_NP,
        kv_MP,
        .{ .page_size = @intCast(kv_PS), .scale = 1.0 / 8.0, .is_causal = true },
    );
    const attn_floors = try std.testing.allocator.alloc(f32, kv_B * kv_SQ * kv_HQ * kv_D);
    defer std.testing.allocator.free(attn_floors);
    for (0..kv_B) |bi| {
        const seq_len: usize = @intCast(sl_saved[bi]);
        const bt_row = bt_saved[bi * kv_MP ..][0..kv_MP];
        for (0..kv_SQ) |si| {
            const q_pos: usize = if (seq_len >= kv_SQ) seq_len - kv_SQ + si else si;
            const max_k: usize = @min(seq_len, q_pos + 1);
            for (0..kv_HQ) |hi| {
                const hkv = hi / (kv_HQ / kv_HKV);
                const q_off = ((bi * kv_SQ + si) * kv_HQ + hi) * kv_D;
                var dot_sum_max: f64 = 0;
                var sum_abs_v: [64]f64 = @splat(0);
                var max_abs_v: [64]f64 = @splat(0);
                var nk: usize = 0;
                for (0..max_k) |ki| {
                    const page_idx = ki / kv_PS;
                    const phys = bt_row[page_idx];
                    const slot_kv = @as(usize, @intCast(phys)) * kv_PS + (ki - page_idx * kv_PS);
                    const kv_off = (slot_kv * kv_HKV + hkv) * kv_D;
                    var dot_abs: f64 = 0;
                    for (0..kv_D) |dd| {
                        dot_abs += @abs(@as(f64, qs.bf16ToF32(ref_qrot[q_off + dd])) * qs.bf16ToF32(k_pool_ref[kv_off + dd]));
                        const av = @abs(@as(f64, qs.bf16ToF32(v_pool_ref[kv_off + dd])));
                        sum_abs_v[dd] += av;
                        if (av > max_abs_v[dd]) max_abs_v[dd] = av;
                    }
                    if (dot_abs > dot_sum_max) dot_sum_max = dot_abs;
                    nk += 1;
                }
                // GPU `q_rot` and `k_pool` come from GPU `ropePagedAppend` (up to 2 BF16 ULP from host `ref_qrot`/`k_pool_ref`),
                // contributing at most `2 * BF16_2ULP_REL * scale * dot_sum_max` to score before softmax.
                for (0..kv_D) |dd| {
                    const base_fl = attentionWeightsFloor(nk, kv_D, 1.0 / 8.0, dot_sum_max, sum_abs_v[dd], 0.0, max_abs_v[dd], false);
                    const rope_prop: f32 = @floatCast(2.0 * @as(f64, BF16_2ULP_REL) * (1.0 / 8.0) * dot_sum_max * sum_abs_v[dd]);
                    attn_floors[q_off + dd] = base_fl + rope_prop;
                }
            }
        }
    }
    for (ref_attn, attn_out_t.hostSlice(u16).?, attn_floors) |want_a, got_a, fl| {
        try expectBf16Near(want_a, got_a, fl, BF16_1ULP_REL);
    }
    _ = try kv_pool.end(dummy_seq, 0, null);
    _ = try kv_pool.end(seq0, 0, null);
    _ = try kv_pool.end(seq1, 0, null);
    try kv_pool.close();
    try kv_ledger.close();

    // 6. gdnStep (exact Higham forward-error floors on both gout and gstate)
    const gdn_B: usize = @intCast(d_gdn.B);
    const gdn_H: usize = @intCast(d_gdn.H);
    const gdn_DK: usize = @intCast(d_gdn.DK);
    const gdn_DV: usize = @intCast(d_gdn.DV);
    const pre_gstate = try std.testing.allocator.dupe(f32, gstate_ref);
    defer std.testing.allocator.free(pre_gstate);
    const ref_gout = try std.testing.allocator.alloc(u16, gdn_B * gdn_H * gdn_DV);
    defer std.testing.allocator.free(ref_gout);
    const gq_s = try gq.logical(u16);
    const gk_s = try gk.logical(u16);
    const gv_s = try gv.logical(u16);
    const gdec_s = try gdec.logical(f32);
    const gbeta_s = try gbeta.logical(f32);
    try ref.gdnStep(gq_s, gk_s, gv_s, gdec_s, gbeta_s, gstate_ref, ref_gout, gdn_B, gdn_H, gdn_DK, gdn_DV);
    const gdn_state_err = try std.testing.allocator.alloc(f64, gdn_B * gdn_H * gdn_DV * gdn_DK);
    defer std.testing.allocator.free(gdn_state_err);
    @memset(gdn_state_err, 0.0);
    const gdn_out_floors = try std.testing.allocator.alloc(f32, gdn_B * gdn_H * gdn_DV);
    defer std.testing.allocator.free(gdn_out_floors);
    const gdn_state_floors = try std.testing.allocator.alloc(f32, gdn_B * gdn_H * gdn_DV * gdn_DK);
    defer std.testing.allocator.free(gdn_state_floors);
    test_operands.gdnStepFloors(gq_s, gk_s, gv_s, gdec_s, gbeta_s, pre_gstate, gdn_state_err, gdn_out_floors, gdn_state_floors, gdn_B, gdn_H, gdn_DK, gdn_DV);
    try gout.expectBf16Floors(ref_gout, gdn_out_floors, BF16_1ULP_REL);
    try gstate.expectF32Floors(gstate_ref, gdn_state_floors, 0.0);

    try case.finish();
}

// 1 ULP of BF16 is 2^-7 relative; 2 ULP is 2^-6.
const BF16_1ULP_REL: f32 = 1.0 / 128.0;
const BF16_2ULP_REL: f32 = 2.0 / 128.0;
// FP32 unit roundoff u = 2^-24.
const FP32_U: f64 = 1.0 / 16777216.0;

/// Higham's γ_n = n·u / (1 - n·u) for n FP32 additions, u = 2^-24.
fn fp32Gamma(n: usize) f32 {
    if (n < 2) return 0;
    const m: f64 = @floatFromInt(n);
    const gamma = (m * FP32_U) / (1.0 - m * FP32_U);
    return @floatCast(gamma);
}

/// Compare two BF16 bit patterns. NaN (any payload) matches only NaN, infinities must match by
/// sign, and finite values must satisfy |exp - got| <= abs_tol + rel_tol * |exp|.
/// `rel_tol` is 1 or 2 BF16 ULP (2^-7 or 2^-6), covering the BF16 output rounding (0.5 ULP) and
/// any small relative difference of the op. `abs_tol` is the per-test cancellation floor
/// `fp32Gamma(n) * sum_abs` (Higham's γ_n times the sum of absolute term magnitudes) for
/// reduction ops, or 0 for elementwise/relative-only ops.
fn expectBf16Near(exp: u16, got: u16, abs_tol: f32, rel_tol: f32) !void {
    const e = qs.bf16ToF32(exp);
    const g = qs.bf16ToF32(got);
    const e_nan = std.math.isNan(e);
    const g_nan = std.math.isNan(g);
    if (e_nan or g_nan) {
        if (!(e_nan and g_nan)) {
            std.debug.print("bf16 NaN class mismatch exp=0x{x} got=0x{x}\n", .{ exp, got });
            return error.TestExpectedEqual;
        }
        return;
    }
    const e_inf = std.math.isInf(e);
    const g_inf = std.math.isInf(g);
    if (e_inf or g_inf) {
        if (e_inf != g_inf or (e_inf and (e > 0) != (g > 0))) {
            std.debug.print("bf16 inf mismatch exp=0x{x} got=0x{x}\n", .{ exp, got });
            return error.TestExpectedEqual;
        }
        return;
    }
    const tol = abs_tol + rel_tol * @abs(e);
    if (@abs(e - g) > tol) {
        std.debug.print("bf16 mismatch exp=0x{x} ({d}) got=0x{x} ({d}) tol={d}\n", .{ exp, e, got, g, tol });
        return error.TestExpectedEqual;
    }
}

/// Additive floor for one RoPE output element. The source head row `src` is normalized (when `w`
/// is non-null) by an RMS estimate carrying at most 2u relative error (the sum_sq error is
/// relative, so it scales with the output), then rotated by cos/sin of an angle derived from
/// exp2: fast trig and the exponent term contribute at most 4u·(1+|angle|) absolute error. So
/// x0·c - x1·s has absolute error at most (|x0n|+|x1n|)·8u·(1+|angle|) + 4u·|x0n|. Pass-through
/// dims have no trig: pass d1 == d0 and max_angle 0.
fn ropeOutputFloor(src: []const u16, w: ?[]const u16, d0: usize, d1: usize, max_angle: f64) f32 {
    var inv: f64 = 1.0;
    if (w != null) {
        var sum_sq: f64 = 0;
        for (src) |v| {
            const fv: f64 = qs.bf16ToF32(v);
            sum_sq += fv * fv;
        }
        inv = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(src.len)) + @as(f64, 1e-5));
    }
    const w0: f64 = if (w) |ww| @as(f64, qs.bf16ToF32(ww[d0])) else 1.0;
    const n0: f64 = @as(f64, qs.bf16ToF32(src[d0])) * inv * w0;
    const n1: f64 = if (d1 != d0) blk: {
        const w1: f64 = if (w) |ww| @as(f64, qs.bf16ToF32(ww[d1])) else 1.0;
        break :blk @as(f64, qs.bf16ToF32(src[d1])) * inv * w1;
    } else 0.0;
    const trig: f64 = 8.0 * FP32_U * (1.0 + max_angle);
    return @floatCast(trig * (@abs(n0) + @abs(n1)) + 4.0 * FP32_U * @abs(n0));
}

/// Rope floor for the element at index `dd` of a contiguous head row. When `rope_dims > 0`,
/// dims < rope_dims are paired for rotation; the rest pass through unrotated.
fn ropeDimsFloor(src: []const u16, w: ?[]const u16, dd: usize, rope_dims: usize, traditional: bool, pos: f64, log_theta: f64) f32 {
    if (dd >= rope_dims) return ropeOutputFloor(src, w, dd, dd, 0);
    const pair = if (traditional) dd & ~@as(usize, 1) else if (dd < rope_dims / 2) dd else dd - rope_dims / 2;
    const d0 = pair;
    const d1 = if (traditional) pair + 1 else pair + rope_dims / 2;
    const ang: f64 = @abs(pos) * @exp(-log_theta * @as(f64, @floatFromInt(2 * pair)) / @as(f64, @floatFromInt(rope_dims)));
    return ropeOutputFloor(src, w, d0, d1, ang);
}

/// Additive floor for one dense-attention or paged-attention output element. Derivation:
/// dot-product reassociation contributes at most γ_D·Σ|q·k| to the score before `scale`;
/// exp2/exp and the online-softmax rescaling add a relative weight error ≤ 16u + 2γ_nk;
/// weights sum to 1, so each output element moves by at most
/// (2·scale·γ_D·max_k Σ|q·k| + 16u + 2γ_nk)·Σ_k |v_k[dd]| over the nk valid keys. BF16 output
/// rounding is covered by the relative ULP bound.
fn attentionWeightsFloor(nk: usize, d: usize, scale: f32, dot_sum_max: f64, sum_abs_v: f64, softcap: f32, max_abs_v: f64, bf16_weights: bool) f32 {
    // With softcap, |d(softcap·tanh(clamp(s/softcap)))/ds| ≤ 1, and the clamped tanh argument
    // (±15) adds ≤ 64u·softcap absolute score error. Kernels compute exp2(dot·scale·log2e):
    // the dot reassociation (2γ_D·scale·Σ|q·k|) and softcap are scaled by log2e, the
    // dot·scale·log2e product adds ≤ 4u·|score_log2| absolute error, exp2/exp differ by ≤ 8u
    // relative, and the online-softmax rescaling adds 2γ_nk. A kernel that rounds the softmax
    // weights to BF16 before P@V (NAX flash prefill) loses ≤ 2^-8·w_k per weight, moving the
    // normalized output by ≤ 2^-8·max|v| (since Σw = 1).
    const log2e: f64 = 1.4426950408889634;
    const dot_err: f64 = 2.0 * @as(f64, fp32Gamma(d)) * @as(f64, scale) * dot_sum_max;
    const score_err: f64 = log2e * (dot_err + (if (softcap > 0) 64.0 * FP32_U * @as(f64, softcap) else 0));
    const score_mag: f64 = log2e * @as(f64, scale) * dot_sum_max;
    const w_err: f64 = score_err + 4.0 * FP32_U * score_mag + 16.0 * FP32_U + 2.0 * @as(f64, fp32Gamma(nk));
    const p_round: f64 = if (bf16_weights) (1.0 / 256.0) * max_abs_v else 0.0;
    return @floatCast(w_err * sum_abs_v + p_round);
}

/// Additive floor for one dense-attention output element (dense `q [b, hq, sq, d]`, `k/v [b, hkv, sk, d]`
/// row-major, element `(bi, hi, si, dd)`). See `attentionWeightsFloor`.
fn denseAttentionFloor(
    q: []const u16,
    k: []const u16,
    v: []const u16,
    hq: usize,
    hkv: usize,
    sq: usize,
    sk: usize,
    d: usize,
    scale: f32,
    causal: bool,
    causal_offset: usize,
    window: usize,
    bi: usize,
    hi: usize,
    si: usize,
    dd: usize,
    bf16_weights: bool,
) f32 {
    const gqa = hq / hkv;
    const kv_h = hi / gqa;
    const q_off = ((bi * hq + hi) * sq + si) * d;
    const max_k: usize = if (causal) @min(sk, causal_offset + si + 1) else sk;
    const min_k: usize = if (window > 0 and max_k > window) max_k - window else 0;
    var dot_sum_max: f64 = 0;
    var sum_abs_v: f64 = 0;
    var max_abs_v: f64 = 0;
    var nk: usize = 0;
    for (min_k..max_k) |ki| {
        const kv_off = ((bi * hkv + kv_h) * sk + ki) * d;
        var dot_abs: f64 = 0;
        for (0..d) |j| dot_abs += @abs(@as(f64, qs.bf16ToF32(q[q_off + j])) * qs.bf16ToF32(k[kv_off + j]));
        if (dot_abs > dot_sum_max) dot_sum_max = dot_abs;
        const av = @abs(@as(f64, qs.bf16ToF32(v[kv_off + dd])));
        sum_abs_v += av;
        if (av > max_abs_v) max_abs_v = av;
        nk += 1;
    }
    return attentionWeightsFloor(nk, d, scale, dot_sum_max, sum_abs_v, 0, max_abs_v, bf16_weights);
}

/// Compare two F32 values: NaN matches only NaN, infinities must match by sign, and finite values
/// must satisfy |exp - got| <= abs_tol + rel_tol * |exp|. Callers derive both tolerances from the
/// op's own terms (reduction magnitude/order for abs_tol, math-function ULP error for rel_tol).
fn expectF32Near(exp: f32, got: f32, abs_tol: f32, rel_tol: f32) !void {
    if (std.math.isNan(exp) or std.math.isNan(got)) {
        if (!(std.math.isNan(exp) and std.math.isNan(got))) return error.TestExpectedEqual;
        return;
    }
    if (std.math.isInf(exp) or std.math.isInf(got)) {
        if (std.math.isInf(exp) != std.math.isInf(got) or (exp > 0) != (got > 0)) return error.TestExpectedEqual;
        return;
    }
    const tol = abs_tol + rel_tol * @abs(exp);
    if (@abs(exp - got) > tol) {
        std.debug.print("f32 mismatch exp={d} got={d} tol={d}\n", .{ exp, got, tol });
        return error.TestExpectedEqual;
    }
}

test "gpu: L1.3 rmsNormResidual and fusedGeglu parity vs llm_ref" {
    const ref = qs.llm_ref;
    const LS = test_operands.LayoutSpec;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // H=256 (vectorized) and H=257 (tail scalar path, odd width).
    for ([_]i32{ 256, 257 }, 0..) |H_i32, hi| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_8101 + @as(u64, hi) * 16 });
        defer case.deinit();
        const d = try case.dims(.{ .M = 4, .H = H_i32 });
        const M: usize = @intCast(d.M);
        const H: usize = @intCast(d.H);

        const x = try case.input("x", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .x, .metal) });
        const residual = try case.input("residual", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .residual, .metal) });
        const weight = try case.input("weight", .bfloat16, &.{d.H}, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .weight, .metal) });
        const x_out = try case.output("x_out", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .x_out, .metal) });
        const normed = try case.output("normed", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .normed, .metal) });

        const x_orig = try std.testing.allocator.dupe(u16, try x.logical(u16));
        defer std.testing.allocator.free(x_orig);
        const res_copy = try std.testing.allocator.dupe(u16, try residual.logical(u16));
        defer std.testing.allocator.free(res_copy);
        const w_copy = try std.testing.allocator.dupe(u16, try weight.logical(u16));
        defer std.testing.allocator.free(w_copy);

        const x_alias = try case.inout("x_alias", .bfloat16, &.{ d.M, d.H }, .{
            .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .x, .metal),
            .set = .{ .literal_u16 = x_orig },
        });
        const normed_unweighted = try case.output("normed_unweighted", .bfloat16, &.{ d.M, d.H }, .{
            .layout = LS.fromContract(qs.ext.llm.rms_norm_residual_contract, .normed, .metal),
        });
        const strided_w_base = try case.input("strided_w_base", .bfloat16, &.{@intCast(2 * H)}, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        // A5 (E01): strided weight (stride 2) must be refused before any GPU dispatch.
        var strided_weight = strided_w_base.tensor;
        strided_weight.shape[0] = d.H;
        strided_weight.strides[0] = 2;
        try std.testing.expectError(qs.Error.InvalidShape, qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x.tensor, residual.tensor, strided_weight, x_out.tensor, normed.tensor, 1e-5));
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x.tensor, residual.tensor, weight.tensor, x_out.tensor, normed.tensor, 1e-5);
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x_alias.tensor, residual.tensor, null, x_alias.tensor, normed_unweighted.tensor, 1e-5);
        enc.end();
        _ = try cb.commitAndWait();

        const ref_x_out = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_x_out);
        const ref_normed = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_normed);
        try ref.rmsNormResidual(x_orig, res_copy, w_copy, ref_x_out, ref_normed, M, H, 1e-5);
        const ref_x_out_u = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_x_out_u);
        const ref_normed_u = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_normed_u);
        try ref.rmsNormResidual(x_orig, res_copy, null, ref_x_out_u, ref_normed_u, M, H, 1e-5);
        // x_out = bf16(x + residual) is the same single rounding as the oracle: exact.
        try x_out.expectEqual(u16, ref_x_out);
        try x_alias.expectEqual(u16, ref_x_out_u);
        // normed: the sum_sq reduction (positive terms) is reassociated by the kernel's simd_sum
        // tree vs the oracle's serial FMA chain. Its relative error is at most γ_H, so inv_rms and
        // the output carry at most 0.5·γ_H relative error (0.5·257·2^-24 = 7.7e-6), far below
        // the 2 BF16 ULP (1.6e-2) relative bound and multiplicative in |x|; absolute floor 0.
        try normed.expectBf16Rel(ref_normed, BF16_2ULP_REL);
        try normed_unweighted.expectBf16Rel(ref_normed_u, BF16_2ULP_REL);
        try case.finish();
    }

    // Fused GeGLU: I=64 (full vector) and I=65 (tail); inputs include values above the +/-20 clamp.
    var geglu_rng = test_operands.Rng.init(0x5d9a_8120);
    for ([_]i32{ 64, 65 }, 0..) |I_i32, ii| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_8130 + @as(u64, ii) * 16 });
        defer case.deinit();
        const d = try case.dims(.{ .M = 4, .I = I_i32, .I2 = 2 * I_i32 });
        const M: usize = @intCast(d.M);
        const I: usize = @intCast(d.I);

        const gu_host = try std.testing.allocator.alloc(u16, M * 2 * I);
        defer std.testing.allocator.free(gu_host);
        for (gu_host, 0..) |*v, i| {
            const val: f32 = if (i % 17 == 0) 40.0 else if (i % 19 == 0) -40.0 else geglu_rng.nextUnitF32() * 4.0;
            v.* = qs.f32ToBf16(val);
        }
        const gu = try case.input("gu", .bfloat16, &.{ d.M, d.I2 }, .{
            .layout = LS.fromContract(qs.ext.llm.fused_gate_up_contract, .gate_up, .metal),
            .set = .{ .literal_u16 = gu_host },
        });
        const act = try case.output("act", .bfloat16, &.{ d.M, d.I }, .{
            .layout = LS.fromContract(qs.ext.llm.fused_gate_up_contract, .out, .metal),
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.fusedGeglu(ctx.dev, &ctx.pipelines, &enc, gu.tensor, act.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        const ref_act = try std.testing.allocator.alloc(u16, M * I);
        defer std.testing.allocator.free(ref_act);
        try ref.gated(gu_host, ref_act, M, I, .geglu);
        // GeGLU is elementwise: out = 0.5·g·(1+tanh(c))·u. The kernel's tanh and the polynomial
        // argument differ from the oracle's by a few FP32 ULPs: an absolute error of δ in
        // (1+tanh(c)) and δc in c changes the output by at most 0.5·|g·u|·(δ + δc). With δ ≤
        // 8u (u = 2^-24) and δc ≤ 8u·|c|, the floor is 0.5·|g·u|·8u·(1+|c|) per element; the
        // output BF16 rounding is the 1 ULP relative bound.
        const floors = try std.testing.allocator.alloc(f32, M * I);
        defer std.testing.allocator.free(floors);
        const exp_u: f64 = FP32_U;
        for (0..M) |m| {
            for (0..I) |c| {
                const gv: f64 = qs.bf16ToF32(gu_host[m * 2 * I + c]);
                const uv: f64 = qs.bf16ToF32(gu_host[m * 2 * I + I + c]);
                const gc = std.math.clamp(gv, -20.0, 20.0);
                const cval = std.math.clamp(0.7978845608 * (gc + 0.044715 * gc * gc * gc), -15.0, 15.0);
                floors[m * I + c] = @floatCast(0.5 * @abs(gv * uv) * 8.0 * exp_u * (1.0 + @abs(cval)));
            }
        }
        try act.expectBf16Floors(ref_act, floors, BF16_1ULP_REL);
        try case.finish();
    }
}

test "gpu: L1.3 moeRouteTopK parity vs llm_ref (sigmoid+bias, renorm=false, tie-break, bf16 out)" {
    const ref = qs.llm_ref;
    const LS = test_operands.LayoutSpec;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_8140 });
    defer case.deinit();

    // E=64 spans two register slots per lane (epl = 2): experts 5 and 37 tie on the same lane in
    // different slots, exercising the cross-slot tie path.
    const d = try case.dims(.{ .M = 2, .E = 64, .K = 4 });
    const M: usize = @intCast(d.M);
    const E: usize = @intCast(d.E);
    const K: usize = @intCast(d.K);

    var rng = test_operands.Rng.init(0x5d9a_8141);
    var logits_host: [2 * 64]u16 = undefined;
    for (&logits_host) |*v| v.* = qs.f32ToBf16(rng.nextUnitF32() * 3.0);
    for (0..E) |ei| logits_host[E + ei] = qs.f32ToBf16(-3.0);
    logits_host[E + 5] = qs.f32ToBf16(7.0);
    logits_host[E + 37] = qs.f32ToBf16(7.0);

    var bias_host: [64]f32 = undefined;
    for (&bias_host) |*v| v.* = rng.nextUnitF32() * 0.5;
    bias_host[5] = 0.0;
    bias_host[37] = 0.0;

    const logits = try case.input("logits", .bfloat16, &.{ d.M, d.E }, .{
        .layout = LS.fromContract(qs.ext.llm.moe_route_topk_contract, .logits, .metal_f32),
        .set = .{ .literal_u16 = &logits_host },
    });
    const bias = try case.input("bias", .float32, &.{d.E}, .{
        .layout = LS.fromContract(qs.ext.llm.moe_route_topk_contract, .bias, .metal_f32),
        .set = .{ .literal_f32 = &bias_host },
    });
    const ids = try case.output("ids", .int32, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ext.llm.moe_route_topk_contract, .out_ids, .metal_f32) });
    const w_f32 = try case.output("w_f32", .float32, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ext.llm.moe_route_topk_contract, .out_weights, .metal_f32) });
    const ids_bf = try case.output("ids_bf", .int32, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ext.llm.moe_route_topk_contract, .out_ids, .metal_bf16) });
    const w_bf = try case.output("w_bf", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ext.llm.moe_route_topk_contract, .out_weights, .metal_bf16) });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, logits.tensor, bias.tensor, ids.tensor, w_f32.tensor, .{ .top_k = K, .use_sigmoid = true, .renorm = false, .route_scale = 1.5 });
    try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, logits.tensor, bias.tensor, ids_bf.tensor, w_bf.tensor, .{ .top_k = K, .renorm = true });
    enc.end();
    _ = try cb.commitAndWait();

    const logits_s = try logits.logical(u16);
    const bias_s = try bias.logical(f32);
    var ref_ids: [2 * 4]i32 = undefined;
    var ref_w: [2 * 4]f32 = undefined;
    try ref.moeRouteTopK(logits_s, bias_s, &ref_ids, &ref_w, M, E, .{ .top_k = @intCast(K), .use_sigmoid = true, .renorm = false, .route_scale = 1.5 });
    try ids.expectEqual(i32, &ref_ids);
    // F32 output weights: sigmoid/softmax exp differs by a few FP32 ULPs (≤ 4u relative, u=2^-24)
    // and the products by 1u each; weights are non-negative and scale multiplicatively, so the
    // derived bound is 8u relative with no additive floor.
    const route_rel: f32 = @floatCast(8.0 * FP32_U);
    try w_f32.expectF32Rel(&ref_w, route_rel);
    // Row 1 tie: experts 5 and 37 are the strict top two and 5 ranks first (lowest-index tie break).
    const ids_s = try ids.logical(i32);
    try std.testing.expectEqual(@as(i32, 5), ids_s[K]);
    try std.testing.expectEqual(@as(i32, 37), ids_s[K + 1]);

    var ref_ids_bf: [2 * 4]i32 = undefined;
    var ref_wb: [2 * 4]u16 = undefined;
    try ref.moeRouteTopKBf16Weights(logits_s, bias_s, &ref_ids_bf, &ref_wb, M, E, .{ .top_k = @intCast(K), .renorm = true });
    try ids_bf.expectEqual(i32, &ref_ids_bf);
    // BF16 weights: softmax exp differs by FP32 ULPs (relative, weights ≥ 0) -> at most 1 BF16
    // ULP after rounding; additive floor 0.
    try w_bf.expectBf16Rel(&ref_wb, BF16_1ULP_REL);
    try case.finish();
}

test "gpu: L1.3 ropePagedKvAppend and pagedGqaAttention parity vs llm_ref" {
    const ref = qs.llm_ref;
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x5d9a_2201 });
    defer case.deinit();
    var arena = try case.stepScratch(8 * 1024 * 1024);
    defer arena.deinit();

    // 1. ropePagedAppend (D=72 tail, rope_dims=32 partial, traditional=true, HKV=3 > 1) via KvPool + Step:
    //    verifies rotated Q directly vs llm_ref and verifies written K/V via Step.pagedAttention.
    const d = try case.dims(.{ .M = 5, .HQ = 6, .HKV = 3, .D = 72, .PS = 4, .NP = 7 });
    const M: usize = @intCast(d.M);
    const HQ: usize = @intCast(d.HQ);
    const HKV: usize = @intCast(d.HKV);
    const D: usize = @intCast(d.D);
    const page_size: usize = @intCast(d.PS);
    const num_pages: usize = @intCast(d.NP);
    const total_slots: usize = num_pages * page_size;
    const rope_dims: u32 = 32;

    const qkv = try case.input("qkv", .bfloat16, &.{ d.M, @intCast((HQ + 2 * HKV) * D) }, .{ .layout = .packed_no_contract });
    const qnw = try case.input("qnw", .bfloat16, &.{d.D}, .{ .layout = .packed_no_contract });
    const knw = try case.input("knw", .bfloat16, &.{d.D}, .{ .layout = .packed_no_contract });
    const pos = try case.indices("pos", &.{d.M}, .{
        .lo = 0,
        .hi = 25,
        .layout = .packed_no_contract,
        .map = .{ .literal = &[_]i32{ 0, 3, 7, 11, 15 } },
    });

    var led1 = try qs.kv.Ledger.init(alloc, .{
        .max_slots = 4,
        .num_pages = @intCast(num_pages),
        .page_size = @intCast(page_size),
        .bytes_per_page = try quickllm.kv_pool.KvPool.bytesPerPage(.{ .num_layers = 1, .num_kv_heads = @intCast(HKV), .head_dim = @intCast(D) }, @intCast(page_size)),
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer led1.deinit();
    var pool1 = try quickllm.kv_pool.KvPool.init(alloc, &ctx, &led1, .{
        .num_layers = 1,
        .num_kv_heads = @intCast(HKV),
        .head_dim = @intCast(D),
    });
    defer pool1.deinit();

    const seq_r = try pool1.open();
    const toks_r = [_]i32{ 10, 20, 30, 40, 50 };
    var slots_r: [5]i32 = undefined;
    var bt_r: [2]i32 = undefined;
    const q_got = try alloc.alloc(u16, M * HQ * D);
    defer alloc.free(q_got);
    const o_got = try alloc.alloc(u16, M * HQ * D);
    defer alloc.free(o_got);

    // Pre-seed every physical slot with a distinct sentinel (0x3c00 = 1.0 in f16 / ~0.0078 in bf16 -> use 7.0 bf16)
    // via a temporary sequence, then end it so untouched slots outside `slot_mapping` retain the sentinel.
    const sentinel: u16 = qs.f32ToBf16(7.0);
    const k_init_vals = try alloc.alloc(u16, total_slots * HKV * D);
    defer alloc.free(k_init_vals);
    const v_init_vals = try alloc.alloc(u16, total_slots * HKV * D);
    defer alloc.free(v_init_vals);
    @memset(k_init_vals, sentinel);
    @memset(v_init_vals, sentinel);
    const k_seed_op = try case.input("l13_k_seed", .bfloat16, &.{ @intCast(total_slots), d.HKV, d.D }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = k_init_vals },
    });
    const v_seed_op = try case.input("l13_v_seed", .bfloat16, &.{ @intCast(total_slots), d.HKV, d.D }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = v_init_vals },
    });
    {
        const seq_seed = try pool1.open();
        var seed_toks: [28]i32 = undefined;
        for (&seed_toks, 0..) |*t, i| t.* = @intCast(1000 + i);
        var st = try quickllm.llm.Step.begin(&ctx, &arena);
        defer st.deinit();
        const l = try st.bindKv(&pool1, &.{.{ .seq = seq_seed, .append = @intCast(total_slots), .tokens = &seed_toks }}, .{});
        try st.pagedAppend(l, 0, k_seed_op.tensor, v_seed_op.tensor);
        try st.submit();
        _ = try st.wait();
        _ = try pool1.end(seq_seed, 0, null);
    }

    {
        var st = try quickllm.llm.Step.begin(&ctx, &arena);
        defer st.deinit();
        const l = try st.bindKv(&pool1, &.{.{ .seq = seq_r, .append = @intCast(M), .tokens = &toks_r }}, .{});
        @memcpy(&slots_r, l.view.slot_mapping);
        @memcpy(&bt_r, l.view.block_tables);
        const qt = try st.ropePagedAppend(l, 0, qkv.tensor, qnw.tensor, knw.tensor, pos.tensor, .{
            .hq = @intCast(HQ),
            .rope_dims = rope_dims,
            .traditional = true,
            .eps = 1e-5,
        });
        const q4 = try st.view(qt, &.{ 1, d.M, d.HQ, d.D });
        const ot = try st.pagedAttention(l, 0, q4, .{ .scale = 1.0 / 8.0, .is_causal = true });
        try st.submit();
        _ = try st.wait();
        @memcpy(q_got, qt.hostSlice(u16).?);
        @memcpy(o_got, ot.hostSlice(u16).?);
    }

    const k_got = try alloc.alloc(u16, total_slots * HKV * D);
    defer alloc.free(k_got);
    const v_got = try alloc.alloc(u16, total_slots * HKV * D);
    defer alloc.free(v_got);
    try pool1.readLayerKv(0, std.mem.sliceAsBytes(k_got), std.mem.sliceAsBytes(v_got));

    const k_ref = try alloc.dupe(u16, k_init_vals);
    defer alloc.free(k_ref);
    const v_ref = try alloc.dupe(u16, v_init_vals);
    defer alloc.free(v_ref);
    const q_ref = try alloc.alloc(u16, M * HQ * D);
    defer alloc.free(q_ref);
    const qkv_s = try qkv.logical(u16);
    const qnw_s = try qnw.logical(u16);
    const knw_s = try knw.logical(u16);
    const pos_s = try pos.logical(i32);
    try ref.ropePagedKvAppend(qkv_s, qnw_s, knw_s, pos_s, &slots_r, q_ref, k_ref, v_ref, M, total_slots, .{
        .hq = @intCast(HQ),
        .hkv = @intCast(HKV),
        .head_dim = @intCast(D),
        .rope_dims = rope_dims,
        .traditional = true,
        .eps = 1e-5,
    });
    const q_floors = try alloc.alloc(f32, M * HQ * D);
    defer alloc.free(q_floors);
    const k_floors = try alloc.alloc(f32, total_slots * HKV * D);
    defer alloc.free(k_floors);
    @memset(k_floors, 0.0);
    {
        const log_theta: f64 = @log(@as(f64, 10000.0));
        for (0..M) |mi| {
            const row = qkv_s[mi * (HQ + 2 * HKV) * D ..][0 .. (HQ + 2 * HKV) * D];
            const pos_f: f64 = @floatFromInt(pos_s[mi]);
            for (0..HQ) |hi| {
                const src = row[hi * D ..][0..D];
                for (0..D) |dd| {
                    q_floors[(mi * HQ + hi) * D + dd] = ropeDimsFloor(src, qnw_s, dd, rope_dims, true, pos_f, log_theta);
                }
            }
            const slot: usize = @intCast(slots_r[mi]);
            for (0..HKV) |hi| {
                const src = row[(HQ + hi) * D ..][0..D];
                for (0..D) |dd| {
                    k_floors[(slot * HKV + hi) * D + dd] = ropeDimsFloor(src, knw_s, dd, rope_dims, true, pos_f, log_theta);
                }
            }
        }
    }
    for (q_ref, q_got, q_floors) |want, got, fl| try expectBf16Near(want, got, fl, BF16_2ULP_REL);
    // Exact V + untouched-slot preservation, plus K 2-ULP floors (0-ULP on every untouched slot).
    try std.testing.expectEqualSlices(u16, v_ref, v_got);
    for (k_ref, k_got, k_floors) |want, got, fl| try expectBf16Near(want, got, fl, BF16_2ULP_REL);
    // Explicitly confirm untouched slots (including the last slot) kept their sentinel value.
    for (0..total_slots) |sl_idx| {
        var written = false;
        for (slots_r) |ws| {
            if (@as(usize, @intCast(ws)) == sl_idx) {
                written = true;
                break;
            }
        }
        if (!written) {
            const base = sl_idx * HKV * D;
            for (0..HKV * D) |e| {
                try std.testing.expectEqual(sentinel, k_got[base + e]);
                try std.testing.expectEqual(sentinel, v_got[base + e]);
            }
        }
    }

    const o_ref = try alloc.alloc(u16, M * HQ * D);
    defer alloc.free(o_ref);
    const sl_r = [_]i32{@intCast(M)};
    try ref.pagedGqaAttention(q_ref, k_ref, v_ref, &bt_r, &sl_r, o_ref, 1, M, HQ, HKV, D, num_pages, 2, .{
        .page_size = @intCast(page_size),
        .scale = 1.0 / 8.0,
        .is_causal = true,
    });
    for (o_ref, o_got) |want, got| try expectBf16Near(want, got, 3e-2, BF16_2ULP_REL);
    _ = try pool1.end(seq_r, 0, null);
    try pool1.close();
    try led1.close();

    // 2. Paged GQA attention via KvPool + Step: B=2, SQ=5, HQ=6, HKV=3, D=72 (tail), interleaved
    //    multi-page tables (seq_lens={9, 7}), causal, window, and active softcap.
    const pd = try case.dims(.{ .B = 2, .SQ = 5, .HQ = 6, .HKV = 3, .D = 72, .PS = 4, .NP = 9 });
    const B: usize = @intCast(pd.B);
    const SQ: usize = @intCast(pd.SQ);
    const pa_num_pages: usize = @intCast(pd.NP);
    const q = try case.input("pa_q", .bfloat16, &.{ pd.B, pd.SQ, pd.HQ, pd.D }, .{ .layout = .packed_no_contract });
    const k_s0 = try case.input("pa_ks0", .bfloat16, &.{ 9, pd.HKV, pd.D }, .{ .layout = .packed_no_contract, .set = .{ .dist = .wide } });
    const v_s0 = try case.input("pa_vs0", .bfloat16, &.{ 9, pd.HKV, pd.D }, .{ .layout = .packed_no_contract });
    const k_s1 = try case.input("pa_ks1", .bfloat16, &.{ 7, pd.HKV, pd.D }, .{ .layout = .packed_no_contract, .set = .{ .dist = .wide } });
    const v_s1 = try case.input("pa_vs1", .bfloat16, &.{ 7, pd.HKV, pd.D }, .{ .layout = .packed_no_contract });

    var led2 = try qs.kv.Ledger.init(alloc, .{
        .max_slots = 4,
        .num_pages = @intCast(pa_num_pages),
        .page_size = @intCast(page_size),
        .bytes_per_page = try quickllm.kv_pool.KvPool.bytesPerPage(.{ .num_layers = 1, .num_kv_heads = @intCast(HKV), .head_dim = @intCast(D) }, @intCast(page_size)),
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer led2.deinit();
    var pool2 = try quickllm.kv_pool.KvPool.init(alloc, &ctx, &led2, .{
        .num_layers = 1,
        .num_kv_heads = @intCast(HKV),
        .head_dim = @intCast(D),
    });
    defer pool2.deinit();

    // Interleave allocations across seq0, dummy, and seq1 so block_tables are genuinely non-contiguous.
    const pa_s0 = try pool2.open();
    const pa_s1 = try pool2.open();
    const pa_pad = try pool2.open();
    const k_ref2 = try alloc.alloc(u16, pa_num_pages * page_size * HKV * D);
    defer alloc.free(k_ref2);
    @memset(k_ref2, 0);
    const v_ref2 = try alloc.alloc(u16, pa_num_pages * page_size * HKV * D);
    defer alloc.free(v_ref2);
    @memset(v_ref2, 0);

    const k0_l = try k_s0.logical(u16);
    const v0_l = try v_s0.logical(u16);
    const k1_l = try k_s1.logical(u16);
    const v1_l = try v_s1.logical(u16);
    const row_e = HKV * D;

    // Append seq0[0..4], then pad[0..4], then seq1[0..4], then seq0[4..9], then seq1[4..7].
    const chunks = [_]struct {
        seq: qs.kv.SeqHandle,
        k_t: ?qs.Tensor,
        v_t: ?qs.Tensor,
        k_src: ?[]const u16,
        v_src: ?[]const u16,
        start: usize,
        len: u32,
    }{
        .{ .seq = pa_s0, .k_t = try quickllm.llm.slice(k_s0.tensor, 0, 4), .v_t = try quickllm.llm.slice(v_s0.tensor, 0, 4), .k_src = k0_l, .v_src = v0_l, .start = 0, .len = 4 },
        .{ .seq = pa_pad, .k_t = null, .v_t = null, .k_src = null, .v_src = null, .start = 0, .len = 4 },
        .{ .seq = pa_s1, .k_t = try quickllm.llm.slice(k_s1.tensor, 0, 4), .v_t = try quickllm.llm.slice(v_s1.tensor, 0, 4), .k_src = k1_l, .v_src = v1_l, .start = 0, .len = 4 },
        .{ .seq = pa_s0, .k_t = try quickllm.llm.slice(k_s0.tensor, 4, 5), .v_t = try quickllm.llm.slice(v_s0.tensor, 4, 5), .k_src = k0_l, .v_src = v0_l, .start = 4, .len = 5 },
        .{ .seq = pa_s1, .k_t = try quickllm.llm.slice(k_s1.tensor, 4, 3), .v_t = try quickllm.llm.slice(v_s1.tensor, 4, 3), .k_src = k1_l, .v_src = v1_l, .start = 4, .len = 3 },
    };
    const dummy_toks = [_]i32{ 1, 2, 3, 4, 5 };
    for (chunks) |ch| {
        var st = try quickllm.llm.Step.begin(&ctx, &arena);
        defer st.deinit();
        const l = try st.bindKv(&pool2, &.{.{ .seq = ch.seq, .append = ch.len, .tokens = dummy_toks[0..ch.len] }}, .{});
        if (ch.k_t) |kt| {
            try st.pagedAppend(l, 0, kt, ch.v_t.?);
            for (l.view.slot_mapping, 0..) |sl_i, ti| {
                const dst_off = @as(usize, @intCast(sl_i)) * row_e;
                const src_off = (ch.start + ti) * row_e;
                @memcpy(k_ref2[dst_off .. dst_off + row_e], ch.k_src.?[src_off .. src_off + row_e]);
                @memcpy(v_ref2[dst_off .. dst_off + row_e], ch.v_src.?[src_off .. src_off + row_e]);
            }
        }
        try st.submit();
        _ = try st.wait();
    }

    const configs = [3]quickllm.kv_pool.PagedAttentionConfig{
        .{ .scale = 1.0 / 8.0, .is_causal = true, .window_size = 3, .softcap = 1.0 },
        .{ .scale = 1.0 / 8.0, .is_causal = true, .window_size = 3, .softcap = 0.0 },
        .{ .scale = 1.0 / 8.0, .is_causal = false },
    };
    var gpu_outs: [3][]u16 = undefined;
    for (0..3) |ci| gpu_outs[ci] = try alloc.alloc(u16, B * SQ * HQ * D);
    defer for (0..3) |ci| alloc.free(gpu_outs[ci]);

    const qs_s = try q.logical(u16);
    const pa_floors = try alloc.alloc(f32, B * SQ * HQ * D);
    defer alloc.free(pa_floors);

    for (configs, 0..) |cfg, ci| {
        var st = try quickllm.llm.Step.begin(&ctx, &arena);
        defer st.deinit();
        const l = try st.bindKv(&pool2, &.{
            .{ .seq = pa_s0, .append = 0 },
            .{ .seq = pa_s1, .append = 0 },
        }, .{});
        const max_pages: usize = l.view.max_pages;
        const bt_s = try alloc.dupe(i32, l.view.block_tables);
        defer alloc.free(bt_s);
        const sl_s = try alloc.dupe(i32, l.view.seq_lens);
        defer alloc.free(sl_s);

        const out_t = try st.pagedAttention(l, 0, q.tensor, cfg);
        try st.submit();
        _ = try st.wait();
        @memcpy(gpu_outs[ci], out_t.hostSlice(u16).?);

        const ref_out = try alloc.alloc(u16, B * SQ * HQ * D);
        defer alloc.free(ref_out);
        try ref.pagedGqaAttention(qs_s, k_ref2, v_ref2, bt_s, sl_s, ref_out, B, SQ, HQ, HKV, D, pa_num_pages, max_pages, .{
            .page_size = @intCast(page_size),
            .scale = cfg.scale,
            .is_causal = cfg.is_causal,
            .window_size = cfg.window_size,
            .softcap = cfg.softcap,
        });
        for (0..B) |bi| {
            const seq_len: usize = @intCast(sl_s[bi]);
            const bt_row = bt_s[bi * max_pages ..][0..max_pages];
            for (0..SQ) |si| {
                const q_pos: usize = if (seq_len >= SQ) seq_len - SQ + si else si;
                const max_k: usize = if (cfg.is_causal) @min(seq_len, q_pos + 1) else seq_len;
                const min_k: usize = if (cfg.window_size > 0 and max_k > cfg.window_size) max_k - cfg.window_size else 0;
                for (0..HQ) |hi| {
                    const hkv = hi / (HQ / HKV);
                    const q_off = ((bi * SQ + si) * HQ + hi) * D;
                    var dot_sum_max: f64 = 0;
                    var sum_abs_v: [72]f64 = @splat(0);
                    var max_abs_v: [72]f64 = @splat(0);
                    var nk: usize = 0;
                    for (min_k..max_k) |ki| {
                        const page_idx = ki / page_size;
                        if (page_idx >= max_pages) break;
                        const phys = bt_row[page_idx];
                        if (phys < 0 or @as(usize, @intCast(phys)) >= pa_num_pages) continue;
                        const slot_kv = @as(usize, @intCast(phys)) * page_size + (ki - page_idx * page_size);
                        const kv_off = (slot_kv * HKV + hkv) * D;
                        var dot_abs: f64 = 0;
                        for (0..D) |dd| {
                            dot_abs += @abs(@as(f64, qs.bf16ToF32(qs_s[q_off + dd])) * qs.bf16ToF32(k_ref2[kv_off + dd]));
                            const av = @abs(@as(f64, qs.bf16ToF32(v_ref2[kv_off + dd])));
                            sum_abs_v[dd] += av;
                            if (av > max_abs_v[dd]) max_abs_v[dd] = av;
                        }
                        if (dot_abs > dot_sum_max) dot_sum_max = dot_abs;
                        nk += 1;
                    }
                    for (0..D) |dd| {
                        pa_floors[q_off + dd] = attentionWeightsFloor(nk, D, cfg.scale, dot_sum_max, sum_abs_v[dd], cfg.softcap, max_abs_v[dd], false);
                    }
                }
            }
        }
        for (ref_out, gpu_outs[ci], pa_floors) |want, got, fl| try expectBf16Near(want, got, fl, BF16_1ULP_REL);
    }
    try std.testing.expect(!std.mem.eql(u16, gpu_outs[0], gpu_outs[1]));
    _ = try pool2.end(pa_s0, 0, null);
    _ = try pool2.end(pa_s1, 0, null);
    _ = try pool2.end(pa_pad, 0, null);
    try pool2.close();
    try led2.close();
    try case.finish();
}

test "gpu: L1.3 gdnStep multi-step parity vs llm_ref" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const LS = test_operands.LayoutSpec;

    // Multi-batch (B=2, H=3) with DK=32 and DK=33 (odd tail) and distinct DV=36.
    for ([_]struct { dk: i32, seed: u64 }{
        .{ .dk = 32, .seed = 0x5d9a_2301 },
        .{ .dk = 33, .seed = 0x5d9a_2302 },
    }) |cfg| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = cfg.seed });
        defer case.deinit();

        const d = try case.dims(.{ .B = 2, .H = 3, .DK = cfg.dk, .DV = 36 });
        const B: usize = @intCast(d.B);
        const H: usize = @intCast(d.H);
        const DK: usize = @intCast(d.DK);
        const DV: usize = @intCast(d.DV);

        const state = try case.inout("state", .float32, &.{ d.B, d.H, d.DV, d.DK }, .{ .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .state, .metal) });
        const ref_state = try std.testing.allocator.dupe(f32, try state.logical(f32));
        defer std.testing.allocator.free(ref_state);
        // Track exact propagated per-element FP32 state error across recurrent steps.
        const state_err = try std.testing.allocator.alloc(f64, B * H * DV * DK);
        defer std.testing.allocator.free(state_err);
        @memset(state_err, 0.0);
        const out = try case.output("out", .bfloat16, &.{ d.B, d.H, d.DV }, .{ .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .out, .metal) });

        var scalar_rng = test_operands.Rng.init(cfg.seed ^ 0x1111);
        const step_tags = [_]struct { qn: []const u8, kn: []const u8, vn: []const u8, dn: []const u8, bn: []const u8 }{
            .{ .qn = "q0", .kn = "k0", .vn = "v0", .dn = "d0", .bn = "b0" },
            .{ .qn = "q1", .kn = "k1", .vn = "v1", .dn = "d1", .bn = "b1" },
            .{ .qn = "q2", .kn = "k2", .vn = "v2", .dn = "d2", .bn = "b2" },
        };
        const ref_out = try std.testing.allocator.alloc(u16, B * H * DV);
        defer std.testing.allocator.free(ref_out);
        const out_floors = try std.testing.allocator.alloc(f32, B * H * DV);
        defer std.testing.allocator.free(out_floors);
        const state_floors = try std.testing.allocator.alloc(f32, B * H * DV * DK);
        defer std.testing.allocator.free(state_floors);

        for (step_tags) |st| {
            const q = try case.input(st.qn, .bfloat16, &.{ d.B, d.H, d.DK }, .{ .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .q, .metal) });
            const k = try case.input(st.kn, .bfloat16, &.{ d.B, d.H, d.DK }, .{ .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .k, .metal) });
            const v = try case.input(st.vn, .bfloat16, &.{ d.B, d.H, d.DV }, .{ .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .v, .metal) });
            var dec_vals: [6]f32 = undefined;
            var beta_vals: [6]f32 = undefined;
            for (&dec_vals, &beta_vals) |*dv, *bv| {
                dv.* = 0.30 + (scalar_rng.nextUnitF32() + 1.0) * 0.325;
                bv.* = 0.10 + (scalar_rng.nextUnitF32() + 1.0) * 0.40;
            }
            const decay = try case.input(st.dn, .float32, &.{ d.B, d.H }, .{
                .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .decay, .metal),
                .set = .{ .literal_f32 = &dec_vals },
            });
            const beta = try case.input(st.bn, .float32, &.{ d.B, d.H }, .{
                .layout = LS.fromContract(qs.ext.llm.gdn_step_contract, .beta, .metal),
                .set = .{ .literal_f32 = &beta_vals },
            });

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ext.llm.gdnStep(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, decay.tensor, beta.tensor, state.tensor, out.tensor);
            enc.end();
            _ = try cb.commitAndWait();

            const pre_state = try std.testing.allocator.dupe(f32, ref_state);
            defer std.testing.allocator.free(pre_state);
            const q_s = try q.logical(u16);
            const k_s = try k.logical(u16);
            const v_s = try v.logical(u16);
            const decay_s = try decay.logical(f32);
            const beta_s = try beta.logical(f32);
            try ref.gdnStep(q_s, k_s, v_s, decay_s, beta_s, ref_state, ref_out, B, H, DK, DV);
            test_operands.gdnStepFloors(q_s, k_s, v_s, decay_s, beta_s, pre_state, state_err, out_floors, state_floors, B, H, DK, DV);
            try out.expectBf16Floors(ref_out, out_floors, BF16_1ULP_REL);
            try state.expectF32Floors(ref_state, state_floors, 0.0);
        }
        try case.finish();
    }
}

test "gpu: L1.3 quickllm.llm.Step.linear Q4-G64, weight handle rebind and failed-step recovery" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const step_pack: test_operands.LayoutSpec = .packed_no_contract;
    var rng = test_operands.Rng.init(0x5d9a_8150);
    // K=64 (one group) and K=192 (three groups).
    for ([_]i32{ 64, 192 }, 0..) |K_i32, ki| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_8151 + @as(u64, ki) * 16 });
        defer case.deinit();
        var scratch = try case.stepScratch(1024 * 1024);
        defer scratch.deinit();

        const d = try case.dimsAllow(
            .{ .M = 2, .N = 8, .K = K_i32, .G = @divExact(K_i32, 64) },
            if (K_i32 == 64) .{ .one = &.{.G} } else .{},
        );
        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);

        const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{ .layout = step_pack });
        const codes_a_h = try std.testing.allocator.alloc(u32, N * (K / 8));
        defer std.testing.allocator.free(codes_a_h);
        const codes_b_h = try std.testing.allocator.alloc(u32, N * (K / 8));
        defer std.testing.allocator.free(codes_b_h);
        for ([_][]u32{ codes_a_h, codes_b_h }) |buf| {
            for (buf) |*word| word.* = @truncate(rng.nextU64());
        }
        const scales_a_h = try std.testing.allocator.alloc(u16, N * (K / 64));
        defer std.testing.allocator.free(scales_a_h);
        const scales_b_h = try std.testing.allocator.alloc(u16, N * (K / 64));
        defer std.testing.allocator.free(scales_b_h);
        for ([_][]u16{ scales_a_h, scales_b_h }) |buf| {
            for (buf) |*v| v.* = qs.f32ToBf16(0.05 + (rng.nextUnitF32() + 1.0) * 0.125);
        }
        const biases_a_h = try std.testing.allocator.alloc(u16, N * (K / 64));
        defer std.testing.allocator.free(biases_a_h);
        const biases_b_h = try std.testing.allocator.alloc(u16, N * (K / 64));
        defer std.testing.allocator.free(biases_b_h);
        for ([_][]u16{ biases_a_h, biases_b_h }) |buf| {
            for (buf) |*v| v.* = qs.f32ToBf16(rng.nextUnitF32() * 0.5);
        }

        const codes_a = try case.input("codes_a", .uint32, &.{ d.N, @intCast(K / 8) }, .{ .layout = step_pack, .set = .{ .literal_u32 = codes_a_h } });
        const scales_a = try case.input("scales_a", .bfloat16, &.{ d.N, @intCast(K / 64) }, .{ .layout = step_pack, .set = .{ .literal_u16 = scales_a_h } });
        const biases_a = try case.input("biases_a", .bfloat16, &.{ d.N, @intCast(K / 64) }, .{ .layout = step_pack, .set = .{ .literal_u16 = biases_a_h } });
        const codes_b = try case.input("codes_b", .uint32, &.{ d.N, @intCast(K / 8) }, .{ .layout = step_pack, .set = .{ .literal_u32 = codes_b_h } });
        const scales_b = try case.input("scales_b", .bfloat16, &.{ d.N, @intCast(K / 64) }, .{ .layout = step_pack, .set = .{ .literal_u16 = scales_b_h } });
        const biases_b = try case.input("biases_b", .bfloat16, &.{ d.N, @intCast(K / 64) }, .{ .layout = step_pack, .set = .{ .literal_u16 = biases_b_h } });

        const wa: quickllm.llm.Weight = .{ .format = .q4_g64_affine, .weight = codes_a.tensor, .scales = scales_a.tensor, .biases = biases_a.tensor };
        const wb: quickllm.llm.Weight = .{ .format = .q4_g64_affine, .weight = codes_b.tensor, .scales = scales_b.tensor, .biases = biases_b.tensor };

        const x_s = try x.logical(u16);
        const ref_a = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_a);
        const ref_b = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_b);
        try ref.linearQ4G64(x_s, codes_a_h, scales_a_h, biases_a_h, ref_a, M, N, K);
        try ref.linearQ4G64(x_s, codes_b_h, scales_b_h, biases_b_h, ref_b, M, N, K);
        try std.testing.expect(!std.mem.eql(u16, ref_a, ref_b));

        // Step 1 uses weight handle A.
        var step = try quickllm.llm.Step.begin(&ctx, &scratch);
        const y_a = try step.linear(x.tensor, wa, .{});
        try step.submit();
        _ = try step.wait();
        // Q4-G64 dequant is exact in FP32 and the GEMV kernel splits K across 8 lanes, reducing
        // with a butterfly sum while the reference sums serially. The reassociation error is at
        // most γ_8·Σ|x·w| per output; BF16 output rounding is the 2 ULP relative bound.
        const g8: f64 = @as(f64, fp32Gamma(8));
        for (0..M) |mi| {
            for (0..N) |ni| {
                var sum_abs: f64 = 0;
                const x_row = x_s[mi * K ..][0..K];
                const c_row = codes_a_h[ni * (K / 8) ..][0 .. K / 8];
                const s_row = scales_a_h[ni * (K / 64) ..][0 .. K / 64];
                const b_row = biases_a_h[ni * (K / 64) ..][0 .. K / 64];
                for (0..K) |kk| {
                    const word = c_row[kk / 8];
                    const qv: f64 = @floatFromInt((word >> @intCast((kk % 8) * 4)) & 0xF);
                    const wv = qv * @as(f64, qs.bf16ToF32(s_row[kk / 64])) + @as(f64, qs.bf16ToF32(b_row[kk / 64]));
                    sum_abs += @abs(@as(f64, qs.bf16ToF32(x_row[kk])) * wv);
                }
                const floor: f32 = @floatCast(g8 * sum_abs);
                try expectBf16Near(ref_a[mi * N + ni], y_a.hostSlice(u16).?[mi * N + ni], floor, BF16_2ULP_REL);
            }
        }

        // Rebinding a weight handle between steps: the same step path given handle B yields B's result.
        var step2 = try quickllm.llm.Step.begin(&ctx, &scratch);
        const y_b = try step2.linear(x.tensor, wb, .{});
        try step2.submit();
        _ = try step2.wait();
        for (0..M) |mi| {
            for (0..N) |ni| {
                var sum_abs: f64 = 0;
                const x_row = x_s[mi * K ..][0..K];
                const c_row = codes_b_h[ni * (K / 8) ..][0 .. K / 8];
                const s_row = scales_b_h[ni * (K / 64) ..][0 .. K / 64];
                const b_row = biases_b_h[ni * (K / 64) ..][0 .. K / 64];
                for (0..K) |kk| {
                    const word = c_row[kk / 8];
                    const qv: f64 = @floatFromInt((word >> @intCast((kk % 8) * 4)) & 0xF);
                    const wv = qv * @as(f64, qs.bf16ToF32(s_row[kk / 64])) + @as(f64, qs.bf16ToF32(b_row[kk / 64]));
                    sum_abs += @abs(@as(f64, qs.bf16ToF32(x_row[kk])) * wv);
                }
                const floor: f32 = @floatCast(g8 * sum_abs);
                try expectBf16Near(ref_b[mi * N + ni], y_b.hostSlice(u16).?[mi * N + ni], floor, BF16_2ULP_REL);
            }
        }

        // Failed-step recovery: double submit rejected on a submitted step, scratch released on deinit,
        // and the next step still matches the oracle.
        var bad = try quickllm.llm.Step.begin(&ctx, &scratch);
        const mark_before = scratch.mark();
        _ = try bad.linear(x.tensor, wa, .{});
        try bad.submit();
        try std.testing.expectError(error.CommandBufferCommitFailed, bad.submit());
        try std.testing.expectError(error.EncoderBeginFailed, bad.linear(x.tensor, wa, .{}));
        _ = try bad.wait();
        bad.deinit();
        try std.testing.expectEqual(mark_before.offset, scratch.mark().offset);

        var step3 = try quickllm.llm.Step.begin(&ctx, &scratch);
        const y_a2 = try step3.linear(x.tensor, wa, .{});
        try step3.submit();
        _ = try step3.wait();
        for (0..M) |mi| {
            for (0..N) |ni| {
                var sum_abs: f64 = 0;
                const x_row = x_s[mi * K ..][0..K];
                const c_row = codes_a_h[ni * (K / 8) ..][0 .. K / 8];
                const s_row = scales_a_h[ni * (K / 64) ..][0 .. K / 64];
                const b_row = biases_a_h[ni * (K / 64) ..][0 .. K / 64];
                for (0..K) |kk| {
                    const word = c_row[kk / 8];
                    const qv: f64 = @floatFromInt((word >> @intCast((kk % 8) * 4)) & 0xF);
                    const wv = qv * @as(f64, qs.bf16ToF32(s_row[kk / 64])) + @as(f64, qs.bf16ToF32(b_row[kk / 64]));
                    sum_abs += @abs(@as(f64, qs.bf16ToF32(x_row[kk])) * wv);
                }
                const floor: f32 = @floatCast(g8 * sum_abs);
                try expectBf16Near(ref_a[mi * N + ni], y_a2.hostSlice(u16).?[mi * N + ni], floor, BF16_2ULP_REL);
            }
        }
        try case.finish();
    }
}

test "gpu: L1.4 ext.llm fusedSwiglu and fusedGateUp parity vs llm_ref" {
    const ref = qs.llm_ref;
    const LS = test_operands.LayoutSpec;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var rng = test_operands.Rng.init(0x5d9a_8160);
    // I=64 (full vector) and I=65 (tail); include g < -80 (silu -> 0) and large positive g.
    for ([_]i32{ 64, 65 }, 0..) |I_i32, ii| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_8161 + @as(u64, ii) * 16 });
        defer case.deinit();
        const d = try case.dims(.{ .M = 3, .I = I_i32, .I2 = 2 * I_i32 });
        const M: usize = @intCast(d.M);
        const I: usize = @intCast(d.I);

        const gu_host = try std.testing.allocator.alloc(u16, M * 2 * I);
        defer std.testing.allocator.free(gu_host);
        for (gu_host, 0..) |*v, i| {
            const val: f32 = if (i % 13 == 0) -120.0 else if (i % 17 == 0) 80.0 else rng.nextUnitF32() * 4.0;
            v.* = qs.f32ToBf16(val);
        }
        const gu = try case.input("gu", .bfloat16, &.{ d.M, d.I2 }, .{
            .layout = LS.fromContract(qs.ext.llm.fused_gate_up_contract, .gate_up, .metal),
            .set = .{ .literal_u16 = gu_host },
        });
        const act = try case.output("act", .bfloat16, &.{ d.M, d.I }, .{
            .layout = LS.fromContract(qs.ext.llm.fused_gate_up_contract, .out, .metal),
        });
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.fusedSwiglu(ctx.dev, &ctx.pipelines, &enc, gu.tensor, act.tensor);
        enc.end();
        _ = try cb.commitAndWait();
        const ref_act = try std.testing.allocator.alloc(u16, M * I);
        defer std.testing.allocator.free(ref_act);
        try ref.gated(gu_host, ref_act, M, I, .silu);
        // SwiGLU is elementwise: out = (g < -80 ? 0 : g·sigmoid(g))·u. The kernel's exp differs
        // from the oracle's by ≤ 4u relative; sigmoid' ≤ 0.25, so the absolute sigmoid error is
        // ≤ u, and the output changes by at most |g·u|·(4u + 1u) = 5u·|g·u|. The output BF16
        // rounding is the 1 ULP relative bound.
        const floors = try std.testing.allocator.alloc(f32, M * I);
        defer std.testing.allocator.free(floors);
        for (0..M) |m| {
            for (0..I) |c| {
                const gv: f64 = qs.bf16ToF32(gu_host[m * 2 * I + c]);
                const uv: f64 = qs.bf16ToF32(gu_host[m * 2 * I + I + c]);
                floors[m * I + c] = @floatCast(5.0 * FP32_U * @abs(gv * uv));
            }
        }
        try act.expectBf16Floors(ref_act, floors, BF16_1ULP_REL);
        try case.finish();
    }
}

test "gpu: L1.4 ext.llm greedyArgmax parity vs llm_ref (bf16 and f32, tie-break)" {
    const ref = qs.llm_ref;
    const LS = test_operands.LayoutSpec;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_8170 });
    defer case.deinit();

    const d = try case.dims(.{ .B = 3, .V = 37 });
    const B: usize = @intCast(d.B);
    const V: usize = @intCast(d.V);

    var rng = test_operands.Rng.init(0x5d9a_8171);
    var logits_bf_host: [3 * 37]u16 = undefined;
    for (&logits_bf_host) |*v| v.* = qs.f32ToBf16(rng.nextUnitF32() * 5.0);
    // Row 1: exact tie at 4 and 31 -> lowest index 4 wins.
    for (0..V) |vi| logits_bf_host[V + vi] = qs.f32ToBf16(-2.0);
    logits_bf_host[V + 4] = qs.f32ToBf16(3.0);
    logits_bf_host[V + 31] = qs.f32ToBf16(3.0);

    var logits_f32_host: [3 * 37]f32 = undefined;
    for (&logits_f32_host) |*v| v.* = rng.nextUnitF32() * 5.0;
    for (0..V) |vi| logits_f32_host[V + vi] = -2.0;
    logits_f32_host[V + 4] = 3.0;
    logits_f32_host[V + 31] = 3.0;

    const logits_bf = try case.input("logits_bf", .bfloat16, &.{ d.B, d.V }, .{
        .layout = LS.fromContract(qs.ext.llm.greedy_argmax_contract, .logits, .metal_bf16),
        .set = .{ .literal_u16 = &logits_bf_host },
    });
    const logits_f32 = try case.input("logits_f32", .float32, &.{ d.B, d.V }, .{
        .layout = LS.fromContract(qs.ext.llm.greedy_argmax_contract, .logits, .metal_f32),
        .set = .{ .literal_f32 = &logits_f32_host },
    });
    const ids = try case.output("ids", .int32, &.{d.B}, .{ .layout = LS.fromContract(qs.ext.llm.greedy_argmax_contract, .out_ids, .metal_bf16) });
    const vals = try case.output("vals", .float32, &.{d.B}, .{ .layout = LS.fromContract(qs.ext.llm.greedy_argmax_contract, .out_vals, .metal_bf16) });
    const ids_f32 = try case.output("ids_f32", .int32, &.{d.B}, .{ .layout = LS.fromContract(qs.ext.llm.greedy_argmax_contract, .out_ids, .metal_f32) });
    const vals_f32 = try case.output("vals_f32", .float32, &.{d.B}, .{ .layout = LS.fromContract(qs.ext.llm.greedy_argmax_contract, .out_vals, .metal_f32) });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ext.llm.greedyArgmax(ctx.dev, &ctx.pipelines, &enc, logits_bf.tensor, ids.tensor, vals.tensor);
    try qs.ext.llm.greedyArgmax(ctx.dev, &ctx.pipelines, &enc, logits_f32.tensor, ids_f32.tensor, vals_f32.tensor);
    enc.end();
    _ = try cb.commitAndWait();

    var ref_ids: [3]i32 = undefined;
    var ref_vals: [3]f32 = undefined;
    try ref.greedyArgmax(u16, &logits_bf_host, &ref_ids, &ref_vals, B, V);
    try ids.expectEqual(i32, &ref_ids);
    try vals.expectEqual(f32, &ref_vals);
    try std.testing.expectEqual(@as(i32, 4), (try ids.logical(i32))[1]);

    var ref_ids_f: [3]i32 = undefined;
    var ref_vals_f: [3]f32 = undefined;
    try ref.greedyArgmax(f32, &logits_f32_host, &ref_ids_f, &ref_vals_f, B, V);
    try ids_f32.expectEqual(i32, &ref_ids_f);
    try vals_f32.expectEqual(f32, &ref_vals_f);
    try std.testing.expectEqual(@as(i32, 4), (try ids_f32.logical(i32))[1]);
    try case.finish();
}

test "gpu: L1.4 ext.llm quantLinear parity vs llm_ref (bf16_nt, bf16_nn, q4_g64)" {
    const ref = qs.llm_ref;
    const LS = test_operands.LayoutSpec;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var rng = test_operands.Rng.init(0x5d9a_8180);
    for ([_]i32{ 64, 192 }, 0..) |K_i32, ki| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_8181 + @as(u64, ki) * 16 });
        defer case.deinit();
        const d = try case.dimsAllow(
            .{ .M = 2, .N = 8, .K = K_i32, .G = @divExact(K_i32, 64) },
            if (K_i32 == 64) .{ .one = &.{.G} } else .{},
        );
        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);

        const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{ .layout = LS.fromContract(qs.ext.llm.quant_linear_contract, .x, .bf16_nt) });
        const w_nt = try case.input("w_nt", .bfloat16, &.{ d.N, d.K }, .{ .layout = LS.fromContract(qs.ext.llm.quant_linear_contract, .weight, .bf16_nt) });
        const w_nn = try case.input("w_nn", .bfloat16, &.{ d.K, d.N }, .{ .layout = LS.fromContract(qs.ext.llm.quant_linear_contract, .weight, .bf16_nn) });

        const codes_h = try std.testing.allocator.alloc(u32, N * (K / 8));
        defer std.testing.allocator.free(codes_h);
        for (codes_h) |*word| word.* = @truncate(rng.nextU64());
        const scales_h = try std.testing.allocator.alloc(u16, N * (K / 64));
        defer std.testing.allocator.free(scales_h);
        for (scales_h) |*v| v.* = qs.f32ToBf16(0.05 + (rng.nextUnitF32() + 1.0) * 0.125);
        const biases_h = try std.testing.allocator.alloc(u16, N * (K / 64));
        defer std.testing.allocator.free(biases_h);
        for (biases_h) |*v| v.* = qs.f32ToBf16(rng.nextUnitF32() * 0.5);

        const codes = try case.input("codes", .uint32, &.{ d.N, @intCast(K / 8) }, .{ .layout = LS.fromContract(qs.ext.llm.quant_linear_contract, .weight, .q4_g64_affine), .set = .{ .literal_u32 = codes_h } });
        const scales = try case.input("scales", .bfloat16, &.{ d.N, @intCast(K / 64) }, .{ .layout = LS.fromContract(qs.ext.llm.quant_linear_contract, .scales, .q4_g64_affine), .set = .{ .literal_u16 = scales_h } });
        const biases = try case.input("biases", .bfloat16, &.{ d.N, @intCast(K / 64) }, .{ .layout = LS.fromContract(qs.ext.llm.quant_linear_contract, .biases, .q4_g64_affine), .set = .{ .literal_u16 = biases_h } });

        const y_nt = try case.output("y_nt", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ext.llm.quant_linear_contract, .y, .bf16_nt) });
        const y_nn = try case.output("y_nn", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ext.llm.quant_linear_contract, .y, .bf16_nn) });
        const y_q4 = try case.output("y_q4", .bfloat16, &.{ d.M, d.N }, .{ .layout = LS.fromContract(qs.ext.llm.quant_linear_contract, .y, .q4_g64_affine) });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.quantLinear(ctx.dev, &ctx.pipelines, &enc, x.tensor, .{ .format = .bf16_nt, .weight = w_nt.tensor }, y_nt.tensor, .fast_lossless);
        try qs.ext.llm.quantLinear(ctx.dev, &ctx.pipelines, &enc, x.tensor, .{ .format = .bf16_nn, .weight = w_nn.tensor }, y_nn.tensor, .fast_lossless);
        try qs.ext.llm.quantLinear(ctx.dev, &ctx.pipelines, &enc, x.tensor, .{ .format = .q4_g64_affine, .weight = codes.tensor, .scales = scales.tensor, .biases = biases.tensor }, y_q4.tensor, .fast_lossless);
        enc.end();
        _ = try cb.commitAndWait();

        const xs = try x.logical(u16);
        const w_nt_s = try w_nt.logical(u16);
        const w_nn_s = try w_nn.logical(u16);
        const ref_nt = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_nt);
        const ref_nn = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_nn);
        const ref_q4 = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_q4);
        try ref.linearBf16Nt(xs, w_nt_s, ref_nt, M, N, K);
        try ref.linearBf16Nn(xs, w_nn_s, ref_nn, M, N, K);
        try ref.linearQ4G64(xs, codes_h, scales_h, biases_h, ref_q4, M, N, K);

        // Linear kernels split K across lanes and reduce in a tree. The reassociation error is at
        // most γ_nterms·Σ|x·w| per output (nterms ≤ K); BF16 output rounding is the 2 ULP bound.
        const fl_nt = try std.testing.allocator.alloc(f32, M * N);
        defer std.testing.allocator.free(fl_nt);
        const fl_nn = try std.testing.allocator.alloc(f32, M * N);
        defer std.testing.allocator.free(fl_nn);
        const fl_q4 = try std.testing.allocator.alloc(f32, M * N);
        defer std.testing.allocator.free(fl_q4);
        const gK: f64 = @as(f64, fp32Gamma(K));
        for (0..M) |mi| {
            for (0..N) |ni| {
                var sum_nt: f64 = 0;
                var sum_nn: f64 = 0;
                var sum_q4: f64 = 0;
                for (0..K) |kk| {
                    const xv: f64 = qs.bf16ToF32(xs[mi * K + kk]);
                    sum_nt += @abs(xv * @as(f64, qs.bf16ToF32(w_nt_s[ni * K + kk])));
                    sum_nn += @abs(xv * @as(f64, qs.bf16ToF32(w_nn_s[kk * N + ni])));
                    const word = codes_h[ni * (K / 8) + kk / 8];
                    const qv: f64 = @floatFromInt((word >> @intCast((kk % 8) * 4)) & 0xF);
                    const wv = qv * @as(f64, qs.bf16ToF32(scales_h[ni * (K / 64) + kk / 64])) + @as(f64, qs.bf16ToF32(biases_h[ni * (K / 64) + kk / 64]));
                    sum_q4 += @abs(xv * wv);
                }
                const idx = mi * N + ni;
                fl_nt[idx] = @floatCast(gK * sum_nt);
                fl_nn[idx] = @floatCast(gK * sum_nn);
                fl_q4[idx] = @floatCast(gK * sum_q4);
            }
        }
        try y_nt.expectBf16Floors(ref_nt, fl_nt, BF16_2ULP_REL);
        try y_nn.expectBf16Floors(ref_nn, fl_nn, BF16_2ULP_REL);
        try y_q4.expectBf16Floors(ref_q4, fl_q4, BF16_2ULP_REL);
        try case.finish();
    }
}

test "gpu: L1.4 quickllm.llm.Step.rmsNorm, gated, add, gather, cast parity vs llm_ref" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const step_pack: test_operands.LayoutSpec = .packed_no_contract;

    // rmsNorm: H=256 (vector) and H=257 (tail), weighted and unweighted, bf16 and f32.
    for ([_]i32{ 256, 257 }, 0..) |H_i32, hi| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_8190 + @as(u64, hi) * 16 });
        defer case.deinit();
        var scratch = try case.stepScratch(4 * 1024 * 1024);
        defer scratch.deinit();
        const d = try case.dims(.{ .M = 2, .H = H_i32 });
        const M: usize = @intCast(d.M);
        const H: usize = @intCast(d.H);

        const x = try case.input("x", .bfloat16, &.{ d.M, d.H }, .{ .layout = step_pack });
        const w = try case.input("w", .bfloat16, &.{d.H}, .{ .layout = step_pack });
        var step = try quickllm.llm.Step.begin(&ctx, &scratch);
        const y_w = try step.rmsNorm(x.tensor, w.tensor, 1e-5);
        const y_u = try step.rmsNorm(x.tensor, null, 1e-5);
        try step.submit();
        _ = try step.wait();
        const ref_w = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_w);
        const ref_u = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_u);
        try ref.rmsNorm(u16, try x.logical(u16), try w.logical(u16), ref_w, M, H, 1e-5);
        try ref.rmsNorm(u16, try x.logical(u16), null, ref_u, M, H, 1e-5);
        // sum_sq is reassociated by the kernel's simd_sum tree vs the oracle's serial chain:
        // relative error ≤ γ_H, which scales inv_rms multiplicatively (hence the output) and is
        // far below the 2 BF16 ULP relative bound; additive floor 0.
        for (ref_w, y_w.hostSlice(u16).?) |e, g| try expectBf16Near(e, g, 0, BF16_2ULP_REL);
        for (ref_u, y_u.hostSlice(u16).?) |e, g| try expectBf16Near(e, g, 0, BF16_2ULP_REL);

        // f32 rmsNorm (H=257 tail too). Relative error ≤ γ_H + 2u (rsqrt); H ≤ 257 so γ_H ≤
        // 1.6e-5 and the bound 8u = 4.8e-7 is below that — use 2·γ_H + 4u relative, floor 0.
        const xf = try case.input("xf", .float32, &.{ d.M, d.H }, .{ .layout = step_pack });
        var stepf = try quickllm.llm.Step.begin(&ctx, &scratch);
        const yf = try stepf.rmsNorm(xf.tensor, null, 1e-5);
        try stepf.submit();
        _ = try stepf.wait();
        const ref_f = try std.testing.allocator.alloc(f32, M * H);
        defer std.testing.allocator.free(ref_f);
        try ref.rmsNorm(f32, try xf.logical(f32), null, ref_f, M, H, 1e-5);
        const rms_rel: f32 = @floatCast(2.0 * @as(f64, fp32Gamma(H)) + 4.0 * FP32_U);
        for (ref_f, yf.hostSlice(f32).?) |e, g| try expectF32Near(e, g, 0, rms_rel);
        try case.finish();
    }

    // gated: silu and gelu, I=64 and I=65 (tail).
    for ([_]i32{ 64, 65 }, 0..) |I_i32, ii| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_81b0 + @as(u64, ii) * 16 });
        defer case.deinit();
        var scratch = try case.stepScratch(4 * 1024 * 1024);
        defer scratch.deinit();
        const d = try case.dims(.{ .M = 2, .I = I_i32, .I2 = 2 * I_i32 });
        const M: usize = @intCast(d.M);
        const I: usize = @intCast(d.I);

        const pair = try case.input("pair", .bfloat16, &.{ d.M, d.I2 }, .{ .layout = step_pack });
        const pair_s = try pair.logical(u16);
        for ([_]quickllm.llm.Activation{ .silu, .gelu }) |act| {
            var step = try quickllm.llm.Step.begin(&ctx, &scratch);
            const y = try step.gated(pair.tensor, act);
            try step.submit();
            _ = try step.wait();
            const ref_y = try std.testing.allocator.alloc(u16, M * I);
            defer std.testing.allocator.free(ref_y);
            try ref.gated(pair_s, ref_y, M, I, if (act == .silu) .silu else .geglu);
            // Elementwise activations: silu error ≤ |g·u|·(4u + u) from exp (sigmoid' ≤ 0.25);
            // gelu error ≤ 0.5·|g·u|·8u·(1+|c|) from tanh/poly; BF16 rounding is the 1 ULP bound.
            for (0..M) |m| {
                for (0..I) |c| {
                    const gv: f64 = qs.bf16ToF32(pair_s[m * 2 * I + c]);
                    const uv: f64 = qs.bf16ToF32(pair_s[m * 2 * I + I + c]);
                    const floor: f32 = if (act == .silu)
                        @floatCast(5.0 * FP32_U * @abs(gv * uv))
                    else blk: {
                        const gc = std.math.clamp(gv, -20.0, 20.0);
                        const cval = std.math.clamp(0.7978845608 * (gc + 0.044715 * gc * gc * gc), -15.0, 15.0);
                        break :blk @floatCast(0.5 * @abs(gv * uv) * 8.0 * FP32_U * (1.0 + @abs(cval)));
                    };
                    try expectBf16Near(ref_y[m * I + c], y.hostSlice(u16).?[m * I + c], floor, BF16_1ULP_REL);
                }
            }
        }
        try case.finish();
    }

    // add, gather (bf16 & f32), cast (f32 -> bf16 -> f32).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_81d0 });
        defer case.deinit();
        var scratch = try case.stepScratch(4 * 1024 * 1024);
        defer scratch.deinit();

        const d = try case.dims(.{ .R = 2, .C = 5, .H = 3, .N = 4 });
        const ax = try case.input("ax", .bfloat16, &.{ d.R, d.C }, .{ .layout = step_pack });
        const bx = try case.input("bx", .bfloat16, &.{ d.R, d.C }, .{ .layout = step_pack });
        var step = try quickllm.llm.Step.begin(&ctx, &scratch);
        const add_y = try step.add(ax.tensor, bx.tensor);
        try step.submit();
        _ = try step.wait();
        const ref_add = try std.testing.allocator.alloc(u16, 10);
        defer std.testing.allocator.free(ref_add);
        try ref.add(try ax.logical(u16), try bx.logical(u16), ref_add);
        try std.testing.expectEqualSlices(u16, ref_add, add_y.hostSlice(u16).?);

        // gather bf16: 2D ids [2, 3], negative and out-of-range wrapping to row 0.
        const table = try case.input("table", .bfloat16, &.{ d.C, d.H }, .{ .layout = step_pack });
        const ids_vals = [_]i32{ 0, 4, -1, -2, 9, 2 };
        const ids = try case.indices("ids", &.{ d.R, d.H }, .{
            .lo = -2,
            .hi = 10,
            .layout = step_pack,
            .map = .{ .literal = &ids_vals },
        });
        var sg = try quickllm.llm.Step.begin(&ctx, &scratch);
        const g_y = try sg.gather(table.tensor, ids.tensor);
        try sg.submit();
        _ = try sg.wait();
        const ref_g = try std.testing.allocator.alloc(u16, 6 * 3);
        defer std.testing.allocator.free(ref_g);
        try ref.gather(u16, try table.logical(u16), &ids_vals, ref_g, 5, 3);
        try std.testing.expectEqualSlices(u16, ref_g, g_y.hostSlice(u16).?);

        // gather f32: exercises qs_embed_take_f32 (H=3, tail) with the same id contract.
        const table_f = try case.input("table_f", .float32, &.{ d.C, d.H }, .{ .layout = step_pack });
        var sgf = try quickllm.llm.Step.begin(&ctx, &scratch);
        const g_yf = try sgf.gather(table_f.tensor, ids.tensor);
        try sgf.submit();
        _ = try sgf.wait();
        const ref_gf = try std.testing.allocator.alloc(f32, 6 * 3);
        defer std.testing.allocator.free(ref_gf);
        try ref.gather(f32, try table_f.logical(f32), &ids_vals, ref_gf, 5, 3);
        try std.testing.expectEqualSlices(f32, ref_gf, g_yf.hostSlice(f32).?);

        // cast: bf16 -> f32 and f32 -> bf16 (1/3 rounding, signed zero, +Inf and -2.5 preserved).
        const cf_vals = [_]f32{ 1.0 / 3.0, -0.0, std.math.inf(f32), -2.5 };
        const cf = try case.input("cf", .float32, &.{d.N}, .{
            .layout = step_pack,
            .set = .{ .literal_f32 = &cf_vals },
        });
        var sc = try quickllm.llm.Step.begin(&ctx, &scratch);
        const c_bf = try sc.cast(cf.tensor, .bfloat16);
        try sc.submit();
        _ = try sc.wait();
        const ref_bf = try std.testing.allocator.alloc(u16, 4);
        defer std.testing.allocator.free(ref_bf);
        try ref.cast(f32, u16, &cf_vals, ref_bf);
        try std.testing.expectEqualSlices(u16, ref_bf, c_bf.hostSlice(u16).?);
        var sc2 = try quickllm.llm.Step.begin(&ctx, &scratch);
        const c_f32 = try sc2.cast(c_bf, .float32);
        try sc2.submit();
        _ = try sc2.wait();
        const ref_f32 = try std.testing.allocator.alloc(f32, 4);
        defer std.testing.allocator.free(ref_f32);
        try ref.cast(u16, f32, c_bf.hostSlice(u16).?, ref_f32);
        try std.testing.expectEqualSlices(f32, ref_f32, c_f32.hostSlice(f32).?);
        try case.finish();
    }
}

test "gpu: L1.4 quickllm.llm.Step.linear bf16_nt/bf16_nn parity vs llm_ref" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const step_pack: test_operands.LayoutSpec = .packed_no_contract;
    for ([_]i32{ 64, 72 }, 0..) |K_i32, ki| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_81e0 + @as(u64, ki) * 16 });
        defer case.deinit();
        var scratch = try case.stepScratch(4 * 1024 * 1024);
        defer scratch.deinit();
        const d = try case.dims(.{ .M = 2, .N = 8, .K = K_i32 });
        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);

        const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{ .layout = step_pack });
        const w_nt = try case.input("w_nt", .bfloat16, &.{ d.N, d.K }, .{ .layout = step_pack });
        const w_nn = try case.input("w_nn", .bfloat16, &.{ d.K, d.N }, .{ .layout = step_pack });

        var s1 = try quickllm.llm.Step.begin(&ctx, &scratch);
        const y_nt = try s1.linear(x.tensor, .{ .format = .bf16_nt, .weight = w_nt.tensor }, .{});
        try s1.submit();
        _ = try s1.wait();
        var s2 = try quickllm.llm.Step.begin(&ctx, &scratch);
        const y_nn = try s2.linear(x.tensor, .{ .format = .bf16_nn, .weight = w_nn.tensor }, .{});
        try s2.submit();
        _ = try s2.wait();

        const xs = try x.logical(u16);
        const w_nt_s = try w_nt.logical(u16);
        const w_nn_s = try w_nn.logical(u16);
        const ref_nt = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_nt);
        const ref_nn = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_nn);
        try ref.linearBf16Nt(xs, w_nt_s, ref_nt, M, N, K);
        try ref.linearBf16Nn(xs, w_nn_s, ref_nn, M, N, K);
        // K split across lanes with a tree reduction vs serial FMA: reassociation error ≤
        // γ_K·Σ|x·w|; BF16 output rounding is the 2 ULP relative bound.
        const gK: f64 = @as(f64, fp32Gamma(K));
        for (0..M) |mi| {
            for (0..N) |ni| {
                var sum_nt: f64 = 0;
                var sum_nn: f64 = 0;
                for (0..K) |kk| {
                    const xv: f64 = qs.bf16ToF32(xs[mi * K + kk]);
                    sum_nt += @abs(xv * @as(f64, qs.bf16ToF32(w_nt_s[ni * K + kk])));
                    sum_nn += @abs(xv * @as(f64, qs.bf16ToF32(w_nn_s[kk * N + ni])));
                }
                const idx = mi * N + ni;
                try expectBf16Near(ref_nt[idx], y_nt.hostSlice(u16).?[idx], @floatCast(gK * sum_nt), BF16_2ULP_REL);
                try expectBf16Near(ref_nn[idx], y_nn.hostSlice(u16).?[idx], @floatCast(gK * sum_nn), BF16_2ULP_REL);
            }
        }
        try case.finish();
    }
}

test "gpu: L1.4 quickllm.llm.Step.rope parity vs llm_ref (bf16/f32, neox/traditional, partial dims)" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const LS = test_operands.LayoutSpec;
    std.debug.print("[L1.4 Step.rope] chip={s} arch={s}\n", .{ ctx.dev.info.name(), ctx.dev.info.archName() });

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6677_8899 });
    defer case.deinit();
    var scratch = try case.stepScratch(8 * 1024 * 1024);
    defer scratch.deinit();

    // Multi-batch, distinct dims (B=2, H=3, S=5, D=72 tail + partial rope dims).
    const d = try case.dims(.{ .B = 2, .H = 3, .S = 5, .D = 72 });
    const B: usize = @intCast(d.B);
    const H: usize = @intCast(d.H);
    const S: usize = @intCast(d.S);
    const D: usize = @intCast(d.D);
    const total = B * H * S * D;
    const log_theta: f64 = @log(@as(f64, 10000.0));

    const ref_y = try std.testing.allocator.alloc(u16, total);
    defer std.testing.allocator.free(ref_y);

    for ([_]bool{ false, true }) |traditional| {
        for ([_]u32{ 64, 32 }) |dims| {
            // 1. Dense Step.rope path.
            const x = try case.input("x_bf", .bfloat16, &.{ d.B, d.H, d.S, d.D }, .{ .layout = .packed_no_contract });
            var step = try quickllm.llm.Step.begin(&ctx, &scratch);
            const y = try step.rope(x.tensor, .{ .dims = dims, .offset = 5, .traditional = traditional });
            try step.submit();
            _ = try step.wait();

            // 2. Direct ops.rope on padded `.inner_unit` x (pins b*x_sb + h*x_sh + s*x_ss in `ops_norm_reduce_core.qkh.hpp`).
            const x_pad = try case.input("x_bf_pad", .bfloat16, &.{ d.B, d.H, d.S, d.D }, .{
                .layout = LS.fromContract(qs.ops.rope_contract, .x, .metal_fast_bf16),
                .set = .{ .literal_u16 = try x.logical(u16) },
            });
            const y_pad = try case.output("y_bf_pad", .bfloat16, &.{ d.B, d.H, d.S, d.D }, .{
                .layout = LS.fromContract(qs.ops.rope_contract, .out, .metal_fast_bf16),
            });
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ops.rope(ctx.dev, &ctx.pipelines, &enc, x_pad.tensor, y_pad.tensor, dims, traditional, 10000.0, 1.0, 5, .fast_lossless);
            enc.end();
            _ = try cb.commitAndWait();

            const x_l = try x.logical(u16);
            try ref.rope(u16, x_l, ref_y, B, H, S, D, .{ .dims = dims, .offset = 5, .traditional = traditional });
            // Exact 0-ULP bit compare against the f64 host reference (kills truncating bf16 store mutants).
            try y_pad.expectEqual(u16, ref_y);
            // Step.rope output must be 0-ULP identical to direct ops.rope on the same logical values.
            try std.testing.expectEqualSlices(u16, try y_pad.logical(u16), y.hostSlice(u16).?[0..total]);
        }
    }

    // Partial head-chunk case (B=2, H=12 > h_tile=8, S=6 >= 5 -> chunks 8 + 4) exact 0-ULP vs f64 ref.
    {
        const B_p: usize = 2;
        const H_p: usize = 12;
        const S_p: usize = 6;
        const D_p: usize = 64;
        const tot_p = B_p * H_p * S_p * D_p;
        const xp = try case.input("x_bf_h12", .bfloat16, &.{ @intCast(B_p), @intCast(H_p), @intCast(S_p), @intCast(D_p) }, .{ .layout = .packed_no_contract });
        const yp = try case.output("y_bf_h12", .bfloat16, &.{ @intCast(B_p), @intCast(H_p), @intCast(S_p), @intCast(D_p) }, .{
            .layout = LS.fromContract(qs.ops.rope_contract, .out, .metal_fast_bf16),
        });
        var cbp = try ctx.beginCommandBuffer(true);
        var encp = try cbp.beginCompute();
        try qs.ops.rope(ctx.dev, &ctx.pipelines, &encp, xp.tensor, yp.tensor, 64, false, 10000.0, 1.0, 13, .fast_lossless);
        encp.end();
        _ = try cbp.commitAndWait();

        const ref_p = try std.testing.allocator.alloc(u16, tot_p);
        defer std.testing.allocator.free(ref_p);
        try ref.rope(u16, try xp.logical(u16), ref_p, B_p, H_p, S_p, D_p, .{ .dims = 64, .offset = 13, .traditional = false });
        try yp.expectEqual(u16, ref_p);
    }

    // f32 rope: both dense Step.rope and direct padded ops.rope (`ops_norm_reduce_core.qkh.hpp`).
    const xf = try case.input("x_f32", .float32, &.{ d.B, d.H, d.S, d.D }, .{ .layout = .packed_no_contract });
    var sf = try quickllm.llm.Step.begin(&ctx, &scratch);
    const yf = try sf.rope(xf.tensor, .{ .dims = 32, .offset = 7, .traditional = false });
    try sf.submit();
    _ = try sf.wait();

    const xf_pad = try case.input("x_f32_pad", .float32, &.{ d.B, d.H, d.S, d.D }, .{
        .layout = LS.fromContract(qs.ops.rope_contract, .x, .metal_f32),
        .set = .{ .literal_f32 = try xf.logical(f32) },
    });
    const yf_pad = try case.output("y_f32_pad", .float32, &.{ d.B, d.H, d.S, d.D }, .{
        .layout = LS.fromContract(qs.ops.rope_contract, .out, .metal_f32),
    });
    var cbf = try ctx.beginCommandBuffer(true);
    var encf = try cbf.beginCompute();
    try qs.ops.rope(ctx.dev, &ctx.pipelines, &encf, xf_pad.tensor, yf_pad.tensor, 32, false, 10000.0, 1.0, 7, .fast_lossless);
    encf.end();
    _ = try cbf.commitAndWait();

    const xf_l = try xf.logical(f32);
    const ref_yf = try std.testing.allocator.alloc(f32, total);
    defer std.testing.allocator.free(ref_yf);
    const fl_f32 = try std.testing.allocator.alloc(f32, total);
    defer std.testing.allocator.free(fl_f32);
    try ref.rope(f32, xf_l, ref_yf, B, H, S, D, .{ .dims = 32, .offset = 7, .traditional = false });
    for (0..B * H) |bh| {
        for (0..S) |si| {
            const pos_f: f64 = 7.0 + @as(f64, @floatFromInt(si));
            const row_off = (bh * S + si) * D;
            for (0..D) |dd| {
                if (dd >= 32) {
                    fl_f32[row_off + dd] = 0.0;
                } else {
                    const pair_dd: usize = if (dd < 16) dd else dd - 16;
                    const ang: f64 = @abs(pos_f) * @exp(-log_theta * @as(f64, @floatFromInt(2 * pair_dd)) / 32.0);
                    fl_f32[row_off + dd] = test_operands.ropePairFloor(
                        xf_l[row_off + pair_dd],
                        xf_l[row_off + pair_dd + 16],
                        ang,
                    );
                }
            }
        }
    }
    try yf_pad.expectF32Floors(ref_yf, fl_f32, test_operands.MOE_ROUTE_F32_REL);
    try std.testing.expectEqualSlices(f32, try yf_pad.logical(f32), yf.hostSlice(f32).?[0..total]);
    try case.finish();
}

test "gpu: L1.4 ops.kvAppendPairBf16 and quickllm.llm.Step.attention parity vs llm_ref" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_0701 });
    defer case.deinit();
    var scratch = try case.stepScratch(8 * 1024 * 1024);
    defer scratch.deinit();

    // Multi-batch, multi-KV-head GQA with ref_len (2 * S_new = 8) strictly less than CAP (11)
    // so `k_sh = CAP * D != ref_len * D` and `b`/`h` strides are both active.
    const d = try case.dims(.{ .B = 2, .HKV = 3, .HQ = 6, .S_new = 4, .CAP = 11, .SQ = 5, .D = 72 });
    const B: usize = @intCast(d.B);
    const HKV: usize = @intCast(d.HKV);
    const HQ: usize = @intCast(d.HQ);
    const S_new: usize = @intCast(d.S_new);
    const CAP: usize = @intCast(d.CAP);
    const SQ: usize = @intCast(d.SQ);
    const D: usize = @intCast(d.D);

    // `quickllm.llm.Step` enforces dense tensors via `Step.check` (no op_contract), so inputs use `.packed_no_contract`.
    const ck = try case.inout("ck", .bfloat16, &.{ d.B, d.HKV, d.CAP, d.D }, .{
        .layout = .packed_no_contract,
    });
    const cv = try case.inout("cv", .bfloat16, &.{ d.B, d.HKV, d.CAP, d.D }, .{
        .layout = .packed_no_contract,
    });
    const ref_k = try std.testing.allocator.dupe(u16, try ck.logical(u16));
    defer std.testing.allocator.free(ref_k);
    const ref_v = try std.testing.allocator.dupe(u16, try cv.logical(u16));
    defer std.testing.allocator.free(ref_v);

    var ref_len: usize = 0;
    const append_names = [_]struct { kn: []const u8, vn: []const u8 }{
        .{ .kn = "k0", .vn = "v0" },
        .{ .kn = "k1", .vn = "v1" },
    };
    for (append_names) |an| {
        const k = try case.input(an.kn, .bfloat16, &.{ d.B, d.HKV, d.S_new, d.D }, .{
            .layout = .packed_no_contract,
        });
        const v = try case.input(an.vn, .bfloat16, &.{ d.B, d.HKV, d.S_new, d.D }, .{
            .layout = .packed_no_contract,
        });
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.kvAppendPairBf16(ctx.dev, &ctx.pipelines, &enc, k.tensor, v.tensor, ck.tensor, cv.tensor, @intCast(ref_len));
        enc.end();
        _ = try cb.commitAndWait();
        try ref.appendKV(try k.logical(u16), ref_k, B, HKV, S_new, D, CAP, ref_len);
        try ref.appendKV(try v.logical(u16), ref_v, B, HKV, S_new, D, CAP, ref_len);
        ref_len += S_new;
    }
    // kvAppendPairBf16 copies raw BF16 bits: bit-exact + full pad check.
    try ck.expectEqual(u16, ref_k);
    try cv.expectEqual(u16, ref_v);

    // Pack the visible [0..ref_len) KV prefix per (b, hkv) head for `llm_ref.attention`.
    const k_pfx = try std.testing.allocator.alloc(u16, B * HKV * ref_len * D);
    defer std.testing.allocator.free(k_pfx);
    const v_pfx = try std.testing.allocator.alloc(u16, B * HKV * ref_len * D);
    defer std.testing.allocator.free(v_pfx);
    for (0..B * HKV) |bh| {
        @memcpy(k_pfx[bh * ref_len * D ..][0 .. ref_len * D], ref_k[bh * CAP * D ..][0 .. ref_len * D]);
        @memcpy(v_pfx[bh * ref_len * D ..][0 .. ref_len * D], ref_v[bh * CAP * D ..][0 .. ref_len * D]);
    }

    var kv_k_view = ck.tensor;
    var kv_v_view = cv.tensor;
    kv_k_view.shape[2] = @intCast(ref_len);
    kv_v_view.shape[2] = @intCast(ref_len);

    // attention: q [B, HQ, SQ, D], KV prefix of ref_len=8 inside CAP=11; causal and full.
    for ([_]struct { causal: bool, qn: []const u8 }{
        .{ .causal = true, .qn = "q_causal" },
        .{ .causal = false, .qn = "q_full" },
    }) |cfg| {
        const q = try case.input(cfg.qn, .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = .packed_no_contract,
        });
        var step = try quickllm.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        const y = try step.attention(q.tensor, kv_k_view, kv_v_view, .{ .scale = 1.0 / 8.0, .causal = cfg.causal });
        try step.submit();
        _ = try step.wait();

        const ref_y = try std.testing.allocator.alloc(u16, B * HQ * SQ * D);
        defer std.testing.allocator.free(ref_y);
        const offset: u32 = if (cfg.causal) @intCast(ref_len - SQ) else 0;
        const qs_s = try q.logical(u16);
        try ref.attention(qs_s, k_pfx, v_pfx, ref_y, B, HQ, HKV, SQ, ref_len, D, .{
            .scale = 1.0 / 8.0,
            .causal = cfg.causal,
            .causal_offset = offset,
        });
        for (0..B) |bi| {
            for (0..HQ) |hi| {
                for (0..SQ) |si| {
                    for (0..D) |dd| {
                        const floor = denseAttentionFloor(qs_s, k_pfx, v_pfx, HQ, HKV, SQ, ref_len, D, 1.0 / 8.0, cfg.causal, offset, 0, bi, hi, si, dd, false);
                        const idx = ((bi * HQ + hi) * SQ + si) * D + dd;
                        try expectBf16Near(ref_y[idx], y.hostSlice(u16).?[idx], floor, BF16_1ULP_REL);
                    }
                }
            }
        }
    }
    // attention with SQ_F=17 routes to the flash prefill path (SQ >= 16, fast_lossless): causal
    // with len_f=23 < cap_f=29 so physical head stride `cap_f * D_F` differs from `len_f * D_F`
    // and `causal_offset = len_f - SQ_F = 6` is non-zero.
    qs.types.setMathOrder(.fast_lossless);
    defer qs.types.setMathOrder(null);
    const fd = try case.dims(.{ .B = 2, .HKV = 3, .HQ = 6, .SQ_F = 17, .LEN_F = 23, .CAP_F = 29, .D_F = 72 });
    const SQ_F: usize = @intCast(fd.SQ_F);
    const len_f: usize = @intCast(fd.LEN_F);
    const cap_f: usize = @intCast(fd.CAP_F);
    const D_F: usize = @intCast(fd.D_F);
    const fk = try case.input("fk", .bfloat16, &.{ fd.B, fd.HKV, fd.CAP_F, fd.D_F }, .{
        .layout = .packed_no_contract,
    });
    const fv = try case.input("fv", .bfloat16, &.{ fd.B, fd.HKV, fd.CAP_F, fd.D_F }, .{
        .layout = .packed_no_contract,
    });
    const fq = try case.input("fq", .bfloat16, &.{ fd.B, fd.HQ, fd.SQ_F, fd.D_F }, .{
        .layout = .packed_no_contract,
    });
    var fk_view = fk.tensor;
    var fv_view = fv.tensor;
    fk_view.shape[2] = @intCast(len_f);
    fv_view.shape[2] = @intCast(len_f);
    var fstep = try quickllm.llm.Step.begin(&ctx, &scratch);
    defer fstep.deinit();
    const fy = try fstep.attention(fq.tensor, fk_view, fv_view, .{ .scale = 1.0 / 8.0, .causal = true });
    try fstep.submit();
    _ = try fstep.wait();

    const fqs = try fq.logical(u16);
    const fk_full = try fk.logical(u16);
    const fv_full = try fv.logical(u16);
    const fk_pfx = try std.testing.allocator.alloc(u16, B * HKV * len_f * D_F);
    defer std.testing.allocator.free(fk_pfx);
    const fv_pfx = try std.testing.allocator.alloc(u16, B * HKV * len_f * D_F);
    defer std.testing.allocator.free(fv_pfx);
    for (0..B * HKV) |bh| {
        @memcpy(fk_pfx[bh * len_f * D_F ..][0 .. len_f * D_F], fk_full[bh * cap_f * D_F ..][0 .. len_f * D_F]);
        @memcpy(fv_pfx[bh * len_f * D_F ..][0 .. len_f * D_F], fv_full[bh * cap_f * D_F ..][0 .. len_f * D_F]);
    }
    const f_off: u32 = @intCast(len_f - SQ_F);
    const ref_fy = try std.testing.allocator.alloc(u16, B * HQ * SQ_F * D_F);
    defer std.testing.allocator.free(ref_fy);
    try ref.attention(fqs, fk_pfx, fv_pfx, ref_fy, B, HQ, HKV, SQ_F, len_f, D_F, .{
        .scale = 1.0 / 8.0,
        .causal = true,
        .causal_offset = f_off,
    });
    // Flash prefill uses the tiled online-softmax path with exp2 and a different accumulation
    // order across tiles: per-element floor from denseAttentionFloor with bf16_weights=true
    // (dot reassociation, exp2 vs exp, online rescaling, plus 2^-8·max|v| for BF16 softmax
    // weights before P@V) and a 2 BF16 ULP relative bound.
    for (0..B) |bi| {
        for (0..HQ) |hi| {
            for (0..SQ_F) |si| {
                for (0..D_F) |dd| {
                    const floor = denseAttentionFloor(fqs, fk_pfx, fv_pfx, HQ, HKV, SQ_F, len_f, D_F, 1.0 / 8.0, true, f_off, 0, bi, hi, si, dd, true);
                    const idx = ((bi * HQ + hi) * SQ_F + si) * D_F + dd;
                    try expectBf16Near(ref_fy[idx], fy.hostSlice(u16).?[idx], floor, BF16_2ULP_REL);
                }
            }
        }
    }
    // `y` and `fy` are Step-owned scratch tensors (not `case.output`), so the explicit
    // `expectBf16Near` loops above perform the full-element host-reference check; `case.finish()`
    // checks `ck`/`cv` and all input/inout pads.
    try case.finish();
}

test "gpu: L1.4 quickllm.llm.Step.groupedLinear, combine, topK, recurrent parity vs llm_ref" {
    const ref = qs.llm_ref;
    const LS = test_operands.LayoutSpec;
    const step_pack: test_operands.LayoutSpec = .packed_no_contract;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_81f0 });
    defer case.deinit();
    var scratch = try case.stepScratch(4 * 1024 * 1024);
    defer scratch.deinit();
    var rng = test_operands.Rng.init(0x5d9a_81f1);

    // groupedLinear: 2 tokens x 2 routes, K=64, N=8, 3 experts, bf16_nt and q4_g64.
    const d = try case.dimsAllow(.{ .T = 2, .R = 2, .E = 3, .K = 64, .N = 8, .G = 1 }, .{ .one = &.{.G}, .equal = &.{.{ .T, .R }} });
    const T: usize = @intCast(d.T);
    const R: usize = @intCast(d.R);
    const E: usize = @intCast(d.E);
    const K: usize = @intCast(d.K);
    const N: usize = @intCast(d.N);

    const x = try case.input("x", .bfloat16, &.{ d.T, d.K }, .{ .layout = step_pack });
    const wb = try case.input("wb", .bfloat16, &.{ d.E, d.N, d.K }, .{ .layout = step_pack });

    const codes_h = try std.testing.allocator.alloc(u32, E * N * (K / 8));
    defer std.testing.allocator.free(codes_h);
    for (codes_h) |*word| word.* = @truncate(rng.nextU64());
    const scales_h = try std.testing.allocator.alloc(u16, E * N * (K / 64));
    defer std.testing.allocator.free(scales_h);
    for (scales_h) |*v| v.* = qs.f32ToBf16(0.05 + (rng.nextUnitF32() + 1.0) * 0.125);
    const biases_h = try std.testing.allocator.alloc(u16, E * N * (K / 64));
    defer std.testing.allocator.free(biases_h);
    for (biases_h) |*v| v.* = qs.f32ToBf16(rng.nextUnitF32() * 0.5);

    const codes = try case.input("codes", .uint32, &.{ d.E, d.N, @intCast(K / 8) }, .{ .layout = step_pack, .set = .{ .literal_u32 = codes_h } });
    const scales = try case.input("scales", .bfloat16, &.{ d.E, d.N, @intCast(K / 64) }, .{ .layout = step_pack, .set = .{ .literal_u16 = scales_h } });
    const biases = try case.input("biases", .bfloat16, &.{ d.E, d.N, @intCast(K / 64) }, .{ .layout = step_pack, .set = .{ .literal_u16 = biases_h } });

    const ids_vals = [_]i32{ 2, 0, 1, 2 };
    const ids = try case.indices("ids", &.{ d.T, d.R }, .{
        .lo = 0,
        .hi = d.E,
        .layout = step_pack,
        .map = .{ .literal = &ids_vals },
    });
    const wts_vals = [_]f32{ 0.25, 0.75, 0.5, 0.5 };
    const wts = try case.input("wts", .float32, &.{ d.T, d.R }, .{
        .layout = step_pack,
        .set = .{ .literal_f32 = &wts_vals },
    });

    var sg = try quickllm.llm.Step.begin(&ctx, &scratch);
    const gy_bf = try sg.groupedLinear(x.tensor, .{ .format = .bf16_nt, .weight = wb.tensor }, ids.tensor);
    const gy_q4 = try sg.groupedLinear(x.tensor, .{ .format = .q4_g64_affine, .weight = codes.tensor, .scales = scales.tensor, .biases = biases.tensor }, ids.tensor);
    const cy = try sg.combine(gy_bf, wts.tensor);
    try sg.submit();
    _ = try sg.wait();

    const x_s = try x.logical(u16);
    const wb_s = try wb.logical(u16);
    const ref_bf = try std.testing.allocator.alloc(u16, T * R * N);
    defer std.testing.allocator.free(ref_bf);
    const ref_q4 = try std.testing.allocator.alloc(u16, T * R * N);
    defer std.testing.allocator.free(ref_q4);
    try ref.groupedLinear(x_s, .{ .format = .bf16_nt, .weight = wb_s }, &ids_vals, ref_bf, T, R, K, N, null);
    try ref.groupedLinear(x_s, .{ .format = .q4_g64_affine, .codes = codes_h, .scales = scales_h, .biases = biases_h }, &ids_vals, ref_q4, T, R, K, N, null);
    const gK: f64 = @as(f64, fp32Gamma(K));
    const gR: f64 = @as(f64, fp32Gamma(R));
    const fl_bf = try std.testing.allocator.alloc(f32, T * R * N);
    defer std.testing.allocator.free(fl_bf);
    for (0..T) |ti| {
        for (0..R) |ri| {
            const mi = ti * R + ri;
            const e_idx: usize = @intCast(ids_vals[mi]);
            const xs = x_s[ti * K ..][0..K];
            const w_e = wb_s[e_idx * N * K ..][0 .. N * K];
            const c_e = codes_h[e_idx * N * (K / 8) ..][0 .. N * (K / 8)];
            const s_e = scales_h[e_idx * N * (K / 64) ..][0 .. N * (K / 64)];
            const b_e = biases_h[e_idx * N * (K / 64) ..][0 .. N * (K / 64)];
            for (0..N) |ni| {
                var sum_bf: f64 = 0;
                var sum_q4: f64 = 0;
                for (0..K) |kk| {
                    const xv: f64 = qs.bf16ToF32(xs[kk]);
                    sum_bf += @abs(xv * @as(f64, qs.bf16ToF32(w_e[ni * K + kk])));
                    const word = c_e[ni * (K / 8) + kk / 8];
                    const qv: f64 = @floatFromInt((word >> @intCast((kk % 8) * 4)) & 0xF);
                    sum_q4 += @abs(xv * (qv * @as(f64, qs.bf16ToF32(s_e[ni * (K / 64) + kk / 64])) + @as(f64, qs.bf16ToF32(b_e[ni * (K / 64) + kk / 64]))));
                }
                const idx = mi * N + ni;
                fl_bf[idx] = @floatCast(gK * sum_bf);
                try expectBf16Near(ref_bf[idx], gy_bf.hostSlice(u16).?[idx], fl_bf[idx], BF16_2ULP_REL);
                try expectBf16Near(ref_q4[idx], gy_q4.hostSlice(u16).?[idx], @floatCast(gK * sum_q4), BF16_2ULP_REL);
            }
        }
    }
    const ref_c = try std.testing.allocator.alloc(u16, T * N);
    defer std.testing.allocator.free(ref_c);
    try ref.combine(gy_bf.hostSlice(u16).?, &wts_vals, ref_c, T, R, N);
    for (0..T) |ti| {
        for (0..N) |ni| {
            var sum_abs: f64 = 0;
            for (0..R) |ri| {
                sum_abs += @abs(@as(f64, qs.bf16ToF32(gy_bf.hostSlice(u16).?[(ti * R + ri) * N + ni])) * wts_vals[ti * R + ri]);
            }
            try expectBf16Near(ref_c[ti * N + ni], cy.hostSlice(u16).?[ti * N + ni], @floatCast(gR * sum_abs), BF16_1ULP_REL);
        }
    }

    // Projection reassociation floor γ_K·Σ|x·w| per output (gather kernels sum K across 8 lanes);
    // combine is a route-order FMA chain of R terms, floor γ_R·Σ|w·x|.
    const out_g = try case.output("out_g", .bfloat16, &.{ d.T, d.R, d.N }, .{ .layout = LS.fromContract(qs.ext.llm.grouped_contract, .out, .metal_bf16) });
    const out_c = try case.output("out_c", .bfloat16, &.{ d.T, d.N }, .{ .layout = LS.fromContract(qs.ext.llm.combine_contract, .out, .metal) });
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ext.llm.dispatchGrouped(ctx.dev, &ctx.pipelines, &enc, x.tensor, .{ .format = .bf16_nt, .weight = wb.tensor }, ids.tensor, out_g.tensor);
    try qs.ext.llm.dispatchCombine(ctx.dev, &ctx.pipelines, &enc, out_g.tensor, wts.tensor, out_c.tensor);
    enc.end();
    _ = try cb.commitAndWait();
    try out_g.expectBf16Floors(ref_bf, fl_bf, BF16_2ULP_REL);
    const fl_c = try std.testing.allocator.alloc(f32, T * N);
    defer std.testing.allocator.free(fl_c);
    const out_g_s = try out_g.logical(u16);
    for (0..T) |ti| {
        for (0..N) |ni| {
            var sum_abs: f64 = 0;
            for (0..R) |ri| {
                sum_abs += @abs(@as(f64, qs.bf16ToF32(out_g_s[(ti * R + ri) * N + ni])) * wts_vals[ti * R + ri]);
            }
            fl_c[ti * N + ni] = @floatCast(gR * sum_abs);
        }
    }
    try out_c.expectBf16Floors(ref_c, fl_c, BF16_1ULP_REL);

    // topK: softmax, and sigmoid+bias renorm=false, E=50 (tail, > 32).
    const dt = try case.dims(.{ .M = 2, .ET = 50, .KT = 4 });
    const M: usize = @intCast(dt.M);
    const ET: usize = @intCast(dt.ET);
    const KT: u32 = @intCast(dt.KT);
    const logits = try case.input("logits", .bfloat16, &.{ dt.M, dt.ET }, .{ .layout = step_pack });
    const bias = try case.input("bias", .float32, &.{dt.ET}, .{ .layout = step_pack });
    var st = try quickllm.llm.Step.begin(&ctx, &scratch);
    const routes_soft = try st.topK(logits.tensor, null, .{ .top_k = KT });
    const routes_sig = try st.topK(logits.tensor, bias.tensor, .{ .top_k = KT, .use_sigmoid = true, .renorm = false, .route_scale = 1.25 });
    try st.submit();
    _ = try st.wait();
    const logits_s = try logits.logical(u16);
    const bias_s = try bias.logical(f32);
    var ref_ids: [2 * 4]i32 = undefined;
    var ref_w: [2 * 4]f32 = undefined;
    try ref.moeRouteTopK(logits_s, null, &ref_ids, &ref_w, M, ET, .{ .top_k = KT });
    try std.testing.expectEqualSlices(i32, &ref_ids, routes_soft.ids.hostSlice(i32).?);
    // Softmax probabilities: sum/exp reassociation gives ≤ (2γ_ET + 8u + 2u) relative error,
    // weights ≥ 0 and scale multiplicatively, so the additive floor is 0.
    const route_rel: f32 = @floatCast(2.0 * @as(f64, fp32Gamma(ET)) + 10.0 * FP32_U);
    for (ref_w, routes_soft.weights.hostSlice(f32).?) |e, g| try expectF32Near(e, g, 0, route_rel);
    var ref_ids2: [2 * 4]i32 = undefined;
    var ref_w2: [2 * 4]f32 = undefined;
    try ref.moeRouteTopK(logits_s, bias_s, &ref_ids2, &ref_w2, M, ET, .{ .top_k = KT, .use_sigmoid = true, .renorm = false, .route_scale = 1.25 });
    try std.testing.expectEqualSlices(i32, &ref_ids2, routes_sig.ids.hostSlice(i32).?);
    for (ref_w2, routes_sig.weights.hostSlice(f32).?) |e, g| try expectF32Near(e, g, 0, route_rel);

    try case.finish();

    // recurrent (gdnStep): 2 seeded steps with RB=2, RH=3, RDK=33 (odd tail), RDV=36.
    {
        var rcase = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_2401 });
        defer rcase.deinit();
        var rscratch = try rcase.stepScratch(4 * 1024 * 1024);
        defer rscratch.deinit();
        const rd = try rcase.dims(.{ .RB = 2, .RH = 3, .RDK = 33, .RDV = 36 });
        const RB: usize = @intCast(rd.RB);
        const RH: usize = @intCast(rd.RH);
        const RDK: usize = @intCast(rd.RDK);
        const RDV: usize = @intCast(rd.RDV);

        const state = try rcase.inout("state", .float32, &.{ rd.RB, rd.RH, rd.RDV, rd.RDK }, .{ .layout = step_pack });
        const ref_state = try std.testing.allocator.dupe(f32, try state.logical(f32));
        defer std.testing.allocator.free(ref_state);
        const state_err = try std.testing.allocator.alloc(f64, RB * RH * RDV * RDK);
        defer std.testing.allocator.free(state_err);
        @memset(state_err, 0.0);
        const ref_out = try std.testing.allocator.alloc(u16, RB * RH * RDV);
        defer std.testing.allocator.free(ref_out);
        const r_out_floors = try std.testing.allocator.alloc(f32, RB * RH * RDV);
        defer std.testing.allocator.free(r_out_floors);
        const r_state_floors = try std.testing.allocator.alloc(f32, RB * RH * RDV * RDK);
        defer std.testing.allocator.free(r_state_floors);

        var scalar_rng = test_operands.Rng.init(0x5d9a_2402);
        const r_tags = [_]struct { qn: []const u8, kn: []const u8, vn: []const u8, dn: []const u8, bn: []const u8 }{
            .{ .qn = "rq0", .kn = "rk0", .vn = "rv0", .dn = "rd0", .bn = "rb0" },
            .{ .qn = "rq1", .kn = "rk1", .vn = "rv1", .dn = "rd1", .bn = "rb1" },
        };
        for (r_tags) |rt| {
            const q = try rcase.input(rt.qn, .bfloat16, &.{ rd.RB, rd.RH, rd.RDK }, .{ .layout = step_pack });
            const k = try rcase.input(rt.kn, .bfloat16, &.{ rd.RB, rd.RH, rd.RDK }, .{ .layout = step_pack });
            const v = try rcase.input(rt.vn, .bfloat16, &.{ rd.RB, rd.RH, rd.RDV }, .{ .layout = step_pack });
            var dec_vals: [6]f32 = undefined;
            var beta_vals: [6]f32 = undefined;
            for (&dec_vals, &beta_vals) |*dv, *bv| {
                dv.* = 0.30 + (scalar_rng.nextUnitF32() + 1.0) * 0.325;
                bv.* = 0.10 + (scalar_rng.nextUnitF32() + 1.0) * 0.40;
            }
            const decay = try rcase.input(rt.dn, .float32, &.{ rd.RB, rd.RH }, .{
                .layout = step_pack,
                .set = .{ .literal_f32 = &dec_vals },
            });
            const beta = try rcase.input(rt.bn, .float32, &.{ rd.RB, rd.RH }, .{
                .layout = step_pack,
                .set = .{ .literal_f32 = &beta_vals },
            });
            var sr = try quickllm.llm.Step.begin(&ctx, &rscratch);
            defer sr.deinit();
            const yr = try sr.recurrent(q.tensor, k.tensor, v.tensor, decay.tensor, beta.tensor, state.tensor);
            try sr.submit();
            _ = try sr.wait();

            const pre_state = try std.testing.allocator.dupe(f32, ref_state);
            defer std.testing.allocator.free(pre_state);
            const q_s = try q.logical(u16);
            const k_s = try k.logical(u16);
            const v_s = try v.logical(u16);
            const dec_s = try decay.logical(f32);
            const beta_s = try beta.logical(f32);
            try ref.gdnStep(q_s, k_s, v_s, dec_s, beta_s, ref_state, ref_out, RB, RH, RDK, RDV);
            test_operands.gdnStepFloors(q_s, k_s, v_s, dec_s, beta_s, pre_state, state_err, r_out_floors, r_state_floors, RB, RH, RDK, RDV);

            const yr_s = yr.hostSlice(u16).?;
            for (ref_out, yr_s, r_out_floors) |eo, go, fl| {
                try expectBf16Near(eo, go, fl, BF16_1ULP_REL);
            }
            try state.expectF32Floors(ref_state, r_state_floors, 0.0);
        }
        try rcase.finish();
    }
}
