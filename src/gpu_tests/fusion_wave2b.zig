//! Live Apple Silicon Metal + NAX GPU parity tests for Wave 2B composable KGDAG model ops.
//! Covers ALL remaining 23 Wave 2B KGDAG graphs across 4 families (bringing Wave 2A + 2B to
//! 50 graphs covering 52/52 = 100% of legacy `gpu_ops.zig` helpers plus deterministic zero-atomic
//! `MoeWeightedGatherReduce` with ZERO standalone kernels):
//! - Family 4: Split / Norm / RoPE / MLA-Pack (`StridedLayoutCore`, `RowNormQuantCore`, `RopeSplitCore` — 11 graphs)
//! - Family 5: MoE Router / CSR Pack / Weighted Scatter / Grouped-Linear / Weighted Gather-Reduce (`MoeRouterScatterCore` — 5 graphs)
//! - Family 6: Causal Conv1D / Block-Pool / 2x Compress / Masked SDPA / Chunked MLA (`SeqPoolConvAttnCore` — 6 graphs)
//! - Family 7: Table Gather & Quantized Lookup-Gate (`TableLookupGateCore` + HINT4XL — 1 graph)

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_support").test_operands;
const kg_fusion = @import("quickgroup_fusion");
const fusion_gen = @import("qs_fusion_generated");
const common = @import("qs_test_support").gpu_common;

const requireNax = common.requireNax;
const wave2b = kg_fusion.wave2b_ops.Dispatcher(fusion_gen);
const ref = kg_fusion.wave2b_ops.cpu_ref;

fn rngUniform(rng: *test_operands.Rng, lo: f32, hi: f32) f32 {
    const unit = (rng.nextUnitF32() + 1.0) * 0.5;
    return lo + (hi - lo) * unit;
}

fn fillRandBf16(buf: []u16, rng: *test_operands.Rng, lo: f32, hi: f32) void {
    for (buf) |*v| v.* = qs.f32ToBf16(rngUniform(rng, lo, hi));
}

fn fillRandF32(buf: []f32, rng: *test_operands.Rng, lo: f32, hi: f32) void {
    for (buf) |*v| v.* = rngUniform(rng, lo, hi);
}

test "gpu: wave2 family4 Split/Norm/RoPE/MLA-Pack parity (11 KGDAG graphs)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "wave2 family4 Split/Norm/RoPE/MLA-Pack parity");

    // Precompile all 23 Wave 2B generated pipelines cleanly up front (verifies zero JIT errors).
    try wave2b.precompileAll(&ctx);

    var rng = test_operands.Rng.init(0x2B04_F404);
    const a = std.testing.allocator;

    // 1. ds41_split_kv (both non-overlapping in_stride = kvr + dr AND shared-tail in_stride = kvr).
    {
        const m_rows: usize = 7;
        const kvr: usize = 64;
        const dr: usize = 16;
        const stride_full = kvr + dr;

        const h_full = try a.alloc(u16, m_rows * stride_full);
        defer a.free(h_full);
        const h_shared = try a.alloc(u16, m_rows * kvr);
        defer a.free(h_shared);
        fillRandBf16(h_full, &rng, -5.0, 5.0);
        fillRandBf16(h_shared, &rng, -5.0, 5.0);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2B04_0001 });
        defer case.deinit();
        const op_full = try case.input("full", .bfloat16, &.{ @intCast(m_rows), @intCast(stride_full) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_full },
        });
        const op_shared = try case.input("shared", .bfloat16, &.{ @intCast(m_rows), @intCast(kvr) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_shared },
        });
        const out_kv1 = try case.output("out_kv1", .bfloat16, &.{ @intCast(m_rows), @intCast(kvr) }, .{ .layout = .packed_no_contract });
        const out_pe1 = try case.output("out_pe1", .bfloat16, &.{ @intCast(m_rows), @intCast(dr) }, .{ .layout = .packed_no_contract });
        const out_kv2 = try case.output("out_kv2", .bfloat16, &.{ @intCast(m_rows), @intCast(kvr) }, .{ .layout = .packed_no_contract });
        const out_pe2 = try case.output("out_pe2", .bfloat16, &.{ @intCast(m_rows), @intCast(dr) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2b.encodeDs41SplitKv(&ctx, &enc, op_full.tensor, out_kv1.tensor, out_pe1.tensor, @intCast(m_rows), @intCast(kvr), @intCast(dr), @intCast(stride_full));
        try wave2b.encodeDs41SplitKv(&ctx, &enc, op_shared.tensor, out_kv2.tensor, out_pe2.tensor, @intCast(m_rows), @intCast(kvr), @intCast(dr), @intCast(kvr));
        enc.end();
        _ = try cb.commitAndWait();

        const want_kv = try a.alloc(u16, m_rows * kvr);
        defer a.free(want_kv);
        const want_pe = try a.alloc(u16, m_rows * dr);
        defer a.free(want_pe);

        ref.ds41SplitKv(h_full, want_kv, want_pe, m_rows, kvr, dr, stride_full);
        try out_kv1.expectEqual(u16, want_kv);
        try out_pe1.expectEqual(u16, want_pe);

        ref.ds41SplitKv(h_shared, want_kv, want_pe, m_rows, kvr, dr, kvr);
        try out_kv2.expectEqual(u16, want_kv);
        try out_pe2.expectEqual(u16, want_pe);
        try case.finish();
    }

    // 2. ds41_pack_q_mla + 3. ds41_pack_kv_mla + 4. ds41_unpack_o_mla.
    {
        const m_tot: usize = 9;
        const h_cnt: usize = 6;
        const l_b: usize = 4;
        const row_off: usize = 3;
        const kv_len: usize = 11;
        const kvr: usize = 48;
        const dr: usize = 16;
        const dk = kvr + dr;

        const h_qa = try a.alloc(u16, m_tot * h_cnt * kvr);
        defer a.free(h_qa);
        const h_qp = try a.alloc(u16, m_tot * h_cnt * dr);
        defer a.free(h_qp);
        const h_kv = try a.alloc(u16, kv_len * kvr);
        defer a.free(h_kv);
        const h_pe = try a.alloc(u16, kv_len * dr);
        defer a.free(h_pe);
        fillRandBf16(h_qa, &rng, -4.0, 4.0);
        fillRandBf16(h_qp, &rng, -4.0, 4.0);
        fillRandBf16(h_kv, &rng, -4.0, 4.0);
        fillRandBf16(h_pe, &rng, -4.0, 4.0);
        const init_olat = try a.alloc(u16, m_tot * h_cnt * kvr);
        defer a.free(init_olat);
        @memset(init_olat, 0x3C00);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2B04_0002 });
        defer case.deinit();
        const op_qa = try case.input("qa", .bfloat16, &.{ @intCast(m_tot), @intCast(h_cnt), @intCast(kvr) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_qa },
        });
        const op_qp = try case.input("qp", .bfloat16, &.{ @intCast(m_tot), @intCast(h_cnt), @intCast(dr) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_qp },
        });
        const op_kv = try case.input("kv", .bfloat16, &.{ @intCast(kv_len), @intCast(kvr) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_kv },
        });
        const op_pe = try case.input("pe", .bfloat16, &.{ @intCast(kv_len), @intCast(dr) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_pe },
        });
        const out_qmla = try case.output("out_qmla", .bfloat16, &.{ @intCast(h_cnt), @intCast(l_b), @intCast(dk) }, .{ .layout = .packed_no_contract });
        const out_kmla = try case.output("out_kmla", .bfloat16, &.{ @intCast(kv_len), @intCast(dk) }, .{ .layout = .packed_no_contract });
        const out_vmla = try case.output("out_vmla", .bfloat16, &.{ @intCast(kv_len), @intCast(dk) }, .{ .layout = .packed_no_contract });
        const out_olat = try case.inout("out_olat", .bfloat16, &.{ @intCast(m_tot), @intCast(h_cnt), @intCast(kvr) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = init_olat },
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2b.encodeDs41PackQMla(&ctx, &enc, op_qa.tensor, op_qp.tensor, out_qmla.tensor, @intCast(h_cnt), @intCast(l_b), @intCast(row_off), @intCast(kvr), @intCast(dr));
        try wave2b.encodeDs41PackKvMla(&ctx, &enc, op_kv.tensor, op_pe.tensor, out_kmla.tensor, out_vmla.tensor, @intCast(kv_len), @intCast(kvr), @intCast(dr));
        try wave2b.encodeDs41UnpackOMla(&ctx, &enc, out_qmla.tensor, out_olat.tensor, @intCast(h_cnt), @intCast(l_b), @intCast(row_off), @intCast(kvr), @intCast(dk));
        enc.end();
        _ = try cb.commitAndWait();

        const want_qmla = try a.alloc(u16, h_cnt * l_b * dk);
        defer a.free(want_qmla);
        const want_kmla = try a.alloc(u16, kv_len * dk);
        defer a.free(want_kmla);
        const want_vmla = try a.alloc(u16, kv_len * dk);
        defer a.free(want_vmla);
        const want_olat = try a.alloc(u16, m_tot * h_cnt * kvr);
        defer a.free(want_olat);
        @memset(want_olat, 0x3C00);

        ref.ds41PackQMla(h_qa, h_qp, want_qmla, h_cnt, l_b, row_off, kvr, dr);
        ref.ds41PackKvMla(h_kv, h_pe, want_kmla, want_vmla, kv_len, kvr, dr);
        ref.ds41UnpackOMla(want_qmla, want_olat, h_cnt, l_b, row_off, kvr, dk);

        try out_qmla.expectEqual(u16, want_qmla);
        try out_kmla.expectEqual(u16, want_kmla);
        try out_vmla.expectEqual(u16, want_vmla);
        try out_olat.expectEqual(u16, want_olat);
        try case.finish();
    }

    // 5. q4_attn_gate_mul_h256_rot_bf16.
    {
        const h_cnt: usize = 5;
        const m_rows: usize = 7;
        const total = h_cnt * m_rows * 256;

        const h_attn = try a.alloc(u16, total);
        defer a.free(h_attn);
        const h_gate = try a.alloc(u16, total);
        defer a.free(h_gate);
        fillRandBf16(h_attn, &rng, -3.0, 3.0);
        fillRandBf16(h_gate, &rng, -5.0, 5.0);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2B04_0005 });
        defer case.deinit();
        const op_attn = try case.input("attn", .bfloat16, &.{ @intCast(h_cnt), @intCast(m_rows), 256 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_attn },
        });
        const op_gate = try case.input("gate", .bfloat16, &.{ @intCast(m_rows), @intCast(h_cnt * 256) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_gate },
        });
        const out_rot = try case.output("out_rot", .bfloat16, &.{ @intCast(m_rows), @intCast(h_cnt * 256) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2b.encodeAttnGateMulH256RotBf16(&ctx, &enc, op_attn.tensor, op_gate.tensor, out_rot.tensor, @intCast(h_cnt), @intCast(m_rows));
        enc.end();
        _ = try cb.commitAndWait();

        const want = try a.alloc(u16, total);
        defer a.free(want);
        ref.attnGateMulH256RotBf16(h_attn, h_gate, want, h_cnt, m_rows);
        try out_rot.expectUlp(u16, want, 1);
        try case.finish();
    }

    // 6. q4_qsa_split_idx_qk + 7. q4_qsa_split_q_gate_norm + 8. q4_gdn_hf_split_qk_norm_v + 9. q4_ple_hf_gate_norm.
    {
        const s_len: usize = 5;
        const eps: f32 = 1e-6;

        // 6. q4_qsa_split_idx_qk
        const h_idx: usize = 4;
        const d_idx: usize = 128;
        const h_idx_in = try a.alloc(u16, s_len * (h_idx + 1) * d_idx);
        defer a.free(h_idx_in);
        const h_qn = try a.alloc(u16, d_idx);
        defer a.free(h_qn);
        const h_kn = try a.alloc(u16, d_idx);
        defer a.free(h_kn);
        fillRandBf16(h_idx_in, &rng, -3.0, 3.0);
        fillRandBf16(h_qn, &rng, 0.5, 1.5);
        fillRandBf16(h_kn, &rng, 0.5, 1.5);

        // 7. q4_qsa_split_q_gate_norm
        const hq: usize = 6;
        const d_head: usize = 128;
        const h_qproj = try a.alloc(u16, s_len * hq * 2 * d_head);
        defer a.free(h_qproj);
        fillRandBf16(h_qproj, &rng, -3.0, 3.0);

        // 8. q4_gdn_hf_split_qk_norm_v (distinct dk != dv)
        const hk: usize = 4;
        const hv: usize = 6;
        const dk: usize = 96;
        const dv: usize = 128;
        const conv_dim = 2 * hk * dk + hv * dv;
        const h_conv = try a.alloc(u16, s_len * conv_dim);
        defer a.free(h_conv);
        fillRandBf16(h_conv, &rng, -3.0, 3.0);

        // 9. q4_ple_hf_gate_norm (hidden > 256 to exercise multi-stride 8-warp reduction)
        const hc: usize = 4;
        const hidden: usize = 389;
        const h_kr = try a.alloc(u16, s_len * hc * hidden);
        defer a.free(h_kr);
        const h_vi = try a.alloc(u16, s_len * hidden);
        defer a.free(h_vi);
        const h_si = try a.alloc(u16, s_len * hc * hidden);
        defer a.free(h_si);
        const h_nk = try a.alloc(u16, hc * hidden);
        defer a.free(h_nk);
        const h_nq = try a.alloc(u16, hc * hidden);
        defer a.free(h_nq);
        const h_nc = try a.alloc(u16, hc * hidden);
        defer a.free(h_nc);
        fillRandBf16(h_kr, &rng, -2.5, 2.5);
        fillRandBf16(h_vi, &rng, -2.5, 2.5);
        fillRandBf16(h_si, &rng, -2.5, 2.5);
        fillRandBf16(h_nk, &rng, 0.5, 1.5);
        fillRandBf16(h_nq, &rng, 0.5, 1.5);
        fillRandBf16(h_nc, &rng, 0.5, 1.5);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2B04_0006 });
        defer case.deinit();
        const op_idx = try case.input("idx", .bfloat16, &.{ @intCast(s_len), @intCast((h_idx + 1) * d_idx) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_idx_in },
        });
        const op_qn = try case.input("qn", .bfloat16, &.{@intCast(d_idx)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_qn },
        });
        const op_kn = try case.input("kn", .bfloat16, &.{@intCast(d_idx)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_kn },
        });
        const out_qi = try case.output("out_qi", .bfloat16, &.{ @intCast(h_idx), @intCast(s_len), @intCast(d_idx) }, .{ .layout = .packed_no_contract });
        const out_ki = try case.output("out_ki", .bfloat16, &.{ @intCast(s_len), @intCast(d_idx) }, .{ .layout = .packed_no_contract });

        const op_qproj = try case.input("qproj", .bfloat16, &.{ @intCast(s_len), @intCast(hq * 2 * d_head) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_qproj },
        });
        const out_qb = try case.output("out_qb", .bfloat16, &.{ @intCast(hq), @intCast(s_len), @intCast(d_head) }, .{ .layout = .packed_no_contract });
        const out_gate = try case.output("out_gate", .bfloat16, &.{ @intCast(s_len), @intCast(hq * d_head) }, .{ .layout = .packed_no_contract });

        const op_conv = try case.input("conv", .bfloat16, &.{ @intCast(s_len), @intCast(conv_dim) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_conv },
        });
        const out_gq = try case.output("out_gq", .bfloat16, &.{ @intCast(s_len), @intCast(hk), @intCast(dk) }, .{ .layout = .packed_no_contract });
        const out_gk = try case.output("out_gk", .bfloat16, &.{ @intCast(s_len), @intCast(hk), @intCast(dk) }, .{ .layout = .packed_no_contract });
        const out_gv = try case.output("out_gv", .bfloat16, &.{ @intCast(s_len), @intCast(hv), @intCast(dv) }, .{ .layout = .packed_no_contract });

        const op_kr = try case.input("kr", .bfloat16, &.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_kr },
        });
        const op_vi = try case.input("vi", .bfloat16, &.{ @intCast(s_len), @intCast(hidden) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_vi },
        });
        const op_si = try case.input("si", .bfloat16, &.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_si },
        });
        const op_nk = try case.input("nk", .bfloat16, &.{ @intCast(hc), @intCast(hidden) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_nk },
        });
        const op_nq = try case.input("nq", .bfloat16, &.{ @intCast(hc), @intCast(hidden) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_nq },
        });
        const op_nc = try case.input("nc", .bfloat16, &.{ @intCast(hc), @intCast(hidden) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_nc },
        });
        const out_pgv = try case.output("out_pgv", .bfloat16, &.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .{ .layout = .packed_no_contract });
        const out_pgvn = try case.output("out_pgvn", .bfloat16, &.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2b.encodeQsaSplitIdxQk(&ctx, &enc, op_idx.tensor, op_qn.tensor, op_kn.tensor, out_qi.tensor, out_ki.tensor, @intCast(s_len), @intCast(h_idx), @intCast(d_idx), eps);
        try wave2b.encodeQsaSplitQGateNorm(&ctx, &enc, op_qproj.tensor, op_qn.tensor, out_qb.tensor, out_gate.tensor, @intCast(s_len), @intCast(hq), @intCast(d_head), eps);
        try wave2b.encodeGdnHfSplitQkNormV(&ctx, &enc, op_conv.tensor, out_gq.tensor, out_gk.tensor, out_gv.tensor, @intCast(s_len), @intCast(hk), @intCast(hv), @intCast(dk), @intCast(dv), eps);
        try wave2b.encodePleHfGateNorm(&ctx, &enc, op_kr.tensor, op_vi.tensor, op_si.tensor, op_nk.tensor, op_nq.tensor, op_nc.tensor, out_pgv.tensor, out_pgvn.tensor, @intCast(s_len), @intCast(hc), @intCast(hidden), eps);
        enc.end();
        _ = try cb.commitAndWait();

        const want_qi = try a.alloc(u16, h_idx * s_len * d_idx);
        defer a.free(want_qi);
        const want_ki = try a.alloc(u16, s_len * d_idx);
        defer a.free(want_ki);
        ref.qsaSplitIdxQk(h_idx_in, h_qn, h_kn, want_qi, want_ki, s_len, h_idx, d_idx, eps);
        try out_qi.expectEqual(u16, want_qi);
        try out_ki.expectEqual(u16, want_ki);

        const want_qb = try a.alloc(u16, hq * s_len * d_head);
        defer a.free(want_qb);
        const want_gate = try a.alloc(u16, s_len * hq * d_head);
        defer a.free(want_gate);
        ref.qsaSplitQGateNorm(h_qproj, h_qn, want_qb, want_gate, s_len, hq, d_head, eps);
        try out_qb.expectEqual(u16, want_qb);
        try out_gate.expectEqual(u16, want_gate);

        const want_gq = try a.alloc(u16, s_len * hk * dk);
        defer a.free(want_gq);
        const want_gk = try a.alloc(u16, s_len * hk * dk);
        defer a.free(want_gk);
        const want_gv = try a.alloc(u16, s_len * hv * dv);
        defer a.free(want_gv);
        ref.gdnHfSplitQkNormV(h_conv, want_gq, want_gk, want_gv, s_len, hk, hv, dk, dv, eps);
        try out_gq.expectEqual(u16, want_gq);
        try out_gk.expectEqual(u16, want_gk);
        try out_gv.expectEqual(u16, want_gv);

        const want_pgv = try a.alloc(u16, s_len * hc * hidden);
        defer a.free(want_pgv);
        const want_pgvn = try a.alloc(u16, s_len * hc * hidden);
        defer a.free(want_pgvn);
        ref.pleHfGateNorm(h_kr, h_vi, h_si, h_nk, h_nq, h_nc, want_pgv, want_pgvn, s_len, hc, hidden, eps);
        try out_pgv.expectUlp(u16, want_pgv, 1);
        try out_pgvn.expectUlp(u16, want_pgvn, 1);
        try case.finish();
    }

    // 10. ds41_split_q_yarn_rope (with zero-padded dst_stride > dn) + 11. ds41_yarn_rope_1h (out-of-place AND in-place!).
    {
        const m_rows: usize = 6;
        const h_cnt: usize = 5;
        const dn: usize = 72;
        const dr: usize = 64;
        const dst_stride: usize = 96; // > dn -> verifies trailing zero-fill!
        const half_dr = dr / 2;

        const h_qb = try a.alloc(u16, m_rows * h_cnt * (dn + dr));
        defer a.free(h_qb);
        const h_pos = try a.alloc(u32, m_rows);
        defer a.free(h_pos);
        const h_invf = try a.alloc(f32, half_dr);
        defer a.free(h_invf);
        const h_1h = try a.alloc(u16, m_rows * dr);
        defer a.free(h_1h);

        fillRandBf16(h_qb, &rng, -4.0, 4.0);
        for (h_pos, 0..) |*p, i| p.* = @intCast(i * 13 + 7);
        for (h_invf, 0..) |*f, i| {
            f.* = std.math.pow(f32, 10000.0, -2.0 * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(dr)));
        }
        fillRandBf16(h_1h, &rng, -4.0, 4.0);
        const init_nope = try a.alloc(u16, m_rows * h_cnt * dst_stride);
        defer a.free(init_nope);
        @memset(init_nope, 0x5555);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2B04_0010 });
        defer case.deinit();
        const op_qb = try case.input("qb", .bfloat16, &.{ @intCast(m_rows), @intCast(h_cnt), @intCast(dn + dr) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_qb },
        });
        const op_pos = try case.input("pos", .uint32, &.{@intCast(m_rows)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = h_pos },
        });
        const op_invf = try case.input("invf", .float32, &.{@intCast(half_dr)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = h_invf },
        });
        const op_1h = try case.input("in_1h", .bfloat16, &.{ @intCast(m_rows), @intCast(dr) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_1h },
        });
        const op_1h_ip = try case.inout("in_1h_ip", .bfloat16, &.{ @intCast(m_rows), @intCast(dr) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_1h },
        });
        const out_nope = try case.inout("out_nope", .bfloat16, &.{ @intCast(m_rows), @intCast(h_cnt), @intCast(dst_stride) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = init_nope },
        });
        const out_pe = try case.output("out_pe", .bfloat16, &.{ @intCast(m_rows), @intCast(h_cnt), @intCast(dr) }, .{ .layout = .packed_no_contract });
        const out_1h = try case.output("out_1h", .bfloat16, &.{ @intCast(m_rows), @intCast(dr) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2b.encodeDs41SplitQYarnRope(&ctx, &enc, op_qb.tensor, op_pos.tensor, op_invf.tensor, out_nope.tensor, out_pe.tensor, @intCast(m_rows), @intCast(h_cnt), @intCast(dn), @intCast(dr), @intCast(dst_stride));
        try wave2b.encodeDs41YarnRope1h(&ctx, &enc, op_1h.tensor, op_pos.tensor, op_invf.tensor, out_1h.tensor, @intCast(m_rows), @intCast(dr));
        try wave2b.encodeDs41YarnRope1h(&ctx, &enc, op_1h_ip.tensor, op_pos.tensor, op_invf.tensor, op_1h_ip.tensor, @intCast(m_rows), @intCast(dr));
        enc.end();
        _ = try cb.commitAndWait();

        const want_nope = try a.alloc(u16, m_rows * h_cnt * dst_stride);
        defer a.free(want_nope);
        const want_pe = try a.alloc(u16, m_rows * h_cnt * dr);
        defer a.free(want_pe);
        const want_1h = try a.alloc(u16, m_rows * dr);
        defer a.free(want_1h);

        ref.ds41SplitQYarnRope(h_qb, h_pos, h_invf, want_nope, want_pe, m_rows, h_cnt, dn, dr, dst_stride);
        ref.ds41YarnRope1h(h_1h, h_pos, h_invf, want_1h, m_rows, dr);

        try out_nope.expectEqual(u16, want_nope);
        try out_pe.expectUlp(u16, want_pe, 1);
        try out_1h.expectUlp(u16, want_1h, 1);
        try op_1h_ip.expectUlp(u16, want_1h, 1);
        try case.finish();
    }
}

test "gpu: wave2 family5 MoeRouterScatterCore parity (5 KGDAG graphs + 20/20 zero-atomic determinism)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "wave2 family5 MoeRouterScatterCore parity");

    var rng = test_operands.Rng.init(0x2B05_F505);
    const a = std.testing.allocator;

    // 12. q4_moe_topk_csr_pack (with explicit exact ties to prove deterministic lowest-index-wins).
    {
        const m_rows: usize = 6;
        const n_exp: usize = 32;
        const top_k: usize = 4;
        const tot_assign = m_rows * top_k;

        const p_sl = try a.alloc(u16, m_rows * n_exp);
        defer a.free(p_sl);
        fillRandBf16(p_sl, &rng, 0.01, 0.99);
        // Inject exact tie in row 0 and all-zeros in row 5 (fallback 1/K weights).
        p_sl[3] = qs.f32ToBf16(1.0);
        p_sl[7] = qs.f32ToBf16(1.0);
        p_sl[15] = qs.f32ToBf16(1.0);
        @memset(p_sl[5 * n_exp .. 6 * n_exp], 0);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2B05_0012 });
        defer case.deinit();
        const op_probs = try case.input("probs", .bfloat16, &.{ @intCast(m_rows), @intCast(n_exp) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = p_sl },
        });
        const out_eo = try case.output("out_eo", .uint32, &.{@intCast(n_exp + 1)}, .{ .layout = .packed_no_contract });
        const out_ti = try case.output("out_ti", .uint32, &.{@intCast(tot_assign)}, .{ .layout = .packed_no_contract });
        const out_di = try case.output("out_di", .uint32, &.{@intCast(tot_assign)}, .{ .layout = .packed_no_contract });
        const out_si = try case.output("out_si", .uint32, &.{@intCast(tot_assign)}, .{ .layout = .packed_no_contract });
        const out_rw = try case.output("out_rw", .float32, &.{@intCast(tot_assign)}, .{ .layout = .packed_no_contract });
        const out_tss = try case.output("out_tss", .uint32, &.{ @intCast(m_rows), @intCast(top_k) }, .{ .layout = .packed_no_contract });
        const out_trw = try case.output("out_trw", .float32, &.{ @intCast(m_rows), @intCast(top_k) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2b.encodeQ4MoeTopkCsrPack(&ctx, &enc, op_probs.tensor, out_eo.tensor, out_ti.tensor, out_di.tensor, out_si.tensor, out_rw.tensor, out_tss.tensor, out_trw.tensor, @intCast(m_rows), @intCast(n_exp), @intCast(top_k));
        enc.end();
        _ = try cb.commitAndWait();

        const want_eo = try a.alloc(u32, n_exp + 1);
        defer a.free(want_eo);
        const want_ti = try a.alloc(u32, tot_assign);
        defer a.free(want_ti);
        const want_di = try a.alloc(u32, tot_assign);
        defer a.free(want_di);
        const want_si = try a.alloc(u32, tot_assign);
        defer a.free(want_si);
        const want_rw = try a.alloc(f32, tot_assign);
        defer a.free(want_rw);
        const want_tss = try a.alloc(u32, tot_assign);
        defer a.free(want_tss);
        const want_trw = try a.alloc(f32, tot_assign);
        defer a.free(want_trw);

        ref.q4MoeTopkCsrPack(p_sl, want_eo, want_ti, want_di, want_si, want_rw, want_tss, want_trw, m_rows, n_exp, top_k);
        try out_eo.expectEqual(u32, want_eo);
        try out_ti.expectEqual(u32, want_ti);
        try out_di.expectEqual(u32, want_di);
        try out_si.expectEqual(u32, want_si);
        try out_rw.expectNear(f32, want_rw, 1e-6, 1e-6);
        try out_tss.expectEqual(u32, want_tss);
        try out_trw.expectNear(f32, want_trw, 1e-6, 1e-6);
        try case.finish();
    }

    // 13. ds41_moe_router_csr (ALL 3 scoring modes: sigmoid=0, softmax=1, sqrtsoftplus=2 + bias + group-top-K + NaN guard).
    {
        const m_rows: usize = 5;
        const n_exp: usize = 64;
        const top_k: usize = 6;
        const n_group: usize = 8;
        const topk_group: usize = 4;
        const tot_assign = m_rows * top_k;
        const rsf: f32 = 2.5;

        const l_sl = try a.alloc(u16, m_rows * n_exp);
        defer a.free(l_sl);
        const h_bias = try a.alloc(f32, n_exp);
        defer a.free(h_bias);
        fillRandBf16(l_sl, &rng, -8.0, 4.0);
        // Row 4: all NaNs to prove sentinel guard emits strictly valid unique expert IDs in [0, E)!
        @memset(l_sl[4 * n_exp .. 5 * n_exp], 0x7FC0);
        fillRandF32(h_bias, &rng, -0.5, 0.5);

        const want_eo = try a.alloc(u32, n_exp + 1);
        defer a.free(want_eo);
        const want_ti = try a.alloc(u32, tot_assign);
        defer a.free(want_ti);
        const want_di = try a.alloc(u32, tot_assign);
        defer a.free(want_di);
        const want_si = try a.alloc(u32, tot_assign);
        defer a.free(want_si);
        const want_rw = try a.alloc(f32, tot_assign);
        defer a.free(want_rw);
        const want_tss = try a.alloc(u32, tot_assign);
        defer a.free(want_tss);
        const want_trw = try a.alloc(f32, tot_assign);
        defer a.free(want_trw);

        inline for ([_]u32{ 0, 1, 2 }) |sf| {
            var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2B05_0013 + sf });
            defer case.deinit();
            const op_logits = try case.input("logits", .bfloat16, &.{ @intCast(m_rows), @intCast(n_exp) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = l_sl },
            });
            const op_bias = try case.input("bias", .float32, &.{@intCast(n_exp)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = h_bias },
            });
            const out_eo = try case.output("out_eo", .uint32, &.{@intCast(n_exp + 1)}, .{ .layout = .packed_no_contract });
            const out_ti = try case.output("out_ti", .uint32, &.{@intCast(tot_assign)}, .{ .layout = .packed_no_contract });
            const out_di = try case.output("out_di", .uint32, &.{@intCast(tot_assign)}, .{ .layout = .packed_no_contract });
            const out_si = try case.output("out_si", .uint32, &.{@intCast(tot_assign)}, .{ .layout = .packed_no_contract });
            const out_rw = try case.output("out_rw", .float32, &.{@intCast(tot_assign)}, .{ .layout = .packed_no_contract });
            const out_tss = try case.output("out_tss", .uint32, &.{ @intCast(m_rows), @intCast(top_k) }, .{ .layout = .packed_no_contract });
            const out_trw = try case.output("out_trw", .float32, &.{ @intCast(m_rows), @intCast(top_k) }, .{ .layout = .packed_no_contract });

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try wave2b.encodeDs41MoeRouterCsr(
                &ctx,
                &enc,
                op_logits.tensor,
                op_bias.tensor,
                out_eo.tensor,
                out_ti.tensor,
                out_di.tensor,
                out_si.tensor,
                out_rw.tensor,
                out_tss.tensor,
                out_trw.tensor,
                @intCast(m_rows),
                @intCast(n_exp),
                @intCast(top_k),
                @intCast(n_group),
                @intCast(topk_group),
                sf,
                true,
                true,
                rsf,
            );
            enc.end();
            _ = try cb.commitAndWait();

            ref.ds41MoeRouterCsr(l_sl, h_bias, want_eo, want_ti, want_di, want_si, want_rw, want_tss, want_trw, m_rows, n_exp, top_k, n_group, topk_group, sf, true, rsf);
            try out_eo.expectEqual(u32, want_eo);
            try out_ti.expectEqual(u32, want_ti);
            try out_di.expectEqual(u32, want_di);
            try out_si.expectEqual(u32, want_si);
            try out_rw.expectNear(f32, want_rw, 1e-6, 1e-5);
            try out_tss.expectEqual(u32, want_tss);
            try out_trw.expectNear(f32, want_trw, 1e-6, 1e-5);
            try case.finish();
        }
    }

    // 14. ds41_weighted_scatter_add + 15. ds41_grouped_woa.
    {
        const m_rows: usize = 6;
        const d_dim: usize = 311;
        const tot_assign: usize = 24;

        const h_down = try a.alloc(u16, tot_assign * d_dim);
        defer a.free(h_down);
        const h_si = try a.alloc(u32, tot_assign);
        defer a.free(h_si);
        const h_rw = try a.alloc(f32, tot_assign);
        defer a.free(h_rw);
        fillRandBf16(h_down, &rng, -3.0, 3.0);
        for (h_si, 0..) |*s, i| s.* = @intCast((i * 5 + 1) % m_rows);
        fillRandF32(h_rw, &rng, 0.05, 0.95);

        const og: usize = 4;
        const ol: usize = 8;
        const group_in: usize = 160;
        const h_oh = try a.alloc(u16, m_rows * og * group_in);
        defer a.free(h_oh);
        const h_woa = try a.alloc(u16, og * ol * group_in);
        defer a.free(h_woa);
        fillRandBf16(h_oh, &rng, -2.0, 2.0);
        fillRandBf16(h_woa, &rng, -0.5, 0.5);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2B05_0014 });
        defer case.deinit();
        const op_down = try case.input("down", .bfloat16, &.{ @intCast(tot_assign), @intCast(d_dim) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_down },
        });
        const op_si = try case.input("si", .uint32, &.{@intCast(tot_assign)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = h_si },
        });
        const op_rw = try case.input("rw", .float32, &.{@intCast(tot_assign)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = h_rw },
        });
        const out_sc = try case.output("out_sc", .float32, &.{ @intCast(m_rows), @intCast(d_dim) }, .{ .layout = .packed_no_contract });

        const op_oh = try case.input("oh", .bfloat16, &.{ @intCast(m_rows), @intCast(og), @intCast(group_in) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_oh },
        });
        const op_woa = try case.input("woa", .bfloat16, &.{ @intCast(og), @intCast(ol), @intCast(group_in) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_woa },
        });
        const out_lora = try case.output("out_lora", .bfloat16, &.{ @intCast(m_rows), @intCast(og * ol) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2b.encodeDs41WeightedScatterAdd(&ctx, &enc, op_down.tensor, op_si.tensor, op_rw.tensor, out_sc.tensor, @intCast(m_rows), @intCast(d_dim), @intCast(tot_assign));
        try wave2b.encodeDs41GroupedWoa(&ctx, &enc, op_oh.tensor, op_woa.tensor, out_lora.tensor, @intCast(m_rows), @intCast(og), @intCast(ol), @intCast(group_in));
        enc.end();
        _ = try cb.commitAndWait();

        const want_sc = try a.alloc(f32, m_rows * d_dim);
        defer a.free(want_sc);
        ref.ds41WeightedScatterAdd(h_down, h_si, h_rw, want_sc, m_rows, d_dim, tot_assign);
        try out_sc.expectEqual(f32, want_sc);

        const want_lora = try a.alloc(u16, m_rows * og * ol);
        defer a.free(want_lora);
        ref.ds41GroupedWoa(h_oh, h_woa, want_lora, m_rows, og, ol, group_in);
        try out_lora.expectEqual(u16, want_lora);
        try case.finish();
    }

    // 15b (graph #50): moe_weighted_gather_reduce — deterministic zero-atomic fixed-order rank reduction.
    // Proves 0.00e0 (0-ULP) CPU/GPU parity, end-to-end compatibility with CSR router `tok_sorted_slots` +
    // `tok_route_weights`, and 20/20 0-ULP repeat determinism on Metal.
    {
        const m_rows: usize = 7;
        const n_exp: usize = 32;
        const top_k: usize = 8;
        const d_dim: usize = 311;
        const tot_assign = m_rows * top_k;

        const h_probs = try a.alloc(u16, m_rows * n_exp);
        defer a.free(h_probs);
        fillRandBf16(h_probs, &rng, 0.05, 0.95);
        const h_down = try a.alloc(u16, tot_assign * d_dim);
        defer a.free(h_down);
        fillRandBf16(h_down, &rng, -4.0, 4.0);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2B05_0015 });
        defer case.deinit();
        const op_probs = try case.input("probs", .bfloat16, &.{ @intCast(m_rows), @intCast(n_exp) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_probs },
        });
        const out_eo = try case.scratch("out_eo", .uint32, &.{@intCast(n_exp + 1)}, .{ .layout = .packed_no_contract });
        const out_ti = try case.scratch("out_ti", .uint32, &.{@intCast(tot_assign)}, .{ .layout = .packed_no_contract });
        const out_di = try case.scratch("out_di", .uint32, &.{@intCast(tot_assign)}, .{ .layout = .packed_no_contract });
        const out_si = try case.scratch("out_si", .uint32, &.{@intCast(tot_assign)}, .{ .layout = .packed_no_contract });
        const out_rw = try case.scratch("out_rw", .float32, &.{@intCast(tot_assign)}, .{ .layout = .packed_no_contract });
        const out_tss = try case.output("out_tss", .uint32, &.{ @intCast(m_rows), @intCast(top_k) }, .{ .layout = .packed_no_contract });
        const out_trw = try case.output("out_trw", .float32, &.{ @intCast(m_rows), @intCast(top_k) }, .{ .layout = .packed_no_contract });

        const op_down = try case.input("down", .bfloat16, &.{ @intCast(tot_assign), @intCast(d_dim) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_down },
        });
        const out_gather = try case.output("out_gather", .bfloat16, &.{ @intCast(m_rows), @intCast(d_dim) }, .{ .layout = .packed_no_contract });

        // First run router CSR pack -> tok_sorted_slots + tok_route_weights, then gather-reduce.
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try wave2b.encodeQ4MoeTopkCsrPack(&ctx, &enc, op_probs.tensor, out_eo.tensor, out_ti.tensor, out_di.tensor, out_si.tensor, out_rw.tensor, out_tss.tensor, out_trw.tensor, @intCast(m_rows), @intCast(n_exp), @intCast(top_k));
            try wave2b.encodeMoeWeightedGatherReduce(&ctx, &enc, op_down.tensor, out_tss.tensor, out_trw.tensor, out_gather.tensor, @intCast(m_rows), @intCast(d_dim), @intCast(top_k), @intCast(tot_assign));
            enc.end();
            _ = try cb.commitAndWait();
        }
        try out_tss.checkPads();
        out_tss.checked = true;
        try out_trw.checkPads();
        out_trw.checked = true;

        const want_gather = try a.alloc(u16, m_rows * d_dim);
        defer a.free(want_gather);
        ref.moeWeightedGatherReduce(
            h_down,
            try out_tss.logical(u32),
            try out_trw.logical(f32),
            want_gather,
            m_rows,
            d_dim,
            top_k,
            tot_assign,
        );
        const baseline = try a.dupe(u16, try out_gather.logical(u16));
        defer a.free(baseline);
        // Exact 0.00e0 (0-ULP) parity with CPU oracle.
        try out_gather.expectEqual(u16, want_gather);

        // 20/20 repeat determinism: every run must match baseline bit-for-bit (0-ULP).
        const gather_live: []u16 = @alignCast(std.mem.bytesAsSlice(
            u16,
            out_gather.rawBytes()[out_gather.layout.byte_offset .. out_gather.layout.byte_offset + m_rows * d_dim * 2],
        ));
        for (0..20) |_| {
            @memset(gather_live, 0xDEAD);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try wave2b.encodeMoeWeightedGatherReduce(&ctx, &enc, op_down.tensor, out_tss.tensor, out_trw.tensor, out_gather.tensor, @intCast(m_rows), @intCast(d_dim), @intCast(top_k), @intCast(tot_assign));
            enc.end();
            _ = try cb.commitAndWait();
            try out_gather.expectEqual(u16, baseline);
        }
        try case.finish();
    }
}

test "gpu: wave2 family6 SeqPoolConvAttnCore parity (6 KGDAG graphs)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "wave2 family6 SeqPoolConvAttnCore parity");

    var rng = test_operands.Rng.init(0x2B06_F606);
    const a = std.testing.allocator;

    // 16. q4_gdn_causal_conv1d_silu (both has_prev=false prefill AND has_prev=true decode s_len=1 < k_conv-1).
    {
        const conv_dim: usize = 277;
        const k_conv: usize = 4;
        const state_len = k_conv - 1;
        const s_prefill: usize = 6;
        const s_decode: usize = 1;

        const h_qkv_p = try a.alloc(u16, s_prefill * conv_dim);
        defer a.free(h_qkv_p);
        const h_qkv_d = try a.alloc(u16, s_decode * conv_dim);
        defer a.free(h_qkv_d);
        const h_prev = try a.alloc(u16, state_len * conv_dim);
        defer a.free(h_prev);
        const h_w = try a.alloc(u16, conv_dim * k_conv);
        defer a.free(h_w);
        fillRandBf16(h_qkv_p, &rng, -3.0, 3.0);
        fillRandBf16(h_qkv_d, &rng, -3.0, 3.0);
        fillRandBf16(h_prev, &rng, -3.0, 3.0);
        fillRandBf16(h_w, &rng, -1.0, 1.0);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2B06_0016 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .S_DEC = 1 }, .{ .one = &.{.S_DEC} });

        const op_qkv_p = try case.input("qkv_p", .bfloat16, &.{ @intCast(s_prefill), @intCast(conv_dim) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_qkv_p },
        });
        const op_qkv_d = try case.input("qkv_d", .bfloat16, &.{ @intCast(s_decode), @intCast(conv_dim) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_qkv_d },
        });
        const op_prev = try case.input("prev", .bfloat16, &.{ @intCast(state_len), @intCast(conv_dim) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_prev },
        });
        const op_w = try case.input("w", .bfloat16, &.{ @intCast(conv_dim), @intCast(k_conv) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_w },
        });
        const out_cp = try case.output("out_cp", .bfloat16, &.{ @intCast(s_prefill), @intCast(conv_dim) }, .{ .layout = .packed_no_contract });
        const out_sp = try case.output("out_sp", .bfloat16, &.{ @intCast(state_len), @intCast(conv_dim) }, .{ .layout = .packed_no_contract });
        const out_cd = try case.output("out_cd", .bfloat16, &.{ @intCast(s_decode), @intCast(conv_dim) }, .{ .layout = .packed_no_contract });
        const out_sd = try case.output("out_sd", .bfloat16, &.{ @intCast(state_len), @intCast(conv_dim) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2b.encodeGdnCausalConv1dSilu(&ctx, &enc, op_qkv_p.tensor, op_prev.tensor, op_w.tensor, out_cp.tensor, out_sp.tensor, @intCast(s_prefill), @intCast(conv_dim), @intCast(k_conv), false);
        try wave2b.encodeGdnCausalConv1dSilu(&ctx, &enc, op_qkv_d.tensor, out_sp.tensor, op_w.tensor, out_cd.tensor, out_sd.tensor, @intCast(s_decode), @intCast(conv_dim), @intCast(k_conv), true);
        enc.end();
        _ = try cb.commitAndWait();

        const want_cp = try a.alloc(u16, s_prefill * conv_dim);
        defer a.free(want_cp);
        const want_sp = try a.alloc(u16, state_len * conv_dim);
        defer a.free(want_sp);
        const want_cd = try a.alloc(u16, s_decode * conv_dim);
        defer a.free(want_cd);
        const want_sd = try a.alloc(u16, state_len * conv_dim);
        defer a.free(want_sd);

        ref.gdnCausalConv1dSilu(h_qkv_p, h_prev, h_w, want_cp, want_sp, s_prefill, conv_dim, k_conv, false);
        ref.gdnCausalConv1dSilu(h_qkv_d, want_sp, h_w, want_cd, want_sd, s_decode, conv_dim, k_conv, true);

        try out_cp.expectUlp(u16, want_cp, 1);
        try out_sp.expectEqual(u16, want_sp);
        try out_cd.expectUlp(u16, want_cd, 1);
        try out_sd.expectEqual(u16, want_sd);
        try case.finish();
    }

    // 17. q4_qsa_mean_pool + 18. ds41_compress2x_mean + 19. ds41_compress2x_kv (gated AND ungated).
    {
        const kv_len: usize = 19; // partial final block for blk_size=4
        const blk_size: usize = 4;
        const d_idx: usize = 67;
        const b_start: usize = 1;
        const nb: usize = 5;

        const h_rk = try a.alloc(u16, kv_len * d_idx);
        defer a.free(h_rk);
        fillRandBf16(h_rk, &rng, -4.0, 4.0);
        const init_pk = try a.alloc(u16, nb * d_idx);
        defer a.free(init_pk);
        @memset(init_pk, 0x3C00);

        const g_start: usize = 2;
        const g_end: usize = 7;
        const kvr: usize = 96;
        const dr: usize = 32;
        const eps: f32 = 1e-6;
        const h_rkv = try a.alloc(u16, 2 * g_end * kvr);
        defer a.free(h_rkv);
        const h_rgate = try a.alloc(u16, 2 * g_end * kvr);
        defer a.free(h_rgate);
        const h_rpe = try a.alloc(u16, 2 * g_end * dr);
        defer a.free(h_rpe);
        const h_cnorm = try a.alloc(u16, kvr);
        defer a.free(h_cnorm);
        fillRandBf16(h_rkv, &rng, -3.0, 3.0);
        fillRandBf16(h_rgate, &rng, -4.0, 4.0);
        fillRandBf16(h_rpe, &rng, -3.0, 3.0);
        fillRandBf16(h_cnorm, &rng, 0.5, 1.5);

        const init_cmean = try a.alloc(u16, g_end * kvr);
        defer a.free(init_cmean);
        @memset(init_cmean, 0x2222);
        const init_ckv_g = try a.alloc(u16, g_end * kvr);
        defer a.free(init_ckv_g);
        @memset(init_ckv_g, 0x3333);
        const init_cpe_g = try a.alloc(u16, g_end * dr);
        defer a.free(init_cpe_g);
        @memset(init_cpe_g, 0x4444);
        const init_ckv_u = try a.alloc(u16, g_end * kvr);
        defer a.free(init_ckv_u);
        @memset(init_ckv_u, 0x5555);
        const init_cpe_u = try a.alloc(u16, g_end * dr);
        defer a.free(init_cpe_u);
        @memset(init_cpe_u, 0x6666);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2B06_0017 });
        defer case.deinit();
        const op_rk = try case.input("rk", .bfloat16, &.{ @intCast(kv_len), @intCast(d_idx) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_rk },
        });
        const out_pk = try case.inout("out_pk", .bfloat16, &.{ @intCast(nb), @intCast(d_idx) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = init_pk },
        });
        const op_rkv = try case.input("rkv", .bfloat16, &.{ @intCast(2 * g_end), @intCast(kvr) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_rkv },
        });
        const op_rgate = try case.input("rgate", .bfloat16, &.{ @intCast(2 * g_end), @intCast(kvr) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_rgate },
        });
        const op_rpe = try case.input("rpe", .bfloat16, &.{ @intCast(2 * g_end), @intCast(dr) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_rpe },
        });
        const op_cnorm = try case.input("cnorm", .bfloat16, &.{@intCast(kvr)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_cnorm },
        });
        const out_cmean = try case.inout("out_cmean", .bfloat16, &.{ @intCast(g_end), @intCast(kvr) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = init_cmean },
        });
        const out_ckv_g = try case.inout("out_ckv_g", .bfloat16, &.{ @intCast(g_end), @intCast(kvr) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = init_ckv_g },
        });
        const out_cpe_g = try case.inout("out_cpe_g", .bfloat16, &.{ @intCast(g_end), @intCast(dr) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = init_cpe_g },
        });
        const out_ckv_u = try case.inout("out_ckv_u", .bfloat16, &.{ @intCast(g_end), @intCast(kvr) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = init_ckv_u },
        });
        const out_cpe_u = try case.inout("out_cpe_u", .bfloat16, &.{ @intCast(g_end), @intCast(dr) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = init_cpe_u },
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2b.encodeQsaMeanPool(&ctx, &enc, op_rk.tensor, out_pk.tensor, @intCast(kv_len), @intCast(blk_size), @intCast(d_idx), @intCast(b_start), @intCast(nb));
        try wave2b.encodeDs41Compress2xMean(&ctx, &enc, op_rkv.tensor, out_cmean.tensor, @intCast(g_start), @intCast(g_end), @intCast(kvr));
        try wave2b.encodeDs41Compress2xKv(&ctx, &enc, op_rkv.tensor, op_rgate.tensor, op_rpe.tensor, op_cnorm.tensor, out_ckv_g.tensor, out_cpe_g.tensor, @intCast(g_start), @intCast(g_end), @intCast(kvr), @intCast(dr), true, eps);
        try wave2b.encodeDs41Compress2xKv(&ctx, &enc, op_rkv.tensor, op_rgate.tensor, op_rpe.tensor, op_cnorm.tensor, out_ckv_u.tensor, out_cpe_u.tensor, @intCast(g_start), @intCast(g_end), @intCast(kvr), @intCast(dr), false, eps);
        enc.end();
        _ = try cb.commitAndWait();

        const want_pk = try a.alloc(u16, nb * d_idx);
        defer a.free(want_pk);
        @memset(want_pk, 0x3C00);
        ref.qsaMeanPool(h_rk, want_pk, kv_len, blk_size, d_idx, b_start, nb);
        try out_pk.expectEqual(u16, want_pk);

        const want_cmean = try a.alloc(u16, g_end * kvr);
        defer a.free(want_cmean);
        @memset(want_cmean, 0x2222);
        ref.ds41Compress2xMean(h_rkv, want_cmean, g_start, g_end, kvr);
        try out_cmean.expectEqual(u16, want_cmean);

        const want_ckv = try a.alloc(u16, g_end * kvr);
        defer a.free(want_ckv);
        const want_cpe = try a.alloc(u16, g_end * dr);
        defer a.free(want_cpe);

        @memset(want_ckv, 0x3333);
        @memset(want_cpe, 0x4444);
        ref.ds41Compress2xKv(h_rkv, h_rgate, h_rpe, h_cnorm, want_ckv, want_cpe, g_start, g_end, kvr, dr, true, eps);
        try out_ckv_g.expectUlp(u16, want_ckv, 1);
        try out_cpe_g.expectEqual(u16, want_cpe);

        @memset(want_ckv, 0x5555);
        @memset(want_cpe, 0x6666);
        ref.ds41Compress2xKv(h_rkv, h_rgate, h_rpe, h_cnorm, want_ckv, want_cpe, g_start, g_end, kvr, dr, false, eps);
        try out_ckv_u.expectEqual(u16, want_ckv);
        try out_cpe_u.expectEqual(u16, want_cpe);
        try case.finish();
    }

    // 20. q4_masked_sdpa_bf16 (GQA hq=6, hkv=2, tree mask + fully masked row).
    {
        const hq: usize = 6;
        const hkv: usize = 2;
        const sq: usize = 5;
        const sk: usize = 9;
        const d_head: usize = 128;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d_head)));

        const h_q = try a.alloc(u16, hq * sq * d_head);
        defer a.free(h_q);
        const h_k = try a.alloc(u16, hkv * sk * d_head);
        defer a.free(h_k);
        const h_v = try a.alloc(u16, hkv * sk * d_head);
        defer a.free(h_v);
        const m_sl = try a.alloc(u8, sq * sk);
        defer a.free(m_sl);

        fillRandBf16(h_q, &rng, -2.0, 2.0);
        fillRandBf16(h_k, &rng, -2.0, 2.0);
        fillRandBf16(h_v, &rng, -2.0, 2.0);
        for (0..sq) |s| {
            for (0..sk) |kp| {
                // Row sq-1 is fully masked (0) to verify zero-output safety (never NaN).
                m_sl[s * sk + kp] = if (s == sq - 1) 0 else if ((kp <= s + 2) or ((s + kp) % 3 == 0)) 1 else 0;
            }
        }

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2B06_0020 });
        defer case.deinit();
        const op_q = try case.input("q", .bfloat16, &.{ @intCast(hq), @intCast(sq), @intCast(d_head) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_q },
        });
        const op_k = try case.input("k", .bfloat16, &.{ @intCast(hkv), @intCast(sk), @intCast(d_head) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_k },
        });
        const op_v = try case.input("v", .bfloat16, &.{ @intCast(hkv), @intCast(sk), @intCast(d_head) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_v },
        });
        const op_m = try case.input("mask", .uint8, &.{ @intCast(sq), @intCast(sk) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = m_sl },
        });
        const out_sdpa = try case.output("out_sdpa", .bfloat16, &.{ @intCast(hq), @intCast(sq), @intCast(d_head) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2b.encodeQ4MaskedSdpaBf16(&ctx, &enc, op_q.tensor, op_k.tensor, op_v.tensor, op_m.tensor, out_sdpa.tensor, @intCast(hq), @intCast(hkv), @intCast(sq), @intCast(sk), @intCast(d_head), scale);
        enc.end();
        _ = try cb.commitAndWait();

        const want = try a.alloc(u16, hq * sq * d_head);
        defer a.free(want);
        ref.q4MaskedSdpaBf16(h_q, h_k, h_v, m_sl, want, hq, hkv, sq, sk, d_head, scale);
        try out_sdpa.expectUlp(u16, want, 1);
        try case.finish();
    }

    // 21. ds41_chunked_mla_attn (dense ratio=1, dense ratio=2 w/ odd-tail, AND sparse top-K w/ -1 sentinels + ratio=2).
    {
        const h_cnt: usize = 4;
        const m_tot: usize = 8;
        const l_b: usize = 4;
        const row_off: usize = 2;
        const pos_off: usize = 4; // covers even & odd q_pos = {4, 5, 6, 7}
        const kv_len: usize = 8;
        const raw_len: usize = 10;
        const kvr: usize = 256;
        const dr: usize = 64;
        const ktop: usize = 4;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(kvr + dr)));

        const h_qa = try a.alloc(u16, m_tot * h_cnt * kvr);
        defer a.free(h_qa);
        const h_qp = try a.alloc(u16, m_tot * h_cnt * dr);
        defer a.free(h_qp);
        const h_skv = try a.alloc(u16, kv_len * kvr);
        defer a.free(h_skv);
        const h_spe = try a.alloc(u16, kv_len * dr);
        defer a.free(h_spe);
        const h_rkv = try a.alloc(u16, raw_len * kvr);
        defer a.free(h_rkv);
        const h_rpe = try a.alloc(u16, raw_len * dr);
        defer a.free(h_rpe);
        const ids_sl = try a.alloc(i32, l_b * ktop);
        defer a.free(ids_sl);

        fillRandBf16(h_qa, &rng, -1.5, 1.5);
        fillRandBf16(h_qp, &rng, -1.5, 1.5);
        fillRandBf16(h_skv, &rng, -1.5, 1.5);
        fillRandBf16(h_spe, &rng, -1.5, 1.5);
        fillRandBf16(h_rkv, &rng, -1.5, 1.5);
        fillRandBf16(h_rpe, &rng, -1.5, 1.5);
        for (0..l_b) |r| {
            ids_sl[r * ktop + 0] = 0;
            ids_sl[r * ktop + 1] = @intCast((r + 1) % kv_len);
            ids_sl[r * ktop + 2] = -1; // negative sentinel skipped
            ids_sl[r * ktop + 3] = @intCast((r * 2 + 1) % kv_len);
        }

        const modes = [_]struct { use_topk: bool, ratio: u32 }{
            .{ .use_topk = false, .ratio = 1 },
            .{ .use_topk = false, .ratio = 2 },
            .{ .use_topk = true, .ratio = 2 },
        };
        const init_o = try a.alloc(u16, m_tot * h_cnt * kvr);
        defer a.free(init_o);
        @memset(init_o, 0x1234);
        const want = try a.alloc(u16, m_tot * h_cnt * kvr);
        defer a.free(want);

        for (modes, 0..) |md, mi| {
            var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2B06_0021 + @as(u64, mi) });
            defer case.deinit();
            const op_qa = try case.input("qa", .bfloat16, &.{ @intCast(m_tot), @intCast(h_cnt), @intCast(kvr) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = h_qa },
            });
            const op_qp = try case.input("qp", .bfloat16, &.{ @intCast(m_tot), @intCast(h_cnt), @intCast(dr) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = h_qp },
            });
            const op_skv = try case.input("skv", .bfloat16, &.{ @intCast(kv_len), @intCast(kvr) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = h_skv },
            });
            const op_spe = try case.input("spe", .bfloat16, &.{ @intCast(kv_len), @intCast(dr) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = h_spe },
            });
            const op_rkv = try case.input("rkv", .bfloat16, &.{ @intCast(raw_len), @intCast(kvr) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = h_rkv },
            });
            const op_rpe = try case.input("rpe", .bfloat16, &.{ @intCast(raw_len), @intCast(dr) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = h_rpe },
            });
            const op_ids = try case.indices("ids", &.{ @intCast(l_b), @intCast(ktop) }, .{
                .lo = -1,
                .hi = @intCast(kv_len),
                .negative = true,
                .layout = .packed_no_contract,
                .map = .{ .literal = ids_sl },
            });
            const out_o = try case.inout("out_o", .bfloat16, &.{ @intCast(m_tot), @intCast(h_cnt), @intCast(kvr) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = init_o },
            });

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try wave2b.encodeDs41ChunkedMlaAttn(
                &ctx,
                &enc,
                op_qa.tensor,
                op_qp.tensor,
                op_skv.tensor,
                op_spe.tensor,
                op_rkv.tensor,
                op_rpe.tensor,
                op_ids.tensor,
                out_o.tensor,
                @intCast(h_cnt),
                @intCast(l_b),
                @intCast(row_off),
                @intCast(pos_off),
                @intCast(kv_len),
                @intCast(kvr),
                @intCast(dr),
                @intCast(ktop),
                md.use_topk,
                md.ratio,
                scale,
            );
            enc.end();
            _ = try cb.commitAndWait();

            @memset(want, 0x1234);
            ref.ds41ChunkedMlaAttn(
                h_qa,
                h_qp,
                h_skv,
                h_spe,
                h_rkv,
                h_rpe,
                if (md.use_topk) ids_sl else null,
                want,
                h_cnt,
                l_b,
                row_off,
                pos_off,
                kv_len,
                kvr,
                dr,
                ktop,
                md.ratio,
                scale,
            );
            try out_o.expectUlp(u16, want, 1);
            try case.finish();
        }
    }
}

test "gpu: wave2 family7 TableLookupGateCore HINT4XL lookup+gate parity (1 KGDAG graph)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "wave2 family7 TableLookupGateCore parity");

    var rng = test_operands.Rng.init(0x2B07_F707);
    const a = std.testing.allocator;

    // 22. ds41_engram_hint4xl_lookup_gate (148-byte L4G16M8-B256F records + 4KB constant LUT, d_dim > 256, out-of-range rid clamp).
    const l_rows: usize = 5;
    const hc: usize = 4;
    const d_dim: usize = 512; // 2x width=256 (exercises wrap `d % width` AND multi-stride 256-thread reduction)
    const width: usize = 256;
    const n_slots: usize = 4;
    const table_rows: usize = 17;
    const eps: f32 = 1e-6;

    const rec_sl = try a.alloc(u8, table_rows * 148);
    defer a.free(rec_sl);
    for (0..table_rows) |r| {
        const rec = rec_sl[r * 148 .. (r + 1) * 148];
        for (0..128) |i| rec[i] = @truncate(rng.nextU64());
        for (128..144) |i| rec[i] = @truncate(rng.nextU64());
        const sc: f32 = rngUniform(&rng, 0.002, 0.05);
        std.mem.writeInt(u32, rec[144..148], @bitCast(sc), .little);
    }
    const rids_sl = try a.alloc(u32, l_rows * n_slots);
    defer a.free(rids_sl);
    for (rids_sl, 0..) |*rid, i| {
        // Include an out-of-range row id to exercise `min(rid, table_rows - 1)` clamping!
        rid.* = if (i == 3) 999 else @intCast((i * 7 + 2) % table_rows);
    }
    const h_x = try a.alloc(u16, l_rows * hc * d_dim);
    defer a.free(h_x);
    fillRandBf16(h_x, &rng, -2.5, 2.5);
    // Mix positive & negative qk_w streams so both `dot > 0` and `dot < 0` gate branches execute!
    const qkw_sl = try a.alloc(f32, hc * d_dim);
    defer a.free(qkw_sl);
    for (0..hc) |j| {
        const sign: f32 = if ((j & 1) == 0) 1.0 else -1.0;
        for (0..d_dim) |d| qkw_sl[j * d_dim + d] = sign * rngUniform(&rng, 0.2, 1.8);
    }
    const lut_sl = try a.alloc(i8, 4096);
    defer a.free(lut_sl);
    for (lut_sl, 0..) |*lv, i| {
        const raw: i32 = @as(i32, @intCast(i % 255)) - 127;
        lv.* = @intCast(raw);
    }

    var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2B07_0022 });
    defer case.deinit();
    const op_rec = try case.input("rec", .uint8, &.{@intCast(table_rows * 148)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u8 = rec_sl },
    });
    const op_rids = try case.input("rids", .uint32, &.{ @intCast(l_rows), @intCast(n_slots) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u32 = rids_sl },
    });
    const op_x = try case.input("x", .bfloat16, &.{ @intCast(l_rows), @intCast(hc), @intCast(d_dim) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = h_x },
    });
    const op_qkw = try case.input("qkw", .float32, &.{ @intCast(hc), @intCast(d_dim) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = qkw_sl },
    });
    const op_lut = try case.input("lut", .int8, &.{4096}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_i8 = lut_sl },
    });
    const out_t = try case.output("out_t", .bfloat16, &.{ @intCast(l_rows), @intCast(hc), @intCast(d_dim) }, .{ .layout = .packed_no_contract });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try wave2b.encodeDs41EngramHint4xlLookupGate(
        &ctx,
        &enc,
        op_rec.tensor,
        op_rids.tensor,
        op_x.tensor,
        op_qkw.tensor,
        op_lut.tensor,
        out_t.tensor,
        @intCast(l_rows),
        @intCast(hc),
        @intCast(d_dim),
        @intCast(n_slots),
        @intCast(table_rows),
        @intCast(width),
        eps,
    );
    enc.end();
    _ = try cb.commitAndWait();

    const want = try a.alloc(u16, l_rows * hc * d_dim);
    defer a.free(want);
    ref.ds41EngramHint4xlLookupGate(rec_sl, rids_sl, h_x, qkw_sl, lut_sl, want, l_rows, hc, d_dim, n_slots, table_rows, width, eps);
    try out_t.expectUlp(u16, want, 1);
    try case.finish();
}

test "gpu: wave2b families 4-7 fail-closed InvalidShape probes (PROBE-A, PROBE-B, all kernel family limits)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "wave2b families 4-7 fail-closed InvalidShape probes");

    // ── PROBE-A turned around (MoeRouterScatterCore router limits) ───────
    {
        const m_rows: usize = 4;
        const n_exp_over: usize = 520; // > MOE_MAX_EXPERTS (512)
        const top_k: usize = 8;
        const tot_assign = m_rows * top_k;

        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x2B08_0001 });
        defer case.deinit();
        const op_probs = try case.input("probs", .bfloat16, &.{ @intCast(m_rows), @intCast(n_exp_over) }, .{ .layout = .packed_no_contract });
        const op_bias = try case.input("bias", .float32, &.{@intCast(n_exp_over)}, .{ .layout = .packed_no_contract });
        const op_eo = try case.input("eo", .uint32, &.{@intCast(n_exp_over + 1)}, .{ .layout = .packed_no_contract });
        const op_u32 = try case.input("u32_buf", .uint32, &.{@intCast(tot_assign)}, .{ .layout = .packed_no_contract });
        const op_f32 = try case.input("f32_buf", .float32, &.{@intCast(tot_assign)}, .{ .layout = .packed_no_contract });

        const init_dead: [tot_assign]u32 = @splat(0xDEADBEEF);
        const out_tss = try case.inout("out_tss", .uint32, &.{ @intCast(m_rows), @intCast(top_k) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = &init_dead },
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        // E=520 > 512 (PROBE-A), top_k=17 > 16, top_k > E, m_rows * top_k u32 overflow
        try std.testing.expectError(error.InvalidShape, wave2b.encodeQ4MoeTopkCsrPack(&ctx, &enc, op_probs.tensor, op_eo.tensor, op_u32.tensor, op_u32.tensor, op_u32.tensor, op_f32.tensor, out_tss.tensor, op_f32.tensor, @intCast(m_rows), @intCast(n_exp_over), @intCast(top_k)));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeQ4MoeTopkCsrPack(&ctx, &enc, op_probs.tensor, op_eo.tensor, op_u32.tensor, op_u32.tensor, op_u32.tensor, op_f32.tensor, out_tss.tensor, op_f32.tensor, 1, 64, 17));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeQ4MoeTopkCsrPack(&ctx, &enc, op_probs.tensor, op_eo.tensor, op_u32.tensor, op_u32.tensor, op_u32.tensor, op_f32.tensor, out_tss.tensor, op_f32.tensor, 1, 4, 8));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeQ4MoeTopkCsrPack(&ctx, &enc, op_probs.tensor, op_eo.tensor, op_u32.tensor, op_u32.tensor, op_u32.tensor, op_f32.tensor, out_tss.tensor, op_f32.tensor, 0x40000000, 64, 4));
        // DS41 router: E=520, n_group=65 (> 64), E % n_group != 0, topk_group == 0, topk_group > n_group
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41MoeRouterCsr(&ctx, &enc, op_probs.tensor, op_bias.tensor, op_eo.tensor, op_u32.tensor, op_u32.tensor, op_u32.tensor, op_f32.tensor, out_tss.tensor, op_f32.tensor, @intCast(m_rows), @intCast(n_exp_over), @intCast(top_k), 8, 4, 0, true, true, 1.0));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41MoeRouterCsr(&ctx, &enc, op_probs.tensor, op_bias.tensor, op_eo.tensor, op_u32.tensor, op_u32.tensor, op_u32.tensor, op_f32.tensor, out_tss.tensor, op_f32.tensor, 4, 64, 4, 65, 4, 0, true, true, 1.0));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41MoeRouterCsr(&ctx, &enc, op_probs.tensor, op_bias.tensor, op_eo.tensor, op_u32.tensor, op_u32.tensor, op_u32.tensor, op_f32.tensor, out_tss.tensor, op_f32.tensor, 4, 64, 4, 6, 2, 0, true, true, 1.0));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41MoeRouterCsr(&ctx, &enc, op_probs.tensor, op_bias.tensor, op_eo.tensor, op_u32.tensor, op_u32.tensor, op_u32.tensor, op_f32.tensor, out_tss.tensor, op_f32.tensor, 4, 64, 4, 8, 0, 0, true, true, 1.0));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41MoeRouterCsr(&ctx, &enc, op_probs.tensor, op_bias.tensor, op_eo.tensor, op_u32.tensor, op_u32.tensor, op_u32.tensor, op_f32.tensor, out_tss.tensor, op_f32.tensor, 4, 64, 4, 8, 9, 0, true, true, 1.0));
        enc.end();
        _ = try cb.commitAndWait();

        try out_tss.expectEqual(u32, &init_dead);
        try case.finish();
    }

    // ── PROBE-B turned around (MoeWeightedGatherReduce undersized out / inputs / dtype) ──
    {
        const m_rows: usize = 4;
        const d_dim: usize = 64;
        const top_k: usize = 4;
        const tot_assign = m_rows * top_k;

        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x2B08_0002 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });

        const op_down = try case.input("down", .bfloat16, &.{ @intCast(tot_assign), @intCast(d_dim) }, .{ .layout = .packed_no_contract });
        const op_down_small = try case.input("down_small", .bfloat16, &.{ 4, @intCast(d_dim) }, .{ .layout = .packed_no_contract });
        const op_slots = try case.input("slots", .uint32, &.{ @intCast(m_rows), @intCast(top_k) }, .{ .layout = .packed_no_contract });
        const op_slots_small = try case.input("slots_small", .uint32, &.{4}, .{ .layout = .packed_no_contract });
        const op_wts = try case.input("wts", .float32, &.{ @intCast(m_rows), @intCast(top_k) }, .{ .layout = .packed_no_contract });
        const op_wts_small = try case.input("wts_small", .float32, &.{4}, .{ .layout = .packed_no_contract });
        const op_out_f32 = try case.input("out_f32", .float32, &.{ @intCast(m_rows), @intCast(d_dim) }, .{ .layout = .packed_no_contract });

        // Exact PROBE-B: m_rows=4, d_dim=64, output declared [1, 64]
        const init_5a: [d_dim]u16 = @splat(0x5A5A);
        const out_probe_b = try case.inout("out_probe_b", .bfloat16, &.{ 1, @intCast(d_dim) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &init_5a },
        });
        const out_ok = try case.scratch("out_ok", .bfloat16, &.{ @intCast(m_rows), @intCast(d_dim) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(error.InvalidShape, wave2b.encodeMoeWeightedGatherReduce(&ctx, &enc, op_down.tensor, op_slots.tensor, op_wts.tensor, out_probe_b.tensor, @intCast(m_rows), @intCast(d_dim), @intCast(top_k), @intCast(tot_assign)));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeMoeWeightedGatherReduce(&ctx, &enc, op_down_small.tensor, op_slots.tensor, op_wts.tensor, out_ok.tensor, @intCast(m_rows), @intCast(d_dim), @intCast(top_k), @intCast(tot_assign)));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeMoeWeightedGatherReduce(&ctx, &enc, op_down.tensor, op_slots_small.tensor, op_wts.tensor, out_ok.tensor, @intCast(m_rows), @intCast(d_dim), @intCast(top_k), @intCast(tot_assign)));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeMoeWeightedGatherReduce(&ctx, &enc, op_down.tensor, op_slots.tensor, op_wts_small.tensor, out_ok.tensor, @intCast(m_rows), @intCast(d_dim), @intCast(top_k), @intCast(tot_assign)));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeMoeWeightedGatherReduce(&ctx, &enc, op_down.tensor, op_slots.tensor, op_wts.tensor, op_out_f32.tensor, @intCast(m_rows), @intCast(d_dim), @intCast(top_k), @intCast(tot_assign)));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeMoeWeightedGatherReduce(&ctx, &enc, op_down.tensor, op_slots.tensor, op_wts.tensor, out_ok.tensor, 0x40000000, @intCast(d_dim), 4, @intCast(tot_assign)));
        enc.end();
        _ = try cb.commitAndWait();

        try out_probe_b.expectEqual(u16, &init_5a);
        try case.finish();
    }

    // ── Family 4 (RopeSplitCore), Family 6 (SeqPoolConvAttnCore), Family 7 (TableLookupGateCore) ──
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x2B08_0003 });
        defer case.deinit();
        const op_bf = try case.input("bf", .bfloat16, &.{65536}, .{ .layout = .packed_no_contract });
        const op_u32 = try case.input("u32_buf", .uint32, &.{256}, .{ .layout = .packed_no_contract });
        const op_i32 = try case.input("i32_buf", .int32, &.{64}, .{ .layout = .packed_no_contract });
        const op_f32 = try case.input("f32_buf", .float32, &.{4096}, .{ .layout = .packed_no_contract });
        const op_u8 = try case.input("u8_buf", .uint8, &.{17 * 148}, .{ .layout = .packed_no_contract });
        const op_u8_small = try case.input("u8_small", .uint8, &.{16 * 148}, .{ .layout = .packed_no_contract });
        const op_i8 = try case.input("i8_buf", .int8, &.{4096}, .{ .layout = .packed_no_contract });
        const op_i8_small = try case.input("i8_small", .int8, &.{2048}, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();

        // Family 4 (RopeSplitCore): odd dr=63, wrong pos_ids dtype, dst_stride < dn
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41YarnRope1h(&ctx, &enc, op_bf.tensor, op_u32.tensor, op_f32.tensor, op_bf.tensor, 4, 63));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41YarnRope1h(&ctx, &enc, op_bf.tensor, op_f32.tensor, op_f32.tensor, op_bf.tensor, 4, 64));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41SplitQYarnRope(&ctx, &enc, op_bf.tensor, op_u32.tensor, op_f32.tensor, op_bf.tensor, op_bf.tensor, 2, 2, 64, 32, 32));

        // Family 6 (SeqPoolConvAttnCore): conv k_conv=9, sdpa head_dim=288 & hq%hkv!=0, mla kvr=544 & dr=160, mean_pool blk_size=0
        try std.testing.expectError(error.InvalidShape, wave2b.encodeGdnCausalConv1dSilu(&ctx, &enc, op_bf.tensor, op_bf.tensor, op_bf.tensor, op_bf.tensor, op_bf.tensor, 4, 64, 9, true));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeGdnCausalConv1dSilu(&ctx, &enc, op_bf.tensor, op_bf.tensor, op_bf.tensor, op_bf.tensor, op_bf.tensor, 4, 64, 1, true));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeQ4MaskedSdpaBf16(&ctx, &enc, op_bf.tensor, op_bf.tensor, op_bf.tensor, op_u8.tensor, op_bf.tensor, 4, 2, 4, 8, 288, 0.125));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeQ4MaskedSdpaBf16(&ctx, &enc, op_bf.tensor, op_bf.tensor, op_bf.tensor, op_u8.tensor, op_bf.tensor, 5, 2, 4, 8, 64, 0.125));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41ChunkedMlaAttn(&ctx, &enc, op_bf.tensor, op_bf.tensor, op_bf.tensor, op_bf.tensor, op_bf.tensor, op_bf.tensor, op_i32.tensor, op_bf.tensor, 2, 4, 0, 0, 8, 544, 64, 4, true, 2, 0.125));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41ChunkedMlaAttn(&ctx, &enc, op_bf.tensor, op_bf.tensor, op_bf.tensor, op_bf.tensor, op_bf.tensor, op_bf.tensor, op_i32.tensor, op_bf.tensor, 2, 4, 0, 0, 8, 256, 160, 4, true, 2, 0.125));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeQsaMeanPool(&ctx, &enc, op_bf.tensor, op_bf.tensor, 16, 0, 32, 0, 4));

        // Family 7 (TableLookupGateCore): width=257 (> 256), undersized records, undersized lut, wrong qk_w dtype
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41EngramHint4xlLookupGate(&ctx, &enc, op_u8.tensor, op_u32.tensor, op_bf.tensor, op_f32.tensor, op_i8.tensor, op_bf.tensor, 4, 4, 256, 4, 17, 257, 1e-6));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41EngramHint4xlLookupGate(&ctx, &enc, op_u8_small.tensor, op_u32.tensor, op_bf.tensor, op_f32.tensor, op_i8.tensor, op_bf.tensor, 4, 4, 256, 4, 17, 256, 1e-6));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41EngramHint4xlLookupGate(&ctx, &enc, op_u8.tensor, op_u32.tensor, op_bf.tensor, op_f32.tensor, op_i8_small.tensor, op_bf.tensor, 4, 4, 256, 4, 17, 256, 1e-6));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41EngramHint4xlLookupGate(&ctx, &enc, op_u8.tensor, op_u32.tensor, op_bf.tensor, op_bf.tensor, op_i8.tensor, op_bf.tensor, 4, 4, 256, 4, 17, 256, 1e-6));

        enc.end();
        _ = try cb.commitAndWait();
        try case.finish();
    }
}
