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
const kg_fusion = @import("quickgroup_fusion");
const fusion_gen = @import("qs_fusion_generated");
const common = @import("common.zig");

const requireNax = common.requireNax;
const randUniform = common.randUniform;
const GuardedOutTensor = common.GuardedOutTensor;
const wave2b = kg_fusion.wave2b_ops.Dispatcher(fusion_gen);
const ref = kg_fusion.wave2b_ops.cpu_ref;

fn expectBf16UlpLe(want: []const u16, got: []const u16, max_ulp: u32) !void {
    try std.testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |w, g, i| {
        if (w == g) continue;
        const wi: i32 = if ((w & 0x8000) != 0) -@as(i32, w & 0x7FFF) else @as(i32, w);
        const gi: i32 = if ((g & 0x8000) != 0) -@as(i32, g & 0x7FFF) else @as(i32, g);
        const ulp: u32 = @intCast(@abs(wi - gi));
        if (ulp > max_ulp) {
            std.debug.print("[wave2b] bf16 mismatch at idx={d}: want=0x{x:0>4} ({d}) got=0x{x:0>4} ({d}) ulp={d} > {d}\n", .{
                i, w, qs.bf16ToF32(w), g, qs.bf16ToF32(g), ulp, max_ulp,
            });
            return error.TestExpectedEqual;
        }
    }
}

fn expectF32Close(want: []const f32, got: []const f32, rtol: f32, atol: f32) !void {
    try std.testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |w, g, i| {
        const diff = @abs(w - g);
        const tol = atol + rtol * @abs(w);
        if (diff > tol or std.math.isNan(g)) {
            std.debug.print("[wave2b] f32 mismatch at idx={d}: want={d} got={d} diff={d} tol={d}\n", .{ i, w, g, diff, tol });
            return error.TestExpectedEqual;
        }
    }
}

fn fillRandBf16(buf: []u16, st: *u64, lo: f32, hi: f32) void {
    for (buf) |*v| v.* = qs.f32ToBf16(randUniform(st, lo, hi));
}

fn nextU64(st: *u64) u64 {
    st.* +%= 0x9E3779B97F4A7C15;
    var z = st.*;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

test "gpu: wave2 family4 Split/Norm/RoPE/MLA-Pack parity (11 KGDAG graphs)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "wave2 family4 Split/Norm/RoPE/MLA-Pack parity");

    // Precompile all 23 Wave 2B generated pipelines cleanly up front (verifies zero JIT errors).
    try wave2b.precompileAll(&ctx);

    var st: u64 = 0x2B04_F404;
    const a = std.testing.allocator;

    // 1. ds41_split_kv (both non-overlapping in_stride = kvr + dr AND shared-tail in_stride = kvr).
    {
        const m_rows: usize = 7;
        const kvr: usize = 64;
        const dr: usize = 16;
        const stride_full = kvr + dr;

        var b_full = try ctx.allocBuffer(m_rows * stride_full * 2);
        defer b_full.deinit();
        var b_shared = try ctx.allocBuffer(m_rows * kvr * 2);
        defer b_shared.deinit();
        fillRandBf16(b_full.sliceAs(u16, m_rows * stride_full).?, &st, -5.0, 5.0);
        fillRandBf16(b_shared.sliceAs(u16, m_rows * kvr).?, &st, -5.0, 5.0);

        const t_full = try b_full.asTensor(&.{ @intCast(m_rows), @intCast(stride_full) }, .bfloat16);
        const t_shared = try b_shared.asTensor(&.{ @intCast(m_rows), @intCast(kvr) }, .bfloat16);

        var out_kv1 = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(kvr) }, .bfloat16);
        defer out_kv1.deinit();
        var out_pe1 = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(dr) }, .bfloat16);
        defer out_pe1.deinit();
        var out_kv2 = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(kvr) }, .bfloat16);
        defer out_kv2.deinit();
        var out_pe2 = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(dr) }, .bfloat16);
        defer out_pe2.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2b.encodeDs41SplitKv(&ctx, &enc, t_full, out_kv1.tensor, out_pe1.tensor, @intCast(m_rows), @intCast(kvr), @intCast(dr), @intCast(stride_full));
        try wave2b.encodeDs41SplitKv(&ctx, &enc, t_shared, out_kv2.tensor, out_pe2.tensor, @intCast(m_rows), @intCast(kvr), @intCast(dr), @intCast(kvr));
        enc.end();
        _ = try cb.commitAndWait();

        try out_kv1.expectGuardIntact();
        try out_pe1.expectGuardIntact();
        try out_kv2.expectGuardIntact();
        try out_pe2.expectGuardIntact();

        const want_kv = try a.alloc(u16, m_rows * kvr);
        defer a.free(want_kv);
        const want_pe = try a.alloc(u16, m_rows * dr);
        defer a.free(want_pe);

        ref.ds41SplitKv(b_full.sliceAs(u16, m_rows * stride_full).?, want_kv, want_pe, m_rows, kvr, dr, stride_full);
        try std.testing.expectEqualSlices(u16, want_kv, out_kv1.buf.sliceAs(u16, m_rows * kvr).?);
        try std.testing.expectEqualSlices(u16, want_pe, out_pe1.buf.sliceAs(u16, m_rows * dr).?);

        ref.ds41SplitKv(b_shared.sliceAs(u16, m_rows * kvr).?, want_kv, want_pe, m_rows, kvr, dr, kvr);
        try std.testing.expectEqualSlices(u16, want_kv, out_kv2.buf.sliceAs(u16, m_rows * kvr).?);
        try std.testing.expectEqualSlices(u16, want_pe, out_pe2.buf.sliceAs(u16, m_rows * dr).?);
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

        var b_qa = try ctx.allocBuffer(m_tot * h_cnt * kvr * 2);
        defer b_qa.deinit();
        var b_qp = try ctx.allocBuffer(m_tot * h_cnt * dr * 2);
        defer b_qp.deinit();
        var b_kv = try ctx.allocBuffer(kv_len * kvr * 2);
        defer b_kv.deinit();
        var b_pe = try ctx.allocBuffer(kv_len * dr * 2);
        defer b_pe.deinit();
        fillRandBf16(b_qa.sliceAs(u16, m_tot * h_cnt * kvr).?, &st, -4.0, 4.0);
        fillRandBf16(b_qp.sliceAs(u16, m_tot * h_cnt * dr).?, &st, -4.0, 4.0);
        fillRandBf16(b_kv.sliceAs(u16, kv_len * kvr).?, &st, -4.0, 4.0);
        fillRandBf16(b_pe.sliceAs(u16, kv_len * dr).?, &st, -4.0, 4.0);

        const t_qa = try b_qa.asTensor(&.{ @intCast(m_tot), @intCast(h_cnt), @intCast(kvr) }, .bfloat16);
        const t_qp = try b_qp.asTensor(&.{ @intCast(m_tot), @intCast(h_cnt), @intCast(dr) }, .bfloat16);
        const t_kv = try b_kv.asTensor(&.{ @intCast(kv_len), @intCast(kvr) }, .bfloat16);
        const t_pe = try b_pe.asTensor(&.{ @intCast(kv_len), @intCast(dr) }, .bfloat16);

        var out_qmla = try GuardedOutTensor.init(&ctx, &.{ @intCast(h_cnt), @intCast(l_b), @intCast(dk) }, .bfloat16);
        defer out_qmla.deinit();
        var out_kmla = try GuardedOutTensor.init(&ctx, &.{ @intCast(kv_len), @intCast(dk) }, .bfloat16);
        defer out_kmla.deinit();
        var out_vmla = try GuardedOutTensor.init(&ctx, &.{ @intCast(kv_len), @intCast(dk) }, .bfloat16);
        defer out_vmla.deinit();
        var out_olat = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_tot), @intCast(h_cnt), @intCast(kvr) }, .bfloat16);
        defer out_olat.deinit();
        @memset(out_olat.buf.sliceAs(u16, m_tot * h_cnt * kvr).?, 0x3C00);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2b.encodeDs41PackQMla(&ctx, &enc, t_qa, t_qp, out_qmla.tensor, @intCast(h_cnt), @intCast(l_b), @intCast(row_off), @intCast(kvr), @intCast(dr));
        try wave2b.encodeDs41PackKvMla(&ctx, &enc, t_kv, t_pe, out_kmla.tensor, out_vmla.tensor, @intCast(kv_len), @intCast(kvr), @intCast(dr));
        try wave2b.encodeDs41UnpackOMla(&ctx, &enc, out_qmla.tensor, out_olat.tensor, @intCast(h_cnt), @intCast(l_b), @intCast(row_off), @intCast(kvr), @intCast(dk));
        enc.end();
        _ = try cb.commitAndWait();

        try out_qmla.expectGuardIntact();
        try out_kmla.expectGuardIntact();
        try out_vmla.expectGuardIntact();
        try out_olat.expectGuardIntact();

        const want_qmla = try a.alloc(u16, h_cnt * l_b * dk);
        defer a.free(want_qmla);
        const want_kmla = try a.alloc(u16, kv_len * dk);
        defer a.free(want_kmla);
        const want_vmla = try a.alloc(u16, kv_len * dk);
        defer a.free(want_vmla);
        const want_olat = try a.alloc(u16, m_tot * h_cnt * kvr);
        defer a.free(want_olat);
        @memset(want_olat, 0x3C00);

        ref.ds41PackQMla(b_qa.sliceAs(u16, m_tot * h_cnt * kvr).?, b_qp.sliceAs(u16, m_tot * h_cnt * dr).?, want_qmla, h_cnt, l_b, row_off, kvr, dr);
        ref.ds41PackKvMla(b_kv.sliceAs(u16, kv_len * kvr).?, b_pe.sliceAs(u16, kv_len * dr).?, want_kmla, want_vmla, kv_len, kvr, dr);
        ref.ds41UnpackOMla(want_qmla, want_olat, h_cnt, l_b, row_off, kvr, dk);

        try std.testing.expectEqualSlices(u16, want_qmla, out_qmla.buf.sliceAs(u16, h_cnt * l_b * dk).?);
        try std.testing.expectEqualSlices(u16, want_kmla, out_kmla.buf.sliceAs(u16, kv_len * dk).?);
        try std.testing.expectEqualSlices(u16, want_vmla, out_vmla.buf.sliceAs(u16, kv_len * dk).?);
        try std.testing.expectEqualSlices(u16, want_olat, out_olat.buf.sliceAs(u16, m_tot * h_cnt * kvr).?);
    }

    // 5. q4_attn_gate_mul_h256_rot_bf16.
    {
        const h_cnt: usize = 5;
        const m_rows: usize = 7;
        const total = h_cnt * m_rows * 256;

        var b_attn = try ctx.allocBuffer(total * 2);
        defer b_attn.deinit();
        var b_gate = try ctx.allocBuffer(total * 2);
        defer b_gate.deinit();
        fillRandBf16(b_attn.sliceAs(u16, total).?, &st, -3.0, 3.0);
        fillRandBf16(b_gate.sliceAs(u16, total).?, &st, -5.0, 5.0);

        const t_attn = try b_attn.asTensor(&.{ @intCast(h_cnt), @intCast(m_rows), 256 }, .bfloat16);
        const t_gate = try b_gate.asTensor(&.{ @intCast(m_rows), @intCast(h_cnt * 256) }, .bfloat16);
        var out_rot = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(h_cnt * 256) }, .bfloat16);
        defer out_rot.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2b.encodeAttnGateMulH256RotBf16(&ctx, &enc, t_attn, t_gate, out_rot.tensor, @intCast(h_cnt), @intCast(m_rows));
        enc.end();
        _ = try cb.commitAndWait();

        try out_rot.expectGuardIntact();
        const want = try a.alloc(u16, total);
        defer a.free(want);
        ref.attnGateMulH256RotBf16(b_attn.sliceAs(u16, total).?, b_gate.sliceAs(u16, total).?, want, h_cnt, m_rows);
        try expectBf16UlpLe(want, out_rot.buf.sliceAs(u16, total).?, 1);
    }

    // 6. q4_qsa_split_idx_qk + 7. q4_qsa_split_q_gate_norm + 8. q4_gdn_hf_split_qk_norm_v + 9. q4_ple_hf_gate_norm.
    {
        const s_len: usize = 5;
        const eps: f32 = 1e-6;

        // 6. q4_qsa_split_idx_qk
        const h_idx: usize = 4;
        const d_idx: usize = 128;
        var b_idx = try ctx.allocBuffer(s_len * (h_idx + 1) * d_idx * 2);
        defer b_idx.deinit();
        var b_qn = try ctx.allocBuffer(d_idx * 2);
        defer b_qn.deinit();
        var b_kn = try ctx.allocBuffer(d_idx * 2);
        defer b_kn.deinit();
        fillRandBf16(b_idx.sliceAs(u16, s_len * (h_idx + 1) * d_idx).?, &st, -3.0, 3.0);
        fillRandBf16(b_qn.sliceAs(u16, d_idx).?, &st, 0.5, 1.5);
        fillRandBf16(b_kn.sliceAs(u16, d_idx).?, &st, 0.5, 1.5);
        const t_idx = try b_idx.asTensor(&.{ @intCast(s_len), @intCast((h_idx + 1) * d_idx) }, .bfloat16);
        const t_qn = try b_qn.asTensor(&.{@intCast(d_idx)}, .bfloat16);
        const t_kn = try b_kn.asTensor(&.{@intCast(d_idx)}, .bfloat16);
        var out_qi = try GuardedOutTensor.init(&ctx, &.{ @intCast(h_idx), @intCast(s_len), @intCast(d_idx) }, .bfloat16);
        defer out_qi.deinit();
        var out_ki = try GuardedOutTensor.init(&ctx, &.{ @intCast(s_len), @intCast(d_idx) }, .bfloat16);
        defer out_ki.deinit();

        // 7. q4_qsa_split_q_gate_norm
        const hq: usize = 6;
        const d_head: usize = 128;
        var b_qproj = try ctx.allocBuffer(s_len * hq * 2 * d_head * 2);
        defer b_qproj.deinit();
        fillRandBf16(b_qproj.sliceAs(u16, s_len * hq * 2 * d_head).?, &st, -3.0, 3.0);
        const t_qproj = try b_qproj.asTensor(&.{ @intCast(s_len), @intCast(hq * 2 * d_head) }, .bfloat16);
        var out_qb = try GuardedOutTensor.init(&ctx, &.{ @intCast(hq), @intCast(s_len), @intCast(d_head) }, .bfloat16);
        defer out_qb.deinit();
        var out_gate = try GuardedOutTensor.init(&ctx, &.{ @intCast(s_len), @intCast(hq * d_head) }, .bfloat16);
        defer out_gate.deinit();

        // 8. q4_gdn_hf_split_qk_norm_v (distinct dk != dv)
        const hk: usize = 4;
        const hv: usize = 6;
        const dk: usize = 96;
        const dv: usize = 128;
        const conv_dim = 2 * hk * dk + hv * dv;
        var b_conv = try ctx.allocBuffer(s_len * conv_dim * 2);
        defer b_conv.deinit();
        fillRandBf16(b_conv.sliceAs(u16, s_len * conv_dim).?, &st, -3.0, 3.0);
        const t_conv = try b_conv.asTensor(&.{ @intCast(s_len), @intCast(conv_dim) }, .bfloat16);
        var out_gq = try GuardedOutTensor.init(&ctx, &.{ @intCast(s_len), @intCast(hk), @intCast(dk) }, .bfloat16);
        defer out_gq.deinit();
        var out_gk = try GuardedOutTensor.init(&ctx, &.{ @intCast(s_len), @intCast(hk), @intCast(dk) }, .bfloat16);
        defer out_gk.deinit();
        var out_gv = try GuardedOutTensor.init(&ctx, &.{ @intCast(s_len), @intCast(hv), @intCast(dv) }, .bfloat16);
        defer out_gv.deinit();

        // 9. q4_ple_hf_gate_norm (hidden > 256 to exercise multi-stride 8-warp reduction)
        const hc: usize = 4;
        const hidden: usize = 389;
        var b_kr = try ctx.allocBuffer(s_len * hc * hidden * 2);
        defer b_kr.deinit();
        var b_vi = try ctx.allocBuffer(s_len * hidden * 2);
        defer b_vi.deinit();
        var b_si = try ctx.allocBuffer(s_len * hc * hidden * 2);
        defer b_si.deinit();
        var b_nk = try ctx.allocBuffer(hc * hidden * 2);
        defer b_nk.deinit();
        var b_nq = try ctx.allocBuffer(hc * hidden * 2);
        defer b_nq.deinit();
        var b_nc = try ctx.allocBuffer(hc * hidden * 2);
        defer b_nc.deinit();
        fillRandBf16(b_kr.sliceAs(u16, s_len * hc * hidden).?, &st, -2.5, 2.5);
        fillRandBf16(b_vi.sliceAs(u16, s_len * hidden).?, &st, -2.5, 2.5);
        fillRandBf16(b_si.sliceAs(u16, s_len * hc * hidden).?, &st, -2.5, 2.5);
        fillRandBf16(b_nk.sliceAs(u16, hc * hidden).?, &st, 0.5, 1.5);
        fillRandBf16(b_nq.sliceAs(u16, hc * hidden).?, &st, 0.5, 1.5);
        fillRandBf16(b_nc.sliceAs(u16, hc * hidden).?, &st, 0.5, 1.5);
        const t_kr = try b_kr.asTensor(&.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .bfloat16);
        const t_vi = try b_vi.asTensor(&.{ @intCast(s_len), @intCast(hidden) }, .bfloat16);
        const t_si = try b_si.asTensor(&.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .bfloat16);
        const t_nk = try b_nk.asTensor(&.{ @intCast(hc), @intCast(hidden) }, .bfloat16);
        const t_nq = try b_nq.asTensor(&.{ @intCast(hc), @intCast(hidden) }, .bfloat16);
        const t_nc = try b_nc.asTensor(&.{ @intCast(hc), @intCast(hidden) }, .bfloat16);
        var out_pgv = try GuardedOutTensor.init(&ctx, &.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .bfloat16);
        defer out_pgv.deinit();
        var out_pgvn = try GuardedOutTensor.init(&ctx, &.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .bfloat16);
        defer out_pgvn.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2b.encodeQsaSplitIdxQk(&ctx, &enc, t_idx, t_qn, t_kn, out_qi.tensor, out_ki.tensor, @intCast(s_len), @intCast(h_idx), @intCast(d_idx), eps);
        try wave2b.encodeQsaSplitQGateNorm(&ctx, &enc, t_qproj, t_qn, out_qb.tensor, out_gate.tensor, @intCast(s_len), @intCast(hq), @intCast(d_head), eps);
        try wave2b.encodeGdnHfSplitQkNormV(&ctx, &enc, t_conv, out_gq.tensor, out_gk.tensor, out_gv.tensor, @intCast(s_len), @intCast(hk), @intCast(hv), @intCast(dk), @intCast(dv), eps);
        try wave2b.encodePleHfGateNorm(&ctx, &enc, t_kr, t_vi, t_si, t_nk, t_nq, t_nc, out_pgv.tensor, out_pgvn.tensor, @intCast(s_len), @intCast(hc), @intCast(hidden), eps);
        enc.end();
        _ = try cb.commitAndWait();

        try out_qi.expectGuardIntact();
        try out_ki.expectGuardIntact();
        try out_qb.expectGuardIntact();
        try out_gate.expectGuardIntact();
        try out_gq.expectGuardIntact();
        try out_gk.expectGuardIntact();
        try out_gv.expectGuardIntact();
        try out_pgv.expectGuardIntact();
        try out_pgvn.expectGuardIntact();

        const want_qi = try a.alloc(u16, h_idx * s_len * d_idx);
        defer a.free(want_qi);
        const want_ki = try a.alloc(u16, s_len * d_idx);
        defer a.free(want_ki);
        ref.qsaSplitIdxQk(b_idx.sliceAs(u16, s_len * (h_idx + 1) * d_idx).?, b_qn.sliceAs(u16, d_idx).?, b_kn.sliceAs(u16, d_idx).?, want_qi, want_ki, s_len, h_idx, d_idx, eps);
        try std.testing.expectEqualSlices(u16, want_qi, out_qi.buf.sliceAs(u16, h_idx * s_len * d_idx).?);
        try std.testing.expectEqualSlices(u16, want_ki, out_ki.buf.sliceAs(u16, s_len * d_idx).?);

        const want_qb = try a.alloc(u16, hq * s_len * d_head);
        defer a.free(want_qb);
        const want_gate = try a.alloc(u16, s_len * hq * d_head);
        defer a.free(want_gate);
        ref.qsaSplitQGateNorm(b_qproj.sliceAs(u16, s_len * hq * 2 * d_head).?, b_qn.sliceAs(u16, d_head).?, want_qb, want_gate, s_len, hq, d_head, eps);
        try std.testing.expectEqualSlices(u16, want_qb, out_qb.buf.sliceAs(u16, hq * s_len * d_head).?);
        try std.testing.expectEqualSlices(u16, want_gate, out_gate.buf.sliceAs(u16, s_len * hq * d_head).?);

        const want_gq = try a.alloc(u16, s_len * hk * dk);
        defer a.free(want_gq);
        const want_gk = try a.alloc(u16, s_len * hk * dk);
        defer a.free(want_gk);
        const want_gv = try a.alloc(u16, s_len * hv * dv);
        defer a.free(want_gv);
        ref.gdnHfSplitQkNormV(b_conv.sliceAs(u16, s_len * conv_dim).?, want_gq, want_gk, want_gv, s_len, hk, hv, dk, dv, eps);
        try std.testing.expectEqualSlices(u16, want_gq, out_gq.buf.sliceAs(u16, s_len * hk * dk).?);
        try std.testing.expectEqualSlices(u16, want_gk, out_gk.buf.sliceAs(u16, s_len * hk * dk).?);
        try std.testing.expectEqualSlices(u16, want_gv, out_gv.buf.sliceAs(u16, s_len * hv * dv).?);

        const want_pgv = try a.alloc(u16, s_len * hc * hidden);
        defer a.free(want_pgv);
        const want_pgvn = try a.alloc(u16, s_len * hc * hidden);
        defer a.free(want_pgvn);
        ref.pleHfGateNorm(
            b_kr.sliceAs(u16, s_len * hc * hidden).?,
            b_vi.sliceAs(u16, s_len * hidden).?,
            b_si.sliceAs(u16, s_len * hc * hidden).?,
            b_nk.sliceAs(u16, hc * hidden).?,
            b_nq.sliceAs(u16, hc * hidden).?,
            b_nc.sliceAs(u16, hc * hidden).?,
            want_pgv,
            want_pgvn,
            s_len,
            hc,
            hidden,
            eps,
        );
        try expectBf16UlpLe(want_pgv, out_pgv.buf.sliceAs(u16, s_len * hc * hidden).?, 1);
        try expectBf16UlpLe(want_pgvn, out_pgvn.buf.sliceAs(u16, s_len * hc * hidden).?, 1);
    }

    // 10. ds41_split_q_yarn_rope (with zero-padded dst_stride > dn) + 11. ds41_yarn_rope_1h (out-of-place AND in-place!).
    {
        const m_rows: usize = 6;
        const h_cnt: usize = 5;
        const dn: usize = 72;
        const dr: usize = 64;
        const dst_stride: usize = 96; // > dn -> verifies trailing zero-fill!
        const half_dr = dr / 2;

        var b_qb = try ctx.allocBuffer(m_rows * h_cnt * (dn + dr) * 2);
        defer b_qb.deinit();
        var b_pos = try ctx.allocBuffer(m_rows * 4);
        defer b_pos.deinit();
        var b_invf = try ctx.allocBuffer(half_dr * 4);
        defer b_invf.deinit();
        var b_1h = try ctx.allocBuffer(m_rows * dr * 2);
        defer b_1h.deinit();
        var b_1h_inplace = try ctx.allocBuffer(m_rows * dr * 2);
        defer b_1h_inplace.deinit();

        fillRandBf16(b_qb.sliceAs(u16, m_rows * h_cnt * (dn + dr)).?, &st, -4.0, 4.0);
        for (b_pos.sliceAs(u32, m_rows).?, 0..) |*p, i| p.* = @intCast(i * 13 + 7);
        for (b_invf.sliceAs(f32, half_dr).?, 0..) |*f, i| {
            f.* = std.math.pow(f32, 10000.0, -2.0 * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(dr)));
        }
        fillRandBf16(b_1h.sliceAs(u16, m_rows * dr).?, &st, -4.0, 4.0);
        @memcpy(b_1h_inplace.sliceAs(u16, m_rows * dr).?, b_1h.sliceAs(u16, m_rows * dr).?);

        const t_qb = try b_qb.asTensor(&.{ @intCast(m_rows), @intCast(h_cnt), @intCast(dn + dr) }, .bfloat16);
        const t_pos = try b_pos.asTensor(&.{@intCast(m_rows)}, .uint32);
        const t_invf = try b_invf.asTensor(&.{@intCast(half_dr)}, .float32);
        const t_1h = try b_1h.asTensor(&.{ @intCast(m_rows), @intCast(dr) }, .bfloat16);
        const t_1h_ip = try b_1h_inplace.asTensor(&.{ @intCast(m_rows), @intCast(dr) }, .bfloat16);

        var out_nope = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(h_cnt), @intCast(dst_stride) }, .bfloat16);
        defer out_nope.deinit();
        @memset(out_nope.buf.sliceAs(u16, m_rows * h_cnt * dst_stride).?, 0x5555);
        var out_pe = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(h_cnt), @intCast(dr) }, .bfloat16);
        defer out_pe.deinit();
        var out_1h = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(dr) }, .bfloat16);
        defer out_1h.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2b.encodeDs41SplitQYarnRope(&ctx, &enc, t_qb, t_pos, t_invf, out_nope.tensor, out_pe.tensor, @intCast(m_rows), @intCast(h_cnt), @intCast(dn), @intCast(dr), @intCast(dst_stride));
        try wave2b.encodeDs41YarnRope1h(&ctx, &enc, t_1h, t_pos, t_invf, out_1h.tensor, @intCast(m_rows), @intCast(dr));
        try wave2b.encodeDs41YarnRope1h(&ctx, &enc, t_1h_ip, t_pos, t_invf, t_1h_ip, @intCast(m_rows), @intCast(dr));
        enc.end();
        _ = try cb.commitAndWait();

        try out_nope.expectGuardIntact();
        try out_pe.expectGuardIntact();
        try out_1h.expectGuardIntact();

        const want_nope = try a.alloc(u16, m_rows * h_cnt * dst_stride);
        defer a.free(want_nope);
        const want_pe = try a.alloc(u16, m_rows * h_cnt * dr);
        defer a.free(want_pe);
        const want_1h = try a.alloc(u16, m_rows * dr);
        defer a.free(want_1h);

        ref.ds41SplitQYarnRope(b_qb.sliceAs(u16, m_rows * h_cnt * (dn + dr)).?, b_pos.sliceAs(u32, m_rows).?, b_invf.sliceAs(f32, half_dr).?, want_nope, want_pe, m_rows, h_cnt, dn, dr, dst_stride);
        ref.ds41YarnRope1h(b_1h.sliceAs(u16, m_rows * dr).?, b_pos.sliceAs(u32, m_rows).?, b_invf.sliceAs(f32, half_dr).?, want_1h, m_rows, dr);

        try std.testing.expectEqualSlices(u16, want_nope, out_nope.buf.sliceAs(u16, m_rows * h_cnt * dst_stride).?);
        try expectBf16UlpLe(want_pe, out_pe.buf.sliceAs(u16, m_rows * h_cnt * dr).?, 1);
        try expectBf16UlpLe(want_1h, out_1h.buf.sliceAs(u16, m_rows * dr).?, 1);
        try expectBf16UlpLe(want_1h, b_1h_inplace.sliceAs(u16, m_rows * dr).?, 1);
    }
}

test "gpu: wave2 family5 MoeRouterScatterCore parity (5 KGDAG graphs + 20/20 zero-atomic determinism)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "wave2 family5 MoeRouterScatterCore parity");

    var st: u64 = 0x2B05_F505;
    const a = std.testing.allocator;

    // 12. q4_moe_topk_csr_pack (with explicit exact ties to prove deterministic lowest-index-wins).
    {
        const m_rows: usize = 6;
        const n_exp: usize = 32;
        const top_k: usize = 4;
        const tot_assign = m_rows * top_k;

        var b_probs = try ctx.allocBuffer(m_rows * n_exp * 2);
        defer b_probs.deinit();
        const p_sl = b_probs.sliceAs(u16, m_rows * n_exp).?;
        fillRandBf16(p_sl, &st, 0.01, 0.99);
        // Inject exact tie in row 0 and all-zeros in row 5 (fallback 1/K weights).
        p_sl[3] = qs.f32ToBf16(1.0);
        p_sl[7] = qs.f32ToBf16(1.0);
        p_sl[15] = qs.f32ToBf16(1.0);
        @memset(p_sl[5 * n_exp .. 6 * n_exp], 0);
        const t_probs = try b_probs.asTensor(&.{ @intCast(m_rows), @intCast(n_exp) }, .bfloat16);

        var out_eo = try GuardedOutTensor.init(&ctx, &.{@intCast(n_exp + 1)}, .uint32);
        defer out_eo.deinit();
        var out_ti = try GuardedOutTensor.init(&ctx, &.{@intCast(tot_assign)}, .uint32);
        defer out_ti.deinit();
        var out_di = try GuardedOutTensor.init(&ctx, &.{@intCast(tot_assign)}, .uint32);
        defer out_di.deinit();
        var out_si = try GuardedOutTensor.init(&ctx, &.{@intCast(tot_assign)}, .uint32);
        defer out_si.deinit();
        var out_rw = try GuardedOutTensor.init(&ctx, &.{@intCast(tot_assign)}, .float32);
        defer out_rw.deinit();
        var out_tss = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(top_k) }, .uint32);
        defer out_tss.deinit();
        var out_trw = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(top_k) }, .float32);
        defer out_trw.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2b.encodeQ4MoeTopkCsrPack(&ctx, &enc, t_probs, out_eo.tensor, out_ti.tensor, out_di.tensor, out_si.tensor, out_rw.tensor, out_tss.tensor, out_trw.tensor, @intCast(m_rows), @intCast(n_exp), @intCast(top_k));
        enc.end();
        _ = try cb.commitAndWait();

        try out_eo.expectGuardIntact();
        try out_ti.expectGuardIntact();
        try out_di.expectGuardIntact();
        try out_si.expectGuardIntact();
        try out_rw.expectGuardIntact();
        try out_tss.expectGuardIntact();
        try out_trw.expectGuardIntact();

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
        try std.testing.expectEqualSlices(u32, want_eo, out_eo.buf.sliceAs(u32, n_exp + 1).?);
        try std.testing.expectEqualSlices(u32, want_ti, out_ti.buf.sliceAs(u32, tot_assign).?);
        try std.testing.expectEqualSlices(u32, want_di, out_di.buf.sliceAs(u32, tot_assign).?);
        try std.testing.expectEqualSlices(u32, want_si, out_si.buf.sliceAs(u32, tot_assign).?);
        try expectF32Close(want_rw, out_rw.buf.sliceAs(f32, tot_assign).?, 1e-6, 1e-6);
        try std.testing.expectEqualSlices(u32, want_tss, out_tss.buf.sliceAs(u32, tot_assign).?);
        try expectF32Close(want_trw, out_trw.buf.sliceAs(f32, tot_assign).?, 1e-6, 1e-6);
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

        var b_logits = try ctx.allocBuffer(m_rows * n_exp * 2);
        defer b_logits.deinit();
        var b_bias = try ctx.allocBuffer(n_exp * 4);
        defer b_bias.deinit();
        const l_sl = b_logits.sliceAs(u16, m_rows * n_exp).?;
        fillRandBf16(l_sl, &st, -8.0, 4.0);
        // Row 4: all NaNs to prove sentinel guard emits strictly valid unique expert IDs in [0, E)!
        @memset(l_sl[4 * n_exp .. 5 * n_exp], 0x7FC0);
        for (b_bias.sliceAs(f32, n_exp).?) |*v| v.* = randUniform(&st, -0.5, 0.5);

        const t_logits = try b_logits.asTensor(&.{ @intCast(m_rows), @intCast(n_exp) }, .bfloat16);
        const t_bias = try b_bias.asTensor(&.{@intCast(n_exp)}, .float32);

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
            var out_eo = try GuardedOutTensor.init(&ctx, &.{@intCast(n_exp + 1)}, .uint32);
            defer out_eo.deinit();
            var out_ti = try GuardedOutTensor.init(&ctx, &.{@intCast(tot_assign)}, .uint32);
            defer out_ti.deinit();
            var out_di = try GuardedOutTensor.init(&ctx, &.{@intCast(tot_assign)}, .uint32);
            defer out_di.deinit();
            var out_si = try GuardedOutTensor.init(&ctx, &.{@intCast(tot_assign)}, .uint32);
            defer out_si.deinit();
            var out_rw = try GuardedOutTensor.init(&ctx, &.{@intCast(tot_assign)}, .float32);
            defer out_rw.deinit();
            var out_tss = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(top_k) }, .uint32);
            defer out_tss.deinit();
            var out_trw = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(top_k) }, .float32);
            defer out_trw.deinit();

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try wave2b.encodeDs41MoeRouterCsr(
                &ctx,
                &enc,
                t_logits,
                t_bias,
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

            try out_eo.expectGuardIntact();
            try out_ti.expectGuardIntact();
            try out_di.expectGuardIntact();
            try out_si.expectGuardIntact();
            try out_rw.expectGuardIntact();
            try out_tss.expectGuardIntact();
            try out_trw.expectGuardIntact();

            ref.ds41MoeRouterCsr(l_sl, b_bias.sliceAs(f32, n_exp).?, want_eo, want_ti, want_di, want_si, want_rw, want_tss, want_trw, m_rows, n_exp, top_k, n_group, topk_group, sf, true, rsf);
            try std.testing.expectEqualSlices(u32, want_eo, out_eo.buf.sliceAs(u32, n_exp + 1).?);
            try std.testing.expectEqualSlices(u32, want_ti, out_ti.buf.sliceAs(u32, tot_assign).?);
            try std.testing.expectEqualSlices(u32, want_di, out_di.buf.sliceAs(u32, tot_assign).?);
            try std.testing.expectEqualSlices(u32, want_si, out_si.buf.sliceAs(u32, tot_assign).?);
            try expectF32Close(want_rw, out_rw.buf.sliceAs(f32, tot_assign).?, 1e-5, 1e-6);
            try std.testing.expectEqualSlices(u32, want_tss, out_tss.buf.sliceAs(u32, tot_assign).?);
            try expectF32Close(want_trw, out_trw.buf.sliceAs(f32, tot_assign).?, 1e-5, 1e-6);
        }
    }

    // 14. ds41_weighted_scatter_add + 15. ds41_grouped_woa.
    {
        const m_rows: usize = 6;
        const d_dim: usize = 311;
        const tot_assign: usize = 24;

        var b_down = try ctx.allocBuffer(tot_assign * d_dim * 2);
        defer b_down.deinit();
        var b_si = try ctx.allocBuffer(tot_assign * 4);
        defer b_si.deinit();
        var b_rw = try ctx.allocBuffer(tot_assign * 4);
        defer b_rw.deinit();
        fillRandBf16(b_down.sliceAs(u16, tot_assign * d_dim).?, &st, -3.0, 3.0);
        for (b_si.sliceAs(u32, tot_assign).?, 0..) |*s, i| s.* = @intCast((i * 5 + 1) % m_rows);
        for (b_rw.sliceAs(f32, tot_assign).?) |*w| w.* = randUniform(&st, 0.05, 0.95);

        const t_down = try b_down.asTensor(&.{ @intCast(tot_assign), @intCast(d_dim) }, .bfloat16);
        const t_si = try b_si.asTensor(&.{@intCast(tot_assign)}, .uint32);
        const t_rw = try b_rw.asTensor(&.{@intCast(tot_assign)}, .float32);
        var out_sc = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(d_dim) }, .float32);
        defer out_sc.deinit();

        const og: usize = 4;
        const ol: usize = 8;
        const group_in: usize = 160;
        var b_oh = try ctx.allocBuffer(m_rows * og * group_in * 2);
        defer b_oh.deinit();
        var b_woa = try ctx.allocBuffer(og * ol * group_in * 2);
        defer b_woa.deinit();
        fillRandBf16(b_oh.sliceAs(u16, m_rows * og * group_in).?, &st, -2.0, 2.0);
        fillRandBf16(b_woa.sliceAs(u16, og * ol * group_in).?, &st, -0.5, 0.5);
        const t_oh = try b_oh.asTensor(&.{ @intCast(m_rows), @intCast(og), @intCast(group_in) }, .bfloat16);
        const t_woa = try b_woa.asTensor(&.{ @intCast(og), @intCast(ol), @intCast(group_in) }, .bfloat16);
        var out_lora = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(og * ol) }, .bfloat16);
        defer out_lora.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2b.encodeDs41WeightedScatterAdd(&ctx, &enc, t_down, t_si, t_rw, out_sc.tensor, @intCast(m_rows), @intCast(d_dim), @intCast(tot_assign));
        try wave2b.encodeDs41GroupedWoa(&ctx, &enc, t_oh, t_woa, out_lora.tensor, @intCast(m_rows), @intCast(og), @intCast(ol), @intCast(group_in));
        enc.end();
        _ = try cb.commitAndWait();

        try out_sc.expectGuardIntact();
        try out_lora.expectGuardIntact();

        const want_sc = try a.alloc(f32, m_rows * d_dim);
        defer a.free(want_sc);
        ref.ds41WeightedScatterAdd(b_down.sliceAs(u16, tot_assign * d_dim).?, b_si.sliceAs(u32, tot_assign).?, b_rw.sliceAs(f32, tot_assign).?, want_sc, m_rows, d_dim, tot_assign);
        try std.testing.expectEqualSlices(f32, want_sc, out_sc.buf.sliceAs(f32, m_rows * d_dim).?);

        const want_lora = try a.alloc(u16, m_rows * og * ol);
        defer a.free(want_lora);
        ref.ds41GroupedWoa(b_oh.sliceAs(u16, m_rows * og * group_in).?, b_woa.sliceAs(u16, og * ol * group_in).?, want_lora, m_rows, og, ol, group_in);
        try std.testing.expectEqualSlices(u16, want_lora, out_lora.buf.sliceAs(u16, m_rows * og * ol).?);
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

        var b_probs = try ctx.allocBuffer(m_rows * n_exp * 2);
        defer b_probs.deinit();
        fillRandBf16(b_probs.sliceAs(u16, m_rows * n_exp).?, &st, 0.05, 0.95);
        const t_probs = try b_probs.asTensor(&.{ @intCast(m_rows), @intCast(n_exp) }, .bfloat16);

        var out_eo = try GuardedOutTensor.init(&ctx, &.{@intCast(n_exp + 1)}, .uint32);
        defer out_eo.deinit();
        var out_ti = try GuardedOutTensor.init(&ctx, &.{@intCast(tot_assign)}, .uint32);
        defer out_ti.deinit();
        var out_di = try GuardedOutTensor.init(&ctx, &.{@intCast(tot_assign)}, .uint32);
        defer out_di.deinit();
        var out_si = try GuardedOutTensor.init(&ctx, &.{@intCast(tot_assign)}, .uint32);
        defer out_si.deinit();
        var out_rw = try GuardedOutTensor.init(&ctx, &.{@intCast(tot_assign)}, .float32);
        defer out_rw.deinit();
        var out_tss = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(top_k) }, .uint32);
        defer out_tss.deinit();
        var out_trw = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(top_k) }, .float32);
        defer out_trw.deinit();

        var b_down = try ctx.allocBuffer(tot_assign * d_dim * 2);
        defer b_down.deinit();
        fillRandBf16(b_down.sliceAs(u16, tot_assign * d_dim).?, &st, -4.0, 4.0);
        const t_down = try b_down.asTensor(&.{ @intCast(tot_assign), @intCast(d_dim) }, .bfloat16);

        var out_gather = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(d_dim) }, .bfloat16);
        defer out_gather.deinit();

        // First run router CSR pack -> tok_sorted_slots + tok_route_weights, then gather-reduce.
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try wave2b.encodeQ4MoeTopkCsrPack(&ctx, &enc, t_probs, out_eo.tensor, out_ti.tensor, out_di.tensor, out_si.tensor, out_rw.tensor, out_tss.tensor, out_trw.tensor, @intCast(m_rows), @intCast(n_exp), @intCast(top_k));
            try wave2b.encodeMoeWeightedGatherReduce(&ctx, &enc, t_down, out_tss.tensor, out_trw.tensor, out_gather.tensor, @intCast(m_rows), @intCast(d_dim), @intCast(top_k), @intCast(tot_assign));
            enc.end();
            _ = try cb.commitAndWait();
        }
        try out_tss.expectGuardIntact();
        try out_trw.expectGuardIntact();
        try out_gather.expectGuardIntact();

        const want_gather = try a.alloc(u16, m_rows * d_dim);
        defer a.free(want_gather);
        ref.moeWeightedGatherReduce(
            b_down.sliceAs(u16, tot_assign * d_dim).?,
            out_tss.buf.sliceAs(u32, tot_assign).?,
            out_trw.buf.sliceAs(f32, tot_assign).?,
            want_gather,
            m_rows,
            d_dim,
            top_k,
            tot_assign,
        );
        const baseline = try a.dupe(u16, out_gather.buf.sliceAs(u16, m_rows * d_dim).?);
        defer a.free(baseline);
        // Exact 0.00e0 (0-ULP) parity with CPU oracle.
        try std.testing.expectEqualSlices(u16, want_gather, baseline);

        // 20/20 repeat determinism: every run must match baseline bit-for-bit (0-ULP).
        for (0..20) |_| {
            @memset(out_gather.buf.sliceAs(u16, m_rows * d_dim).?, 0xDEAD);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try wave2b.encodeMoeWeightedGatherReduce(&ctx, &enc, t_down, out_tss.tensor, out_trw.tensor, out_gather.tensor, @intCast(m_rows), @intCast(d_dim), @intCast(top_k), @intCast(tot_assign));
            enc.end();
            _ = try cb.commitAndWait();
            try out_gather.expectGuardIntact();
            try std.testing.expectEqualSlices(u16, baseline, out_gather.buf.sliceAs(u16, m_rows * d_dim).?);
        }
    }
}

test "gpu: wave2 family6 SeqPoolConvAttnCore parity (6 KGDAG graphs)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "wave2 family6 SeqPoolConvAttnCore parity");

    var st: u64 = 0x2B06_F606;
    const a = std.testing.allocator;

    // 16. q4_gdn_causal_conv1d_silu (both has_prev=false prefill AND has_prev=true decode s_len=1 < k_conv-1).
    {
        const conv_dim: usize = 277;
        const k_conv: usize = 4;
        const state_len = k_conv - 1;
        const s_prefill: usize = 6;
        const s_decode: usize = 1;

        var b_qkv_p = try ctx.allocBuffer(s_prefill * conv_dim * 2);
        defer b_qkv_p.deinit();
        var b_qkv_d = try ctx.allocBuffer(s_decode * conv_dim * 2);
        defer b_qkv_d.deinit();
        var b_prev = try ctx.allocBuffer(state_len * conv_dim * 2);
        defer b_prev.deinit();
        var b_w = try ctx.allocBuffer(conv_dim * k_conv * 2);
        defer b_w.deinit();
        fillRandBf16(b_qkv_p.sliceAs(u16, s_prefill * conv_dim).?, &st, -3.0, 3.0);
        fillRandBf16(b_qkv_d.sliceAs(u16, s_decode * conv_dim).?, &st, -3.0, 3.0);
        fillRandBf16(b_prev.sliceAs(u16, state_len * conv_dim).?, &st, -3.0, 3.0);
        fillRandBf16(b_w.sliceAs(u16, conv_dim * k_conv).?, &st, -1.0, 1.0);

        const t_qkv_p = try b_qkv_p.asTensor(&.{ @intCast(s_prefill), @intCast(conv_dim) }, .bfloat16);
        const t_qkv_d = try b_qkv_d.asTensor(&.{ @intCast(s_decode), @intCast(conv_dim) }, .bfloat16);
        const t_prev = try b_prev.asTensor(&.{ @intCast(state_len), @intCast(conv_dim) }, .bfloat16);
        const t_w = try b_w.asTensor(&.{ @intCast(conv_dim), @intCast(k_conv) }, .bfloat16);

        var out_cp = try GuardedOutTensor.init(&ctx, &.{ @intCast(s_prefill), @intCast(conv_dim) }, .bfloat16);
        defer out_cp.deinit();
        var out_sp = try GuardedOutTensor.init(&ctx, &.{ @intCast(state_len), @intCast(conv_dim) }, .bfloat16);
        defer out_sp.deinit();
        var out_cd = try GuardedOutTensor.init(&ctx, &.{ @intCast(s_decode), @intCast(conv_dim) }, .bfloat16);
        defer out_cd.deinit();
        var out_sd = try GuardedOutTensor.init(&ctx, &.{ @intCast(state_len), @intCast(conv_dim) }, .bfloat16);
        defer out_sd.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2b.encodeGdnCausalConv1dSilu(&ctx, &enc, t_qkv_p, t_prev, t_w, out_cp.tensor, out_sp.tensor, @intCast(s_prefill), @intCast(conv_dim), @intCast(k_conv), false);
        try wave2b.encodeGdnCausalConv1dSilu(&ctx, &enc, t_qkv_d, out_sp.tensor, t_w, out_cd.tensor, out_sd.tensor, @intCast(s_decode), @intCast(conv_dim), @intCast(k_conv), true);
        enc.end();
        _ = try cb.commitAndWait();

        try out_cp.expectGuardIntact();
        try out_sp.expectGuardIntact();
        try out_cd.expectGuardIntact();
        try out_sd.expectGuardIntact();

        const want_cp = try a.alloc(u16, s_prefill * conv_dim);
        defer a.free(want_cp);
        const want_sp = try a.alloc(u16, state_len * conv_dim);
        defer a.free(want_sp);
        const want_cd = try a.alloc(u16, s_decode * conv_dim);
        defer a.free(want_cd);
        const want_sd = try a.alloc(u16, state_len * conv_dim);
        defer a.free(want_sd);

        ref.gdnCausalConv1dSilu(b_qkv_p.sliceAs(u16, s_prefill * conv_dim).?, b_prev.sliceAs(u16, state_len * conv_dim).?, b_w.sliceAs(u16, conv_dim * k_conv).?, want_cp, want_sp, s_prefill, conv_dim, k_conv, false);
        ref.gdnCausalConv1dSilu(b_qkv_d.sliceAs(u16, s_decode * conv_dim).?, want_sp, b_w.sliceAs(u16, conv_dim * k_conv).?, want_cd, want_sd, s_decode, conv_dim, k_conv, true);

        try expectBf16UlpLe(want_cp, out_cp.buf.sliceAs(u16, s_prefill * conv_dim).?, 1);
        try std.testing.expectEqualSlices(u16, want_sp, out_sp.buf.sliceAs(u16, state_len * conv_dim).?);
        try expectBf16UlpLe(want_cd, out_cd.buf.sliceAs(u16, s_decode * conv_dim).?, 1);
        try std.testing.expectEqualSlices(u16, want_sd, out_sd.buf.sliceAs(u16, state_len * conv_dim).?);
    }

    // 17. q4_qsa_mean_pool + 18. ds41_compress2x_mean + 19. ds41_compress2x_kv (gated AND ungated).
    {
        const kv_len: usize = 19; // partial final block for blk_size=4
        const blk_size: usize = 4;
        const d_idx: usize = 67;
        const b_start: usize = 1;
        const nb: usize = 5;

        var b_rk = try ctx.allocBuffer(kv_len * d_idx * 2);
        defer b_rk.deinit();
        fillRandBf16(b_rk.sliceAs(u16, kv_len * d_idx).?, &st, -4.0, 4.0);
        const t_rk = try b_rk.asTensor(&.{ @intCast(kv_len), @intCast(d_idx) }, .bfloat16);
        var out_pk = try GuardedOutTensor.init(&ctx, &.{ @intCast(nb), @intCast(d_idx) }, .bfloat16);
        defer out_pk.deinit();
        @memset(out_pk.buf.sliceAs(u16, nb * d_idx).?, 0x3C00);

        const g_start: usize = 2;
        const g_end: usize = 7;
        const kvr: usize = 96;
        const dr: usize = 32;
        const eps: f32 = 1e-6;
        var b_rkv = try ctx.allocBuffer(2 * g_end * kvr * 2);
        defer b_rkv.deinit();
        var b_rgate = try ctx.allocBuffer(2 * g_end * kvr * 2);
        defer b_rgate.deinit();
        var b_rpe = try ctx.allocBuffer(2 * g_end * dr * 2);
        defer b_rpe.deinit();
        var b_cnorm = try ctx.allocBuffer(kvr * 2);
        defer b_cnorm.deinit();
        fillRandBf16(b_rkv.sliceAs(u16, 2 * g_end * kvr).?, &st, -3.0, 3.0);
        fillRandBf16(b_rgate.sliceAs(u16, 2 * g_end * kvr).?, &st, -4.0, 4.0);
        fillRandBf16(b_rpe.sliceAs(u16, 2 * g_end * dr).?, &st, -3.0, 3.0);
        fillRandBf16(b_cnorm.sliceAs(u16, kvr).?, &st, 0.5, 1.5);

        const t_rkv = try b_rkv.asTensor(&.{ @intCast(2 * g_end), @intCast(kvr) }, .bfloat16);
        const t_rgate = try b_rgate.asTensor(&.{ @intCast(2 * g_end), @intCast(kvr) }, .bfloat16);
        const t_rpe = try b_rpe.asTensor(&.{ @intCast(2 * g_end), @intCast(dr) }, .bfloat16);
        const t_cnorm = try b_cnorm.asTensor(&.{@intCast(kvr)}, .bfloat16);

        var out_cmean = try GuardedOutTensor.init(&ctx, &.{ @intCast(g_end), @intCast(kvr) }, .bfloat16);
        defer out_cmean.deinit();
        @memset(out_cmean.buf.sliceAs(u16, g_end * kvr).?, 0x2222);

        var out_ckv_g = try GuardedOutTensor.init(&ctx, &.{ @intCast(g_end), @intCast(kvr) }, .bfloat16);
        defer out_ckv_g.deinit();
        @memset(out_ckv_g.buf.sliceAs(u16, g_end * kvr).?, 0x3333);
        var out_cpe_g = try GuardedOutTensor.init(&ctx, &.{ @intCast(g_end), @intCast(dr) }, .bfloat16);
        defer out_cpe_g.deinit();
        @memset(out_cpe_g.buf.sliceAs(u16, g_end * dr).?, 0x4444);

        var out_ckv_u = try GuardedOutTensor.init(&ctx, &.{ @intCast(g_end), @intCast(kvr) }, .bfloat16);
        defer out_ckv_u.deinit();
        @memset(out_ckv_u.buf.sliceAs(u16, g_end * kvr).?, 0x5555);
        var out_cpe_u = try GuardedOutTensor.init(&ctx, &.{ @intCast(g_end), @intCast(dr) }, .bfloat16);
        defer out_cpe_u.deinit();
        @memset(out_cpe_u.buf.sliceAs(u16, g_end * dr).?, 0x6666);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2b.encodeQsaMeanPool(&ctx, &enc, t_rk, out_pk.tensor, @intCast(kv_len), @intCast(blk_size), @intCast(d_idx), @intCast(b_start), @intCast(nb));
        try wave2b.encodeDs41Compress2xMean(&ctx, &enc, t_rkv, out_cmean.tensor, @intCast(g_start), @intCast(g_end), @intCast(kvr));
        try wave2b.encodeDs41Compress2xKv(&ctx, &enc, t_rkv, t_rgate, t_rpe, t_cnorm, out_ckv_g.tensor, out_cpe_g.tensor, @intCast(g_start), @intCast(g_end), @intCast(kvr), @intCast(dr), true, eps);
        try wave2b.encodeDs41Compress2xKv(&ctx, &enc, t_rkv, t_rgate, t_rpe, t_cnorm, out_ckv_u.tensor, out_cpe_u.tensor, @intCast(g_start), @intCast(g_end), @intCast(kvr), @intCast(dr), false, eps);
        enc.end();
        _ = try cb.commitAndWait();

        try out_pk.expectGuardIntact();
        try out_cmean.expectGuardIntact();
        try out_ckv_g.expectGuardIntact();
        try out_cpe_g.expectGuardIntact();
        try out_ckv_u.expectGuardIntact();
        try out_cpe_u.expectGuardIntact();

        const want_pk = try a.alloc(u16, nb * d_idx);
        defer a.free(want_pk);
        @memset(want_pk, 0x3C00);
        ref.qsaMeanPool(b_rk.sliceAs(u16, kv_len * d_idx).?, want_pk, kv_len, blk_size, d_idx, b_start, nb);
        try std.testing.expectEqualSlices(u16, want_pk, out_pk.buf.sliceAs(u16, nb * d_idx).?);

        const want_cmean = try a.alloc(u16, g_end * kvr);
        defer a.free(want_cmean);
        @memset(want_cmean, 0x2222);
        ref.ds41Compress2xMean(b_rkv.sliceAs(u16, 2 * g_end * kvr).?, want_cmean, g_start, g_end, kvr);
        try std.testing.expectEqualSlices(u16, want_cmean, out_cmean.buf.sliceAs(u16, g_end * kvr).?);

        const want_ckv = try a.alloc(u16, g_end * kvr);
        defer a.free(want_ckv);
        const want_cpe = try a.alloc(u16, g_end * dr);
        defer a.free(want_cpe);

        @memset(want_ckv, 0x3333);
        @memset(want_cpe, 0x4444);
        ref.ds41Compress2xKv(b_rkv.sliceAs(u16, 2 * g_end * kvr).?, b_rgate.sliceAs(u16, 2 * g_end * kvr).?, b_rpe.sliceAs(u16, 2 * g_end * dr).?, b_cnorm.sliceAs(u16, kvr).?, want_ckv, want_cpe, g_start, g_end, kvr, dr, true, eps);
        try expectBf16UlpLe(want_ckv, out_ckv_g.buf.sliceAs(u16, g_end * kvr).?, 1);
        try std.testing.expectEqualSlices(u16, want_cpe, out_cpe_g.buf.sliceAs(u16, g_end * dr).?);

        @memset(want_ckv, 0x5555);
        @memset(want_cpe, 0x6666);
        ref.ds41Compress2xKv(b_rkv.sliceAs(u16, 2 * g_end * kvr).?, b_rgate.sliceAs(u16, 2 * g_end * kvr).?, b_rpe.sliceAs(u16, 2 * g_end * dr).?, b_cnorm.sliceAs(u16, kvr).?, want_ckv, want_cpe, g_start, g_end, kvr, dr, false, eps);
        try std.testing.expectEqualSlices(u16, want_ckv, out_ckv_u.buf.sliceAs(u16, g_end * kvr).?);
        try std.testing.expectEqualSlices(u16, want_cpe, out_cpe_u.buf.sliceAs(u16, g_end * dr).?);
    }

    // 20. q4_masked_sdpa_bf16 (GQA hq=6, hkv=2, tree mask + fully masked row).
    {
        const hq: usize = 6;
        const hkv: usize = 2;
        const sq: usize = 5;
        const sk: usize = 9;
        const d_head: usize = 128;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d_head)));

        var b_q = try ctx.allocBuffer(hq * sq * d_head * 2);
        defer b_q.deinit();
        var b_k = try ctx.allocBuffer(hkv * sk * d_head * 2);
        defer b_k.deinit();
        var b_v = try ctx.allocBuffer(hkv * sk * d_head * 2);
        defer b_v.deinit();
        var b_m = try ctx.allocBuffer(sq * sk);
        defer b_m.deinit();

        fillRandBf16(b_q.sliceAs(u16, hq * sq * d_head).?, &st, -2.0, 2.0);
        fillRandBf16(b_k.sliceAs(u16, hkv * sk * d_head).?, &st, -2.0, 2.0);
        fillRandBf16(b_v.sliceAs(u16, hkv * sk * d_head).?, &st, -2.0, 2.0);
        const m_sl = b_m.sliceAs(u8, sq * sk).?;
        for (0..sq) |s| {
            for (0..sk) |kp| {
                // Row sq-1 is fully masked (0) to verify zero-output safety (never NaN).
                m_sl[s * sk + kp] = if (s == sq - 1) 0 else if ((kp <= s + 2) or ((s + kp) % 3 == 0)) 1 else 0;
            }
        }

        const t_q = try b_q.asTensor(&.{ @intCast(hq), @intCast(sq), @intCast(d_head) }, .bfloat16);
        const t_k = try b_k.asTensor(&.{ @intCast(hkv), @intCast(sk), @intCast(d_head) }, .bfloat16);
        const t_v = try b_v.asTensor(&.{ @intCast(hkv), @intCast(sk), @intCast(d_head) }, .bfloat16);
        const t_m = try b_m.asTensor(&.{ @intCast(sq), @intCast(sk) }, .uint8);
        var out_sdpa = try GuardedOutTensor.init(&ctx, &.{ @intCast(hq), @intCast(sq), @intCast(d_head) }, .bfloat16);
        defer out_sdpa.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2b.encodeQ4MaskedSdpaBf16(&ctx, &enc, t_q, t_k, t_v, t_m, out_sdpa.tensor, @intCast(hq), @intCast(hkv), @intCast(sq), @intCast(sk), @intCast(d_head), scale);
        enc.end();
        _ = try cb.commitAndWait();

        try out_sdpa.expectGuardIntact();
        const want = try a.alloc(u16, hq * sq * d_head);
        defer a.free(want);
        ref.q4MaskedSdpaBf16(
            b_q.sliceAs(u16, hq * sq * d_head).?,
            b_k.sliceAs(u16, hkv * sk * d_head).?,
            b_v.sliceAs(u16, hkv * sk * d_head).?,
            m_sl,
            want,
            hq,
            hkv,
            sq,
            sk,
            d_head,
            scale,
        );
        try expectBf16UlpLe(want, out_sdpa.buf.sliceAs(u16, hq * sq * d_head).?, 1);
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

        var b_qa = try ctx.allocBuffer(m_tot * h_cnt * kvr * 2);
        defer b_qa.deinit();
        var b_qp = try ctx.allocBuffer(m_tot * h_cnt * dr * 2);
        defer b_qp.deinit();
        var b_skv = try ctx.allocBuffer(kv_len * kvr * 2);
        defer b_skv.deinit();
        var b_spe = try ctx.allocBuffer(kv_len * dr * 2);
        defer b_spe.deinit();
        var b_rkv = try ctx.allocBuffer(raw_len * kvr * 2);
        defer b_rkv.deinit();
        var b_rpe = try ctx.allocBuffer(raw_len * dr * 2);
        defer b_rpe.deinit();
        var b_ids = try ctx.allocBuffer(l_b * ktop * 4);
        defer b_ids.deinit();

        fillRandBf16(b_qa.sliceAs(u16, m_tot * h_cnt * kvr).?, &st, -1.5, 1.5);
        fillRandBf16(b_qp.sliceAs(u16, m_tot * h_cnt * dr).?, &st, -1.5, 1.5);
        fillRandBf16(b_skv.sliceAs(u16, kv_len * kvr).?, &st, -1.5, 1.5);
        fillRandBf16(b_spe.sliceAs(u16, kv_len * dr).?, &st, -1.5, 1.5);
        fillRandBf16(b_rkv.sliceAs(u16, raw_len * kvr).?, &st, -1.5, 1.5);
        fillRandBf16(b_rpe.sliceAs(u16, raw_len * dr).?, &st, -1.5, 1.5);
        const ids_sl = b_ids.sliceAs(i32, l_b * ktop).?;
        for (0..l_b) |r| {
            ids_sl[r * ktop + 0] = 0;
            ids_sl[r * ktop + 1] = @intCast((r + 1) % kv_len);
            ids_sl[r * ktop + 2] = -1; // negative sentinel skipped
            ids_sl[r * ktop + 3] = @intCast((r * 2 + 1) % kv_len);
        }

        const t_qa = try b_qa.asTensor(&.{ @intCast(m_tot), @intCast(h_cnt), @intCast(kvr) }, .bfloat16);
        const t_qp = try b_qp.asTensor(&.{ @intCast(m_tot), @intCast(h_cnt), @intCast(dr) }, .bfloat16);
        const t_skv = try b_skv.asTensor(&.{ @intCast(kv_len), @intCast(kvr) }, .bfloat16);
        const t_spe = try b_spe.asTensor(&.{ @intCast(kv_len), @intCast(dr) }, .bfloat16);
        const t_rkv = try b_rkv.asTensor(&.{ @intCast(raw_len), @intCast(kvr) }, .bfloat16);
        const t_rpe = try b_rpe.asTensor(&.{ @intCast(raw_len), @intCast(dr) }, .bfloat16);
        const t_ids = try b_ids.asTensor(&.{ @intCast(l_b), @intCast(ktop) }, .int32);

        const modes = [_]struct { use_topk: bool, ratio: u32 }{
            .{ .use_topk = false, .ratio = 1 },
            .{ .use_topk = false, .ratio = 2 },
            .{ .use_topk = true, .ratio = 2 },
        };
        const want = try a.alloc(u16, m_tot * h_cnt * kvr);
        defer a.free(want);

        for (modes) |md| {
            var out_o = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_tot), @intCast(h_cnt), @intCast(kvr) }, .bfloat16);
            defer out_o.deinit();
            @memset(out_o.buf.sliceAs(u16, m_tot * h_cnt * kvr).?, 0x1234);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try wave2b.encodeDs41ChunkedMlaAttn(
                &ctx,
                &enc,
                t_qa,
                t_qp,
                t_skv,
                t_spe,
                t_rkv,
                t_rpe,
                t_ids,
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

            try out_o.expectGuardIntact();
            @memset(want, 0x1234);
            ref.ds41ChunkedMlaAttn(
                b_qa.sliceAs(u16, m_tot * h_cnt * kvr).?,
                b_qp.sliceAs(u16, m_tot * h_cnt * dr).?,
                b_skv.sliceAs(u16, kv_len * kvr).?,
                b_spe.sliceAs(u16, kv_len * dr).?,
                b_rkv.sliceAs(u16, raw_len * kvr).?,
                b_rpe.sliceAs(u16, raw_len * dr).?,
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
            try expectBf16UlpLe(want, out_o.buf.sliceAs(u16, m_tot * h_cnt * kvr).?, 1);
        }
    }
}

test "gpu: wave2 family7 TableLookupGateCore HINT4XL lookup+gate parity (1 KGDAG graph)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "wave2 family7 TableLookupGateCore parity");

    var st: u64 = 0x2B07_F707;
    const a = std.testing.allocator;

    // 22. ds41_engram_hint4xl_lookup_gate (148-byte L4G16M8-B256F records + 4KB constant LUT, d_dim > 256, out-of-range rid clamp).
    const l_rows: usize = 5;
    const hc: usize = 4;
    const d_dim: usize = 512; // 2x width=256 (exercises wrap `d % width` AND multi-stride 256-thread reduction)
    const width: usize = 256;
    const n_slots: usize = 4;
    const table_rows: usize = 17;
    const eps: f32 = 1e-6;

    var b_rec = try ctx.allocBuffer(table_rows * 148);
    defer b_rec.deinit();
    var b_rids = try ctx.allocBuffer(l_rows * n_slots * 4);
    defer b_rids.deinit();
    var b_x = try ctx.allocBuffer(l_rows * hc * d_dim * 2);
    defer b_x.deinit();
    var b_qkw = try ctx.allocBuffer(hc * d_dim * 4);
    defer b_qkw.deinit();
    var b_lut = try ctx.allocBuffer(4096);
    defer b_lut.deinit();

    const rec_sl = b_rec.sliceAs(u8, table_rows * 148).?;
    for (0..table_rows) |r| {
        const rec = rec_sl[r * 148 .. (r + 1) * 148];
        for (0..128) |i| rec[i] = @truncate(nextU64(&st));
        for (128..144) |i| rec[i] = @truncate(nextU64(&st));
        const sc: f32 = randUniform(&st, 0.002, 0.05);
        std.mem.writeInt(u32, rec[144..148], @bitCast(sc), .little);
    }
    const rids_sl = b_rids.sliceAs(u32, l_rows * n_slots).?;
    for (rids_sl, 0..) |*rid, i| {
        // Include an out-of-range row id to exercise `min(rid, table_rows - 1)` clamping!
        rid.* = if (i == 3) 999 else @intCast((i * 7 + 2) % table_rows);
    }
    fillRandBf16(b_x.sliceAs(u16, l_rows * hc * d_dim).?, &st, -2.5, 2.5);
    // Mix positive & negative qk_w streams so both `dot > 0` and `dot < 0` gate branches execute!
    const qkw_sl = b_qkw.sliceAs(f32, hc * d_dim).?;
    for (0..hc) |j| {
        const sign: f32 = if ((j & 1) == 0) 1.0 else -1.0;
        for (0..d_dim) |d| qkw_sl[j * d_dim + d] = sign * randUniform(&st, 0.2, 1.8);
    }
    const lut_sl = b_lut.sliceAs(i8, 4096).?;
    for (lut_sl, 0..) |*lv, i| {
        const raw: i32 = @as(i32, @intCast(i % 255)) - 127;
        lv.* = @intCast(raw);
    }

    const t_rec = try b_rec.asTensor(&.{@intCast(table_rows * 148)}, .uint8);
    const t_rids = try b_rids.asTensor(&.{ @intCast(l_rows), @intCast(n_slots) }, .uint32);
    const t_x = try b_x.asTensor(&.{ @intCast(l_rows), @intCast(hc), @intCast(d_dim) }, .bfloat16);
    const t_qkw = try b_qkw.asTensor(&.{ @intCast(hc), @intCast(d_dim) }, .float32);
    const t_lut = try b_lut.asTensor(&.{4096}, .int8);

    var out_t = try GuardedOutTensor.init(&ctx, &.{ @intCast(l_rows), @intCast(hc), @intCast(d_dim) }, .bfloat16);
    defer out_t.deinit();

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try wave2b.encodeDs41EngramHint4xlLookupGate(
        &ctx,
        &enc,
        t_rec,
        t_rids,
        t_x,
        t_qkw,
        t_lut,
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

    try out_t.expectGuardIntact();
    const want = try a.alloc(u16, l_rows * hc * d_dim);
    defer a.free(want);
    ref.ds41EngramHint4xlLookupGate(rec_sl, rids_sl, b_x.sliceAs(u16, l_rows * hc * d_dim).?, qkw_sl, lut_sl, want, l_rows, hc, d_dim, n_slots, table_rows, width, eps);
    try expectBf16UlpLe(want, out_t.buf.sliceAs(u16, l_rows * hc * d_dim).?, 1);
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

        var b_probs = try ctx.allocBuffer(m_rows * n_exp_over * 2);
        defer b_probs.deinit();
        var b_bias = try ctx.allocBuffer(n_exp_over * 4);
        defer b_bias.deinit();
        var b_eo = try ctx.allocBuffer((n_exp_over + 1) * 4);
        defer b_eo.deinit();
        var b_u32 = try ctx.allocBuffer(tot_assign * 4);
        defer b_u32.deinit();
        var b_f32 = try ctx.allocBuffer(tot_assign * 4);
        defer b_f32.deinit();

        const t_probs = try b_probs.asTensor(&.{ @intCast(m_rows), @intCast(n_exp_over) }, .bfloat16);
        const t_bias = try b_bias.asTensor(&.{@intCast(n_exp_over)}, .float32);
        const t_eo = try b_eo.asTensor(&.{@intCast(n_exp_over + 1)}, .uint32);
        const t_u32 = try b_u32.asTensor(&.{@intCast(tot_assign)}, .uint32);
        const t_f32 = try b_f32.asTensor(&.{@intCast(tot_assign)}, .float32);

        var out_tss = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(top_k) }, .uint32);
        defer out_tss.deinit();
        @memset(out_tss.buf.sliceAs(u32, tot_assign).?, 0xDEADBEEF);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        // E=520 > 512 (PROBE-A), top_k=17 > 16, top_k > E, m_rows * top_k u32 overflow
        try std.testing.expectError(error.InvalidShape, wave2b.encodeQ4MoeTopkCsrPack(&ctx, &enc, t_probs, t_eo, t_u32, t_u32, t_u32, t_f32, out_tss.tensor, t_f32, @intCast(m_rows), @intCast(n_exp_over), @intCast(top_k)));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeQ4MoeTopkCsrPack(&ctx, &enc, t_probs, t_eo, t_u32, t_u32, t_u32, t_f32, out_tss.tensor, t_f32, 1, 64, 17));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeQ4MoeTopkCsrPack(&ctx, &enc, t_probs, t_eo, t_u32, t_u32, t_u32, t_f32, out_tss.tensor, t_f32, 1, 4, 8));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeQ4MoeTopkCsrPack(&ctx, &enc, t_probs, t_eo, t_u32, t_u32, t_u32, t_f32, out_tss.tensor, t_f32, 0x40000000, 64, 4));
        // DS41 router: E=520, n_group=65 (> 64), E % n_group != 0, topk_group == 0, topk_group > n_group
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41MoeRouterCsr(&ctx, &enc, t_probs, t_bias, t_eo, t_u32, t_u32, t_u32, t_f32, out_tss.tensor, t_f32, @intCast(m_rows), @intCast(n_exp_over), @intCast(top_k), 8, 4, 0, true, true, 1.0));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41MoeRouterCsr(&ctx, &enc, t_probs, t_bias, t_eo, t_u32, t_u32, t_u32, t_f32, out_tss.tensor, t_f32, 4, 64, 4, 65, 4, 0, true, true, 1.0));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41MoeRouterCsr(&ctx, &enc, t_probs, t_bias, t_eo, t_u32, t_u32, t_u32, t_f32, out_tss.tensor, t_f32, 4, 64, 4, 6, 2, 0, true, true, 1.0));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41MoeRouterCsr(&ctx, &enc, t_probs, t_bias, t_eo, t_u32, t_u32, t_u32, t_f32, out_tss.tensor, t_f32, 4, 64, 4, 8, 0, 0, true, true, 1.0));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41MoeRouterCsr(&ctx, &enc, t_probs, t_bias, t_eo, t_u32, t_u32, t_u32, t_f32, out_tss.tensor, t_f32, 4, 64, 4, 8, 9, 0, true, true, 1.0));
        enc.end();
        _ = try cb.commitAndWait();

        try out_tss.expectGuardIntact();
        for (out_tss.buf.sliceAs(u32, tot_assign).?) |v| try std.testing.expectEqual(@as(u32, 0xDEADBEEF), v);
    }

    // ── PROBE-B turned around (MoeWeightedGatherReduce undersized out / inputs / dtype) ──
    {
        const m_rows: usize = 4;
        const d_dim: usize = 64;
        const top_k: usize = 4;
        const tot_assign = m_rows * top_k;

        var b_down = try ctx.allocBuffer(tot_assign * d_dim * 2);
        defer b_down.deinit();
        var b_down_small = try ctx.allocBuffer(4 * d_dim * 2);
        defer b_down_small.deinit();
        var b_slots = try ctx.allocBuffer(tot_assign * 4);
        defer b_slots.deinit();
        var b_slots_small = try ctx.allocBuffer(4 * 4);
        defer b_slots_small.deinit();
        var b_wts = try ctx.allocBuffer(tot_assign * 4);
        defer b_wts.deinit();
        var b_wts_small = try ctx.allocBuffer(4 * 4);
        defer b_wts_small.deinit();
        var b_out_f32 = try ctx.allocBuffer(m_rows * d_dim * 4);
        defer b_out_f32.deinit();

        const t_down = try b_down.asTensor(&.{ @intCast(tot_assign), @intCast(d_dim) }, .bfloat16);
        const t_down_small = try b_down_small.asTensor(&.{ 4, @intCast(d_dim) }, .bfloat16);
        const t_slots = try b_slots.asTensor(&.{ @intCast(m_rows), @intCast(top_k) }, .uint32);
        const t_slots_small = try b_slots_small.asTensor(&.{4}, .uint32);
        const t_wts = try b_wts.asTensor(&.{ @intCast(m_rows), @intCast(top_k) }, .float32);
        const t_wts_small = try b_wts_small.asTensor(&.{4}, .float32);
        const t_out_f32 = try b_out_f32.asTensor(&.{ @intCast(m_rows), @intCast(d_dim) }, .float32);

        // Exact PROBE-B: m_rows=4, d_dim=64, output declared [1, 64]
        var out_probe_b = try GuardedOutTensor.init(&ctx, &.{ 1, @intCast(d_dim) }, .bfloat16);
        defer out_probe_b.deinit();
        @memset(out_probe_b.buf.sliceAs(u16, d_dim).?, 0x5A5A);

        var out_ok = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(d_dim) }, .bfloat16);
        defer out_ok.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(error.InvalidShape, wave2b.encodeMoeWeightedGatherReduce(&ctx, &enc, t_down, t_slots, t_wts, out_probe_b.tensor, @intCast(m_rows), @intCast(d_dim), @intCast(top_k), @intCast(tot_assign)));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeMoeWeightedGatherReduce(&ctx, &enc, t_down_small, t_slots, t_wts, out_ok.tensor, @intCast(m_rows), @intCast(d_dim), @intCast(top_k), @intCast(tot_assign)));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeMoeWeightedGatherReduce(&ctx, &enc, t_down, t_slots_small, t_wts, out_ok.tensor, @intCast(m_rows), @intCast(d_dim), @intCast(top_k), @intCast(tot_assign)));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeMoeWeightedGatherReduce(&ctx, &enc, t_down, t_slots, t_wts_small, out_ok.tensor, @intCast(m_rows), @intCast(d_dim), @intCast(top_k), @intCast(tot_assign)));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeMoeWeightedGatherReduce(&ctx, &enc, t_down, t_slots, t_wts, t_out_f32, @intCast(m_rows), @intCast(d_dim), @intCast(top_k), @intCast(tot_assign)));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeMoeWeightedGatherReduce(&ctx, &enc, t_down, t_slots, t_wts, out_ok.tensor, 0x40000000, @intCast(d_dim), 4, @intCast(tot_assign)));
        enc.end();
        _ = try cb.commitAndWait();

        try out_probe_b.expectGuardIntact();
        try out_ok.expectGuardIntact();
        for (out_probe_b.buf.sliceAs(u16, d_dim).?) |v| try std.testing.expectEqual(@as(u16, 0x5A5A), v);
    }

    // ── Family 4 (RopeSplitCore), Family 6 (SeqPoolConvAttnCore), Family 7 (TableLookupGateCore) ──
    {
        var b_bf = try ctx.allocBuffer(65536 * 2);
        defer b_bf.deinit();
        var b_u32 = try ctx.allocBuffer(256 * 4);
        defer b_u32.deinit();
        var b_i32 = try ctx.allocBuffer(64 * 4);
        defer b_i32.deinit();
        var b_f32 = try ctx.allocBuffer(4096 * 4);
        defer b_f32.deinit();
        var b_u8 = try ctx.allocBuffer(17 * 148);
        defer b_u8.deinit();
        var b_u8_small = try ctx.allocBuffer(16 * 148);
        defer b_u8_small.deinit();
        var b_i8 = try ctx.allocBuffer(4096);
        defer b_i8.deinit();
        var b_i8_small = try ctx.allocBuffer(2048);
        defer b_i8_small.deinit();

        const t_bf = try b_bf.asTensor(&.{65536}, .bfloat16);
        const t_u32 = try b_u32.asTensor(&.{256}, .uint32);
        const t_i32 = try b_i32.asTensor(&.{64}, .int32);
        const t_f32 = try b_f32.asTensor(&.{4096}, .float32);
        const t_u8 = try b_u8.asTensor(&.{ 17 * 148 }, .uint8);
        const t_u8_small = try b_u8_small.asTensor(&.{ 16 * 148 }, .uint8);
        const t_i8 = try b_i8.asTensor(&.{4096}, .int8);
        const t_i8_small = try b_i8_small.asTensor(&.{2048}, .int8);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();

        // Family 4 (RopeSplitCore): odd dr=63, wrong pos_ids dtype, dst_stride < dn
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41YarnRope1h(&ctx, &enc, t_bf, t_u32, t_f32, t_bf, 4, 63));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41YarnRope1h(&ctx, &enc, t_bf, t_f32, t_f32, t_bf, 4, 64));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41SplitQYarnRope(&ctx, &enc, t_bf, t_u32, t_f32, t_bf, t_bf, 2, 2, 64, 32, 32));

        // Family 6 (SeqPoolConvAttnCore): conv k_conv=9, sdpa head_dim=288 & hq%hkv!=0, mla kvr=544 & dr=160, mean_pool blk_size=0
        try std.testing.expectError(error.InvalidShape, wave2b.encodeGdnCausalConv1dSilu(&ctx, &enc, t_bf, t_bf, t_bf, t_bf, t_bf, 4, 64, 9, true));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeGdnCausalConv1dSilu(&ctx, &enc, t_bf, t_bf, t_bf, t_bf, t_bf, 4, 64, 1, true));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeQ4MaskedSdpaBf16(&ctx, &enc, t_bf, t_bf, t_bf, t_u8, t_bf, 4, 2, 4, 8, 288, 0.125));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeQ4MaskedSdpaBf16(&ctx, &enc, t_bf, t_bf, t_bf, t_u8, t_bf, 5, 2, 4, 8, 64, 0.125));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41ChunkedMlaAttn(&ctx, &enc, t_bf, t_bf, t_bf, t_bf, t_bf, t_bf, t_i32, t_bf, 2, 4, 0, 0, 8, 544, 64, 4, true, 2, 0.125));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41ChunkedMlaAttn(&ctx, &enc, t_bf, t_bf, t_bf, t_bf, t_bf, t_bf, t_i32, t_bf, 2, 4, 0, 0, 8, 256, 160, 4, true, 2, 0.125));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeQsaMeanPool(&ctx, &enc, t_bf, t_bf, 16, 0, 32, 0, 4));

        // Family 7 (TableLookupGateCore): width=257 (> 256), undersized records, undersized lut, wrong qk_w dtype
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41EngramHint4xlLookupGate(&ctx, &enc, t_u8, t_u32, t_bf, t_f32, t_i8, t_bf, 4, 4, 256, 4, 17, 257, 1e-6));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41EngramHint4xlLookupGate(&ctx, &enc, t_u8_small, t_u32, t_bf, t_f32, t_i8, t_bf, 4, 4, 256, 4, 17, 256, 1e-6));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41EngramHint4xlLookupGate(&ctx, &enc, t_u8, t_u32, t_bf, t_f32, t_i8_small, t_bf, 4, 4, 256, 4, 17, 256, 1e-6));
        try std.testing.expectError(error.InvalidShape, wave2b.encodeDs41EngramHint4xlLookupGate(&ctx, &enc, t_u8, t_u32, t_bf, t_bf, t_i8, t_bf, 4, 4, 256, 4, 17, 256, 1e-6));

        enc.end();
        _ = try cb.commitAndWait();
    }
}
