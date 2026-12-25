//! Live Apple Silicon Metal + NAX GPU parity tests for Wave 2A composable KGDAG model ops.
//! Covers all 27 Wave 2A KGDAG graphs across 3 families (replacing 30 of 52 legacy `gpu_ops.zig` helpers):
//! - Family 1: MapCore elementwise & gating (9 graphs)
//! - Family 2: StridedLayoutCore ND layout / transpose / ring-write (11 graphs)
//! - Family 3: RowNormQuantCore norm / FWHT-256 / activation-quant / HC stream ops (7 graphs)

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_support").test_operands;
const kg_fusion = @import("quickgroup_fusion");
const fusion_gen = @import("qs_fusion_generated");
const common = @import("qs_test_support").gpu_common;

const requireNax = common.requireNax;
const wave2 = kg_fusion.wave2_ops.Dispatcher(fusion_gen);
const ref = kg_fusion.wave2_ops.cpu_ref;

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

test "gpu: wave2 family1 elementwise/gating MapCore parity (9 KGDAG graphs, 10 legacy helpers)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "wave2 family1 MapCore parity");

    // Precompile all 27 Wave 2A generated pipelines cleanly up front (verifies zero JIT errors).
    try wave2.precompileAll(&ctx);

    var rng = test_operands.Rng.init(0x2A01_F101);
    const a = std.testing.allocator;

    // 1. SiluBf16 (`q4_silu_bf16`) + 2. HcInjActBf16 (`q4_hc_inj_act`), non-multiple-of-256 tail = 777.
    {
        const n: usize = 777;
        const scale: f32 = 1.375;
        const h_src = try a.alloc(u16, n);
        defer a.free(h_src);
        fillRandBf16(h_src, &rng, -8.0, 8.0);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2A01_0001 });
        defer case.deinit();
        const op_src = try case.input("src", .bfloat16, &.{@intCast(n)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_src },
        });
        const out_silu = try case.output("out_silu", .bfloat16, &.{@intCast(n)}, .{ .layout = .packed_no_contract });
        const out_inj = try case.output("out_inj", .bfloat16, &.{@intCast(n)}, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeSiluBf16(&ctx, &enc, op_src.tensor, out_silu.tensor, @intCast(n), scale);
        try wave2.encodeHcInjActBf16(&ctx, &enc, op_src.tensor, out_inj.tensor, @intCast(n), scale);
        enc.end();
        _ = try cb.commitAndWait();

        const want_silu = try a.alloc(u16, n);
        defer a.free(want_silu);
        const want_inj = try a.alloc(u16, n);
        defer a.free(want_inj);
        ref.siluBf16(h_src, want_silu, scale);
        ref.hcInjActBf16(h_src, want_inj, scale);
        try out_silu.expectUlp(u16, want_silu, 1);
        try out_inj.expectUlp(u16, want_inj, 1);
        try case.finish();
    }

    // 3. SwigluSplitBf16 (`q4_swiglu_split_bf16`) with dynamic runtime `inter` (not hardcoded 6144).
    {
        const m_rows: usize = 5;
        const inter: usize = 193;
        const h_gu = try a.alloc(u16, m_rows * 2 * inter);
        defer a.free(h_gu);
        fillRandBf16(h_gu, &rng, -6.0, 6.0);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2A01_0003 });
        defer case.deinit();
        const op_gu = try case.input("gu", .bfloat16, &.{ @intCast(m_rows), @intCast(2 * inter) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_gu },
        });
        const out_act = try case.output("out_act", .bfloat16, &.{ @intCast(m_rows), @intCast(inter) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeSwigluSplitBf16(&ctx, &enc, op_gu.tensor, out_act.tensor, @intCast(m_rows), @intCast(inter));
        enc.end();
        _ = try cb.commitAndWait();

        const want = try a.alloc(u16, m_rows * inter);
        defer a.free(want);
        ref.swigluSplitBf16(h_gu, want, m_rows, inter);
        try out_act.expectUlp(u16, want, 1);
        try case.finish();
    }

    // 4. ClampedSwigluBf16 (`ds41_clamped_swiglu`) — both clamped (limit=3.0) and unclamped (limit=0.0).
    {
        const n: usize = 521;
        const h_g = try a.alloc(u16, n);
        defer a.free(h_g);
        const h_u = try a.alloc(u16, n);
        defer a.free(h_u);
        fillRandBf16(h_g, &rng, -10.0, 10.0);
        fillRandBf16(h_u, &rng, -10.0, 10.0);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2A01_0004 });
        defer case.deinit();
        const op_g = try case.input("g", .bfloat16, &.{@intCast(n)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_g },
        });
        const op_u = try case.input("u", .bfloat16, &.{@intCast(n)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_u },
        });
        const out_c = try case.output("out_c", .bfloat16, &.{@intCast(n)}, .{ .layout = .packed_no_contract });
        const out_u = try case.output("out_u", .bfloat16, &.{@intCast(n)}, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeClampedSwigluBf16(&ctx, &enc, op_g.tensor, op_u.tensor, out_c.tensor, @intCast(n), 3.0);
        try wave2.encodeClampedSwigluBf16(&ctx, &enc, op_g.tensor, op_u.tensor, out_u.tensor, @intCast(n), 0.0);
        enc.end();
        _ = try cb.commitAndWait();

        const want_c = try a.alloc(u16, n);
        defer a.free(want_c);
        const want_u = try a.alloc(u16, n);
        defer a.free(want_u);
        ref.clampedSwigluBf16(h_g, h_u, want_c, 3.0);
        ref.clampedSwigluBf16(h_g, h_u, want_u, 0.0);
        try out_c.expectUlp(u16, want_c, 1);
        try out_u.expectUlp(u16, want_u, 1);
        try case.finish();
    }

    // 5. SharedExpertGateAddBf16 (`q4_shared_expert_gate_add`).
    {
        const s_len: usize = 7;
        const hidden: usize = 131;
        const h_r = try a.alloc(u16, s_len * hidden);
        defer a.free(h_r);
        const h_sh = try a.alloc(u16, s_len * hidden);
        defer a.free(h_sh);
        const h_sg = try a.alloc(u16, s_len);
        defer a.free(h_sg);
        fillRandBf16(h_r, &rng, -4.0, 4.0);
        fillRandBf16(h_sh, &rng, -4.0, 4.0);
        fillRandBf16(h_sg, &rng, -5.0, 5.0);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2A01_0005 });
        defer case.deinit();
        const op_r = try case.input("r", .bfloat16, &.{ @intCast(s_len), @intCast(hidden) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_r },
        });
        const op_sh = try case.input("sh", .bfloat16, &.{ @intCast(s_len), @intCast(hidden) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_sh },
        });
        const op_sg = try case.input("sg", .bfloat16, &.{@intCast(s_len)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_sg },
        });
        const out = try case.output("out", .bfloat16, &.{ @intCast(s_len), @intCast(hidden) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeSharedExpertGateAddBf16(&ctx, &enc, op_r.tensor, op_sh.tensor, op_sg.tensor, out.tensor, @intCast(s_len), @intCast(hidden));
        enc.end();
        _ = try cb.commitAndWait();

        const want = try a.alloc(u16, s_len * hidden);
        defer a.free(want);
        ref.sharedExpertGateAddBf16(h_r, h_sh, h_sg, want, s_len, hidden);
        try out.expectUlp(u16, want, 1);
        try case.finish();
    }

    // 6. BroadcastRowScaleF32 (`ds41_broadcast_row_scale` & `q4_broadcast_f32`) + 7. BroadcastRowBf16 (`q4_broadcast_bf16`).
    {
        const m_rows: usize = 19;
        const nb: usize = 17;
        const h_sr = try a.alloc(f32, m_rows);
        defer a.free(h_sr);
        fillRandF32(h_sr, &rng, 0.001, 2.5);
        const h_bf = try a.alloc(u16, m_rows);
        defer a.free(h_bf);
        fillRandBf16(h_bf, &rng, -16.0, 16.0);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2A01_0006 });
        defer case.deinit();
        const op_sr = try case.input("sr", .float32, &.{@intCast(m_rows)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = h_sr },
        });
        const op_bf = try case.input("bf", .bfloat16, &.{@intCast(m_rows)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_bf },
        });
        const out_f32 = try case.output("out_f32", .float32, &.{ @intCast(nb), @intCast(m_rows) }, .{ .layout = .packed_no_contract });
        const out_f32_alias = try case.output("out_f32_alias", .float32, &.{ @intCast(nb), @intCast(m_rows) }, .{ .layout = .packed_no_contract });
        const out_bf = try case.output("out_bf", .bfloat16, &.{ @intCast(nb), @intCast(m_rows) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeBroadcastRowScaleF32(&ctx, &enc, op_sr.tensor, out_f32.tensor, @intCast(m_rows), @intCast(nb));
        try wave2.encodeBroadcastF32(&ctx, &enc, op_sr.tensor, out_f32_alias.tensor, @intCast(nb), @intCast(m_rows));
        try wave2.encodeBroadcastRowBf16(&ctx, &enc, op_bf.tensor, out_bf.tensor, @intCast(nb), @intCast(m_rows));
        enc.end();
        _ = try cb.commitAndWait();

        const want_f32 = try a.alloc(f32, nb * m_rows);
        defer a.free(want_f32);
        const want_bf = try a.alloc(u16, nb * m_rows);
        defer a.free(want_bf);
        ref.broadcastRowScaleF32(h_sr, want_f32, m_rows, nb);
        ref.broadcastRowBf16(h_bf, want_bf, nb, m_rows);
        // Bit-exact 0-ULP copy.
        try out_f32.expectEqual(f32, want_f32);
        try out_f32_alias.expectEqual(f32, want_f32);
        try out_bf.expectEqual(u16, want_bf);
        try case.finish();
    }

    // 8. GdnGatesCompact (`q4_gdn_gates_compact`) + 9. GdnHfGates (`q4_gdn_hf_gates`, packed & unpacked).
    {
        const s_len: usize = 9;
        const hv: usize = 37;
        const count: usize = s_len * hv;

        const h_a = try a.alloc(u16, count);
        defer a.free(h_a);
        const h_b = try a.alloc(u16, count);
        defer a.free(h_b);
        const h_ba = try a.alloc(u16, s_len * 2 * hv);
        defer a.free(h_ba);
        const h_alog = try a.alloc(f32, hv);
        defer a.free(h_alog);
        const h_dt = try a.alloc(u16, hv);
        defer a.free(h_dt);

        fillRandBf16(h_a, &rng, -6.0, 25.0);
        fillRandBf16(h_b, &rng, -6.0, 6.0);
        fillRandBf16(h_ba, &rng, -6.0, 25.0);
        fillRandF32(h_alog, &rng, -2.0, 1.5);
        fillRandBf16(h_dt, &rng, -1.0, 1.0);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2A01_0008 });
        defer case.deinit();
        const op_a = try case.input("a", .bfloat16, &.{@intCast(count)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_a },
        });
        const op_b = try case.input("b", .bfloat16, &.{@intCast(count)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_b },
        });
        const op_ba = try case.input("ba", .bfloat16, &.{ @intCast(s_len), @intCast(2 * hv) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_ba },
        });
        const op_alog = try case.input("alog", .float32, &.{@intCast(hv)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = h_alog },
        });
        const op_dt = try case.input("dt", .bfloat16, &.{@intCast(hv)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_dt },
        });

        const out_cg = try case.output("out_cg", .float32, &.{@intCast(count)}, .{ .layout = .packed_no_contract });
        const out_cb = try case.output("out_cb", .float32, &.{@intCast(count)}, .{ .layout = .packed_no_contract });
        const out_ug = try case.output("out_ug", .float32, &.{@intCast(count)}, .{ .layout = .packed_no_contract });
        const out_ub = try case.output("out_ub", .float32, &.{@intCast(count)}, .{ .layout = .packed_no_contract });
        const out_pg = try case.output("out_pg", .float32, &.{@intCast(count)}, .{ .layout = .packed_no_contract });
        const out_pb = try case.output("out_pb", .float32, &.{@intCast(count)}, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeGdnGatesCompact(&ctx, &enc, op_a.tensor, op_b.tensor, out_cg.tensor, out_cb.tensor, @intCast(count));
        try wave2.encodeGdnHfGates(&ctx, &enc, op_a.tensor, op_b.tensor, op_alog.tensor, op_dt.tensor, out_ug.tensor, out_ub.tensor, @intCast(s_len), @intCast(hv), false);
        try wave2.encodeGdnHfGates(&ctx, &enc, op_ba.tensor, op_b.tensor, op_alog.tensor, op_dt.tensor, out_pg.tensor, out_pb.tensor, @intCast(s_len), @intCast(hv), true);
        enc.end();
        _ = try cb.commitAndWait();

        const want_g = try a.alloc(f32, count);
        defer a.free(want_g);
        const want_b = try a.alloc(f32, count);
        defer a.free(want_b);

        ref.gdnGatesCompact(h_a, h_b, want_g, want_b);
        try out_cg.expectNear(f32, want_g, 1e-6, 1e-5);
        try out_cb.expectNear(f32, want_b, 1e-6, 1e-5);

        ref.gdnHfGates(h_a, h_b, h_alog, h_dt, want_g, want_b, s_len, hv, false);
        try out_ug.expectNear(f32, want_g, 1e-6, 1e-5);
        try out_ub.expectNear(f32, want_b, 1e-6, 1e-5);

        ref.gdnHfGates(h_ba, h_b, h_alog, h_dt, want_g, want_b, s_len, hv, true);
        try out_pg.expectNear(f32, want_g, 1e-6, 1e-5);
        try out_pb.expectNear(f32, want_b, 1e-6, 1e-5);
        try case.finish();
    }
}

test "gpu: wave2 family2 StridedLayoutCore ND layout/transpose/ring-write parity (11 KGDAG graphs, 13 legacy helpers)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "wave2 family2 StridedLayoutCore parity");

    var rng = test_operands.Rng.init(0x2A02_F202);
    const a = std.testing.allocator;

    // 10. TransposeBshdToBhsd + 11. TransposeBhsdToBshd + 12. AttnGateMulBhsdToBshd.
    {
        const s_len: usize = 7;
        const n_heads: usize = 6;
        const d_head: usize = 43;
        const total = s_len * n_heads * d_head;

        const h_bshd = try a.alloc(u16, total);
        defer a.free(h_bshd);
        const h_gate = try a.alloc(u16, total);
        defer a.free(h_gate);
        fillRandBf16(h_bshd, &rng, -5.0, 5.0);
        fillRandBf16(h_gate, &rng, -6.0, 6.0);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2A02_0010 });
        defer case.deinit();
        const op_bshd = try case.input("bshd", .bfloat16, &.{ @intCast(s_len), @intCast(n_heads), @intCast(d_head) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_bshd },
        });
        const op_gate = try case.input("gate", .bfloat16, &.{ @intCast(s_len), @intCast(n_heads), @intCast(d_head) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_gate },
        });
        const out_bhsd = try case.output("out_bhsd", .bfloat16, &.{ @intCast(n_heads), @intCast(s_len), @intCast(d_head) }, .{ .layout = .packed_no_contract });
        const out_back = try case.output("out_back", .bfloat16, &.{ @intCast(s_len), @intCast(n_heads), @intCast(d_head) }, .{ .layout = .packed_no_contract });
        const out_gated = try case.output("out_gated", .bfloat16, &.{ @intCast(s_len), @intCast(n_heads), @intCast(d_head) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeTransposeBshdToBhsd(&ctx, &enc, op_bshd.tensor, out_bhsd.tensor, @intCast(s_len), @intCast(n_heads), @intCast(d_head));
        try wave2.encodeTransposeBhsdToBshd(&ctx, &enc, out_bhsd.tensor, out_back.tensor, @intCast(s_len), @intCast(n_heads), @intCast(d_head));
        try wave2.encodeAttnGateMulBhsdToBshd(&ctx, &enc, out_bhsd.tensor, op_gate.tensor, out_gated.tensor, @intCast(s_len), @intCast(n_heads), @intCast(d_head));
        enc.end();
        _ = try cb.commitAndWait();

        const want_bhsd = try a.alloc(u16, total);
        defer a.free(want_bhsd);
        const want_gated = try a.alloc(u16, total);
        defer a.free(want_gated);
        ref.transposeBshdToBhsd(h_bshd, want_bhsd, s_len, n_heads, d_head);
        ref.attnGateMulBhsdToBshd(want_bhsd, h_gate, want_gated, s_len, n_heads, d_head);

        try out_bhsd.expectEqual(u16, want_bhsd);
        try out_back.expectEqual(u16, h_bshd);
        try out_gated.expectUlp(u16, want_gated, 1);
        try case.finish();
    }

    // 13. ExtractStream0Bf16 + 14. WriteStream0Bf16 + 15. Hc4ExpandBf16 + 20. HcWriteBf16.
    {
        const s_len: usize = 5;
        const hc: usize = 4;
        const hidden: usize = 137;
        const flat = s_len * hidden;
        const full = s_len * hc * hidden;

        const h_h = try a.alloc(u16, full);
        defer a.free(h_h);
        const h_branch = try a.alloc(u16, flat);
        defer a.free(h_branch);
        const h_inj = try a.alloc(u16, s_len * hc);
        defer a.free(h_inj);
        fillRandBf16(h_h, &rng, -3.0, 3.0);
        fillRandBf16(h_branch, &rng, -3.0, 3.0);
        fillRandBf16(h_inj, &rng, 0.1, 1.9);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2A02_0013 });
        defer case.deinit();
        const op_h = try case.input("h", .bfloat16, &.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_h },
        });
        const op_branch = try case.input("branch", .bfloat16, &.{ @intCast(s_len), @intCast(hidden) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_branch },
        });
        const op_inj = try case.input("inj", .bfloat16, &.{ @intCast(s_len), @intCast(hc) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_inj },
        });

        const out_s0 = try case.output("out_s0", .bfloat16, &.{ @intCast(s_len), @intCast(hidden) }, .{ .layout = .packed_no_contract });
        const out_ws0 = try case.inout("out_ws0", .bfloat16, &.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_h },
        });
        const out_exp = try case.output("out_exp", .bfloat16, &.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .{ .layout = .packed_no_contract });
        const out_hcw = try case.output("out_hcw", .bfloat16, &.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeExtractStream0Bf16(&ctx, &enc, op_h.tensor, out_s0.tensor, @intCast(s_len), @intCast(hc), @intCast(hidden));
        try wave2.encodeWriteStream0Bf16(&ctx, &enc, op_branch.tensor, out_ws0.tensor, @intCast(s_len), @intCast(hc), @intCast(hidden));
        try wave2.encodeHc4ExpandBf16(&ctx, &enc, op_branch.tensor, out_exp.tensor, @intCast(s_len), @intCast(hc), @intCast(hidden));
        try wave2.encodeHcWriteBf16(&ctx, &enc, op_h.tensor, op_branch.tensor, op_inj.tensor, out_hcw.tensor, @intCast(s_len), @intCast(hc), @intCast(hidden));
        enc.end();
        _ = try cb.commitAndWait();

        const want_s0 = try a.alloc(u16, flat);
        defer a.free(want_s0);
        const want_ws0 = try a.alloc(u16, full);
        defer a.free(want_ws0);
        const want_exp = try a.alloc(u16, full);
        defer a.free(want_exp);
        const want_hcw = try a.alloc(u16, full);
        defer a.free(want_hcw);

        ref.extractStream0Bf16(h_h, want_s0, s_len, hc, hidden);
        @memcpy(want_ws0, h_h);
        ref.writeStream0Bf16(h_branch, want_ws0, s_len, hc, hidden);
        ref.hc4ExpandBf16(h_branch, want_exp, s_len, hc, hidden);
        ref.hcWriteBf16(h_h, h_branch, h_inj, want_hcw, s_len, hc, hidden);

        try out_s0.expectEqual(u16, want_s0);
        try out_ws0.expectEqual(u16, want_ws0);
        try out_exp.expectEqual(u16, want_exp);
        try out_hcw.expectEqual(u16, want_hcw);
        try case.finish();
    }

    // 16. CopyTapRowsBf16 + 17. Df2KvRingWriteBf16 + 18. KvGatherContiguousBf16 + 19. WriteCacheRowsBf16 (+ CaptureRow + CopyBf16).
    {
        const s_len: usize = 4;
        const pos_offset: usize = 3;
        const tap_idx: usize = 2;
        const n_taps: usize = 5;
        const hidden: usize = 71;
        const tap_total_rows = pos_offset + s_len + 2;

        const h_tap_src = try a.alloc(u16, s_len * hidden);
        defer a.free(h_tap_src);
        fillRandBf16(h_tap_src, &rng, -4.0, 4.0);
        const init_tap = try a.alloc(u16, tap_total_rows * n_taps * hidden);
        defer a.free(init_tap);
        @memset(init_tap, 0x3C00);

        // DF2 KV ring write with wrap-around: sync_from=6, delta=5, cap=8 -> slots {6, 7, 0, 1, 2}.
        const hkv: usize = 3;
        const delta: usize = 5;
        const cap: usize = 8;
        const d_head: usize = 35;
        const sync_from: usize = 6;
        const kv_len: usize = 6;

        const h_sk = try a.alloc(u16, hkv * delta * d_head);
        defer a.free(h_sk);
        const h_sv = try a.alloc(u16, hkv * delta * d_head);
        defer a.free(h_sv);
        fillRandBf16(h_sk, &rng, -5.0, 5.0);
        fillRandBf16(h_sv, &rng, -5.0, 5.0);
        const init_dk = try a.alloc(u16, hkv * cap * d_head);
        defer a.free(init_dk);
        const init_dv = try a.alloc(u16, hkv * cap * d_head);
        defer a.free(init_dv);
        @memset(init_dk, 0x1111);
        @memset(init_dv, 0x2222);

        // WriteCacheRows + CaptureRow + CopyBf16.
        const wc_src_rows: usize = 9;
        const wc_dst_rows: usize = 11;
        const wc_dim: usize = 53;
        const h_wc_src = try a.alloc(u16, wc_src_rows * wc_dim);
        defer a.free(h_wc_src);
        fillRandBf16(h_wc_src, &rng, -6.0, 6.0);
        const init_wc = try a.alloc(u16, wc_dst_rows * wc_dim);
        defer a.free(init_wc);
        @memset(init_wc, 0x3333);
        const init_cpy = try a.alloc(u16, wc_src_rows * wc_dim);
        defer a.free(init_cpy);
        @memset(init_cpy, 0x4444);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2A02_0016 });
        defer case.deinit();
        const op_tap_src = try case.input("tap_src", .bfloat16, &.{ @intCast(s_len), @intCast(hidden) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_tap_src },
        });
        const out_tap = try case.inout("out_tap", .bfloat16, &.{ @intCast(tap_total_rows), @intCast(n_taps * hidden) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = init_tap },
        });
        const op_sk = try case.input("sk", .bfloat16, &.{ @intCast(hkv), @intCast(delta), @intCast(d_head) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_sk },
        });
        const op_sv = try case.input("sv", .bfloat16, &.{ @intCast(hkv), @intCast(delta), @intCast(d_head) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_sv },
        });
        const out_dk = try case.inout("out_dk", .bfloat16, &.{ @intCast(hkv), @intCast(cap), @intCast(d_head) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = init_dk },
        });
        const out_dv = try case.inout("out_dv", .bfloat16, &.{ @intCast(hkv), @intCast(cap), @intCast(d_head) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = init_dv },
        });
        const out_gather = try case.output("out_gather", .bfloat16, &.{ @intCast(hkv), @intCast(kv_len), @intCast(d_head) }, .{ .layout = .packed_no_contract });
        const op_wc_src = try case.input("wc_src", .bfloat16, &.{ @intCast(wc_src_rows), @intCast(wc_dim) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_wc_src },
        });
        const out_wc = try case.inout("out_wc", .bfloat16, &.{ @intCast(wc_dst_rows), @intCast(wc_dim) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = init_wc },
        });
        const out_cap = try case.output("out_cap", .bfloat16, &.{@intCast(wc_dim)}, .{ .layout = .packed_no_contract });
        const out_cpy = try case.inout("out_cpy", .bfloat16, &.{@intCast(wc_src_rows * wc_dim)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = init_cpy },
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeCopyTapRowsBf16(&ctx, &enc, op_tap_src.tensor, out_tap.tensor, @intCast(s_len), @intCast(pos_offset), @intCast(tap_idx), @intCast(n_taps), @intCast(hidden));
        try wave2.encodeDf2KvRingWriteBf16(&ctx, &enc, op_sk.tensor, op_sv.tensor, out_dk.tensor, out_dv.tensor, @intCast(hkv), @intCast(delta), @intCast(cap), @intCast(d_head), @intCast(sync_from));
        try wave2.encodeKvGatherContiguousBf16(&ctx, &enc, out_dk.tensor, out_gather.tensor, @intCast(hkv), @intCast(kv_len), @intCast(cap), @intCast(d_head));
        try wave2.encodeWriteCacheRowsBf16(&ctx, &enc, op_wc_src.tensor, out_wc.tensor, 4, 2, 5, @intCast(wc_dim));
        try wave2.encodeCaptureRowBf16(&ctx, &enc, op_wc_src.tensor, out_cap.tensor, 6, @intCast(wc_dim));
        try wave2.encodeCopyBf16(&ctx, &enc, op_wc_src.tensor, 17, out_cpy.tensor, 29, 113);
        enc.end();
        _ = try cb.commitAndWait();

        const want_tap = try a.alloc(u16, tap_total_rows * n_taps * hidden);
        defer a.free(want_tap);
        @memset(want_tap, 0x3C00);
        ref.copyTapRowsBf16(h_tap_src, want_tap, s_len, pos_offset, tap_idx, n_taps, hidden);
        try out_tap.expectEqual(u16, want_tap);

        const want_dk = try a.alloc(u16, hkv * cap * d_head);
        defer a.free(want_dk);
        const want_dv = try a.alloc(u16, hkv * cap * d_head);
        defer a.free(want_dv);
        @memset(want_dk, 0x1111);
        @memset(want_dv, 0x2222);
        ref.df2KvRingWriteBf16(h_sk, h_sv, want_dk, want_dv, hkv, delta, cap, d_head, sync_from);
        try out_dk.expectEqual(u16, want_dk);
        try out_dv.expectEqual(u16, want_dv);

        const want_gather = try a.alloc(u16, hkv * kv_len * d_head);
        defer a.free(want_gather);
        ref.kvGatherContiguousBf16(want_dk, want_gather, hkv, kv_len, cap, d_head);
        try out_gather.expectEqual(u16, want_gather);

        const want_wc = try a.alloc(u16, wc_dst_rows * wc_dim);
        defer a.free(want_wc);
        @memset(want_wc, 0x3333);
        ref.writeCacheRowsBf16(h_wc_src, want_wc, 4, 2, 5, wc_dim);
        try out_wc.expectEqual(u16, want_wc);

        try out_cap.expectEqual(u16, h_wc_src[6 * wc_dim .. 7 * wc_dim]);
        const want_cpy = try a.alloc(u16, wc_src_rows * wc_dim);
        defer a.free(want_cpy);
        @memset(want_cpy, 0x4444);
        @memcpy(want_cpy[29 .. 29 + 113], h_wc_src[17 .. 17 + 113]);
        try out_cpy.expectEqual(u16, want_cpy);
        try case.finish();
    }
}

test "gpu: wave2 family3 RowNormQuantCore norm/FWHT/quant/HC parity (7 KGDAG graphs, 7 legacy helpers)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "wave2 family3 RowNormQuantCore parity");

    var rng = test_operands.Rng.init(0x2A03_F303);
    const a = std.testing.allocator;

    // 21. HeadRmsNormBhsd (`q4_head_rmsnorm_bhsd`) — both out-of-place AND in-place (`dst == src`).
    {
        const n_heads: usize = 6;
        const s_len: usize = 5;
        const d_head: usize = 128;
        const eps: f32 = 1e-6;
        const total = n_heads * s_len * d_head;

        const h_src = try a.alloc(u16, total);
        defer a.free(h_src);
        const h_nw = try a.alloc(u16, d_head);
        defer a.free(h_nw);
        fillRandBf16(h_src, &rng, -3.0, 3.0);
        fillRandBf16(h_nw, &rng, 0.5, 1.5);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2A03_0021 });
        defer case.deinit();
        const op_src = try case.input("src", .bfloat16, &.{ @intCast(n_heads), @intCast(s_len), @intCast(d_head) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_src },
        });
        const op_inplace = try case.inout("inplace", .bfloat16, &.{ @intCast(n_heads), @intCast(s_len), @intCast(d_head) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_src },
        });
        const op_nw = try case.input("nw", .bfloat16, &.{@intCast(d_head)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_nw },
        });
        const out = try case.output("out", .bfloat16, &.{ @intCast(n_heads), @intCast(s_len), @intCast(d_head) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeHeadRmsNormBhsd(&ctx, &enc, op_src.tensor, op_nw.tensor, out.tensor, @intCast(s_len), @intCast(n_heads), @intCast(d_head), eps);
        try wave2.encodeHeadRmsNormBhsd(&ctx, &enc, op_inplace.tensor, op_nw.tensor, op_inplace.tensor, @intCast(s_len), @intCast(n_heads), @intCast(d_head), eps);
        enc.end();
        _ = try cb.commitAndWait();

        const want = try a.alloc(u16, total);
        defer a.free(want);
        ref.headRmsNormBhsd(h_src, h_nw, want, n_heads, s_len, d_head, eps);
        try out.expectEqual(u16, want);
        try op_inplace.expectEqual(u16, want);
        try case.finish();
    }

    // 22. H256RotateBf16 (`q4_h256_rotate_bf16`) + 23. QuantActFg32 (`ds41_quant_act_fg32`) + 24. QuantActB256f (`ds41_quant_act_b256f`).
    {
        const m_rows: usize = 5;
        const k_dim: usize = 768; // 3 x 256 blocks, 24 x 32 groups
        const nb32 = k_dim / 32;
        const nb256 = k_dim / 256;
        const total = m_rows * k_dim;
        const floor_s: f32 = 1e-6;

        const h_x = try a.alloc(u16, total);
        defer a.free(h_x);
        fillRandBf16(h_x, &rng, -4.0, 4.0);
        // Set row 4, block 2 all zeros to exercise floor_s clamping on both QuantActFg32 and QuantActB256f!
        @memset(h_x[4 * k_dim + 512 .. 4 * k_dim + 768], 0);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2A03_0022 });
        defer case.deinit();
        const op_x = try case.input("x", .bfloat16, &.{ @intCast(m_rows), @intCast(k_dim) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_x },
        });
        const out_rot = try case.output("out_rot", .bfloat16, &.{ @intCast(m_rows), @intCast(k_dim) }, .{ .layout = .packed_no_contract });
        const out_fg32_q = try case.output("out_fg32_q", .int8, &.{ @intCast(m_rows), @intCast(k_dim) }, .{ .layout = .packed_no_contract });
        const out_fg32_s = try case.output("out_fg32_s", .float32, &.{ @intCast(m_rows), @intCast(nb32) }, .{ .layout = .packed_no_contract });
        const out_b256_q = try case.output("out_b256_q", .int8, &.{ @intCast(m_rows), @intCast(k_dim) }, .{ .layout = .packed_no_contract });
        const out_b256_s = try case.output("out_b256_s", .float32, &.{ @intCast(nb256), @intCast(m_rows) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeH256RotateBf16(&ctx, &enc, op_x.tensor, out_rot.tensor, @intCast(m_rows), @intCast(k_dim));
        try wave2.encodeQuantActFg32(&ctx, &enc, op_x.tensor, out_fg32_q.tensor, out_fg32_s.tensor, @intCast(m_rows), @intCast(k_dim), floor_s);
        try wave2.encodeQuantActB256f(&ctx, &enc, op_x.tensor, out_b256_q.tensor, out_b256_s.tensor, @intCast(m_rows), @intCast(k_dim), floor_s);
        enc.end();
        _ = try cb.commitAndWait();

        const want_rot = try a.alloc(u16, total);
        defer a.free(want_rot);
        const want_fg32_q = try a.alloc(i8, total);
        defer a.free(want_fg32_q);
        const want_fg32_s = try a.alloc(f32, m_rows * nb32);
        defer a.free(want_fg32_s);
        const want_b256_q = try a.alloc(i8, total);
        defer a.free(want_b256_q);
        const want_b256_s = try a.alloc(f32, nb256 * m_rows);
        defer a.free(want_b256_s);

        ref.h256RotateBf16(h_x, want_rot, m_rows, k_dim);
        ref.quantActFg32(h_x, want_fg32_q, want_fg32_s, m_rows, k_dim, floor_s);
        ref.quantActB256f(h_x, want_b256_q, want_b256_s, m_rows, k_dim, floor_s);

        // Exact 0-ULP bit-for-bit parity on H256RotateBf16, QuantActFg32, and QuantActB256f!
        try out_rot.expectEqual(u16, want_rot);
        try out_fg32_s.expectEqual(f32, want_fg32_s);
        try out_fg32_q.expectEqual(i8, want_fg32_q);
        try out_b256_s.expectEqual(f32, want_b256_s);
        try out_b256_q.expectEqual(i8, want_b256_q);
        try case.finish();
    }

    // 25. Hc4CollapseBf16 (`ds41_hc4_collapse`) + 26. HcGroupNormBf16 (`q4_hc_group_norm`) + 27. HcDynamicMixBf16 (`q4_hc_dynamic_mix`).
    {
        const s_len: usize = 5;
        const hc: usize = 4;
        const hidden: usize = 517; // Exercises >256 strided 8-warp tree reduction AND non-multiple-of-256 tail!
        const eps: f32 = 1e-6;
        const full = s_len * hc * hidden;
        const flat = s_len * hidden;

        const h_h = try a.alloc(u16, full);
        defer a.free(h_h);
        const h_nw = try a.alloc(u16, hc * hidden);
        defer a.free(h_nw);
        const h_up = try a.alloc(u16, full);
        defer a.free(h_up);
        fillRandBf16(h_h, &rng, -3.0, 3.0);
        fillRandBf16(h_nw, &rng, 0.5, 1.5);
        fillRandBf16(h_up, &rng, -5.0, 5.0);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x2A03_0025 });
        defer case.deinit();
        const op_h = try case.input("h", .bfloat16, &.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_h },
        });
        const op_nw = try case.input("nw", .bfloat16, &.{ @intCast(hc), @intCast(hidden) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_nw },
        });
        const op_up = try case.input("up", .bfloat16, &.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = h_up },
        });
        const out_col = try case.output("out_col", .bfloat16, &.{ @intCast(s_len), @intCast(hidden) }, .{ .layout = .packed_no_contract });
        const out_n4 = try case.output("out_n4", .bfloat16, &.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .{ .layout = .packed_no_contract });
        const out_mix = try case.output("out_mix", .bfloat16, &.{ @intCast(s_len), @intCast(hidden) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeHc4CollapseBf16(&ctx, &enc, op_h.tensor, out_col.tensor, @intCast(s_len), @intCast(hc), @intCast(hidden));
        try wave2.encodeHcGroupNormBf16(&ctx, &enc, op_h.tensor, op_nw.tensor, out_n4.tensor, @intCast(s_len), @intCast(hc), @intCast(hidden), eps);
        try wave2.encodeHcDynamicMixBf16(&ctx, &enc, op_up.tensor, out_n4.tensor, out_mix.tensor, @intCast(s_len), @intCast(hc), @intCast(hidden));
        enc.end();
        _ = try cb.commitAndWait();

        const want_col = try a.alloc(u16, flat);
        defer a.free(want_col);
        const want_n4 = try a.alloc(u16, full);
        defer a.free(want_n4);
        const want_mix = try a.alloc(u16, flat);
        defer a.free(want_mix);

        ref.hc4CollapseBf16(h_h, want_col, s_len, hc, hidden);
        ref.hcGroupNormBf16(h_h, h_nw, want_n4, s_len, hc, hidden, eps);
        ref.hcDynamicMixBf16(h_up, want_n4, want_mix, s_len, hc, hidden);

        try out_col.expectEqual(u16, want_col);
        try out_n4.expectEqual(u16, want_n4);
        try out_mix.expectUlp(u16, want_mix, 1);
        try case.finish();
    }
}

test "gpu: wave2 families 1-3 fail-closed InvalidShape probes (MapCore, StridedLayoutCore, RowNormQuantCore)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "wave2 families 1-3 fail-closed InvalidShape probes");

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x2A04_0001 });
    defer case.deinit();

    const op_bf64 = try case.input("bf64", .bfloat16, &.{64}, .{ .layout = .packed_no_contract });
    const op_bf256 = try case.input("bf256", .bfloat16, &.{256}, .{ .layout = .packed_no_contract });
    const op_bf512 = try case.input("bf512", .bfloat16, &.{ 2, 256 }, .{ .layout = .packed_no_contract });
    const op_f32_64 = try case.input("f32_64", .float32, &.{64}, .{ .layout = .packed_no_contract });
    const op_i8_512 = try case.input("i8_512", .int8, &.{ 2, 256 }, .{ .layout = .packed_no_contract });
    const op_f32_16 = try case.input("f32_16", .float32, &.{16}, .{ .layout = .packed_no_contract });

    const init_a5: [32]u16 = @splat(0xA5A5);
    const out_small = try case.inout("out_small", .bfloat16, &.{32}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = &init_a5 },
    });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();

    // Family 1 (MapCore): undersized out, wrong dtype, u32 overflow
    try std.testing.expectError(error.InvalidShape, wave2.encodeSiluBf16(&ctx, &enc, op_bf64.tensor, out_small.tensor, 64, 1.0));
    try std.testing.expectError(error.InvalidShape, wave2.encodeSiluBf16(&ctx, &enc, op_f32_64.tensor, out_small.tensor, 32, 1.0));
    try std.testing.expectError(error.InvalidShape, wave2.encodeSwigluSplitBf16(&ctx, &enc, op_bf256.tensor, out_small.tensor, 0x10000, 0x10000));
    try std.testing.expectError(error.InvalidShape, wave2.encodeSwigluSplitBf16(&ctx, &enc, op_bf256.tensor, out_small.tensor, 1, 0x80000000));

    // Family 2 (StridedLayoutCore): undersized out, wrong dtype, ring cap==0 / delta>cap, kv_len>cap, copy OOB
    try std.testing.expectError(error.InvalidShape, wave2.encodeTransposeBshdToBhsd(&ctx, &enc, op_bf256.tensor, out_small.tensor, 4, 8, 8));
    try std.testing.expectError(error.InvalidShape, wave2.encodeTransposeBshdToBhsd(&ctx, &enc, op_f32_64.tensor, out_small.tensor, 2, 4, 4));
    try std.testing.expectError(error.InvalidShape, wave2.encodeDf2KvRingWriteBf16(&ctx, &enc, op_bf64.tensor, op_bf64.tensor, op_bf256.tensor, op_bf256.tensor, 2, 4, 0, 8, 0));
    try std.testing.expectError(error.InvalidShape, wave2.encodeDf2KvRingWriteBf16(&ctx, &enc, op_bf64.tensor, op_bf64.tensor, op_bf256.tensor, op_bf256.tensor, 2, 9, 8, 8, 0));
    try std.testing.expectError(error.InvalidShape, wave2.encodeKvGatherContiguousBf16(&ctx, &enc, op_bf256.tensor, out_small.tensor, 2, 9, 8, 8));
    try std.testing.expectError(error.InvalidShape, wave2.encodeCopyBf16(&ctx, &enc, op_bf64.tensor, 0, out_small.tensor, 16, 32));

    // Family 3 (RowNormQuantCore): H256 non-multiple-of-256, QuantActFg32 non-multiple-of-32 + wrong dtype
    try std.testing.expectError(error.InvalidShape, wave2.encodeH256RotateBf16(&ctx, &enc, op_bf512.tensor, op_bf512.tensor, 1, 300));
    try std.testing.expectError(error.InvalidShape, wave2.encodeH256RotateBf16(&ctx, &enc, op_bf512.tensor, out_small.tensor, 2, 256));
    try std.testing.expectError(error.InvalidShape, wave2.encodeQuantActFg32(&ctx, &enc, op_bf512.tensor, op_i8_512.tensor, op_f32_16.tensor, 2, 48, 1e-6));
    try std.testing.expectError(error.InvalidShape, wave2.encodeQuantActFg32(&ctx, &enc, op_bf512.tensor, op_bf512.tensor, op_f32_16.tensor, 2, 256, 1e-6));

    enc.end();
    _ = try cb.commitAndWait();

    try out_small.expectEqual(u16, &init_a5);
    try case.finish();
}
