//! Live Apple Silicon Metal + NAX GPU parity tests for Wave 2A composable KGDAG model ops.
//! Covers all 27 Wave 2A KGDAG graphs across 3 families (replacing 30 of 52 legacy `gpu_ops.zig` helpers):
//! - Family 1: MapCore elementwise & gating (9 graphs)
//! - Family 2: StridedLayoutCore ND layout / transpose / ring-write (11 graphs)
//! - Family 3: RowNormQuantCore norm / FWHT-256 / activation-quant / HC stream ops (7 graphs)

const std = @import("std");
const qs = @import("quicksilver");
const kg_fusion = @import("quickgroup_fusion");
const fusion_gen = @import("qs_fusion_generated");
const common = @import("common.zig");

const requireNax = common.requireNax;
const randUniform = common.randUniform;
const GuardedOutTensor = common.GuardedOutTensor;
const wave2 = kg_fusion.wave2_ops.Dispatcher(fusion_gen);
const ref = kg_fusion.wave2_ops.cpu_ref;

fn expectBf16UlpLe(want: []const u16, got: []const u16, max_ulp: u32) !void {
    try std.testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |w, g, i| {
        if (w == g) continue;
        // Signed-magnitude to monotonic ordering for ULP distance.
        const wi: i32 = if ((w & 0x8000) != 0) -@as(i32, w & 0x7FFF) else @as(i32, w);
        const gi: i32 = if ((g & 0x8000) != 0) -@as(i32, g & 0x7FFF) else @as(i32, g);
        const ulp: u32 = @intCast(@abs(wi - gi));
        if (ulp > max_ulp) {
            std.debug.print("[wave2] bf16 mismatch at idx={d}: want=0x{x:0>4} ({d}) got=0x{x:0>4} ({d}) ulp={d} > {d}\n", .{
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
            std.debug.print("[wave2] f32 mismatch at idx={d}: want={d} got={d} diff={d} tol={d}\n", .{ i, w, g, diff, tol });
            return error.TestExpectedEqual;
        }
    }
}

fn fillRandBf16(buf: []u16, st: *u64, lo: f32, hi: f32) void {
    for (buf) |*v| v.* = qs.f32ToBf16(randUniform(st, lo, hi));
}

test "gpu: wave2 family1 elementwise/gating MapCore parity (9 KGDAG graphs, 10 legacy helpers)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "wave2 family1 MapCore parity");

    // Precompile all 27 Wave 2A generated pipelines cleanly up front (verifies zero JIT errors).
    try wave2.precompileAll(&ctx);

    var st: u64 = 0x2A01_F101;
    const a = std.testing.allocator;

    // 1. SiluBf16 (`q4_silu_bf16`) + 2. HcInjActBf16 (`q4_hc_inj_act`), non-multiple-of-256 tail = 777.
    {
        const n: usize = 777;
        const scale: f32 = 1.375;
        var b_src = try ctx.allocBuffer(n * 2);
        defer b_src.deinit();
        fillRandBf16(b_src.sliceAs(u16, n).?, &st, -8.0, 8.0);
        const t_src = try b_src.asTensor(&.{@intCast(n)}, .bfloat16);

        var out_silu = try GuardedOutTensor.init(&ctx, &.{@intCast(n)}, .bfloat16);
        defer out_silu.deinit();
        var out_inj = try GuardedOutTensor.init(&ctx, &.{@intCast(n)}, .bfloat16);
        defer out_inj.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeSiluBf16(&ctx, &enc, t_src, out_silu.tensor, @intCast(n), scale);
        try wave2.encodeHcInjActBf16(&ctx, &enc, t_src, out_inj.tensor, @intCast(n), scale);
        enc.end();
        _ = try cb.commitAndWait();

        try out_silu.expectGuardIntact();
        try out_inj.expectGuardIntact();

        const want_silu = try a.alloc(u16, n);
        defer a.free(want_silu);
        const want_inj = try a.alloc(u16, n);
        defer a.free(want_inj);
        ref.siluBf16(b_src.sliceAs(u16, n).?, want_silu, scale);
        ref.hcInjActBf16(b_src.sliceAs(u16, n).?, want_inj, scale);
        try expectBf16UlpLe(want_silu, out_silu.buf.sliceAs(u16, n).?, 1);
        try expectBf16UlpLe(want_inj, out_inj.buf.sliceAs(u16, n).?, 1);
    }

    // 3. SwigluSplitBf16 (`q4_swiglu_split_bf16`) with dynamic runtime `inter` (not hardcoded 6144).
    {
        const m_rows: usize = 5;
        const inter: usize = 193;
        var b_gu = try ctx.allocBuffer(m_rows * 2 * inter * 2);
        defer b_gu.deinit();
        fillRandBf16(b_gu.sliceAs(u16, m_rows * 2 * inter).?, &st, -6.0, 6.0);
        const t_gu = try b_gu.asTensor(&.{ @intCast(m_rows), @intCast(2 * inter) }, .bfloat16);

        var out_act = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(inter) }, .bfloat16);
        defer out_act.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeSwigluSplitBf16(&ctx, &enc, t_gu, out_act.tensor, @intCast(m_rows), @intCast(inter));
        enc.end();
        _ = try cb.commitAndWait();

        try out_act.expectGuardIntact();
        const want = try a.alloc(u16, m_rows * inter);
        defer a.free(want);
        ref.swigluSplitBf16(b_gu.sliceAs(u16, m_rows * 2 * inter).?, want, m_rows, inter);
        try expectBf16UlpLe(want, out_act.buf.sliceAs(u16, m_rows * inter).?, 1);
    }

    // 4. ClampedSwigluBf16 (`ds41_clamped_swiglu`) — both clamped (limit=3.0) and unclamped (limit=0.0).
    {
        const n: usize = 521;
        var b_g = try ctx.allocBuffer(n * 2);
        defer b_g.deinit();
        var b_u = try ctx.allocBuffer(n * 2);
        defer b_u.deinit();
        fillRandBf16(b_g.sliceAs(u16, n).?, &st, -10.0, 10.0);
        fillRandBf16(b_u.sliceAs(u16, n).?, &st, -10.0, 10.0);
        const t_g = try b_g.asTensor(&.{@intCast(n)}, .bfloat16);
        const t_u = try b_u.asTensor(&.{@intCast(n)}, .bfloat16);

        var out_c = try GuardedOutTensor.init(&ctx, &.{@intCast(n)}, .bfloat16);
        defer out_c.deinit();
        var out_u = try GuardedOutTensor.init(&ctx, &.{@intCast(n)}, .bfloat16);
        defer out_u.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeClampedSwigluBf16(&ctx, &enc, t_g, t_u, out_c.tensor, @intCast(n), 3.0);
        try wave2.encodeClampedSwigluBf16(&ctx, &enc, t_g, t_u, out_u.tensor, @intCast(n), 0.0);
        enc.end();
        _ = try cb.commitAndWait();

        try out_c.expectGuardIntact();
        try out_u.expectGuardIntact();
        const want_c = try a.alloc(u16, n);
        defer a.free(want_c);
        const want_u = try a.alloc(u16, n);
        defer a.free(want_u);
        ref.clampedSwigluBf16(b_g.sliceAs(u16, n).?, b_u.sliceAs(u16, n).?, want_c, 3.0);
        ref.clampedSwigluBf16(b_g.sliceAs(u16, n).?, b_u.sliceAs(u16, n).?, want_u, 0.0);
        try expectBf16UlpLe(want_c, out_c.buf.sliceAs(u16, n).?, 1);
        try expectBf16UlpLe(want_u, out_u.buf.sliceAs(u16, n).?, 1);
    }

    // 5. SharedExpertGateAddBf16 (`q4_shared_expert_gate_add`).
    {
        const s_len: usize = 7;
        const hidden: usize = 131;
        var b_r = try ctx.allocBuffer(s_len * hidden * 2);
        defer b_r.deinit();
        var b_sh = try ctx.allocBuffer(s_len * hidden * 2);
        defer b_sh.deinit();
        var b_sg = try ctx.allocBuffer(s_len * 2);
        defer b_sg.deinit();
        fillRandBf16(b_r.sliceAs(u16, s_len * hidden).?, &st, -4.0, 4.0);
        fillRandBf16(b_sh.sliceAs(u16, s_len * hidden).?, &st, -4.0, 4.0);
        fillRandBf16(b_sg.sliceAs(u16, s_len).?, &st, -5.0, 5.0);
        const t_r = try b_r.asTensor(&.{ @intCast(s_len), @intCast(hidden) }, .bfloat16);
        const t_sh = try b_sh.asTensor(&.{ @intCast(s_len), @intCast(hidden) }, .bfloat16);
        const t_sg = try b_sg.asTensor(&.{@intCast(s_len)}, .bfloat16);

        var out = try GuardedOutTensor.init(&ctx, &.{ @intCast(s_len), @intCast(hidden) }, .bfloat16);
        defer out.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeSharedExpertGateAddBf16(&ctx, &enc, t_r, t_sh, t_sg, out.tensor, @intCast(s_len), @intCast(hidden));
        enc.end();
        _ = try cb.commitAndWait();

        try out.expectGuardIntact();
        const want = try a.alloc(u16, s_len * hidden);
        defer a.free(want);
        ref.sharedExpertGateAddBf16(
            b_r.sliceAs(u16, s_len * hidden).?,
            b_sh.sliceAs(u16, s_len * hidden).?,
            b_sg.sliceAs(u16, s_len).?,
            want,
            s_len,
            hidden,
        );
        try expectBf16UlpLe(want, out.buf.sliceAs(u16, s_len * hidden).?, 1);
    }

    // 6. BroadcastRowScaleF32 (`ds41_broadcast_row_scale` & `q4_broadcast_f32`) + 7. BroadcastRowBf16 (`q4_broadcast_bf16`).
    {
        const m_rows: usize = 19;
        const nb: usize = 17;
        var b_sr = try ctx.allocBuffer(m_rows * 4);
        defer b_sr.deinit();
        for (b_sr.sliceAs(f32, m_rows).?) |*v| v.* = randUniform(&st, 0.001, 2.5);
        const t_sr = try b_sr.asTensor(&.{@intCast(m_rows)}, .float32);

        var out_f32 = try GuardedOutTensor.init(&ctx, &.{ @intCast(nb), @intCast(m_rows) }, .float32);
        defer out_f32.deinit();
        var out_f32_alias = try GuardedOutTensor.init(&ctx, &.{ @intCast(nb), @intCast(m_rows) }, .float32);
        defer out_f32_alias.deinit();

        var b_bf = try ctx.allocBuffer(m_rows * 2);
        defer b_bf.deinit();
        fillRandBf16(b_bf.sliceAs(u16, m_rows).?, &st, -16.0, 16.0);
        const t_bf = try b_bf.asTensor(&.{@intCast(m_rows)}, .bfloat16);
        var out_bf = try GuardedOutTensor.init(&ctx, &.{ @intCast(nb), @intCast(m_rows) }, .bfloat16);
        defer out_bf.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeBroadcastRowScaleF32(&ctx, &enc, t_sr, out_f32.tensor, @intCast(m_rows), @intCast(nb));
        try wave2.encodeBroadcastF32(&ctx, &enc, t_sr, out_f32_alias.tensor, @intCast(nb), @intCast(m_rows));
        try wave2.encodeBroadcastRowBf16(&ctx, &enc, t_bf, out_bf.tensor, @intCast(nb), @intCast(m_rows));
        enc.end();
        _ = try cb.commitAndWait();

        try out_f32.expectGuardIntact();
        try out_f32_alias.expectGuardIntact();
        try out_bf.expectGuardIntact();

        const want_f32 = try a.alloc(f32, nb * m_rows);
        defer a.free(want_f32);
        const want_bf = try a.alloc(u16, nb * m_rows);
        defer a.free(want_bf);
        ref.broadcastRowScaleF32(b_sr.sliceAs(f32, m_rows).?, want_f32, m_rows, nb);
        ref.broadcastRowBf16(b_bf.sliceAs(u16, m_rows).?, want_bf, nb, m_rows);
        // Bit-exact 0-ULP copy.
        try std.testing.expectEqualSlices(f32, want_f32, out_f32.buf.sliceAs(f32, nb * m_rows).?);
        try std.testing.expectEqualSlices(f32, want_f32, out_f32_alias.buf.sliceAs(f32, nb * m_rows).?);
        try std.testing.expectEqualSlices(u16, want_bf, out_bf.buf.sliceAs(u16, nb * m_rows).?);
    }

    // 8. GdnGatesCompact (`q4_gdn_gates_compact`) + 9. GdnHfGates (`q4_gdn_hf_gates`, packed & unpacked).
    {
        const s_len: usize = 9;
        const hv: usize = 37;
        const count: usize = s_len * hv;

        var b_a = try ctx.allocBuffer(count * 2);
        defer b_a.deinit();
        var b_b = try ctx.allocBuffer(count * 2);
        defer b_b.deinit();
        var b_ba = try ctx.allocBuffer(s_len * 2 * hv * 2);
        defer b_ba.deinit();
        var b_alog = try ctx.allocBuffer(hv * 4);
        defer b_alog.deinit();
        var b_dt = try ctx.allocBuffer(hv * 2);
        defer b_dt.deinit();

        fillRandBf16(b_a.sliceAs(u16, count).?, &st, -6.0, 25.0);
        fillRandBf16(b_b.sliceAs(u16, count).?, &st, -6.0, 6.0);
        fillRandBf16(b_ba.sliceAs(u16, s_len * 2 * hv).?, &st, -6.0, 25.0);
        for (b_alog.sliceAs(f32, hv).?) |*v| v.* = randUniform(&st, -2.0, 1.5);
        fillRandBf16(b_dt.sliceAs(u16, hv).?, &st, -1.0, 1.0);

        const t_a = try b_a.asTensor(&.{@intCast(count)}, .bfloat16);
        const t_b = try b_b.asTensor(&.{@intCast(count)}, .bfloat16);
        const t_ba = try b_ba.asTensor(&.{ @intCast(s_len), @intCast(2 * hv) }, .bfloat16);
        const t_alog = try b_alog.asTensor(&.{@intCast(hv)}, .float32);
        const t_dt = try b_dt.asTensor(&.{@intCast(hv)}, .bfloat16);

        var out_cg = try GuardedOutTensor.init(&ctx, &.{@intCast(count)}, .float32);
        defer out_cg.deinit();
        var out_cb = try GuardedOutTensor.init(&ctx, &.{@intCast(count)}, .float32);
        defer out_cb.deinit();
        var out_ug = try GuardedOutTensor.init(&ctx, &.{@intCast(count)}, .float32);
        defer out_ug.deinit();
        var out_ub = try GuardedOutTensor.init(&ctx, &.{@intCast(count)}, .float32);
        defer out_ub.deinit();
        var out_pg = try GuardedOutTensor.init(&ctx, &.{@intCast(count)}, .float32);
        defer out_pg.deinit();
        var out_pb = try GuardedOutTensor.init(&ctx, &.{@intCast(count)}, .float32);
        defer out_pb.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeGdnGatesCompact(&ctx, &enc, t_a, t_b, out_cg.tensor, out_cb.tensor, @intCast(count));
        try wave2.encodeGdnHfGates(&ctx, &enc, t_a, t_b, t_alog, t_dt, out_ug.tensor, out_ub.tensor, @intCast(s_len), @intCast(hv), false);
        try wave2.encodeGdnHfGates(&ctx, &enc, t_ba, t_b, t_alog, t_dt, out_pg.tensor, out_pb.tensor, @intCast(s_len), @intCast(hv), true);
        enc.end();
        _ = try cb.commitAndWait();

        try out_cg.expectGuardIntact();
        try out_cb.expectGuardIntact();
        try out_ug.expectGuardIntact();
        try out_ub.expectGuardIntact();
        try out_pg.expectGuardIntact();
        try out_pb.expectGuardIntact();

        const want_g = try a.alloc(f32, count);
        defer a.free(want_g);
        const want_b = try a.alloc(f32, count);
        defer a.free(want_b);

        ref.gdnGatesCompact(b_a.sliceAs(u16, count).?, b_b.sliceAs(u16, count).?, want_g, want_b);
        try expectF32Close(want_g, out_cg.buf.sliceAs(f32, count).?, 1e-5, 1e-6);
        try expectF32Close(want_b, out_cb.buf.sliceAs(f32, count).?, 1e-5, 1e-6);

        ref.gdnHfGates(b_a.sliceAs(u16, count).?, b_b.sliceAs(u16, count).?, b_alog.sliceAs(f32, hv).?, b_dt.sliceAs(u16, hv).?, want_g, want_b, s_len, hv, false);
        try expectF32Close(want_g, out_ug.buf.sliceAs(f32, count).?, 1e-5, 1e-6);
        try expectF32Close(want_b, out_ub.buf.sliceAs(f32, count).?, 1e-5, 1e-6);

        ref.gdnHfGates(b_ba.sliceAs(u16, s_len * 2 * hv).?, b_b.sliceAs(u16, count).?, b_alog.sliceAs(f32, hv).?, b_dt.sliceAs(u16, hv).?, want_g, want_b, s_len, hv, true);
        try expectF32Close(want_g, out_pg.buf.sliceAs(f32, count).?, 1e-5, 1e-6);
        try expectF32Close(want_b, out_pb.buf.sliceAs(f32, count).?, 1e-5, 1e-6);
    }
}

test "gpu: wave2 family2 StridedLayoutCore ND layout/transpose/ring-write parity (11 KGDAG graphs, 13 legacy helpers)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "wave2 family2 StridedLayoutCore parity");

    var st: u64 = 0x2A02_F202;
    const a = std.testing.allocator;

    // 10. TransposeBshdToBhsd + 11. TransposeBhsdToBshd + 12. AttnGateMulBhsdToBshd.
    {
        const s_len: usize = 7;
        const n_heads: usize = 6;
        const d_head: usize = 43;
        const total = s_len * n_heads * d_head;

        var b_bshd = try ctx.allocBuffer(total * 2);
        defer b_bshd.deinit();
        var b_gate = try ctx.allocBuffer(total * 2);
        defer b_gate.deinit();
        fillRandBf16(b_bshd.sliceAs(u16, total).?, &st, -5.0, 5.0);
        fillRandBf16(b_gate.sliceAs(u16, total).?, &st, -6.0, 6.0);
        const t_bshd = try b_bshd.asTensor(&.{ @intCast(s_len), @intCast(n_heads), @intCast(d_head) }, .bfloat16);
        const t_gate = try b_gate.asTensor(&.{ @intCast(s_len), @intCast(n_heads), @intCast(d_head) }, .bfloat16);

        var out_bhsd = try GuardedOutTensor.init(&ctx, &.{ @intCast(n_heads), @intCast(s_len), @intCast(d_head) }, .bfloat16);
        defer out_bhsd.deinit();
        var out_back = try GuardedOutTensor.init(&ctx, &.{ @intCast(s_len), @intCast(n_heads), @intCast(d_head) }, .bfloat16);
        defer out_back.deinit();
        var out_gated = try GuardedOutTensor.init(&ctx, &.{ @intCast(s_len), @intCast(n_heads), @intCast(d_head) }, .bfloat16);
        defer out_gated.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeTransposeBshdToBhsd(&ctx, &enc, t_bshd, out_bhsd.tensor, @intCast(s_len), @intCast(n_heads), @intCast(d_head));
        try wave2.encodeTransposeBhsdToBshd(&ctx, &enc, out_bhsd.tensor, out_back.tensor, @intCast(s_len), @intCast(n_heads), @intCast(d_head));
        try wave2.encodeAttnGateMulBhsdToBshd(&ctx, &enc, out_bhsd.tensor, t_gate, out_gated.tensor, @intCast(s_len), @intCast(n_heads), @intCast(d_head));
        enc.end();
        _ = try cb.commitAndWait();

        try out_bhsd.expectGuardIntact();
        try out_back.expectGuardIntact();
        try out_gated.expectGuardIntact();

        const want_bhsd = try a.alloc(u16, total);
        defer a.free(want_bhsd);
        const want_gated = try a.alloc(u16, total);
        defer a.free(want_gated);
        ref.transposeBshdToBhsd(b_bshd.sliceAs(u16, total).?, want_bhsd, s_len, n_heads, d_head);
        ref.attnGateMulBhsdToBshd(want_bhsd, b_gate.sliceAs(u16, total).?, want_gated, s_len, n_heads, d_head);

        try std.testing.expectEqualSlices(u16, want_bhsd, out_bhsd.buf.sliceAs(u16, total).?);
        try std.testing.expectEqualSlices(u16, b_bshd.sliceAs(u16, total).?, out_back.buf.sliceAs(u16, total).?);
        try expectBf16UlpLe(want_gated, out_gated.buf.sliceAs(u16, total).?, 1);
    }

    // 13. ExtractStream0Bf16 + 14. WriteStream0Bf16 + 15. Hc4ExpandBf16 + 20. HcWriteBf16.
    {
        const s_len: usize = 5;
        const hc: usize = 4;
        const hidden: usize = 137;
        const flat = s_len * hidden;
        const full = s_len * hc * hidden;

        var b_h = try ctx.allocBuffer(full * 2);
        defer b_h.deinit();
        var b_branch = try ctx.allocBuffer(flat * 2);
        defer b_branch.deinit();
        var b_inj = try ctx.allocBuffer(s_len * hc * 2);
        defer b_inj.deinit();
        fillRandBf16(b_h.sliceAs(u16, full).?, &st, -3.0, 3.0);
        fillRandBf16(b_branch.sliceAs(u16, flat).?, &st, -3.0, 3.0);
        fillRandBf16(b_inj.sliceAs(u16, s_len * hc).?, &st, 0.1, 1.9);

        const t_h = try b_h.asTensor(&.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .bfloat16);
        const t_branch = try b_branch.asTensor(&.{ @intCast(s_len), @intCast(hidden) }, .bfloat16);
        const t_inj = try b_inj.asTensor(&.{ @intCast(s_len), @intCast(hc) }, .bfloat16);

        var out_s0 = try GuardedOutTensor.init(&ctx, &.{ @intCast(s_len), @intCast(hidden) }, .bfloat16);
        defer out_s0.deinit();
        var out_ws0 = try GuardedOutTensor.init(&ctx, &.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .bfloat16);
        defer out_ws0.deinit();
        @memcpy(out_ws0.buf.sliceAs(u16, full).?, b_h.sliceAs(u16, full).?);

        var out_exp = try GuardedOutTensor.init(&ctx, &.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .bfloat16);
        defer out_exp.deinit();
        var out_hcw = try GuardedOutTensor.init(&ctx, &.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .bfloat16);
        defer out_hcw.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeExtractStream0Bf16(&ctx, &enc, t_h, out_s0.tensor, @intCast(s_len), @intCast(hc), @intCast(hidden));
        try wave2.encodeWriteStream0Bf16(&ctx, &enc, t_branch, out_ws0.tensor, @intCast(s_len), @intCast(hc), @intCast(hidden));
        try wave2.encodeHc4ExpandBf16(&ctx, &enc, t_branch, out_exp.tensor, @intCast(s_len), @intCast(hc), @intCast(hidden));
        try wave2.encodeHcWriteBf16(&ctx, &enc, t_h, t_branch, t_inj, out_hcw.tensor, @intCast(s_len), @intCast(hc), @intCast(hidden));
        enc.end();
        _ = try cb.commitAndWait();

        try out_s0.expectGuardIntact();
        try out_ws0.expectGuardIntact();
        try out_exp.expectGuardIntact();
        try out_hcw.expectGuardIntact();

        const want_s0 = try a.alloc(u16, flat);
        defer a.free(want_s0);
        const want_ws0 = try a.alloc(u16, full);
        defer a.free(want_ws0);
        const want_exp = try a.alloc(u16, full);
        defer a.free(want_exp);
        const want_hcw = try a.alloc(u16, full);
        defer a.free(want_hcw);

        ref.extractStream0Bf16(b_h.sliceAs(u16, full).?, want_s0, s_len, hc, hidden);
        @memcpy(want_ws0, b_h.sliceAs(u16, full).?);
        ref.writeStream0Bf16(b_branch.sliceAs(u16, flat).?, want_ws0, s_len, hc, hidden);
        ref.hc4ExpandBf16(b_branch.sliceAs(u16, flat).?, want_exp, s_len, hc, hidden);
        ref.hcWriteBf16(b_h.sliceAs(u16, full).?, b_branch.sliceAs(u16, flat).?, b_inj.sliceAs(u16, s_len * hc).?, want_hcw, s_len, hc, hidden);

        try std.testing.expectEqualSlices(u16, want_s0, out_s0.buf.sliceAs(u16, flat).?);
        try std.testing.expectEqualSlices(u16, want_ws0, out_ws0.buf.sliceAs(u16, full).?);
        try std.testing.expectEqualSlices(u16, want_exp, out_exp.buf.sliceAs(u16, full).?);
        try std.testing.expectEqualSlices(u16, want_hcw, out_hcw.buf.sliceAs(u16, full).?);
    }

    // 16. CopyTapRowsBf16 + 17. Df2KvRingWriteBf16 + 18. KvGatherContiguousBf16 + 19. WriteCacheRowsBf16 (+ CaptureRow + CopyBf16).
    {
        const s_len: usize = 4;
        const pos_offset: usize = 3;
        const tap_idx: usize = 2;
        const n_taps: usize = 5;
        const hidden: usize = 71;
        const tap_total_rows = pos_offset + s_len + 2;

        var b_tap_src = try ctx.allocBuffer(s_len * hidden * 2);
        defer b_tap_src.deinit();
        fillRandBf16(b_tap_src.sliceAs(u16, s_len * hidden).?, &st, -4.0, 4.0);
        const t_tap_src = try b_tap_src.asTensor(&.{ @intCast(s_len), @intCast(hidden) }, .bfloat16);

        var out_tap = try GuardedOutTensor.init(&ctx, &.{ @intCast(tap_total_rows), @intCast(n_taps * hidden) }, .bfloat16);
        defer out_tap.deinit();
        @memset(out_tap.buf.sliceAs(u16, tap_total_rows * n_taps * hidden).?, 0x3C00);

        // DF2 KV ring write with wrap-around: sync_from=6, delta=5, cap=8 -> slots {6, 7, 0, 1, 2}.
        const hkv: usize = 3;
        const delta: usize = 5;
        const cap: usize = 8;
        const d_head: usize = 35;
        const sync_from: usize = 6;
        const kv_len: usize = 6;

        var b_sk = try ctx.allocBuffer(hkv * delta * d_head * 2);
        defer b_sk.deinit();
        var b_sv = try ctx.allocBuffer(hkv * delta * d_head * 2);
        defer b_sv.deinit();
        fillRandBf16(b_sk.sliceAs(u16, hkv * delta * d_head).?, &st, -5.0, 5.0);
        fillRandBf16(b_sv.sliceAs(u16, hkv * delta * d_head).?, &st, -5.0, 5.0);
        const t_sk = try b_sk.asTensor(&.{ @intCast(hkv), @intCast(delta), @intCast(d_head) }, .bfloat16);
        const t_sv = try b_sv.asTensor(&.{ @intCast(hkv), @intCast(delta), @intCast(d_head) }, .bfloat16);

        var out_dk = try GuardedOutTensor.init(&ctx, &.{ @intCast(hkv), @intCast(cap), @intCast(d_head) }, .bfloat16);
        defer out_dk.deinit();
        var out_dv = try GuardedOutTensor.init(&ctx, &.{ @intCast(hkv), @intCast(cap), @intCast(d_head) }, .bfloat16);
        defer out_dv.deinit();
        @memset(out_dk.buf.sliceAs(u16, hkv * cap * d_head).?, 0x1111);
        @memset(out_dv.buf.sliceAs(u16, hkv * cap * d_head).?, 0x2222);

        var out_gather = try GuardedOutTensor.init(&ctx, &.{ @intCast(hkv), @intCast(kv_len), @intCast(d_head) }, .bfloat16);
        defer out_gather.deinit();

        // WriteCacheRows + CaptureRow + CopyBf16.
        const wc_src_rows: usize = 9;
        const wc_dst_rows: usize = 11;
        const wc_dim: usize = 53;
        var b_wc_src = try ctx.allocBuffer(wc_src_rows * wc_dim * 2);
        defer b_wc_src.deinit();
        fillRandBf16(b_wc_src.sliceAs(u16, wc_src_rows * wc_dim).?, &st, -6.0, 6.0);
        const t_wc_src = try b_wc_src.asTensor(&.{ @intCast(wc_src_rows), @intCast(wc_dim) }, .bfloat16);

        var out_wc = try GuardedOutTensor.init(&ctx, &.{ @intCast(wc_dst_rows), @intCast(wc_dim) }, .bfloat16);
        defer out_wc.deinit();
        @memset(out_wc.buf.sliceAs(u16, wc_dst_rows * wc_dim).?, 0x3333);

        var out_cap = try GuardedOutTensor.init(&ctx, &.{@intCast(wc_dim)}, .bfloat16);
        defer out_cap.deinit();
        var out_cpy = try GuardedOutTensor.init(&ctx, &.{@intCast(wc_src_rows * wc_dim)}, .bfloat16);
        defer out_cpy.deinit();
        @memset(out_cpy.buf.sliceAs(u16, wc_src_rows * wc_dim).?, 0x4444);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeCopyTapRowsBf16(&ctx, &enc, t_tap_src, out_tap.tensor, @intCast(s_len), @intCast(pos_offset), @intCast(tap_idx), @intCast(n_taps), @intCast(hidden));
        try wave2.encodeDf2KvRingWriteBf16(&ctx, &enc, t_sk, t_sv, out_dk.tensor, out_dv.tensor, @intCast(hkv), @intCast(delta), @intCast(cap), @intCast(d_head), @intCast(sync_from));
        try wave2.encodeKvGatherContiguousBf16(&ctx, &enc, out_dk.tensor, out_gather.tensor, @intCast(hkv), @intCast(kv_len), @intCast(cap), @intCast(d_head));
        try wave2.encodeWriteCacheRowsBf16(&ctx, &enc, t_wc_src, out_wc.tensor, 4, 2, 5, @intCast(wc_dim));
        try wave2.encodeCaptureRowBf16(&ctx, &enc, t_wc_src, out_cap.tensor, 6, @intCast(wc_dim));
        try wave2.encodeCopyBf16(&ctx, &enc, t_wc_src, 17, out_cpy.tensor, 29, 113);
        enc.end();
        _ = try cb.commitAndWait();

        try out_tap.expectGuardIntact();
        try out_dk.expectGuardIntact();
        try out_dv.expectGuardIntact();
        try out_gather.expectGuardIntact();
        try out_wc.expectGuardIntact();
        try out_cap.expectGuardIntact();
        try out_cpy.expectGuardIntact();

        const want_tap = try a.alloc(u16, tap_total_rows * n_taps * hidden);
        defer a.free(want_tap);
        @memset(want_tap, 0x3C00);
        ref.copyTapRowsBf16(b_tap_src.sliceAs(u16, s_len * hidden).?, want_tap, s_len, pos_offset, tap_idx, n_taps, hidden);
        try std.testing.expectEqualSlices(u16, want_tap, out_tap.buf.sliceAs(u16, tap_total_rows * n_taps * hidden).?);

        const want_dk = try a.alloc(u16, hkv * cap * d_head);
        defer a.free(want_dk);
        const want_dv = try a.alloc(u16, hkv * cap * d_head);
        defer a.free(want_dv);
        @memset(want_dk, 0x1111);
        @memset(want_dv, 0x2222);
        ref.df2KvRingWriteBf16(b_sk.sliceAs(u16, hkv * delta * d_head).?, b_sv.sliceAs(u16, hkv * delta * d_head).?, want_dk, want_dv, hkv, delta, cap, d_head, sync_from);
        try std.testing.expectEqualSlices(u16, want_dk, out_dk.buf.sliceAs(u16, hkv * cap * d_head).?);
        try std.testing.expectEqualSlices(u16, want_dv, out_dv.buf.sliceAs(u16, hkv * cap * d_head).?);

        const want_gather = try a.alloc(u16, hkv * kv_len * d_head);
        defer a.free(want_gather);
        ref.kvGatherContiguousBf16(want_dk, want_gather, hkv, kv_len, cap, d_head);
        try std.testing.expectEqualSlices(u16, want_gather, out_gather.buf.sliceAs(u16, hkv * kv_len * d_head).?);

        const want_wc = try a.alloc(u16, wc_dst_rows * wc_dim);
        defer a.free(want_wc);
        @memset(want_wc, 0x3333);
        ref.writeCacheRowsBf16(b_wc_src.sliceAs(u16, wc_src_rows * wc_dim).?, want_wc, 4, 2, 5, wc_dim);
        try std.testing.expectEqualSlices(u16, want_wc, out_wc.buf.sliceAs(u16, wc_dst_rows * wc_dim).?);

        const wc_src_sl = b_wc_src.sliceAs(u16, wc_src_rows * wc_dim).?;
        try std.testing.expectEqualSlices(u16, wc_src_sl[6 * wc_dim .. 7 * wc_dim], out_cap.buf.sliceAs(u16, wc_dim).?);
        const want_cpy = try a.alloc(u16, wc_src_rows * wc_dim);
        defer a.free(want_cpy);
        @memset(want_cpy, 0x4444);
        @memcpy(want_cpy[29 .. 29 + 113], wc_src_sl[17 .. 17 + 113]);
        try std.testing.expectEqualSlices(u16, want_cpy, out_cpy.buf.sliceAs(u16, wc_src_rows * wc_dim).?);
    }
}

test "gpu: wave2 family3 RowNormQuantCore norm/FWHT/quant/HC parity (7 KGDAG graphs, 7 legacy helpers)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "wave2 family3 RowNormQuantCore parity");

    var st: u64 = 0x2A03_F303;
    const a = std.testing.allocator;

    // 21. HeadRmsNormBhsd (`q4_head_rmsnorm_bhsd`) — both out-of-place AND in-place (`dst == src`).
    {
        const n_heads: usize = 6;
        const s_len: usize = 5;
        const d_head: usize = 128;
        const eps: f32 = 1e-6;
        const total = n_heads * s_len * d_head;

        var b_src = try ctx.allocBuffer(total * 2);
        defer b_src.deinit();
        var b_inplace = try ctx.allocBuffer(total * 2);
        defer b_inplace.deinit();
        var b_nw = try ctx.allocBuffer(d_head * 2);
        defer b_nw.deinit();
        fillRandBf16(b_src.sliceAs(u16, total).?, &st, -3.0, 3.0);
        @memcpy(b_inplace.sliceAs(u16, total).?, b_src.sliceAs(u16, total).?);
        fillRandBf16(b_nw.sliceAs(u16, d_head).?, &st, 0.5, 1.5);

        const t_src = try b_src.asTensor(&.{ @intCast(n_heads), @intCast(s_len), @intCast(d_head) }, .bfloat16);
        const t_inplace = try b_inplace.asTensor(&.{ @intCast(n_heads), @intCast(s_len), @intCast(d_head) }, .bfloat16);
        const t_nw = try b_nw.asTensor(&.{@intCast(d_head)}, .bfloat16);

        var out = try GuardedOutTensor.init(&ctx, &.{ @intCast(n_heads), @intCast(s_len), @intCast(d_head) }, .bfloat16);
        defer out.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeHeadRmsNormBhsd(&ctx, &enc, t_src, t_nw, out.tensor, @intCast(s_len), @intCast(n_heads), @intCast(d_head), eps);
        try wave2.encodeHeadRmsNormBhsd(&ctx, &enc, t_inplace, t_nw, t_inplace, @intCast(s_len), @intCast(n_heads), @intCast(d_head), eps);
        enc.end();
        _ = try cb.commitAndWait();

        try out.expectGuardIntact();
        const want = try a.alloc(u16, total);
        defer a.free(want);
        ref.headRmsNormBhsd(b_src.sliceAs(u16, total).?, b_nw.sliceAs(u16, d_head).?, want, n_heads, s_len, d_head, eps);
        try std.testing.expectEqualSlices(u16, want, out.buf.sliceAs(u16, total).?);
        try std.testing.expectEqualSlices(u16, want, b_inplace.sliceAs(u16, total).?);
    }

    // 22. H256RotateBf16 (`q4_h256_rotate_bf16`) + 23. QuantActFg32 (`ds41_quant_act_fg32`) + 24. QuantActB256f (`ds41_quant_act_b256f`).
    {
        const m_rows: usize = 5;
        const k_dim: usize = 768; // 3 x 256 blocks, 24 x 32 groups
        const nb32 = k_dim / 32;
        const nb256 = k_dim / 256;
        const total = m_rows * k_dim;
        const floor_s: f32 = 1e-6;

        var b_x = try ctx.allocBuffer(total * 2);
        defer b_x.deinit();
        fillRandBf16(b_x.sliceAs(u16, total).?, &st, -4.0, 4.0);
        // Set row 4, block 2 all zeros to exercise floor_s clamping on both QuantActFg32 and QuantActB256f!
        @memset(b_x.sliceAs(u16, total).?[4 * k_dim + 512 .. 4 * k_dim + 768], 0);
        const t_x = try b_x.asTensor(&.{ @intCast(m_rows), @intCast(k_dim) }, .bfloat16);

        var out_rot = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(k_dim) }, .bfloat16);
        defer out_rot.deinit();
        var out_fg32_q = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(k_dim) }, .int8);
        defer out_fg32_q.deinit();
        var out_fg32_s = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(nb32) }, .float32);
        defer out_fg32_s.deinit();
        var out_b256_q = try GuardedOutTensor.init(&ctx, &.{ @intCast(m_rows), @intCast(k_dim) }, .int8);
        defer out_b256_q.deinit();
        var out_b256_s = try GuardedOutTensor.init(&ctx, &.{ @intCast(nb256), @intCast(m_rows) }, .float32);
        defer out_b256_s.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeH256RotateBf16(&ctx, &enc, t_x, out_rot.tensor, @intCast(m_rows), @intCast(k_dim));
        try wave2.encodeQuantActFg32(&ctx, &enc, t_x, out_fg32_q.tensor, out_fg32_s.tensor, @intCast(m_rows), @intCast(k_dim), floor_s);
        try wave2.encodeQuantActB256f(&ctx, &enc, t_x, out_b256_q.tensor, out_b256_s.tensor, @intCast(m_rows), @intCast(k_dim), floor_s);
        enc.end();
        _ = try cb.commitAndWait();

        try out_rot.expectGuardIntact();
        try out_fg32_q.expectGuardIntact();
        try out_fg32_s.expectGuardIntact();
        try out_b256_q.expectGuardIntact();
        try out_b256_s.expectGuardIntact();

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

        ref.h256RotateBf16(b_x.sliceAs(u16, total).?, want_rot, m_rows, k_dim);
        ref.quantActFg32(b_x.sliceAs(u16, total).?, want_fg32_q, want_fg32_s, m_rows, k_dim, floor_s);
        ref.quantActB256f(b_x.sliceAs(u16, total).?, want_b256_q, want_b256_s, m_rows, k_dim, floor_s);

        // Exact 0-ULP bit-for-bit parity on H256RotateBf16, QuantActFg32, and QuantActB256f!
        try std.testing.expectEqualSlices(u16, want_rot, out_rot.buf.sliceAs(u16, total).?);
        try std.testing.expectEqualSlices(f32, want_fg32_s, out_fg32_s.buf.sliceAs(f32, m_rows * nb32).?);
        try std.testing.expectEqualSlices(i8, want_fg32_q, out_fg32_q.buf.sliceAs(i8, total).?);
        try std.testing.expectEqualSlices(f32, want_b256_s, out_b256_s.buf.sliceAs(f32, nb256 * m_rows).?);
        try std.testing.expectEqualSlices(i8, want_b256_q, out_b256_q.buf.sliceAs(i8, total).?);
    }

    // 25. Hc4CollapseBf16 (`ds41_hc4_collapse`) + 26. HcGroupNormBf16 (`q4_hc_group_norm`) + 27. HcDynamicMixBf16 (`q4_hc_dynamic_mix`).
    {
        const s_len: usize = 5;
        const hc: usize = 4;
        const hidden: usize = 517; // Exercises >256 strided 8-warp tree reduction AND non-multiple-of-256 tail!
        const eps: f32 = 1e-6;
        const full = s_len * hc * hidden;
        const flat = s_len * hidden;

        var b_h = try ctx.allocBuffer(full * 2);
        defer b_h.deinit();
        var b_nw = try ctx.allocBuffer(hc * hidden * 2);
        defer b_nw.deinit();
        var b_up = try ctx.allocBuffer(full * 2);
        defer b_up.deinit();
        fillRandBf16(b_h.sliceAs(u16, full).?, &st, -3.0, 3.0);
        fillRandBf16(b_nw.sliceAs(u16, hc * hidden).?, &st, 0.5, 1.5);
        fillRandBf16(b_up.sliceAs(u16, full).?, &st, -5.0, 5.0);

        const t_h = try b_h.asTensor(&.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .bfloat16);
        const t_nw = try b_nw.asTensor(&.{ @intCast(hc), @intCast(hidden) }, .bfloat16);
        const t_up = try b_up.asTensor(&.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .bfloat16);

        var out_col = try GuardedOutTensor.init(&ctx, &.{ @intCast(s_len), @intCast(hidden) }, .bfloat16);
        defer out_col.deinit();
        var out_n4 = try GuardedOutTensor.init(&ctx, &.{ @intCast(s_len), @intCast(hc), @intCast(hidden) }, .bfloat16);
        defer out_n4.deinit();
        var out_mix = try GuardedOutTensor.init(&ctx, &.{ @intCast(s_len), @intCast(hidden) }, .bfloat16);
        defer out_mix.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try wave2.encodeHc4CollapseBf16(&ctx, &enc, t_h, out_col.tensor, @intCast(s_len), @intCast(hc), @intCast(hidden));
        try wave2.encodeHcGroupNormBf16(&ctx, &enc, t_h, t_nw, out_n4.tensor, @intCast(s_len), @intCast(hc), @intCast(hidden), eps);
        try wave2.encodeHcDynamicMixBf16(&ctx, &enc, t_up, out_n4.tensor, out_mix.tensor, @intCast(s_len), @intCast(hc), @intCast(hidden));
        enc.end();
        _ = try cb.commitAndWait();

        try out_col.expectGuardIntact();
        try out_n4.expectGuardIntact();
        try out_mix.expectGuardIntact();

        const want_col = try a.alloc(u16, flat);
        defer a.free(want_col);
        const want_n4 = try a.alloc(u16, full);
        defer a.free(want_n4);
        const want_mix = try a.alloc(u16, flat);
        defer a.free(want_mix);

        ref.hc4CollapseBf16(b_h.sliceAs(u16, full).?, want_col, s_len, hc, hidden);
        ref.hcGroupNormBf16(b_h.sliceAs(u16, full).?, b_nw.sliceAs(u16, hc * hidden).?, want_n4, s_len, hc, hidden, eps);
        ref.hcDynamicMixBf16(b_up.sliceAs(u16, full).?, want_n4, want_mix, s_len, hc, hidden);

        try std.testing.expectEqualSlices(u16, want_col, out_col.buf.sliceAs(u16, flat).?);
        try std.testing.expectEqualSlices(u16, want_n4, out_n4.buf.sliceAs(u16, full).?);
        try expectBf16UlpLe(want_mix, out_mix.buf.sliceAs(u16, flat).?, 1);
    }
}

test "gpu: wave2 families 1-3 fail-closed InvalidShape probes (MapCore, StridedLayoutCore, RowNormQuantCore)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "wave2 families 1-3 fail-closed InvalidShape probes");

    var b_bf64 = try ctx.allocBuffer(64 * 2);
    defer b_bf64.deinit();
    var b_bf256 = try ctx.allocBuffer(256 * 2);
    defer b_bf256.deinit();
    var b_bf512 = try ctx.allocBuffer(512 * 2);
    defer b_bf512.deinit();
    var b_f32_64 = try ctx.allocBuffer(64 * 4);
    defer b_f32_64.deinit();
    var b_i8_512 = try ctx.allocBuffer(512);
    defer b_i8_512.deinit();
    var b_f32_16 = try ctx.allocBuffer(16 * 4);
    defer b_f32_16.deinit();

    const t_bf64 = try b_bf64.asTensor(&.{64}, .bfloat16);
    const t_bf256 = try b_bf256.asTensor(&.{256}, .bfloat16);
    const t_bf512 = try b_bf512.asTensor(&.{ 2, 256 }, .bfloat16);
    const t_f32_64 = try b_f32_64.asTensor(&.{64}, .float32);
    const t_i8_512 = try b_i8_512.asTensor(&.{ 2, 256 }, .int8);
    const t_f32_16 = try b_f32_16.asTensor(&.{16}, .float32);

    var out_small = try GuardedOutTensor.init(&ctx, &.{32}, .bfloat16);
    defer out_small.deinit();
    @memset(out_small.buf.sliceAs(u16, 32).?, 0xA5A5);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();

    // Family 1 (MapCore): undersized out, wrong dtype, u32 overflow
    try std.testing.expectError(error.InvalidShape, wave2.encodeSiluBf16(&ctx, &enc, t_bf64, out_small.tensor, 64, 1.0));
    try std.testing.expectError(error.InvalidShape, wave2.encodeSiluBf16(&ctx, &enc, t_f32_64, out_small.tensor, 32, 1.0));
    try std.testing.expectError(error.InvalidShape, wave2.encodeSwigluSplitBf16(&ctx, &enc, t_bf256, out_small.tensor, 0x10000, 0x10000));
    try std.testing.expectError(error.InvalidShape, wave2.encodeSwigluSplitBf16(&ctx, &enc, t_bf256, out_small.tensor, 1, 0x80000000));

    // Family 2 (StridedLayoutCore): undersized out, wrong dtype, ring cap==0 / delta>cap, kv_len>cap, copy OOB
    try std.testing.expectError(error.InvalidShape, wave2.encodeTransposeBshdToBhsd(&ctx, &enc, t_bf256, out_small.tensor, 4, 8, 8));
    try std.testing.expectError(error.InvalidShape, wave2.encodeTransposeBshdToBhsd(&ctx, &enc, t_f32_64, out_small.tensor, 2, 4, 4));
    try std.testing.expectError(error.InvalidShape, wave2.encodeDf2KvRingWriteBf16(&ctx, &enc, t_bf64, t_bf64, t_bf256, t_bf256, 2, 4, 0, 8, 0));
    try std.testing.expectError(error.InvalidShape, wave2.encodeDf2KvRingWriteBf16(&ctx, &enc, t_bf64, t_bf64, t_bf256, t_bf256, 2, 9, 8, 8, 0));
    try std.testing.expectError(error.InvalidShape, wave2.encodeKvGatherContiguousBf16(&ctx, &enc, t_bf256, out_small.tensor, 2, 9, 8, 8));
    try std.testing.expectError(error.InvalidShape, wave2.encodeCopyBf16(&ctx, &enc, t_bf64, 0, out_small.tensor, 16, 32));

    // Family 3 (RowNormQuantCore): H256 non-multiple-of-256, QuantActFg32 non-multiple-of-32 + wrong dtype
    try std.testing.expectError(error.InvalidShape, wave2.encodeH256RotateBf16(&ctx, &enc, t_bf512, t_bf512, 1, 300));
    try std.testing.expectError(error.InvalidShape, wave2.encodeH256RotateBf16(&ctx, &enc, t_bf512, out_small.tensor, 2, 256));
    try std.testing.expectError(error.InvalidShape, wave2.encodeQuantActFg32(&ctx, &enc, t_bf512, t_i8_512, t_f32_16, 2, 48, 1e-6));
    try std.testing.expectError(error.InvalidShape, wave2.encodeQuantActFg32(&ctx, &enc, t_bf512, t_bf512, t_f32_16, 2, 256, 1e-6));

    enc.end();
    _ = try cb.commitAndWait();

    try out_small.expectGuardIntact();
    for (out_small.buf.sliceAs(u16, 32).?) |v| try std.testing.expectEqual(@as(u16, 0xA5A5), v);
}
