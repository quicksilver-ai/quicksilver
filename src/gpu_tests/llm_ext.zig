//! ext.llm and qs.llm.Step parity against llm_ref (L1.3, L1.4).
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_operands");
const common = @import("common.zig");
const lcgNext = common.lcgNext;
const randUniform = common.randUniform;

test "gpu: ext.llm fused primitives (rmsNormResidual, swiglu, ropePagedKv + pagedGqa, moeRouteTopK, greedyArgmax, gdnStep, DoubleBufferedScheduler)" {
    const ext = qs.ext;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var sched = try ext.DoubleBufferedScheduler.initWithContext(&ctx, 16 * 1024 * 1024);
    defer sched.deinit();

    // 1. Test rmsNormResidual + fusedSwiglu + moeRouteTopK + greedyArgmax + gdnStep + KvPool + pagedGqa!
    const ticket = try sched.beginRound();
    const arena = ticket.arena;

    // rmsNormResidual (M=4, H=256)
    const x = try arena.allocTensor(&.{ 4, 256 }, .bfloat16);
    const res = try arena.allocTensor(&.{ 4, 256 }, .bfloat16);
    const nw = try arena.allocTensor(&.{256}, .bfloat16);
    const x_out = try arena.allocTensor(&.{ 4, 256 }, .bfloat16);
    const normed = try arena.allocTensor(&.{ 4, 256 }, .bfloat16);
    for (x.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((i % 7) + 1)) * 0.25);
    for (res.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(0.5);
    for (nw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(1.0);

    // fusedSwiglu (M=4, 2*I=128 -> I=64)
    const gu = try arena.allocTensor(&.{ 4, 128 }, .bfloat16);
    const act = try arena.allocTensor(&.{ 4, 64 }, .bfloat16);
    for (gu.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(if ((i % 128) < 64) 1.0 else 2.0);

    // moeRouteTopK (M=2, E=16, K=4)
    const moe_logits = try arena.allocTensor(&.{ 2, 16 }, .bfloat16);
    const moe_ids = try arena.allocTensor(&.{ 2, 4 }, .int32);
    const moe_w = try arena.allocTensor(&.{ 2, 4 }, .float32);
    const ml_s = moe_logits.hostSlice(u16).?;
    for (0..2) |m_i| {
        for (0..16) |e_i| {
            // Make experts 11, 3, 15, 7 the strict top-4!
            const sc: f32 = if (e_i == 11) 9.0 else if (e_i == 3) 7.0 else if (e_i == 15) 5.0 else if (e_i == 7) 4.0 else 0.1;
            ml_s[m_i * 16 + e_i] = qs.f32ToBf16(sc);
        }
    }

    // greedyArgmax (B=2, V=1024) with exact tie at indices 100 and 500 -> MUST pick 100!
    const lm_logits = try arena.allocTensor(&.{ 2, 1024 }, .bfloat16);
    const arg_ids = try arena.allocTensor(&.{2}, .int32);
    const arg_vals = try arena.allocTensor(&.{2}, .float32);
    for (lm_logits.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(-1.0);
    lm_logits.hostSlice(u16).?[100] = qs.f32ToBf16(6.5);
    lm_logits.hostSlice(u16).?[500] = qs.f32ToBf16(6.5);
    lm_logits.hostSlice(u16).?[1024 + 777] = qs.f32ToBf16(8.0);

    // KvPool + ropePagedKvAppend + pagedGqaAttention (B=1, SQ=2, HQ=4, HKV=2, D=64, page_size=16)
    var kv_pool = try ext.KvPool.init(std.testing.allocator, ctx.dev, .{
        .num_layers = 1,
        .num_pages = 4,
        .page_size = 16,
        .num_kv_heads = 2,
        .head_dim = 64,
    });
    defer kv_pool.deinit();
    const p0 = try kv_pool.allocPage();
    try std.testing.expectEqual(@as(u32, 0), p0);
    // Double-free guard check on a second page.
    const p1 = try kv_pool.allocPage();
    try kv_pool.freePage(p1);
    try std.testing.expectError(qs.Error.UnsupportedOperation, kv_pool.freePage(p1));

    const qkv = try arena.allocTensor(&.{ 2, (4 + 4) * 64 }, .bfloat16);
    for (qkv.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((i % 13) + 1)) * 0.1);
    const pos = try arena.allocTensor(&.{2}, .int32);
    pos.hostSlice(i32).?[0] = 0;
    pos.hostSlice(i32).?[1] = 1;
    const slots = try arena.allocTensor(&.{2}, .int32);
    slots.hostSlice(i32).?[0] = 0;
    slots.hostSlice(i32).?[1] = 1;
    const q_rot = try arena.allocTensor(&.{ 1, 2, 4, 64 }, .bfloat16);
    const bt = try arena.allocTensor(&.{ 1, 4 }, .int32);
    bt.hostSlice(i32).?[0] = 0;
    bt.hostSlice(i32).?[1] = -1;
    bt.hostSlice(i32).?[2] = -1;
    bt.hostSlice(i32).?[3] = -1;
    const seq_lens = try arena.allocTensor(&.{1}, .int32);
    seq_lens.hostSlice(i32).?[0] = 2;
    const attn_out = try arena.allocTensor(&.{ 1, 2, 4, 64 }, .bfloat16);

    // gdnStep (B=1, H=2, DK=32, DV=32)
    const gq = try arena.allocTensor(&.{ 1, 2, 32 }, .bfloat16);
    const gk = try arena.allocTensor(&.{ 1, 2, 32 }, .bfloat16);
    const gv = try arena.allocTensor(&.{ 1, 2, 32 }, .bfloat16);
    const gdec = try arena.allocTensor(&.{ 1, 2 }, .float32);
    const gbeta = try arena.allocTensor(&.{ 1, 2 }, .float32);
    const gstate = try arena.allocTensor(&.{ 1, 2, 32, 32 }, .float32);
    const gout = try arena.allocTensor(&.{ 1, 2, 32 }, .bfloat16);
    for (gq.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(1.0);
    for (gk.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(0.25);
    for (gv.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(2.0);
    for (gdec.hostSlice(f32).?) |*v| v.* = 0.5;
    for (gbeta.hostSlice(f32).?) |*v| v.* = 1.0;
    @memset(gstate.hostSlice(f32).?, 0.0);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x, res, nw, x_out, normed, 1e-6);
    try ext.llm.fusedSwiglu(ctx.dev, &ctx.pipelines, &enc, gu, act);
    try ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, moe_logits, null, moe_ids, moe_w, .{ .top_k = 4 });
    try ext.llm.greedyArgmax(ctx.dev, &ctx.pipelines, &enc, lm_logits, arg_ids, arg_vals);
    try ext.llm.ropePagedKvAppend(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        qkv,
        null,
        null,
        pos,
        slots,
        q_rot,
        try kv_pool.kFlatTensor(0),
        try kv_pool.vFlatTensor(0),
        .{ .hq = 4, .hkv = 2, .head_dim = 64, .rope_dims = 64 },
    );
    enc.memoryBarrierBuffers();
    try ext.llm.pagedGqaAttention(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        q_rot,
        try kv_pool.kTensor(0),
        try kv_pool.vTensor(0),
        bt,
        seq_lens,
        attn_out,
        .{ .page_size = 16, .scale = 1.0 / 8.0, .is_causal = true },
    );
    try ext.llm.gdnStep(ctx.dev, &ctx.pipelines, &enc, gq, gk, gv, gdec, gbeta, gstate, gout);
    enc.end();
    try cb.signalSharedEvent(ticket.event, ticket.signal_value);
    try sched.submitAsync(ticket, &cb);
    _ = try sched.waitSlot(ticket.slot);

    // Verify outputs!
    // rmsNormResidual: x_out[0] = x[0] + res[0] = 0.25 + 0.5 = 0.75; normed[0] finite & positive.
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), qs.bf16ToF32(x_out.hostSlice(u16).?[0]), 0.02);
    const norm0 = qs.bf16ToF32(normed.hostSlice(u16).?[0]);
    try std.testing.expect(std.math.isFinite(norm0) and norm0 > 0.0);
    // SwiGLU(1.0) * 2.0 = (1 / (1 + e^-1)) * 2 = 1.4621
    try std.testing.expectApproxEqAbs(@as(f32, 1.4621), qs.bf16ToF32(act.hostSlice(u16).?[0]), 0.03);
    // MoE Top-4 strict order: [11, 3, 15, 7]
    const ids_s = moe_ids.hostSlice(i32).?;
    try std.testing.expectEqual(@as(i32, 11), ids_s[0]);
    try std.testing.expectEqual(@as(i32, 3), ids_s[1]);
    try std.testing.expectEqual(@as(i32, 15), ids_s[2]);
    try std.testing.expectEqual(@as(i32, 7), ids_s[3]);
    // Greedy argmax tie-break: row 0 -> 100 (NOT 500!), row 1 -> 777
    try std.testing.expectEqual(@as(i32, 100), arg_ids.hostSlice(i32).?[0]);
    try std.testing.expectEqual(@as(i32, 777), arg_ids.hostSlice(i32).?[1]);
    // GDN step: S starts 0 -> S += 0.25 * 2.0 = 0.5 -> out = sum_{32}(0.5 * 1.0) = 16.0
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), qs.bf16ToF32(gout.hostSlice(u16).?[0]), 0.1);
    // Paged GQA attention output is finite & non-zero (strictly rejects NaN!)
    const attn0 = qs.bf16ToF32(attn_out.hostSlice(u16).?[0]);
    try std.testing.expect(std.math.isFinite(attn0) and attn0 != 0.0);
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
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    var rng: u64 = 0x1234_5678_9abc_def0;
    // H=256 (vectorized) and H=257 (tail scalar path, odd width).
    for ([_]usize{ 256, 257 }) |H| {
        const M: usize = 4;
        const x = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        const residual = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        const weight = try arena.allocTensor(&.{@intCast(H)}, .bfloat16);
        const x_out = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        const normed = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
        for (residual.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
        for (weight.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));

        const x_alias = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        const normed_unweighted = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        @memcpy(x_alias.hostSlice(u16).?, x.hostSlice(u16).?);
        const x_orig = try std.testing.allocator.dupe(u16, x.hostSlice(u16).?);
        defer std.testing.allocator.free(x_orig);
        const res_copy = try std.testing.allocator.dupe(u16, residual.hostSlice(u16).?);
        defer std.testing.allocator.free(res_copy);
        const w_copy = try std.testing.allocator.dupe(u16, weight.hostSlice(u16).?);
        defer std.testing.allocator.free(w_copy);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        // A5 (E01): strided weight (stride 2) must be refused before any GPU dispatch.
        var strided_weight = try arena.allocTensor(&.{@intCast(2 * H)}, .bfloat16);
        strided_weight.shape[0] = @intCast(H);
        strided_weight.strides[0] = 2;
        try std.testing.expectError(qs.Error.InvalidShape, qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x, residual, strided_weight, x_out, normed, 1e-5));
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x, residual, weight, x_out, normed, 1e-5);
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x_alias, residual, null, x_alias, normed_unweighted, 1e-5);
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
        try std.testing.expectEqualSlices(u16, ref_x_out, x_out.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, ref_x_out_u, x_alias.hostSlice(u16).?);
        // normed: the sum_sq reduction (positive terms) is reassociated by the kernel's simd_sum
        // tree vs the oracle's serial FMA chain. Its relative error is at most γ_H, so inv_rms and
        // the output carry at most 0.5·γ_H relative error (0.5·257·2^-24 = 7.7e-6), far below
        // the 2 BF16 ULP (1.6e-2) relative bound and multiplicative in |x|; absolute floor 0.
        for (ref_normed, normed.hostSlice(u16).?) |e, g| try expectBf16Near(e, g, 0, BF16_2ULP_REL);
        for (ref_normed_u, normed_unweighted.hostSlice(u16).?) |e, g| try expectBf16Near(e, g, 0, BF16_2ULP_REL);
    }

    // Fused GeGLU: I=64 (full vector) and I=65 (tail); inputs include values above the +/-20 clamp.
    for ([_]usize{ 64, 65 }) |I| {
        const M: usize = 4;
        const gu = try arena.allocTensor(&.{ @intCast(M), @intCast(2 * I) }, .bfloat16);
        const act = try arena.allocTensor(&.{ @intCast(M), @intCast(I) }, .bfloat16);
        for (gu.hostSlice(u16).?, 0..) |*v, i| {
            const val: f32 = if (i % 17 == 0) 40.0 else if (i % 19 == 0) -40.0 else randUniform(&rng, -4.0, 4.0);
            v.* = qs.f32ToBf16(val);
        }
        const gu_copy = try std.testing.allocator.dupe(u16, gu.hostSlice(u16).?);
        defer std.testing.allocator.free(gu_copy);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.fusedGeglu(ctx.dev, &ctx.pipelines, &enc, gu, act);
        enc.end();
        _ = try cb.commitAndWait();

        const ref_act = try std.testing.allocator.alloc(u16, M * I);
        defer std.testing.allocator.free(ref_act);
        try ref.gated(gu_copy, ref_act, M, I, .geglu);
        // GeGLU is elementwise: out = 0.5·g·(1+tanh(c))·u. The kernel's tanh and the polynomial
        // argument differ from the oracle's by a few FP32 ULPs: an absolute error of δ in
        // (1+tanh(c)) and δc in c changes the output by at most 0.5·|g·u|·(δ + δc). With δ ≤
        // 8u (u = 2^-24) and δc ≤ 8u·|c|, the floor is 0.5·|g·u|·8u·(1+|c|) per element; the
        // output BF16 rounding is the 1 ULP relative bound.
        const pair_s = gu_copy;
        const exp_u: f64 = FP32_U;
        for (0..M) |m| {
            for (0..I) |c| {
                const gv: f64 = qs.bf16ToF32(pair_s[m * 2 * I + c]);
                const uv: f64 = qs.bf16ToF32(pair_s[m * 2 * I + I + c]);
                const gc = std.math.clamp(gv, -20.0, 20.0);
                const cval = std.math.clamp(0.7978845608 * (gc + 0.044715 * gc * gc * gc), -15.0, 15.0);
                const floor: f32 = @floatCast(0.5 * @abs(gv * uv) * 8.0 * exp_u * (1.0 + @abs(cval)));
                try expectBf16Near(ref_act[m * I + c], act.hostSlice(u16).?[m * I + c], floor, BF16_1ULP_REL);
            }
        }
    }
}

test "gpu: L1.3 moeRouteTopK parity vs llm_ref (sigmoid+bias, renorm=false, tie-break, bf16 out)" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const M: usize = 2;
    // E=64 spans two register slots per lane (epl = 2): experts 5 and 37 tie on the same lane in
    // different slots, exercising the cross-slot tie path.
    const E: usize = 64;
    const K: usize = 4;
    var rng: u64 = 0x0f0f_1e1e_2d2d_3c3c;
    const logits = try arena.allocTensor(&.{ M, E }, .bfloat16);
    for (logits.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -3.0, 3.0));
    for (0..E) |ei| logits.hostSlice(u16).?[E + ei] = qs.f32ToBf16(-3.0);
    logits.hostSlice(u16).?[E + 5] = qs.f32ToBf16(7.0);
    logits.hostSlice(u16).?[E + 37] = qs.f32ToBf16(7.0);
    const bias = try arena.allocTensor(&.{E}, .float32);
    for (bias.hostSlice(f32).?) |*v| v.* = randUniform(&rng, -0.5, 0.5);
    bias.hostSlice(f32).?[5] = 0.0;
    bias.hostSlice(f32).?[37] = 0.0;

    const ids = try arena.allocTensor(&.{ M, K }, .int32);
    const w_f32 = try arena.allocTensor(&.{ M, K }, .float32);
    const ids_bf = try arena.allocTensor(&.{ M, K }, .int32);
    const w_bf = try arena.allocTensor(&.{ M, K }, .bfloat16);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, logits, bias, ids, w_f32, .{ .top_k = K, .use_sigmoid = true, .renorm = false, .route_scale = 1.5 });
    try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, logits, bias, ids_bf, w_bf, .{ .top_k = K, .renorm = true });
    enc.end();
    _ = try cb.commitAndWait();

    const logits_s = logits.hostSlice(u16).?;
    const bias_s = bias.hostSlice(f32).?;
    var ref_ids: [M * K]i32 = undefined;
    var ref_w: [M * K]f32 = undefined;
    try ref.moeRouteTopK(logits_s, bias_s, &ref_ids, &ref_w, M, E, .{ .top_k = @intCast(K), .use_sigmoid = true, .renorm = false, .route_scale = 1.5 });
    try std.testing.expectEqualSlices(i32, &ref_ids, ids.hostSlice(i32).?);
    // F32 output weights: sigmoid/softmax exp differs by a few FP32 ULPs (≤ 4u relative, u=2^-24)
    // and the products by 1u each; weights are non-negative and scale multiplicatively, so the
    // derived bound is 8u relative with no additive floor.
    const route_rel: f32 = @floatCast(8.0 * FP32_U);
    for (ref_w, w_f32.hostSlice(f32).?) |e, g| try expectF32Near(e, g, 0, route_rel);
    // Row 1 tie: experts 5 and 37 are the strict top two and 5 ranks first (lowest-index tie break).
    try std.testing.expectEqual(@as(i32, 5), ids.hostSlice(i32).?[K]);
    try std.testing.expectEqual(@as(i32, 37), ids.hostSlice(i32).?[K + 1]);

    var ref_ids_bf: [M * K]i32 = undefined;
    var ref_wb: [M * K]u16 = undefined;
    try ref.moeRouteTopKBf16Weights(logits_s, bias_s, &ref_ids_bf, &ref_wb, M, E, .{ .top_k = @intCast(K), .renorm = true });
    try std.testing.expectEqualSlices(i32, &ref_ids_bf, ids_bf.hostSlice(i32).?);
    // BF16 weights: softmax exp differs by FP32 ULPs (relative, weights ≥ 0) -> at most 1 BF16
    // ULP after rounding; additive floor 0.
    for (ref_wb, w_bf.hostSlice(u16).?) |e, g| try expectBf16Near(e, g, 0, BF16_1ULP_REL);
}

test "gpu: L1.3 ropePagedKvAppend and pagedGqaAttention parity vs llm_ref" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(8 * 1024 * 1024);
    defer arena.deinit();

    // D=72 is not a multiple of 32 (tail path) and rope_dims=32 is partial and even.
    const M: usize = 4;
    const HQ: usize = 2;
    const HKV: usize = 1;
    const D: usize = 72;
    const page_size: usize = 4;
    const num_pages: usize = 6;
    const total_slots: usize = num_pages * page_size;
    const rope_dims: u32 = 32;
    var rng: u64 = 0xabcd_0011_2233_4455;
    const qkv = try arena.allocTensor(&.{ @as(i32, @intCast(M)), @as(i32, @intCast((HQ + 2 * HKV) * D)) }, .bfloat16);
    for (qkv.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
    const qnw = try arena.allocTensor(&.{D}, .bfloat16);
    const knw = try arena.allocTensor(&.{D}, .bfloat16);
    for (qnw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));
    for (knw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));
    const pos = try arena.allocTensor(&.{@intCast(M)}, .int32);
    @memcpy(pos.hostSlice(i32).?, &[_]i32{ 0, 3, 7, 11 });
    const slots = try arena.allocTensor(&.{@intCast(M)}, .int32);
    @memcpy(slots.hostSlice(i32).?, &[_]i32{ 2, 5, -1, @intCast(total_slots + 5) });
    const q_out = try arena.allocTensor(&.{ @intCast(M), @intCast(HQ), @intCast(D) }, .bfloat16);
    const k_cache = try arena.allocTensor(&.{ @intCast(total_slots), @intCast(HKV), @intCast(D) }, .bfloat16);
    const v_cache = try arena.allocTensor(k_cache.shapeSlice(), .bfloat16);
    const sentinel: u16 = qs.f32ToBf16(9.5);
    @memset(k_cache.hostSlice(u16).?, sentinel);
    @memset(v_cache.hostSlice(u16).?, sentinel);
    const k_orig = try std.testing.allocator.dupe(u16, k_cache.hostSlice(u16).?);
    defer std.testing.allocator.free(k_orig);
    const v_orig = try std.testing.allocator.dupe(u16, v_cache.hostSlice(u16).?);
    defer std.testing.allocator.free(v_orig);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ext.llm.ropePagedKvAppend(ctx.dev, &ctx.pipelines, &enc, qkv, qnw, knw, pos, slots, q_out, k_cache, v_cache, .{
        .hq = @intCast(HQ),
        .hkv = @intCast(HKV),
        .head_dim = @intCast(D),
        .rope_dims = rope_dims,
        .traditional = true,
        .eps = 1e-5,
    });
    enc.end();
    _ = try cb.commitAndWait();

    const k_ref = try std.testing.allocator.dupe(u16, k_orig);
    defer std.testing.allocator.free(k_ref);
    const v_ref = try std.testing.allocator.dupe(u16, v_orig);
    defer std.testing.allocator.free(v_ref);
    const q_ref = try std.testing.allocator.alloc(u16, M * HQ * D);
    defer std.testing.allocator.free(q_ref);
    try ref.ropePagedKvAppend(qkv.hostSlice(u16).?, qnw.hostSlice(u16).?, knw.hostSlice(u16).?, pos.hostSlice(i32).?, slots.hostSlice(i32).?, q_ref, k_ref, v_ref, M, total_slots, .{
        .hq = @intCast(HQ),
        .hkv = @intCast(HKV),
        .head_dim = @intCast(D),
        .rope_dims = rope_dims,
        .traditional = true,
        .eps = 1e-5,
    });
    // Each rotated output mixes x0·cos - x1·sin (or x0·sin + x1·cos) where the angle uses
    // exp(-log(theta)·2i/rope_dims) and metal::cos/sin. The absolute error is bounded per element
    // by ropeOutputFloor (trig ≤ 4u·(1+|angle|), exp/RSQRT ≤ 2u relative); the BF16 output
    // rounding is the 2 ULP relative bound. Pass-through dims carry only the norm's relative error.
    {
        const log_theta: f64 = @log(@as(f64, 10000.0));
        const q_src_all = qkv.hostSlice(u16).?;
        const q_weights = qnw.hostSlice(u16).?;
        for (0..M) |mi| {
            const row = q_src_all[mi * (HQ + 2 * HKV) * D ..][0..(HQ + 2 * HKV) * D];
            const pos_f: f64 = @floatFromInt(pos.hostSlice(i32).?[mi]);
            for (0..HQ) |hi| {
                const src = row[hi * D ..][0..D];
                for (0..D) |dd| {
                    const floor = ropeDimsFloor(src, q_weights, dd, rope_dims, true, pos_f, log_theta);
                    try expectBf16Near(q_ref[(mi * HQ + hi) * D + dd], q_out.hostSlice(u16).?[(mi * HQ + hi) * D + dd], floor, BF16_2ULP_REL);
                }
            }
        }
    }
    // Unwritten slots stay untouched (negative slot and out-of-range slot are skipped).
    try std.testing.expectEqual(sentinel, k_cache.hostSlice(u16).?[0]);
    try std.testing.expectEqual(sentinel, k_cache.hostSlice(u16).?[(total_slots - 1) * HKV * D]);
    // K cache written at nonzero positions (5, 7, 11) carries the rotated values.
    {
        const log_theta: f64 = @log(@as(f64, 10000.0));
        const q_src_all = qkv.hostSlice(u16).?;
        const k_weights = knw.hostSlice(u16).?;
        for (0..M) |mi| {
            const slot = slots.hostSlice(i32).?[mi];
            if (slot < 0 or slot >= total_slots) continue;
            const src = q_src_all[mi * (HQ + 2 * HKV) * D + HQ * D ..][0..D];
            const pos_f: f64 = @floatFromInt(pos.hostSlice(i32).?[mi]);
            for (0..D) |dd| {
                const floor = ropeDimsFloor(src, k_weights, dd, rope_dims, true, pos_f, log_theta);
                try expectBf16Near(k_ref[(@as(usize, @intCast(slot)) * HKV) * D + dd], k_cache.hostSlice(u16).?[(@as(usize, @intCast(slot)) * HKV) * D + dd], floor, BF16_2ULP_REL);
            }
        }
    }
    try std.testing.expectEqualSlices(u16, v_ref, v_cache.hostSlice(u16).?);
    // Slot 5 was written at pos=7 (nonzero); its rotary dims differ from the unrotated source row.
    const k_slot5 = k_cache.hostSlice(u16).?[5 * D ..][0..D];
    const src_k_row2: []const u16 = qkv.hostSlice(u16).?[2 * (HQ + 2 * HKV) * D + HQ * D ..][0..D];
    var rotated_any = false;
    for (0..rope_dims) |dd| {
        if (k_slot5[dd] != src_k_row2[dd]) rotated_any = true;
    }
    try std.testing.expect(rotated_any);

    // Paged GQA attention: B=2, SQ=2, HQ=2, HKV=1, D=72 (tail), multi-page tables, causal,
    // window, and softcap. Random per-dim q/K/V in every case so per-dim indexing and the D=72
    // tail are exercised; K is amplified (range +/-6, q +/-1.5) so scale*dot reaches ~±5 and
    // softcap 1.0 visibly saturates the scores. The capped and uncapped runs use the same inputs
    // and the test asserts their outputs differ.
    const B: usize = 2;
    const SQ: usize = 2;
    const max_pages: usize = 3;
    const q = try arena.allocTensor(&.{ @intCast(B), @intCast(SQ), @intCast(HQ), @intCast(D) }, .bfloat16);
    for (q.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
    const kc = try arena.allocTensor(&.{ @intCast(num_pages), @intCast(page_size), @intCast(HKV), @intCast(D) }, .bfloat16);
    const vc = try arena.allocTensor(kc.shapeSlice(), .bfloat16);
    for (kc.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -6.0, 6.0));
    for (vc.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    const bt = try arena.allocTensor(&.{ @intCast(B), @intCast(max_pages) }, .int32);
    @memcpy(bt.hostSlice(i32).?, &[_]i32{ 0, 1, 2, 3, 4, 5 });
    const sl = try arena.allocTensor(&.{@intCast(B)}, .int32);
    @memcpy(sl.hostSlice(i32).?, &[_]i32{ 6, 5 });
    const out = try arena.allocTensor(q.shapeSlice(), .bfloat16);
    const out_uncapped = try arena.allocTensor(q.shapeSlice(), .bfloat16);
    const out_exact = try arena.allocTensor(q.shapeSlice(), .bfloat16);

    const configs = [3]qs.ext.llm.PagedAttnConfig{
        .{ .page_size = @intCast(page_size), .scale = 1.0 / 8.0, .is_causal = true, .window_size = 3, .softcap = 1.0 },
        .{ .page_size = @intCast(page_size), .scale = 1.0 / 8.0, .is_causal = true, .window_size = 3, .softcap = 0.0 },
        .{ .page_size = @intCast(page_size), .scale = 1.0 / 8.0, .is_causal = false },
    };
    const outs = [3]qs.Tensor{ out, out_uncapped, out_exact };
    for (configs, outs) |cfg, gpu_out| {
        var cb_i = try ctx.beginCommandBuffer(true);
        var enc_i = try cb_i.beginCompute();
        try qs.ext.llm.pagedGqaAttention(ctx.dev, &ctx.pipelines, &enc_i, q, kc, vc, bt, sl, gpu_out, cfg);
        enc_i.end();
        _ = try cb_i.commitAndWait();
        const ref_out = try std.testing.allocator.alloc(u16, B * SQ * HQ * D);
        defer std.testing.allocator.free(ref_out);
        try ref.pagedGqaAttention(q.hostSlice(u16).?, kc.hostSlice(u16).?, vc.hostSlice(u16).?, bt.hostSlice(i32).?, sl.hostSlice(i32).?, ref_out, B, SQ, HQ, HKV, D, num_pages, max_pages, .{
            .page_size = cfg.page_size,
            .scale = cfg.scale,
            .is_causal = cfg.is_causal,
            .window_size = cfg.window_size,
            .softcap = cfg.softcap,
        });
        // Per-element floor from attentionWeightsFloor: dot reassociation 2γ_D·scale·Σ|q·k|,
        // softcap clamp/tanh error ≤ 64u·softcap, dot·scale·log2e rounding ≤ 4u·|score|,
        // exp2/exp difference ≤ 16u relative weight error, online rescaling ≤ 2γ_nk. BF16
        // output rounding is the 1 ULP relative bound.
        const qs_s = q.hostSlice(u16).?;
        const vs_s = vc.hostSlice(u16).?;
        const ks_s = kc.hostSlice(u16).?;
        for (0..B) |bi| {
            const seq_len: usize = @intCast(sl.hostSlice(i32).?[bi]);
            const bt_row = bt.hostSlice(i32).?[bi * max_pages ..][0..max_pages];
            for (0..SQ) |si| {
                const q_pos: usize = if (seq_len >= SQ) seq_len - SQ + si else si;
                const max_k: usize = if (cfg.is_causal) @min(seq_len, q_pos + 1) else seq_len;
                const min_k: usize = if (cfg.window_size > 0 and max_k > cfg.window_size) max_k - cfg.window_size else 0;
                for (0..HQ) |hi| {
                    const hkv = hi / (HQ / HKV);
                    const q_off = ((bi * SQ + si) * HQ + hi) * D;
                    var dot_sum_max: f64 = 0;
                    var sum_abs_v: [D]f64 = @splat(0);
                    var max_abs_v: [D]f64 = @splat(0);
                    var nk: usize = 0;
                    for (min_k..max_k) |ki| {
                        const page_idx = ki / page_size;
                        if (page_idx >= max_pages) break;
                        const phys = bt_row[page_idx];
                        if (phys < 0 or @as(usize, @intCast(phys)) >= num_pages) continue;
                        const slot_kv = @as(usize, @intCast(phys)) * page_size + (ki - page_idx * page_size);
                        const kv_off = (slot_kv * HKV + hkv) * D;
                        var dot_abs: f64 = 0;
                        for (0..D) |dd| {
                            dot_abs += @abs(@as(f64, qs.bf16ToF32(qs_s[q_off + dd])) * qs.bf16ToF32(ks_s[kv_off + dd]));
                            const av = @abs(@as(f64, qs.bf16ToF32(vs_s[kv_off + dd])));
                            sum_abs_v[dd] += av;
                            if (av > max_abs_v[dd]) max_abs_v[dd] = av;
                        }
                        if (dot_abs > dot_sum_max) dot_sum_max = dot_abs;
                        nk += 1;
                    }
                    for (0..D) |dd| {
                        const floor = attentionWeightsFloor(nk, D, cfg.scale, dot_sum_max, sum_abs_v[dd], cfg.softcap, max_abs_v[dd], false);
                        try expectBf16Near(ref_out[q_off + dd], gpu_out.hostSlice(u16).?[q_off + dd], floor, BF16_1ULP_REL);
                    }
                }
            }
        }
    }
    // The capped and uncapped outputs must differ (the softcap actually changes scores). Both runs
    // use the same causal window and inputs, so only softcap differs.
    try std.testing.expect(!std.mem.eql(u16, out.hostSlice(u16).?, out_uncapped.hostSlice(u16).?));
}

test "gpu: L1.3 gdnStep multi-step parity vs llm_ref" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();
    const B: usize = 1;
    const H: usize = 2;
    var rng: u64 = 0x5555_6666_7777_8888;
    // DK=32 and DK=33 (odd tail) exercise both full lanes and the tail loop in the kernel.
    for ([_]usize{ 32, 33 }) |DK| {
        const DV: usize = 32;
        const dk_i: i32 = @intCast(DK);
        const dv_i: i32 = @intCast(DV);
        const h_i: i32 = @intCast(H);
        const q = try arena.allocTensor(&.{ @intCast(B), h_i, dk_i }, .bfloat16);
        const k = try arena.allocTensor(&.{ @intCast(B), h_i, dk_i }, .bfloat16);
        const v = try arena.allocTensor(&.{ @intCast(B), h_i, dv_i }, .bfloat16);
        const decay = try arena.allocTensor(&.{ @intCast(B), h_i }, .float32);
        const beta = try arena.allocTensor(&.{ @intCast(B), h_i }, .float32);
        const state = try arena.allocTensor(&.{ @intCast(B), h_i, dv_i, dk_i }, .float32);
        const out = try arena.allocTensor(&.{ @intCast(B), h_i, dv_i }, .bfloat16);
        @memset(state.hostSlice(f32).?, 0.0);
        const ref_state = try std.testing.allocator.alloc(f32, H * DV * DK);
        defer std.testing.allocator.free(ref_state);
        @memset(ref_state, 0.0);

        for (0..3) |_| {
            for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
            for (k.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
            for (v.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
            for (decay.hostSlice(f32).?) |*x| x.* = randUniform(&rng, 0.3, 0.95);
            for (beta.hostSlice(f32).?) |*x| x.* = randUniform(&rng, 0.1, 0.9);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ext.llm.gdnStep(ctx.dev, &ctx.pipelines, &enc, q, k, v, decay, beta, state, out);
            enc.end();
            _ = try cb.commitAndWait();

            const ref_out = try std.testing.allocator.alloc(u16, H * DV);
            defer std.testing.allocator.free(ref_out);
            // Snapshot the pre-step state and arguments to derive each output's error floor.
            const pre_state = try std.testing.allocator.dupe(f32, ref_state);
            defer std.testing.allocator.free(pre_state);
            const q_s = q.hostSlice(u16).?;
            const k_s = k.hostSlice(u16).?;
            const v_s = v.hostSlice(u16).?;
            const decay_s = decay.hostSlice(f32).?;
            const beta_s = beta.hostSlice(f32).?;
            try ref.gdnStep(q_s, k_s, v_s, decay_s, beta_s, ref_state, ref_out, B, H, DK, DV);
            // The kernel and the oracle compute the same operations; the only reassociation is
            // the simd_sum tree over DK lanes. pred and out carry at most γ_DK·Σ|terms| each;
            // the delta and state updates propagate pred's error with factor |beta|·|k|·|q|.
            const gamma_dk: f64 = @as(f64, fp32Gamma(DK));
            for (0..B * H) |bh| {
                const g_val: f64 = decay_s[bh];
                const b_val: f64 = beta_s[bh];
                for (0..DV) |dvi| {
                    const s_row = pre_state[(bh * DV + dvi) * DK ..][0..DK];
                    const v_val: f64 = qs.bf16ToF32(v_s[bh * DV + dvi]);
                    var sum_pred: f64 = 0;
                    var sum_out: f64 = 0;
                    var sum_s_new: f64 = 0;
                    var sum_q_k: f64 = 0;
                    for (0..DK) |i| {
                        const sd = s_row[i] * g_val;
                        sum_pred += @abs(sd * @as(f64, qs.bf16ToF32(k_s[bh * DK + i])));
                    }
                    const delta_abs: f64 = @abs(b_val) * (@abs(v_val) + sum_pred * (1.0 + gamma_dk));
                    for (0..DK) |i| {
                        const kv = @as(f64, qs.bf16ToF32(k_s[bh * DK + i]));
                        const qv = @abs(@as(f64, qs.bf16ToF32(q_s[bh * DK + i])));
                        const sd = s_row[i] * g_val;
                        const s_new_abs = @abs(sd) + @abs(kv) * delta_abs;
                        sum_out += s_new_abs * qv;
                        sum_s_new += @abs(kv) * delta_abs * qv;
                        sum_q_k += @abs(kv) * qv;
                    }
                    const floor: f32 = @floatCast((1.0 + gamma_dk) * gamma_dk * (sum_pred * @abs(b_val) * sum_q_k + sum_out) + gamma_dk * sum_s_new + 4.0 * FP32_U * sum_out);
                    try expectBf16Near(ref_out[bh * DV + dvi], out.hostSlice(u16).?[bh * DV + dvi], floor, BF16_1ULP_REL);
                }
            }
            // F32 state: simd_sum reassociation error is at most γ_DK·Σ|terms| for pred and out;
            // the state element's own update is two FMAs (relative error ≤ 4u).
            for (0..B * H * DV * DK) |idx| {
                const bh = idx / (DV * DK);
                const rem = idx % (DV * DK);
                const dvi = rem / DK;
                const dk_lane = rem % DK;
                const s_row = pre_state[(bh * DV + dvi) * DK ..][0..DK];
                const g_val: f64 = decay_s[bh];
                const b_val: f64 = beta_s[bh];
                const v_val: f64 = qs.bf16ToF32(v_s[bh * DV + dvi]);
                const sd = s_row[dk_lane] * g_val;
                var sum_pred: f64 = 0;
                for (0..DK) |i| sum_pred += @abs(s_row[i] * g_val * @as(f64, qs.bf16ToF32(k_s[bh * DK + i])));
                const delta_abs = @abs(b_val) * (@abs(v_val) + sum_pred * (1.0 + gamma_dk));
                const kv = @abs(@as(f64, qs.bf16ToF32(k_s[bh * DK + dk_lane])));
                const e_ref = ref_state[idx];
                const tol: f32 = @floatCast(@abs(b_val) * kv * gamma_dk * sum_pred + 4.0 * FP32_U * (@abs(sd) + delta_abs * kv));
                try std.testing.expectApproxEqAbs(e_ref, state.hostSlice(f32).?[idx], tol);
            }
        }
    }
}

test "gpu: L1.3 qs.llm.Step.linear Q4-G64, weight handle rebind and failed-step recovery" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var data = try ctx.createArena(4 * 1024 * 1024);
    defer data.deinit();
    var scratch = try ctx.createArena(1024 * 1024);
    defer scratch.deinit();

    const M: usize = 2;
    var rng: u64 = 0x9999_aaaa_bbbb_cccc;
    // K=64 (one group) and K=192 (three groups).
    for ([_]usize{ 64, 192 }) |K| {
        const N: usize = 8;
        const x = try data.allocTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
        for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        const codes_a = try data.allocTensor(&.{ @intCast(N), @intCast(K / 8) }, .uint32);
        const scales_a = try data.allocTensor(&.{ @intCast(N), @intCast(K / 64) }, .bfloat16);
        const biases_a = try data.allocTensor(&.{ @intCast(N), @intCast(K / 64) }, .bfloat16);
        const codes_b = try data.allocTensor(codes_a.shapeSlice(), .uint32);
        const scales_b = try data.allocTensor(scales_a.shapeSlice(), .bfloat16);
        const biases_b = try data.allocTensor(biases_a.shapeSlice(), .bfloat16);
        for ([_]qs.Tensor{ codes_a, codes_b }) |t| {
            for (t.hostSlice(u32).?) |*word| {
                var wv: u32 = 0;
                for (0..8) |ni| wv |= (@as(u32, lcgNext(&rng) % 16)) << @intCast(ni * 4);
                word.* = wv;
            }
        }
        for ([_]qs.Tensor{ scales_a, scales_b }) |t| for (t.hostSlice(u16).?) |*v| {
            v.* = qs.f32ToBf16(randUniform(&rng, 0.05, 0.3));
        };
        for ([_]qs.Tensor{ biases_a, biases_b }) |t| for (t.hostSlice(u16).?) |*v| {
            v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        };
        const wa: qs.llm.Weight = .{ .format = .q4_g64_affine, .weight = codes_a, .scales = scales_a, .biases = biases_a };
        const wb: qs.llm.Weight = .{ .format = .q4_g64_affine, .weight = codes_b, .scales = scales_b, .biases = biases_b };

        const ref_a = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_a);
        const ref_b = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_b);
        try ref.linearQ4G64(x.hostSlice(u16).?, codes_a.hostSlice(u32).?, scales_a.hostSlice(u16).?, biases_a.hostSlice(u16).?, ref_a, M, N, K);
        try ref.linearQ4G64(x.hostSlice(u16).?, codes_b.hostSlice(u32).?, scales_b.hostSlice(u16).?, biases_b.hostSlice(u16).?, ref_b, M, N, K);
        try std.testing.expect(!std.mem.eql(u16, ref_a, ref_b));

        // Step 1 uses weight handle A.
        var step = try qs.llm.Step.begin(&ctx, &scratch);
        const y_a = try step.linear(x, wa);
        try step.submit();
        _ = try step.wait();
        // Q4-G64 dequant is exact in FP32 and the GEMV kernel splits K across 8 lanes, reducing
        // with a butterfly sum while the reference sums serially. The reassociation error is at
        // most γ_8·Σ|x·w| per output; BF16 output rounding is the 2 ULP relative bound.
        const g8: f64 = @as(f64, fp32Gamma(8));
        for (0..M) |mi| {
            for (0..N) |ni| {
                var sum_abs: f64 = 0;
                const x_row = x.hostSlice(u16).?[mi * K ..][0..K];
                const c_row = codes_a.hostSlice(u32).?[ni * (K / 8) ..][0 .. K / 8];
                const s_row = scales_a.hostSlice(u16).?[ni * (K / 64) ..][0 .. K / 64];
                const b_row = biases_a.hostSlice(u16).?[ni * (K / 64) ..][0 .. K / 64];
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
        var step2 = try qs.llm.Step.begin(&ctx, &scratch);
        const y_b = try step2.linear(x, wb);
        try step2.submit();
        _ = try step2.wait();
        for (0..M) |mi| {
            for (0..N) |ni| {
                var sum_abs: f64 = 0;
                const x_row = x.hostSlice(u16).?[mi * K ..][0..K];
                const c_row = codes_b.hostSlice(u32).?[ni * (K / 8) ..][0 .. K / 8];
                const s_row = scales_b.hostSlice(u16).?[ni * (K / 64) ..][0 .. K / 64];
                const b_row = biases_b.hostSlice(u16).?[ni * (K / 64) ..][0 .. K / 64];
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
        var bad = try qs.llm.Step.begin(&ctx, &scratch);
        const mark_before = scratch.mark();
        _ = try bad.linear(x, wa);
        try bad.submit();
        try std.testing.expectError(error.CommandBufferCommitFailed, bad.submit());
        try std.testing.expectError(error.EncoderBeginFailed, bad.linear(x, wa));
        _ = try bad.wait();
        bad.deinit();
        try std.testing.expectEqual(mark_before.offset, scratch.mark().offset);

        var step3 = try qs.llm.Step.begin(&ctx, &scratch);
        const y_a2 = try step3.linear(x, wa);
        try step3.submit();
        _ = try step3.wait();
        for (0..M) |mi| {
            for (0..N) |ni| {
                var sum_abs: f64 = 0;
                const x_row = x.hostSlice(u16).?[mi * K ..][0..K];
                const c_row = codes_a.hostSlice(u32).?[ni * (K / 8) ..][0 .. K / 8];
                const s_row = scales_a.hostSlice(u16).?[ni * (K / 64) ..][0 .. K / 64];
                const b_row = biases_a.hostSlice(u16).?[ni * (K / 64) ..][0 .. K / 64];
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
    }
}

test "gpu: L1.4 ext.llm fusedSwiglu and fusedGateUp parity vs llm_ref" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();
    var rng: u64 = 0x1a2b_3c4d_5e6f_7081;
    // I=64 (full vector) and I=65 (tail); include g < -80 (silu -> 0) and large positive g.
    for ([_]usize{ 64, 65 }) |I| {
        const M: usize = 3;
        const gu = try arena.allocTensor(&.{ @intCast(M), @intCast(2 * I) }, .bfloat16);
        const act = try arena.allocTensor(&.{ @intCast(M), @intCast(I) }, .bfloat16);
        for (gu.hostSlice(u16).?, 0..) |*v, i| {
            const val: f32 = if (i % 13 == 0) -120.0 else if (i % 17 == 0) 80.0 else randUniform(&rng, -4.0, 4.0);
            v.* = qs.f32ToBf16(val);
        }
        const gu_copy = try std.testing.allocator.dupe(u16, gu.hostSlice(u16).?);
        defer std.testing.allocator.free(gu_copy);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.fusedSwiglu(ctx.dev, &ctx.pipelines, &enc, gu, act);
        enc.end();
        _ = try cb.commitAndWait();
        const ref_act = try std.testing.allocator.alloc(u16, M * I);
        defer std.testing.allocator.free(ref_act);
        try ref.gated(gu_copy, ref_act, M, I, .silu);
        // SwiGLU is elementwise: out = (g < -80 ? 0 : g·sigmoid(g))·u. The kernel's exp differs
        // from the oracle's by ≤ 4u relative; sigmoid' ≤ 0.25, so the absolute sigmoid error is
        // ≤ u, and the output changes by at most |g·u|·(4u + 1u) = 5u·|g·u|. The output BF16
        // rounding is the 1 ULP relative bound.
        for (0..M) |m| {
            for (0..I) |c| {
                const gv: f64 = qs.bf16ToF32(gu_copy[m * 2 * I + c]);
                const uv: f64 = qs.bf16ToF32(gu_copy[m * 2 * I + I + c]);
                const floor: f32 = @floatCast(5.0 * FP32_U * @abs(gv * uv));
                try expectBf16Near(ref_act[m * I + c], act.hostSlice(u16).?[m * I + c], floor, BF16_1ULP_REL);
            }
        }
    }
}

test "gpu: L1.4 ext.llm greedyArgmax parity vs llm_ref (bf16 and f32, tie-break)" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();
    var rng: u64 = 0x2233_4455_6677_8899;
    const B: usize = 3;
    const V: usize = 37; // odd tail
    const logits_bf = try arena.allocTensor(&.{ B, V }, .bfloat16);
    for (logits_bf.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -5.0, 5.0));
    // Row 1: exact tie at 4 and 31 -> lowest index 4 wins.
    for (0..V) |vi| logits_bf.hostSlice(u16).?[V + vi] = qs.f32ToBf16(-2.0);
    logits_bf.hostSlice(u16).?[V + 4] = qs.f32ToBf16(3.0);
    logits_bf.hostSlice(u16).?[V + 31] = qs.f32ToBf16(3.0);
    const logits_f32 = try arena.allocTensor(&.{ B, V }, .float32);
    for (logits_f32.hostSlice(f32).?) |*v| v.* = randUniform(&rng, -5.0, 5.0);
    // Row 1: exact f32 tie at 4 and 31 -> lowest index 4 wins (same tie-break contract as BF16).
    for (0..V) |vi| logits_f32.hostSlice(f32).?[V + vi] = -2.0;
    logits_f32.hostSlice(f32).?[V + 4] = 3.0;
    logits_f32.hostSlice(f32).?[V + 31] = 3.0;
    const ids = try arena.allocTensor(&.{B}, .int32);
    const vals = try arena.allocTensor(&.{B}, .float32);
    const ids_f32 = try arena.allocTensor(&.{B}, .int32);
    const vals_f32 = try arena.allocTensor(&.{B}, .float32);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ext.llm.greedyArgmax(ctx.dev, &ctx.pipelines, &enc, logits_bf, ids, vals);
    try qs.ext.llm.greedyArgmax(ctx.dev, &ctx.pipelines, &enc, logits_f32, ids_f32, vals_f32);
    enc.end();
    _ = try cb.commitAndWait();

    var ref_ids: [B]i32 = undefined;
    var ref_vals: [B]f32 = undefined;
    try ref.greedyArgmax(u16, logits_bf.hostSlice(u16).?, &ref_ids, &ref_vals, B, V);
    try std.testing.expectEqualSlices(i32, &ref_ids, ids.hostSlice(i32).?);
    for (ref_vals, vals.hostSlice(f32).?) |e, g| try std.testing.expectEqual(e, g);
    try std.testing.expectEqual(@as(i32, 4), ids.hostSlice(i32).?[1]);

    var ref_ids_f: [B]i32 = undefined;
    var ref_vals_f: [B]f32 = undefined;
    try ref.greedyArgmax(f32, logits_f32.hostSlice(f32).?, &ref_ids_f, &ref_vals_f, B, V);
    try std.testing.expectEqualSlices(i32, &ref_ids_f, ids_f32.hostSlice(i32).?);
    for (ref_vals_f, vals_f32.hostSlice(f32).?) |e, g| try std.testing.expectEqual(e, g);
    try std.testing.expectEqual(@as(i32, 4), ids_f32.hostSlice(i32).?[1]);
}

test "gpu: L1.4 ext.llm quantLinear parity vs llm_ref (bf16_nt, bf16_nn, q4_g64)" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(8 * 1024 * 1024);
    defer arena.deinit();
    var rng: u64 = 0x3344_5566_7788_99aa;
    const M: usize = 2;
    const N: usize = 8;
    var K: usize = 64;
    for ([_]usize{ 64, 192 }) |k_case| {
        K = k_case;
        const x = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
        for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        const w_nt = try arena.allocTensor(&.{ @intCast(N), @intCast(K) }, .bfloat16);
        for (w_nt.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        const w_nn = try arena.allocTensor(&.{ @intCast(K), @intCast(N) }, .bfloat16);
        for (w_nn.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        const codes = try arena.allocTensor(&.{ @intCast(N), @intCast(K / 8) }, .uint32);
        const scales = try arena.allocTensor(&.{ @intCast(N), @intCast(K / 64) }, .bfloat16);
        const biases = try arena.allocTensor(&.{ @intCast(N), @intCast(K / 64) }, .bfloat16);
        for (codes.hostSlice(u32).?) |*word| {
            var wv: u32 = 0;
            for (0..8) |ni| wv |= (@as(u32, lcgNext(&rng) % 16)) << @intCast(ni * 4);
            word.* = wv;
        }
        for (scales.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.05, 0.3));
        for (biases.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));

        const y_nt = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const y_nn = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const y_q4 = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.quantLinear(ctx.dev, &ctx.pipelines, &enc, x, .{ .format = .bf16_nt, .weight = w_nt }, y_nt);
        try qs.ext.llm.quantLinear(ctx.dev, &ctx.pipelines, &enc, x, .{ .format = .bf16_nn, .weight = w_nn }, y_nn);
        try qs.ext.llm.quantLinear(ctx.dev, &ctx.pipelines, &enc, x, .{ .format = .q4_g64_affine, .weight = codes, .scales = scales, .biases = biases }, y_q4);
        enc.end();
        _ = try cb.commitAndWait();

        const ref_nt = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_nt);
        const ref_nn = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_nn);
        const ref_q4 = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_q4);
        try ref.linearBf16Nt(x.hostSlice(u16).?, w_nt.hostSlice(u16).?, ref_nt, M, N, K);
        try ref.linearBf16Nn(x.hostSlice(u16).?, w_nn.hostSlice(u16).?, ref_nn, M, N, K);
        try ref.linearQ4G64(x.hostSlice(u16).?, codes.hostSlice(u32).?, scales.hostSlice(u16).?, biases.hostSlice(u16).?, ref_q4, M, N, K);
        // Linear kernels split K across lanes and reduce in a tree. The reassociation error is at
        // most γ_nterms·Σ|x·w| per output (nterms ≤ K); BF16 output rounding is the 2 ULP bound.
        const gK: f64 = @as(f64, fp32Gamma(K));
        const xs = x.hostSlice(u16).?;
        for (0..M) |mi| {
            for (0..N) |ni| {
                var sum_nt: f64 = 0;
                var sum_nn: f64 = 0;
                var sum_q4: f64 = 0;
                for (0..K) |kk| {
                    const xv: f64 = qs.bf16ToF32(xs[mi * K + kk]);
                    sum_nt += @abs(xv * @as(f64, qs.bf16ToF32(w_nt.hostSlice(u16).?[ni * K + kk])));
                    sum_nn += @abs(xv * @as(f64, qs.bf16ToF32(w_nn.hostSlice(u16).?[kk * N + ni])));
                    const word = codes.hostSlice(u32).?[ni * (K / 8) + kk / 8];
                    const qv: f64 = @floatFromInt((word >> @intCast((kk % 8) * 4)) & 0xF);
                    const wv = qv * @as(f64, qs.bf16ToF32(scales.hostSlice(u16).?[ni * (K / 64) + kk / 64])) + @as(f64, qs.bf16ToF32(biases.hostSlice(u16).?[ni * (K / 64) + kk / 64]));
                    sum_q4 += @abs(xv * wv);
                }
                const idx = mi * N + ni;
                try expectBf16Near(ref_nt[idx], y_nt.hostSlice(u16).?[idx], @floatCast(gK * sum_nt), BF16_2ULP_REL);
                try expectBf16Near(ref_nn[idx], y_nn.hostSlice(u16).?[idx], @floatCast(gK * sum_nn), BF16_2ULP_REL);
                try expectBf16Near(ref_q4[idx], y_q4.hostSlice(u16).?[idx], @floatCast(gK * sum_q4), BF16_2ULP_REL);
            }
        }
    }
}

test "gpu: L1.4 qs.llm.Step.rmsNorm, gated, add, gather, cast parity vs llm_ref" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var data = try ctx.createArena(8 * 1024 * 1024);
    defer data.deinit();
    var scratch = try ctx.createArena(4 * 1024 * 1024);
    defer scratch.deinit();
    var rng: u64 = 0x4455_6677_8899_aabb;

    // rmsNorm: H=256 (vector) and H=257 (tail), weighted and unweighted, bf16 and f32.
    for ([_]usize{ 256, 257 }) |H| {
        const M: usize = 2;
        const x = try data.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        const w = try data.allocTensor(&.{@intCast(H)}, .bfloat16);
        for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
        for (w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));
        var step = try qs.llm.Step.begin(&ctx, &scratch);
        const y_w = try step.rmsNorm(x, w, 1e-5);
        const y_u = try step.rmsNorm(x, null, 1e-5);
        try step.submit();
        _ = try step.wait();
        const ref_w = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_w);
        const ref_u = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_u);
        try ref.rmsNorm(u16, x.hostSlice(u16).?, w.hostSlice(u16).?, ref_w, M, H, 1e-5);
        try ref.rmsNorm(u16, x.hostSlice(u16).?, null, ref_u, M, H, 1e-5);
        // sum_sq is reassociated by the kernel's simd_sum tree vs the oracle's serial chain:
        // relative error ≤ γ_H, which scales inv_rms multiplicatively (hence the output) and is
        // far below the 2 BF16 ULP relative bound; additive floor 0.
        for (ref_w, y_w.hostSlice(u16).?) |e, g| try expectBf16Near(e, g, 0, BF16_2ULP_REL);
        for (ref_u, y_u.hostSlice(u16).?) |e, g| try expectBf16Near(e, g, 0, BF16_2ULP_REL);
        // f32 rmsNorm (H=257 tail too). Relative error ≤ γ_H + 2u (rsqrt); H ≤ 257 so γ_H ≤
        // 1.6e-5 and the bound 8u = 4.8e-7 is below that — use 2·γ_H + 4u relative, floor 0.
        const xf = try data.allocTensor(&.{ @intCast(M), @intCast(H) }, .float32);
        for (xf.hostSlice(f32).?) |*v| v.* = randUniform(&rng, -2.0, 2.0);
        var stepf = try qs.llm.Step.begin(&ctx, &scratch);
        const yf = try stepf.rmsNorm(xf, null, 1e-5);
        try stepf.submit();
        _ = try stepf.wait();
        const ref_f = try std.testing.allocator.alloc(f32, M * H);
        defer std.testing.allocator.free(ref_f);
        try ref.rmsNorm(f32, xf.hostSlice(f32).?, null, ref_f, M, H, 1e-5);
        const rms_rel: f32 = @floatCast(2.0 * @as(f64, fp32Gamma(H)) + 4.0 * FP32_U);
        for (ref_f, yf.hostSlice(f32).?) |e, g| try expectF32Near(e, g, 0, rms_rel);
    }

    // gated: silu and gelu, I=64 and I=65 (tail).
    for ([_]usize{ 64, 65 }) |I| {
        const M: usize = 2;
        const pair = try data.allocTensor(&.{ @intCast(M), @intCast(2 * I) }, .bfloat16);
        for (pair.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -4.0, 4.0));
        for ([_]qs.llm.Activation{ .silu, .gelu }) |act| {
            var step = try qs.llm.Step.begin(&ctx, &scratch);
            const y = try step.gated(pair, act);
            try step.submit();
            _ = try step.wait();
            const ref_y = try std.testing.allocator.alloc(u16, M * I);
            defer std.testing.allocator.free(ref_y);
            try ref.gated(pair.hostSlice(u16).?, ref_y, M, I, if (act == .silu) .silu else .geglu);
            // Elementwise activations: silu error ≤ |g·u|·(4u + u) from exp (sigmoid' ≤ 0.25);
            // gelu error ≤ 0.5·|g·u|·8u·(1+|c|) from tanh/poly; BF16 rounding is the 1 ULP bound.
            for (0..M) |m| {
                for (0..I) |c| {
                    const gv: f64 = qs.bf16ToF32(pair.hostSlice(u16).?[m * 2 * I + c]);
                    const uv: f64 = qs.bf16ToF32(pair.hostSlice(u16).?[m * 2 * I + I + c]);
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
    }

    // add: [2, 5] (tail length 5; bf16 add is a single rounding, same as the oracle).
    const ax = try data.allocTensor(&.{ 2, 5 }, .bfloat16);
    const bx = try data.allocTensor(&.{ 2, 5 }, .bfloat16);
    for (ax.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
    for (bx.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
    var step = try qs.llm.Step.begin(&ctx, &scratch);
    const add_y = try step.add(ax, bx);
    try step.submit();
    _ = try step.wait();
    const ref_add = try std.testing.allocator.alloc(u16, 10);
    defer std.testing.allocator.free(ref_add);
    try ref.add(ax.hostSlice(u16).?, bx.hostSlice(u16).?, ref_add);
    try std.testing.expectEqualSlices(u16, ref_add, add_y.hostSlice(u16).?);

    // gather bf16: 2D ids [2, 3], negative and out-of-range wrapping to row 0.
    const table = try data.allocTensor(&.{ 5, 3 }, .bfloat16);
    for (table.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    const ids = try data.allocTensor(&.{ 2, 3 }, .int32);
    @memcpy(ids.hostSlice(i32).?, &[_]i32{ 0, 4, -1, -2, 9, 2 });
    var sg = try qs.llm.Step.begin(&ctx, &scratch);
    const g_y = try sg.gather(table, ids);
    try sg.submit();
    _ = try sg.wait();
    const ref_g = try std.testing.allocator.alloc(u16, 6 * 3);
    defer std.testing.allocator.free(ref_g);
    try ref.gather(u16, table.hostSlice(u16).?, ids.hostSlice(i32).?, ref_g, 5, 3);
    try std.testing.expectEqualSlices(u16, ref_g, g_y.hostSlice(u16).?);

    // gather f32: exercises qs_embed_take_f32 (H=3, tail) with the same id contract.
    const table_f = try data.allocTensor(&.{ 5, 3 }, .float32);
    for (table_f.hostSlice(f32).?) |*v| v.* = randUniform(&rng, -1.0, 1.0);
    var sgf = try qs.llm.Step.begin(&ctx, &scratch);
    const g_yf = try sgf.gather(table_f, ids);
    try sgf.submit();
    _ = try sgf.wait();
    const ref_gf = try std.testing.allocator.alloc(f32, 6 * 3);
    defer std.testing.allocator.free(ref_gf);
    try ref.gather(f32, table_f.hostSlice(f32).?, ids.hostSlice(i32).?, ref_gf, 5, 3);
    try std.testing.expectEqualSlices(f32, ref_gf, g_yf.hostSlice(f32).?);

    // cast: bf16 -> f32 and f32 -> bf16 (1/3 rounding, signed zero, +Inf and -2.5 preserved).
    const cf = try data.allocTensor(&.{4}, .float32);
    @memcpy(cf.hostSlice(f32).?, &[_]f32{ 1.0 / 3.0, -0.0, std.math.inf(f32), -2.5 });
    var sc = try qs.llm.Step.begin(&ctx, &scratch);
    const c_bf = try sc.cast(cf, .bfloat16);
    try sc.submit();
    _ = try sc.wait();
    const ref_bf = try std.testing.allocator.alloc(u16, 4);
    defer std.testing.allocator.free(ref_bf);
    try ref.cast(f32, u16, cf.hostSlice(f32).?, ref_bf);
    try std.testing.expectEqualSlices(u16, ref_bf, c_bf.hostSlice(u16).?);
    var sc2 = try qs.llm.Step.begin(&ctx, &scratch);
    const c_f32 = try sc2.cast(c_bf, .float32);
    try sc2.submit();
    _ = try sc2.wait();
    const ref_f32 = try std.testing.allocator.alloc(f32, 4);
    defer std.testing.allocator.free(ref_f32);
    try ref.cast(u16, f32, c_bf.hostSlice(u16).?, ref_f32);
    try std.testing.expectEqualSlices(f32, ref_f32, c_f32.hostSlice(f32).?);
}

test "gpu: L1.4 qs.llm.Step.linear bf16_nt/bf16_nn parity vs llm_ref" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var data = try ctx.createArena(8 * 1024 * 1024);
    defer data.deinit();
    var scratch = try ctx.createArena(4 * 1024 * 1024);
    defer scratch.deinit();
    var rng: u64 = 0x5566_7788_99aa_bbcc;
    const M: usize = 2;
    const N: usize = 8;
    for ([_]usize{ 64, 72 }) |K| {
        const x = try data.allocTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
        for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        const w_nt = try data.allocTensor(&.{ @intCast(N), @intCast(K) }, .bfloat16);
        for (w_nt.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        const w_nn = try data.allocTensor(&.{ @intCast(K), @intCast(N) }, .bfloat16);
        for (w_nn.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        var s1 = try qs.llm.Step.begin(&ctx, &scratch);
        const y_nt = try s1.linear(x, .{ .format = .bf16_nt, .weight = w_nt });
        try s1.submit();
        _ = try s1.wait();
        var s2 = try qs.llm.Step.begin(&ctx, &scratch);
        const y_nn = try s2.linear(x, .{ .format = .bf16_nn, .weight = w_nn });
        try s2.submit();
        _ = try s2.wait();
        const ref_nt = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_nt);
        const ref_nn = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_nn);
        try ref.linearBf16Nt(x.hostSlice(u16).?, w_nt.hostSlice(u16).?, ref_nt, M, N, K);
        try ref.linearBf16Nn(x.hostSlice(u16).?, w_nn.hostSlice(u16).?, ref_nn, M, N, K);
        // K split across lanes with a tree reduction vs serial FMA: reassociation error ≤
        // γ_K·Σ|x·w|; BF16 output rounding is the 2 ULP relative bound.
        const gK: f64 = @as(f64, fp32Gamma(K));
        const xs = x.hostSlice(u16).?;
        for (0..M) |mi| {
            for (0..N) |ni| {
                var sum_nt: f64 = 0;
                var sum_nn: f64 = 0;
                for (0..K) |kk| {
                    const xv: f64 = qs.bf16ToF32(xs[mi * K + kk]);
                    sum_nt += @abs(xv * @as(f64, qs.bf16ToF32(w_nt.hostSlice(u16).?[ni * K + kk])));
                    sum_nn += @abs(xv * @as(f64, qs.bf16ToF32(w_nn.hostSlice(u16).?[kk * N + ni])));
                }
                const idx = mi * N + ni;
                try expectBf16Near(ref_nt[idx], y_nt.hostSlice(u16).?[idx], @floatCast(gK * sum_nt), BF16_2ULP_REL);
                try expectBf16Near(ref_nn[idx], y_nn.hostSlice(u16).?[idx], @floatCast(gK * sum_nn), BF16_2ULP_REL);
            }
        }
    }
}

test "gpu: L1.4 qs.llm.Step.rope parity vs llm_ref (bf16/f32, neox/traditional, partial dims)" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var data = try ctx.createArena(4 * 1024 * 1024);
    defer data.deinit();
    var scratch = try ctx.createArena(4 * 1024 * 1024);
    defer scratch.deinit();
    var rng: u64 = 0x6677_8899_aabb_ccdd;
    const B: usize = 1;
    const H: usize = 2;
    const S: usize = 3;
    const D: usize = 72; // tail + partial rope dims
    for ([_]bool{ false, true }) |traditional| {
        for ([_]u32{ 64, 32 }) |dims| {
            const x = try data.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(S), @intCast(D) }, .bfloat16);
            for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
            var step = try qs.llm.Step.begin(&ctx, &scratch);
            const y = try step.rope(x, .{ .dims = dims, .offset = 5, .traditional = traditional });
            try step.submit();
            _ = try step.wait();
            const ref_y = try std.testing.allocator.alloc(u16, B * H * S * D);
            defer std.testing.allocator.free(ref_y);
            try ref.rope(u16, x.hostSlice(u16).?, ref_y, B, H, S, D, .{ .dims = dims, .offset = 5, .traditional = traditional });
            // Per-element floor from ropeDimsFloor (exp2/cos/sin fast-math vs oracle exp/cos/sin);
            // pass-through dims have no trig; plus 2 BF16 ULP for output rounding.
            const log_theta: f64 = @log(@as(f64, 10000.0));
            for (0..B * H) |bh| {
                for (0..S) |si| {
                    const src = x.hostSlice(u16).?[(bh * S + si) * D ..][0..D];
                    const pos_f: f64 = 5.0 + @as(f64, @floatFromInt(si));
                    const dst = ref_y[(bh * S + si) * D ..][0..D];
                    for (0..D) |dd| {
                        const floor = ropeDimsFloor(src, null, dd, dims, traditional, pos_f, log_theta);
                        try expectBf16Near(dst[dd], y.hostSlice(u16).?[(bh * S + si) * D + dd], floor, BF16_2ULP_REL);
                    }
                }
            }
        }
    }
    // f32 rope: per-element absolute floor is 8u·(1+|angle|)·(|x0|+|x1|) for rotated dims and 0
    // for pass-through dims (dd >= 32); the relative bound 4u·(1+|angle|) covers F32 rounding of
    // the rotated sum and the cos/sin argument error.
    const xf = try data.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(S), @intCast(D) }, .float32);
    for (xf.hostSlice(f32).?) |*v| v.* = randUniform(&rng, -2.0, 2.0);
    var sf = try qs.llm.Step.begin(&ctx, &scratch);
    const yf = try sf.rope(xf, .{ .dims = 32, .offset = 7, .traditional = false });
    try sf.submit();
    _ = try sf.wait();
    const ref_yf = try std.testing.allocator.alloc(f32, B * H * S * D);
    defer std.testing.allocator.free(ref_yf);
    try ref.rope(f32, xf.hostSlice(f32).?, ref_yf, B, H, S, D, .{ .dims = 32, .offset = 7, .traditional = false });
    {
        const log_theta: f64 = @log(@as(f64, 10000.0));
        for (0..B * H) |bh| {
            for (0..S) |si| {
                const pos_f: f64 = 7.0 + @as(f64, @floatFromInt(si));
                for (0..D) |dd| {
                    // Convert the BF16 helper's formula to the f32 row directly.
                    const row_off = (bh * S + si) * D;
                    const xr = xf.hostSlice(f32).?[row_off + dd];
                    const pair_dd: usize = if (dd >= 32) dd else if (dd < 16) dd else dd - 16;
                    const d0 = pair_dd;
                    const d1 = pair_dd + 16;
                    const ang: f64 = @abs(pos_f) * @exp(-log_theta * @as(f64, @floatFromInt(2 * pair_dd)) / 32.0);
                    const n0: f64 = if (dd >= 32) @as(f64, xr) else @abs(@as(f64, xf.hostSlice(f32).?[row_off + d0])) + @abs(@as(f64, xf.hostSlice(f32).?[row_off + d1]));
                    const floor: f32 = if (dd >= 32) 0 else @floatCast(8.0 * FP32_U * (1.0 + ang) * n0);
                    try expectF32Near(ref_yf[row_off + dd], yf.hostSlice(f32).?[row_off + dd], floor, 4.0 * @as(f32, @floatCast(FP32_U)) * (1.0 + @as(f32, @floatCast(ang))));
                }
            }
        }
    }
}

test "gpu: L1.4 qs.llm.Step.appendKV and attention parity vs llm_ref" {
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

    // `qs.llm.Step` enforces dense tensors via `Step.check` (no op_contract), so inputs use `.packed_no_contract`.
    const ck = try case.inout("ck", .bfloat16, &.{ d.B, d.HKV, d.CAP, d.D }, .{
        .layout = .packed_no_contract,
    });
    const cv = try case.inout("cv", .bfloat16, &.{ d.B, d.HKV, d.CAP, d.D }, .{
        .layout = .packed_no_contract,
    });
    var kv: qs.llm.KV = .{ .key = ck.tensor, .value = cv.tensor };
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
        var step = try qs.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        const next = try step.appendKV(kv, k.tensor, v.tensor);
        try step.submit();
        _ = try step.wait();
        kv = next;
        try ref.appendKV(try k.logical(u16), ref_k, B, HKV, S_new, D, CAP, ref_len);
        try ref.appendKV(try v.logical(u16), ref_v, B, HKV, S_new, D, CAP, ref_len);
        ref_len += S_new;
        try std.testing.expectEqual(@as(u32, @intCast(ref_len)), kv.len);
    }
    // appendKV copies raw BF16 bits: bit-exact + full pad check.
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

    // attention: q [B, HQ, SQ, D], KV prefix of ref_len=8 inside CAP=11; causal and full.
    for ([_]struct { causal: bool, qn: []const u8 }{
        .{ .causal = true, .qn = "q_causal" },
        .{ .causal = false, .qn = "q_full" },
    }) |cfg| {
        const q = try case.input(cfg.qn, .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = .packed_no_contract,
        });
        var step = try qs.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        const y = try step.attention(q.tensor, kv, .{ .scale = 1.0 / 8.0, .causal = cfg.causal });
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
    const fkv: qs.llm.KV = .{ .key = fk.tensor, .value = fv.tensor, .len = @intCast(len_f) };
    var fstep = try qs.llm.Step.begin(&ctx, &scratch);
    defer fstep.deinit();
    const fy = try fstep.attention(fq.tensor, fkv, .{ .scale = 1.0 / 8.0, .causal = true });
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

test "gpu: L1.4 qs.llm.Step.groupedLinear, combine, topK, recurrent parity vs llm_ref" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var data = try ctx.createArena(8 * 1024 * 1024);
    defer data.deinit();
    var scratch = try ctx.createArena(4 * 1024 * 1024);
    defer scratch.deinit();
    var rng: u64 = 0x8899_aabb_ccdd_eeff;

    // groupedLinear: 2 tokens x 2 routes, K=64, N=8, 3 experts, bf16_nt and q4_g64.
    const T: usize = 2;
    const R: usize = 2;
    const E: usize = 3;
    const K: usize = 64;
    const N: usize = 8;
    const x = try data.allocTensor(&.{ @intCast(T), @intCast(K) }, .bfloat16);
    for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    const wb = try data.allocTensor(&.{ @intCast(E), @intCast(N), @intCast(K) }, .bfloat16);
    for (wb.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    const codes = try data.allocTensor(&.{ @intCast(E), @intCast(N), @intCast(K / 8) }, .uint32);
    const scales = try data.allocTensor(&.{ @intCast(E), @intCast(N), @intCast(K / 64) }, .bfloat16);
    const biases = try data.allocTensor(&.{ @intCast(E), @intCast(N), @intCast(K / 64) }, .bfloat16);
    for (codes.hostSlice(u32).?) |*word| {
        var wv: u32 = 0;
        for (0..8) |ni| wv |= (@as(u32, lcgNext(&rng) % 16)) << @intCast(ni * 4);
        word.* = wv;
    }
    for (scales.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.05, 0.3));
    for (biases.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    const ids = try data.allocTensor(&.{ @intCast(T), @intCast(R) }, .int32);
    @memcpy(ids.hostSlice(i32).?, &[_]i32{ 2, 0, 1, 2 });
    const wts = try data.allocTensor(&.{ @intCast(T), @intCast(R) }, .float32);
    @memcpy(wts.hostSlice(f32).?, &[_]f32{ 0.25, 0.75, 0.5, 0.5 });

    var sg = try qs.llm.Step.begin(&ctx, &scratch);
    const gy_bf = try sg.groupedLinear(x, .{ .format = .bf16_nt, .weight = wb }, ids);
    const gy_q4 = try sg.groupedLinear(x, .{ .format = .q4_g64_affine, .weight = codes, .scales = scales, .biases = biases }, ids);
    const cy = try sg.combine(gy_bf, wts);
    try sg.submit();
    _ = try sg.wait();

    const ref_bf = try std.testing.allocator.alloc(u16, T * R * N);
    defer std.testing.allocator.free(ref_bf);
    const ref_q4 = try std.testing.allocator.alloc(u16, T * R * N);
    defer std.testing.allocator.free(ref_q4);
    try ref.groupedLinear(x.hostSlice(u16).?, .{ .format = .bf16_nt, .weight = wb.hostSlice(u16).? }, ids.hostSlice(i32).?, ref_bf, T, R, K, N, null);
    try ref.groupedLinear(x.hostSlice(u16).?, .{ .format = .q4_g64_affine, .codes = codes.hostSlice(u32).?, .scales = scales.hostSlice(u16).?, .biases = biases.hostSlice(u16).? }, ids.hostSlice(i32).?, ref_q4, T, R, K, N, null);
    // Projection reassociation floor γ_K·Σ|x·w| per output (gather kernels sum K across 8 lanes);
    // combine is a route-order FMA chain of R terms, floor γ_R·Σ|w·x|.
    const gK: f64 = @as(f64, fp32Gamma(K));
    const gR: f64 = @as(f64, fp32Gamma(R));
    for (0..T) |ti| {
        for (0..R) |ri| {
            const mi = ti * R + ri;
            const e_idx: usize = @intCast(ids.hostSlice(i32).?[mi]);
            const xs = x.hostSlice(u16).?[ti * K ..][0..K];
            const w_e = wb.hostSlice(u16).?[e_idx * N * K ..][0 .. N * K];
            const c_e = codes.hostSlice(u32).?[e_idx * N * (K / 8) ..][0 .. N * (K / 8)];
            const s_e = scales.hostSlice(u16).?[e_idx * N * (K / 64) ..][0 .. N * (K / 64)];
            const b_e = biases.hostSlice(u16).?[e_idx * N * (K / 64) ..][0 .. N * (K / 64)];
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
                try expectBf16Near(ref_bf[idx], gy_bf.hostSlice(u16).?[idx], @floatCast(gK * sum_bf), BF16_2ULP_REL);
                try expectBf16Near(ref_q4[idx], gy_q4.hostSlice(u16).?[idx], @floatCast(gK * sum_q4), BF16_2ULP_REL);
            }
        }
    }
    const ref_c = try std.testing.allocator.alloc(u16, T * N);
    defer std.testing.allocator.free(ref_c);
    try ref.combine(gy_bf.hostSlice(u16).?, wts.hostSlice(f32).?, ref_c, T, R, N);
    for (0..T) |ti| {
        for (0..N) |ni| {
            var sum_abs: f64 = 0;
            for (0..R) |ri| {
                sum_abs += @abs(@as(f64, qs.bf16ToF32(gy_bf.hostSlice(u16).?[(ti * R + ri) * N + ni])) * wts.hostSlice(f32).?[ti * R + ri]);
            }
            try expectBf16Near(ref_c[ti * N + ni], cy.hostSlice(u16).?[ti * N + ni], @floatCast(gR * sum_abs), BF16_1ULP_REL);
        }
    }

    // ext.llm.dispatchGrouped / dispatchCombine direct parity.
    const out_g = try data.allocTensor(&.{ @intCast(T), @intCast(R), @intCast(N) }, .bfloat16);
    const out_c = try data.allocTensor(&.{ @intCast(T), @intCast(N) }, .bfloat16);
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ext.llm.dispatchGrouped(ctx.dev, &ctx.pipelines, &enc, x, .{ .format = .bf16_nt, .weight = wb }, ids, out_g);
    try qs.ext.llm.dispatchCombine(ctx.dev, &ctx.pipelines, &enc, out_g, wts, out_c);
    enc.end();
    _ = try cb.commitAndWait();
    for (0..T) |ti| {
        for (0..R) |ri| {
            const mi = ti * R + ri;
            const e_idx: usize = @intCast(ids.hostSlice(i32).?[mi]);
            const xs = x.hostSlice(u16).?[ti * K ..][0..K];
            const w_e = wb.hostSlice(u16).?[e_idx * N * K ..][0 .. N * K];
            for (0..N) |ni| {
                var sum_bf: f64 = 0;
                for (0..K) |kk| sum_bf += @abs(@as(f64, qs.bf16ToF32(xs[kk])) * qs.bf16ToF32(w_e[ni * K + kk]));
                const idx = mi * N + ni;
                try expectBf16Near(ref_bf[idx], out_g.hostSlice(u16).?[idx], @floatCast(gK * sum_bf), BF16_2ULP_REL);
            }
        }
    }
    for (0..T) |ti| {
        for (0..N) |ni| {
            var sum_abs: f64 = 0;
            for (0..R) |ri| {
                sum_abs += @abs(@as(f64, qs.bf16ToF32(out_g.hostSlice(u16).?[(ti * R + ri) * N + ni])) * wts.hostSlice(f32).?[ti * R + ri]);
            }
            try expectBf16Near(ref_c[ti * N + ni], out_c.hostSlice(u16).?[ti * N + ni], @floatCast(gR * sum_abs), BF16_1ULP_REL);
        }
    }

    // topK: softmax, and sigmoid+bias renorm=false, E=50 (tail, > 32).
    const M: usize = 2;
    const ET: usize = 50;
    const KT: u32 = 4;
    const logits = try data.allocTensor(&.{ @intCast(M), @intCast(ET) }, .bfloat16);
    for (logits.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -3.0, 3.0));
    const bias = try data.allocTensor(&.{@intCast(ET)}, .float32);
    for (bias.hostSlice(f32).?) |*v| v.* = randUniform(&rng, -0.5, 0.5);
    var st = try qs.llm.Step.begin(&ctx, &scratch);
    const routes_soft = try st.topK(logits, null, .{ .top_k = KT });
    const routes_sig = try st.topK(logits, bias, .{ .top_k = KT, .use_sigmoid = true, .renorm = false, .route_scale = 1.25 });
    try st.submit();
    _ = try st.wait();
    var ref_ids: [M * 4]i32 = undefined;
    var ref_w: [M * 4]f32 = undefined;
    try ref.moeRouteTopK(logits.hostSlice(u16).?, null, &ref_ids, &ref_w, M, ET, .{ .top_k = KT });
    try std.testing.expectEqualSlices(i32, &ref_ids, routes_soft.ids.hostSlice(i32).?);
    // Softmax probabilities: sum/exp reassociation gives ≤ (2γ_ET + 8u + 2u) relative error,
    // weights ≥ 0 and scale multiplicatively, so the additive floor is 0.
    const route_rel: f32 = @floatCast(2.0 * @as(f64, fp32Gamma(ET)) + 10.0 * FP32_U);
    for (ref_w, routes_soft.weights.hostSlice(f32).?) |e, g| try expectF32Near(e, g, 0, route_rel);
    var ref_ids2: [M * 4]i32 = undefined;
    var ref_w2: [M * 4]f32 = undefined;
    try ref.moeRouteTopK(logits.hostSlice(u16).?, bias.hostSlice(f32).?, &ref_ids2, &ref_w2, M, ET, .{ .top_k = KT, .use_sigmoid = true, .renorm = false, .route_scale = 1.25 });
    try std.testing.expectEqualSlices(i32, &ref_ids2, routes_sig.ids.hostSlice(i32).?);
    for (ref_w2, routes_sig.weights.hostSlice(f32).?) |e, g| try expectF32Near(e, g, 0, route_rel);

    // recurrent (gdnStep): 2 random steps, DK=33 (tail).
    const RB: usize = 1;
    const RH: usize = 1;
    const RDK: usize = 33;
    const RDV: usize = 32;
    const q = try data.allocTensor(&.{ @intCast(RB), @intCast(RH), @intCast(RDK) }, .bfloat16);
    const k = try data.allocTensor(&.{ @intCast(RB), @intCast(RH), @intCast(RDK) }, .bfloat16);
    const v = try data.allocTensor(&.{ @intCast(RB), @intCast(RH), @intCast(RDV) }, .bfloat16);
    const decay = try data.allocTensor(&.{ @intCast(RB), @intCast(RH) }, .float32);
    const beta = try data.allocTensor(&.{ @intCast(RB), @intCast(RH) }, .float32);
    const state = try data.allocTensor(&.{ @intCast(RB), @intCast(RH), @intCast(RDV), @intCast(RDK) }, .float32);
    @memset(state.hostSlice(f32).?, 0.0);
    const ref_state = try std.testing.allocator.alloc(f32, RH * RDV * RDK);
    defer std.testing.allocator.free(ref_state);
    @memset(ref_state, 0.0);
    for (0..2) |_| {
        for (q.hostSlice(u16).?) |*y| y.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        for (k.hostSlice(u16).?) |*y| y.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        for (v.hostSlice(u16).?) |*y| y.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        decay.hostSlice(f32).?[0] = randUniform(&rng, 0.3, 0.95);
        beta.hostSlice(f32).?[0] = randUniform(&rng, 0.1, 0.9);
        var sr = try qs.llm.Step.begin(&ctx, &scratch);
        const yr = try sr.recurrent(q, k, v, decay, beta, state);
        try sr.submit();
        _ = try sr.wait();
        const ref_out = try std.testing.allocator.alloc(u16, RH * RDV);
        defer std.testing.allocator.free(ref_out);
        const pre_state = try std.testing.allocator.dupe(f32, ref_state);
        defer std.testing.allocator.free(pre_state);
        try ref.gdnStep(q.hostSlice(u16).?, k.hostSlice(u16).?, v.hostSlice(u16).?, decay.hostSlice(f32).?, beta.hostSlice(f32).?, ref_state, ref_out, RB, RH, RDK, RDV);
        // Same derivation as the L1.3 gdnStep test: pred/out simd_sum reassociation γ_DK·Σ|terms|,
        // propagated through delta and the state update; state FMA rounding ≤ 4u relative.
        const gamma_dk: f64 = @as(f64, fp32Gamma(RDK));
        const g_val: f64 = decay.hostSlice(f32).?[0];
        const b_val: f64 = beta.hostSlice(f32).?[0];
        for (0..RDV) |dvi| {
            const s_row = pre_state[dvi * RDK ..][0..RDK];
            const v_val: f64 = qs.bf16ToF32(v.hostSlice(u16).?[dvi]);
            var sum_pred: f64 = 0;
            for (0..RDK) |i| sum_pred += @abs(s_row[i] * g_val * @as(f64, qs.bf16ToF32(k.hostSlice(u16).?[i])));
            const delta_abs = @abs(b_val) * (@abs(v_val) + sum_pred * (1.0 + gamma_dk));
            var sum_out: f64 = 0;
            var sum_s_new: f64 = 0;
            var sum_q_k: f64 = 0;
            for (0..RDK) |i| {
                const kv = @as(f64, qs.bf16ToF32(k.hostSlice(u16).?[i]));
                const qv = @abs(qs.bf16ToF32(q.hostSlice(u16).?[i]));
                sum_out += (@abs(s_row[i] * g_val) + @abs(kv) * delta_abs) * qv;
                sum_s_new += @abs(kv) * delta_abs * qv;
                sum_q_k += @abs(kv) * qv;
            }
            const floor: f32 = @floatCast((1.0 + gamma_dk) * gamma_dk * (sum_pred * @abs(b_val) * sum_q_k + sum_out) + gamma_dk * sum_s_new + 4.0 * FP32_U * sum_out);
            try expectBf16Near(ref_out[dvi], yr.hostSlice(u16).?[dvi], floor, BF16_1ULP_REL);
        }
        for (0..RDV * RDK) |idx| {
            const dvi = idx / RDK;
            const dk_i = idx % RDK;
            const s_row = pre_state[dvi * RDK ..][0..RDK];
            const v_val: f64 = qs.bf16ToF32(v.hostSlice(u16).?[dvi]);
            const sd = s_row[dk_i] * g_val;
            var sum_pred: f64 = 0;
            for (0..RDK) |i| sum_pred += @abs(s_row[i] * g_val * @as(f64, qs.bf16ToF32(k.hostSlice(u16).?[i])));
            const delta_abs = @abs(b_val) * (@abs(v_val) + sum_pred * (1.0 + gamma_dk));
            const kv = @abs(@as(f64, qs.bf16ToF32(k.hostSlice(u16).?[dk_i])));
            const tol: f32 = @floatCast(@abs(b_val) * kv * gamma_dk * sum_pred + 4.0 * FP32_U * (@abs(sd) + delta_abs * kv));
            try std.testing.expectApproxEqAbs(ref_state[idx], state.hostSlice(f32).?[idx], tol);
        }
    }
}
