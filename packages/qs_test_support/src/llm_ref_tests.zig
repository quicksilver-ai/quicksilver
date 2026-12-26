// SPDX-License-Identifier: Apache-2.0
//! Tests of the CPU reference `llm_ref.zig`.

const std = @import("std");
const qs = @import("quicksilver");
const llm_ref = @import("llm_ref.zig");

test "native llm: backend-neutral CPU reference oracle (llm_ref)" {
    const ref = llm_ref;
    const bf = qs.f32ToBf16;

    // rmsNorm (bf16, weighted): sum of squares 18 over H=2, eps 16 -> inv 1/sqrt(9+16) = 0.2.
    const x = [_]u16{ bf(3.0), bf(3.0) };
    const w1 = [_]u16{ bf(1.5), bf(1.5) };
    var norm_out: [2]u16 = undefined;
    try ref.rmsNorm(u16, &x, &w1, &norm_out, 1, 2, 16.0);
    const inv = @as(f32, 1.0) / @sqrt(@as(f32, 9.0) + 16.0);
    try std.testing.expectEqual(bf(3.0 * inv * 1.5), norm_out[0]);
    try std.testing.expectEqual(bf(3.0 * inv * 1.5), norm_out[1]);
    try std.testing.expectError(error.InvalidShape, ref.rmsNorm(u16, &x, null, &norm_out, 1, 0, 1e-5));
    try std.testing.expectError(error.InvalidShape, ref.rmsNorm(u16, &x, &w1, &norm_out, 1, 2, -1.0));

    // rmsNormResidual: x_out = bf16(x + residual), normed uses the rounded x_out.
    var x_out: [1]u16 = undefined;
    var normed: [1]u16 = undefined;
    try ref.rmsNormResidual(&[_]u16{bf(1.0)}, &[_]u16{bf(-1.0)}, null, &x_out, &normed, 1, 1, 1e-5);
    try std.testing.expectEqual(@as(u16, 0), x_out[0]);
    try std.testing.expectEqual(@as(u16, 0), normed[0]);

    // gated: SwiGLU and GeGLU (clamped tanh approximation).
    const pair = [_]u16{ bf(1.0), bf(0.0), bf(2.0), bf(3.0) };
    var act_out: [2]u16 = undefined;
    try ref.gated(&pair, &act_out, 1, 2, .silu);
    const sig = 1.0 / (1.0 + @exp(-1.0));
    try std.testing.expectEqual(bf(1.0 * sig * 2.0), act_out[0]);
    const g2 = @as(f32, 0.0);
    const c2 = std.math.clamp(0.7978845608 * (g2 + 0.044715 * g2 * g2 * g2), -15.0, 15.0);
    try std.testing.expectEqual(bf(0.5 * g2 * (1.0 + std.math.tanh(c2)) * 3.0), act_out[1]);
    try std.testing.expectError(error.InvalidShape, ref.gated(&pair, &act_out, 2, 2, .silu));

    // add / cast (RNE, truncation toward zero).
    var add_out: [2]u16 = undefined;
    try ref.add(&[_]u16{ bf(1.5), bf(-2.0) }, &[_]u16{ bf(0.25), bf(0.5) }, &add_out);
    try std.testing.expectEqual(bf(1.75), add_out[0]);
    try std.testing.expectEqual(bf(-1.5), add_out[1]);
    var f32_out: [2]f32 = undefined;
    try ref.cast(u16, f32, &add_out, &f32_out);
    try std.testing.expectEqual(@as(f32, 1.75), f32_out[0]);
    var bf_out: [2]u16 = undefined;
    try ref.cast(f32, u16, &[_]f32{ 1.0 / 3.0, -0.0 }, &bf_out);
    try std.testing.expectEqual(bf(1.0 / 3.0), bf_out[0]);
    try std.testing.expectEqual(bf(-0.0), bf_out[1]);
    var i32_out: [2]i32 = undefined;
    try ref.cast(f32, i32, &[_]f32{ 2.9, -2.9 }, &i32_out);
    try std.testing.expectEqualSlices(i32, &.{ 2, -2 }, &i32_out);
    try ref.cast(i32, f32, &[_]i32{ -3, 7 }, &f32_out);
    try std.testing.expectEqualSlices(f32, &.{ -3.0, 7.0 }, &f32_out);
    try ref.cast(u16, i32, &[_]u16{bf(4.0)}, i32_out[0..1]);
    try std.testing.expectEqual(@as(i32, 4), i32_out[0]);

    // gather: negative indices wrap, out-of-range maps to row 0.
    const table = [_]u16{ bf(10), bf(11), bf(20), bf(21) };
    var gather_out: [6]u16 = undefined;
    try ref.gather(u16, &table, &[_]i32{ 1, -1, 5 }, &gather_out, 2, 2);
    try std.testing.expectEqualSlices(u16, &.{ bf(20), bf(21), bf(20), bf(21), bf(10), bf(11) }, &gather_out);

    // linearBf16Nt / linearBf16Nn.
    const lx = [_]u16{ bf(1.0), bf(2.0) };
    var ly: [2]u16 = undefined;
    try ref.linearBf16Nt(&lx, &[_]u16{ bf(1), bf(2), bf(3), bf(4) }, &ly, 1, 2, 2);
    try std.testing.expectEqualSlices(u16, &.{ bf(5.0), bf(11.0) }, &ly);
    try ref.linearBf16Nn(&lx, &[_]u16{ bf(1), bf(3), bf(2), bf(4) }, &ly, 1, 2, 2);
    try std.testing.expectEqualSlices(u16, &.{ bf(5.0), bf(11.0) }, &ly);
    try std.testing.expectError(error.InvalidShape, ref.linearBf16Nt(&lx, &[_]u16{bf(1)}, &ly, 1, 2, 2));

    // linearQ4G64: group 64, unsigned nibbles little-endian; value = q*scale+bias.
    var codes: [8]u32 = undefined;
    for (&codes, 0..) |*c, wi| {
        var word: u32 = 0;
        for (0..8) |ni| {
            const kk = wi * 8 + ni;
            const q: u32 = @intCast(kk % 16);
            word |= q << @intCast(ni * 4);
        }
        c.* = word;
    }
    const scales = [_]u16{bf(0.5)};
    const biases = [_]u16{bf(1.0)};
    var qx: [64]u16 = undefined;
    for (&qx) |*v| v.* = bf(1.0);
    var qy: [1]u16 = undefined;
    try ref.linearQ4G64(&qx, &codes, &scales, &biases, &qy, 1, 1, 64);
    var expect_acc: f32 = 0.0;
    for (0..64) |kk| expect_acc = @mulAdd(f32, 1.0, @as(f32, @floatFromInt(kk % 16)) * 0.5 + 1.0, expect_acc);
    try std.testing.expectEqual(bf(expect_acc), qy[0]);
    try std.testing.expectError(error.InvalidShape, ref.linearQ4G64(&qx, &codes, &scales, &biases, &qy, 1, 1, 32));

    // quantLinear dispatch matches the direct calls.
    var qy2: [1]u16 = undefined;
    try ref.quantLinear(&qx, .{ .format = .q4_g64_affine, .codes = &codes, .scales = &scales, .biases = &biases }, &qy2, 1, 1, 64);
    try std.testing.expectEqual(qy[0], qy2[0]);
    try ref.quantLinear(&lx, .{ .format = .bf16_nt, .weight = &[_]u16{ bf(1), bf(2), bf(3), bf(4) } }, &ly, 1, 2, 2);
    try std.testing.expectEqualSlices(u16, &.{ bf(5.0), bf(11.0) }, &ly);

    // rope: traditional pair (2i, 2i+1) at pos 0 is identity; offset 1 rotates pair 0.
    var rope_out: [4]u16 = undefined;
    const rx = [_]u16{ bf(1), bf(0), bf(0), bf(1) };
    try ref.rope(u16, &rx, &rope_out, 1, 1, 1, 4, .{ .dims = 4, .offset = 0, .traditional = true });
    try std.testing.expectEqualSlices(u16, &rx, &rope_out);
    try ref.rope(u16, &rx, &rope_out, 1, 1, 1, 4, .{ .dims = 4, .offset = 1, .traditional = true });
    const th0 = @exp2(@as(f32, 0.0) * (-2.0 * 2.0 / 4.0));
    try std.testing.expectEqual(bf(@cos(th0)), rope_out[0]);
    try std.testing.expectEqual(bf(@sin(th0)), rope_out[1]);
    try std.testing.expectError(error.InvalidShape, ref.rope(u16, &rx, &rope_out, 1, 1, 1, 4, .{ .dims = 3 }));

    // appendKV copies the new rows at the active length.
    var kcache = [_]u16{ bf(9), bf(9), bf(9), bf(9), bf(0), bf(0), bf(0), bf(0) };
    try ref.appendKV(&[_]u16{ bf(1), bf(2) }, &kcache, 1, 1, 1, 2, 2, 0);
    try std.testing.expectEqualSlices(u16, &.{ bf(1), bf(2), bf(9), bf(9), bf(0), bf(0), bf(0), bf(0) }, &kcache);
    try ref.appendKV(&[_]u16{ bf(3), bf(4) }, &kcache, 1, 1, 1, 2, 2, 1);
    try std.testing.expectEqualSlices(u16, &.{ bf(1), bf(2), bf(3), bf(4), bf(0), bf(0), bf(0), bf(0) }, &kcache);
    try std.testing.expectError(error.InvalidShape, ref.appendKV(&[_]u16{ bf(1), bf(2) }, &kcache, 1, 1, 1, 2, 2, 2));

    // attention: single query against 2 keys, scale 0.5; causal attends only key 0.
    const aq = [_]u16{ bf(1.0), bf(1.0) };
    const ak = [_]u16{ bf(1.0), bf(0.0), bf(1.0), bf(0.0) };
    const av = [_]u16{ bf(2.0), bf(2.0), bf(4.0), bf(4.0) };
    var ao: [2]u16 = undefined;
    try ref.attention(&aq, &ak, &av, &ao, 1, 1, 1, 1, 2, 2, .{ .scale = 0.5, .causal = false });
    try std.testing.expectEqual(bf(3.0), ao[0]);
    try std.testing.expectEqual(bf(3.0), ao[1]);
    try ref.attention(&aq, &ak, &av, &ao, 1, 1, 1, 1, 2, 2, .{ .scale = 0.5, .causal = true, .causal_offset = 0 });
    try std.testing.expectEqual(bf(2.0), ao[0]);

    // attention: SK > 256 keys must not overflow the fixed 256-entry score buffer.
    {
        const q1 = [_]u16{ bf(1.0), bf(0.0) };
        var k300: [300 * 2]u16 = undefined;
        var v300: [300 * 2]u16 = undefined;
        for (0..300) |i| {
            k300[i * 2] = bf(1.0);
            k300[i * 2 + 1] = bf(0.0);
            v300[i * 2] = bf(@floatFromInt(i + 1));
            v300[i * 2 + 1] = bf(0.0);
        }
        var out300: [2]u16 = undefined;
        try ref.attention(&q1, &k300, &v300, &out300, 1, 1, 1, 1, 300, 2, .{ .scale = 0.5, .causal = false });
        // Equal scores -> uniform softmax over 300 keys -> mean value (1 + 300) / 2 = 150.5.
        try std.testing.expectEqual(bf(150.5), out300[0]);
    }

    // pagedGqaAttention: page_size 2, one page, seq_len 2.
    const pk = [_]u16{ bf(1), bf(0), bf(1), bf(0) };
    const pv = [_]u16{ bf(2), bf(2), bf(4), bf(4) };
    var po: [2]u16 = undefined;
    try ref.pagedGqaAttention(&aq, &pk, &pv, &[_]i32{0}, &[_]i32{2}, &po, 1, 1, 1, 1, 2, 1, 1, .{ .page_size = 2, .scale = 0.5, .is_causal = false });
    try std.testing.expectEqual(bf(3.0), po[0]);
    try std.testing.expectEqual(bf(3.0), po[1]);

    // ropePagedKvAppend: qkv [1, (1 + 2*1) * 2] with no norm, positions 0, slot 0.
    const qkv = [_]u16{ bf(1), bf(0), bf(3), bf(0), bf(5), bf(0) };
    var q_out: [2]u16 = undefined;
    var rk: [2]u16 = undefined;
    var rv: [2]u16 = undefined;
    try ref.ropePagedKvAppend(&qkv, null, null, &[_]i32{0}, &[_]i32{0}, &q_out, &rk, &rv, 1, 1, .{ .hq = 1, .hkv = 1, .head_dim = 2, .rope_dims = 2 });
    try std.testing.expectEqual(bf(1.0), q_out[0]);
    try std.testing.expectEqual(bf(3.0), rk[0]);
    try std.testing.expectEqual(bf(5.0), rv[0]);
    try std.testing.expectError(error.InvalidShape, ref.ropePagedKvAppend(&qkv, qx[0..2], null, &[_]i32{0}, &[_]i32{0}, &q_out, &rk, &rv, 1, 1, .{ .hq = 1, .hkv = 1, .head_dim = 2, .rope_dims = 2 }));

    // greedyArgmax: lowest-index tie break.
    var g_ids: [2]i32 = undefined;
    var g_vals: [2]f32 = undefined;
    try ref.greedyArgmax(u16, &[_]u16{ bf(1), bf(2), bf(2), bf(0) }, &g_ids, &g_vals, 2, 2);
    try std.testing.expectEqualSlices(i32, &.{ 1, 0 }, &g_ids);
    try std.testing.expectEqual(@as(f32, 2.0), g_vals[0]);

    // moeRouteTopK: softmax renorm, lowest-index tie break; sigmoid+bias.
    var m_ids: [2]i32 = undefined;
    var m_w: [2]f32 = undefined;
    try ref.moeRouteTopK(&[_]u16{ bf(1), bf(1), bf(0) }, null, &m_ids, &m_w, 1, 3, .{ .top_k = 2, .renorm = true, .route_scale = 1.0 });
    try std.testing.expectEqualSlices(i32, &.{ 0, 1 }, &m_ids);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), m_w[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), m_w[1], 1e-5);
    try ref.moeRouteTopK(&[_]u16{ bf(0), bf(0) }, &[_]f32{ 0.0, 2.0 }, &m_ids, m_w[0..1], 1, 2, .{ .top_k = 1, .use_sigmoid = true, .route_scale = 2.0 });
    try std.testing.expectEqual(@as(i32, 1), m_ids[0]);
    // K=1 renorm: w_sum = p = 0.5, scale = route_scale / 0.5 = 4, weight = 0.5 * 4 = 2.
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), m_w[0], 1e-4);
    try std.testing.expectError(error.InvalidShape, ref.moeRouteTopK(&[_]u16{ bf(1), bf(0) }, null, &m_ids, m_w[0..1], 1, 2, .{ .top_k = 3 }));
    var m_wb: [2]u16 = undefined;
    try std.testing.expectError(error.InvalidDType, ref.moeRouteTopKBf16Weights(&[_]u16{ bf(1), bf(0) }, null, &m_ids, &m_wb, 1, 2, .{ .top_k = 1, .use_sigmoid = true }));
    try ref.moeRouteTopKBf16Weights(&[_]u16{ bf(1), bf(1) }, null, &m_ids, &m_wb, 1, 2, .{ .top_k = 2, .renorm = true });
    try std.testing.expectEqualSlices(i32, &.{ 0, 1 }, &m_ids);
    try std.testing.expectEqual(bf(0.5), m_wb[0]);

    // combine: weighted sum in route order.
    var comb_out: [2]u16 = undefined;
    try ref.combine(&[_]u16{ bf(1), bf(2), bf(3), bf(4) }, &[_]f32{ 0.25, 0.75 }, &comb_out, 1, 2, 2);
    try std.testing.expectEqual(bf(2.5), comb_out[0]);
    try std.testing.expectEqual(bf(3.5), comb_out[1]);

    // gdnStep: decay 1, beta 1, state 0, v=2 -> pred 0, delta 2, state = k*2, out = state.q.
    const gq = [_]u16{bf(1.0)};
    const gk = [_]u16{bf(3.0)};
    const gv = [_]u16{bf(2.0)};
    var gstate = [_]f32{0.0};
    var gout: [1]u16 = undefined;
    try ref.gdnStep(&gq, &gk, &gv, &[_]f32{1.0}, &[_]f32{1.0}, &gstate, &gout, 1, 1, 1, 1);
    try std.testing.expectEqual(@as(f32, 6.0), gstate[0]);
    try std.testing.expectEqual(bf(6.0), gout[0]);

    // groupedLinear: routes {1, 0} select experts in token-major order.
    const gx = [_]u16{ bf(1), bf(2) };
    const gb = [_]u16{ bf(1), bf(0), bf(0), bf(1), bf(2), bf(0), bf(0), bf(2) };
    var gwd: [4]u16 = undefined;
    try ref.groupedLinear(&gx, .{ .format = .bf16_nt, .weight = &gb }, &[_]i32{ 1, 0 }, &gwd, 1, 2, 2, 2, null);
    try std.testing.expectEqualSlices(u16, &.{ bf(2.0), bf(4.0), bf(1.0), bf(2.0) }, &gwd);
}

test "native llm_ref: groupedLinear q4_g64_affine rejects short scales and biases (#364)" {
    const ref = llm_ref;
    const bf = qs.f32ToBf16;

    // 2 experts, n = 1, k = 64 -> words = 8/expert (16 total), groups = 1/expert (2 total).
    var x: [64]u16 = @splat(bf(1.0));
    var codes: [16]u32 = undefined;
    @memset(codes[0..8], 0x1111_1111); // expert 0: all nibbles = 1
    @memset(codes[8..16], 0x2222_2222); // expert 1: all nibbles = 2
    const full_scales = [_]u16{ bf(0.5), bf(0.25) };
    const full_biases = [_]u16{ bf(0.0), bf(1.0) };
    var out: [1]u16 = undefined;

    // Short scales (only 1 group for 2 experts) must return InvalidShape rather than panicking,
    // whether ids selects expert 1 (OOB slice) or expert 0 (in-bounds slice with truncated bank).
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.groupedLinear(&x, .{ .format = .q4_g64_affine, .codes = &codes, .scales = full_scales[0..1], .biases = &full_biases }, &[_]i32{1}, &out, 1, 1, 64, 1, null),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.groupedLinear(&x, .{ .format = .q4_g64_affine, .codes = &codes, .scales = full_scales[0..1], .biases = &full_biases }, &[_]i32{0}, &out, 1, 1, 64, 1, null),
    );

    // Short biases (only 1 group for 2 experts) must return InvalidShape as well.
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.groupedLinear(&x, .{ .format = .q4_g64_affine, .codes = &codes, .scales = &full_scales, .biases = full_biases[0..1] }, &[_]i32{1}, &out, 1, 1, 64, 1, null),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.groupedLinear(&x, .{ .format = .q4_g64_affine, .codes = &codes, .scales = &full_scales, .biases = full_biases[0..1] }, &[_]i32{0}, &out, 1, 1, 64, 1, null),
    );

    // Empty scales/biases must return InvalidShape.
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.groupedLinear(&x, .{ .format = .q4_g64_affine, .codes = &codes, .scales = &.{}, .biases = &full_biases }, &[_]i32{0}, &out, 1, 1, 64, 1, null),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.groupedLinear(&x, .{ .format = .q4_g64_affine, .codes = &codes, .scales = &full_scales, .biases = &.{} }, &[_]i32{0}, &out, 1, 1, 64, 1, null),
    );

    // Control: full 2-expert scales & biases succeed and decode both experts accurately.
    // Expert 0: 64 * 1.0 * (1 * 0.5 + 0.0) = 32.0; expert 1: 64 * 1.0 * (2 * 0.25 + 1.0) = 96.0.
    var out2: [2]u16 = undefined;
    try ref.groupedLinear(&x, .{ .format = .q4_g64_affine, .codes = &codes, .scales = &full_scales, .biases = &full_biases }, &[_]i32{ 1, 0 }, &out2, 1, 2, 64, 1, null);
    try std.testing.expectEqualSlices(u16, &.{ bf(96.0), bf(32.0) }, &out2);
}

test "native llm_ref: every public op rejects usize-overflowing shape products (#1140)" {
    const ref = llm_ref;
    const bf = qs.f32ToBf16;
    const big62: usize = @as(usize, 1) << (@bitSizeOf(usize) - 2);
    const big63: usize = @as(usize, 1) << (@bitSizeOf(usize) - 1);
    const big58: usize = @as(usize, 1) << (@bitSizeOf(usize) - 6);

    var u16_buf: [64]u16 = @splat(bf(1.0));
    var f32_buf: [64]f32 = @splat(1.0);
    var u32_buf: [64]u32 = @splat(0x1111_1111);
    var i32_buf: [4]i32 = .{ 0, 0, 0, 0 };

    // 1. groupedLinear (exact #1140 repros: tokens*routes, tokens*routes*n, x_rows*k both xr==0 and xr==routes)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.groupedLinear(u16_buf[0..0], .{ .format = .bf16_nt, .weight = &u16_buf }, i32_buf[0..1], u16_buf[0..1], big62, 4, 64, 1, null),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.groupedLinear(u16_buf[0..0], .{ .format = .bf16_nt, .weight = &u16_buf }, i32_buf[0..2], u16_buf[0..2], 2, 1, 64, big63, null),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.groupedLinear(u16_buf[0..0], .{ .format = .bf16_nt, .weight = &u16_buf }, i32_buf[0..2], u16_buf[0..2], 2, 1, big63, 1, null),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.groupedLinear(u16_buf[0..0], .{ .format = .bf16_nt, .weight = &u16_buf }, i32_buf[0..2], u16_buf[0..2], 1, 2, big63, 1, 2),
    );
    // 2. rmsNorm
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.rmsNorm(u16, u16_buf[0..0], null, u16_buf[0..0], big62, 4, 1e-6),
    );
    // 3. rmsNormResidual
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.rmsNormResidual(u16_buf[0..0], u16_buf[0..0], null, u16_buf[0..0], u16_buf[0..0], big62, 4, 1e-6),
    );
    // 4. gated (both rows*2*i and rows*i overflow)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.gated(u16_buf[0..0], u16_buf[0..0], big62, 2, .silu),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.gated(u16_buf[0..0], u16_buf[0..0], big63, 1, .geglu),
    );
    // 5. gather (table v*h)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.gather(u16, u16_buf[0..0], i32_buf[0..0], u16_buf[0..0], big62, 4),
    );
    // 6. linearBf16Nt (m*k, n*k)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.linearBf16Nt(u16_buf[0..0], u16_buf[0..4], u16_buf[0..0], big62, 1, 4),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.linearBf16Nt(u16_buf[0..0], u16_buf[0..0], u16_buf[0..0], 0, big62, 4),
    );
    // 7. linearBf16Nn (m*k, k*n)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.linearBf16Nn(u16_buf[0..0], u16_buf[0..4], u16_buf[0..0], big62, 1, 4),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.linearBf16Nn(u16_buf[0..0], u16_buf[0..0], u16_buf[0..0], 0, big62, 4),
    );
    // 8. linearQ4G64 (m*k, n*words)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.linearQ4G64(u16_buf[0..0], u32_buf[0..8], u16_buf[0..1], u16_buf[0..1], u16_buf[0..0], big58, 1, 64),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.linearQ4G64(u16_buf[0..0], u32_buf[0..0], u16_buf[0..0], u16_buf[0..0], u16_buf[0..0], 0, big62, 64),
    );
    // 9. quantLinear (all 3 weight formats)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.quantLinear(u16_buf[0..0], .{ .format = .bf16_nt, .weight = u16_buf[0..0] }, u16_buf[0..0], 0, big62, 4),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.quantLinear(u16_buf[0..0], .{ .format = .bf16_nn, .weight = u16_buf[0..0] }, u16_buf[0..0], 0, big62, 4),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.quantLinear(u16_buf[0..0], .{ .format = .q4_g64_affine, .codes = u32_buf[0..0], .scales = u16_buf[0..0], .biases = u16_buf[0..0] }, u16_buf[0..0], 0, big62, 64),
    );
    // 10. rope (b*h*s and b*h*s*d)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.rope(u16, u16_buf[0..0], u16_buf[0..0], big62, 4, 1, 2, .{ .dims = 2 }),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.rope(u16, u16_buf[0..0], u16_buf[0..0], big62, 1, 1, 4, .{ .dims = 2 }),
    );
    // 11. appendKV (b*hkv, bh*s_new*d, bh*cap*d)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.appendKV(u16_buf[0..0], u16_buf[0..0], big62, 4, 1, 1, 1, 0),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.appendKV(u16_buf[0..0], u16_buf[0..0], 1, big62, 1, 4, 1, 0),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.appendKV(u16_buf[0..0], u16_buf[0..0], 1, 1, 0, 4, big62, 0),
    );
    // 12. attention (q and k/v products)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.attention(u16_buf[0..0], u16_buf[0..1], u16_buf[0..1], u16_buf[0..0], big62, 4, 1, 1, 1, 1, .{ .scale = 1.0 }),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.attention(u16_buf[0..4], u16_buf[0..0], u16_buf[0..0], u16_buf[0..4], 1, 1, 1, 1, big62, 4, .{ .scale = 1.0 }),
    );
    // 13. pagedGqaAttention (q, k_cache/v_cache, block_tables)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.pagedGqaAttention(u16_buf[0..0], u16_buf[0..1], u16_buf[0..1], i32_buf[0..1], i32_buf[0..1], u16_buf[0..0], big62, 4, 1, 1, 1, 1, 1, .{ .page_size = 1, .scale = 1.0 }),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.pagedGqaAttention(u16_buf[0..0], u16_buf[0..0], u16_buf[0..0], i32_buf[0..0], i32_buf[0..0], u16_buf[0..0], 0, 1, 1, 1, 1, big62, 1, .{ .page_size = 4, .scale = 1.0 }),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.pagedGqaAttention(u16_buf[0..0], u16_buf[0..1], u16_buf[0..1], i32_buf[0..0], i32_buf[0..1], u16_buf[0..0], big62, 0, 1, 1, 1, 1, 4, .{ .page_size = 1, .scale = 1.0 }),
    );
    // 14. ropePagedKvAppend (total_slots*hkv*d)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.ropePagedKvAppend(u16_buf[0..0], null, null, i32_buf[0..0], i32_buf[0..0], u16_buf[0..0], u16_buf[0..0], u16_buf[0..0], 0, big62, .{ .hq = 1, .hkv = 4, .head_dim = 2, .rope_dims = 2 }),
    );
    // 15. greedyArgmax (b*v)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.greedyArgmax(u16, u16_buf[0..0], i32_buf[0..1], f32_buf[0..1], big62, 4),
    );
    // 16. moeRouteTopK (m*e)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.moeRouteTopK(u16_buf[0..0], null, i32_buf[0..1], f32_buf[0..1], big62, 4, .{ .top_k = 1 }),
    );
    // 17. moeRouteTopKBf16Weights (m*e)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.moeRouteTopKBf16Weights(u16_buf[0..0], null, i32_buf[0..1], u16_buf[0..1], big62, 4, .{ .top_k = 1 }),
    );
    // 18. combine (m*routes, m*routes*n)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.combine(u16_buf[0..0], f32_buf[0..0], u16_buf[0..0], big62, 4, 1),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.combine(u16_buf[0..0], f32_buf[0..1], u16_buf[0..1], 1, big62, 4),
    );
    // 19. gdnStep (b*h, b*h*dk, b*h*dv)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.gdnStep(u16_buf[0..0], u16_buf[0..0], u16_buf[0..0], f32_buf[0..0], f32_buf[0..0], f32_buf[0..0], u16_buf[0..0], big62, 4, 1, 1),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.gdnStep(u16_buf[0..0], u16_buf[0..0], u16_buf[0..1], f32_buf[0..1], f32_buf[0..1], f32_buf[0..0], u16_buf[0..1], 1, big62, 4, 1),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.gdnStep(u16_buf[0..2], u16_buf[0..2], u16_buf[0..0], f32_buf[0..2], f32_buf[0..2], f32_buf[0..0], u16_buf[0..0], 2, 1, 1, big63),
    );
}

test "llm_ref.f64ToBf16: single-rounded RNE avoids double-rounding at bf16 midpoints" {
    // 0x3e918000 is the exact midpoint between bf16 0x3e91 (16017) and 0x3e92 (16018).
    // A value slightly below the midpoint (e.g. -0.03 f32 ULP, like L1.4 Step.rope index 1308)
    // would double-round to 16018 via f64 -> f32 -> bf16, whereas single rounding yields 16017.
    const mid: f64 = @as(f64, @as(f32, @bitCast(@as(u32, 0x3e91_8000))));
    const eps_f64: f64 = 1.0e-10;
    try std.testing.expectEqual(@as(u16, 0x3e91), llm_ref.f64ToBf16(mid - eps_f64));
    try std.testing.expectEqual(@as(u16, 0x3e92), llm_ref.f64ToBf16(mid)); // exact tie -> even (0x3e92)
    try std.testing.expectEqual(@as(u16, 0x3e92), llm_ref.f64ToBf16(mid + eps_f64));

    // Exact tie with even lower bit (0x3e908000 -> rounds to even 0x3e90).
    const mid_even: f64 = @as(f64, @as(f32, @bitCast(@as(u32, 0x3e90_8000))));
    try std.testing.expectEqual(@as(u16, 0x3e90), llm_ref.f64ToBf16(mid_even - eps_f64));
    try std.testing.expectEqual(@as(u16, 0x3e90), llm_ref.f64ToBf16(mid_even));
    try std.testing.expectEqual(@as(u16, 0x3e91), llm_ref.f64ToBf16(mid_even + eps_f64));

    // Negative exact ties & near-ties preserve sign and round-to-even.
    try std.testing.expectEqual(@as(u16, 0xbe91), llm_ref.f64ToBf16(-(mid - eps_f64)));
    try std.testing.expectEqual(@as(u16, 0xbe92), llm_ref.f64ToBf16(-mid));
    try std.testing.expectEqual(@as(u16, 0xbe92), llm_ref.f64ToBf16(-(mid + eps_f64)));

    // Special values: +/-0, +/-Inf, overflow to Inf, NaN, smallest subnormal midpoint.
    try std.testing.expectEqual(@as(u16, 0x0000), llm_ref.f64ToBf16(0.0));
    try std.testing.expectEqual(@as(u16, 0x8000), llm_ref.f64ToBf16(-0.0));
    try std.testing.expectEqual(@as(u16, 0x7f80), llm_ref.f64ToBf16(std.math.inf(f64)));
    try std.testing.expectEqual(@as(u16, 0xff80), llm_ref.f64ToBf16(-std.math.inf(f64)));
    try std.testing.expectEqual(@as(u16, 0x7f80), llm_ref.f64ToBf16(1.0e40));
    try std.testing.expectEqual(@as(u16, 0xff80), llm_ref.f64ToBf16(-1.0e40));
    try std.testing.expect((llm_ref.f64ToBf16(std.math.nan(f64)) & 0x7fff) > 0x7f80);
    // Smallest bf16 subnormal is 2^-133; half is 2^-134 (exact tie rounds to even 0x0000).
    const half_sub: f64 = std.math.ldexp(@as(f64, 1.0), -134);
    try std.testing.expectEqual(@as(u16, 0x0000), llm_ref.f64ToBf16(half_sub));
    try std.testing.expectEqual(@as(u16, 0x0001), llm_ref.f64ToBf16(half_sub * 1.0001));
    try std.testing.expectEqual(@as(u16, 0x0000), llm_ref.f64ToBf16(half_sub * 0.9999));
}
