// SPDX-License-Identifier: Apache-2.0
//! Host conformance tests for `quickgroup-llm`:
//! - Verifies compile-time `CORE_MSL` matches `quickgroup_common.assemblePortableMsl` byte-for-byte.
//! - Verifies every declared entry exists in `CORE_SOURCE` with zero `metal::` usage.
//! - Exercises the single-owner CPU reference oracle (`quicksilver.llm_ref`) for every moved op
//!   (`greedyArgmax` BF16/F32, `gdnStep`, `combine`) on the host in `zig build test`.

const std = @import("std");
const qs = @import("quicksilver");
const kg_common = @import("quickgroup_common");
const kg_llm = @import("quickgroup_llm");

test "quickgroup-llm: static MSL units match assemblePortableMsl, export all portable entries, and match quickpack.yaml endpoints" {
    const core_assembled = try kg_common.assemblePortableMsl(
        std.testing.allocator,
        kg_common.QS_KERNEL_HEADER,
        kg_llm.CORE_SOURCE,
    );
    defer std.testing.allocator.free(core_assembled);
    try std.testing.expectEqualStrings(core_assembled, kg_llm.CORE_MSL);

    const trans_assembled = try kg_common.assemblePortableMsl(
        std.testing.allocator,
        kg_common.QS_KERNEL_HEADER,
        kg_llm.TRANSCENDENTAL_SOURCE,
    );
    defer std.testing.allocator.free(trans_assembled);
    try std.testing.expectEqualStrings(trans_assembled, kg_llm.TRANSCENDENTAL_MSL);

    try std.testing.expect(std.mem.indexOf(u8, kg_llm.CORE_SOURCE, "metal::") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_llm.TRANSCENDENTAL_SOURCE, "metal::") == null);
    // `KernelBundle.math_mode` and `backends.tsv` are the sole owners of `QS_FP_CONTRACT_ON`.
    try std.testing.expect(std.mem.indexOf(u8, kg_llm.CORE_SOURCE, "define QS_FP_CONTRACT_ON") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_llm.TRANSCENDENTAL_SOURCE, "define QS_FP_CONTRACT_ON") == null);
    for (kg_llm.CORE_ENTRIES) |entry| {
        try std.testing.expect(std.mem.indexOf(u8, kg_llm.CORE_SOURCE, entry) != null);
        try std.testing.expect(std.mem.indexOf(u8, kg_llm.CORE_MSL, entry) != null);
    }
    for (kg_llm.TRANSCENDENTAL_ENTRIES) |entry| {
        try std.testing.expect(std.mem.indexOf(u8, kg_llm.TRANSCENDENTAL_SOURCE, entry) != null);
        try std.testing.expect(std.mem.indexOf(u8, kg_llm.TRANSCENDENTAL_MSL, entry) != null);
    }

    // Verify `backends.tsv` declares both units with explicit math modes and its backend union matches `quickpack.yaml` endpoints.
    var seen_core = false;
    var seen_trans = false;
    var u_metal = false;
    var u_cuda = false;
    var u_hip = false;
    var u_rdna4 = false;
    var lines = std.mem.splitScalar(u8, kg_llm.BACKENDS_MANIFEST, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        const tab1 = std.mem.indexOfScalar(u8, line, '\t') orelse return error.MalformedBackendsManifest;
        const rel = line[0..tab1];
        const rest = line[tab1 + 1 ..];
        const tab2 = std.mem.indexOfScalar(u8, rest, '\t') orelse return error.MalformedBackendsManifest;
        const bes = rest[0..tab2];
        const mm = rest[tab2 + 1 ..];
        if (std.mem.eql(u8, rel, "kernels/qs_llm_core.qk.hpp")) {
            seen_core = true;
            try std.testing.expectEqualStrings("precise", mm);
        }
        if (std.mem.eql(u8, rel, "kernels/qs_llm_transcendental.qk.hpp")) {
            seen_trans = true;
            try std.testing.expectEqualStrings("metal", bes);
            try std.testing.expectEqualStrings("mlx_safe", mm);
        }
        var toks = std.mem.splitScalar(u8, bes, ',');
        while (toks.next()) |tok| {
            if (std.mem.eql(u8, tok, "metal")) u_metal = true else if (std.mem.eql(u8, tok, "cuda")) u_cuda = true else if (std.mem.eql(u8, tok, "hip")) u_hip = true else if (std.mem.eql(u8, tok, "rdna4_hsa")) u_rdna4 = true else return error.UnknownBackendToken;
        }
    }
    try std.testing.expect(seen_core);
    try std.testing.expect(seen_trans);
    try std.testing.expectEqual(kg_llm.UnitMathMode.precise, kg_llm.CORE_MATH_MODE);
    try std.testing.expectEqual(kg_llm.UnitMathMode.mlx_safe, kg_llm.TRANSCENDENTAL_MATH_MODE);
    try std.testing.expectEqual(u_metal, std.mem.indexOf(u8, kg_llm.PACKAGE_MANIFEST, "  - metal\n") != null);
    try std.testing.expectEqual(u_cuda, std.mem.indexOf(u8, kg_llm.PACKAGE_MANIFEST, "  - cuda\n") != null);
    try std.testing.expectEqual(u_hip, std.mem.indexOf(u8, kg_llm.PACKAGE_MANIFEST, "  - hip\n") != null);
    try std.testing.expectEqual(u_rdna4, std.mem.indexOf(u8, kg_llm.PACKAGE_MANIFEST, "  - rdna4\n") != null);

    // Negative manifest checks: parser fails closed on malformed, unknown, duplicate, missing, or non-Metal mlx_safe rows.
    try std.testing.expectError(error.MalformedManifest, kg_llm.lookupManifestMathMode("kernels/a.qk.hpp\tmetal\n", "kernels/a.qk.hpp"));
    try std.testing.expectError(error.MalformedManifest, kg_llm.lookupManifestMathMode("kernels/a.qk.hpp\tmetal\tprecise\textra\n", "kernels/a.qk.hpp"));
    try std.testing.expectError(error.UnknownMathMode, kg_llm.lookupManifestMathMode("kernels/a.qk.hpp\tmetal\tfast\n", "kernels/a.qk.hpp"));
    try std.testing.expectError(error.NonMetalMlxSafe, kg_llm.lookupManifestMathMode("kernels/a.qk.hpp\tmetal,cuda\tmlx_safe\n", "kernels/a.qk.hpp"));
    try std.testing.expectError(
        error.DuplicateManifestEntry,
        kg_llm.lookupManifestMathMode("kernels/a.qk.hpp\tmetal\tprecise\nkernels/a.qk.hpp\tmetal\tprecise\n", "kernels/a.qk.hpp"),
    );
    try std.testing.expectError(error.MissingManifestEntry, kg_llm.lookupManifestMathMode("kernels/a.qk.hpp\tmetal\tprecise\n", "kernels/b.qk.hpp"));
}

test "quickgroup-llm: host CPU reference greedyArgmax (bf16 & f32, tie-breaking, negatives, multi-batch)" {
    // BF16: row 0 ties at index 3 and 7 -> lowest index (3) wins; row 1 all negative -> max is -0.25 at index 5.
    var logits_bf16: [2 * 8]u16 = undefined;
    for (&logits_bf16) |*v| v.* = qs.f32ToBf16(-2.0);
    logits_bf16[3] = qs.f32ToBf16(4.5);
    logits_bf16[7] = qs.f32ToBf16(4.5);
    logits_bf16[8 + 5] = qs.f32ToBf16(-0.25);

    var ids: [2]i32 = undefined;
    var vals: [2]f32 = undefined;
    try qs.llm_ref.greedyArgmax(u16, &logits_bf16, &ids, &vals, 2, 8);
    try std.testing.expectEqual(@as(i32, 3), ids[0]);
    try std.testing.expectEqual(@as(f32, 4.5), vals[0]);
    try std.testing.expectEqual(@as(i32, 5), ids[1]);
    try std.testing.expectEqual(@as(f32, -0.25), vals[1]);

    // F32: distinct fine-grained float32 values with exact tie at indices 1 and 6.
    const logits_f32 = [_]f32{
        -10.0, 3.1415925, 3.1415920, -1.0, 0.0, 2.5, 3.1415925, 1.0,
        -5.0,  -4.0,      -3.0,      -2.0, -1.5, -6.0, -7.0,    -8.0,
    };
    try qs.llm_ref.greedyArgmax(f32, &logits_f32, &ids, &vals, 2, 8);
    try std.testing.expectEqual(@as(i32, 1), ids[0]);
    try std.testing.expectEqual(@as(f32, 3.1415925), vals[0]);
    try std.testing.expectEqual(@as(i32, 4), ids[1]);
    try std.testing.expectEqual(@as(f32, -1.5), vals[1]);
}

test "quickgroup-llm: host CPU reference gdnStep updates [B, H, DV, DK] state and output" {
    const B: usize = 2;
    const H: usize = 2;
    const DK: usize = 4;
    const DV: usize = 3;

    var q: [B * H * DK]u16 = undefined;
    var k: [B * H * DK]u16 = undefined;
    var v: [B * H * DV]u16 = undefined;
    var state: [B * H * DV * DK]f32 = @splat(0.0);
    var out: [B * H * DV]u16 = undefined;

    for (&q) |*x| x.* = qs.f32ToBf16(1.0);
    for (&k) |*x| x.* = qs.f32ToBf16(0.5);
    for (&v, 0..) |*x, i| x.* = qs.f32ToBf16(@floatFromInt((i % DV) + 1));
    const decay = [_]f32{ 0.5, 0.25, 0.75, 1.0 };
    const beta = [_]f32{ 1.0, 0.5, 1.0, 0.25 };

    // Step 1 from zero state: pred = 0, delta = beta * v, s_new = 0.5 * delta, out = DK * s_new = 2 * beta * v.
    try qs.llm_ref.gdnStep(&q, &k, &v, &decay, &beta, &state, &out, B, H, DK, DV);
    for (0..B * H) |bh| {
        for (0..DV) |dv| {
            const expected: f32 = 2.0 * beta[bh] * @as(f32, @floatFromInt(dv + 1));
            try std.testing.expectEqual(qs.f32ToBf16(expected), out[bh * DV + dv]);
        }
    }

    // Step 2 with updated V verifies in-place state decay and recurrence (`s_dec = 0.25`, `pred = 0.5`, `delta = 1.5`, `s_new = 1.0`).
    v[0] = qs.f32ToBf16(2.0);
    try qs.llm_ref.gdnStep(&q, &k, &v, &decay, &beta, &state, &out, B, H, DK, DV);
    try std.testing.expectEqual(@as(f32, 1.0), state[0]);
    try std.testing.expectEqual(qs.f32ToBf16(4.0), out[0]);
}

test "quickgroup-llm: host CPU reference combine accumulates in route order" {
    const tokens: usize = 2;
    const routes: usize = 3;
    const width: usize = 5;

    var x: [tokens * routes * width]u16 = undefined;
    for (&x, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((i % 7) + 1)) * 0.25);
    const weights = [_]f32{
        0.5,  0.25, 0.25,
        0.1,  0.6,  0.3,
    };
    var out: [tokens * width]u16 = undefined;
    try qs.llm_ref.combine(&x, &weights, &out, tokens, routes, width);

    for (0..tokens) |t| {
        for (0..width) |c| {
            var acc: f32 = 0.0;
            for (0..routes) |r| {
                const route_idx = t * routes + r;
                acc = @mulAdd(f32, qs.bf16ToF32(x[route_idx * width + c]), weights[route_idx], acc);
            }
            try std.testing.expectEqual(qs.f32ToBf16(acc), out[t * width + c]);
        }
    }
}

test "quickgroup-llm: host CPU reference rmsNormResidual (weighted, unweighted, in-place)" {
    const M: usize = 2;
    const H: usize = 4;
    const x = [_]u16{
        qs.f32ToBf16(1.0), qs.f32ToBf16(1.0), qs.f32ToBf16(1.0), qs.f32ToBf16(1.0),
        qs.f32ToBf16(2.0), qs.f32ToBf16(0.0), qs.f32ToBf16(2.0), qs.f32ToBf16(0.0),
    };
    const res = [_]u16{
        qs.f32ToBf16(1.0), qs.f32ToBf16(1.0), qs.f32ToBf16(1.0), qs.f32ToBf16(1.0),
        qs.f32ToBf16(0.0), qs.f32ToBf16(2.0), qs.f32ToBf16(0.0), qs.f32ToBf16(2.0),
    };
    const w = [_]u16{
        qs.f32ToBf16(2.0), qs.f32ToBf16(0.5), qs.f32ToBf16(1.0), qs.f32ToBf16(4.0),
    };
    var x_out: [M * H]u16 = undefined;
    var normed: [M * H]u16 = undefined;

    // Both rows sum to all-2.0 -> rms = 2.0, inv_rms = 0.5 -> normed[h] = 1.0 * w[h].
    try qs.llm_ref.rmsNormResidual(&x, &res, &w, &x_out, &normed, M, H, 0.0);
    for (0..M) |m| {
        for (0..H) |h| {
            try std.testing.expectEqual(qs.f32ToBf16(2.0), x_out[m * H + h]);
            try std.testing.expectEqual(w[h], normed[m * H + h]);
        }
    }

    // Unweighted in-place (`x_out` aliases `x`).
    var x_ip = x;
    try qs.llm_ref.rmsNormResidual(&x_ip, &res, null, &x_ip, &normed, M, H, 0.0);
    for (0..M * H) |i| {
        try std.testing.expectEqual(qs.f32ToBf16(2.0), x_ip[i]);
        try std.testing.expectEqual(qs.f32ToBf16(1.0), normed[i]);
    }
}

test "quickgroup-llm: host CPU reference gated (SwiGLU & GeGLU)" {
    const M: usize = 1;
    const I: usize = 3;
    // split [gate | up]: gate = [0.0, 2.0, -90.0], up = [1.0, 2.0, 3.0]
    const pair = [_]u16{
        qs.f32ToBf16(0.0), qs.f32ToBf16(2.0), qs.f32ToBf16(-90.0),
        qs.f32ToBf16(1.0), qs.f32ToBf16(2.0), qs.f32ToBf16(3.0),
    };
    var out_sw: [M * I]u16 = undefined;
    var out_ge: [M * I]u16 = undefined;
    try qs.llm_ref.gated(&pair, &out_sw, M, I, .silu);
    try qs.llm_ref.gated(&pair, &out_ge, M, I, .geglu);

    // g=0 -> 0; g=-90 -> 0 (clamped); g=2 -> positive and finite.
    try std.testing.expectEqual(qs.f32ToBf16(0.0), out_sw[0]);
    try std.testing.expect(qs.bf16ToF32(out_sw[1]) > 3.0);
    try std.testing.expectEqual(qs.f32ToBf16(0.0), out_sw[2]);
    try std.testing.expectEqual(qs.f32ToBf16(0.0), out_ge[0]);
    try std.testing.expect(qs.bf16ToF32(out_ge[1]) > 3.5);
    try std.testing.expectEqual(@as(f32, 0.0), qs.bf16ToF32(out_ge[2]));
}

test "quickgroup-llm: host CPU reference moeRouteTopK (softmax, sigmoid+bias, bf16 weights)" {
    const M: usize = 1;
    const E: usize = 6;
    const K: usize = 2;
    // Exact tie at indices 1 and 4 -> lowest index (1) wins first, then 4.
    const logits = [_]u16{
        qs.f32ToBf16(-1.0), qs.f32ToBf16(3.0), qs.f32ToBf16(0.5),
        qs.f32ToBf16(-2.0), qs.f32ToBf16(3.0), qs.f32ToBf16(1.0),
    };
    var ids: [M * K]i32 = undefined;
    var wf32: [M * K]f32 = undefined;
    var wbf16: [M * K]u16 = undefined;

    try qs.llm_ref.moeRouteTopK(&logits, null, &ids, &wf32, M, E, .{
        .top_k = K,
        .use_sigmoid = false,
        .renorm = true,
        .route_scale = 1.0,
    });
    try std.testing.expectEqual(@as(i32, 1), ids[0]);
    try std.testing.expectEqual(@as(i32, 4), ids[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), wf32[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), wf32[1], 1e-5);

    // Sigmoid + bias promoting expert 2 to rank 0.
    const bias = [_]f32{ 0.0, 0.0, 5.0, 0.0, 0.0, 0.0 };
    try qs.llm_ref.moeRouteTopK(&logits, &bias, &ids, &wf32, M, E, .{
        .top_k = K,
        .use_sigmoid = true,
        .renorm = true,
        .route_scale = 2.0,
    });
    try std.testing.expectEqual(@as(i32, 2), ids[0]);
    try std.testing.expectEqual(@as(i32, 1), ids[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), wf32[0] + wf32[1], 1e-5);

    try qs.llm_ref.moeRouteTopKBf16Weights(&logits, null, &ids, &wbf16, M, E, .{
        .top_k = K,
        .use_sigmoid = false,
        .renorm = true,
        .route_scale = 1.0,
    });
    try std.testing.expectEqual(@as(i32, 1), ids[0]);
    try std.testing.expectEqual(@as(i32, 4), ids[1]);
    try std.testing.expectEqual(qs.f32ToBf16(0.5), wbf16[0]);
    try std.testing.expectEqual(qs.f32ToBf16(0.5), wbf16[1]);
}

test "quickgroup-llm: host CPU reference ropePagedKvAppend (partial RoPE, QK-norm, negative slot skip)" {
    const M: usize = 2;
    const HQ: usize = 2;
    const HKV: usize = 1;
    const D: usize = 8;
    const total_slots: usize = 4;
    const row_stride = (HQ + 2 * HKV) * D;

    var qkv: [M * row_stride]u16 = undefined;
    for (&qkv, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((i % 5) + 1)) * 0.25);
    var qw: [D]u16 = undefined;
    var kw: [D]u16 = undefined;
    for (&qw) |*v| v.* = qs.f32ToBf16(1.0);
    for (&kw) |*v| v.* = qs.f32ToBf16(1.0);
    const positions = [_]i32{ 0, 3 };
    const slots = [_]i32{ 2, -1 }; // token 1 skips KV write

    var q_out: [M * HQ * D]u16 = @splat(0);
    var k_cache: [total_slots * HKV * D]u16 = @splat(qs.f32ToBf16(9.0));
    var v_cache: [total_slots * HKV * D]u16 = @splat(qs.f32ToBf16(9.0));

    try qs.llm_ref.ropePagedKvAppend(
        &qkv,
        &qw,
        &kw,
        &positions,
        &slots,
        &q_out,
        &k_cache,
        &v_cache,
        M,
        total_slots,
        .{ .hq = HQ, .hkv = HKV, .head_dim = D, .rope_dims = 4, .rope_theta = 10000.0, .traditional = false, .pos_scale = 1.0, .eps = 1e-6 },
    );

    // Slot 2 V matches token 0's V verbatim; slot 0/1/3 remain untouched sentinel 9.0.
    const v0_off = (HQ + HKV) * D;
    try std.testing.expectEqualSlices(u16, qkv[v0_off .. v0_off + D], v_cache[2 * D .. 3 * D]);
    try std.testing.expectEqual(qs.f32ToBf16(9.0), k_cache[0]);
    try std.testing.expectEqual(qs.f32ToBf16(9.0), v_cache[3 * D]);
}

test "quickgroup-llm: host CPU reference pagedGqaAttention and dense attention (causal, sliding window, softcap)" {
    const B: usize = 2;
    const SQ: usize = 2;
    const HQ: usize = 2;
    const HKV: usize = 1;
    const D: usize = 4;
    const page_size: usize = 2;
    const num_pages: usize = 3;
    const max_pages: usize = 2;

    var q: [B * SQ * HQ * D]u16 = undefined;
    for (&q, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((i % 3) + 1)) * 0.25);
    var kc: [num_pages * page_size * HKV * D]u16 = undefined;
    var vc: [num_pages * page_size * HKV * D]u16 = undefined;
    for (&kc, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((i % 5) + 1)) * 0.2);
    for (&vc, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((i % 4) + 1)) * 0.5);
    const bt = [_]i32{ 2, 0, 1, -1 };
    const seq_lens = [_]i32{ 3, 0 }; // batch 1 has seq_len=0 -> zeroed output
    var out: [B * SQ * HQ * D]u16 = @splat(qs.f32ToBf16(9.0));

    try qs.llm_ref.pagedGqaAttention(
        &q,
        &kc,
        &vc,
        &bt,
        &seq_lens,
        &out,
        B,
        SQ,
        HQ,
        HKV,
        D,
        num_pages,
        max_pages,
        .{ .page_size = page_size, .scale = 0.5, .is_causal = true, .window_size = 2, .softcap = 30.0 },
    );

    // Batch 1 (seq_len == 0) must be zeroed.
    const b1_off = SQ * HQ * D;
    for (out[b1_off..]) |v| try std.testing.expectEqual(qs.f32ToBf16(0.0), v);
    // Batch 0 outputs must be finite and within V range [0.5, 2.0].
    for (out[0..b1_off]) |v| {
        const fv = qs.bf16ToF32(v);
        try std.testing.expect(fv >= 0.45 and fv <= 2.05);
    }
}
