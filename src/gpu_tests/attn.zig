// SPDX-License-Identifier: Apache-2.0
//! Live Apple Silicon Metal 4.0 NAX GPU tests for `quickgroup-attn` (BF16 sub-lane).
//! Covers:
//!   1. Dense NAX BF16 SDPA (`DK/DV in {(128,128) wn=1|2, (192,128) wn=1|2, (256,256) wn=2}`,
//!      causal, sliding window, learned sinks, non-causal `kL < qL`, 2-pass bit-exact handoff,
//!      and planted-control failure).
//!   2. Lane BF16 `D=256` split-KV (`partial` + `tail` + `lane_merge`), strided KV cache,
//!      branching verify tree, `W=16` vs `W=1` bit-exact 0-ULP row invariance, and planted control.
//!   3. QKV Packed-Page affine 4/8-bit KV attention (`D in {128, 256}`, `BITS in {4, 8}`, `GS=64`,
//!      `nsplit=4` + `split_merge`) and `next_head` planted control.

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_support").test_operands;
const attn = @import("quickgroup_attn");
const bf16 = attn.bf16;
const int8 = attn.int8;
const shared = attn.shared;
const common = @import("qs_test_support").gpu_common;

fn fillBf16PseudoRandom(rng: *test_operands.Rng, dst_u16: []u16, dst_f32: []f32, scale: f32) void {
    for (dst_u16, dst_f32) |*u, *f| {
        const raw = rng.nextUnitF32() * scale;
        const b = qs.f32ToBf16(raw);
        u.* = b;
        f.* = qs.bf16ToF32(b);
    }
}

/// Plants a dominant key spike on `dim_off..dim_off+32` so `dot(q_row, k_row) / sqrt(dk)` hits
/// `target_logit` with a distinct `v_val` on `v_row[dim_off..dim_off+32]`.
/// Combined with a competing secondary peak (opposite-sign `v_val`), this makes the f64 parity
/// checks sensitive to a single dropped key (e.g. `key + 1 < n`) and to modest `qk_scale` errors.
fn plantDominantKey(
    q_u16: []u16,
    q_f32: []f32,
    k_u16: []u16,
    k_f32: []f32,
    v_u16: []u16,
    v_f32: []f32,
    dk: usize,
    dim_off: usize,
    target_logit: f32,
    v_val: f32,
) void {
    const span: usize = 32;
    std.debug.assert(dim_off + span <= dk);
    const q_amp: f32 = 2.0;
    const k_amp_raw: f32 = target_logit * @sqrt(@as(f32, @floatFromInt(dk))) / (@as(f32, @floatFromInt(span)) * q_amp);
    const qb = qs.f32ToBf16(q_amp);
    const qf = qs.bf16ToF32(qb);
    const kb = qs.f32ToBf16(k_amp_raw);
    const kf = qs.bf16ToF32(kb);
    const vb = qs.f32ToBf16(v_val);
    const vf = qs.bf16ToF32(vb);
    for (dim_off..dim_off + span) |c| {
        q_u16[c] = qb;
        q_f32[c] = qf;
        k_u16[c] = kb;
        k_f32[c] = kf;
        v_u16[c] = vb;
        v_f32[c] = vf;
    }
}

fn quantizeAffineGroup64(
    allocator: std.mem.Allocator,
    src_f32: []const f32,
    hkv: usize,
    tk: usize,
    dk: usize,
    bits: u32,
) !struct {
    packed_u32: []u32,
    scales_u16: []u16,
    biases_u16: []u16,
    dequant_f32: []f32,
} {
    const gs: usize = 64;
    const ng = dk / gs;
    const vals_per_word: usize = 32 / @as(usize, bits);
    const words_per_row = dk / vals_per_word;
    const qmax: f32 = if (bits == 4) 15.0 else 255.0;
    const mask: u32 = if (bits == 4) 0xF else 0xFF;

    const packed_u32 = try allocator.alloc(u32, hkv * tk * words_per_row);
    errdefer allocator.free(packed_u32);
    @memset(packed_u32, 0);
    const scales_u16 = try allocator.alloc(u16, hkv * tk * ng);
    errdefer allocator.free(scales_u16);
    const biases_u16 = try allocator.alloc(u16, hkv * tk * ng);
    errdefer allocator.free(biases_u16);
    const dequant_f32 = try allocator.alloc(f32, hkv * tk * dk);
    errdefer allocator.free(dequant_f32);

    for (0..hkv) |hk| {
        for (0..tk) |t| {
            const row = src_f32[(hk * tk + t) * dk ..][0..dk];
            const dq_row = dequant_f32[(hk * tk + t) * dk ..][0..dk];
            const pk_row = packed_u32[(hk * tk + t) * words_per_row ..][0..words_per_row];
            for (0..ng) |g| {
                const gslice = row[g * gs ..][0..gs];
                var mn: f32 = gslice[0];
                var mx: f32 = gslice[0];
                for (gslice[1..]) |val| {
                    mn = @min(mn, val);
                    mx = @max(mx, val);
                }
                const sc_raw: f32 = if (mx > mn) (mx - mn) / qmax else 1.0 / qmax;
                const sc_b = qs.f32ToBf16(sc_raw);
                const bi_b = qs.f32ToBf16(mn);
                const sc = qs.bf16ToF32(sc_b);
                const bi = qs.bf16ToF32(bi_b);
                scales_u16[(hk * tk + t) * ng + g] = sc_b;
                biases_u16[(hk * tk + t) * ng + g] = bi_b;
                for (0..gs) |j| {
                    const idx = g * gs + j;
                    const qf = @round(std.math.clamp((gslice[j] - bi) / sc, 0.0, qmax));
                    const qi: u32 = @intFromFloat(qf);
                    const wi = idx / vals_per_word;
                    const sh: u5 = @intCast((idx % vals_per_word) * @as(usize, bits));
                    pk_row[wi] |= (qi & mask) << sh;
                    dq_row[idx] = qs.bf16ToF32(qs.f32ToBf16(@as(f32, @floatFromInt(qi)) * sc + bi));
                }
            }
        }
    }

    return .{
        .packed_u32 = packed_u32,
        .scales_u16 = scales_u16,
        .biases_u16 = biases_u16,
        .dequant_f32 = dequant_f32,
    };
}

test "gpu: quickgroup-attn BF16 dense NAX SDPA f64 parity + 2-pass bit-exact handoff + non-causal kL<qL" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    try common.requireNax(ctx.dev.info, "quickgroup-attn BF16 dense NAX SDPA");

    const Case = struct {
        name: []const u8,
        h: usize,
        hkv: usize,
        ql: usize,
        kl: usize,
        dk: usize,
        dv: usize,
        causal: bool,
        window: u32,
        use_sinks: bool,
        wn_override: ?u32,
        check_two_pass: bool,
    };
    const cases = [_]Case{
        .{ .name = "dk128_dv128_wn1_win_sinks", .h = 8, .hkv = 2, .ql = 80, .kl = 192, .dk = 128, .dv = 128, .causal = true, .window = 128, .use_sinks = true, .wn_override = 1, .check_two_pass = false },
        .{ .name = "dk128_dv128_wn2_sinks", .h = 8, .hkv = 2, .ql = 48, .kl = 128, .dk = 128, .dv = 128, .causal = true, .window = 0, .use_sinks = true, .wn_override = 2, .check_two_pass = false },
        .{ .name = "dk192_dv128_wn1", .h = 8, .hkv = 2, .ql = 72, .kl = 160, .dk = 192, .dv = 128, .causal = true, .window = 0, .use_sinks = false, .wn_override = 1, .check_two_pass = false },
        .{ .name = "dk192_dv128_wn2_win_sinks", .h = 8, .hkv = 2, .ql = 50, .kl = 140, .dk = 192, .dv = 128, .causal = true, .window = 64, .use_sinks = true, .wn_override = 2, .check_two_pass = false },
        .{ .name = "dk256_dv256_wn2_twopass", .h = 8, .hkv = 2, .ql = 48, .kl = 256, .dk = 256, .dv = 256, .causal = true, .window = 0, .use_sinks = true, .wn_override = 2, .check_two_pass = true },
        .{ .name = "dk128_dv128_noncausal_kl_lt_ql", .h = 4, .hkv = 2, .ql = 64, .kl = 40, .dk = 128, .dv = 128, .causal = false, .window = 0, .use_sinks = false, .wn_override = 1, .check_two_pass = false },
    };

    var rng = test_operands.Rng.init(0xA77E_0001);
    for (cases, 0..) |c, ci| {
        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0xA77E_1000 + @as(u64, ci) * 16 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .B = 1 }, .{ .one = &.{.B} });
        const q_n = c.h * c.ql * c.dk;
        const k_n = c.hkv * c.kl * c.dk;
        const v_n = c.hkv * c.kl * c.dv;
        const o_n = c.h * c.ql * c.dv;

        const q_u16 = try allocator.alloc(u16, q_n);
        defer allocator.free(q_u16);
        const k_u16 = try allocator.alloc(u16, k_n);
        defer allocator.free(k_u16);
        const v_u16 = try allocator.alloc(u16, v_n);
        defer allocator.free(v_u16);
        const q_f32 = try allocator.alloc(f32, q_n);
        defer allocator.free(q_f32);
        const k_f32 = try allocator.alloc(f32, k_n);
        defer allocator.free(k_f32);
        const v_f32 = try allocator.alloc(f32, v_n);
        defer allocator.free(v_f32);
        fillBf16PseudoRandom(&rng, q_u16, q_f32, 0.8);
        fillBf16PseudoRandom(&rng, k_u16, k_f32, 0.8);
        fillBf16PseudoRandom(&rng, v_u16, v_f32, 0.8);

        // Plant dominant last-valid and early-valid keys on the final query row of each KV group
        // so f64 parity catches a dropped boundary key or scale error.
        const gqa_dense = c.h / c.hkv;
        const q_last = c.ql - 1;
        const k_last = c.kl - 1;
        const k_early: usize = if (c.causal and c.window > 0 and k_last + 1 > c.window) (k_last + 1 - c.window) else 0;
        for (0..c.hkv) |hk| {
            const hi = hk * gqa_dense;
            const qr_off = (hi * c.ql + q_last) * c.dk;
            const kl_off_k = (hk * c.kl + k_last) * c.dk;
            const kl_off_v = (hk * c.kl + k_last) * c.dv;
            const v_sign: f32 = if (hk % 2 == 0) 1.5 else -1.5;
            if (k_early != k_last) {
                const ke_off_k = (hk * c.kl + k_early) * c.dk;
                const ke_off_v = (hk * c.kl + k_early) * c.dv;
                plantDominantKey(
                    q_u16[qr_off..][0..c.dk],
                    q_f32[qr_off..][0..c.dk],
                    k_u16[ke_off_k..][0..c.dk],
                    k_f32[ke_off_k..][0..c.dk],
                    v_u16[ke_off_v..][0..c.dv],
                    v_f32[ke_off_v..][0..c.dv],
                    c.dk,
                    0,
                    5.5,
                    -v_sign,
                );
            }
            plantDominantKey(
                q_u16[qr_off..][0..c.dk],
                q_f32[qr_off..][0..c.dk],
                k_u16[kl_off_k..][0..c.dk],
                k_f32[kl_off_k..][0..c.dk],
                v_u16[kl_off_v..][0..c.dv],
                v_f32[kl_off_v..][0..c.dv],
                c.dk,
                0,
                8.0,
                v_sign,
            );
        }

        const q_op = try case.input("q", .bfloat16, &.{ 1, @intCast(c.h), @intCast(c.ql), @intCast(c.dk) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = q_u16 },
        });
        const k_op = try case.input("k", .bfloat16, &.{ 1, @intCast(c.hkv), @intCast(c.kl), @intCast(c.dk) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = k_u16 },
        });
        const v_op = try case.input("v", .bfloat16, &.{ 1, @intCast(c.hkv), @intCast(c.kl), @intCast(c.dv) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = v_u16 },
        });
        const out_op = try case.output("out", .bfloat16, &.{ 1, @intCast(c.h), @intCast(c.ql), @intCast(c.dv) }, .{
            .layout = .packed_no_contract,
        });

        var sinks_f32_opt: ?[]f32 = null;
        defer if (sinks_f32_opt) |s| allocator.free(s);
        const sinks_t_opt: ?qs.Tensor = if (c.use_sinks) blk: {
            const su = try allocator.alloc(u16, c.h);
            defer allocator.free(su);
            const sf = try allocator.alloc(f32, c.h);
            fillBf16PseudoRandom(&rng, su, sf, 1.5);
            sinks_f32_opt = sf;
            const st = try case.input("sinks", .bfloat16, &.{@intCast(c.h)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = su },
            });
            break :blk st.tensor;
        } else null;

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.dk)));
        const out_ref = try allocator.alloc(f64, o_n);
        defer allocator.free(out_ref);
        const out_bound = try allocator.alloc(f64, o_n);
        defer allocator.free(out_bound);
        try shared.refDenseSdpaF64(
            allocator,
            q_f32,
            k_f32,
            v_f32,
            sinks_f32_opt,
            c.h,
            c.hkv,
            c.ql,
            c.kl,
            c.dk,
            c.dv,
            @as(f64, scale),
            c.causal,
            c.window,
            out_ref,
            out_bound,
        );

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try bf16.denseNaxSdpaPass(ctx.dev, &ctx.pipelines, &enc, q_op.tensor, k_op.tensor, v_op.tensor, out_op.tensor, .{
                .scale = scale,
                .causal = c.causal,
                .window = c.window,
                .sinks = sinks_t_opt,
                .wn_override = c.wn_override,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const got_u16 = try out_op.logical(u16);
        for (got_u16, out_ref, out_bound) |gu, ref_v, bnd| {
            const gv: f64 = @as(f64, qs.bf16ToF32(gu));
            const diff = @abs(gv - ref_v);
            if (diff > bnd * 1.5 + 1e-3) {
                std.debug.print("[attn dense {s}] FAIL diff={d:.6} > bound={d:.6} (got={d:.6}, ref={d:.6})\n", .{
                    c.name, diff, bnd, gv, ref_v,
                });
                return error.ParityMismatch;
            }
        }
        try out_op.checkPads();
        out_op.checked = true;

        // Verify 2-pass key-range handoff is bit-exact 0-ULP vs single pass.
        if (c.check_two_pass) {
            const wn: u32 = c.wn_override orelse 2;
            const bq: u32 = 16 * (4 / wn);
            const nq: u32 = shared.ceilDiv(@intCast(c.ql), bq);
            const nk: u32 = shared.ceilDiv(@intCast(c.kl), shared.DENSE_BK);
            const mid: u32 = nk / 2;

            const state_op = try case.scratch("state", .float32, &.{ 1, @intCast(c.h), @intCast(nq * bq), @intCast(c.dv + 2) }, .{
                .layout = .packed_no_contract,
            });
            const out2_op = try case.output("out2", .bfloat16, &.{ 1, @intCast(c.h), @intCast(c.ql), @intCast(c.dv) }, .{
                .layout = .packed_no_contract,
            });

            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try bf16.denseNaxSdpaPass(ctx.dev, &ctx.pipelines, &enc, q_op.tensor, k_op.tensor, v_op.tensor, out2_op.tensor, .{
                    .scale = scale,
                    .causal = c.causal,
                    .window = c.window,
                    .sinks = sinks_t_opt,
                    .wn_override = c.wn_override,
                    .kb_begin = 0,
                    .kb_end = mid,
                    .first_pass = true,
                    .last_pass = false,
                    .state_out = state_op.tensor,
                });
                enc.memoryBarrierBuffers();
                try bf16.denseNaxSdpaPass(ctx.dev, &ctx.pipelines, &enc, q_op.tensor, k_op.tensor, v_op.tensor, out2_op.tensor, .{
                    .scale = scale,
                    .causal = c.causal,
                    .window = c.window,
                    .sinks = sinks_t_opt,
                    .wn_override = c.wn_override,
                    .kb_begin = mid,
                    .kb_end = nk,
                    .first_pass = false,
                    .last_pass = true,
                    .state_in = state_op.tensor,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }

            try out2_op.expectEqual(u16, got_u16);

            // Planted control: perturbing one key row inside the active causal window must break parity.
            k_u16[0] ^= 0x3F80;
            const k_bad_op = try case.input("k_bad", .bfloat16, &.{ 1, @intCast(c.hkv), @intCast(c.kl), @intCast(c.dk) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = k_u16 },
            });
            const out_bad_op = try case.output("out_bad", .bfloat16, &.{ 1, @intCast(c.h), @intCast(c.ql), @intCast(c.dv) }, .{
                .layout = .packed_no_contract,
            });
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try bf16.denseNaxSdpaPass(ctx.dev, &ctx.pipelines, &enc, q_op.tensor, k_bad_op.tensor, v_op.tensor, out_bad_op.tensor, .{
                    .scale = scale,
                    .causal = c.causal,
                    .window = c.window,
                    .sinks = sinks_t_opt,
                    .wn_override = c.wn_override,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expect(!std.mem.eql(u16, got_u16, try out_bad_op.logical(u16)));
            try out_bad_op.checkPads();
            out_bad_op.checked = true;
        }
        try case.finish();
    }
}

test "gpu: quickgroup-attn BF16 lane D=256 split-KV strided chain + verify tree + W=16 vs W=1 row invariance" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    try common.requireNax(ctx.dev.info, "quickgroup-attn BF16 lane D=256");

    var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0xA77E_2000 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .B = 1, .W1 = 1 }, .{ .one = &.{ .B, .W1 }, .equal = &.{.{ .B, .W1 }} });

    const h: usize = 8;
    const hkv: usize = 2;
    const gqa: usize = h / hkv;
    const d: usize = 256;
    const committed: u32 = 580; // > CK=512 and non-multiple of TK=64 -> exercises partial + tail + merge
    const w: usize = 16;
    const max_depth: u32 = 7;
    const n_slots: usize = committed + w + 8;
    const row_stride: usize = d + 64; // non-contiguous KV stride proves strided indexing

    var rng = test_operands.Rng.init(0xA77E_0002);
    const q_u16 = try allocator.alloc(u16, h * w * d);
    defer allocator.free(q_u16);
    const q_f32 = try allocator.alloc(f32, h * w * d);
    defer allocator.free(q_f32);
    fillBf16PseudoRandom(&rng, q_u16, q_f32, 0.7);

    const k_packed_u16 = try allocator.alloc(u16, hkv * n_slots * d);
    defer allocator.free(k_packed_u16);
    const k_packed_f32 = try allocator.alloc(f32, hkv * n_slots * d);
    defer allocator.free(k_packed_f32);
    const v_packed_u16 = try allocator.alloc(u16, hkv * n_slots * d);
    defer allocator.free(v_packed_u16);
    const v_packed_f32 = try allocator.alloc(f32, hkv * n_slots * d);
    defer allocator.free(v_packed_f32);
    fillBf16PseudoRandom(&rng, k_packed_u16, k_packed_f32, 0.7);
    fillBf16PseudoRandom(&rng, v_packed_u16, v_packed_f32, 0.7);

    // Build a non-trivial branching verify tree for W=16 nodes (depths 0..7) before planting
    // dominant keys so each target verify-tree leaf key (`n - 1`) carries strong softmax mass.
    const maxd_cols: usize = @as(usize, max_depth) + 1;
    var paths_i32: [w * maxd_cols]i32 = @splat(0);
    var depths_i32: [w]i32 = undefined;
    for (0..w) |node| {
        const dep: usize = node % maxd_cols;
        depths_i32[node] = @intCast(dep);
        for (0..dep + 1) |lvl| {
            // Relative physical slot offset from `committed` (resolved by TreePathResolver as `committed + paths[...]`).
            paths_i32[node * maxd_cols + lvl] = @intCast((node + lvl * 3) % w);
        }
    }

    // Plant competing dominant keys on orthogonal 32-dim subspaces for shallow (`node=0`, leaf=580)
    // and deep (`node=7`, leaf=592) verify-tree nodes so f64 parity catches dropped last keys
    // (e.g. `key + 1 < n` in `lane_tail`) and `+5%` `qk_scale` errors across both `partial` and `tail`.
    const leaf0_slot: usize = @as(usize, committed) + @as(usize, @intCast(paths_i32[0]));
    const leaf7_slot: usize = @as(usize, committed) + @as(usize, @intCast(paths_i32[7 * maxd_cols + 7]));
    for (0..hkv) |hk| {
        const hi = hk * gqa;
        const v_sign: f32 = if (hk % 2 == 0) 1.5 else -1.5;
        const q0_off = (hi * w + 0) * d;
        const kp_off = (hk * n_slots + 7) * d; // inside first CK=512 partial chunk
        const kl0_off = (hk * n_slots + leaf0_slot) * d;
        plantDominantKey(q_u16[q0_off..][0..d], q_f32[q0_off..][0..d], k_packed_u16[kp_off..][0..d], k_packed_f32[kp_off..][0..d], v_packed_u16[kp_off..][0..d], v_packed_f32[kp_off..][0..d], d, 0, 5.5, -v_sign);
        plantDominantKey(q_u16[q0_off..][0..d], q_f32[q0_off..][0..d], k_packed_u16[kl0_off..][0..d], k_packed_f32[kl0_off..][0..d], v_packed_u16[kl0_off..][0..d], v_packed_f32[kl0_off..][0..d], d, 0, 8.0, v_sign);

        const q7_off = (hi * w + 7) * d;
        const kt_off = (hk * n_slots + 515) * d; // inside tail chunk `[512..committed)`
        const kl7_off = (hk * n_slots + leaf7_slot) * d;
        plantDominantKey(q_u16[q7_off..][0..d], q_f32[q7_off..][0..d], k_packed_u16[kt_off..][0..d], k_packed_f32[kt_off..][0..d], v_packed_u16[kt_off..][0..d], v_packed_f32[kt_off..][0..d], d, 32, 5.5, -v_sign);
        plantDominantKey(q_u16[q7_off..][0..d], q_f32[q7_off..][0..d], k_packed_u16[kl7_off..][0..d], k_packed_f32[kl7_off..][0..d], v_packed_u16[kl7_off..][0..d], v_packed_f32[kl7_off..][0..d], d, 32, 8.0, v_sign);
    }

    const q_op = try case.input("q", .bfloat16, &.{ 1, @intCast(h), @intCast(w), @intCast(d) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = q_u16 },
    });

    // Build strided KV backing storage with NaN guard padding in stride gaps.
    const kb_host = try allocator.alloc(u16, hkv * n_slots * row_stride);
    defer allocator.free(kb_host);
    const vb_host = try allocator.alloc(u16, hkv * n_slots * row_stride);
    defer allocator.free(vb_host);
    @memset(kb_host, 0x7E00);
    @memset(vb_host, 0x7E00);
    for (0..hkv) |hk| {
        for (0..n_slots) |s| {
            const src_off = (hk * n_slots + s) * d;
            const dst_off = (hk * n_slots + s) * row_stride;
            @memcpy(kb_host[dst_off..][0..d], k_packed_u16[src_off..][0..d]);
            @memcpy(vb_host[dst_off..][0..d], v_packed_u16[src_off..][0..d]);
        }
    }
    const k_backing = try case.input("k_backing", .bfloat16, &.{ 1, @intCast(hkv), @intCast(n_slots), @intCast(row_stride) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = kb_host },
    });
    const v_backing = try case.input("v_backing", .bfloat16, &.{ 1, @intCast(hkv), @intCast(n_slots), @intCast(row_stride) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = vb_host },
    });
    var k_t = k_backing.tensor;
    k_t.shape = .{ 1, @intCast(hkv), @intCast(n_slots), @intCast(d), 0, 0, 0, 0 };
    k_t.strides = .{ @intCast(hkv * n_slots * row_stride), @intCast(n_slots * row_stride), @intCast(row_stride), 1, 0, 0, 0, 0 };
    var v_t = v_backing.tensor;
    v_t.shape = k_t.shape;
    v_t.strides = k_t.strides;

    const paths_op = try case.indices("paths", &.{ @intCast(w), @intCast(maxd_cols) }, .{
        .lo = 0,
        .hi = @intCast(w),
        .layout = .packed_no_contract,
        .map = .{ .literal = &paths_i32 },
    });
    const depths_op = try case.indices("depths", &.{@intCast(w)}, .{
        .lo = 0,
        .hi = @intCast(maxd_cols),
        .layout = .packed_no_contract,
        .map = .{ .literal = &depths_i32 },
    });

    const out_op = try case.output("out", .bfloat16, &.{ 1, @intCast(h), @intCast(w), @intCast(d) }, .{
        .layout = .packed_no_contract,
    });
    const geo = try bf16.computeLaneGeometry(h, hkv, w, committed, max_depth);
    const a_rows = @as(usize, geo.hkv) * @max(@as(usize, geo.ca), 1) * geo.rpa;
    const b_rows = @as(usize, geo.hkv) * geo.ncb * geo.w * 16;
    const scratch: bf16.LaneScratch = .{
        .poa = (try case.scratch("poa", .float32, &.{@intCast(a_rows * d)}, .{ .layout = .packed_no_contract })).tensor,
        .pma = (try case.scratch("pma", .float32, &.{@intCast(a_rows)}, .{ .layout = .packed_no_contract })).tensor,
        .pla = (try case.scratch("pla", .float32, &.{@intCast(a_rows)}, .{ .layout = .packed_no_contract })).tensor,
        .pob = (try case.scratch("pob", .float32, &.{@intCast(b_rows * d)}, .{ .layout = .packed_no_contract })).tensor,
        .pmb = (try case.scratch("pmb", .float32, &.{@intCast(b_rows)}, .{ .layout = .packed_no_contract })).tensor,
        .plb = (try case.scratch("plb", .float32, &.{@intCast(b_rows)}, .{ .layout = .packed_no_contract })).tensor,
    };

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try bf16.laneAttnSdpaD256(ctx.dev, &ctx.pipelines, &enc, q_op.tensor, k_t, v_t, paths_op.tensor, depths_op.tensor, out_op.tensor, scratch, committed, max_depth, scale);
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Validate every (head, node) row against float64 reference.
    const got_u16 = try out_op.logical(u16);
    const ref_row = try allocator.alloc(f64, d);
    defer allocator.free(ref_row);
    const bnd_row = try allocator.alloc(f64, d);
    defer allocator.free(bnd_row);
    var key_list: std.ArrayList(usize) = .empty;
    defer key_list.deinit(allocator);

    for (0..h) |hi| {
        const hk = hi / gqa;
        const kh = k_packed_f32[hk * n_slots * d ..][0 .. n_slots * d];
        const vh = v_packed_f32[hk * n_slots * d ..][0 .. n_slots * d];
        for (0..w) |node| {
            key_list.clearRetainingCapacity();
            for (0..committed) |j| try key_list.append(allocator, j);
            const dep: usize = @intCast(depths_i32[node]);
            for (0..dep + 1) |lvl| {
                try key_list.append(allocator, @as(usize, committed) + @as(usize, @intCast(paths_i32[node * maxd_cols + lvl])));
            }
            const qr = q_f32[(hi * w + node) * d ..][0..d];
            try shared.refLaneRowF64(allocator, qr, kh, vh, d, key_list.items, @as(f64, scale), ref_row, bnd_row);
            const gr = got_u16[(hi * w + node) * d ..][0..d];
            for (gr, ref_row, bnd_row) |gu, rv, bv| {
                const gv: f64 = @as(f64, qs.bf16ToF32(gu));
                const diff = @abs(gv - rv);
                if (diff > bv * 1.5 + 1e-3) {
                    std.debug.print("[attn lane h={d} node={d}] FAIL diff={d:.6} > bound={d:.6}\n", .{ hi, node, diff, bv });
                    return error.ParityMismatch;
                }
            }
        }
    }
    try out_op.checkPads();
    out_op.checked = true;

    // Batch-invariance check: run node 0 alone (W=1) and assert bit-exact 0-ULP match with W=16 row 0.
    const q1_u16 = try allocator.alloc(u16, h * d);
    defer allocator.free(q1_u16);
    for (0..h) |hi| {
        @memcpy(q1_u16[hi * d ..][0..d], q_u16[(hi * w + 0) * d ..][0..d]);
    }
    const q1_op = try case.input("q1", .bfloat16, &.{ 1, @intCast(h), 1, @intCast(d) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = q1_u16 },
    });
    const p1_op = try case.indices("p1", &.{ 1, @intCast(maxd_cols) }, .{
        .lo = 0,
        .hi = @intCast(w),
        .layout = .packed_no_contract,
        .map = .{ .literal = paths_i32[0..maxd_cols] },
    });
    const d1_vals = [_]i32{depths_i32[0]};
    const d1_op = try case.indices("d1", &.{1}, .{
        .lo = 0,
        .hi = @intCast(maxd_cols),
        .layout = .packed_no_contract,
        .map = .{ .literal = &d1_vals },
    });
    const o1_op = try case.output("o1", .bfloat16, &.{ 1, @intCast(h), 1, @intCast(d) }, .{
        .layout = .packed_no_contract,
    });

    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try bf16.laneAttnSdpaD256(ctx.dev, &ctx.pipelines, &enc, q1_op.tensor, k_t, v_t, p1_op.tensor, d1_op.tensor, o1_op.tensor, scratch, committed, max_depth, scale);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const o1_u16 = try o1_op.logical(u16);
    for (0..h) |hi| {
        try std.testing.expectEqualSlices(u16, got_u16[(hi * w + 0) * d ..][0..d], o1_u16[hi * d ..][0..d]);
    }
    try o1_op.checkPads();
    o1_op.checked = true;

    // Planted control: corrupting the verify-tree slot for node 0 must change node 0's output.
    const slot0: usize = @as(usize, committed) + @as(usize, @intCast(paths_i32[0]));
    vb_host[slot0 * row_stride] ^= 0x3F80;
    const v_backing_bad = try case.input("v_backing_bad", .bfloat16, &.{ 1, @intCast(hkv), @intCast(n_slots), @intCast(row_stride) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = vb_host },
    });
    var v_bad_t = v_backing_bad.tensor;
    v_bad_t.shape = k_t.shape;
    v_bad_t.strides = k_t.strides;
    const o1_bad_op = try case.output("o1_bad", .bfloat16, &.{ 1, @intCast(h), 1, @intCast(d) }, .{
        .layout = .packed_no_contract,
    });
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try bf16.laneAttnSdpaD256(ctx.dev, &ctx.pipelines, &enc, q1_op.tensor, k_t, v_bad_t, p1_op.tensor, d1_op.tensor, o1_bad_op.tensor, scratch, committed, max_depth, scale);
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expect(!std.mem.eql(u16, o1_u16[0..d], (try o1_bad_op.logical(u16))[0..d]));
    try o1_bad_op.checkPads();
    o1_bad_op.checked = true;
    try case.finish();
}

test "gpu: quickgroup-attn BF16 QKV packed-page affine 4/8-bit KV f64 parity + planted control" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    try common.requireNax(ctx.dev.info, "quickgroup-attn BF16 QKV packed-page");

    const Case = struct { dk: usize, bits: u32, tk: usize, tq: u32, nsplit: u32 };
    const cases = [_]Case{
        .{ .dk = 128, .bits = 4, .tk = 140, .tq = 2, .nsplit = 4 },
        .{ .dk = 128, .bits = 8, .tk = 140, .tq = 2, .nsplit = 4 },
        .{ .dk = 256, .bits = 4, .tk = 100, .tq = 2, .nsplit = 4 },
        .{ .dk = 256, .bits = 8, .tk = 100, .tq = 2, .nsplit = 4 },
    };

    const hkv: usize = 2;
    const gqa: u32 = 4;
    const h: usize = hkv * gqa;
    const m_pad: usize = 16;

    var rng = test_operands.Rng.init(0xA77E_0003);
    for (cases, 0..) |c, ci| {
        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0xA77E_3000 + @as(u64, ci) * 16 });
        defer case.deinit();
        const q_u16 = try allocator.alloc(u16, h * c.tq * c.dk);
        defer allocator.free(q_u16);
        const q_f32 = try allocator.alloc(f32, h * c.tq * c.dk);
        defer allocator.free(q_f32);
        fillBf16PseudoRandom(&rng, q_u16, q_f32, 0.8);

        const k_raw_u16 = try allocator.alloc(u16, hkv * c.tk * c.dk);
        defer allocator.free(k_raw_u16);
        const k_raw_f32 = try allocator.alloc(f32, hkv * c.tk * c.dk);
        defer allocator.free(k_raw_f32);
        const v_raw_u16 = try allocator.alloc(u16, hkv * c.tk * c.dk);
        defer allocator.free(v_raw_u16);
        const v_raw_f32 = try allocator.alloc(f32, hkv * c.tk * c.dk);
        defer allocator.free(v_raw_f32);
        fillBf16PseudoRandom(&rng, k_raw_u16, k_raw_f32, 1.0);
        fillBf16PseudoRandom(&rng, v_raw_u16, v_raw_f32, 1.0);

        // Plant dominant last-causal and early-split keys (opposite signs across KV heads to keep
        // heads distinct for the `next_head` planted control) before affine quantization.
        const qi_last: usize = @as(usize, c.tq) - 1;
        const k_last: usize = c.tk - 1;
        for (0..hkv) |hk| {
            const hi = hk * gqa;
            const qr_off = (hi * c.tq + qi_last) * c.dk;
            const ke_off = (hk * c.tk + 7) * c.dk;
            const kl_off = (hk * c.tk + k_last) * c.dk;
            const v_sign: f32 = if (hk % 2 == 0) 1.5 else -1.5;
            plantDominantKey(q_u16[qr_off..][0..c.dk], q_f32[qr_off..][0..c.dk], k_raw_u16[ke_off..][0..c.dk], k_raw_f32[ke_off..][0..c.dk], v_raw_u16[ke_off..][0..c.dk], v_raw_f32[ke_off..][0..c.dk], c.dk, 0, 5.5, -v_sign);
            plantDominantKey(q_u16[qr_off..][0..c.dk], q_f32[qr_off..][0..c.dk], k_raw_u16[kl_off..][0..c.dk], k_raw_f32[kl_off..][0..c.dk], v_raw_u16[kl_off..][0..c.dk], v_raw_f32[kl_off..][0..c.dk], c.dk, 0, 8.0, v_sign);
        }

        // Pack `q_padded [HKV, 16, DK]` with row layout `g * tq + qi`.
        const qp_u16 = try allocator.alloc(u16, hkv * m_pad * c.dk);
        defer allocator.free(qp_u16);
        @memset(qp_u16, 0);
        for (0..hkv) |hk| {
            for (0..gqa) |g| {
                const hi = hk * gqa + g;
                for (0..c.tq) |qi| {
                    const row_idx = g * c.tq + qi;
                    @memcpy(
                        qp_u16[(hk * m_pad + row_idx) * c.dk ..][0..c.dk],
                        q_u16[(hi * c.tq + qi) * c.dk ..][0..c.dk],
                    );
                }
            }
        }
        const qp_op = try case.input("qp", .bfloat16, &.{ @intCast(hkv), @intCast(m_pad), @intCast(c.dk) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = qp_u16 },
        });

        const kq_data = try quantizeAffineGroup64(allocator, k_raw_f32, hkv, c.tk, c.dk, c.bits);
        defer allocator.free(kq_data.packed_u32);
        defer allocator.free(kq_data.scales_u16);
        defer allocator.free(kq_data.biases_u16);
        defer allocator.free(kq_data.dequant_f32);

        const vq_data = try quantizeAffineGroup64(allocator, v_raw_f32, hkv, c.tk, c.dk, c.bits);
        defer allocator.free(vq_data.packed_u32);
        defer allocator.free(vq_data.scales_u16);
        defer allocator.free(vq_data.biases_u16);
        defer allocator.free(vq_data.dequant_f32);

        const words = (c.dk * c.bits) / 32;
        const ng = c.dk / 64;
        const kq_op = try case.input("kq", .uint32, &.{ @intCast(hkv), @intCast(c.tk), @intCast(words) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = kq_data.packed_u32 },
        });
        const ksc_op = try case.input("ksc", .bfloat16, &.{ @intCast(hkv), @intCast(c.tk), @intCast(ng) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = kq_data.scales_u16 },
        });
        const kbi_op = try case.input("kbi", .bfloat16, &.{ @intCast(hkv), @intCast(c.tk), @intCast(ng) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = kq_data.biases_u16 },
        });

        const vq_op = try case.input("vq", .uint32, &.{ @intCast(hkv), @intCast(c.tk), @intCast(words) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = vq_data.packed_u32 },
        });
        const vsc_op = try case.input("vsc", .bfloat16, &.{ @intCast(hkv), @intCast(c.tk), @intCast(ng) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = vq_data.scales_u16 },
        });
        const vbi_op = try case.input("vbi", .bfloat16, &.{ @intCast(hkv), @intCast(c.tk), @intCast(ng) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = vq_data.biases_u16 },
        });

        const split_rows = hkv * c.nsplit * m_pad;
        const po_op = try case.scratch("po", .float32, &.{@intCast(split_rows * c.dk)}, .{ .layout = .packed_no_contract });
        const pm_op = try case.scratch("pm", .float32, &.{@intCast(split_rows)}, .{ .layout = .packed_no_contract });
        const pl_op = try case.scratch("pl", .float32, &.{@intCast(split_rows)}, .{ .layout = .packed_no_contract });
        const out_op = try case.output("out", .bfloat16, &.{ @intCast(h), @intCast(c.tq), @intCast(c.dk) }, .{ .layout = .packed_no_contract });

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.dk)));
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try bf16.qkvPackedAttn(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                qp_op.tensor,
                kq_op.tensor,
                ksc_op.tensor,
                kbi_op.tensor,
                vq_op.tensor,
                vsc_op.tensor,
                vbi_op.tensor,
                po_op.tensor,
                pm_op.tensor,
                pl_op.tensor,
                out_op.tensor,
                gqa,
                c.tq,
                c.bits,
                c.nsplit,
                scale,
            );
            enc.end();
            _ = try cb.commitAndWait();
        }

        const out_ref = try allocator.alloc(f64, h * c.tq * c.dk);
        defer allocator.free(out_ref);
        const out_bound = try allocator.alloc(f64, h * c.tq * c.dk);
        defer allocator.free(out_bound);
        try shared.refDenseSdpaF64(
            allocator,
            q_f32,
            kq_data.dequant_f32,
            vq_data.dequant_f32,
            null,
            h,
            hkv,
            c.tq,
            c.tk,
            c.dk,
            c.dk,
            @as(f64, scale),
            true, // packed-page KV applies causal mask `lim = tk - tq + 1 + (m % tq)`
            0,
            out_ref,
            out_bound,
        );

        const got_u16 = try out_op.logical(u16);
        for (got_u16, out_ref, out_bound) |gu, rv, bv| {
            const gv: f64 = @as(f64, qs.bf16ToF32(gu));
            const diff = @abs(gv - rv);
            if (diff > bv * 1.5 + 1e-3) {
                std.debug.print("[attn qkv_packed D={d} B={d}] FAIL diff={d:.6} > bound={d:.6}\n", .{ c.dk, c.bits, diff, bv });
                return error.ParityMismatch;
            }
        }
        try out_op.checkPads();
        out_op.checked = true;

        // Planted control (`next_head`): head 0's GPU output must NOT match head 1's reference.
        var max_wrong_head_diff: f64 = 0.0;
        const head0_got = got_u16[0..c.dk];
        const head1_ref = out_ref[gqa * c.tq * c.dk ..][0..c.dk];
        for (head0_got, head1_ref) |gu, r1| {
            max_wrong_head_diff = @max(max_wrong_head_diff, @abs(@as(f64, qs.bf16ToF32(gu)) - r1));
        }
        try std.testing.expect(max_wrong_head_diff > 0.05);
        try case.finish();
    }
}

fn packSparseLaneMeta(
    metab: []i32,
    b_cap: usize,
    b_id: usize,
    row_off: i32,
    q_len: i32,
    p0: i32,
    nb_blk_limit: i32,
    hk_st1: i64,
    hv_st1: i64,
    nk_len: i32,
    tree_mode: i32,
    kb: i32,
    hk_st2: u32,
    hv_st2: u32,
    anc_masks: []const u32,
) void {
    const stride: usize = if (b_cap == bf16.SPARSE_BLOCK_B10_CAP) 20 else 16;
    const m = 8 + b_id * stride;
    const hks1 = shared.splitI64(hk_st1);
    const hvs1 = shared.splitI64(hv_st1);
    metab[m + 0] = row_off;
    metab[m + 1] = q_len;
    metab[m + 2] = p0;
    metab[m + 3] = nb_blk_limit;
    metab[m + 4] = @bitCast(hks1[0]);
    metab[m + 5] = @bitCast(hks1[1]);
    metab[m + 6] = @bitCast(hvs1[0]);
    metab[m + 7] = @bitCast(hvs1[1]);
    metab[m + 8] = nk_len;
    metab[m + 9] = tree_mode;
    metab[m + 10] = kb;
    if (b_cap == bf16.SPARSE_BLOCK_B10_CAP) {
        metab[m + 11] = 0;
        for (0..8) |u| {
            metab[m + 12 + u] = if (u < anc_masks.len) @bitCast(anc_masks[u]) else 0;
        }
    } else {
        metab[m + 11] = @bitCast(hk_st2);
        metab[m + 12] = @bitCast(hv_st2);
        metab[m + 13] = 1;
        metab[m + 14] = 1;
        metab[m + 15] = 0;
    }
}

test "gpu: quickgroup-attn PR-10 BF16 sparse block batch (b_cap<=10 & b_cap<=5 strided) f64 parity + planted control" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0xA77E_4000 });
    defer case.deinit();

    const hkv: usize = 2;
    const gqa: usize = bf16.SPARSE_BLOCK_GQA;
    const h_total: usize = hkv * gqa;
    const d: usize = bf16.SPARSE_BLOCK_HEAD_DIM;
    const ratio: usize = 4;
    const bl_s2: usize = 8;
    const ns: u32 = 4;
    const ch: u32 = 32;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

    const LaneCfg = struct {
        q_len: usize,
        p0: usize,
        kb: usize,
        tree_mode: bool,
        anc_masks: [4]u32,
    };
    const lanes = [bf16.SPARSE_BLOCK_B10_CAP]LaneCfg{
        .{ .q_len = 2, .p0 = 25, .kb = 6, .tree_mode = false, .anc_masks = .{ 0, 0, 0, 0 } },
        .{ .q_len = 1, .p0 = 31, .kb = 6, .tree_mode = false, .anc_masks = .{ 0, 0, 0, 0 } },
        .{ .q_len = 3, .p0 = 42, .kb = 6, .tree_mode = false, .anc_masks = .{ 0, 0, 0, 0 } },
        .{ .q_len = 2, .p0 = 27, .kb = 6, .tree_mode = true, .anc_masks = .{ 0b01, 0b11, 0, 0 } },
        .{ .q_len = 3, .p0 = 30, .kb = 6, .tree_mode = true, .anc_masks = .{ 0b001, 0b011, 0b101, 0 } },
        .{ .q_len = 4, .p0 = 34, .kb = 6, .tree_mode = true, .anc_masks = .{ 0b0001, 0b0011, 0b0101, 0b1011 } },
        .{ .q_len = 2, .p0 = 17, .kb = 0, .tree_mode = false, .anc_masks = .{ 0, 0, 0, 0 } },
        .{ .q_len = 3, .p0 = 29, .kb = 0, .tree_mode = false, .anc_masks = .{ 0, 0, 0, 0 } },
        .{ .q_len = 2, .p0 = 13, .kb = 0, .tree_mode = true, .anc_masks = .{ 0b01, 0b11, 0, 0 } },
        .{ .q_len = 3, .p0 = 21, .kb = 0, .tree_mode = true, .anc_masks = .{ 0b001, 0b011, 0b111, 0 } },
    };

    var m_chunk: usize = 0;
    var row_offs: [bf16.SPARSE_BLOCK_B10_CAP]usize = undefined;
    for (lanes, 0..) |ln, bi| {
        row_offs[bi] = m_chunk;
        m_chunk += ln.q_len;
    }

    var rng = test_operands.Rng.init(0xA77E_0004);
    const qb_u16 = try allocator.alloc(u16, h_total * m_chunk * d);
    defer allocator.free(qb_u16);
    const qb_f32 = try allocator.alloc(f32, h_total * m_chunk * d);
    defer allocator.free(qb_f32);
    const nkb_u16 = try allocator.alloc(u16, hkv * m_chunk * d);
    defer allocator.free(nkb_u16);
    const nkb_f32 = try allocator.alloc(f32, hkv * m_chunk * d);
    defer allocator.free(nkb_f32);
    const nvb_u16 = try allocator.alloc(u16, hkv * m_chunk * d);
    defer allocator.free(nvb_u16);
    const nvb_f32 = try allocator.alloc(f32, hkv * m_chunk * d);
    defer allocator.free(nvb_f32);
    fillBf16PseudoRandom(&rng, qb_u16, qb_f32, 0.7);
    fillBf16PseudoRandom(&rng, nkb_u16, nkb_f32, 0.7);
    fillBf16PseudoRandom(&rng, nvb_u16, nvb_f32, 0.7);

    const blkb_i32 = try allocator.alloc(i32, m_chunk * bl_s2);
    defer allocator.free(blkb_i32);
    @memset(blkb_i32, 0x7fffffff);

    const hist_cap: usize = 48;
    var hist_k_f32: [bf16.SPARSE_BLOCK_B10_CAP][]f32 = undefined;
    var hist_v_f32: [bf16.SPARSE_BLOCK_B10_CAP][]f32 = undefined;
    var hist_k_u16: [bf16.SPARSE_BLOCK_B10_CAP][]u16 = undefined;
    var hist_v_u16: [bf16.SPARSE_BLOCK_B10_CAP][]u16 = undefined;
    var hist_k_t: [bf16.SPARSE_BLOCK_B10_CAP]qs.Tensor = undefined;
    var hist_v_t: [bf16.SPARSE_BLOCK_B10_CAP]qs.Tensor = undefined;
    for (0..bf16.SPARSE_BLOCK_B10_CAP) |bi| {
        hist_k_u16[bi] = try allocator.alloc(u16, hkv * hist_cap * d);
        hist_v_u16[bi] = try allocator.alloc(u16, hkv * hist_cap * d);
        hist_k_f32[bi] = try allocator.alloc(f32, hkv * hist_cap * d);
        hist_v_f32[bi] = try allocator.alloc(f32, hkv * hist_cap * d);
        fillBf16PseudoRandom(&rng, hist_k_u16[bi], hist_k_f32[bi], 0.7);
        fillBf16PseudoRandom(&rng, hist_v_u16[bi], hist_v_f32[bi], 0.7);
        if (bi == 0) {
            // Plant dominant last-tail key (`new_k[1]`) and selected history key (`hist_k[0][0]`)
            // on lane 0 row 1 so f64 parity catches a dropped tail or block key.
            for (0..hkv) |hk| {
                const head = hk * gqa;
                const qr_off = (head * m_chunk + 1) * d;
                const nk_off = (hk * m_chunk + 1) * d;
                const hk_off = (hk * hist_cap + 0) * d;
                const v_sign: f32 = if (hk % 2 == 0) 1.5 else -1.5;
                plantDominantKey(qb_u16[qr_off..][0..d], qb_f32[qr_off..][0..d], hist_k_u16[0][hk_off..][0..d], hist_k_f32[0][hk_off..][0..d], hist_v_u16[0][hk_off..][0..d], hist_v_f32[0][hk_off..][0..d], d, 0, 5.5, -v_sign);
                plantDominantKey(qb_u16[qr_off..][0..d], qb_f32[qr_off..][0..d], nkb_u16[nk_off..][0..d], nkb_f32[nk_off..][0..d], nvb_u16[nk_off..][0..d], nvb_f32[nk_off..][0..d], d, 0, 8.0, v_sign);
            }
        }
        var nm_k: [8]u8 = undefined;
        var nm_v: [8]u8 = undefined;
        const sk = std.fmt.bufPrint(&nm_k, "tk{d}", .{bi}) catch unreachable;
        const sv = std.fmt.bufPrint(&nm_v, "tv{d}", .{bi}) catch unreachable;
        hist_k_t[bi] = (try case.input(sk, .bfloat16, &.{ @intCast(hkv), @intCast(hist_cap), @intCast(d) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = hist_k_u16[bi] },
        })).tensor;
        hist_v_t[bi] = (try case.input(sv, .bfloat16, &.{ @intCast(hkv), @intCast(hist_cap), @intCast(d) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = hist_v_u16[bi] },
        })).tensor;
    }
    defer {
        for (0..bf16.SPARSE_BLOCK_B10_CAP) |bi| {
            allocator.free(hist_k_u16[bi]);
            allocator.free(hist_v_u16[bi]);
            allocator.free(hist_k_f32[bi]);
            allocator.free(hist_v_f32[bi]);
        }
    }

    var metab10_i32: [8 + bf16.SPARSE_BLOCK_B10_CAP * 20]i32 = @splat(0);
    metab10_i32[0] = @intCast(ratio);
    metab10_i32[1] = @bitCast(scale);
    metab10_i32[2] = @intCast(m_chunk);
    metab10_i32[3] = @intCast(bl_s2);
    metab10_i32[4] = @intCast(bf16.SPARSE_BLOCK_B10_CAP);
    metab10_i32[5] = 0;
    metab10_i32[6] = @intCast(m_chunk);
    metab10_i32[7] = 0;

    for (lanes, 0..) |ln, bi| {
        const hist_complete = ln.p0 / ratio;
        const n_htail = ln.p0 - hist_complete * ratio;
        if (ln.kb > 0) {
            for (0..ln.q_len) |s_loc| {
                const row_i = row_offs[bi] + s_loc;
                const avail_blocks: usize = if (ln.tree_mode) blk: {
                    const n_anc = @popCount(ln.anc_masks[s_loc]);
                    break :blk hist_complete + (n_htail + n_anc) / ratio;
                } else (ln.p0 + s_loc + 1) / ratio;
                // Select up to 4 non-contiguous valid blocks (including last complete block).
                var cnt: usize = 0;
                if (avail_blocks > 0) {
                    const cand = [_]usize{ 0, 2, avail_blocks / 2, avail_blocks - 1 };
                    for (cand) |b_idx| {
                        if (b_idx < avail_blocks and cnt < ln.kb) {
                            var dup = false;
                            for (0..cnt) |prev| if (blkb_i32[row_i * bl_s2 + prev] == @as(i32, @intCast(b_idx))) {
                                dup = true;
                            };
                            if (!dup) {
                                blkb_i32[row_i * bl_s2 + cnt] = @intCast(b_idx);
                                cnt += 1;
                            }
                        }
                    }
                }
            }
        }
        packSparseLaneMeta(
            &metab10_i32,
            bf16.SPARSE_BLOCK_B10_CAP,
            bi,
            @intCast(row_offs[bi]),
            @intCast(ln.q_len),
            @intCast(ln.p0),
            1,
            @intCast(hist_cap * d),
            @intCast(hist_cap * d),
            @intCast(ln.q_len),
            if (ln.tree_mode) 1 else 0,
            @intCast(ln.kb),
            @intCast(d),
            @intCast(d),
            ln.anc_masks[0..ln.q_len],
        );
    }

    const qb_op = try case.input("qb", .bfloat16, &.{ @intCast(h_total), @intCast(m_chunk), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = qb_u16 } });
    const nkb_op = try case.input("nkb", .bfloat16, &.{ @intCast(hkv), @intCast(m_chunk), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = nkb_u16 } });
    const nvb_op = try case.input("nvb", .bfloat16, &.{ @intCast(hkv), @intCast(m_chunk), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = nvb_u16 } });
    const blkb_op = try case.input("blkb", .int32, &.{ @intCast(m_chunk), @intCast(bl_s2) }, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = blkb_i32 } });
    const metab10_op = try case.input("metab10", .int32, &.{@intCast(metab10_i32.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = &metab10_i32 } });
    const pacc_op = try case.scratch("pacc", .float32, &.{ @intCast(h_total), @intCast(m_chunk), @intCast(ns), @intCast(d) }, .{ .layout = .packed_no_contract });
    const pml_op = try case.scratch("pml", .float32, &.{ @intCast(h_total), @intCast(m_chunk), @intCast(ns), 2 }, .{ .layout = .packed_no_contract });
    const out10_op = try case.output("out10", .bfloat16, &.{ @intCast(h_total), @intCast(m_chunk), @intCast(d) }, .{ .layout = .packed_no_contract });

    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try bf16.sparseBlockBatchB10Attn(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            qb_op.tensor,
            nkb_op.tensor,
            nvb_op.tensor,
            blkb_op.tensor,
            metab10_op.tensor,
            hist_k_t,
            hist_v_t,
            pacc_op.tensor,
            pml_op.tensor,
            out10_op.tensor,
            @intCast(hkv),
            @intCast(m_chunk),
            0,
            @intCast(m_chunk),
            ns,
            ch,
        );
        enc.end();
        _ = try cb.commitAndWait();
    }

    const got10 = try out10_op.logical(u16);
    const ref_row = try allocator.alloc(f64, d);
    defer allocator.free(ref_row);
    const bnd_row = try allocator.alloc(f64, d);
    defer allocator.free(bnd_row);

    for (lanes, 0..) |ln, bi| {
        for (0..h_total) |head| {
            const hk = head / gqa;
            const hk_head = hist_k_f32[bi][hk * hist_cap * d ..][0 .. hist_cap * d];
            const hv_head = hist_v_f32[bi][hk * hist_cap * d ..][0 .. hist_cap * d];
            const nk_lane = nkb_f32[(hk * m_chunk + row_offs[bi]) * d ..][0 .. ln.q_len * d];
            const nv_lane = nvb_f32[(hk * m_chunk + row_offs[bi]) * d ..][0 .. ln.q_len * d];
            for (0..ln.q_len) |s_loc| {
                const row_i = row_offs[bi] + s_loc;
                const q_row = qb_f32[(head * m_chunk + row_i) * d ..][0..d];
                try shared.refSparseBlockRowF64(
                    allocator,
                    q_row,
                    hk_head,
                    hv_head,
                    nk_lane,
                    nv_lane,
                    blkb_i32[row_i * bl_s2 ..][0..bl_s2],
                    ln.p0,
                    ln.q_len,
                    ln.q_len,
                    ratio,
                    ln.kb,
                    1,
                    ln.tree_mode,
                    ln.anc_masks[s_loc],
                    s_loc,
                    @as(f64, scale),
                    ref_row,
                    bnd_row,
                );
                const gr = got10[(head * m_chunk + row_i) * d ..][0..d];
                for (gr, ref_row, bnd_row) |gu, rv, bv| {
                    const diff = @abs(@as(f64, qs.bf16ToF32(gu)) - rv);
                    if (diff > bv * 1.5 + 1e-3) {
                        std.debug.print("[attn sparse b10 bi={d} h={d} s={d}] FAIL diff={d:.6} > bound={d:.6}\n", .{ bi, head, s_loc, diff, bv });
                        return error.ParityMismatch;
                    }
                }
            }
        }
    }
    try out10_op.checkPads();
    out10_op.checked = true;

    // Part B: b_cap = 5 strided fallback with NaN stride-gap guards (first 5 lanes: m5 rows)
    // Must match b10's first m5 rows 0-ULP bit-for-bit!
    const m5: usize = row_offs[5];
    const row_stride: usize = d + 64;
    var hk5_t: [bf16.SPARSE_BLOCK_B5_CAP]qs.Tensor = undefined;
    var hv5_t: [bf16.SPARSE_BLOCK_B5_CAP]qs.Tensor = undefined;
    const strided_tmp_k = try allocator.alloc(u16, hkv * hist_cap * row_stride);
    defer allocator.free(strided_tmp_k);
    const strided_tmp_v = try allocator.alloc(u16, hkv * hist_cap * row_stride);
    defer allocator.free(strided_tmp_v);
    for (0..bf16.SPARSE_BLOCK_B5_CAP) |bi| {
        @memset(strided_tmp_k, 0x7E00);
        @memset(strided_tmp_v, 0x7E00);
        for (0..hkv) |hk| {
            for (0..hist_cap) |t| {
                const s_off = (hk * hist_cap + t) * d;
                const d_off = (hk * hist_cap + t) * row_stride;
                @memcpy(strided_tmp_k[d_off..][0..d], hist_k_u16[bi][s_off..][0..d]);
                @memcpy(strided_tmp_v[d_off..][0..d], hist_v_u16[bi][s_off..][0..d]);
            }
        }
        var nm_k: [8]u8 = undefined;
        var nm_v: [8]u8 = undefined;
        const sk = std.fmt.bufPrint(&nm_k, "hk{d}", .{bi}) catch unreachable;
        const sv = std.fmt.bufPrint(&nm_v, "hv{d}", .{bi}) catch unreachable;
        hk5_t[bi] = (try case.input(sk, .bfloat16, &.{ @intCast(hkv), @intCast(hist_cap), @intCast(row_stride) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = strided_tmp_k },
        })).tensor;
        hv5_t[bi] = (try case.input(sv, .bfloat16, &.{ @intCast(hkv), @intCast(hist_cap), @intCast(row_stride) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = strided_tmp_v },
        })).tensor;
    }

    const ancb_u32 = try allocator.alloc(u32, m_chunk);
    defer allocator.free(ancb_u32);
    @memset(ancb_u32, 0);
    var metab5_i32: [8 + bf16.SPARSE_BLOCK_B5_CAP * 16]i32 = @splat(0);
    metab5_i32[0] = @intCast(ratio);
    metab5_i32[1] = @bitCast(scale);
    metab5_i32[2] = @intCast(m5);
    metab5_i32[3] = @intCast(bl_s2);
    metab5_i32[4] = @intCast(bf16.SPARSE_BLOCK_B5_CAP);
    metab5_i32[5] = 0;
    metab5_i32[6] = @intCast(m_chunk);
    metab5_i32[7] = 0;
    for (0..bf16.SPARSE_BLOCK_B5_CAP) |bi| {
        const ln = lanes[bi];
        for (0..ln.q_len) |s_loc| ancb_u32[row_offs[bi] + s_loc] = ln.anc_masks[s_loc];
        packSparseLaneMeta(
            &metab5_i32,
            bf16.SPARSE_BLOCK_B5_CAP,
            bi,
            @intCast(row_offs[bi]),
            @intCast(ln.q_len),
            @intCast(ln.p0),
            1,
            @intCast(hist_cap * row_stride),
            @intCast(hist_cap * row_stride),
            @intCast(ln.q_len),
            if (ln.tree_mode) 1 else 0,
            @intCast(ln.kb),
            @intCast(row_stride),
            @intCast(row_stride),
            &.{},
        );
    }

    const ancb_op = try case.input("ancb", .uint32, &.{@intCast(m_chunk)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = ancb_u32 } });
    const metab5_op = try case.input("metab5", .int32, &.{@intCast(metab5_i32.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = &metab5_i32 } });
    const pacc5_op = try case.scratch("pacc5", .float32, &.{ @intCast(h_total), @intCast(m5), @intCast(ns), @intCast(d) }, .{ .layout = .packed_no_contract });
    const pml5_op = try case.scratch("pml5", .float32, &.{ @intCast(h_total), @intCast(m5), @intCast(ns), 2 }, .{ .layout = .packed_no_contract });
    const out5_op = try case.output("out5", .bfloat16, &.{ @intCast(h_total), @intCast(m5), @intCast(d) }, .{ .layout = .packed_no_contract });

    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try bf16.sparseBlockBatchB5StridedAttn(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            qb_op.tensor,
            nkb_op.tensor,
            nvb_op.tensor,
            blkb_op.tensor,
            ancb_op.tensor,
            metab5_op.tensor,
            hk5_t,
            hv5_t,
            pacc5_op.tensor,
            pml5_op.tensor,
            out5_op.tensor,
            @intCast(hkv),
            @intCast(m5),
            0,
            @intCast(m_chunk),
            ns,
            ch,
        );
        enc.end();
        _ = try cb.commitAndWait();
    }

    const got5 = try out5_op.logical(u16);
    for (0..h_total) |head| {
        try std.testing.expectEqualSlices(
            u16,
            got10[(head * m_chunk) * d ..][0 .. m5 * d],
            got5[(head * m5) * d ..][0 .. m5 * d],
        );
    }
    try out5_op.checkPads();
    out5_op.checked = true;

    // Planted control: perturbing lane 0's history key block 0 must change lane 0's output.
    hist_k_u16[0][0] ^= 0x3F80;
    hist_k_t[0] = (try case.input("tk0_bad", .bfloat16, &.{ @intCast(hkv), @intCast(hist_cap), @intCast(d) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = hist_k_u16[0] },
    })).tensor;
    const out10_bad_op = try case.output("out10_bad", .bfloat16, &.{ @intCast(h_total), @intCast(m_chunk), @intCast(d) }, .{ .layout = .packed_no_contract });
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try bf16.sparseBlockBatchB10Attn(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            qb_op.tensor,
            nkb_op.tensor,
            nvb_op.tensor,
            blkb_op.tensor,
            metab10_op.tensor,
            hist_k_t,
            hist_v_t,
            pacc_op.tensor,
            pml_op.tensor,
            out10_bad_op.tensor,
            @intCast(hkv),
            @intCast(m_chunk),
            0,
            @intCast(m_chunk),
            ns,
            ch,
        );
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expect(!std.mem.eql(u16, got10[0..d], (try out10_bad_op.logical(u16))[0..d]));
    try out10_bad_op.checkPads();
    out10_bad_op.checked = true;
    try case.finish();
}

test "gpu: #1643 sparse block batch second chunk (chunk_row0 > 0) refuses m_chunk-sized buffers with guard tail, checks history layout, and matches f64 ref" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0xA77E_1643 });
    defer case.deinit();

    const hkv: usize = 2;
    const gqa: usize = bf16.SPARSE_BLOCK_GQA;
    const h_total: usize = hkv * gqa;
    const d: usize = bf16.SPARSE_BLOCK_HEAD_DIM;
    const ratio: usize = 4;
    const bl_s2: usize = 4;
    const ns: u32 = 2;
    const ch: u32 = 32;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

    // Two chunks of 4 rows each: total M_tot = 8, testing chunk 1 (chunk_row0 = 4, m_chunk = 4).
    const chunk_row0: usize = 4;
    const m_chunk: usize = 4;
    const m_tot: usize = chunk_row0 + m_chunk;
    const hist_cap: usize = 16;

    // 1. Undersized second-chunk refusal with guard tail:
    // Backing buffers hold valid finite data in the first m_chunk-sized slice and poison/NaN
    // guards immediately behind it. Views of the exact m_chunk size sit in front of those guards.
    const qb_guard = try allocator.alloc(u16, h_total * m_tot * d);
    defer allocator.free(qb_guard);
    @memset(qb_guard, 0x7FC0);
    @memset(qb_guard[0 .. h_total * m_chunk * d], qs.f32ToBf16(0.25));

    const nkb_guard = try allocator.alloc(u16, hkv * m_tot * d);
    defer allocator.free(nkb_guard);
    @memset(nkb_guard, 0x7FC0);
    @memset(nkb_guard[0 .. hkv * m_chunk * d], qs.f32ToBf16(0.5));

    const nvb_guard = try allocator.alloc(u16, hkv * m_tot * d);
    defer allocator.free(nvb_guard);
    @memset(nvb_guard, 0x7FC0);
    @memset(nvb_guard[0 .. hkv * m_chunk * d], qs.f32ToBf16(0.5));

    const blkb_guard = try allocator.alloc(i32, m_tot * bl_s2);
    defer allocator.free(blkb_guard);
    @memset(blkb_guard, 0x7fffffff);
    @memset(blkb_guard[0 .. m_chunk * bl_s2], 0);

    const ancb_guard = try allocator.alloc(u32, m_tot);
    defer allocator.free(ancb_guard);
    @memset(ancb_guard, 0xFFFF_FFFF);
    @memset(ancb_guard[0..m_chunk], 0b0001);

    const qb_guard_full = (try case.input("qb_gf", .bfloat16, &.{ @intCast(h_total), @intCast(m_tot), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = qb_guard } })).tensor;
    const nkb_guard_full = (try case.input("nkb_gf", .bfloat16, &.{ @intCast(hkv), @intCast(m_tot), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = nkb_guard } })).tensor;
    const nvb_guard_full = (try case.input("nvb_gf", .bfloat16, &.{ @intCast(hkv), @intCast(m_tot), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = nvb_guard } })).tensor;
    const blkb_guard_full = (try case.input("blkb_gf", .int32, &.{ @intCast(m_tot), @intCast(bl_s2) }, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = blkb_guard } })).tensor;
    const ancb_guard_full = (try case.input("ancb_gf", .uint32, &.{@intCast(m_tot)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = ancb_guard } })).tensor;

    const qb_short = try qb_guard_full.reinterpretDType(&.{ @intCast(h_total), @intCast(m_chunk), @intCast(d) }, .bfloat16);
    const nkb_short = try nkb_guard_full.reinterpretDType(&.{ @intCast(hkv), @intCast(m_chunk), @intCast(d) }, .bfloat16);
    const nvb_short = try nvb_guard_full.reinterpretDType(&.{ @intCast(hkv), @intCast(m_chunk), @intCast(d) }, .bfloat16);
    const blkb_short = try blkb_guard_full.reinterpretDType(&.{ @intCast(m_chunk), @intCast(bl_s2) }, .int32);
    const ancb_short = try ancb_guard_full.reinterpretDType(&.{@intCast(m_chunk)}, .uint32);

    // Valid full m_tot data for Chunk 0 [0..4) + Chunk 1 [4..8) with distinct values per chunk.
    var rng = test_operands.Rng.init(0xA77E_1643);
    const qb_u16 = try allocator.alloc(u16, h_total * m_tot * d);
    defer allocator.free(qb_u16);
    const qb_f32 = try allocator.alloc(f32, h_total * m_tot * d);
    defer allocator.free(qb_f32);
    const nkb_u16 = try allocator.alloc(u16, hkv * m_tot * d);
    defer allocator.free(nkb_u16);
    const nkb_f32 = try allocator.alloc(f32, hkv * m_tot * d);
    defer allocator.free(nkb_f32);
    const nvb_u16 = try allocator.alloc(u16, hkv * m_tot * d);
    defer allocator.free(nvb_u16);
    const nvb_f32 = try allocator.alloc(f32, hkv * m_tot * d);
    defer allocator.free(nvb_f32);
    fillBf16PseudoRandom(&rng, qb_u16, qb_f32, 0.7);
    fillBf16PseudoRandom(&rng, nkb_u16, nkb_f32, 0.7);
    fillBf16PseudoRandom(&rng, nvb_u16, nvb_f32, 0.7);

    const hk_u16 = try allocator.alloc(u16, hkv * hist_cap * d);
    defer allocator.free(hk_u16);
    const hk_f32 = try allocator.alloc(f32, hkv * hist_cap * d);
    defer allocator.free(hk_f32);
    const hv_u16 = try allocator.alloc(u16, hkv * hist_cap * d);
    defer allocator.free(hv_u16);
    const hv_f32 = try allocator.alloc(f32, hkv * hist_cap * d);
    defer allocator.free(hv_f32);
    fillBf16PseudoRandom(&rng, hk_u16, hk_f32, 0.7);
    fillBf16PseudoRandom(&rng, hv_u16, hv_f32, 0.7);

    const blkb_i32 = try allocator.alloc(i32, m_tot * bl_s2);
    defer allocator.free(blkb_i32);
    @memset(blkb_i32, 0x7fffffff);
    const anc_masks = [_]u32{ 0b0001, 0b0011, 0b0101, 0b1011 };
    const ancb_u32 = try allocator.alloc(u32, m_tot);
    defer allocator.free(ancb_u32);
    @memset(ancb_u32, 0);
    for (0..m_chunk) |s_loc| {
        ancb_u32[chunk_row0 + s_loc] = anc_masks[s_loc];
        blkb_i32[(chunk_row0 + s_loc) * bl_s2 + 0] = 0;
        blkb_i32[(chunk_row0 + s_loc) * bl_s2 + 1] = 2;
    }

    const qb_t = (try case.input("qb_c1", .bfloat16, &.{ @intCast(h_total), @intCast(m_tot), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = qb_u16 } })).tensor;
    const nkb_t = (try case.input("nkb_c1", .bfloat16, &.{ @intCast(hkv), @intCast(m_tot), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = nkb_u16 } })).tensor;
    const nvb_t = (try case.input("nvb_c1", .bfloat16, &.{ @intCast(hkv), @intCast(m_tot), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = nvb_u16 } })).tensor;
    const blkb_t = (try case.input("blkb_c1", .int32, &.{ @intCast(m_tot), @intCast(bl_s2) }, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = blkb_i32 } })).tensor;
    const ancb_t = (try case.input("ancb_c1", .uint32, &.{@intCast(m_tot)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = ancb_u32 } })).tensor;

    const hk_t = (try case.input("hk_c1", .bfloat16, &.{ @intCast(hkv), @intCast(hist_cap), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = hk_u16 } })).tensor;
    const hv_t = (try case.input("hv_c1", .bfloat16, &.{ @intCast(hkv), @intCast(hist_cap), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = hv_u16 } })).tensor;
    const hk10: [bf16.SPARSE_BLOCK_B10_CAP]qs.Tensor = @splat(hk_t);
    const hv10: [bf16.SPARSE_BLOCK_B10_CAP]qs.Tensor = @splat(hv_t);
    const hk5: [bf16.SPARSE_BLOCK_B5_CAP]qs.Tensor = @splat(hk_t);
    const hv5: [bf16.SPARSE_BLOCK_B5_CAP]qs.Tensor = @splat(hv_t);

    // Row-padded history buffer (valid for B5, invalid for B10) and narrow-dim history buffer (invalid for B5).
    const row_stride: usize = d + 64;
    const hk_pad_data = try allocator.alloc(u16, hkv * hist_cap * row_stride);
    defer allocator.free(hk_pad_data);
    @memset(hk_pad_data, 0x7E00);
    for (0..hkv) |hk| {
        for (0..hist_cap) |t| {
            @memcpy(hk_pad_data[(hk * hist_cap + t) * row_stride ..][0..d], hk_u16[(hk * hist_cap + t) * d ..][0..d]);
        }
    }
    const hk_padded_t = (try case.input("hk_pad_c1", .bfloat16, &.{ @intCast(hkv), @intCast(hist_cap), @intCast(row_stride) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = hk_pad_data } })).tensor;
    const hk_narrow_data = try allocator.alloc(u16, hkv * hist_cap * 128);
    defer allocator.free(hk_narrow_data);
    @memset(hk_narrow_data, qs.f32ToBf16(0.25));
    const hk_narrow_t = (try case.input("hk_nar_c1", .bfloat16, &.{ @intCast(hkv), @intCast(hist_cap), 128 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = hk_narrow_data } })).tensor;

    const p0: usize = 13;
    const kb: usize = 3;
    var metab10: [8 + bf16.SPARSE_BLOCK_B10_CAP * 20]i32 = @splat(0);
    metab10[0] = @intCast(ratio);
    metab10[1] = @bitCast(scale);
    metab10[2] = @intCast(m_chunk);
    metab10[3] = @intCast(bl_s2);
    metab10[4] = 1;
    metab10[5] = @intCast(chunk_row0);
    metab10[6] = @intCast(m_tot);
    metab10[7] = 0;
    packSparseLaneMeta(
        &metab10,
        bf16.SPARSE_BLOCK_B10_CAP,
        0,
        @intCast(chunk_row0),
        @intCast(m_chunk),
        @intCast(p0),
        1,
        @intCast(hist_cap * d),
        @intCast(hist_cap * d),
        @intCast(m_chunk),
        1,
        @intCast(kb),
        @intCast(d),
        @intCast(d),
        &anc_masks,
    );

    var metab5: [8 + bf16.SPARSE_BLOCK_B5_CAP * 16]i32 = @splat(0);
    metab5[0] = @intCast(ratio);
    metab5[1] = @bitCast(scale);
    metab5[2] = @intCast(m_chunk);
    metab5[3] = @intCast(bl_s2);
    metab5[4] = 1;
    metab5[5] = @intCast(chunk_row0);
    metab5[6] = @intCast(m_tot);
    metab5[7] = 0;
    packSparseLaneMeta(
        &metab5,
        bf16.SPARSE_BLOCK_B5_CAP,
        0,
        @intCast(chunk_row0),
        @intCast(m_chunk),
        @intCast(p0),
        1,
        @intCast(hist_cap * d),
        @intCast(hist_cap * d),
        @intCast(m_chunk),
        1,
        @intCast(kb),
        @intCast(d),
        @intCast(d),
        &.{},
    );

    // Poisoned-header metab copies: metab[2,3,5,6] set to bogus values (1,1,0,1) to prove the kernel
    // uses the single-owner host-validated `plan.params` rather than unchecked `metab` header slots.
    var metab10_poison = metab10;
    metab10_poison[2] = 1;
    metab10_poison[3] = 1;
    metab10_poison[5] = 0;
    metab10_poison[6] = 1;

    const metab10_t = (try case.input("metab10_c1", .int32, &.{@intCast(metab10.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = &metab10 } })).tensor;
    const metab10_poison_t = (try case.input("metab10_p1", .int32, &.{@intCast(metab10_poison.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = &metab10_poison } })).tensor;
    const metab5_t = (try case.input("metab5_c1", .int32, &.{@intCast(metab5.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = &metab5 } })).tensor;
    const pacc_t = (try case.scratch("pacc_c1", .float32, &.{ @intCast(h_total), @intCast(m_chunk), @intCast(ns), @intCast(d) }, .{ .layout = .packed_no_contract })).tensor;
    const pml_t = (try case.scratch("pml_c1", .float32, &.{ @intCast(h_total), @intCast(m_chunk), @intCast(ns), 2 }, .{ .layout = .packed_no_contract })).tensor;
    const out10_op = try case.output("out10_c1", .bfloat16, &.{ @intCast(h_total), @intCast(m_chunk), @intCast(d) }, .{ .layout = .packed_no_contract });
    const out10p_op = try case.output("out10p_c1", .bfloat16, &.{ @intCast(h_total), @intCast(m_chunk), @intCast(d) }, .{ .layout = .packed_no_contract });
    const out5_op = try case.output("out5_c1", .bfloat16, &.{ @intCast(h_total), @intCast(m_chunk), @intCast(d) }, .{ .layout = .packed_no_contract });

    // Refusal checks (no GPU work dispatched on any undersized buffer or bad history layout).
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(qs.Error.InvalidShape, bf16.sparseBlockBatchB5StridedAttn(ctx.dev, &ctx.pipelines, &enc, qb_short, nkb_short, nvb_short, blkb_short, ancb_short, metab5_t, hk5, hv5, pacc_t, pml_t, out5_op.tensor, @intCast(hkv), @intCast(m_chunk), @intCast(chunk_row0), @intCast(m_tot), ns, ch));
        try std.testing.expectError(qs.Error.InvalidShape, bf16.sparseBlockBatchB5StridedAttn(ctx.dev, &ctx.pipelines, &enc, qb_short, nkb_t, nvb_t, blkb_t, ancb_t, metab5_t, hk5, hv5, pacc_t, pml_t, out5_op.tensor, @intCast(hkv), @intCast(m_chunk), @intCast(chunk_row0), @intCast(m_tot), ns, ch));
        try std.testing.expectError(qs.Error.InvalidShape, bf16.sparseBlockBatchB5StridedAttn(ctx.dev, &ctx.pipelines, &enc, qb_t, nkb_short, nvb_t, blkb_t, ancb_t, metab5_t, hk5, hv5, pacc_t, pml_t, out5_op.tensor, @intCast(hkv), @intCast(m_chunk), @intCast(chunk_row0), @intCast(m_tot), ns, ch));
        try std.testing.expectError(qs.Error.InvalidShape, bf16.sparseBlockBatchB5StridedAttn(ctx.dev, &ctx.pipelines, &enc, qb_t, nkb_t, nvb_short, blkb_t, ancb_t, metab5_t, hk5, hv5, pacc_t, pml_t, out5_op.tensor, @intCast(hkv), @intCast(m_chunk), @intCast(chunk_row0), @intCast(m_tot), ns, ch));
        try std.testing.expectError(qs.Error.InvalidShape, bf16.sparseBlockBatchB5StridedAttn(ctx.dev, &ctx.pipelines, &enc, qb_t, nkb_t, nvb_t, blkb_short, ancb_t, metab5_t, hk5, hv5, pacc_t, pml_t, out5_op.tensor, @intCast(hkv), @intCast(m_chunk), @intCast(chunk_row0), @intCast(m_tot), ns, ch));
        try std.testing.expectError(qs.Error.InvalidShape, bf16.sparseBlockBatchB5StridedAttn(ctx.dev, &ctx.pipelines, &enc, qb_t, nkb_t, nvb_t, blkb_t, ancb_short, metab5_t, hk5, hv5, pacc_t, pml_t, out5_op.tensor, @intCast(hkv), @intCast(m_chunk), @intCast(chunk_row0), @intCast(m_tot), ns, ch));
        try std.testing.expectError(qs.Error.InvalidShape, bf16.sparseBlockBatchB10Attn(ctx.dev, &ctx.pipelines, &enc, qb_short, nkb_short, nvb_short, blkb_short, metab10_t, hk10, hv10, pacc_t, pml_t, out10_op.tensor, @intCast(hkv), @intCast(m_chunk), @intCast(chunk_row0), @intCast(m_tot), ns, ch));

        // Bad history layouts rejected at dispatch.
        var hk10_bad = hk10;
        hk10_bad[0] = hk_padded_t;
        try std.testing.expectError(qs.Error.InvalidShape, bf16.sparseBlockBatchB10Attn(ctx.dev, &ctx.pipelines, &enc, qb_t, nkb_t, nvb_t, blkb_t, metab10_t, hk10_bad, hv10, pacc_t, pml_t, out10_op.tensor, @intCast(hkv), @intCast(m_chunk), @intCast(chunk_row0), @intCast(m_tot), ns, ch));
        var hk5_bad = hk5;
        hk5_bad[0] = hk_narrow_t;
        try std.testing.expectError(qs.Error.InvalidShape, bf16.sparseBlockBatchB5StridedAttn(ctx.dev, &ctx.pipelines, &enc, qb_t, nkb_t, nvb_t, blkb_t, ancb_t, metab5_t, hk5_bad, hv5, pacc_t, pml_t, out5_op.tensor, @intCast(hkv), @intCast(m_chunk), @intCast(chunk_row0), @intCast(m_tot), ns, ch));
        enc.end();
        _ = try cb.commitAndWait();
    }

    // 2. Valid second-chunk (`chunk_row0 = 4, m_chunk = 4, m_tot = 8`) execution on GPU:
    // B10, B10 with poisoned metab header slots [2,3,5,6], and B5 strided must all agree 0-ULP and match f64 ref.
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try bf16.sparseBlockBatchB10Attn(ctx.dev, &ctx.pipelines, &enc, qb_t, nkb_t, nvb_t, blkb_t, metab10_t, hk10, hv10, pacc_t, pml_t, out10_op.tensor, @intCast(hkv), @intCast(m_chunk), @intCast(chunk_row0), @intCast(m_tot), ns, ch);
        enc.memoryBarrierBuffers();
        try bf16.sparseBlockBatchB10Attn(ctx.dev, &ctx.pipelines, &enc, qb_t, nkb_t, nvb_t, blkb_t, metab10_poison_t, hk10, hv10, pacc_t, pml_t, out10p_op.tensor, @intCast(hkv), @intCast(m_chunk), @intCast(chunk_row0), @intCast(m_tot), ns, ch);
        enc.memoryBarrierBuffers();
        try bf16.sparseBlockBatchB5StridedAttn(ctx.dev, &ctx.pipelines, &enc, qb_t, nkb_t, nvb_t, blkb_t, ancb_t, metab5_t, hk5, hv5, pacc_t, pml_t, out5_op.tensor, @intCast(hkv), @intCast(m_chunk), @intCast(chunk_row0), @intCast(m_tot), ns, ch);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const got10 = try out10_op.logical(u16);
    const got10p = try out10p_op.logical(u16);
    const got5 = try out5_op.logical(u16);
    try std.testing.expectEqualSlices(u16, got10, got10p);
    try std.testing.expectEqualSlices(u16, got10, got5);

    const ref_row = try allocator.alloc(f64, d);
    defer allocator.free(ref_row);
    const bnd_row = try allocator.alloc(f64, d);
    defer allocator.free(bnd_row);
    for (0..h_total) |head| {
        const hk = head / gqa;
        const hk_head = hk_f32[hk * hist_cap * d ..][0 .. hist_cap * d];
        const hv_head = hv_f32[hk * hist_cap * d ..][0 .. hist_cap * d];
        const nk_lane = nkb_f32[(hk * m_tot + chunk_row0) * d ..][0 .. m_chunk * d];
        const nv_lane = nvb_f32[(hk * m_tot + chunk_row0) * d ..][0 .. m_chunk * d];
        for (0..m_chunk) |s_loc| {
            const row_i = chunk_row0 + s_loc;
            const q_row = qb_f32[(head * m_tot + row_i) * d ..][0..d];
            try shared.refSparseBlockRowF64(
                allocator,
                q_row,
                hk_head,
                hv_head,
                nk_lane,
                nv_lane,
                blkb_i32[row_i * bl_s2 ..][0..bl_s2],
                p0,
                m_chunk,
                m_chunk,
                ratio,
                kb,
                1,
                true,
                anc_masks[s_loc],
                s_loc,
                @as(f64, scale),
                ref_row,
                bnd_row,
            );
            const gr = got10[(head * m_chunk + s_loc) * d ..][0..d];
            for (gr, ref_row, bnd_row) |gu, rv, bv| {
                const diff = @abs(@as(f64, qs.bf16ToF32(gu)) - rv);
                if (diff > bv * 1.5 + 1e-3) {
                    std.debug.print("[#1643 chunk1 h={d} s={d}] FAIL diff={d:.6} > bound={d:.6}\n", .{ head, s_loc, diff, bv });
                    return error.ParityMismatch;
                }
            }
        }
    }
    try out10_op.checkPads();
    try out10p_op.checkPads();
    try out5_op.checkPads();
    out10_op.checked = true;
    out10p_op.checked = true;
    out5_op.checked = true;
    try case.finish();
}

test "gpu: quickgroup-attn PR-11 INT8 block quant (5 variants) and V-prep D=128 exact 0-ULP parity + planted control" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    var rng = test_operands.Rng.init(0xA77E_0005);
    const variants = [_]int8.Int8QuantVariant{
        .q1_d128,
        .k32_d128_mean,
        .q64_d256,
        .q32_d256,
        .k32_d256_mean,
    };

    for (variants, 0..) |variant, vi| {
        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0xA77E_5000 + @as(u64, vi) * 16 });
        defer case.deinit();

        const b: usize = 2;
        const h: usize = 3;
        const seq_len: usize = 73; // non-multiple of 32 and 64
        const d: usize = variant.headDim();
        const rows: usize = variant.blockRows();
        const nb: usize = shared.ceilDiv(@intCast(seq_len), @intCast(rows));
        const eps: f32 = 1e-6;

        const x_u16 = try allocator.alloc(u16, b * h * seq_len * d);
        defer allocator.free(x_u16);
        const x_f32 = try allocator.alloc(f32, b * h * seq_len * d);
        defer allocator.free(x_f32);
        fillBf16PseudoRandom(&rng, x_u16, x_f32, 3.0);

        const x_op = try case.input("x", .bfloat16, &.{ @intCast(b), @intCast(h), @intCast(seq_len), @intCast(d) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_u16 },
        });
        var mean_f32_opt: ?[]f32 = null;
        defer if (mean_f32_opt) |m| allocator.free(m);
        const mean_t_opt: ?qs.Tensor = if (variant.hasMean()) blk: {
            const mu = try allocator.alloc(u16, b * h * d);
            defer allocator.free(mu);
            const mf = try allocator.alloc(f32, b * h * d);
            fillBf16PseudoRandom(&rng, mu, mf, 0.5);
            mean_f32_opt = mf;
            break :blk (try case.input("mean", .bfloat16, &.{ @intCast(b * h), @intCast(d) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = mu },
            })).tensor;
        } else null;

        const q_op = try case.output("q", .int8, &.{ @intCast(b), @intCast(h), @intCast(seq_len), @intCast(d) }, .{ .layout = .packed_no_contract });
        const s_op = try case.output("scales", .float32, &.{ @intCast(b * h * nb) }, .{ .layout = .packed_no_contract });

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try int8.int8BlockQuant(ctx.dev, &ctx.pipelines, &enc, variant, x_op.tensor, mean_t_opt, q_op.tensor, s_op.tensor, eps);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const ref_q = try allocator.alloc(i8, b * h * seq_len * d);
        defer allocator.free(ref_q);
        const ref_s = try allocator.alloc(f32, b * h * nb);
        defer allocator.free(ref_s);
        const divide = (variant == .q1_d128 or variant == .k32_d128_mean);
        shared.refInt8Quant(x_f32, mean_f32_opt, b, h, seq_len, d, rows, eps, divide, ref_q, ref_s);

        try q_op.expectEqual(i8, ref_q);
        const got_s = try s_op.logical(f32);
        for (got_s, ref_s) |gs, rs| {
            try std.testing.expectEqual(@as(u32, @bitCast(rs)), @as(u32, @bitCast(gs)));
        }
        try s_op.checkPads();
        s_op.checked = true;
        try case.finish();
    }

    // Per-channel V-prep D=128 exact 0-ULP parity + planted control.
    {
        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0xA77E_5100 });
        defer case.deinit();

        const kvh: usize = 3;
        const seq_len: usize = 45;
        const d: usize = 128;
        const v_u16 = try allocator.alloc(u16, kvh * seq_len * d);
        defer allocator.free(v_u16);
        const v_f32 = try allocator.alloc(f32, kvh * seq_len * d);
        defer allocator.free(v_f32);
        fillBf16PseudoRandom(&rng, v_u16, v_f32, 2.5);

        const vm_f32 = try allocator.alloc(f32, kvh * d);
        defer allocator.free(vm_f32);
        @memset(vm_f32, 0.0);
        for (0..kvh) |hk| {
            for (0..seq_len) |t| {
                for (0..d) |c| {
                    vm_f32[hk * d + c] = @max(vm_f32[hk * d + c], @abs(v_f32[(hk * seq_len + t) * d + c]));
                }
            }
        }

        const v_op = try case.input("v", .bfloat16, &.{ @intCast(kvh), @intCast(seq_len), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = v_u16 } });
        const vm_op = try case.input("vm", .float32, &.{ @intCast(kvh), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = vm_f32 } });
        const vi_op = try case.output("vi", .int8, &.{ @intCast(kvh), @intCast(seq_len), @intCast(d) }, .{ .layout = .packed_no_contract });

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try int8.int8VprepD128(ctx.dev, &ctx.pipelines, &enc, v_op.tensor, vm_op.tensor, vi_op.tensor);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const ref_vi = try allocator.alloc(i8, kvh * seq_len * d);
        defer allocator.free(ref_vi);
        shared.refInt8Vprep(v_f32, vm_f32, kvh, seq_len, d, ref_vi);
        try vi_op.expectEqual(i8, ref_vi);

        // Planted control: negate v[0] -> vi[0] must change.
        v_u16[0] ^= 0x8000;
        const v_bad_op = try case.input("v_bad", .bfloat16, &.{ @intCast(kvh), @intCast(seq_len), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = v_u16 } });
        const vi_bad_op = try case.output("vi_bad", .int8, &.{ @intCast(kvh), @intCast(seq_len), @intCast(d) }, .{ .layout = .packed_no_contract });
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try int8.int8VprepD128(ctx.dev, &ctx.pipelines, &enc, v_bad_op.tensor, vm_op.tensor, vi_bad_op.tensor);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expect(!std.mem.eql(i8, ref_vi[0..d], (try vi_bad_op.logical(i8))[0..d]));
        try vi_bad_op.checkPads();
        vi_bad_op.checked = true;
        try case.finish();
    }
}

test "gpu: quickgroup-attn PR-11 NAX 256-Q8 SDPA (WM=4/2 + 2-pass) and Flash-INT8 D=128 (BF16/F16) parity + planted control" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    try common.requireNax(ctx.dev.info, "quickgroup-attn PR-11 NAX INT8 SDPA");

    var rng = test_operands.Rng.init(0xA77E_0006);

    // Part A: 256-Q8 NAX SDPA (`WM=4/BQ=64` with 2-pass bit-exact handoff, and `WM=2/BQ=32` with window+sinks).
    const Q256Case = struct {
        name: []const u8,
        wm: u32,
        ql: usize,
        kl: usize,
        window: u32,
        check_two_pass: bool,
    };
    const q256_cases = [_]Q256Case{
        .{ .name = "wm4_bq64_sinks_twopass", .wm = 4, .ql = 80, .kl = 192, .window = 0, .check_two_pass = true },
        .{ .name = "wm2_bq32_window_sinks", .wm = 2, .ql = 50, .kl = 140, .window = 64, .check_two_pass = false },
    };

    for (q256_cases, 0..) |c, ci| {
        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0xA77E_6000 + @as(u64, ci) * 16 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .B = 1 }, .{ .one = &.{.B} });

        const h: usize = 8;
        const hkv: usize = 2;
        const d: usize = 256;
        const bq: usize = 16 * @as(usize, c.wm);
        const nq: usize = shared.ceilDiv(@intCast(c.ql), @intCast(bq));
        const nk: usize = shared.ceilDiv(@intCast(c.kl), shared.DENSE_BK);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

        const q_u16 = try allocator.alloc(u16, h * c.ql * d);
        defer allocator.free(q_u16);
        const q_f32 = try allocator.alloc(f32, h * c.ql * d);
        defer allocator.free(q_f32);
        const k_u16 = try allocator.alloc(u16, hkv * c.kl * d);
        defer allocator.free(k_u16);
        const k_f32 = try allocator.alloc(f32, hkv * c.kl * d);
        defer allocator.free(k_f32);
        const v_u16 = try allocator.alloc(u16, hkv * c.kl * d);
        defer allocator.free(v_u16);
        const v_f32 = try allocator.alloc(f32, hkv * c.kl * d);
        defer allocator.free(v_f32);
        const sinks_u16 = try allocator.alloc(u16, h);
        defer allocator.free(sinks_u16);
        const sinks_f32 = try allocator.alloc(f32, h);
        defer allocator.free(sinks_f32);
        fillBf16PseudoRandom(&rng, q_u16, q_f32, 0.8);
        fillBf16PseudoRandom(&rng, k_u16, k_f32, 0.8);
        fillBf16PseudoRandom(&rng, v_u16, v_f32, 0.8);
        fillBf16PseudoRandom(&rng, sinks_u16, sinks_f32, 1.2);
        {
            const gqa_q8 = h / hkv;
            const q_last = c.ql - 1;
            const k_last = c.kl - 1;
            const k_early: usize = if (c.window > 0 and k_last + 1 > c.window) (k_last + 1 - c.window) else 0;
            for (0..hkv) |hk| {
                const hi = hk * gqa_q8;
                const qr_off = (hi * c.ql + q_last) * d;
                const ke_off = (hk * c.kl + k_early) * d;
                const kl_off = (hk * c.kl + k_last) * d;
                const v_sign: f32 = if (hk % 2 == 0) 1.5 else -1.5;
                plantDominantKey(q_u16[qr_off..][0..d], q_f32[qr_off..][0..d], k_u16[ke_off..][0..d], k_f32[ke_off..][0..d], v_u16[ke_off..][0..d], v_f32[ke_off..][0..d], d, 0, 5.5, -v_sign);
                plantDominantKey(q_u16[qr_off..][0..d], q_f32[qr_off..][0..d], k_u16[kl_off..][0..d], k_f32[kl_off..][0..d], v_u16[kl_off..][0..d], v_f32[kl_off..][0..d], d, 0, 8.0, v_sign);
            }
        }

        const qi_host = try allocator.alloc(i8, h * c.ql * d);
        defer allocator.free(qi_host);
        const qs_host = try allocator.alloc(f32, h * nq);
        defer allocator.free(qs_host);
        const ki_host = try allocator.alloc(i8, hkv * c.kl * d);
        defer allocator.free(ki_host);
        const ks_host = try allocator.alloc(f32, hkv * nk);
        defer allocator.free(ks_host);
        shared.refInt8Quant(q_f32, null, 1, h, c.ql, d, bq, 1e-6, false, qi_host, qs_host);
        shared.refInt8Quant(k_f32, null, 1, hkv, c.kl, d, 32, 1e-6, false, ki_host, ks_host);

        const qi_op = try case.input("qi", .int8, &.{ 1, @intCast(h), @intCast(c.ql), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_i8 = qi_host } });
        const ki_op = try case.input("ki", .int8, &.{ 1, @intCast(hkv), @intCast(c.kl), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_i8 = ki_host } });
        const qs_op = try case.input("qs", .float32, &.{ 1, @intCast(h), @intCast(nq) }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = qs_host } });
        const ks_op = try case.input("ks", .float32, &.{ 1, @intCast(hkv), @intCast(nk) }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = ks_host } });
        const v_op = try case.input("v", .bfloat16, &.{ 1, @intCast(hkv), @intCast(c.kl), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = v_u16 } });
        const sinks_op = try case.input("sinks", .bfloat16, &.{@intCast(h)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = sinks_u16 } });
        const out_op = try case.output("out", .bfloat16, &.{ 1, @intCast(h), @intCast(c.ql), @intCast(d) }, .{ .layout = .packed_no_contract });

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try int8.denseNax256Q8SdpaPass(ctx.dev, &ctx.pipelines, &enc, qi_op.tensor, ki_op.tensor, qs_op.tensor, ks_op.tensor, v_op.tensor, out_op.tensor, .{
                .scale = scale,
                .causal = true,
                .window = c.window,
                .sinks = sinks_op.tensor,
                .wm = c.wm,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const out_ref = try allocator.alloc(f64, h * c.ql * d);
        defer allocator.free(out_ref);
        try shared.refDense256Q8F64(allocator, qi_host, ki_host, qs_host, ks_host, v_f32, sinks_f32, h, hkv, c.ql, c.kl, bq, @as(f64, scale), true, c.window, out_ref);

        const got_u16 = try out_op.logical(u16);
        for (got_u16, out_ref) |gu, rv| {
            const gv: f64 = @as(f64, qs.bf16ToF32(gu));
            const diff = @abs(gv - rv);
            if (diff > 1.5e-2 * @abs(rv) + 4e-3) {
                std.debug.print("[attn 256q8 {s}] FAIL diff={d:.6} (got={d:.6}, ref={d:.6})\n", .{ c.name, diff, gv, rv });
                return error.ParityMismatch;
            }
        }
        try out_op.checkPads();
        out_op.checked = true;

        if (c.check_two_pass) {
            const mid: u32 = @intCast(nk / 2);
            const state_op = try case.scratch("state", .float32, &.{ 1, @intCast(h), @intCast(nq * bq), @intCast(d + 2) }, .{ .layout = .packed_no_contract });
            const out2_op = try case.output("out2", .bfloat16, &.{ 1, @intCast(h), @intCast(c.ql), @intCast(d) }, .{ .layout = .packed_no_contract });
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try int8.denseNax256Q8SdpaPass(ctx.dev, &ctx.pipelines, &enc, qi_op.tensor, ki_op.tensor, qs_op.tensor, ks_op.tensor, v_op.tensor, out2_op.tensor, .{
                    .scale = scale,
                    .causal = true,
                    .window = c.window,
                    .sinks = sinks_op.tensor,
                    .wm = c.wm,
                    .kb_begin = 0,
                    .kb_end = mid,
                    .first_pass = true,
                    .last_pass = false,
                    .state_out = state_op.tensor,
                });
                enc.memoryBarrierBuffers();
                try int8.denseNax256Q8SdpaPass(ctx.dev, &ctx.pipelines, &enc, qi_op.tensor, ki_op.tensor, qs_op.tensor, ks_op.tensor, v_op.tensor, out2_op.tensor, .{
                    .scale = scale,
                    .causal = true,
                    .window = c.window,
                    .sinks = sinks_op.tensor,
                    .wm = c.wm,
                    .kb_begin = mid,
                    .kb_end = @intCast(nk),
                    .first_pass = false,
                    .last_pass = true,
                    .state_in = state_op.tensor,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
            try out2_op.expectEqual(u16, got_u16);
        }
        try case.finish();
    }

    // Part B: General Flash-INT8 D=128 (`q8_qkv`) — BF16 and FP16 store hooks + planted control.
    {
        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0xA77E_6200 });
        defer case.deinit();

        const h: usize = 8;
        const kvh: usize = 2;
        const lq: usize = 73;
        const seq_len: usize = 105;
        const d: usize = 128;
        const nb: usize = shared.ceilDiv(@intCast(seq_len), 32);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

        const q_u16 = try allocator.alloc(u16, h * lq * d);
        defer allocator.free(q_u16);
        const q_f32 = try allocator.alloc(f32, h * lq * d);
        defer allocator.free(q_f32);
        const k_u16 = try allocator.alloc(u16, kvh * seq_len * d);
        defer allocator.free(k_u16);
        const k_f32 = try allocator.alloc(f32, kvh * seq_len * d);
        defer allocator.free(k_f32);
        const v_u16 = try allocator.alloc(u16, kvh * seq_len * d);
        defer allocator.free(v_u16);
        const v_f32 = try allocator.alloc(f32, kvh * seq_len * d);
        defer allocator.free(v_f32);
        fillBf16PseudoRandom(&rng, q_u16, q_f32, 0.8);
        fillBf16PseudoRandom(&rng, k_u16, k_f32, 0.8);
        fillBf16PseudoRandom(&rng, v_u16, v_f32, 0.8);
        {
            const gqa_f8 = h / kvh;
            const q_last = lq - 1;
            const k_last = seq_len - 1;
            for (0..kvh) |hk| {
                const hi = hk * gqa_f8;
                const qr_off = (hi * lq + q_last) * d;
                const ke_off = (hk * seq_len + 0) * d;
                const kl_off = (hk * seq_len + k_last) * d;
                const v_sign: f32 = if (hk % 2 == 0) 1.5 else -1.5;
                plantDominantKey(q_u16[qr_off..][0..d], q_f32[qr_off..][0..d], k_u16[ke_off..][0..d], k_f32[ke_off..][0..d], v_u16[ke_off..][0..d], v_f32[ke_off..][0..d], d, 0, 5.5, -v_sign);
                plantDominantKey(q_u16[qr_off..][0..d], q_f32[qr_off..][0..d], k_u16[kl_off..][0..d], k_f32[kl_off..][0..d], v_u16[kl_off..][0..d], v_f32[kl_off..][0..d], d, 0, 8.0, v_sign);
            }
        }

        const vm_f32 = try allocator.alloc(f32, kvh * d);
        defer allocator.free(vm_f32);
        @memset(vm_f32, 0.0);
        for (0..kvh) |hk| {
            for (0..seq_len) |t| {
                for (0..d) |c| vm_f32[hk * d + c] = @max(vm_f32[hk * d + c], @abs(v_f32[(hk * seq_len + t) * d + c]));
            }
        }

        const qi_host = try allocator.alloc(i8, h * lq * d);
        defer allocator.free(qi_host);
        const qs_host = try allocator.alloc(f32, h * lq);
        defer allocator.free(qs_host);
        const ki_host = try allocator.alloc(i8, kvh * seq_len * d);
        defer allocator.free(ki_host);
        const ks_host = try allocator.alloc(f32, kvh * nb);
        defer allocator.free(ks_host);
        const vi_host = try allocator.alloc(i8, kvh * seq_len * d);
        defer allocator.free(vi_host);
        shared.refInt8Quant(q_f32, null, 1, h, lq, d, 1, 1e-6, true, qi_host, qs_host);
        shared.refInt8Quant(k_f32, null, 1, kvh, seq_len, d, 32, 1e-6, true, ki_host, ks_host);
        shared.refInt8Vprep(v_f32, vm_f32, kvh, seq_len, d, vi_host);

        const qi_op = try case.input("qi", .int8, &.{ @intCast(h), @intCast(lq), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_i8 = qi_host } });
        const ki_op = try case.input("ki", .int8, &.{ @intCast(kvh), @intCast(seq_len), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_i8 = ki_host } });
        const vi_op = try case.input("vi", .int8, &.{ @intCast(kvh), @intCast(seq_len), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_i8 = vi_host } });
        const qs_op = try case.input("qs", .float32, &.{ @intCast(h), @intCast(lq) }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = qs_host } });
        const ks_op = try case.input("ks", .float32, &.{ @intCast(kvh), @intCast(nb) }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = ks_host } });
        const vm_op = try case.input("vm", .float32, &.{ @intCast(kvh), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = vm_f32 } });
        const out_bf_op = try case.output("out_bf16", .bfloat16, &.{ @intCast(lq), @intCast(h), @intCast(d) }, .{ .layout = .packed_no_contract });
        const out_f16_op = try case.output("out_f16", .float16, &.{ @intCast(lq), @intCast(h), @intCast(d) }, .{ .layout = .packed_no_contract });

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try int8.flashInt8D128(ctx.dev, &ctx.pipelines, &enc, qi_op.tensor, ki_op.tensor, vi_op.tensor, qs_op.tensor, ks_op.tensor, vm_op.tensor, out_bf_op.tensor, scale);
            try int8.flashInt8D128(ctx.dev, &ctx.pipelines, &enc, qi_op.tensor, ki_op.tensor, vi_op.tensor, qs_op.tensor, ks_op.tensor, vm_op.tensor, out_f16_op.tensor, scale);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const out_ref = try allocator.alloc(f64, lq * h * d);
        defer allocator.free(out_ref);
        try shared.refFlashInt8D128F64(allocator, qi_host, ki_host, vi_host, qs_host, ks_host, vm_f32, h, kvh, lq, seq_len, @as(f64, scale), out_ref);

        const got_bf = try out_bf_op.logical(u16);
        for (got_bf, out_ref) |gu, rv| {
            const gv: f64 = @as(f64, qs.bf16ToF32(gu));
            const diff = @abs(gv - rv);
            if (diff > 1.5e-2 * @abs(rv) + 4e-3) {
                std.debug.print("[attn flash_int8 bf16] FAIL diff={d:.6} (got={d:.6}, ref={d:.6})\n", .{ diff, gv, rv });
                return error.ParityMismatch;
            }
        }
        try out_bf_op.checkPads();
        out_bf_op.checked = true;

        const got_f16 = try out_f16_op.logical(f16);
        for (got_f16, out_ref) |gh, rv| {
            const gv: f64 = @floatCast(gh);
            const diff = @abs(gv - rv);
            if (diff > 5e-3 * @abs(rv) + 2e-3) {
                std.debug.print("[attn flash_int8 f16] FAIL diff={d:.6} (got={d:.6}, ref={d:.6})\n", .{ diff, gv, rv });
                return error.ParityMismatch;
            }
        }
        try out_f16_op.checkPads();
        out_f16_op.checked = true;

        // Planted control: negate vi[0..128] -> output must change.
        for (0..d) |c| vi_host[c] = -vi_host[c];
        const vi_bad_op = try case.input("vi_bad", .int8, &.{ @intCast(kvh), @intCast(seq_len), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_i8 = vi_host } });
        const out_bad_op = try case.output("out_bad", .bfloat16, &.{ @intCast(lq), @intCast(h), @intCast(d) }, .{ .layout = .packed_no_contract });
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try int8.flashInt8D128(ctx.dev, &ctx.pipelines, &enc, qi_op.tensor, ki_op.tensor, vi_bad_op.tensor, qs_op.tensor, ks_op.tensor, vm_op.tensor, out_bad_op.tensor, scale);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expect(!std.mem.eql(u16, got_bf[0..d], (try out_bad_op.logical(u16))[0..d]));
        try out_bad_op.checkPads();
        out_bad_op.checked = true;
        try case.finish();
    }
}
