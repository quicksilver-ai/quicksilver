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
const attn = @import("quickgroup_attn");
const bf16 = attn.bf16;
const shared = attn.shared;
const common = @import("common.zig");

fn allocT(arena: *qs.Arena, dims: []const usize, dt: qs.DType) !qs.Tensor {
    var d32: [8]i32 = undefined;
    for (dims, 0..) |v, i| d32[i] = @intCast(v);
    return arena.allocTensor(d32[0..dims.len], dt);
}

fn fillBf16PseudoRandom(rng: *std.Random.Xoshiro256, dst_u16: []u16, dst_f32: []f32, scale: f32) void {
    const r = rng.random();
    for (dst_u16, dst_f32) |*u, *f| {
        const raw = (r.float(f32) * 2.0 - 1.0) * scale;
        const b = qs.f32ToBf16(raw);
        u.* = b;
        f.* = qs.bf16ToF32(b);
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

    var arena = try qs.Arena.init(ctx.dev, 32 * 1024 * 1024);
    defer arena.deinit();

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

    var rng = std.Random.Xoshiro256.init(0xA77E_0001);
    for (cases) |c| {
        try arena.reset();
        const q_n = c.h * c.ql * c.dk;
        const k_n = c.hkv * c.kl * c.dk;
        const v_n = c.hkv * c.kl * c.dv;
        const o_n = c.h * c.ql * c.dv;

        const q_t = try allocT(&arena, &.{ 1, c.h, c.ql, c.dk }, .bfloat16);
        const k_t = try allocT(&arena, &.{ 1, c.hkv, c.kl, c.dk }, .bfloat16);
        const v_t = try allocT(&arena, &.{ 1, c.hkv, c.kl, c.dv }, .bfloat16);
        const out_t = try allocT(&arena, &.{ 1, c.h, c.ql, c.dv }, .bfloat16);

        const q_f32 = try allocator.alloc(f32, q_n);
        defer allocator.free(q_f32);
        const k_f32 = try allocator.alloc(f32, k_n);
        defer allocator.free(k_f32);
        const v_f32 = try allocator.alloc(f32, v_n);
        defer allocator.free(v_f32);
        fillBf16PseudoRandom(&rng, q_t.hostSlice(u16).?[0..q_n], q_f32, 0.8);
        fillBf16PseudoRandom(&rng, k_t.hostSlice(u16).?[0..k_n], k_f32, 0.8);
        fillBf16PseudoRandom(&rng, v_t.hostSlice(u16).?[0..v_n], v_f32, 0.8);
        @memset(out_t.hostSlice(u16).?[0..o_n], 0x1111);

        var sinks_f32_opt: ?[]f32 = null;
        defer if (sinks_f32_opt) |s| allocator.free(s);
        const sinks_t_opt: ?qs.Tensor = if (c.use_sinks) blk: {
            const st = try allocT(&arena, &.{c.h}, .bfloat16);
            const sf = try allocator.alloc(f32, c.h);
            fillBf16PseudoRandom(&rng, st.hostSlice(u16).?[0..c.h], sf, 1.5);
            sinks_f32_opt = sf;
            break :blk st;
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
            try bf16.denseNaxSdpaPass(ctx.dev, &ctx.pipelines, &enc, q_t, k_t, v_t, out_t, .{
                .scale = scale,
                .causal = c.causal,
                .window = c.window,
                .sinks = sinks_t_opt,
                .wn_override = c.wn_override,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const got_u16 = out_t.hostSlice(u16).?[0..o_n];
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

        // Verify 2-pass key-range handoff is bit-exact 0-ULP vs single pass.
        if (c.check_two_pass) {
            const wn: u32 = c.wn_override orelse 2;
            const bq: u32 = 16 * (4 / wn);
            const nq: u32 = shared.ceilDiv(@intCast(c.ql), bq);
            const nk: u32 = shared.ceilDiv(@intCast(c.kl), shared.DENSE_BK);
            const mid: u32 = nk / 2;

            const state_t = try allocT(&arena, &.{ 1, c.h, nq * bq, c.dv + 2 }, .float32);
            const out2_t = try allocT(&arena, &.{ 1, c.h, c.ql, c.dv }, .bfloat16);
            @memset(out2_t.hostSlice(u16).?[0..o_n], 0x2222);

            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try bf16.denseNaxSdpaPass(ctx.dev, &ctx.pipelines, &enc, q_t, k_t, v_t, out2_t, .{
                    .scale = scale,
                    .causal = c.causal,
                    .window = c.window,
                    .sinks = sinks_t_opt,
                    .wn_override = c.wn_override,
                    .kb_begin = 0,
                    .kb_end = mid,
                    .first_pass = true,
                    .last_pass = false,
                    .state_out = state_t,
                });
                enc.memoryBarrierBuffers();
                try bf16.denseNaxSdpaPass(ctx.dev, &ctx.pipelines, &enc, q_t, k_t, v_t, out2_t, .{
                    .scale = scale,
                    .causal = c.causal,
                    .window = c.window,
                    .sinks = sinks_t_opt,
                    .wn_override = c.wn_override,
                    .kb_begin = mid,
                    .kb_end = nk,
                    .first_pass = false,
                    .last_pass = true,
                    .state_in = state_t,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }

            try std.testing.expectEqualSlices(u16, got_u16, out2_t.hostSlice(u16).?[0..o_n]);

            // Planted control: perturbing one key row inside the active causal window must break parity.
            k_t.hostSlice(u16).?[0] ^= 0x3F80;
            const out_bad = try allocT(&arena, &.{ 1, c.h, c.ql, c.dv }, .bfloat16);
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try bf16.denseNaxSdpaPass(ctx.dev, &ctx.pipelines, &enc, q_t, k_t, v_t, out_bad, .{
                    .scale = scale,
                    .causal = c.causal,
                    .window = c.window,
                    .sinks = sinks_t_opt,
                    .wn_override = c.wn_override,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expect(!std.mem.eql(u16, got_u16, out_bad.hostSlice(u16).?[0..o_n]));
        }
    }
}

test "gpu: quickgroup-attn BF16 lane D=256 split-KV strided chain + verify tree + W=16 vs W=1 row invariance" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    try common.requireNax(ctx.dev.info, "quickgroup-attn BF16 lane D=256");

    var arena = try qs.Arena.init(ctx.dev, 48 * 1024 * 1024);
    defer arena.deinit();

    const h: usize = 8;
    const hkv: usize = 2;
    const gqa: usize = h / hkv;
    const d: usize = 256;
    const committed: u32 = 580; // > CK=512 and non-multiple of TK=64 -> exercises partial + tail + merge
    const w: usize = 16;
    const max_depth: u32 = 7;
    const n_slots: usize = committed + w + 8;
    const row_stride: usize = d + 64; // non-contiguous KV stride proves strided indexing

    var rng = std.Random.Xoshiro256.init(0xA77E_0002);
    const q_t = try allocT(&arena, &.{ 1, h, w, d }, .bfloat16);
    const q_f32 = try allocator.alloc(f32, h * w * d);
    defer allocator.free(q_f32);
    fillBf16PseudoRandom(&rng, q_t.hostSlice(u16).?[0 .. h * w * d], q_f32, 0.7);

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

    // Build strided KV backing storage with NaN guard padding in stride gaps.
    const k_backing = try allocT(&arena, &.{ 1, hkv, n_slots, row_stride }, .bfloat16);
    const v_backing = try allocT(&arena, &.{ 1, hkv, n_slots, row_stride }, .bfloat16);
    const kb_s = k_backing.hostSlice(u16).?;
    const vb_s = v_backing.hostSlice(u16).?;
    @memset(kb_s, 0x7E00);
    @memset(vb_s, 0x7E00);
    for (0..hkv) |hk| {
        for (0..n_slots) |s| {
            const src_off = (hk * n_slots + s) * d;
            const dst_off = (hk * n_slots + s) * row_stride;
            @memcpy(kb_s[dst_off..][0..d], k_packed_u16[src_off..][0..d]);
            @memcpy(vb_s[dst_off..][0..d], v_packed_u16[src_off..][0..d]);
        }
    }
    var k_t = k_backing;
    k_t.shape = .{ 1, @intCast(hkv), @intCast(n_slots), @intCast(d), 0, 0, 0, 0 };
    k_t.strides = .{ @intCast(hkv * n_slots * row_stride), @intCast(n_slots * row_stride), @intCast(row_stride), 1, 0, 0, 0, 0 };
    var v_t = v_backing;
    v_t.shape = k_t.shape;
    v_t.strides = k_t.strides;

    // Build a non-trivial branching verify tree for W=16 nodes (depths 0..7).
    const maxd_cols: usize = @as(usize, max_depth) + 1;
    const paths_t = try allocT(&arena, &.{ w, maxd_cols }, .int32);
    const depths_t = try allocT(&arena, &.{w}, .int32);
    const paths_i32 = paths_t.hostSlice(i32).?[0 .. w * maxd_cols];
    const depths_i32 = depths_t.hostSlice(i32).?[0..w];
    @memset(paths_i32, 0);
    for (0..w) |node| {
        const dep: usize = node % maxd_cols;
        depths_i32[node] = @intCast(dep);
        for (0..dep + 1) |lvl| {
            // Relative physical slot offset from `committed` (resolved by TreePathResolver as `committed + paths[...]`).
            paths_i32[node * maxd_cols + lvl] = @intCast((node + lvl * 3) % w);
        }
    }

    const out_t = try allocT(&arena, &.{ 1, h, w, d }, .bfloat16);
    const geo = try bf16.computeLaneGeometry(h, hkv, w, committed, max_depth);
    const a_rows = @as(usize, geo.hkv) * @max(@as(usize, geo.ca), 1) * geo.rpa;
    const b_rows = @as(usize, geo.hkv) * geo.ncb * geo.w * 16;
    const scratch: bf16.LaneScratch = .{
        .poa = try allocT(&arena, &.{a_rows * d}, .float32),
        .pma = try allocT(&arena, &.{a_rows}, .float32),
        .pla = try allocT(&arena, &.{a_rows}, .float32),
        .pob = try allocT(&arena, &.{b_rows * d}, .float32),
        .pmb = try allocT(&arena, &.{b_rows}, .float32),
        .plb = try allocT(&arena, &.{b_rows}, .float32),
    };

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try bf16.laneAttnSdpaD256(ctx.dev, &ctx.pipelines, &enc, q_t, k_t, v_t, paths_t, depths_t, out_t, scratch, committed, max_depth, scale);
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Validate every (head, node) row against float64 reference.
    const got_u16 = out_t.hostSlice(u16).?[0 .. h * w * d];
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

    // Batch-invariance check: run node 0 alone (W=1) and assert bit-exact 0-ULP match with W=16 row 0.
    const q1_t = try allocT(&arena, &.{ 1, h, 1, d }, .bfloat16);
    const q1_s = q1_t.hostSlice(u16).?;
    const q_s = q_t.hostSlice(u16).?;
    for (0..h) |hi| {
        @memcpy(q1_s[hi * d ..][0..d], q_s[(hi * w + 0) * d ..][0..d]);
    }
    const p1_t = try allocT(&arena, &.{ 1, maxd_cols }, .int32);
    @memcpy(p1_t.hostSlice(i32).?[0..maxd_cols], paths_i32[0..maxd_cols]);
    const d1_t = try allocT(&arena, &.{1}, .int32);
    d1_t.hostSlice(i32).?[0] = depths_i32[0];
    const o1_t = try allocT(&arena, &.{ 1, h, 1, d }, .bfloat16);

    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try bf16.laneAttnSdpaD256(ctx.dev, &ctx.pipelines, &enc, q1_t, k_t, v_t, p1_t, d1_t, o1_t, scratch, committed, max_depth, scale);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const o1_u16 = o1_t.hostSlice(u16).?;
    for (0..h) |hi| {
        try std.testing.expectEqualSlices(u16, got_u16[(hi * w + 0) * d ..][0..d], o1_u16[hi * d ..][0..d]);
    }

    // Planted control: corrupting the verify-tree slot for node 0 must change node 0's output.
    const slot0: usize = @as(usize, committed) + @as(usize, @intCast(paths_i32[0]));
    vb_s[slot0 * row_stride] ^= 0x3F80;
    const o1_bad = try allocT(&arena, &.{ 1, h, 1, d }, .bfloat16);
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try bf16.laneAttnSdpaD256(ctx.dev, &ctx.pipelines, &enc, q1_t, k_t, v_t, p1_t, d1_t, o1_bad, scratch, committed, max_depth, scale);
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expect(!std.mem.eql(u16, o1_u16[0..d], o1_bad.hostSlice(u16).?[0..d]));
}

test "gpu: quickgroup-attn BF16 QKV packed-page affine 4/8-bit KV f64 parity + planted control" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    try common.requireNax(ctx.dev.info, "quickgroup-attn BF16 QKV packed-page");

    var arena = try qs.Arena.init(ctx.dev, 32 * 1024 * 1024);
    defer arena.deinit();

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

    var rng = std.Random.Xoshiro256.init(0xA77E_0003);
    for (cases) |c| {
        try arena.reset();
        const q_u16 = try allocator.alloc(u16, h * c.tq * c.dk);
        defer allocator.free(q_u16);
        const q_f32 = try allocator.alloc(f32, h * c.tq * c.dk);
        defer allocator.free(q_f32);
        fillBf16PseudoRandom(&rng, q_u16, q_f32, 0.8);

        // Pack `q_padded [HKV, 16, DK]` with row layout `g * tq + qi`.
        const qp_t = try allocT(&arena, &.{ hkv, m_pad, c.dk }, .bfloat16);
        const qp_u16 = qp_t.hostSlice(u16).?[0 .. hkv * m_pad * c.dk];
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
        const kq_t = try allocT(&arena, &.{ hkv, c.tk, words }, .uint32);
        @memcpy(kq_t.hostSlice(u32).?[0 .. hkv * c.tk * words], kq_data.packed_u32);
        const ksc_t = try allocT(&arena, &.{ hkv, c.tk, ng }, .bfloat16);
        @memcpy(ksc_t.hostSlice(u16).?[0 .. hkv * c.tk * ng], kq_data.scales_u16);
        const kbi_t = try allocT(&arena, &.{ hkv, c.tk, ng }, .bfloat16);
        @memcpy(kbi_t.hostSlice(u16).?[0 .. hkv * c.tk * ng], kq_data.biases_u16);

        const vq_t = try allocT(&arena, &.{ hkv, c.tk, words }, .uint32);
        @memcpy(vq_t.hostSlice(u32).?[0 .. hkv * c.tk * words], vq_data.packed_u32);
        const vsc_t = try allocT(&arena, &.{ hkv, c.tk, ng }, .bfloat16);
        @memcpy(vsc_t.hostSlice(u16).?[0 .. hkv * c.tk * ng], vq_data.scales_u16);
        const vbi_t = try allocT(&arena, &.{ hkv, c.tk, ng }, .bfloat16);
        @memcpy(vbi_t.hostSlice(u16).?[0 .. hkv * c.tk * ng], vq_data.biases_u16);

        const split_rows = hkv * c.nsplit * m_pad;
        const po_t = try allocT(&arena, &.{split_rows * c.dk}, .float32);
        const pm_t = try allocT(&arena, &.{split_rows}, .float32);
        const pl_t = try allocT(&arena, &.{split_rows}, .float32);
        const out_t = try allocT(&arena, &.{ h, c.tq, c.dk }, .bfloat16);

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.dk)));
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try bf16.qkvPackedAttn(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                qp_t,
                kq_t,
                ksc_t,
                kbi_t,
                vq_t,
                vsc_t,
                vbi_t,
                po_t,
                pm_t,
                pl_t,
                out_t,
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

        const got_u16 = out_t.hostSlice(u16).?[0 .. h * c.tq * c.dk];
        for (got_u16, out_ref, out_bound) |gu, rv, bv| {
            const gv: f64 = @as(f64, qs.bf16ToF32(gu));
            const diff = @abs(gv - rv);
            if (diff > bv * 1.5 + 1e-3) {
                std.debug.print("[attn qkv_packed D={d} B={d}] FAIL diff={d:.6} > bound={d:.6}\n", .{ c.dk, c.bits, diff, bv });
                return error.ParityMismatch;
            }
        }

        // Planted control (`next_head`): head 0's GPU output must NOT match head 1's reference.
        var max_wrong_head_diff: f64 = 0.0;
        const head0_got = got_u16[0..c.dk];
        const head1_ref = out_ref[gqa * c.tq * c.dk ..][0..c.dk];
        for (head0_got, head1_ref) |gu, r1| {
            max_wrong_head_diff = @max(max_wrong_head_diff, @abs(@as(f64, qs.bf16ToF32(gu)) - r1));
        }
        try std.testing.expect(max_wrong_head_diff > 0.05);
    }
}
