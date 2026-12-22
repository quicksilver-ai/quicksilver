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
const test_operands = @import("qs_test_operands");
const attn = @import("quickgroup_attn");
const bf16 = attn.bf16;
const shared = attn.shared;
const common = @import("common.zig");

fn fillBf16PseudoRandom(rng: *test_operands.Rng, dst_u16: []u16, dst_f32: []f32, scale: f32) void {
    for (dst_u16, dst_f32) |*u, *f| {
        const raw = rng.nextUnitF32() * scale;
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
    const q_op = try case.input("q", .bfloat16, &.{ 1, @intCast(h), @intCast(w), @intCast(d) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = q_u16 },
    });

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

    // Build a non-trivial branching verify tree for W=16 nodes (depths 0..7).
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
