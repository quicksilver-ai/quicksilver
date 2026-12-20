// SPDX-License-Identifier: Apache-2.0
//! G5 validate-and-copy races: `zig build g5-validate-bench-build -Dmicrobench=<llm-test-infra @ 80bdd4f>`.
//! Not for merge. Design: work/quicksilver-bees/mlx-abi/gather-materialize/g5-mechanism.md, option (b2).
//!
//! The candidate pass is `qs_g5_validate_copy_u32` (this file's own Metal source, not product code): one thread per
//! index reads the index array, writes a contiguous uint32 copy where an entry >= limit becomes limit - 1 (monotone,
//! so sorted input stays sorted), and sets a device fault word when any entry was out of range.
//!
//! Each row times a control beside a candidate through microbench's paired sampler and checks the candidate:
//!   - G5/pass_copy_count<n>: the control is today's contiguous index copy (`ops.copyStrided`, the copy that
//!     `ensureContiguousBox` encodes, on a uint32 [n] array); the candidate is the validate-and-copy pass.
//!     Both copies must equal the input and the fault word must stay 0.
//!   - G5/layer_count<n>: the control is the served `qs_gather_qmm_affine_bf16` for gate_up (N = 2I, K = H), a
//!     barrier, then down (N = H, K = I), as the #580 bench encodes them; the candidate is the validate pass, a
//!     barrier, then the same two gathers reading the sanitized copy. One validate per layer (gate_up and down share
//!     the expert ids). The two gathers' outputs must be byte-identical across arms and the fault word must stay 0.
//!
//! Shapes default to the served MoE (H 2048, I 512, E 256, topk 8, Q4-G64 bf16); G5_H, G5_I, G5_E and G5_TOPK override
//! them. Counts are T * topk for T = 1 (decode) and T = 512 (prefill). Routing is synthetic: uint32 expert ids,
//! distinct within each token, unsorted (router order).
//!
//! G5_CHECK_ONLY=1 skips the timed tests and runs only the untimed check test (laptop correctness; no timing).

const std = @import("std");
const qs = @import("quicksilver");
const mb = @import("microbench_core");
const m = qs.mlx;

const g5_msl =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\struct QsG5ValidateParams { uint count; uint limit; };
    \\
    \\kernel void qs_g5_validate_copy_u32(
    \\    const device uint* idx     [[buffer(0)]],
    \\    device uint* out           [[buffer(1)]],
    \\    device atomic_uint* fault  [[buffer(2)]],
    \\    constant QsG5ValidateParams& p [[buffer(3)]],
    \\    uint gid                   [[thread_position_in_grid]]) {
    \\    if (gid >= p.count) return;
    \\    const uint v = idx[gid];
    \\    const bool bad = v >= p.limit;
    \\    out[gid] = bad ? p.limit - 1u : v;
    \\    if (bad) atomic_fetch_or_explicit(fault, 1u, memory_order_relaxed);
    \\}
;

const QsG5ValidateParams = extern struct { count: u32, limit: u32 };

const QsGatherMmParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    E: u32,
    lhs_rows: u32,
    has_lhs_idx: u32,
    has_rhs_idx: u32,
    transpose_w: u32,
    group_size: u32,
    bits: u32,
    lhs_is_u32: u32,
    rhs_is_u32: u32,
};

const bits: u32 = 4;
const group_size: u32 = 64;
const tokens = [_]u32{ 1, 512 };

// ── Shapes ──────────────────────────────────────────────────────────────────

const Model = struct { H: u32, I: u32, E: u32, topk: u32 };

fn envU32(name: [*:0]const u8, default: u32) u32 {
    const v = std.c.getenv(name) orelse return default;
    return std.fmt.parseInt(u32, std.mem.span(v), 10) catch default;
}

fn model() Model {
    return .{ .H = envU32("G5_H", 2048), .I = envU32("G5_I", 512), .E = envU32("G5_E", 256), .topk = envU32("G5_TOPK", 8) };
}

fn checkOnly() bool {
    const v = std.c.getenv("G5_CHECK_ONLY") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

// ── Device tensors ──────────────────────────────────────────────────────────

const Owned = struct {
    buf: qs.Buffer,
    t: qs.Tensor,

    fn init(q: *qs.Context, shape: []const i32, dt: qs.DType) !Owned {
        var n: usize = 1;
        for (shape) |d| n *= @intCast(d);
        var buf = try q.allocBuffer(@max(16, n * dt.byteSize()));
        errdefer buf.deinit();
        var t = try qs.Tensor.initContiguous(buf.raw, 0, buf.ptr, shape, dt);
        // #575: every tensor bound to an encoder carries its buffer's hold.
        t.owner = buf.ownerHold();
        return .{ .buf = buf, .t = t };
    }

    fn deinit(self: *Owned) void {
        self.buf.deinit();
    }

    fn bytes(self: Owned) []const u8 {
        return self.buf.sliceAs(u8, self.t.nbytes()).?;
    }

    fn words(self: Owned) []u32 {
        return self.t.hostSlice(u32).?;
    }
};

const Rng = struct {
    s: u64,
    fn next(r: *Rng) u64 {
        r.s ^= r.s << 13;
        r.s ^= r.s >> 7;
        r.s ^= r.s << 17;
        return r.s;
    }
    /// Uniform in [-1, 1).
    fn unit(r: *Rng) f32 {
        return @as(f32, @floatFromInt(r.next() >> 40)) / @as(f32, 1 << 23) - 1.0;
    }
};

fn fillWords(o: Owned, seed: u64) void {
    var r: Rng = .{ .s = seed | 1 };
    for (o.words()) |*v| v.* = @truncate(r.next());
}

fn fillBf16(o: Owned, seed: u64, scale: f32, offset: f32) void {
    var r: Rng = .{ .s = seed | 1 };
    for (o.t.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(offset + scale * r.unit());
}

/// Expert ids [tokens * topk], distinct within each token, unsorted, as a router's top-k returns them.
fn routes(dst: []u32, topk: u32, E: u32, seed: u64) void {
    var r: Rng = .{ .s = seed | 1 };
    for (dst, 0..) |*d, i| {
        const first = i - i % topk;
        var e: u32 = @intCast(r.next() % E);
        while (std.mem.indexOfScalar(u32, dst[first..i], e) != null) e = @intCast(r.next() % E);
        d.* = e;
    }
}

// ── Encoding ────────────────────────────────────────────────────────────────

fn validatePipeline(q: *qs.Context) !qs.Pipeline {
    return q.pipelines.getOrCompileBundle(q.dev, .{ .fn_name_z = "qs_g5_validate_copy_u32", .msl_source = g5_msl, .math_mode = .precise });
}

fn gatherPipeline(q: *qs.Context) !qs.Pipeline {
    return q.pipelines.getOrCompileBundle(q.dev, .{ .fn_name_z = "qs_gather_qmm_affine_bf16", .msl_source = m.ELEM_OPS_MSL, .math_mode = .precise });
}

/// One thread per index, threadgroups of up to 256 (the grid rule of mlx.zig's index casts, `qs_cast_any`).
fn encodeValidate(enc: *qs.Encoder, pso: qs.Pipeline, src: qs.Tensor, dst: qs.Tensor, fault: qs.Tensor, limit: u32) !void {
    const p: QsG5ValidateParams = .{ .count = @intCast(src.elemCount()), .limit = limit };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setTensor(fault, 2);
    try enc.setBytes(&p, @sizeOf(QsG5ValidateParams), 3);
    try enc.dispatchThreads(.{ p.count, 1, 1 }, .{ @min(p.count, 256), 1, 1 });
}

const Gather = struct {
    x: qs.Tensor,
    w: qs.Tensor,
    sc: qs.Tensor,
    bi: qs.Tensor,
    lhs: qs.Tensor,
    p: QsGatherMmParams,
};

/// The served dispatch of `mlx_gather_qmm` (mlx.zig), as the #580 bench encodes it.
fn encodeGather(enc: *qs.Encoder, pso: qs.Pipeline, g: Gather, rhs: qs.Tensor, out: qs.Tensor) !void {
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(g.x, 0);
    try enc.setTensorReadOnly(g.w, 1);
    try enc.setTensorReadOnly(g.sc, 2);
    try enc.setTensorReadOnly(g.bi, 3);
    try enc.setTensorReadOnly(g.lhs, 4);
    try enc.setTensorReadOnly(rhs, 5);
    try enc.setTensor(out, 6);
    try enc.setBytes(&g.p, @sizeOf(QsGatherMmParams), 7);
    try enc.dispatchThreadgroups(.{ g.p.M, (g.p.N + 7) / 8, 1 }, .{ 64, 1, 1 });
}

// ── Reporting ───────────────────────────────────────────────────────────────

fn report(key: []const u8, format: []const u8, t: [2]mb.Timing, ok: bool) void {
    _ = mb.profile(key, t[0].med);
    mb.row(.{ .shape = key, .arm = "control", .format = format, .t = t[0], .control_ns = t[0].med, .bits = .same });
    mb.row(.{ .shape = key, .arm = "candidate", .format = format, .t = t[1], .control_ns = t[0].med, .bits = if (ok) .same else .differ });
}

/// Times the pair (timed) or runs each arm once (check only), then checks the candidate; one RACEROW pair when timed.
fn race(comptime Ctx: type, c: *Ctx, key: []const u8, format: []const u8, timed: bool) !void {
    var t: [2]mb.Timing = undefined;
    if (timed) {
        t = try mb.timePairSubmit(.{ .reference, .candidate }, c, Ctx.runA, Ctx.runB, null);
    } else {
        try c.runA();
        try c.runB();
    }
    const same = c.same();
    const fault = c.fault.words()[0];
    if (timed) report(key, format, t, same and fault == 0);
    if (!same) {
        std.debug.print("G5_PARITY_FAIL {s}: control and candidate bytes differ\n", .{key});
        return error.ParityMismatch;
    }
    if (fault != 0) {
        std.debug.print("G5_FAULT_FAIL {s}: fault word {d} on in-range indices\n", .{ key, fault });
        return error.UnexpectedFault;
    }
    if (!timed) std.debug.print("G5_CHECK {s}: control and candidate bytes match, fault word 0\n", .{key});
}

// ── Rows ────────────────────────────────────────────────────────────────────

const PassCtx = struct {
    q: *qs.Context,
    validate: qs.Pipeline,
    src: Owned,
    out: [2]Owned,
    fault: Owned,
    limit: u32,

    fn runA(c: *PassCtx) anyerror!void {
        var cb = try c.q.beginCommandBuffer(true);
        var enc = try cb.beginComputeConcurrent();
        try qs.ops.copyStrided(c.q.dev, &c.q.pipelines, &enc, c.src.t, c.out[0].t);
        enc.end();
        _ = try cb.commitAndWait();
    }

    fn runB(c: *PassCtx) anyerror!void {
        var cb = try c.q.beginCommandBuffer(true);
        var enc = try cb.beginComputeConcurrent();
        try encodeValidate(&enc, c.validate, c.src.t, c.out[1].t, c.fault.t, c.limit);
        enc.end();
        _ = try cb.commitAndWait();
    }

    fn same(c: *PassCtx) bool {
        return std.mem.eql(u8, c.out[0].bytes(), c.src.bytes()) and std.mem.eql(u8, c.out[1].bytes(), c.src.bytes());
    }
};

fn passRow(q: *qs.Context, md: Model, T: u32, timed: bool) !void {
    const count = T * md.topk;
    var c: PassCtx = .{
        .q = q,
        .validate = try validatePipeline(q),
        .src = try Owned.init(q, &.{@intCast(count)}, .uint32),
        .out = .{ try Owned.init(q, &.{@intCast(count)}, .uint32), try Owned.init(q, &.{@intCast(count)}, .uint32) },
        .fault = try Owned.init(q, &.{4}, .uint32),
        .limit = md.E,
    };
    defer {
        c.src.deinit();
        for (&c.out) |*o| o.deinit();
        c.fault.deinit();
    }
    routes(c.src.words(), md.topk, md.E, @as(u64, T) << 8 | 0x55);
    // Distinct sentinels: a copy that did not run cannot match the input.
    @memset(c.out[0].words(), 0x5a5a5a5a);
    @memset(c.out[1].words(), 0xa5a5a5a5);
    @memset(c.fault.words(), 0);

    var kbuf: [96]u8 = undefined;
    const key = try std.fmt.bufPrint(&kbuf, "G5/pass_copy_count{d}", .{count});
    try race(PassCtx, &c, key, "u32", timed);
}

const LayerCtx = struct {
    q: *qs.Context,
    validate: qs.Pipeline,
    gather: qs.Pipeline,
    gate_up: Gather,
    down: Gather,
    rhs: Owned,
    rhs_safe: Owned,
    fault: Owned,
    E: u32,
    out_gate_up: [2]Owned,
    out_down: [2]Owned,

    /// gate_up, a barrier standing for the activation between them in the served layer, then down.
    fn encodeLayer(c: *LayerCtx, enc: *qs.Encoder, rhs: qs.Tensor, arm: usize) !void {
        try encodeGather(enc, c.gather, c.gate_up, rhs, c.out_gate_up[arm].t);
        enc.memoryBarrierBuffers();
        try encodeGather(enc, c.gather, c.down, rhs, c.out_down[arm].t);
    }

    fn runA(c: *LayerCtx) anyerror!void {
        var cb = try c.q.beginCommandBuffer(true);
        var enc = try cb.beginComputeConcurrent();
        try c.encodeLayer(&enc, c.rhs.t, 0);
        enc.end();
        _ = try cb.commitAndWait();
    }

    fn runB(c: *LayerCtx) anyerror!void {
        var cb = try c.q.beginCommandBuffer(true);
        var enc = try cb.beginComputeConcurrent();
        try encodeValidate(&enc, c.validate, c.rhs.t, c.rhs_safe.t, c.fault.t, c.E);
        enc.memoryBarrierBuffers();
        try c.encodeLayer(&enc, c.rhs_safe.t, 1);
        enc.end();
        _ = try cb.commitAndWait();
    }

    fn same(c: *LayerCtx) bool {
        return std.mem.eql(u8, c.rhs_safe.bytes(), c.rhs.bytes()) and
            std.mem.eql(u8, c.out_gate_up[0].bytes(), c.out_gate_up[1].bytes()) and
            std.mem.eql(u8, c.out_down[0].bytes(), c.out_down[1].bytes());
    }
};

/// One projection's operands: x [lhs_rows, K] bf16, Q4-G64 weights [E, N, K/8], lhs ids, as the #580 bench builds them.
const Proj = struct {
    x: Owned,
    w: Owned,
    sc: Owned,
    bi: Owned,
    lhs: Owned,

    fn init(q: *qs.Context, md: Model, T: u32, down: bool) !Proj {
        const N: u32 = if (down) md.H else 2 * md.I;
        const K: u32 = if (down) md.I else md.H;
        const count = T * md.topk;
        const lhs_rows: u32 = if (down) count else T;
        const seed: u64 = @as(u64, T) << 8 | @intFromBool(down);
        var p: Proj = undefined;
        p.x = try Owned.init(q, &.{ @intCast(lhs_rows), @intCast(K) }, .bfloat16);
        errdefer p.x.deinit();
        p.w = try Owned.init(q, &.{ @intCast(md.E), @intCast(N), @intCast(K * bits / 32) }, .uint32);
        errdefer p.w.deinit();
        p.sc = try Owned.init(q, &.{ @intCast(md.E), @intCast(N), @intCast(K / group_size) }, .bfloat16);
        errdefer p.sc.deinit();
        p.bi = try Owned.init(q, &.{ @intCast(md.E), @intCast(N), @intCast(K / group_size) }, .bfloat16);
        errdefer p.bi.deinit();
        p.lhs = try Owned.init(q, &.{@intCast(count)}, .uint32);
        fillBf16(p.x, seed ^ 0x11, 1.0, 0);
        fillWords(p.w, seed ^ 0x22);
        fillBf16(p.sc, seed ^ 0x33, 0.004, 0.01);
        fillBf16(p.bi, seed ^ 0x44, 0.02, -0.04);
        for (p.lhs.words(), 0..) |*v, i| v.* = @intCast(if (down) i else i / md.topk);
        return p;
    }

    fn deinit(p: *Proj) void {
        p.x.deinit();
        p.w.deinit();
        p.sc.deinit();
        p.bi.deinit();
        p.lhs.deinit();
    }

    fn gather(p: Proj, md: Model, T: u32, down: bool) Gather {
        const count = T * md.topk;
        return .{
            .x = p.x.t,
            .w = p.w.t,
            .sc = p.sc.t,
            .bi = p.bi.t,
            .lhs = p.lhs.t,
            .p = .{
                .M = count,
                .N = if (down) md.H else 2 * md.I,
                .K = if (down) md.I else md.H,
                .E = md.E,
                .lhs_rows = if (down) count else T,
                .has_lhs_idx = 1,
                .has_rhs_idx = 1,
                .transpose_w = 1,
                .group_size = group_size,
                .bits = bits,
                .lhs_is_u32 = 1,
                .rhs_is_u32 = 1,
            },
        };
    }
};

fn layerRow(q: *qs.Context, md: Model, T: u32, timed: bool) !void {
    const count = T * md.topk;
    var gu = try Proj.init(q, md, T, false);
    defer gu.deinit();
    var dn = try Proj.init(q, md, T, true);
    defer dn.deinit();
    var c: LayerCtx = .{
        .q = q,
        .validate = try validatePipeline(q),
        .gather = try gatherPipeline(q),
        .gate_up = gu.gather(md, T, false),
        .down = dn.gather(md, T, true),
        .rhs = try Owned.init(q, &.{@intCast(count)}, .uint32),
        .rhs_safe = try Owned.init(q, &.{@intCast(count)}, .uint32),
        .fault = try Owned.init(q, &.{4}, .uint32),
        .E = md.E,
        .out_gate_up = .{ try Owned.init(q, &.{ @intCast(count), @intCast(2 * md.I) }, .bfloat16), try Owned.init(q, &.{ @intCast(count), @intCast(2 * md.I) }, .bfloat16) },
        .out_down = .{ try Owned.init(q, &.{ @intCast(count), @intCast(md.H) }, .bfloat16), try Owned.init(q, &.{ @intCast(count), @intCast(md.H) }, .bfloat16) },
    };
    defer {
        c.rhs.deinit();
        c.rhs_safe.deinit();
        c.fault.deinit();
        for (&c.out_gate_up) |*o| o.deinit();
        for (&c.out_down) |*o| o.deinit();
    }
    routes(c.rhs.words(), md.topk, md.E, @as(u64, T) << 8 | 0x55);
    @memset(c.rhs_safe.words(), 0xa5a5a5a5);
    @memset(c.fault.words(), 0);

    var kbuf: [128]u8 = undefined;
    const key = try std.fmt.bufPrint(&kbuf, "G5/layer_count{d}_E{d}_H{d}_I{d}", .{ count, md.E, md.H, md.I });
    try race(LayerCtx, &c, key, "q4_g64_bf16", timed);
}

/// Untimed: out-of-range ids (E, E + 1, E + 7, 0xffffffff, i.e. int32 -1 read as uint32) in a sorted array set the
/// fault word, each becomes E - 1, the in-range ids are unchanged, and the copy stays sorted.
fn faultCheck(q: *qs.Context, md: Model) !void {
    const E = md.E;
    const input = [_]u32{ 0, 1, E / 2, E - 1, E, E + 1, E + 7, 0xffffffff };
    const n: i32 = input.len;
    var src = try Owned.init(q, &.{n}, .uint32);
    defer src.deinit();
    var dst = try Owned.init(q, &.{n}, .uint32);
    defer dst.deinit();
    var fault = try Owned.init(q, &.{4}, .uint32);
    defer fault.deinit();
    @memcpy(src.words(), &input);
    @memset(dst.words(), 0xa5a5a5a5);
    @memset(fault.words(), 0);

    var cb = try q.beginCommandBuffer(true);
    var enc = try cb.beginComputeConcurrent();
    try encodeValidate(&enc, try validatePipeline(q), src.t, dst.t, fault.t, E);
    enc.end();
    _ = try cb.commitAndWait();

    const got = dst.words();
    for (input, got) |v, g| try std.testing.expectEqual(@min(v, E - 1), g);
    for (got[1..], got[0 .. got.len - 1]) |b, a| try std.testing.expect(a <= b);
    try std.testing.expect(fault.words()[0] != 0);
    std.debug.print("G5_CHECK fault: index {d} (= E) and above set the fault word to {d}; the copy holds {d} (= E - 1) there and stays sorted\n", .{ E, fault.words()[0], got[4] });
}

// ── Tests ───────────────────────────────────────────────────────────────────

fn begin(name: []const u8) !void {
    if (checkOnly()) {
        std.debug.print("g5_validate_bench {s}: skipped (G5_CHECK_ONLY=1)\n", .{name});
        return error.SkipZigTest;
    }
    if (!mb.init()) return error.SkipZigTest;
    const md = model();
    std.debug.print("g5_validate_bench {s}: {s}; H {d} I {d} E {d} topk {d}, Q{d}-G{d} bf16; synthetic routing: uint32 ids, distinct per token, unsorted\n", .{ name, mb.method, md.H, md.I, md.E, md.topk, bits, group_size });
}

test "G5 check: validate-and-copy faults on index >= E and every row's arms match (untimed)" {
    var q = try qs.Context.init(std.testing.allocator);
    defer q.deinit();
    const md = model();
    try faultCheck(&q, md);
    for (tokens) |T| try passRow(&q, md, T, false);
    for (tokens) |T| try layerRow(&q, md, T, false);
}

test "G5 race: index copy against validate-and-copy, count 8 and 4096" {
    try begin("pass_copy");
    var q = try qs.Context.init(std.testing.allocator);
    defer q.deinit();
    const md = model();
    for (tokens) |T| try passRow(&q, md, T, true);
    try mb.done();
}

test "G5 race: served MoE layer gathers without and with the validate pass, count 8 and 4096" {
    try begin("layer");
    var q = try qs.Context.init(std.testing.allocator);
    defer q.deinit();
    const md = model();
    for (tokens) |T| try layerRow(&q, md, T, true);
    try mb.done();
}
