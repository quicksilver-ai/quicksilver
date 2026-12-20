//! RMSNorm, reductions, softmax and dynamic RoPE (ops_norm_reduce).
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const common = @import("common.zig");
const handleMissingDevice = common.handleMissingDevice;
const randUniform = common.randUniform;

test "gpu: rmsNorm (M=16, H=2048) accuracy & 0-ULP repeat determinism" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const M: i32 = 16;
    const H: i32 = 2048;
    const eps: f32 = 1e-6;

    const x = try arena.allocTensor(&.{ M, H }, .bfloat16);
    const w = try arena.allocTensor(&.{H}, .bfloat16);
    const y1 = try arena.allocTensor(&.{ M, H }, .bfloat16);
    const y2 = try arena.allocTensor(&.{ M, H }, .bfloat16);

    var rng: u64 = 0xabcd_ef01_2345_6789;
    for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -3.0, 3.0));
    for (w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));

    // Run twice to verify bit-for-bit repeat determinism.
    inline for (.{ y1, y2 }) |dst| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x, w, dst, eps);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const xs = x.hostSlice(u16).?;
    const ws = w.hostSlice(u16).?;
    const y1s = y1.hostSlice(u16).?;
    const y2s = y2.hostSlice(u16).?;
    try std.testing.expectEqualSlices(u16, y1s, y2s);

    var max_err: f32 = 0.0;
    for (0..@intCast(M)) |m| {
        var sum_sq: f64 = 0.0;
        for (0..@intCast(H)) |h| {
            const fv: f64 = qs.bf16ToF32(xs[m * @as(usize, @intCast(H)) + h]);
            sum_sq += fv * fv;
        }
        const inv: f32 = @floatCast(1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(H)) + eps));
        for (0..@intCast(H)) |h| {
            const idx = m * @as(usize, @intCast(H)) + h;
            const ref = qs.bf16ToF32(xs[idx]) * inv * qs.bf16ToF32(ws[h]);
            const got = qs.bf16ToF32(y1s[idx]);
            max_err = @max(max_err, @abs(ref - got));
        }
    }
    try std.testing.expect(max_err <= 0.03);
}

test "gpu: Wave 6 vectorized rmsNorm (H=2048, M=8) & strided concat u16x4 parity + 0-ULP determinism" {
    defer qs.types.setMathOrder(null);

    // 1. Vectorized rmsNorm (H=2048, M=8) across MathOrder.fast_lossless & MathOrder.mlx.
    {
        var ctx = try qs.Context.init(std.testing.allocator);
        defer ctx.deinit();
        var arena = try ctx.createArena(8 * 1024 * 1024);
        defer arena.deinit();

        const M: i32 = 8;
        const H: i32 = 2048;
        const m_u: usize = @intCast(M);
        const h_u: usize = @intCast(H);
        const eps: f32 = 1e-6;

        const x = try arena.allocTensor(&.{ M, H }, .bfloat16);
        const w = try arena.allocTensor(&.{H}, .bfloat16);
        const y1 = try arena.allocTensor(&.{ M, H }, .bfloat16);
        const y2 = try arena.allocTensor(&.{ M, H }, .bfloat16);

        var rng: u64 = 0x9988_7766_5544_3322;
        const xs = x.hostSlice(u16).?;
        const ws = w.hostSlice(u16).?;
        for (xs) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.5, 2.5));
        for (ws) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));

        const ref_y = try std.testing.allocator.alloc(f32, m_u * h_u);
        defer std.testing.allocator.free(ref_y);
        for (0..m_u) |r| {
            var sum_sq: f64 = 0.0;
            for (0..h_u) |c| {
                const fv: f64 = qs.bf16ToF32(xs[r * h_u + c]);
                sum_sq += fv * fv;
            }
            const inv: f32 = @floatCast(1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(H)) + eps));
            for (0..h_u) |c| {
                const idx = r * h_u + c;
                ref_y[idx] = qs.bf16ToF32(xs[idx]) * inv * qs.bf16ToF32(ws[c]);
            }
        }

        const orders = [_]qs.types.MathOrder{ .fast_lossless, .mlx };
        for (orders) |ord| {
            qs.types.setMathOrder(ord);
            inline for (.{ y1, y2 }) |dst| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x, w, dst, eps);
                enc.end();
                _ = try cb.commitAndWait();
            }

            const y1s = y1.hostSlice(u16).?;
            const y2s = y2.hostSlice(u16).?;
            try std.testing.expectEqualSlices(u16, y1s, y2s);

            var max_err: f32 = 0.0;
            for (0..m_u * h_u) |idx| {
                const got = qs.bf16ToF32(y1s[idx]);
                try std.testing.expect(std.math.isFinite(got));
                max_err = @max(max_err, @abs(ref_y[idx] - got));
            }
            try std.testing.expect(max_err < 0.03);
        }
    }

    // 2. Strided BF16 concat via `qs_copy_into_slice_u16x4` (both non-inner & inner axis,
    //    plus mixed u16x4 + scalar tail) — exact 0-ULP parity & repeat determinism.
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // Build 3D BF16 inputs [4, 6, 16] and swapaxes(0, 1) -> strided [6, 4, 16] with inner stride == 1.
    var h_a: [4 * 6 * 16]u16 = undefined;
    var h_b: [4 * 6 * 16]u16 = undefined;
    var h_c: [4 * 6 * 6]u16 = undefined;
    for (0..h_a.len) |idx| {
        h_a[idx] = @intCast((idx * 37 + 11) & 0x7fff);
        h_b[idx] = @intCast((idx * 53 + 29) & 0x7fff);
    }
    for (0..h_c.len) |idx| {
        h_c[idx] = @intCast((idx * 71 + 7) & 0x7fff);
    }
    const sh_ab = [_]c_int{ 4, 6, 16 };
    const sh_c = [_]c_int{ 4, 6, 6 };
    const a_raw = m.mlx_array_new_data(@ptrCast(&h_a), &sh_ab, 3, .bfloat16);
    defer _ = m.mlx_array_free(a_raw);
    const b_raw = m.mlx_array_new_data(@ptrCast(&h_b), &sh_ab, 3, .bfloat16);
    defer _ = m.mlx_array_free(b_raw);
    const c_raw = m.mlx_array_new_data(@ptrCast(&h_c), &sh_c, 3, .bfloat16);
    defer _ = m.mlx_array_free(c_raw);

    var a_sw = m.mlx_array_new();
    defer _ = m.mlx_array_free(a_sw);
    var b_sw = m.mlx_array_new();
    defer _ = m.mlx_array_free(b_sw);
    var c_sw = m.mlx_array_new();
    defer _ = m.mlx_array_free(c_sw);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&a_sw, a_raw, 0, 1, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&b_sw, b_raw, 0, 1, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&c_sw, c_raw, 0, 1, s));

    // (a) Concat along non-inner axis 1: [6, 4, 16] + [6, 4, 16] -> [6, 8, 16] (100% u16x4).
    var parts_ax1 = [_]m.mlx_array{ a_sw, b_sw };
    const vec_ax1 = m.mlx_vector_array_new_data(&parts_ax1, 2);
    defer _ = m.mlx_vector_array_free(vec_ax1);
    var out_ax1_a = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_ax1_a);
    var out_ax1_b = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_ax1_b);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&out_ax1_a, vec_ax1, 1, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&out_ax1_b, vec_ax1, 1, s));
    const p1_a = m.mlx_array_data_bfloat16(out_ax1_a).?;
    const p1_b = m.mlx_array_data_bfloat16(out_ax1_b).?;
    try std.testing.expectEqualSlices(u16, p1_a[0 .. 6 * 8 * 16], p1_b[0 .. 6 * 8 * 16]);
    for (0..6) |d0| {
        for (0..4) |d1| {
            for (0..16) |d2| {
                const src_idx = (d1 * 6 + d0) * 16 + d2;
                try std.testing.expectEqual(h_a[src_idx], p1_a[(d0 * 8 + d1) * 16 + d2]);
                try std.testing.expectEqual(h_b[src_idx], p1_a[(d0 * 8 + (d1 + 4)) * 16 + d2]);
            }
        }
    }

    // (b) Concat along inner axis 2: [6, 4, 16] (u16x4) + [6, 4, 16] (u16x4) + [6, 4, 6] (scalar u16) -> [6, 4, 38].
    var parts_ax2 = [_]m.mlx_array{ a_sw, b_sw, c_sw };
    const vec_ax2 = m.mlx_vector_array_new_data(&parts_ax2, 3);
    defer _ = m.mlx_vector_array_free(vec_ax2);
    var out_ax2_a = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_ax2_a);
    var out_ax2_b = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_ax2_b);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&out_ax2_a, vec_ax2, 2, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&out_ax2_b, vec_ax2, 2, s));
    const p2_a = m.mlx_array_data_bfloat16(out_ax2_a).?;
    const p2_b = m.mlx_array_data_bfloat16(out_ax2_b).?;
    try std.testing.expectEqualSlices(u16, p2_a[0 .. 6 * 4 * 38], p2_b[0 .. 6 * 4 * 38]);
    for (0..6) |d0| {
        for (0..4) |d1| {
            const out_base = (d0 * 4 + d1) * 38;
            for (0..16) |d2| {
                const src_idx = (d1 * 6 + d0) * 16 + d2;
                try std.testing.expectEqual(h_a[src_idx], p2_a[out_base + d2]);
                try std.testing.expectEqual(h_b[src_idx], p2_a[out_base + 16 + d2]);
            }
            for (0..6) |d2| {
                const src_idx = (d1 * 6 + d0) * 6 + d2;
                try std.testing.expectEqual(h_c[src_idx], p2_a[out_base + 32 + d2]);
            }
        }
    }
}

test "gpu: RMSNorm paired Zig and Metal BF16 rounding order" {
    const reference = @import("../rms_reference.zig");
    qs.types.setMathOrder(.mlx);
    defer qs.types.setMathOrder(null);
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(1024 * 1024);
    defer arena.deinit();

    // Exact sum of squares, mean 9 and epsilon 16 give inverse RMS 1/5.
    // The weighted result is 0x3f67 with the intermediate cast, 0x3f66 without.
    const expected = qs.f32ToBf16(reference.weighted(1.5, 3, 0.2));
    try std.testing.expectEqual(@as(u16, 0x3f67), expected);
    try std.testing.expectEqual(@as(u16, 0x3f66), qs.f32ToBf16(1.5 * 3.0 / 5.0));
    for ([_]i32{ 127, 128, 4097 }) |width| {
        const x = try arena.allocTensor(&.{ 1, width }, .bfloat16);
        const w = try arena.allocTensor(&.{width}, .bfloat16);
        @memset(x.hostSlice(u16).?, qs.f32ToBf16(3));
        @memset(w.hostSlice(u16).?, qs.f32ToBf16(1.5));
        var step = try qs.llm.Step.begin(&ctx, &arena);
        defer step.deinit();
        const out = try step.rmsNorm(x, w, 16);
        try step.submit();
        _ = try step.wait();
        for (out.hostSlice(u16).?) |bits| try std.testing.expectEqual(expected, bits);
    }
}

// ---------------------------------------------------------------------------
// #667 Group 3: qs_ops_norm_reduce GPU tests (all 16 non-MLX-order untested /
// parity-only kernels from #655: ropeDynamic, reduceAxis, softmaxAxis).
// The 8 MLX-order kernels are tracked in #760 for the stock-MLX parity table (#544).
// ---------------------------------------------------------------------------

fn normReduceUlpF32(a: f32, b: f32) u32 {
    if (std.math.isNan(a) or std.math.isNan(b)) return std.math.maxInt(u32);
    const ua: u32 = @bitCast(a);
    const ub: u32 = @bitCast(b);
    const oa: u32 = if ((ua & 0x8000_0000) != 0) ~ua else (ua | 0x8000_0000);
    const ob: u32 = if ((ub & 0x8000_0000) != 0) ~ub else (ub | 0x8000_0000);
    return if (oa >= ob) oa - ob else ob - oa;
}

fn normReduceUlpBf16(a: u16, b: u16) u16 {
    if ((a & 0x7FFF) > 0x7F80 or (b & 0x7FFF) > 0x7F80) return std.math.maxInt(u16);
    const oa: u16 = if ((a & 0x8000) != 0) ~a else (a | 0x8000);
    const ob: u16 = if ((b & 0x8000) != 0) ~b else (b | 0x8000);
    return if (oa >= ob) oa - ob else ob - oa;
}

const NormReduceGuarded = struct {
    buf: qs.Buffer,
    tensor: qs.Tensor,
    pad: usize,
    payload_bytes: usize,
    sentinel: u8,

    fn init(ctx: *qs.Context, shape: []const i32, dtype: qs.DType, sentinel: u8) !NormReduceGuarded {
        var elems: usize = 1;
        for (shape) |d| elems *= @intCast(d);
        const payload_bytes = elems * dtype.byteSize();
        const pad: usize = 64;
        var buf = try ctx.allocBuffer(payload_bytes + 2 * pad);
        errdefer buf.deinit();
        @memset(buf.bytes().?, sentinel);
        const host_ptr: ?[*]u8 = if (buf.ptr) |p| p + pad else null;
        var t = try qs.Tensor.initContiguous(buf.raw, pad, host_ptr, shape, dtype);
        t.owner = buf.ownerHold();
        return .{ .buf = buf, .tensor = t, .pad = pad, .payload_bytes = payload_bytes, .sentinel = sentinel };
    }

    fn deinit(self: *NormReduceGuarded) void {
        self.buf.deinit();
    }

    fn expectGuardsIntact(self: *const NormReduceGuarded) !void {
        const raw = self.buf.bytes().?;
        for (raw[0..self.pad]) |b| try std.testing.expectEqual(self.sentinel, b);
        for (raw[self.pad + self.payload_bytes ..]) |b| try std.testing.expectEqual(self.sentinel, b);
    }
};

fn normReduceFastExp(x: f32) f32 {
    return std.math.exp2(x * @as(f32, std.math.log2e));
}

fn normReduceExpectEqU32(label: []const u8, idx: usize, got: f32, want: f32) !void {
    const gb: u32 = @bitCast(got);
    const wb: u32 = @bitCast(want);
    if (gb != wb) {
        std.debug.print("{s} idx={d} got={d} (0x{x:0>8}) want={d} (0x{x:0>8}) ulp={d}\n", .{ label, idx, got, gb, want, wb, normReduceUlpF32(got, want) });
        return error.TestExpectedEqual;
    }
}

fn normReduceExpectEqBf16(label: []const u8, idx: usize, got: u16, want: u16) !void {
    if (got != want) {
        std.debug.print("{s} idx={d} got={d} (0x{x:0>4}) want={d} (0x{x:0>4}) ulp={d}\n", .{ label, idx, qs.bf16ToF32(got), got, qs.bf16ToF32(want), want, normReduceUlpBf16(got, want) });
        return error.TestExpectedEqual;
    }
}

fn normReduceExpectUlpF32(label: []const u8, idx: usize, got: f32, want: f32, max_ulp: u32) !void {
    const ulp = normReduceUlpF32(got, want);
    if (ulp > max_ulp) {
        const gb: u32 = @bitCast(got);
        const wb: u32 = @bitCast(want);
        std.debug.print("{s} idx={d} got={d} (0x{x:0>8}) want={d} (0x{x:0>8}) ulp={d} > {d}\n", .{ label, idx, got, gb, want, wb, ulp, max_ulp });
        return error.TestExpectedEqual;
    }
}

test "gpu: #667 ops_norm_reduce ropeDynamic fast_lossless (bf16/f32)" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    defer qs.types.setMathOrder(null);
    qs.types.setMathOrder(.fast_lossless);

    const B: usize = 2;
    const H: usize = 3;
    const S: usize = 5;
    const D: usize = 18;
    const dims: u32 = 14; // dims < D and half_d = 7 (odd) exercises odd-tail + pass-through
    const half_d: usize = dims / 2;
    const base: f32 = 10000.0;
    const scale: f32 = 0.75;
    const total = B * H * S * D;

    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const x_bf = try arena.allocTensor(&.{ B, H, S, D }, .bfloat16);
    const x_f32 = try arena.allocTensor(&.{ B, H, S, D }, .float32);
    const off_per_b = try arena.allocTensor(&.{B}, .int32);
    const off_bcast = try arena.allocTensor(&.{1}, .int32);

    const x_bf_sl = x_bf.hostSlice(u16).?;
    const x_f32_sl = x_f32.hostSlice(f32).?;
    for (0..total) |i| {
        const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i * 23 + 7) % 61)) - 30)) * 0.125;
        x_bf_sl[i] = qs.f32ToBf16(v);
        x_f32_sl[i] = v;
    }
    const per_b_vals = [B]i32{ 3, 17 };
    off_per_b.hostSlice(i32).?[0] = per_b_vals[0];
    off_per_b.hostSlice(i32).?[1] = per_b_vals[1];
    const bcast_off: i32 = 11;
    off_bcast.hostSlice(i32).?[0] = bcast_off;

    const inv_freq_scale_f32: f32 = @floatCast(-2.0 * std.math.log2(@as(f64, base)) / @as(f64, @floatFromInt(dims)));

    inline for (.{ false, true }) |traditional| {
        var out_dyn_bf = try NormReduceGuarded.init(&ctx, &.{ B, H, S, D }, .bfloat16, 0x6A);
        defer out_dyn_bf.deinit();
        var out_static_bf = try NormReduceGuarded.init(&ctx, &.{ B, H, S, D }, .bfloat16, 0x6E);
        defer out_static_bf.deinit();
        var out_bcast_bf = try NormReduceGuarded.init(&ctx, &.{ B, H, S, D }, .bfloat16, 0x6F);
        defer out_bcast_bf.deinit();
        var out_dyn_f32 = try NormReduceGuarded.init(&ctx, &.{ B, H, S, D }, .float32, 0x6B);
        defer out_dyn_f32.deinit();
        var out_static_f32 = try NormReduceGuarded.init(&ctx, &.{ B, H, S, D }, .float32, 0x6C);
        defer out_static_f32.deinit();
        var out_bcast_f32 = try NormReduceGuarded.init(&ctx, &.{ B, H, S, D }, .float32, 0x6D);
        defer out_bcast_f32.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.ropeDynamic(ctx.dev, &ctx.pipelines, &enc, x_bf, off_per_b, out_dyn_bf.tensor, dims, traditional, base, scale);
        try qs.ops.rope(ctx.dev, &ctx.pipelines, &enc, x_bf, out_static_bf.tensor, dims, traditional, base, scale, bcast_off);
        try qs.ops.ropeDynamic(ctx.dev, &ctx.pipelines, &enc, x_bf, off_bcast, out_bcast_bf.tensor, dims, traditional, base, scale);
        try qs.ops.ropeDynamic(ctx.dev, &ctx.pipelines, &enc, x_f32, off_per_b, out_dyn_f32.tensor, dims, traditional, base, scale);
        try qs.ops.rope(ctx.dev, &ctx.pipelines, &enc, x_f32, out_static_f32.tensor, dims, traditional, base, scale, bcast_off);
        try qs.ops.ropeDynamic(ctx.dev, &ctx.pipelines, &enc, x_f32, off_bcast, out_bcast_f32.tensor, dims, traditional, base, scale);
        enc.end();
        _ = try cb.commitAndWait();

        try out_dyn_bf.expectGuardsIntact();
        try out_static_bf.expectGuardsIntact();
        try out_bcast_bf.expectGuardsIntact();
        try out_dyn_f32.expectGuardsIntact();
        try out_static_f32.expectGuardsIntact();
        try out_bcast_f32.expectGuardsIntact();

        // Static and dynamic broadcast must be 0-ULP bit-identical for both bf16 and f32.
        try std.testing.expectEqualSlices(u16, out_static_bf.tensor.hostSlice(u16).?, out_bcast_bf.tensor.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u32, out_static_f32.tensor.hostSlice(u32).?, out_bcast_f32.tensor.hostSlice(u32).?);

        const got_bf = out_dyn_bf.tensor.hostSlice(u16).?;
        const got_f32 = out_dyn_f32.tensor.hostSlice(f32).?;
        for (0..B) |b_idx| {
            for (0..H) |h_idx| {
                for (0..S) |s_idx| {
                    const row_off = ((b_idx * H + h_idx) * S + s_idx) * D;
                    const pos: f32 = @as(f32, @floatFromInt(per_b_vals[b_idx] + @as(i32, @intCast(s_idx)))) * scale;
                    for (0..half_d) |i| {
                        const th: f32 = pos * std.math.exp2(@as(f32, @floatFromInt(i)) * inv_freq_scale_f32);
                        const c: f32 = @cos(th);
                        const sn: f32 = @sin(th);
                        const ia = if (traditional) 2 * i else i;
                        const ib = if (traditional) 2 * i + 1 else i + half_d;

                        const xa_bf: f32 = qs.bf16ToF32(x_bf_sl[row_off + ia]);
                        const xb_bf: f32 = qs.bf16ToF32(x_bf_sl[row_off + ib]);
                        try normReduceExpectEqBf16("ropeDynamic fast bf16 a", row_off + ia, got_bf[row_off + ia], qs.f32ToBf16(xa_bf * c - xb_bf * sn));
                        try normReduceExpectEqBf16("ropeDynamic fast bf16 b", row_off + ib, got_bf[row_off + ib], qs.f32ToBf16(xa_bf * sn + xb_bf * c));

                        // Fast-path Metal sin/cos/exp2 can differ from CPU libm by a few f32 ULPs,
                        // which amplifies in ULP terms when `xa*sin + xb*cos` cancels near zero;
                        // verify tight absolute error relative to operand magnitude.
                        const xa_f: f64 = x_f32_sl[row_off + ia];
                        const xb_f: f64 = x_f32_sl[row_off + ib];
                        const wa_f: f32 = @floatCast(xa_f * @as(f64, c) - xb_f * @as(f64, sn));
                        const wb_f: f32 = @floatCast(xa_f * @as(f64, sn) + xb_f * @as(f64, c));
                        const tol: f64 = 1e-5 * (@abs(xa_f) + @abs(xb_f) + 1.0);
                        if (@abs(@as(f64, got_f32[row_off + ia]) - @as(f64, wa_f)) > tol) {
                            std.debug.print("ropeDynamic fast f32 a idx={d} got={d} want={d} tol={d}\n", .{ row_off + ia, got_f32[row_off + ia], wa_f, tol });
                            return error.TestExpectedEqual;
                        }
                        if (@abs(@as(f64, got_f32[row_off + ib]) - @as(f64, wb_f)) > tol) {
                            std.debug.print("ropeDynamic fast f32 b idx={d} got={d} want={d} tol={d}\n", .{ row_off + ib, got_f32[row_off + ib], wb_f, tol });
                            return error.TestExpectedEqual;
                        }
                    }
                    for (dims..D) |d_idx| {
                        try normReduceExpectEqBf16("ropeDynamic fast bf16 passthrough", row_off + d_idx, got_bf[row_off + d_idx], x_bf_sl[row_off + d_idx]);
                        try normReduceExpectEqU32("ropeDynamic fast f32 passthrough", row_off + d_idx, got_f32[row_off + d_idx], x_f32_sl[row_off + d_idx]);
                    }
                }
            }
        }
    }
}

test "gpu: #667 ops_norm_reduce reduceAxis fast_lossless small/tree (bf16/f32/i32)" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    defer qs.types.setMathOrder(null);

    // fast_lossless small (R=7 <= 32) and tree (R=601 > 512, exercising r += 256u multi-pass
    // and all 8 simdgroups including slot 7) for bf16->bf16, bf16->f32, f32->f32 (all 5 ops)
    // and i32->i32 (sum/mean/max/min).
    {
        qs.types.setMathOrder(.fast_lossless);
        const cfgs = [_]struct { outer: usize, R: usize, inner: usize }{
            .{ .outer = 2, .R = 7, .inner = 3 }, // small (<= 32)
            .{ .outer = 2, .R = 601, .inner = 2 }, // tree (> 512: passes 0/1/2 + all 8 simdgroups)
        };
        const float_ops = [_]qs.ops.ReduceOp{ .sum, .mean, .max, .min, .logsumexp };
        const int_ops = [_]qs.ops.ReduceOp{ .sum, .mean, .max, .min };

        for (cfgs) |cfg| {
            var arena = try ctx.createArena(4 * 1024 * 1024);
            defer arena.deinit();

            const src_bf = try arena.allocTensor(&.{ @intCast(cfg.outer), @intCast(cfg.R), @intCast(cfg.inner) }, .bfloat16);
            const src_f32 = try arena.allocTensor(&.{ @intCast(cfg.outer), @intCast(cfg.R), @intCast(cfg.inner) }, .float32);
            const src_i32 = try arena.allocTensor(&.{ @intCast(cfg.outer), @intCast(cfg.R), @intCast(cfg.inner) }, .int32);
            const bf_sl = src_bf.hostSlice(u16).?;
            const f32_sl = src_f32.hostSlice(f32).?;
            const i32_sl = src_i32.hostSlice(i32).?;

            for (0..cfg.outer) |o| {
                // Row 1 shifted by +80.0 so logsumexp tests max-shift stability (exp(80) overflows without shift).
                // Place unique global max at r = R - 1 on row 0 and unique global min at r = R - 1 on row 1
                // so off-by-one mutants (`r + 1 < R`) in max/min loops fail on both small and tree paths.
                const shift: f32 = if (o == 1) 80.0 else 0.0;
                for (0..cfg.R) |r| {
                    for (0..cfg.inner) |i| {
                        const idx = (o * cfg.R + r) * cfg.inner + i;
                        const base_v: f32 = if (r == cfg.R - 1)
                            (if (o == 0) @as(f32, 6.0) else @as(f32, -6.0))
                        else
                            @as(f32, @floatFromInt(@as(i32, @intCast((idx * 19 + 3) % 37)) - 18)) * 0.25;
                        const v = base_v + shift;
                        bf_sl[idx] = qs.f32ToBf16(v);
                        f32_sl[idx] = v;
                        i32_sl[idx] = if (r == cfg.R - 1)
                            (if (o == 0) @as(i32, 999) else @as(i32, -999))
                        else
                            (@as(i32, @intCast((idx * 31 + 11) % 97)) - 48) * (if (o == 1) @as(i32, -3) else @as(i32, 2));
                    }
                }
            }

            for (float_ops) |op| {
                var dst_bf = try NormReduceGuarded.init(&ctx, &.{ @intCast(cfg.outer), @intCast(cfg.inner) }, .bfloat16, 0x71);
                defer dst_bf.deinit();
                var dst_bf_f32 = try NormReduceGuarded.init(&ctx, &.{ @intCast(cfg.outer), @intCast(cfg.inner) }, .float32, 0x72);
                defer dst_bf_f32.deinit();
                var dst_f32 = try NormReduceGuarded.init(&ctx, &.{ @intCast(cfg.outer), @intCast(cfg.inner) }, .float32, 0x73);
                defer dst_f32.deinit();

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, src_bf, dst_bf.tensor, 1, op);
                try qs.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, src_bf, dst_bf_f32.tensor, 1, op);
                try qs.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, src_f32, dst_f32.tensor, 1, op);
                enc.end();
                _ = try cb.commitAndWait();

                try dst_bf.expectGuardsIntact();
                try dst_bf_f32.expectGuardsIntact();
                try dst_f32.expectGuardsIntact();

                const got_bf = dst_bf.tensor.hostSlice(u16).?;
                const got_bf_f32 = dst_bf_f32.tensor.hostSlice(f32).?;
                const got_f32 = dst_f32.tensor.hostSlice(f32).?;

                for (0..cfg.outer) |o| {
                    for (0..cfg.inner) |i| {
                        const out_idx = o * cfg.inner + i;
                        var sum_bf: f32 = 0.0;
                        var sum_f: f32 = 0.0;
                        var max_bf: f32 = -std.math.inf(f32);
                        var max_f: f32 = -std.math.inf(f32);
                        var min_bf: f32 = std.math.inf(f32);
                        var min_f: f32 = std.math.inf(f32);
                        for (0..cfg.R) |r| {
                            const idx = (o * cfg.R + r) * cfg.inner + i;
                            const vb: f32 = qs.bf16ToF32(bf_sl[idx]);
                            const vf: f32 = f32_sl[idx];
                            sum_bf += vb;
                            sum_f += vf;
                            max_bf = @max(max_bf, vb);
                            max_f = @max(max_f, vf);
                            min_bf = @min(min_bf, vb);
                            min_f = @min(min_f, vf);
                        }
                        var lse_bf: f32 = 0.0;
                        var lse_f: f32 = 0.0;
                        if (op == .logsumexp) {
                            for (0..cfg.R) |r| {
                                const idx = (o * cfg.R + r) * cfg.inner + i;
                                lse_bf += @exp(qs.bf16ToF32(bf_sl[idx]) - max_bf);
                                lse_f += @exp(f32_sl[idx] - max_f);
                            }
                            lse_bf = max_bf + @log(lse_bf);
                            lse_f = max_f + @log(lse_f);
                        }
                        const want_bf_f32: f32 = switch (op) {
                            .sum => sum_bf,
                            .mean => sum_bf / @as(f32, @floatFromInt(cfg.R)),
                            .max => max_bf,
                            .min => min_bf,
                            .logsumexp => lse_bf,
                        };
                        const want_f_f32: f32 = switch (op) {
                            .sum => sum_f,
                            .mean => sum_f / @as(f32, @floatFromInt(cfg.R)),
                            .max => max_f,
                            .min => min_f,
                            .logsumexp => lse_f,
                        };
                        // All inputs are exact multiples of 0.25, so sum, mean, max, and min are
                        // 0-ULP bit-exact in f32 across both small (serial) and tree (simd_sum) paths.
                        if (op != .logsumexp) {
                            try normReduceExpectEqBf16("reduce fast bf16", out_idx, got_bf[out_idx], qs.f32ToBf16(want_bf_f32));
                            try normReduceExpectEqU32("reduce fast bf16->f32", out_idx, got_bf_f32[out_idx], want_bf_f32);
                            try normReduceExpectEqU32("reduce fast f32", out_idx, got_f32[out_idx], want_f_f32);
                        } else {
                            // `logsumexp` uses Metal hardware `metal::exp` and `metal::log` (fast-math
                            // in `.fast_lossless` mode), which can differ from CPU libm by <= 2 f32 ULP.
                            try normReduceExpectEqBf16("reduce fast lse bf16", out_idx, got_bf[out_idx], qs.f32ToBf16(want_bf_f32));
                            try normReduceExpectUlpF32("reduce fast lse bf16->f32", out_idx, got_bf_f32[out_idx], want_bf_f32, 2);
                            try normReduceExpectUlpF32("reduce fast lse f32", out_idx, got_f32[out_idx], want_f_f32, 2);
                        }
                    }
                }
            }

            for (int_ops) |op| {
                var dst_i32 = try NormReduceGuarded.init(&ctx, &.{ @intCast(cfg.outer), @intCast(cfg.inner) }, .int32, 0x74);
                defer dst_i32.deinit();

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, src_i32, dst_i32.tensor, 1, op);
                enc.end();
                _ = try cb.commitAndWait();

                try dst_i32.expectGuardsIntact();
                const got = dst_i32.tensor.hostSlice(i32).?;
                for (0..cfg.outer) |o| {
                    for (0..cfg.inner) |i| {
                        var acc: i64 = 0;
                        var mx: i32 = std.math.minInt(i32);
                        var mn: i32 = std.math.maxInt(i32);
                        for (0..cfg.R) |r| {
                            const v = i32_sl[(o * cfg.R + r) * cfg.inner + i];
                            acc += v;
                            mx = @max(mx, v);
                            mn = @min(mn, v);
                        }
                        const want: i32 = switch (op) {
                            .sum => @intCast(acc),
                            .mean => @intCast(@divTrunc(acc, @as(i64, @intCast(cfg.R)))),
                            .max => mx,
                            .min => mn,
                            .logsumexp => unreachable,
                        };
                        try std.testing.expectEqual(want, got[o * cfg.inner + i]);
                    }
                }
            }
        }
    }
}

test "gpu: #667 ops_norm_reduce softmaxAxis fast_lossless small/tree (bf16/f32)" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    defer qs.types.setMathOrder(null);

    // fast_lossless small (R=7 <= 32) and tree (R=601 > 512, exercising r += 256u multi-pass
    // and all 8 simdgroups including slot 7) for bf16->bf16, bf16->f32, f32->f32 (all 6 kernels).
    {
        qs.types.setMathOrder(.fast_lossless);
        const cfgs = [_]struct { outer: usize, R: usize, inner: usize }{
            .{ .outer = 2, .R = 7, .inner = 3 },
            .{ .outer = 2, .R = 601, .inner = 2 },
        };
        for (cfgs) |cfg| {
            var arena = try ctx.createArena(4 * 1024 * 1024);
            defer arena.deinit();

            const src_bf = try arena.allocTensor(&.{ @intCast(cfg.outer), @intCast(cfg.R), @intCast(cfg.inner) }, .bfloat16);
            const src_f32 = try arena.allocTensor(&.{ @intCast(cfg.outer), @intCast(cfg.R), @intCast(cfg.inner) }, .float32);
            const bf_sl = src_bf.hostSlice(u16).?;
            const f32_sl = src_f32.hostSlice(f32).?;

            for (0..cfg.outer) |o| {
                // Row 0 keeps spread logits (max +3.5 at R-1) so all 8 simdgroups contribute
                // substantially to the normalizer (killing slot-7 drop and stride-512 mutants).
                // Row 1 shifts by +100.0 and places a unique max (+108.0, i.e. 208.0 exact in bf16
                // vs <=102.75) at r = R - 1 so dropping max subtraction OR stopping the max loop at
                // R - 1 (`r + 1 < R`) overflows `exp(>105) -> +inf/NaN` on both small and tree paths
                // (while `exp(-105.25)` cleanly underflows to 0.0 on both CPU and GPU).
                const shift: f32 = if (o == 1) 100.0 else 0.0;
                for (0..cfg.R) |r| {
                    for (0..cfg.inner) |i| {
                        const idx = (o * cfg.R + r) * cfg.inner + i;
                        const delta: f32 = if (r == cfg.R - 1)
                            (if (o == 1) @as(f32, 108.0) else @as(f32, 3.5))
                        else
                            @as(f32, @floatFromInt(@as(i32, @intCast((r * 13 + i * 7 + o * 5) % 23)) - 11)) * 0.25;
                        const v: f32 = shift + delta;
                        bf_sl[idx] = qs.f32ToBf16(v);
                        f32_sl[idx] = v;
                    }
                }
            }

            var dst_bf = try NormReduceGuarded.init(&ctx, &.{ @intCast(cfg.outer), @intCast(cfg.R), @intCast(cfg.inner) }, .bfloat16, 0x81);
            defer dst_bf.deinit();
            var dst_bf_f32 = try NormReduceGuarded.init(&ctx, &.{ @intCast(cfg.outer), @intCast(cfg.R), @intCast(cfg.inner) }, .float32, 0x82);
            defer dst_bf_f32.deinit();
            var dst_f32 = try NormReduceGuarded.init(&ctx, &.{ @intCast(cfg.outer), @intCast(cfg.R), @intCast(cfg.inner) }, .float32, 0x83);
            defer dst_f32.deinit();

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ops.softmaxAxis(ctx.dev, &ctx.pipelines, &enc, src_bf, dst_bf.tensor, 1);
            try qs.ops.softmaxAxis(ctx.dev, &ctx.pipelines, &enc, src_bf, dst_bf_f32.tensor, 1);
            try qs.ops.softmaxAxis(ctx.dev, &ctx.pipelines, &enc, src_f32, dst_f32.tensor, 1);
            enc.end();
            _ = try cb.commitAndWait();

            try dst_bf.expectGuardsIntact();
            try dst_bf_f32.expectGuardsIntact();
            try dst_f32.expectGuardsIntact();

            const got_bf = dst_bf.tensor.hostSlice(u16).?;
            const got_bf_f32 = dst_bf_f32.tensor.hostSlice(f32).?;
            const got_f32 = dst_f32.tensor.hostSlice(f32).?;

            for (0..cfg.outer) |o| {
                for (0..cfg.inner) |i| {
                    var m_bf: f32 = -std.math.inf(f32);
                    var m_f: f32 = -std.math.inf(f32);
                    for (0..cfg.R) |r| {
                        const idx = (o * cfg.R + r) * cfg.inner + i;
                        m_bf = @max(m_bf, qs.bf16ToF32(bf_sl[idx]));
                        m_f = @max(m_f, f32_sl[idx]);
                    }
                    var s_bf: f32 = 0.0;
                    var s_f: f32 = 0.0;
                    for (0..cfg.R) |r| {
                        const idx = (o * cfg.R + r) * cfg.inner + i;
                        s_bf += normReduceFastExp(qs.bf16ToF32(bf_sl[idx]) - m_bf);
                        s_f += normReduceFastExp(f32_sl[idx] - m_f);
                    }
                    const inv_bf: f32 = 1.0 / s_bf;
                    const inv_f: f32 = 1.0 / s_f;
                    for (0..cfg.R) |r| {
                        const idx = (o * cfg.R + r) * cfg.inner + i;
                        const wb: f32 = normReduceFastExp(qs.bf16ToF32(bf_sl[idx]) - m_bf) * inv_bf;
                        const wf: f32 = normReduceFastExp(f32_sl[idx] - m_f) * inv_f;
                        // Small path (R<=32) is serial f32 with `MathMode.fast` `exp2(x * log2e)` and fast
                        // reciprocal `1.0f / s` (<= 2 f32 ULP); tree path (R=601) sums 601 `MathMode.fast`
                        // exps across 8 simdgroups (<= 32 f32 ULP); bf16 output is 0-ULP bit-exact.
                        const f32_tol: u32 = if (cfg.R <= 32) 2 else 32;
                        try normReduceExpectEqBf16("softmax fast bf16", idx, got_bf[idx], qs.f32ToBf16(wb));
                        try normReduceExpectUlpF32("softmax fast bf16->f32", idx, got_bf_f32[idx], wb, f32_tol);
                        try normReduceExpectUlpF32("softmax fast f32", idx, got_f32[idx], wf, f32_tol);
                    }
                }
            }
        }
    }
}

test "gpu: op_contract rmsNorm refuses strided views on contiguous-only routes" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    defer qs.types.setMathOrder(null);

    // ops.rmsNorm: strided x (stride[0]=2*H), strided weight (stride[0]=2), and strided out
    // must be refused with InvalidShape on both Metal fast_lossless and Metal mlx routes,
    // while contiguous controls succeed and match CPU reference.
    const M: usize = 2;
    const H: usize = 8;
    const eps: f32 = 1e-5;

    for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
        qs.types.setMathOrder(ord);
        try arena.reset();

        // BF16 cases
        {
            const x_backing = try arena.allocTensor(&.{ @intCast(M), @intCast(2 * H) }, .bfloat16);
            const w_backing = try arena.allocTensor(&.{@intCast(2 * H)}, .bfloat16);
            const x_contig = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
            const w_contig = try arena.allocTensor(&.{@intCast(H)}, .bfloat16);
            const out_backing = try arena.allocTensor(&.{ @intCast(M), @intCast(2 * H) }, .bfloat16);
            const out_contig = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);

            const xb = x_backing.hostSlice(u16).?;
            const xc = x_contig.hostSlice(u16).?;
            for (0..M) |r| {
                for (0..H) |c| {
                    const v = qs.f32ToBf16(@as(f32, @floatFromInt(r * H + c + 1)) * 0.25);
                    xb[r * (2 * H) + c] = v;
                    xb[r * (2 * H) + H + c] = qs.f32ToBf16(-99.0);
                    xc[r * H + c] = v;
                }
            }
            const wb = w_backing.hostSlice(u16).?;
            const wc = w_contig.hostSlice(u16).?;
            for (0..H) |c| {
                const v = qs.f32ToBf16(1.0 + @as(f32, @floatFromInt(c)) * 0.125);
                wb[2 * c] = v;
                wb[2 * c + 1] = qs.f32ToBf16(-77.0);
                wc[c] = v;
            }

            var x_strided = x_backing;
            x_strided.shape[1] = @intCast(H);

            var w_strided = w_backing;
            w_strided.shape[0] = @intCast(H);
            w_strided.strides[0] = 2;

            var out_strided = out_backing;
            out_strided.shape[1] = @intCast(H);

            var cb = try ctx.beginCommandBuffer(true);
            defer cb.release();
            var enc = try cb.beginCompute();
            try std.testing.expectError(qs.Error.InvalidShape, qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_strided, w_contig, out_contig, eps));
            try std.testing.expectError(qs.Error.InvalidShape, qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_contig, w_strided, out_contig, eps));
            try std.testing.expectError(qs.Error.InvalidShape, qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_contig, w_contig, out_strided, eps));
            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_contig, w_contig, out_contig, eps);
            enc.end();
            _ = try cb.commitAndWait();

            const got = out_contig.hostSlice(u16).?;
            for (0..M) |r| {
                var sum_sq: f32 = 0.0;
                for (0..H) |c| {
                    const xf = qs.bf16ToF32(xc[r * H + c]);
                    sum_sq += xf * xf;
                }
                const inv_rms = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(H)) + eps);
                for (0..H) |c| {
                    const want = qs.bf16ToF32(xc[r * H + c]) * inv_rms * qs.bf16ToF32(wc[c]);
                    try std.testing.expectApproxEqAbs(want, qs.bf16ToF32(got[r * H + c]), 0.05);
                }
            }
        }

        // F32 cases
        {
            const x_backing = try arena.allocTensor(&.{ @intCast(M), @intCast(2 * H) }, .float32);
            const w_backing = try arena.allocTensor(&.{@intCast(2 * H)}, .float32);
            const x_contig = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .float32);
            const w_contig = try arena.allocTensor(&.{@intCast(H)}, .float32);
            const out_contig = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .float32);

            const xb = x_backing.hostSlice(f32).?;
            const xc = x_contig.hostSlice(f32).?;
            for (0..M) |r| {
                for (0..H) |c| {
                    const v: f32 = @as(f32, @floatFromInt(r * H + c + 1)) * 0.25;
                    xb[r * (2 * H) + c] = v;
                    xb[r * (2 * H) + H + c] = -99.0;
                    xc[r * H + c] = v;
                }
            }
            const wb = w_backing.hostSlice(f32).?;
            const wc = w_contig.hostSlice(f32).?;
            for (0..H) |c| {
                const v: f32 = 1.0 + @as(f32, @floatFromInt(c)) * 0.125;
                wb[2 * c] = v;
                wb[2 * c + 1] = -77.0;
                wc[c] = v;
            }

            var x_strided = x_backing;
            x_strided.shape[1] = @intCast(H);
            var w_strided = w_backing;
            w_strided.shape[0] = @intCast(H);
            w_strided.strides[0] = 2;

            var cb = try ctx.beginCommandBuffer(true);
            defer cb.release();
            var enc = try cb.beginCompute();
            try std.testing.expectError(qs.Error.InvalidShape, qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_strided, w_contig, out_contig, eps));
            try std.testing.expectError(qs.Error.InvalidShape, qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_contig, w_strided, out_contig, eps));
            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_contig, w_contig, out_contig, eps);
            enc.end();
            _ = try cb.commitAndWait();

            const got = out_contig.hostSlice(f32).?;
            for (0..M) |r| {
                var sum_sq: f32 = 0.0;
                for (0..H) |c| sum_sq += xc[r * H + c] * xc[r * H + c];
                const inv_rms = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(H)) + eps);
                for (0..H) |c| {
                    const want = xc[r * H + c] * inv_rms * wc[c];
                    try std.testing.expectApproxEqAbs(want, got[r * H + c], 1e-4);
                }
            }
        }
    }
}

// ============================================================================
// #667 quickgroup-elem Slice 3a (#653): 7 previously untested reduction/scan
// kernels (qs_reduce_axis_{u32,i64,u64}, qs_argmax_axis_{bf16,i32},
// qs_cum_axis_{bf16,i32})
// ============================================================================

fn elemSlice3EvalAndRead(comptime T: type, arr: qs.mlx.mlx_array, n: usize) ![]const T {
    const m = qs.mlx;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(arr));
    try std.testing.expectEqual(n, m.mlx_array_size(arr));
    const ptr: ?[*]const T = switch (T) {
        u16 => m.mlx_array_data_bfloat16(arr),
        i32 => m.mlx_array_data_int32(arr),
        u32 => m.mlx_array_data_uint32(arr),
        i64 => m.mlx_array_data_int64(arr),
        u64 => m.mlx_array_data_uint64(arr),
        else => @compileError("unsupported elemSlice3EvalAndRead type"),
    };
    try std.testing.expect(ptr != null);
    return ptr.?[0..n];
}

fn elemSlice3ExpectShape(arr: qs.mlx.mlx_array, expected: []const c_int) !void {
    const m = qs.mlx;
    try std.testing.expectEqual(expected.len, m.mlx_array_ndim(arr));
    for (expected, 0..) |dim, d| {
        try std.testing.expectEqual(dim, m.mlx_array_dim(arr, @intCast(d)));
    }
}

test "gpu: #667 qs_elem_slice3 reduce_axis (u32, i64, u64) multi-pass sum/max/min exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const O: usize = 2;
    const R: usize = 307; // > 256 so k += 256u second pass and all 8 simdgroups / tree levels run
    const I: usize = 3;
    const sh = [_]c_int{ O, R, I };
    const n_lanes = O * I;

    // 1. qs_reduce_axis_u32: >2^31 values (kills signed max/min), wrapping sum, extreme at k=R-1 and k=257.
    {
        var host: [O * R * I]u32 = undefined;
        for (0..O) |o| for (0..R) |r| for (0..I) |inn| {
            const lane = o * I + inn;
            const base: u32 = switch (lane) {
                0 => 0x8000_0100 +% @as(u32, @intCast(r * 13 + 7)),
                1 => 0x0001_0000 +% @as(u32, @intCast((r * 37 + 11) % 997)),
                2 => 0x9000_0000 +% @as(u32, @intCast((r * 23 + 5) % 4093)),
                3 => 0x7FFF_0000 +% @as(u32, @intCast(r * 29 + 3)),
                4 => 0xA000_1000 +% @as(u32, @intCast((r * 41 + 19) % 1021)),
                else => 0x1234_5000 +% @as(u32, @intCast(r * 17 + 1)),
            };
            host[(o * R + r) * I + inn] = base;
        };
        // Place unique max and min both in second pass (k >= 256, incl. R-1) and in tid >= 224
        // (simdgroup 7 / upper tree half 128..255) so neither merge-loop nor tree truncation survives.
        // Lane 0 puts small (<2^31) 5 at k=290 (tid=34, sg 1) in the same simdgroup as 0xFFFF_FFFE
        // (k=306, tid=50, sg 1), and lane 1 has all other values <2^31 with max 0xFFFF_FFFC at tid=240
        // (sg 7), so a signed max inside each simdgroup fails even when the cross-sg merge is unsigned.
        host[(0 * R + (R - 1)) * I + 0] = 0xFFFF_FFFE;
        host[(0 * R + 290) * I + 0] = 0x0000_0005; // tid=34 (sg 1), same sg as k=306 (tid=50)
        host[(0 * R + 240) * I + 1] = 0xFFFF_FFFC; // tid=240 max (all other lane-1 values < 2^31)
        host[(0 * R + 229) * I + 2] = 0x0000_0001; // tid=229 min
        host[(1 * R + 248) * I + 0] = 0x0000_0003; // tid=248 min
        host[(1 * R + 231) * I + 1] = 0xFFFF_FFF0; // tid=231 max
        host[(1 * R + (R - 1)) * I + 2] = 0x0000_0002;
        host[(1 * R + 250) * I + 2] = 0xFFFF_FFE0; // tid=250 max

        const arr = m.mlx_array_new_data(@ptrCast(&host), &sh, 3, .uint32);
        defer _ = m.mlx_array_free(arr);

        for ([_]u32{ 0, 2, 3 }) |rop| {
            const keepdims = (rop == 2);
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            const rc = switch (rop) {
                0 => m.mlx_sum_axis(&out, arr, 1, keepdims, s),
                2 => m.mlx_max_axis(&out, arr, 1, keepdims, s),
                3 => m.mlx_min_axis(&out, arr, 1, keepdims, s),
                else => unreachable,
            };
            try std.testing.expectEqual(@as(c_int, 0), rc);
            try elemSlice3ExpectShape(out, if (keepdims) &.{ O, 1, I } else &.{ O, I });
            const got = try elemSlice3EvalAndRead(u32, out, n_lanes);
            for (0..O) |o| for (0..I) |inn| {
                var sum_v: u32 = 0;
                var max_v: u32 = 0;
                var min_v: u32 = std.math.maxInt(u32);
                for (0..R) |r| {
                    const v = host[(o * R + r) * I + inn];
                    sum_v +%= v;
                    if (v > max_v) max_v = v;
                    if (v < min_v) min_v = v;
                }
                const expected: u32 = switch (rop) {
                    0 => sum_v,
                    2 => max_v,
                    3 => min_v,
                    else => unreachable,
                };
                try std.testing.expectEqual(expected, got[o * I + inn]);
            };
        }
    }

    // 2. qs_reduce_axis_i64: >2^35 signed magnitudes (kills 32-bit truncation & unsigned max/min).
    {
        var host: [O * R * I]i64 = undefined;
        for (0..O) |o| for (0..R) |r| for (0..I) |inn| {
            const lane = o * I + inn;
            const step: i64 = @as(i64, @intCast(r)) * 0x1_0001_0003 + @as(i64, @intCast(lane * 97 + 11));
            host[(o * R + r) * I + inn] = switch (lane) {
                0 => -0x500_0000_0000 + step, // all-negative lane
                1 => 0x400_0000_0000 - step, // all-positive lane
                2 => if ((r & 1) == 0) step else -step, // mixed sign
                3 => -0x200_0000_0000 - @as(i64, @intCast((r * 53 + 7) % 1009)) * 0x1_0000_0001,
                4 => 0x100_0000_0000 + @as(i64, @intCast((r * 61 + 3) % 797)) * 0x2_0000_0005,
                else => @as(i64, @intCast(r)) * -0x3_0000_0007 + 0x150_0000_0000,
            };
        };
        // Extreme values in second pass (k = R - 1, 257) and in tid >= 224 (upper tree half 128..255).
        host[(0 * R + (R - 1)) * I + 0] = -0x001_0000_0001; // highest (least negative) in all-negative lane
        host[(0 * R + 257) * I + 0] = -0x900_0000_0009; // lowest in all-negative lane
        host[(0 * R + 240) * I + 1] = 0x900_0000_000B; // tid=240 max
        host[(0 * R + 229) * I + 2] = -0x850_0000_0005; // tid=229 min
        host[(1 * R + 248) * I + 0] = -0x880_0000_0007; // tid=248 min
        host[(1 * R + 231) * I + 1] = 0x890_0000_0003; // tid=231 max
        host[(1 * R + (R - 1)) * I + 2] = 0x900_0000_0007;
        host[(1 * R + 250) * I + 2] = -0x810_0000_0003; // tid=250 min

        const arr = m.mlx_array_new_data(@ptrCast(&host), &sh, 3, .int64);
        defer _ = m.mlx_array_free(arr);

        for ([_]u32{ 0, 2, 3 }) |rop| {
            const keepdims = (rop == 3);
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            const rc = switch (rop) {
                0 => m.mlx_sum_axis(&out, arr, 1, keepdims, s),
                2 => m.mlx_max_axis(&out, arr, 1, keepdims, s),
                3 => m.mlx_min_axis(&out, arr, 1, keepdims, s),
                else => unreachable,
            };
            try std.testing.expectEqual(@as(c_int, 0), rc);
            try elemSlice3ExpectShape(out, if (keepdims) &.{ O, 1, I } else &.{ O, I });
            const got = try elemSlice3EvalAndRead(i64, out, n_lanes);
            for (0..O) |o| for (0..I) |inn| {
                var sum_v: i64 = 0;
                var max_v: i64 = std.math.minInt(i64);
                var min_v: i64 = std.math.maxInt(i64);
                for (0..R) |r| {
                    const v = host[(o * R + r) * I + inn];
                    sum_v +%= v;
                    if (v > max_v) max_v = v;
                    if (v < min_v) min_v = v;
                }
                const expected: i64 = switch (rop) {
                    0 => sum_v,
                    2 => max_v,
                    3 => min_v,
                    else => unreachable,
                };
                try std.testing.expectEqual(expected, got[o * I + inn]);
            };
        }
    }

    // 3. qs_reduce_axis_u64: >2^63 values (kills signed i64 comparison and 32-bit truncation).
    {
        var host: [O * R * I]u64 = undefined;
        for (0..O) |o| for (0..R) |r| for (0..I) |inn| {
            const lane = o * I + inn;
            const hi: u64 = (if ((lane & 1) == 0) @as(u64, 0x8000_0100) else @as(u64, 0x1000_0200)) +% @as(u64, @intCast(r * 19 + lane * 7));
            const lo: u64 = 0x2000_0000 +% @as(u64, @intCast(r * 131 + lane * 43));
            host[(o * R + r) * I + inn] = (hi << 32) | (lo & 0xFFFF_FFFF);
        };
        // Extreme values in second pass (k = R - 1, 257) and in tid >= 224 (upper tree half 128..255).
        host[(0 * R + (R - 1)) * I + 0] = 0xFFFF_FFFF_FFFF_FFFA;
        host[(0 * R + 257) * I + 0] = 0x0000_0000_0000_0009;
        host[(0 * R + 240) * I + 1] = 0xFFFF_FFFF_FFFF_FFF0; // tid=240 max
        host[(0 * R + 229) * I + 2] = 0x0000_0000_0000_0001; // tid=229 min
        host[(1 * R + 248) * I + 0] = 0x0000_0000_0000_0004; // tid=248 min
        host[(1 * R + (R - 1)) * I + 1] = 0x0000_0000_0000_0003;
        host[(1 * R + 231) * I + 1] = 0xFFFF_FFFE_ABCD_EF01; // tid=231 max
        host[(1 * R + 250) * I + 2] = 0xFFFF_FFFE_1234_5678; // tid=250 max

        const arr = m.mlx_array_new_data(@ptrCast(&host), &sh, 3, .uint64);
        defer _ = m.mlx_array_free(arr);

        for ([_]u32{ 0, 2, 3 }) |rop| {
            const keepdims = (rop == 0);
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            const rc = switch (rop) {
                0 => m.mlx_sum_axis(&out, arr, 1, keepdims, s),
                2 => m.mlx_max_axis(&out, arr, 1, keepdims, s),
                3 => m.mlx_min_axis(&out, arr, 1, keepdims, s),
                else => unreachable,
            };
            try std.testing.expectEqual(@as(c_int, 0), rc);
            try elemSlice3ExpectShape(out, if (keepdims) &.{ O, 1, I } else &.{ O, I });
            const got = try elemSlice3EvalAndRead(u64, out, n_lanes);
            for (0..O) |o| for (0..I) |inn| {
                var sum_v: u64 = 0;
                var max_v: u64 = 0;
                var min_v: u64 = std.math.maxInt(u64);
                for (0..R) |r| {
                    const v = host[(o * R + r) * I + inn];
                    sum_v +%= v;
                    if (v > max_v) max_v = v;
                    if (v < min_v) min_v = v;
                }
                const expected: u64 = switch (rop) {
                    0 => sum_v,
                    2 => max_v,
                    3 => min_v,
                    else => unreachable,
                };
                try std.testing.expectEqual(expected, got[o * I + inn]);
            };
        }
    }
}

test "gpu: #667 qs_elem_slice3 argmax_axis (bf16, i32) multi-pass + tie-break + negative exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const O: usize = 2;
    const R: usize = 307; // > 256 so k += 256u second pass runs
    const I: usize = 3;
    const sh = [_]c_int{ O, R, I };
    // Expected winning indices per lane (o*I + inn):
    //   lane 0: unique max at R-1 (306, second pass off-by-one)
    //   lane 1: all-negative lane, unique max at 257 (signed negative ordering + minInt(i32))
    //   lane 2: same-thread tie across passes at 17 and 273 (17+256) -> lowest index 17 wins
    //   lane 3: cross-thread tie with lower index on higher tid (200 on tid 200 vs 256 on tid 0)
    //           -> lowest index 200 wins (kills tree tie-break deletion)
    //   lane 4: unique max at 0
    //   lane 5: unique max at 255 (last thread of first pass)
    const expected_idx = [O * I]u32{ 306, 257, 17, 200, 0, 255 };

    // 1. qs_argmax_axis_bf16
    {
        var host: [O * R * I]u16 = undefined;
        for (0..O) |o| for (0..R) |r| for (0..I) |inn| {
            const lane = o * I + inn;
            const v: f32 = if (lane == 1)
                -20.0 - @as(f32, @floatFromInt((r * 11 + 3) % 37)) * 0.25
            else
                -4.0 + @as(f32, @floatFromInt((r * 13 + lane * 5) % 29)) * 0.25;
            host[(o * R + r) * I + inn] = qs.f32ToBf16(v);
        };
        host[(0 * R + 306) * I + 0] = qs.f32ToBf16(9.5);
        host[(0 * R + 257) * I + 1] = qs.f32ToBf16(-1.25); // still negative, highest in lane 1
        host[(0 * R + 17) * I + 2] = qs.f32ToBf16(12.25);
        host[(0 * R + 273) * I + 2] = qs.f32ToBf16(12.25); // same-thread tie with 17 (17+256)
        host[(1 * R + 200) * I + 0] = qs.f32ToBf16(14.5); // lower index on higher tid (200)
        host[(1 * R + 256) * I + 0] = qs.f32ToBf16(14.5); // higher index on lower tid (0)
        host[(1 * R + 0) * I + 1] = qs.f32ToBf16(11.0);
        host[(1 * R + 255) * I + 2] = qs.f32ToBf16(10.75);

        const arr = m.mlx_array_new_data(@ptrCast(&host), &sh, 3, .bfloat16);
        defer _ = m.mlx_array_free(arr);

        for ([_]bool{ false, true }) |keepdims| {
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_argmax_axis(&out, arr, 1, keepdims, s));
            try elemSlice3ExpectShape(out, if (keepdims) &.{ O, 1, I } else &.{ O, I });
            const got = try elemSlice3EvalAndRead(u32, out, O * I);
            try std.testing.expectEqualSlices(u32, &expected_idx, got);
        }

        // Short-axis (R=7 < 256) check exercises idle-thread sentinel (0xFFFFFFFFu) handling.
        const short_sh = [_]c_int{ 2, 7 };
        const short_bf = [_]u16{
            qs.f32ToBf16(-8.0), qs.f32ToBf16(-3.5), qs.f32ToBf16(-2.0), qs.f32ToBf16(-5.0), qs.f32ToBf16(-2.0), qs.f32ToBf16(-9.0), qs.f32ToBf16(-4.0),
            qs.f32ToBf16(1.0),  qs.f32ToBf16(4.5),  qs.f32ToBf16(3.0),  qs.f32ToBf16(2.5),  qs.f32ToBf16(0.5),  qs.f32ToBf16(4.0),  qs.f32ToBf16(7.5),
        };
        const short_arr = m.mlx_array_new_data(@ptrCast(&short_bf), &short_sh, 2, .bfloat16);
        defer _ = m.mlx_array_free(short_arr);
        var short_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(short_out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argmax_axis(&short_out, short_arr, 1, false, s));
        try elemSlice3ExpectShape(short_out, &.{2});
        try std.testing.expectEqualSlices(u32, &.{ 2, 6 }, try elemSlice3EvalAndRead(u32, short_out, 2));
    }

    // 2. qs_argmax_axis_i32
    {
        var host: [O * R * I]i32 = undefined;
        for (0..O) |o| for (0..R) |r| for (0..I) |inn| {
            const lane = o * I + inn;
            host[(o * R + r) * I + inn] = if (lane == 1)
                -500_000 - @as(i32, @intCast((r * 19 + 7) % 1000))
            else
                -1000 + @as(i32, @intCast((r * 23 + lane * 11) % 700));
        };
        host[(0 * R + 306) * I + 0] = 50_000;
        host[(0 * R + 0) * I + 1] = std.math.minInt(i32);
        host[(0 * R + 257) * I + 1] = -42; // still negative, highest in lane 1
        host[(0 * R + 17) * I + 2] = 77_777;
        host[(0 * R + 273) * I + 2] = 77_777;
        host[(1 * R + 200) * I + 0] = 88_888; // lower index on higher tid (200)
        host[(1 * R + 256) * I + 0] = 88_888; // higher index on lower tid (0)
        host[(1 * R + 0) * I + 1] = 66_666;
        host[(1 * R + 255) * I + 2] = 55_555;

        const arr = m.mlx_array_new_data(@ptrCast(&host), &sh, 3, .int32);
        defer _ = m.mlx_array_free(arr);

        for ([_]bool{ false, true }) |keepdims| {
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_argmax_axis(&out, arr, 1, keepdims, s));
            try elemSlice3ExpectShape(out, if (keepdims) &.{ O, 1, I } else &.{ O, I });
            const got = try elemSlice3EvalAndRead(u32, out, O * I);
            try std.testing.expectEqualSlices(u32, &expected_idx, got);
        }

        // Short-axis (R=7 < 256) check exercises idle-thread sentinel (0xFFFFFFFFu) handling.
        const short_sh = [_]c_int{ 2, 7 };
        const short_i32 = [_]i32{
            -900, -300, -100, -400, -100, -800, -500,
            10,   45,   30,   25,   5,    40,   75,
        };
        const short_arr = m.mlx_array_new_data(@ptrCast(&short_i32), &short_sh, 2, .int32);
        defer _ = m.mlx_array_free(short_arr);
        var short_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(short_out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argmax_axis(&short_out, short_arr, 1, false, s));
        try elemSlice3ExpectShape(short_out, &.{2});
        try std.testing.expectEqualSlices(u32, &.{ 2, 6 }, try elemSlice3EvalAndRead(u32, short_out, 2));
    }
}

test "gpu: #667 qs_elem_slice3 cum_axis (bf16, i32) multi-block cumsum + cummax exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const O: usize = 2;
    const R: usize = 525; // > 512 (3 blocks: 0, 256, 512) so cross-block carry combining is exercised
    const I: usize = 3;
    const total = O * R * I;
    const sh = [_]c_int{ O, R, I };

    // 1. qs_cum_axis_bf16 (cumsum + cummax across all 4 reverse/inclusive combinations).
    //    Quarter-integer inputs keep every f32 partial sum exact regardless of tree order,
    //    while cumulative sums cross 256.0 where bf16 ULP=2.0 (killing truncating bf16 casts).
    {
        var host_sum: [total]u16 = undefined;
        var host_max: [total]u16 = undefined;
        const deltas = [_]f32{ 1.5, 0.25, 1.25, -0.5, 2.0, 0.75, 1.0 };
        for (0..O) |o| for (0..R) |r| for (0..I) |inn| {
            const lane = o * I + inn;
            const d = deltas[(r * 3 + lane) % deltas.len];
            host_sum[(o * R + r) * I + inn] = qs.f32ToBf16(d);
            // Lane 1 is all-negative so exclusive cummax identity (-inf vs 0) is tested.
            const mv: f32 = if (lane == 1)
                -30.0 + @as(f32, @floatFromInt((r * 17 + 5) % 41)) * 0.5
            else
                -10.0 + @as(f32, @floatFromInt((r * 23 + lane * 13) % 53)) * 0.5;
            host_max[(o * R + r) * I + inn] = qs.f32ToBf16(mv);
        };
        host_max[(0 * R + 0) * I + 0] = qs.f32ToBf16(20.5);
        host_max[(0 * R + (R - 1)) * I + 0] = qs.f32ToBf16(24.0);
        host_max[(1 * R + 270) * I + 2] = qs.f32ToBf16(31.25);

        const arr_sum = m.mlx_array_new_data(@ptrCast(&host_sum), &sh, 3, .bfloat16);
        defer _ = m.mlx_array_free(arr_sum);
        const arr_max = m.mlx_array_new_data(@ptrCast(&host_max), &sh, 3, .bfloat16);
        defer _ = m.mlx_array_free(arr_max);

        for ([_]bool{ false, true }) |rev| for ([_]bool{ true, false }) |incl| {
            // cumsum
            {
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_cumsum_axis(&out, arr_sum, 1, rev, incl, m.mlx_optional_dtype.none(), s));
                const got = try elemSlice3EvalAndRead(u16, out, total);
                for (0..O) |o| for (0..I) |inn| {
                    var acc: f32 = 0.0;
                    for (0..R) |step| {
                        const k = if (rev) (R - 1 - step) else step;
                        const idx = (o * R + k) * I + inn;
                        const x = qs.bf16ToF32(host_sum[idx]);
                        const ref_f: f32 = if (incl) blk: {
                            acc += x;
                            break :blk acc;
                        } else blk: {
                            const prev = acc;
                            acc += x;
                            break :blk prev;
                        };
                        try std.testing.expectEqual(qs.f32ToBf16(ref_f), got[idx]);
                    }
                };
            }
            // cummax
            {
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_cummax_axis(&out, arr_max, 1, rev, incl, s));
                const got = try elemSlice3EvalAndRead(u16, out, total);
                for (0..O) |o| for (0..I) |inn| {
                    var acc: f32 = -std.math.inf(f32);
                    for (0..R) |step| {
                        const k = if (rev) (R - 1 - step) else step;
                        const idx = (o * R + k) * I + inn;
                        const x = qs.bf16ToF32(host_max[idx]);
                        const ref_f: f32 = if (incl) blk: {
                            acc = @max(acc, x);
                            break :blk acc;
                        } else blk: {
                            const prev = acc;
                            acc = @max(acc, x);
                            break :blk prev;
                        };
                        try std.testing.expectEqual(qs.f32ToBf16(ref_f), got[idx]);
                    }
                };
            }
        };
    }

    // 2. qs_cum_axis_i32 (cumsum + cummax across all 4 reverse/inclusive combinations).
    {
        var host: [total]i32 = undefined;
        for (0..O) |o| for (0..R) |r| for (0..I) |inn| {
            const lane = o * I + inn;
            host[(o * R + r) * I + inn] = if (lane == 1)
                -9000 + @as(i32, @intCast((r * 31 + 11) % 500)) // all-negative lane (kills ident=0 on exclusive cummax)
            else
                -25 + @as(i32, @intCast((r * 19 + lane * 7) % 61));
        };
        host[(0 * R + 0) * I + 0] = 500;
        host[(0 * R + (R - 1)) * I + 0] = 900;
        host[(1 * R + 275) * I + 2] = 1200;

        const arr = m.mlx_array_new_data(@ptrCast(&host), &sh, 3, .int32);
        defer _ = m.mlx_array_free(arr);

        for ([_]bool{ false, true }) |rev| for ([_]bool{ true, false }) |incl| {
            // cumsum
            {
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_cumsum_axis(&out, arr, 1, rev, incl, m.mlx_optional_dtype.none(), s));
                const got = try elemSlice3EvalAndRead(i32, out, total);
                for (0..O) |o| for (0..I) |inn| {
                    var acc: i32 = 0;
                    for (0..R) |step| {
                        const k = if (rev) (R - 1 - step) else step;
                        const idx = (o * R + k) * I + inn;
                        const x = host[idx];
                        const ref_v: i32 = if (incl) blk: {
                            acc +%= x;
                            break :blk acc;
                        } else blk: {
                            const prev = acc;
                            acc +%= x;
                            break :blk prev;
                        };
                        try std.testing.expectEqual(ref_v, got[idx]);
                    }
                };
            }
            // cummax
            {
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_cummax_axis(&out, arr, 1, rev, incl, s));
                const got = try elemSlice3EvalAndRead(i32, out, total);
                for (0..O) |o| for (0..I) |inn| {
                    var acc: i32 = std.math.minInt(i32);
                    for (0..R) |step| {
                        const k = if (rev) (R - 1 - step) else step;
                        const idx = (o * R + k) * I + inn;
                        const x = host[idx];
                        const ref_v: i32 = if (incl) blk: {
                            acc = @max(acc, x);
                            break :blk acc;
                        } else blk: {
                            const prev = acc;
                            acc = @max(acc, x);
                            break :blk prev;
                        };
                        try std.testing.expectEqual(ref_v, got[idx]);
                    }
                };
            }
        };
    }
}
