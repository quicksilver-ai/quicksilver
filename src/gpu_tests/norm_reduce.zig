//! RMSNorm, reductions, softmax and dynamic RoPE (ops_norm_reduce).
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_operands");
const common = @import("common.zig");
const handleMissingDevice = common.handleMissingDevice;

test "gpu: rmsNorm (M=16, H=2048) accuracy & 0-ULP repeat determinism" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0xabcd_ef01 });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    const d = try case.dims(.{ .M = 16, .H = 2048 });
    const M: usize = @intCast(d.M);
    const H: usize = @intCast(d.H);
    const eps: f32 = 1e-6;

    const x = try case.input("x", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .x, .metal_fast) });
    const w = try case.input("w", .bfloat16, &.{d.H}, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .weight, .metal_fast) });
    const y1 = try case.output("y1", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_fast) });
    const y2 = try case.output("y2", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_fast) });

    // Run twice to verify bit-for-bit repeat determinism.
    inline for (.{ y1, y2 }) |dst| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, dst.tensor, eps, .fast_lossless);
        enc.end();
        _ = try cb.commitAndWait();
    }

    try y1.expectSameAs(u16, y2);

    const xs = try x.logical(u16);
    const ws = try w.logical(u16);
    const want = try std.testing.allocator.alloc(u16, M * H);
    defer std.testing.allocator.free(want);
    const fl = try std.testing.allocator.alloc(f32, M * H);
    defer std.testing.allocator.free(fl);
    for (0..M) |m| {
        var sum_sq: f64 = 0.0;
        for (0..H) |h| {
            const fv: f64 = qs.bf16ToF32(xs[m * H + h]);
            sum_sq += fv * fv;
        }
        const inv: f64 = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(H)) + @as(f64, eps));
        for (0..H) |h| {
            const idx = m * H + h;
            const ref_v: f64 = @as(f64, qs.bf16ToF32(xs[idx])) * inv * @as(f64, qs.bf16ToF32(ws[h]));
            want[idx] = qs.f32ToBf16(@floatCast(ref_v));
            fl[idx] = test_operands.rmsNormFloor(H, ref_v);
        }
    }
    try y1.expectBf16Floors(want, fl, test_operands.BF16_1ULP_REL);
    try y2.expectBf16Floors(want, fl, test_operands.BF16_1ULP_REL);
    try case.finish();
}

test "gpu: Wave 6 vectorized rmsNorm (H=2048, M=8) & strided concat u16x4 parity + 0-ULP determinism" {
    const LS = test_operands.LayoutSpec;

    // 1. Vectorized rmsNorm (H=2048, M=8) across MathOrder.fast_lossless & MathOrder.mlx.
    {
        var ctx = try qs.Context.init(std.testing.allocator);
        defer ctx.deinit();
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x9988_7766 });
        defer case.deinit();

        const d = try case.dims(.{ .M = 8, .H = 2048 });
        const m_u: usize = @intCast(d.M);
        const h_u: usize = @intCast(d.H);
        const eps: f32 = 1e-6;

        const x = try case.input("x", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .x, .metal_fast) });
        const w = try case.input("w", .bfloat16, &.{d.H}, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .weight, .metal_fast) });
        const y1_fast = try case.output("y1_fast", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_fast) });
        const y2_fast = try case.output("y2_fast", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_fast) });
        const y1_mlx = try case.output("y1_mlx", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_mlx) });
        const y2_mlx = try case.output("y2_mlx", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_mlx) });

        const xs = try x.logical(u16);
        const ws = try w.logical(u16);
        const want = try std.testing.allocator.alloc(u16, m_u * h_u);
        defer std.testing.allocator.free(want);
        const fl = try std.testing.allocator.alloc(f32, m_u * h_u);
        defer std.testing.allocator.free(fl);
        for (0..m_u) |r| {
            var sum_sq: f64 = 0.0;
            for (0..h_u) |c| {
                const fv: f64 = qs.bf16ToF32(xs[r * h_u + c]);
                sum_sq += fv * fv;
            }
            const inv: f64 = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(h_u)) + @as(f64, eps));
            for (0..h_u) |c| {
                const idx = r * h_u + c;
                const ref_v: f64 = @as(f64, qs.bf16ToF32(xs[idx])) * inv * @as(f64, qs.bf16ToF32(ws[c]));
                want[idx] = qs.f32ToBf16(@floatCast(ref_v));
                fl[idx] = test_operands.rmsNormFloor(h_u, ref_v);
            }
        }

        const orders = [_]qs.types.MathOrder{ .fast_lossless, .mlx };
        const pairs = [_][2]*test_operands.Operand{ .{ y1_fast, y2_fast }, .{ y1_mlx, y2_mlx } };
        for (orders, pairs) |ord, pair| {
            for (pair) |dst| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, dst.tensor, eps, ord);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try pair[0].expectSameAs(u16, pair[1]);
            const rel: f32 = if (ord == .mlx) test_operands.BF16_2ULP_REL else test_operands.BF16_1ULP_REL;
            try pair[0].expectBf16Floors(want, fl, rel);
            try pair[1].expectBf16Floors(want, fl, rel);
        }
        try case.finish();
    }

    // 2. Strided BF16 concat via `qs_copy_into_slice_u16x4` (both non-inner & inner axis,
    //    plus mixed u16x4 + scalar tail) — exact 0-ULP parity & repeat determinism.
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx_m = try m.getContext();
    var case_c = try test_operands.Case.init(ctx_m, std.testing.allocator, .{ .seed = 0x9988_7702 });
    defer case_c.deinit();

    // Build 3D BF16 inputs [4, 6, 16] and [4, 6, 7] and swapaxes(0, 1) -> strided [6, 4, *] with inner stride == 1.
    const dc = try case_c.dims(.{ .D0 = 4, .D1 = 6, .D2 = 16, .D2c = 7 });
    const a_raw = try case_c.mlxInput("a_raw", .bfloat16, &.{ dc.D0, dc.D1, dc.D2 }, .{ .layout = .packed_no_contract });
    const b_raw = try case_c.mlxInput("b_raw", .bfloat16, &.{ dc.D0, dc.D1, dc.D2 }, .{ .layout = .packed_no_contract });
    const c_raw = try case_c.mlxInput("c_raw", .bfloat16, &.{ dc.D0, dc.D1, dc.D2c }, .{ .layout = .packed_no_contract });
    const h_a = try a_raw.logical(u16);
    const h_b = try b_raw.logical(u16);
    const h_c = try c_raw.logical(u16);

    var a_sw = m.mlx_array_new();
    defer _ = m.mlx_array_free(a_sw);
    var b_sw = m.mlx_array_new();
    defer _ = m.mlx_array_free(b_sw);
    var c_sw = m.mlx_array_new();
    defer _ = m.mlx_array_free(c_sw);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&a_sw, a_raw.mlx_arr.?, 0, 1, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&b_sw, b_raw.mlx_arr.?, 0, 1, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&c_sw, c_raw.mlx_arr.?, 0, 1, s));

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

    // (b) Concat along inner axis 2: [6, 4, 16] (u16x4) + [6, 4, 16] (u16x4) + [6, 4, 7] (scalar u16) -> [6, 4, 39].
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
    try std.testing.expectEqualSlices(u16, p2_a[0 .. 6 * 4 * 39], p2_b[0 .. 6 * 4 * 39]);
    for (0..6) |d0| {
        for (0..4) |d1| {
            const out_base = (d0 * 4 + d1) * 39;
            for (0..16) |d2| {
                const src_idx = (d1 * 6 + d0) * 16 + d2;
                try std.testing.expectEqual(h_a[src_idx], p2_a[out_base + d2]);
                try std.testing.expectEqual(h_b[src_idx], p2_a[out_base + 16 + d2]);
            }
            for (0..7) |d2| {
                const src_idx = (d1 * 6 + d0) * 7 + d2;
                try std.testing.expectEqual(h_c[src_idx], p2_a[out_base + 32 + d2]);
            }
        }
    }
    try case_c.finish();
}

test "gpu: RMSNorm paired Zig and Metal BF16 rounding order" {
    const reference = @import("../rms_reference.zig");
    qs.types.setMathOrder(.mlx);
    defer qs.types.setMathOrder(null);
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const LS = test_operands.LayoutSpec;

    // Exact sum of squares: every element is ±3.0 so mean(x^2) = 9 and eps = 16 give inverse RMS 1/5
    // exactly, while seeded signs on x and varied weights on w (with w[0] = 1.5 plus other exact bf16
    // weights) pin both the intermediate-cast rounding order (0x3f67 vs 0x3f66) and per-element indexing
    // (`w[h]` / `x_row[h]` at qs_ops_norm_reduce.qk.hpp:263).
    const expected_boundary = qs.f32ToBf16(reference.weighted(1.5, 3, 0.2));
    try std.testing.expectEqual(@as(u16, 0x3f67), expected_boundary);
    try std.testing.expectEqual(@as(u16, 0x3f66), qs.f32ToBf16(1.5 * 3.0 / 5.0));

    const w_palette = [_]f32{ 1.5, 2.5, 0.75, -1.25, 1.5, -1.5, 0.5, 3.5 };
    for ([_]i32{ 127, 128, 4097 }) |width| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_4500 ^ @as(u64, @intCast(width)) });
        defer case.deinit();
        var scratch = try case.stepScratch(1024 * 1024);
        defer scratch.deinit();

        const d = try case.dims(.{ .M = 2, .H = width });
        const M: usize = @intCast(d.M);
        const H: usize = @intCast(d.H);

        var rng = test_operands.Rng.init(0x5d9a_4511 ^ @as(u64, @intCast(width)));
        const x_host = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(x_host);
        const w_host = try std.testing.allocator.alloc(u16, H);
        defer std.testing.allocator.free(w_host);
        const want = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(want);

        for (0..H) |h| {
            const wf: f32 = if (h == 0) 1.5 else w_palette[(h + @as(usize, @intCast(rng.nextU64() & 7))) % w_palette.len];
            w_host[h] = qs.f32ToBf16(wf);
        }
        var hit_boundary: usize = 0;
        for (0..M) |m| {
            for (0..H) |h| {
                const xf: f32 = if (m == 0 and h == 0)
                    3.0
                else if ((rng.nextU64() & 1) == 0)
                    3.0
                else
                    -3.0;
                x_host[m * H + h] = qs.f32ToBf16(xf);
                const bits = qs.f32ToBf16(reference.weighted(qs.bf16ToF32(w_host[h]), xf, 0.2));
                want[m * H + h] = bits;
                if (bits == expected_boundary) hit_boundary += 1;
            }
        }
        try std.testing.expect(hit_boundary >= 1);

        const x = try case.input("x", .bfloat16, &.{ d.M, d.H }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .x, .metal_mlx),
            .set = .{ .literal_u16 = x_host },
        });
        const w = try case.input("w", .bfloat16, &.{d.H}, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .weight, .metal_mlx),
            .set = .{ .literal_u16 = w_host },
        });
        const out_op = try case.output("out_op", .bfloat16, &.{ d.M, d.H }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_mlx),
        });

        var step = try qs.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        const out_step = try step.rmsNorm(x.tensor, w.tensor, 16);
        try step.submit();
        _ = try step.wait();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, out_op.tensor, 16, .mlx);
        enc.end();
        _ = try cb.commitAndWait();

        try out_op.expectEqual(u16, want);
        try std.testing.expectEqualSlices(u16, want, out_step.hostSlice(u16).?[0 .. M * H]);
        try case.finish();
    }
}

// ---------------------------------------------------------------------------
// #667 Group 3: qs_ops_norm_reduce GPU tests (all 16 non-MLX-order untested /
// parity-only kernels from #655: ropeDynamic, reduceAxis, softmaxAxis).
// The 8 MLX-order kernels are tracked in #760 for the stock-MLX parity table (#544).
// ---------------------------------------------------------------------------

fn normReduceFastExp(x: f32) f32 {
    return std.math.exp2(x * @as(f32, std.math.log2e));
}

test "gpu: #667 ops_norm_reduce ropeDynamic fast_lossless (bf16/f32)" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    const LS = test_operands.LayoutSpec;

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_4701 });
    defer case.deinit();

    // dims=14 < D=18 and half_d=7 (odd) exercises odd-tail + pass-through;
    // `LS.fromContract(..., .x, ...)` gives padded `.inner_unit` strides (x_sb/x_sh/x_ss).
    const d = try case.dimsAllow(.{ .B = 2, .B1 = 1, .H = 3, .S = 5, .D = 18 }, .{ .one = &.{.B1} });
    const B: usize = @intCast(d.B);
    const H: usize = @intCast(d.H);
    const S: usize = @intCast(d.S);
    const D: usize = @intCast(d.D);
    const dims: u32 = 14;
    const half_d: usize = dims / 2;
    const base: f32 = 10000.0;
    const scale: f32 = 0.75;
    const total = B * H * S * D;

    const x_bf = try case.input("x_bf", .bfloat16, &.{ d.B, d.H, d.S, d.D }, .{
        .layout = LS.fromContract(qs.ops.rope_dynamic_contract, .x, .metal_fast_bf16),
    });
    const x_f32 = try case.input("x_f32", .float32, &.{ d.B, d.H, d.S, d.D }, .{
        .layout = LS.fromContract(qs.ops.rope_dynamic_contract, .x, .metal_f32),
    });
    const per_b_vals = [2]i32{ 3, 17 };
    const bcast_vals = [1]i32{11};
    const off_per_b = try case.input("off_per_b", .int32, &.{d.B}, .{
        .layout = LS.fromContract(qs.ops.rope_dynamic_contract, .offsets, .metal_fast_bf16),
        .set = .{ .literal_i32 = &per_b_vals },
    });
    const off_bcast = try case.input("off_bcast", .int32, &.{d.B1}, .{
        .layout = LS.fromContract(qs.ops.rope_dynamic_contract, .offsets, .metal_fast_bf16),
        .set = .{ .literal_i32 = &bcast_vals },
    });

    const x_bf_l = try x_bf.logical(u16);
    const x_f32_l = try x_f32.logical(f32);
    const inv_freq_scale_f64: f64 = -2.0 * std.math.log2(@as(f64, base)) / @as(f64, @floatFromInt(dims));

    const want_bf_dyn = try std.testing.allocator.alloc(u16, total);
    defer std.testing.allocator.free(want_bf_dyn);
    const want_f32_dyn = try std.testing.allocator.alloc(f32, total);
    defer std.testing.allocator.free(want_f32_dyn);
    const fl_f32_dyn = try std.testing.allocator.alloc(f32, total);
    defer std.testing.allocator.free(fl_f32_dyn);

    const want_bf_st = try std.testing.allocator.alloc(u16, total);
    defer std.testing.allocator.free(want_bf_st);
    const want_f32_st = try std.testing.allocator.alloc(f32, total);
    defer std.testing.allocator.free(want_f32_st);
    const fl_f32_st = try std.testing.allocator.alloc(f32, total);
    defer std.testing.allocator.free(fl_f32_st);

    inline for (.{ false, true }) |traditional| {
        const out_dyn_bf = try case.output("out_dyn_bf", .bfloat16, &.{ d.B, d.H, d.S, d.D }, .{
            .layout = LS.fromContract(qs.ops.rope_dynamic_contract, .out, .metal_fast_bf16),
        });
        const out_static_bf = try case.output("out_static_bf", .bfloat16, &.{ d.B, d.H, d.S, d.D }, .{
            .layout = LS.fromContract(qs.ops.rope_contract, .out, .metal_fast_bf16),
        });
        const out_bcast_bf = try case.output("out_bcast_bf", .bfloat16, &.{ d.B, d.H, d.S, d.D }, .{
            .layout = LS.fromContract(qs.ops.rope_dynamic_contract, .out, .metal_fast_bf16),
        });
        const out_dyn_f32 = try case.output("out_dyn_f32", .float32, &.{ d.B, d.H, d.S, d.D }, .{
            .layout = LS.fromContract(qs.ops.rope_dynamic_contract, .out, .metal_f32),
        });
        const out_static_f32 = try case.output("out_static_f32", .float32, &.{ d.B, d.H, d.S, d.D }, .{
            .layout = LS.fromContract(qs.ops.rope_contract, .out, .metal_f32),
        });
        const out_bcast_f32 = try case.output("out_bcast_f32", .float32, &.{ d.B, d.H, d.S, d.D }, .{
            .layout = LS.fromContract(qs.ops.rope_dynamic_contract, .out, .metal_f32),
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.ropeDynamic(ctx.dev, &ctx.pipelines, &enc, x_bf.tensor, off_per_b.tensor, out_dyn_bf.tensor, dims, traditional, base, scale, .fast_lossless);
        try qs.ops.rope(ctx.dev, &ctx.pipelines, &enc, x_bf.tensor, out_static_bf.tensor, dims, traditional, base, scale, bcast_vals[0], .fast_lossless);
        try qs.ops.ropeDynamic(ctx.dev, &ctx.pipelines, &enc, x_bf.tensor, off_bcast.tensor, out_bcast_bf.tensor, dims, traditional, base, scale, .fast_lossless);
        try qs.ops.ropeDynamic(ctx.dev, &ctx.pipelines, &enc, x_f32.tensor, off_per_b.tensor, out_dyn_f32.tensor, dims, traditional, base, scale, .fast_lossless);
        try qs.ops.rope(ctx.dev, &ctx.pipelines, &enc, x_f32.tensor, out_static_f32.tensor, dims, traditional, base, scale, bcast_vals[0], .fast_lossless);
        try qs.ops.ropeDynamic(ctx.dev, &ctx.pipelines, &enc, x_f32.tensor, off_bcast.tensor, out_bcast_f32.tensor, dims, traditional, base, scale, .fast_lossless);
        enc.end();
        _ = try cb.commitAndWait();

        // Static and dynamic broadcast must be 0-ULP bit-identical for both bf16 and f32.
        try out_static_bf.expectSameAs(u16, out_bcast_bf);
        try out_static_f32.expectSameAs(f32, out_bcast_f32);

        const modes = [_]struct {
            offs: [2]i32,
            wbf: []u16,
            wf32: []f32,
            ff32: []f32,
        }{
            .{ .offs = per_b_vals, .wbf = want_bf_dyn, .wf32 = want_f32_dyn, .ff32 = fl_f32_dyn },
            .{ .offs = .{ bcast_vals[0], bcast_vals[0] }, .wbf = want_bf_st, .wf32 = want_f32_st, .ff32 = fl_f32_st },
        };
        for (modes) |md| {
            for (0..B) |b_idx| {
                for (0..H) |h_idx| {
                    for (0..S) |s_idx| {
                        const row_off = ((b_idx * H + h_idx) * S + s_idx) * D;
                        const pos: f64 = @as(f64, @floatFromInt(md.offs[b_idx] + @as(i32, @intCast(s_idx)))) * @as(f64, scale);
                        for (0..half_d) |i| {
                            const th: f64 = pos * std.math.exp2(@as(f64, @floatFromInt(i)) * inv_freq_scale_f64);
                            const c: f64 = @cos(th);
                            const sn: f64 = @sin(th);
                            const ia = if (traditional) 2 * i else i;
                            const ib = if (traditional) 2 * i + 1 else i + half_d;

                            const xa_bf: f64 = qs.bf16ToF32(x_bf_l[row_off + ia]);
                            const xb_bf: f64 = qs.bf16ToF32(x_bf_l[row_off + ib]);
                            md.wbf[row_off + ia] = qs.llm_ref.f64ToBf16(xa_bf * c - xb_bf * sn);
                            md.wbf[row_off + ib] = qs.llm_ref.f64ToBf16(xa_bf * sn + xb_bf * c);

                            const xa_f: f64 = x_f32_l[row_off + ia];
                            const xb_f: f64 = x_f32_l[row_off + ib];
                            md.wf32[row_off + ia] = @floatCast(xa_f * c - xb_f * sn);
                            md.wf32[row_off + ib] = @floatCast(xa_f * sn + xb_f * c);
                            const fl_f = test_operands.ropePairFloor(xa_f, xb_f, @abs(th));
                            md.ff32[row_off + ia] = fl_f;
                            md.ff32[row_off + ib] = fl_f;
                        }
                        for (dims..D) |d_idx| {
                            md.wbf[row_off + d_idx] = x_bf_l[row_off + d_idx];
                            md.wf32[row_off + d_idx] = x_f32_l[row_off + d_idx];
                            md.ff32[row_off + d_idx] = 0.0;
                        }
                    }
                }
            }
        }

        // Exact 0-ULP bit compare for bf16 (kills truncating bf16 store mutants).
        try out_dyn_bf.expectEqual(u16, want_bf_dyn);
        try out_static_bf.expectEqual(u16, want_bf_st);
        try out_bcast_bf.expectEqual(u16, want_bf_st);
        try out_dyn_f32.expectF32Floors(want_f32_dyn, fl_f32_dyn, test_operands.MOE_ROUTE_F32_REL);
        try out_static_f32.expectF32Floors(want_f32_st, fl_f32_st, test_operands.MOE_ROUTE_F32_REL);
        try out_bcast_f32.expectF32Floors(want_f32_st, fl_f32_st, test_operands.MOE_ROUTE_F32_REL);

        // Pass-through dims (dims..D) must stay 0-ULP bit-exact on f32 as well (bf16 covered above).
        const got_f32 = try out_dyn_f32.logical(f32);
        for (0..B * H * S) |row| {
            for (dims..D) |d_idx| {
                try std.testing.expectEqual(@as(u32, @bitCast(x_f32_l[row * D + d_idx])), @as(u32, @bitCast(got_f32[row * D + d_idx])));
            }
        }
    }
    try case.finish();
}

test "gpu: #667 ops_norm_reduce reduceAxis fast_lossless small/tree (bf16/f32/i32)" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    const LS = test_operands.LayoutSpec;

    // fast_lossless R=4 (unrolled sum/mean path at qs_ops_norm_reduce.qk.hpp:815-820),
    // R=7 (small <= 32), and R=601 (tree > 512: passes 0/1/2 + all 8 simdgroups)
    // for bf16->bf16, bf16->f32, f32->f32 (all 5 ops) and i32->i32 (sum/mean/max/min).
    {
        const cfgs = [_]struct { outer: i32, R: i32, inner: i32 }{
            .{ .outer = 2, .R = 4, .inner = 3 }, // unrolled R==4 fast path
            .{ .outer = 2, .R = 7, .inner = 3 }, // small (<= 32)
            .{ .outer = 2, .R = 601, .inner = 3 }, // tree (> 512: passes 0/1/2 + all 8 simdgroups)
        };
        const float_ops = [_]qs.ops.ReduceOp{ .sum, .mean, .max, .min, .logsumexp };
        const int_ops = [_]qs.ops.ReduceOp{ .sum, .mean, .max, .min };

        for (cfgs) |cfg| {
            var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_4710 ^ @as(u64, @intCast(cfg.R)) });
            defer case.deinit();
            const d = try case.dims(.{ .O = cfg.outer, .R = cfg.R, .I = cfg.inner });
            const outer: usize = @intCast(d.O);
            const R: usize = @intCast(d.R);
            const inner: usize = @intCast(d.I);
            const route: qs.ops.ReduceAxisRoute = if (R <= 32) .small else .tree;

            const total = outer * R * inner;
            const bf_host = try std.testing.allocator.alloc(u16, total);
            defer std.testing.allocator.free(bf_host);
            const f32_host = try std.testing.allocator.alloc(f32, total);
            defer std.testing.allocator.free(f32_host);
            const i32_host = try std.testing.allocator.alloc(i32, total);
            defer std.testing.allocator.free(i32_host);

            var rng = test_operands.Rng.init(0x5d9a_4711 ^ @as(u64, @intCast(cfg.R)));
            for (0..outer) |o| {
                // Row 1 shifted by +80.0 so logsumexp tests max-shift stability (exp(80) overflows without shift).
                // Place unique global max at r = R - 1 on row 0 and unique global min at r = R - 1 on row 1
                // so off-by-one mutants (`r + 1 < R`) in max/min loops fail on both small and tree paths.
                const shift: f32 = if (o == 1) 80.0 else 0.0;
                for (0..R) |r| {
                    for (0..inner) |i| {
                        const idx = (o * R + r) * inner + i;
                        const qstep: i32 = @as(i32, @intCast(rng.nextU64() % 37)) - 18;
                        const base_v: f32 = if (r == R - 1)
                            (if (o == 0) @as(f32, 6.0) else @as(f32, -6.0))
                        else
                            @as(f32, @floatFromInt(qstep)) * 0.25;
                        const v = base_v + shift;
                        bf_host[idx] = qs.f32ToBf16(v);
                        f32_host[idx] = v;
                        i32_host[idx] = if (r == R - 1)
                            (if (o == 0) @as(i32, 999) else @as(i32, -999))
                        else
                            (@as(i32, @intCast(rng.nextU64() % 97)) - 48) * (if (o == 1) @as(i32, -3) else @as(i32, 2));
                    }
                }
            }

            const src_bf = try case.input("src_bf", .bfloat16, &.{ d.O, d.R, d.I }, .{
                .layout = LS.fromContract(qs.ops.reduce_axis_contract, .src, route),
                .set = .{ .literal_u16 = bf_host },
            });
            const src_f32 = try case.input("src_f32", .float32, &.{ d.O, d.R, d.I }, .{
                .layout = LS.fromContract(qs.ops.reduce_axis_contract, .src, route),
                .set = .{ .literal_f32 = f32_host },
            });
            const src_i32 = try case.input("src_i32", .int32, &.{ d.O, d.R, d.I }, .{
                .layout = LS.fromContract(qs.ops.reduce_axis_contract, .src, route),
                .set = .{ .literal_i32 = i32_host },
            });

            const want_bf_arr = try std.testing.allocator.alloc(u16, outer * inner);
            defer std.testing.allocator.free(want_bf_arr);
            const want_bf_f32_arr = try std.testing.allocator.alloc(f32, outer * inner);
            defer std.testing.allocator.free(want_bf_f32_arr);
            const want_f32_arr = try std.testing.allocator.alloc(f32, outer * inner);
            defer std.testing.allocator.free(want_f32_arr);

            for (float_ops) |op| {
                const dst_bf = try case.output("dst_bf", .bfloat16, &.{ d.O, d.I }, .{
                    .layout = LS.fromContract(qs.ops.reduce_axis_contract, .dst, route),
                });
                const dst_bf_f32 = try case.output("dst_bf_f32", .float32, &.{ d.O, d.I }, .{
                    .layout = LS.fromContract(qs.ops.reduce_axis_contract, .dst, route),
                });
                const dst_f32 = try case.output("dst_f32", .float32, &.{ d.O, d.I }, .{
                    .layout = LS.fromContract(qs.ops.reduce_axis_contract, .dst, route),
                });

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, src_bf.tensor, dst_bf.tensor, 1, op, .fast_lossless);
                try qs.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, src_bf.tensor, dst_bf_f32.tensor, 1, op, .fast_lossless);
                try qs.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, src_f32.tensor, dst_f32.tensor, 1, op, .fast_lossless);
                enc.end();
                _ = try cb.commitAndWait();

                for (0..outer) |o| {
                    for (0..inner) |i| {
                        const out_idx = o * inner + i;
                        var sum_bf: f32 = 0.0;
                        var sum_f: f32 = 0.0;
                        var max_bf: f32 = -std.math.inf(f32);
                        var max_f: f32 = -std.math.inf(f32);
                        var min_bf: f32 = std.math.inf(f32);
                        var min_f: f32 = std.math.inf(f32);
                        for (0..R) |r| {
                            const idx = (o * R + r) * inner + i;
                            const vb: f32 = qs.bf16ToF32(bf_host[idx]);
                            const vf: f32 = f32_host[idx];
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
                            for (0..R) |r| {
                                const idx = (o * R + r) * inner + i;
                                lse_bf += @exp(qs.bf16ToF32(bf_host[idx]) - max_bf);
                                lse_f += @exp(f32_host[idx] - max_f);
                            }
                            lse_bf = max_bf + @log(lse_bf);
                            lse_f = max_f + @log(lse_f);
                        }
                        const want_bf_f32: f32 = switch (op) {
                            .sum => sum_bf,
                            .mean => sum_bf / @as(f32, @floatFromInt(R)),
                            .max => max_bf,
                            .min => min_bf,
                            .logsumexp => lse_bf,
                            .all, .any => unreachable,
                        };
                        const want_f_f32: f32 = switch (op) {
                            .sum => sum_f,
                            .mean => sum_f / @as(f32, @floatFromInt(R)),
                            .max => max_f,
                            .min => min_f,
                            .logsumexp => lse_f,
                            .all, .any => unreachable,
                        };
                        want_bf_arr[out_idx] = qs.f32ToBf16(want_bf_f32);
                        want_bf_f32_arr[out_idx] = want_bf_f32;
                        want_f32_arr[out_idx] = want_f_f32;
                    }
                }
                // Quarter-integer inputs keep sum, mean, max, and min 0-ULP bit-exact in f32
                // across R==4, small, and tree paths; logsumexp uses Metal fast exp/log (<= 2 f32 ULP).
                if (op != .logsumexp) {
                    try dst_bf.expectEqual(u16, want_bf_arr);
                    try dst_bf_f32.expectEqual(f32, want_bf_f32_arr);
                    try dst_f32.expectEqual(f32, want_f32_arr);
                } else {
                    try dst_bf.expectEqual(u16, want_bf_arr);
                    try dst_bf_f32.expectUlp(f32, want_bf_f32_arr, 2);
                    try dst_f32.expectUlp(f32, want_f32_arr, 2);
                }
            }

            const want_i32_arr = try std.testing.allocator.alloc(i32, outer * inner);
            defer std.testing.allocator.free(want_i32_arr);
            for (int_ops) |op| {
                const dst_i32 = try case.output("dst_i32", .int32, &.{ d.O, d.I }, .{
                    .layout = LS.fromContract(qs.ops.reduce_axis_contract, .dst, route),
                });

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, src_i32.tensor, dst_i32.tensor, 1, op, .fast_lossless);
                enc.end();
                _ = try cb.commitAndWait();

                for (0..outer) |o| {
                    for (0..inner) |i| {
                        var acc: i64 = 0;
                        var mx: i32 = std.math.minInt(i32);
                        var mn: i32 = std.math.maxInt(i32);
                        for (0..R) |r| {
                            const v = i32_host[(o * R + r) * inner + i];
                            acc += v;
                            mx = @max(mx, v);
                            mn = @min(mn, v);
                        }
                        want_i32_arr[o * inner + i] = switch (op) {
                            .sum => @intCast(acc),
                            .mean => @intCast(@divTrunc(acc, @as(i64, @intCast(R)))),
                            .max => mx,
                            .min => mn,
                            .logsumexp, .all, .any => unreachable,
                        };
                    }
                }
                try dst_i32.expectEqual(i32, want_i32_arr);
            }
            try case.finish();
        }
    }
}

test "gpu: #667 ops_norm_reduce softmaxAxis fast_lossless small/tree (bf16/f32)" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    const LS = test_operands.LayoutSpec;

    // fast_lossless small (R=7 <= 32) and tree (R=601 > 512, exercising r += 256u multi-pass
    // and all 8 simdgroups including slot 7) for bf16->bf16, bf16->f32, f32->f32 (all 6 kernels).
    {
        const cfgs = [_]struct { outer: i32, R: i32, inner: i32 }{
            .{ .outer = 2, .R = 7, .inner = 3 },
            .{ .outer = 2, .R = 601, .inner = 3 },
        };
        for (cfgs) |cfg| {
            var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_4720 ^ @as(u64, @intCast(cfg.R)) });
            defer case.deinit();
            const d = try case.dims(.{ .O = cfg.outer, .R = cfg.R, .I = cfg.inner });
            const outer: usize = @intCast(d.O);
            const R: usize = @intCast(d.R);
            const inner: usize = @intCast(d.I);
            const route: qs.ops.SoftmaxAxisRoute = if (R <= 32) .small else .tree;

            const total = outer * R * inner;
            const bf_host = try std.testing.allocator.alloc(u16, total);
            defer std.testing.allocator.free(bf_host);
            const f32_host = try std.testing.allocator.alloc(f32, total);
            defer std.testing.allocator.free(f32_host);

            var rng = test_operands.Rng.init(0x5d9a_4721 ^ @as(u64, @intCast(cfg.R)));
            for (0..outer) |o| {
                // Row 0 keeps spread logits (max +3.5 at R-1) so all 8 simdgroups contribute
                // substantially to the normalizer (killing slot-7 drop and stride-512 mutants).
                // Row 1 shifts by +100.0 and places a unique max (+108.0, i.e. 208.0 exact in bf16
                // vs <=102.75) at r = R - 1 so dropping max subtraction OR stopping the max loop at
                // R - 1 (`r + 1 < R`) overflows `exp(>105) -> +inf/NaN` on both small and tree paths.
                const shift: f32 = if (o == 1) 100.0 else 0.0;
                for (0..R) |r| {
                    for (0..inner) |i| {
                        const idx = (o * R + r) * inner + i;
                        const delta: f32 = if (r == R - 1)
                            (if (o == 1) @as(f32, 108.0) else @as(f32, 3.5))
                        else
                            @as(f32, @floatFromInt(@as(i32, @intCast(rng.nextU64() % 23)) - 11)) * 0.25;
                        const v: f32 = shift + delta;
                        bf_host[idx] = qs.f32ToBf16(v);
                        f32_host[idx] = v;
                    }
                }
            }

            const src_bf = try case.input("src_bf", .bfloat16, &.{ d.O, d.R, d.I }, .{
                .layout = LS.fromContract(qs.ops.softmax_axis_contract, .src, route),
                .set = .{ .literal_u16 = bf_host },
            });
            const src_f32 = try case.input("src_f32", .float32, &.{ d.O, d.R, d.I }, .{
                .layout = LS.fromContract(qs.ops.softmax_axis_contract, .src, route),
                .set = .{ .literal_f32 = f32_host },
            });
            const dst_bf = try case.output("dst_bf", .bfloat16, &.{ d.O, d.R, d.I }, .{
                .layout = LS.fromContract(qs.ops.softmax_axis_contract, .dst, route),
            });
            const dst_bf_f32 = try case.output("dst_bf_f32", .float32, &.{ d.O, d.R, d.I }, .{
                .layout = LS.fromContract(qs.ops.softmax_axis_contract, .dst, route),
            });
            const dst_f32 = try case.output("dst_f32", .float32, &.{ d.O, d.R, d.I }, .{
                .layout = LS.fromContract(qs.ops.softmax_axis_contract, .dst, route),
            });

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ops.softmaxAxis(ctx.dev, &ctx.pipelines, &enc, src_bf.tensor, dst_bf.tensor, 1, .fast_lossless);
            try qs.ops.softmaxAxis(ctx.dev, &ctx.pipelines, &enc, src_bf.tensor, dst_bf_f32.tensor, 1, .fast_lossless);
            try qs.ops.softmaxAxis(ctx.dev, &ctx.pipelines, &enc, src_f32.tensor, dst_f32.tensor, 1, .fast_lossless);
            enc.end();
            _ = try cb.commitAndWait();

            const want_bf = try std.testing.allocator.alloc(u16, total);
            defer std.testing.allocator.free(want_bf);
            const want_bf_f32 = try std.testing.allocator.alloc(f32, total);
            defer std.testing.allocator.free(want_bf_f32);
            const want_f32 = try std.testing.allocator.alloc(f32, total);
            defer std.testing.allocator.free(want_f32);

            for (0..outer) |o| {
                for (0..inner) |i| {
                    var m_bf: f32 = -std.math.inf(f32);
                    var m_f: f32 = -std.math.inf(f32);
                    for (0..R) |r| {
                        const idx = (o * R + r) * inner + i;
                        m_bf = @max(m_bf, qs.bf16ToF32(bf_host[idx]));
                        m_f = @max(m_f, f32_host[idx]);
                    }
                    var s_bf: f32 = 0.0;
                    var s_f: f32 = 0.0;
                    for (0..R) |r| {
                        const idx = (o * R + r) * inner + i;
                        s_bf += normReduceFastExp(qs.bf16ToF32(bf_host[idx]) - m_bf);
                        s_f += normReduceFastExp(f32_host[idx] - m_f);
                    }
                    const inv_bf: f32 = 1.0 / s_bf;
                    const inv_f: f32 = 1.0 / s_f;
                    for (0..R) |r| {
                        const idx = (o * R + r) * inner + i;
                        const wb: f32 = normReduceFastExp(qs.bf16ToF32(bf_host[idx]) - m_bf) * inv_bf;
                        const wf: f32 = normReduceFastExp(f32_host[idx] - m_f) * inv_f;
                        want_bf[idx] = qs.f32ToBf16(wb);
                        want_bf_f32[idx] = wb;
                        want_f32[idx] = wf;
                    }
                }
            }
            const f32_tol: u32 = if (R <= 32) 2 else 32;
            try dst_bf.expectEqual(u16, want_bf);
            try dst_bf_f32.expectUlp(f32, want_bf_f32, f32_tol);
            try dst_f32.expectUlp(f32, want_f32, f32_tol);
            try case.finish();
        }
    }
}

test "gpu: op_contract rmsNorm refuses strided views on contiguous-only routes" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    const LS = test_operands.LayoutSpec;

    // ops.rmsNorm: strided x, strided weight (stride[0]=2), and strided out must be refused
    // with InvalidShape on both Metal fast_lossless and Metal mlx routes, while contiguous
    // controls succeed and match CPU reference within analytical rmsNormFloor.
    const eps: f32 = 1e-5;

    for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
        const route: qs.ops.RmsNormRoute = if (ord == .mlx) .metal_mlx else .metal_fast;
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = @as(u64, 0x5d9a_4730) ^ @as(u64, @backingInt(ord)) });
        defer case.deinit();

        const d = try case.dims(.{ .M = 2, .H = 8, .H2 = 16 });
        const M: usize = @intCast(d.M);
        const H: usize = @intCast(d.H);

        // BF16 cases
        {
            const x_strided = try case.input("x_bf_strided", .bfloat16, &.{ d.M, d.H }, .{ .layout = .default_inner_unit });
            const w_bak = try case.input("w_bf_bak", .bfloat16, &.{d.H2}, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .weight, route) });
            var w_strided = w_bak.tensor;
            w_strided.shape[0] = d.H;
            w_strided.strides[0] = 2;
            const out_strided = try case.scratch("out_bf_strided", .bfloat16, &.{ d.M, d.H }, .{ .layout = .default_inner_unit });

            const x_contig = try case.input("x_bf_contig", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .x, route) });
            const w_contig = try case.input("w_bf_contig", .bfloat16, &.{d.H}, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .weight, route) });
            const out_contig = try case.output("out_bf_contig", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, route) });

            var cb = try ctx.beginCommandBuffer(true);
            defer cb.release();
            var enc = try cb.beginCompute();
            try std.testing.expectError(qs.Error.InvalidShape, qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_strided.tensor, w_contig.tensor, out_contig.tensor, eps, ord));
            try std.testing.expectError(qs.Error.InvalidShape, qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_contig.tensor, w_strided, out_contig.tensor, eps, ord));
            try std.testing.expectError(qs.Error.InvalidShape, qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_contig.tensor, w_contig.tensor, out_strided.tensor, eps, ord));
            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_contig.tensor, w_contig.tensor, out_contig.tensor, eps, ord);
            enc.end();
            _ = try cb.commitAndWait();

            const xc = try x_contig.logical(u16);
            const wc = try w_contig.logical(u16);
            const want = try std.testing.allocator.alloc(u16, M * H);
            defer std.testing.allocator.free(want);
            const fl = try std.testing.allocator.alloc(f32, M * H);
            defer std.testing.allocator.free(fl);
            for (0..M) |r| {
                var sum_sq: f64 = 0.0;
                for (0..H) |c| {
                    const xf: f64 = qs.bf16ToF32(xc[r * H + c]);
                    sum_sq += xf * xf;
                }
                const inv_rms = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(H)) + @as(f64, eps));
                for (0..H) |c| {
                    const ref_v: f64 = @as(f64, qs.bf16ToF32(xc[r * H + c])) * inv_rms * @as(f64, qs.bf16ToF32(wc[c]));
                    want[r * H + c] = qs.f32ToBf16(@floatCast(ref_v));
                    fl[r * H + c] = test_operands.rmsNormFloor(H, ref_v);
                }
            }
            const rel: f32 = if (ord == .mlx) test_operands.BF16_2ULP_REL else test_operands.BF16_1ULP_REL;
            try out_contig.expectBf16Floors(want, fl, rel);
        }

        // F32 cases
        {
            const x_strided = try case.input("x_f32_strided", .float32, &.{ d.M, d.H }, .{ .layout = .default_inner_unit });
            const w_bak = try case.input("w_f32_bak", .float32, &.{d.H2}, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .weight, route) });
            var w_strided = w_bak.tensor;
            w_strided.shape[0] = d.H;
            w_strided.strides[0] = 2;

            const x_contig = try case.input("x_f32_contig", .float32, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .x, route) });
            const w_contig = try case.input("w_f32_contig", .float32, &.{d.H}, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .weight, route) });
            const out_contig = try case.output("out_f32_contig", .float32, &.{ d.M, d.H }, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, route) });

            var cb = try ctx.beginCommandBuffer(true);
            defer cb.release();
            var enc = try cb.beginCompute();
            try std.testing.expectError(qs.Error.InvalidShape, qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_strided.tensor, w_contig.tensor, out_contig.tensor, eps, ord));
            try std.testing.expectError(qs.Error.InvalidShape, qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_contig.tensor, w_strided, out_contig.tensor, eps, ord));
            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_contig.tensor, w_contig.tensor, out_contig.tensor, eps, ord);
            enc.end();
            _ = try cb.commitAndWait();

            const xc = try x_contig.logical(f32);
            const wc = try w_contig.logical(f32);
            const want = try std.testing.allocator.alloc(f32, M * H);
            defer std.testing.allocator.free(want);
            const fl = try std.testing.allocator.alloc(f32, M * H);
            defer std.testing.allocator.free(fl);
            for (0..M) |r| {
                var sum_sq: f64 = 0.0;
                for (0..H) |c| sum_sq += @as(f64, xc[r * H + c]) * @as(f64, xc[r * H + c]);
                const inv_rms = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(H)) + @as(f64, eps));
                for (0..H) |c| {
                    const ref_v: f64 = @as(f64, xc[r * H + c]) * inv_rms * @as(f64, wc[c]);
                    want[r * H + c] = @floatCast(ref_v);
                    fl[r * H + c] = test_operands.rmsNormFloor(H, ref_v);
                }
            }
            try out_contig.expectF32Floors(want, fl, 0.0);
        }
        try case.finish();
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
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4740 });
    defer case.deinit();

    const d = try case.dims(.{ .O = 2, .R = 307, .I = 3 }); // R > 256 -> multi-pass + all 8 simdgroups
    const O: usize = @intCast(d.O);
    const R: usize = @intCast(d.R);
    const I: usize = @intCast(d.I);
    const n_lanes = O * I;

    // 1. qs_reduce_axis_u32: >2^31 values (kills signed max/min), wrapping sum, extreme at k=R-1 and k=257.
    {
        const host = try std.testing.allocator.alloc(u32, O * R * I);
        defer std.testing.allocator.free(host);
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
        host[(0 * R + (R - 1)) * I + 0] = 0xFFFF_FFFE;
        host[(0 * R + 290) * I + 0] = 0x0000_0005;
        host[(0 * R + 240) * I + 1] = 0xFFFF_FFFC;
        host[(0 * R + 229) * I + 2] = 0x0000_0001;
        host[(1 * R + 248) * I + 0] = 0x0000_0003;
        host[(1 * R + 231) * I + 1] = 0xFFFF_FFF0;
        host[(1 * R + (R - 1)) * I + 2] = 0x0000_0002;
        host[(1 * R + 250) * I + 2] = 0xFFFF_FFE0;

        const arr = try case.mlxInput("u32_in", .uint32, &.{ d.O, d.R, d.I }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = host },
        });

        for ([_]u32{ 0, 2, 3 }) |rop| {
            const keepdims = (rop == 2);
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            const rc = switch (rop) {
                0 => m.mlx_sum_axis(&out, arr.mlx_arr.?, 1, keepdims, s),
                2 => m.mlx_max_axis(&out, arr.mlx_arr.?, 1, keepdims, s),
                3 => m.mlx_min_axis(&out, arr.mlx_arr.?, 1, keepdims, s),
                else => unreachable,
            };
            try std.testing.expectEqual(@as(c_int, 0), rc);
            try elemSlice3ExpectShape(out, if (keepdims) &.{ @intCast(O), 1, @intCast(I) } else &.{ @intCast(O), @intCast(I) });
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
        const host = try std.testing.allocator.alloc(i64, O * R * I);
        defer std.testing.allocator.free(host);
        for (0..O) |o| for (0..R) |r| for (0..I) |inn| {
            const lane = o * I + inn;
            const step: i64 = @as(i64, @intCast(r)) * 0x1_0001_0003 + @as(i64, @intCast(lane * 97 + 11));
            host[(o * R + r) * I + inn] = switch (lane) {
                0 => -0x500_0000_0000 + step,
                1 => 0x400_0000_0000 - step,
                2 => if ((r & 1) == 0) step else -step,
                3 => -0x200_0000_0000 - @as(i64, @intCast((r * 53 + 7) % 1009)) * 0x1_0000_0001,
                4 => 0x100_0000_0000 + @as(i64, @intCast((r * 61 + 3) % 797)) * 0x2_0000_0005,
                else => @as(i64, @intCast(r)) * -0x3_0000_0007 + 0x150_0000_0000,
            };
        };
        host[(0 * R + (R - 1)) * I + 0] = -0x001_0000_0001;
        host[(0 * R + 257) * I + 0] = -0x900_0000_0009;
        host[(0 * R + 240) * I + 1] = 0x900_0000_000B;
        host[(0 * R + 229) * I + 2] = -0x850_0000_0005;
        host[(1 * R + 248) * I + 0] = -0x880_0000_0007;
        host[(1 * R + 231) * I + 1] = 0x890_0000_0003;
        host[(1 * R + (R - 1)) * I + 2] = 0x900_0000_0007;
        host[(1 * R + 250) * I + 2] = -0x810_0000_0003;

        const arr = try case.mlxInput("i64_in", .int64, &.{ d.O, d.R, d.I }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i64 = host },
        });

        for ([_]u32{ 0, 2, 3 }) |rop| {
            const keepdims = (rop == 3);
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            const rc = switch (rop) {
                0 => m.mlx_sum_axis(&out, arr.mlx_arr.?, 1, keepdims, s),
                2 => m.mlx_max_axis(&out, arr.mlx_arr.?, 1, keepdims, s),
                3 => m.mlx_min_axis(&out, arr.mlx_arr.?, 1, keepdims, s),
                else => unreachable,
            };
            try std.testing.expectEqual(@as(c_int, 0), rc);
            try elemSlice3ExpectShape(out, if (keepdims) &.{ @intCast(O), 1, @intCast(I) } else &.{ @intCast(O), @intCast(I) });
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
        const host = try std.testing.allocator.alloc(u64, O * R * I);
        defer std.testing.allocator.free(host);
        for (0..O) |o| for (0..R) |r| for (0..I) |inn| {
            const lane = o * I + inn;
            const hi: u64 = (if ((lane & 1) == 0) @as(u64, 0x8000_0100) else @as(u64, 0x1000_0200)) +% @as(u64, @intCast(r * 19 + lane * 7));
            const lo: u64 = 0x2000_0000 +% @as(u64, @intCast(r * 131 + lane * 43));
            host[(o * R + r) * I + inn] = (hi << 32) | (lo & 0xFFFF_FFFF);
        };
        host[(0 * R + (R - 1)) * I + 0] = 0xFFFF_FFFF_FFFF_FFFA;
        host[(0 * R + 257) * I + 0] = 0x0000_0000_0000_0009;
        host[(0 * R + 240) * I + 1] = 0xFFFF_FFFF_FFFF_FFF0;
        host[(0 * R + 229) * I + 2] = 0x0000_0000_0000_0001;
        host[(1 * R + 248) * I + 0] = 0x0000_0000_0000_0004;
        host[(1 * R + (R - 1)) * I + 1] = 0x0000_0000_0000_0003;
        host[(1 * R + 231) * I + 1] = 0xFFFF_FFFE_ABCD_EF01;
        host[(1 * R + 250) * I + 2] = 0xFFFF_FFFE_1234_5678;

        const arr = try case.mlxInput("u64_in", .uint64, &.{ d.O, d.R, d.I }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u64 = host },
        });

        for ([_]u32{ 0, 2, 3 }) |rop| {
            const keepdims = (rop == 0);
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            const rc = switch (rop) {
                0 => m.mlx_sum_axis(&out, arr.mlx_arr.?, 1, keepdims, s),
                2 => m.mlx_max_axis(&out, arr.mlx_arr.?, 1, keepdims, s),
                3 => m.mlx_min_axis(&out, arr.mlx_arr.?, 1, keepdims, s),
                else => unreachable,
            };
            try std.testing.expectEqual(@as(c_int, 0), rc);
            try elemSlice3ExpectShape(out, if (keepdims) &.{ @intCast(O), 1, @intCast(I) } else &.{ @intCast(O), @intCast(I) });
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
    try case.finish();
}

test "gpu: #667 qs_elem_slice3 argmax_axis (bf16, i32) multi-pass + tie-break + negative exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4750 });
    defer case.deinit();

    const d = try case.dims(.{ .O = 2, .R = 307, .I = 3, .Rs = 7 });
    const O: usize = @intCast(d.O);
    const R: usize = @intCast(d.R);
    const I: usize = @intCast(d.I);
    const expected_idx = [6]u32{ 306, 257, 17, 200, 0, 255 };

    // 1. qs_argmax_axis_bf16
    {
        const host = try std.testing.allocator.alloc(u16, O * R * I);
        defer std.testing.allocator.free(host);
        for (0..O) |o| for (0..R) |r| for (0..I) |inn| {
            const lane = o * I + inn;
            const v: f32 = if (lane == 1)
                -20.0 - @as(f32, @floatFromInt((r * 11 + 3) % 37)) * 0.25
            else
                -4.0 + @as(f32, @floatFromInt((r * 13 + lane * 5) % 29)) * 0.25;
            host[(o * R + r) * I + inn] = qs.f32ToBf16(v);
        };
        host[(0 * R + 306) * I + 0] = qs.f32ToBf16(9.5);
        host[(0 * R + 257) * I + 1] = qs.f32ToBf16(-1.25);
        host[(0 * R + 17) * I + 2] = qs.f32ToBf16(12.25);
        host[(0 * R + 273) * I + 2] = qs.f32ToBf16(12.25);
        host[(1 * R + 200) * I + 0] = qs.f32ToBf16(14.5);
        host[(1 * R + 256) * I + 0] = qs.f32ToBf16(14.5);
        host[(1 * R + 0) * I + 1] = qs.f32ToBf16(11.0);
        host[(1 * R + 255) * I + 2] = qs.f32ToBf16(10.75);

        const arr = try case.mlxInput("am_bf", .bfloat16, &.{ d.O, d.R, d.I }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = host },
        });

        for ([_]bool{ false, true }) |keepdims| {
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_argmax_axis(&out, arr.mlx_arr.?, 1, keepdims, s));
            try elemSlice3ExpectShape(out, if (keepdims) &.{ @intCast(O), 1, @intCast(I) } else &.{ @intCast(O), @intCast(I) });
            const got = try elemSlice3EvalAndRead(u32, out, O * I);
            try std.testing.expectEqualSlices(u32, &expected_idx, got);
        }

        // Short-axis (R=7 < 256) check exercises idle-thread sentinel (0xFFFFFFFFu) handling.
        const short_bf = [_]u16{
            qs.f32ToBf16(-8.0), qs.f32ToBf16(-3.5), qs.f32ToBf16(-2.0), qs.f32ToBf16(-5.0), qs.f32ToBf16(-2.0), qs.f32ToBf16(-9.0), qs.f32ToBf16(-4.0),
            qs.f32ToBf16(1.0),  qs.f32ToBf16(4.5),  qs.f32ToBf16(3.0),  qs.f32ToBf16(2.5),  qs.f32ToBf16(0.5),  qs.f32ToBf16(4.0),  qs.f32ToBf16(7.5),
        };
        const short_arr = try case.mlxInput("am_bf_s", .bfloat16, &.{ d.O, d.Rs }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &short_bf },
        });
        var short_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(short_out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argmax_axis(&short_out, short_arr.mlx_arr.?, 1, false, s));
        try elemSlice3ExpectShape(short_out, &.{@intCast(O)});
        try std.testing.expectEqualSlices(u32, &.{ 2, 6 }, try elemSlice3EvalAndRead(u32, short_out, O));
    }

    // 2. qs_argmax_axis_i32
    {
        const host = try std.testing.allocator.alloc(i32, O * R * I);
        defer std.testing.allocator.free(host);
        for (0..O) |o| for (0..R) |r| for (0..I) |inn| {
            const lane = o * I + inn;
            host[(o * R + r) * I + inn] = if (lane == 1)
                -500_000 - @as(i32, @intCast((r * 19 + 7) % 1000))
            else
                -1000 + @as(i32, @intCast((r * 23 + lane * 11) % 700));
        };
        host[(0 * R + 306) * I + 0] = 50_000;
        host[(0 * R + 0) * I + 1] = std.math.minInt(i32);
        host[(0 * R + 257) * I + 1] = -42;
        host[(0 * R + 17) * I + 2] = 77_777;
        host[(0 * R + 273) * I + 2] = 77_777;
        host[(1 * R + 200) * I + 0] = 88_888;
        host[(1 * R + 256) * I + 0] = 88_888;
        host[(1 * R + 0) * I + 1] = 66_666;
        host[(1 * R + 255) * I + 2] = 55_555;

        const arr = try case.mlxInput("am_i32", .int32, &.{ d.O, d.R, d.I }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i32 = host },
        });

        for ([_]bool{ false, true }) |keepdims| {
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_argmax_axis(&out, arr.mlx_arr.?, 1, keepdims, s));
            try elemSlice3ExpectShape(out, if (keepdims) &.{ @intCast(O), 1, @intCast(I) } else &.{ @intCast(O), @intCast(I) });
            const got = try elemSlice3EvalAndRead(u32, out, O * I);
            try std.testing.expectEqualSlices(u32, &expected_idx, got);
        }

        const short_i32 = [_]i32{
            -900, -300, -100, -400, -100, -800, -500,
            10,   45,   30,   25,   5,    40,   75,
        };
        const short_arr = try case.mlxInput("am_i32_s", .int32, &.{ d.O, d.Rs }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i32 = &short_i32 },
        });
        var short_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(short_out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argmax_axis(&short_out, short_arr.mlx_arr.?, 1, false, s));
        try elemSlice3ExpectShape(short_out, &.{@intCast(O)});
        try std.testing.expectEqualSlices(u32, &.{ 2, 6 }, try elemSlice3EvalAndRead(u32, short_out, O));
    }
    try case.finish();
}

test "gpu: #667 qs_elem_slice3 cum_axis (bf16, i32) multi-block cumsum + cummax exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4760 });
    defer case.deinit();

    const d = try case.dims(.{ .O = 2, .R = 525, .I = 3 }); // > 512 (3 blocks: 0, 256, 512)
    const O: usize = @intCast(d.O);
    const R: usize = @intCast(d.R);
    const I: usize = @intCast(d.I);
    const total = O * R * I;

    // 1. qs_cum_axis_bf16 (cumsum + cummax across all 4 reverse/inclusive combinations).
    {
        const host_sum = try std.testing.allocator.alloc(u16, total);
        defer std.testing.allocator.free(host_sum);
        const host_max = try std.testing.allocator.alloc(u16, total);
        defer std.testing.allocator.free(host_max);
        const deltas = [_]f32{ 1.5, 0.25, 1.25, -0.5, 2.0, 0.75, 1.0 };
        for (0..O) |o| for (0..R) |r| for (0..I) |inn| {
            const lane = o * I + inn;
            const dl = deltas[(r * 3 + lane) % deltas.len];
            host_sum[(o * R + r) * I + inn] = qs.f32ToBf16(dl);
            const mv: f32 = if (lane == 1)
                -30.0 + @as(f32, @floatFromInt((r * 17 + 5) % 41)) * 0.5
            else
                -10.0 + @as(f32, @floatFromInt((r * 23 + lane * 13) % 53)) * 0.5;
            host_max[(o * R + r) * I + inn] = qs.f32ToBf16(mv);
        };
        host_max[(0 * R + 0) * I + 0] = qs.f32ToBf16(20.5);
        host_max[(0 * R + (R - 1)) * I + 0] = qs.f32ToBf16(24.0);
        host_max[(1 * R + 270) * I + 2] = qs.f32ToBf16(31.25);

        const arr_sum = try case.mlxInput("cum_bf_sum", .bfloat16, &.{ d.O, d.R, d.I }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = host_sum },
        });
        const arr_max = try case.mlxInput("cum_bf_max", .bfloat16, &.{ d.O, d.R, d.I }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = host_max },
        });

        for ([_]bool{ false, true }) |rev| for ([_]bool{ true, false }) |incl| {
            {
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_cumsum_axis(&out, arr_sum.mlx_arr.?, 1, rev, incl, m.mlx_optional_dtype.none(), s));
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
            {
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_cummax_axis(&out, arr_max.mlx_arr.?, 1, rev, incl, s));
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
        const host = try std.testing.allocator.alloc(i32, total);
        defer std.testing.allocator.free(host);
        for (0..O) |o| for (0..R) |r| for (0..I) |inn| {
            const lane = o * I + inn;
            host[(o * R + r) * I + inn] = if (lane == 1)
                -9000 + @as(i32, @intCast((r * 31 + 11) % 500))
            else
                -25 + @as(i32, @intCast((r * 19 + lane * 7) % 61));
        };
        host[(0 * R + 0) * I + 0] = 500;
        host[(0 * R + (R - 1)) * I + 0] = 900;
        host[(1 * R + 275) * I + 2] = 1200;

        const arr = try case.mlxInput("cum_i32", .int32, &.{ d.O, d.R, d.I }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i32 = host },
        });

        for ([_]bool{ false, true }) |rev| for ([_]bool{ true, false }) |incl| {
            {
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_cumsum_axis(&out, arr.mlx_arr.?, 1, rev, incl, m.mlx_optional_dtype.none(), s));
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
            {
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_cummax_axis(&out, arr.mlx_arr.?, 1, rev, incl, s));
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
    try case.finish();
}

test "gpu: ops.rmsNorm H>2048 vectorized loop and scalar H%8!=0 parity (#856 PD5)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_0248 });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;
    const eps: f32 = 1e-6;

    // Cover both the H > 2048 vectorized uint4 loop (`qs_ops_norm_reduce.qk.hpp:94-119`, P248)
    // and the scalar fallback (`H % 8 != 0`), weighted and unweighted.
    const d = try case.dims(.{ .M = 3, .H_big = 2560, .H_odd = 2563 });
    inline for (.{
        .{ .tag = "big", .H = d.H_big },
        .{ .tag = "odd", .H = d.H_odd },
    }) |sh| {
        const M: usize = @intCast(d.M);
        const H: usize = @intCast(sh.H);
        const x = try case.input("x_" ++ sh.tag, .bfloat16, &.{ d.M, sh.H }, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .x, .metal_fast) });
        const w = try case.input("w_" ++ sh.tag, .bfloat16, &.{sh.H}, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .weight, .metal_fast) });
        const y_w = try case.output("yw_" ++ sh.tag, .bfloat16, &.{ d.M, sh.H }, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_fast) });
        const y_u = try case.output("yu_" ++ sh.tag, .bfloat16, &.{ d.M, sh.H }, .{ .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_fast) });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, y_w.tensor, eps, .fast_lossless);
        try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x.tensor, null, y_u.tensor, eps, .fast_lossless);
        enc.end();
        _ = try cb.commitAndWait();

        const xs = try x.logical(u16);
        const ws = try w.logical(u16);
        const want_w = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(want_w);
        const want_u = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(want_u);
        const fl_w = try std.testing.allocator.alloc(f32, M * H);
        defer std.testing.allocator.free(fl_w);
        const fl_u = try std.testing.allocator.alloc(f32, M * H);
        defer std.testing.allocator.free(fl_u);
        for (0..M) |m| {
            var sum_sq: f64 = 0.0;
            for (0..H) |h| {
                const fv: f64 = qs.bf16ToF32(xs[m * H + h]);
                sum_sq += fv * fv;
            }
            const inv: f64 = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(H)) + @as(f64, eps));
            for (0..H) |h| {
                const idx = m * H + h;
                const x_f: f64 = qs.bf16ToF32(xs[idx]);
                const ref_u: f64 = x_f * inv;
                const ref_w: f64 = ref_u * @as(f64, qs.bf16ToF32(ws[h]));
                want_w[idx] = qs.f32ToBf16(@floatCast(ref_w));
                want_u[idx] = qs.f32ToBf16(@floatCast(ref_u));
                fl_w[idx] = test_operands.rmsNormFloor(H, ref_w);
                fl_u[idx] = test_operands.rmsNormFloor(H, ref_u);
            }
        }
        try y_w.expectBf16Floors(want_w, fl_w, test_operands.BF16_1ULP_REL);
        try y_u.expectBf16Floors(want_u, fl_u, test_operands.BF16_1ULP_REL);
    }
    try case.finish();
}

test "gpu: #318 rmsNorm contract, float16, large H, empty input & weight=None" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    const LS = test_operands.LayoutSpec;
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const empty_opt = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty_opt);

    // 1. Item 2: weight must be 1-D with exact length H in both ops.rmsNorm and mlx_fast_rms_norm.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x3180_0001 });
        defer case.deinit();
        const d = try case.dims(.{ .M = 3, .H = 64, .R2 = 2, .C2 = 32, .H_big = 65 });
        const x = try case.input("x", .bfloat16, &.{ d.M, d.H }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .x, .metal_fast),
        });
        const w_2d = try case.input("w_2d", .bfloat16, &.{ d.R2, d.C2 }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .x, .metal_fast),
        });
        const w_big = try case.input("w_big", .bfloat16, &.{d.H_big}, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .weight, .metal_fast),
        });
        const out = try case.scratch("out", .bfloat16, &.{ d.M, d.H }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_fast),
        });
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x.tensor, w_2d.tensor, out.tensor, 1e-6, .fast_lossless),
        );
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x.tensor, w_big.tensor, out.tensor, 1e-6, .fast_lossless),
        );
        enc.end();
        _ = try cb.commitAndWait();

        const x_m = try case.mlxInput("x_m", .float16, &.{ d.M, d.H }, .{ .layout = .packed_no_contract });
        const w_m_2d = try case.mlxInput("w_m_2d", .float16, &.{ d.R2, d.C2 }, .{ .layout = .packed_no_contract });
        const w_m_big = try case.mlxInput("w_m_big", .float16, &.{d.H_big}, .{ .layout = .packed_no_contract });
        const w_m_short = try case.mlxInput("w_m_short", .float16, &.{d.C2}, .{ .layout = .packed_no_contract });
        const x_i32 = try case.mlxInput("x_i32", .int32, &.{ d.M, d.H }, .{ .layout = .packed_no_contract });

        var out_bad = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_bad);
        try std.testing.expect(m.mlx_fast_rms_norm(&out_bad, x_m.mlx_arr.?, w_m_2d.mlx_arr.?, 1e-6, s) != 0);
        try std.testing.expect(m.mlx_fast_rms_norm(&out_bad, x_m.mlx_arr.?, w_m_big.mlx_arr.?, 1e-6, s) != 0);
        try std.testing.expect(m.mlx_fast_rms_norm(&out_bad, x_m.mlx_arr.?, w_m_short.mlx_arr.?, 1e-6, s) != 0);
        try std.testing.expect(m.mlx_fast_rms_norm(&out_bad, x_i32.mlx_arr.?, empty_opt, 1e-6, s) != 0);

        // 0-D scalar x must also be refused.
        var scalar_x = m.mlx_array_new();
        defer _ = m.mlx_array_free(scalar_x);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&scalar_x, null, 0, .float32, s));
        try std.testing.expect(m.mlx_fast_rms_norm(&out_bad, scalar_x, empty_opt, 1e-6, s) != 0);
        try case.finish();
    }

    // 2. Items 4 & 5: exact FP16 MLX-order rounding boundary (`f16(w) * f16(x * inv_rms)` vs single-pass f32)
    //    on both H=70 (non-multiple-of-4 tail) and H=5120 (> 4096 looped path), weighted & weight=None.
    {
        const f16_boundary_mlx: u16 = @bitCast(@as(f16, 1.5) * @as(f16, @floatCast(@as(f32, 3.0) * @as(f32, 0.2))));
        const f16_boundary_single: u16 = @bitCast(@as(f16, @floatCast(@as(f32, 3.0) * @as(f32, 0.2) * @as(f32, 1.5))));
        try std.testing.expectEqual(@as(u16, 0x3b34), f16_boundary_mlx);
        try std.testing.expectEqual(@as(u16, 0x3b33), f16_boundary_single);

        const w_palette = [_]f32{ 1.5, 2.5, 0.75, -1.25, 1.5, -1.5, 0.5, 3.5 };
        for ([_]i32{ 70, 5120 }) |width| {
            var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x3180_0100 ^ @as(u64, @intCast(width)) });
            defer case.deinit();
            const d = try case.dims(.{ .M = 2, .H = width });
            const M: usize = @intCast(d.M);
            const H: usize = @intCast(d.H);
            var rng = test_operands.Rng.init(0x3180_0111 ^ @as(u64, @intCast(width)));

            const x_host = try std.testing.allocator.alloc(u16, M * H);
            defer std.testing.allocator.free(x_host);
            const w_host = try std.testing.allocator.alloc(u16, H);
            defer std.testing.allocator.free(w_host);
            const want_w = try std.testing.allocator.alloc(u16, M * H);
            defer std.testing.allocator.free(want_w);
            const want_u = try std.testing.allocator.alloc(u16, M * H);
            defer std.testing.allocator.free(want_u);

            for (0..H) |h| {
                const wf: f32 = if (h == 0) 1.5 else w_palette[(h + @as(usize, @intCast(rng.nextU64() & 7))) % w_palette.len];
                w_host[h] = @bitCast(@as(f16, @floatCast(wf)));
            }
            var hit_boundary: usize = 0;
            for (0..M) |row| {
                for (0..H) |h| {
                    const xf: f32 = if (row == 0 and h == 0) 3.0 else if ((rng.nextU64() & 1) == 0) 3.0 else -3.0;
                    x_host[row * H + h] = @bitCast(@as(f16, @floatCast(xf)));
                    const normed: f16 = @floatCast(xf * @as(f32, 0.2));
                    const w_f16: f16 = @bitCast(w_host[h]);
                    const wb: u16 = @bitCast(w_f16 * normed);
                    const ub: u16 = @bitCast(@as(f16, 1.0) * normed);
                    want_w[row * H + h] = wb;
                    want_u[row * H + h] = ub;
                    if (wb == f16_boundary_mlx) hit_boundary += 1;
                }
            }
            try std.testing.expect(hit_boundary >= 1);

            const x = try case.input("x", .float16, &.{ d.M, d.H }, .{
                .layout = LS.fromContract(qs.ops.rms_norm_contract, .x, .metal_mlx),
                .set = .{ .literal_u16 = x_host },
            });
            const w = try case.input("w", .float16, &.{d.H}, .{
                .layout = LS.fromContract(qs.ops.rms_norm_contract, .weight, .metal_mlx),
                .set = .{ .literal_u16 = w_host },
            });
            const out_w = try case.output("out_w", .float16, &.{ d.M, d.H }, .{
                .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_mlx),
            });
            const out_u = try case.output("out_u", .float16, &.{ d.M, d.H }, .{
                .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_mlx),
            });

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, out_w.tensor, 16.0, .mlx);
            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x.tensor, null, out_u.tensor, 16.0, .mlx);
            enc.end();
            _ = try cb.commitAndWait();

            try out_w.expectEqual(u16, want_w);
            try out_u.expectEqual(u16, want_u);

            // Same boundary through mlx_fast_rms_norm (weighted and weight=None).
            const x_m = try case.mlxInput("x_m", .float16, &.{ d.M, d.H }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = x_host },
            });
            const w_m = try case.mlxInput("w_m", .float16, &.{d.H}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = w_host },
            });
            var out_mw = m.mlx_array_new();
            defer _ = m.mlx_array_free(out_mw);
            var out_mu = m.mlx_array_new();
            defer _ = m.mlx_array_free(out_mu);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&out_mw, x_m.mlx_arr.?, w_m.mlx_arr.?, 16.0, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&out_mu, x_m.mlx_arr.?, empty_opt, 16.0, s));
            const p_mw = m.mlx_array_data_float16(out_mw).?;
            const p_mu = m.mlx_array_data_float16(out_mu).?;
            for (0..M * H) |idx| {
                try std.testing.expectEqual(want_w[idx], @as(u16, @bitCast(p_mw[idx])));
                try std.testing.expectEqual(want_u[idx], @as(u16, @bitCast(p_mu[idx])));
            }
            try case.finish();
        }
    }

    // 3. Items 4 & 5: seeded non-uniform FP16 parity (H=70 tail & H=5120 > 4096 looped)
    //    across both MathOrder.fast_lossless and MathOrder.mlx with analytical rmsNormFloor
    //    and 0-ULP repeat determinism.
    {
        const eps: f32 = 1e-6;
        for ([_]i32{ 70, 5120 }) |width| {
            var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x3180_0200 ^ @as(u64, @intCast(width)) });
            defer case.deinit();
            const d = try case.dims(.{ .M = 3, .H = width });
            const M: usize = @intCast(d.M);
            const H: usize = @intCast(d.H);

            const x = try case.input("x", .float16, &.{ d.M, d.H }, .{
                .layout = LS.fromContract(qs.ops.rms_norm_contract, .x, .metal_fast),
            });
            const w = try case.input("w", .float16, &.{d.H}, .{
                .layout = LS.fromContract(qs.ops.rms_norm_contract, .weight, .metal_fast),
            });
            const y1_fast = try case.output("y1_fast", .float16, &.{ d.M, d.H }, .{
                .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_fast),
            });
            const y2_fast = try case.output("y2_fast", .float16, &.{ d.M, d.H }, .{
                .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_fast),
            });
            const y1_mlx = try case.output("y1_mlx", .float16, &.{ d.M, d.H }, .{
                .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_mlx),
            });
            const y2_mlx = try case.output("y2_mlx", .float16, &.{ d.M, d.H }, .{
                .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_mlx),
            });

            const xs = try x.logical(u16);
            const ws = try w.logical(u16);
            const want = try std.testing.allocator.alloc(u16, M * H);
            defer std.testing.allocator.free(want);
            const fl = try std.testing.allocator.alloc(f32, M * H);
            defer std.testing.allocator.free(fl);
            for (0..M) |r| {
                var sum_sq: f64 = 0.0;
                for (0..H) |c| {
                    const fv: f64 = @as(f16, @bitCast(xs[r * H + c]));
                    sum_sq += fv * fv;
                }
                const inv: f64 = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(H)) + @as(f64, eps));
                for (0..H) |c| {
                    const idx = r * H + c;
                    const ref_v: f64 = @as(f64, @as(f16, @bitCast(xs[idx]))) * inv * @as(f64, @as(f16, @bitCast(ws[c])));
                    want[idx] = @bitCast(@as(f16, @floatCast(ref_v)));
                    fl[idx] = test_operands.rmsNormFloor(H, ref_v);
                }
            }

            const orders = [_]qs.types.MathOrder{ .fast_lossless, .mlx };
            const pairs = [_][2]*test_operands.Operand{ .{ y1_fast, y2_fast }, .{ y1_mlx, y2_mlx } };
            for (orders, pairs) |ord, pair| {
                for (pair) |dst| {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, dst.tensor, eps, ord);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try pair[0].expectSameAs(u16, pair[1]);
                const rel: f32 = if (ord == .mlx) test_operands.F16_2ULP_REL else test_operands.F16_1ULP_REL;
                try pair[0].expectF16Floors(want, fl, rel);
                try pair[1].expectF16Floors(want, fl, rel);
            }
            try case.finish();
        }
    }

    // 4. Item 6: empty inputs in mlx_fast_rms_norm return empty arrays with promoted dtype,
    //    and invalid weight shapes are still refused on empty x.
    {
        var x_0_64_f16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(x_0_64_f16);
        const sh_0_64 = [_]c_int{ 0, 64 };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&x_0_64_f16, &sh_0_64, 2, .float16, s));

        var x_0_64_bf16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(x_0_64_bf16);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&x_0_64_bf16, &sh_0_64, 2, .bfloat16, s));

        var w_64_f16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(w_64_f16);
        const sh_64 = [_]c_int{64};
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&w_64_f16, &sh_64, 1, .float16, s));

        var w_64_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(w_64_f32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&w_64_f32, &sh_64, 1, .float32, s));

        var w_32_f16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(w_32_f16);
        const sh_32 = [_]c_int{32};
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&w_32_f16, &sh_32, 1, .float16, s));

        // [0, 64] f16 + weight=None -> [0, 64] f16.
        var out_e1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_e1);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&out_e1, x_0_64_f16, empty_opt, 1e-6, s));
        try std.testing.expectEqual(@as(usize, 2), m.mlx_array_ndim(out_e1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_dim(out_e1, 0));
        try std.testing.expectEqual(@as(c_int, 64), m.mlx_array_dim(out_e1, 1));
        try std.testing.expectEqual(m.mlx_dtype.float16, m.mlx_array_dtype(out_e1));

        // [0, 64] bf16 + weight [64] f32 -> [0, 64] f32 (dtype promotion preserved on empty x).
        var out_e2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_e2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&out_e2, x_0_64_bf16, w_64_f32, 1e-6, s));
        try std.testing.expectEqual(@as(usize, 2), m.mlx_array_ndim(out_e2));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_dim(out_e2, 0));
        try std.testing.expectEqual(@as(c_int, 64), m.mlx_array_dim(out_e2, 1));
        try std.testing.expectEqual(m.mlx_dtype.float32, m.mlx_array_dtype(out_e2));

        // [0, 64] f16 + wrong weight [32] -> refused.
        var out_ebad = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_ebad);
        try std.testing.expect(m.mlx_fast_rms_norm(&out_ebad, x_0_64_f16, w_32_f16, 1e-6, s) != 0);

        // [2, 0] f16 + weight=None and weight=[0] -> [2, 0] f16.
        var x_2_0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(x_2_0);
        const sh_2_0 = [_]c_int{ 2, 0 };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&x_2_0, &sh_2_0, 2, .float16, s));

        var w_0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(w_0);
        const sh_0 = [_]c_int{0};
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&w_0, &sh_0, 1, .float16, s));

        var out_e3 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_e3);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&out_e3, x_2_0, empty_opt, 1e-6, s));
        try std.testing.expectEqual(@as(usize, 2), m.mlx_array_ndim(out_e3));
        try std.testing.expectEqual(@as(c_int, 2), m.mlx_array_dim(out_e3, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_dim(out_e3, 1));
        try std.testing.expectEqual(m.mlx_dtype.float16, m.mlx_array_dtype(out_e3));

        var out_e4 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_e4);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&out_e4, x_2_0, w_0, 1e-6, s));
        try std.testing.expectEqual(@as(c_int, 2), m.mlx_array_dim(out_e4, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_dim(out_e4, 1));
    }

    // 5. Item 6: weight=None across bf16, f16, f32:
    //    - Finite values stay bit-exact (`expectEqual`) in both `.fast_lossless` and `.mlx`.
    //    - Both BF16 kernels (`qs_rms_norm_bf16` in `.fast_lossless` and `qs_rms_norm_mlx_bf16`
    //      in `.mlx`, across both vec8 `H=16` and scalar `H=14` paths) store through Metal's
    //      `bfloat(float)` conversion (`0x7FC0` on native-BF16 Apple GPUs, `0x7FFF` on
    //      Paravirtual / pre-native-BF16 GPUs); per #922, BF16 NaN rows assert NaN-ness
    //      (`expectAllNan`) and never pin hardware NaN payload bits.
    //    - `qs_rms_norm_mlx_f16` (`0x7E00`) and `qs_rms_norm_mlx_f32` (`0x7FC0_0000`) pin exact NaN bits.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x3180_0300 });
        defer case.deinit();
        const d = try case.dims(.{ .M = 2, .H = 16, .H_odd = 14 });
        const H: usize = @intCast(d.H);
        const H_odd: usize = @intCast(d.H_odd);

        // 5a. `qs_rms_norm_bf16` (.fast_lossless): exact finite rows + `expectAllNan` on NaN rows
        //     across both vec8 (H=16) and scalar (H=14) paths.
        var bf_fast_fin_in: [32]u16 = undefined;
        var bf_fast_fin_want: [32]u16 = undefined;
        var bf_fast_nan_in: [32]u16 = undefined;
        var bf_odd_fin_in: [28]u16 = undefined;
        var bf_odd_fin_want: [28]u16 = undefined;
        var bf_odd_nan_in: [28]u16 = undefined;
        for (0..H) |h| {
            const sgn0: f32 = if ((h & 1) == 0) 3.0 else -3.0;
            const sgn1: f32 = if ((h & 1) == 0) -3.0 else 3.0;
            bf_fast_fin_in[h] = qs.f32ToBf16(sgn0);
            bf_fast_fin_want[h] = qs.f32ToBf16(sgn0 * 0.2);
            bf_fast_fin_in[H + h] = qs.f32ToBf16(sgn1);
            bf_fast_fin_want[H + h] = qs.f32ToBf16(sgn1 * 0.2);
            bf_fast_nan_in[h] = if (h == 0) 0x7FC1 else qs.f32ToBf16(sgn0);
            bf_fast_nan_in[H + h] = if (h == 0) 0xFFC1 else qs.f32ToBf16(sgn1);
        }
        for (0..H_odd) |h| {
            const sgn0: f32 = if ((h & 1) == 0) 3.0 else -3.0;
            const sgn1: f32 = if ((h & 1) == 0) -3.0 else 3.0;
            bf_odd_fin_in[h] = qs.f32ToBf16(sgn0);
            bf_odd_fin_want[h] = qs.f32ToBf16(sgn0 * 0.2);
            bf_odd_fin_in[H_odd + h] = qs.f32ToBf16(sgn1);
            bf_odd_fin_want[H_odd + h] = qs.f32ToBf16(sgn1 * 0.2);
            bf_odd_nan_in[h] = if (h == 0) 0x7FC1 else qs.f32ToBf16(sgn0);
            bf_odd_nan_in[H_odd + h] = if (h == 0) 0xFFC1 else qs.f32ToBf16(sgn1);
        }

        const x_bf_fast_fin = try case.input("x_bf_fast_fin", .bfloat16, &.{ d.M, d.H }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .x, .metal_fast),
            .set = .{ .literal_u16 = &bf_fast_fin_in },
        });
        const y_bf_fast_fin = try case.output("y_bf_fast_fin", .bfloat16, &.{ d.M, d.H }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_fast),
        });
        const x_bf_fast_nan = try case.input("x_bf_fast_nan", .bfloat16, &.{ d.M, d.H }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .x, .metal_fast),
            .set = .{ .literal_u16 = &bf_fast_nan_in },
        });
        const y_bf_fast_nan = try case.output("y_bf_fast_nan", .bfloat16, &.{ d.M, d.H }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_fast),
        });
        const x_bf_odd_fin = try case.input("x_bf_odd_fin", .bfloat16, &.{ d.M, d.H_odd }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .x, .metal_fast),
            .set = .{ .literal_u16 = &bf_odd_fin_in },
        });
        const y_bf_odd_fin = try case.output("y_bf_odd_fin", .bfloat16, &.{ d.M, d.H_odd }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_fast),
        });
        const x_bf_odd_nan = try case.input("x_bf_odd_nan", .bfloat16, &.{ d.M, d.H_odd }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .x, .metal_fast),
            .set = .{ .literal_u16 = &bf_odd_nan_in },
        });
        const y_bf_odd_nan = try case.output("y_bf_odd_nan", .bfloat16, &.{ d.M, d.H_odd }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_fast),
        });

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_bf_fast_fin.tensor, null, y_bf_fast_fin.tensor, 16.0, .fast_lossless);
            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_bf_fast_nan.tensor, null, y_bf_fast_nan.tensor, 16.0, .fast_lossless);
            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_bf_odd_fin.tensor, null, y_bf_odd_fin.tensor, 16.0, .fast_lossless);
            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_bf_odd_nan.tensor, null, y_bf_odd_nan.tensor, 16.0, .fast_lossless);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try y_bf_fast_fin.expectEqual(u16, &bf_fast_fin_want);
        try y_bf_fast_nan.expectAllNan();
        try y_bf_odd_fin.expectEqual(u16, &bf_odd_fin_want);
        try y_bf_odd_nan.expectAllNan();

        // 5b. Stock-MLX-parity path (.mlx): exact finite rows for bf16 (vec8 & scalar)/f16/f32;
        //     exact canonical NaN for f16 (0x7E00) and f32 (0x7FC0_0000); `expectAllNan` +
        //     repeat determinism for bf16 (vec8 & scalar).
        var f16_in: [32]u16 = undefined;
        var f16_want: [32]u16 = undefined;
        var f32_in: [32]f32 = undefined;
        var f32_want: [32]f32 = undefined;
        for (0..H) |h| {
            const sgn0: f32 = if ((h & 1) == 0) 3.0 else -3.0;
            // FP16 & FP32: row 0 finite, row 1 custom-payload NaN -> exact canonical qNaN.
            f16_in[h] = @bitCast(@as(f16, @floatCast(sgn0)));
            f16_want[h] = @bitCast(@as(f16, 1.0) * @as(f16, @floatCast(sgn0 * 0.2)));
            f32_in[h] = sgn0;
            f32_want[h] = 1.0 * (sgn0 * 0.2);
            f16_in[H + h] = if (h == 0) 0x7E01 else @bitCast(@as(f16, @floatCast(sgn0)));
            f16_want[H + h] = 0x7E00;
            f32_in[H + h] = if (h == 0) @bitCast(@as(u32, 0x7FC0_0001)) else sgn0;
            f32_want[H + h] = @bitCast(@as(u32, 0x7FC0_0000));
        }

        const x_bf_fin = try case.input("x_bf_fin", .bfloat16, &.{ d.M, d.H }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .x, .metal_mlx),
            .set = .{ .literal_u16 = &bf_fast_fin_in },
        });
        const y_bf_fin = try case.output("y_bf_fin", .bfloat16, &.{ d.M, d.H }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_mlx),
        });
        const x_bf_nan = try case.input("x_bf_nan", .bfloat16, &.{ d.M, d.H }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .x, .metal_mlx),
            .set = .{ .literal_u16 = &bf_fast_nan_in },
        });
        const y_bf_nan1 = try case.output("y_bf_nan1", .bfloat16, &.{ d.M, d.H }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_mlx),
        });
        const y_bf_nan2 = try case.output("y_bf_nan2", .bfloat16, &.{ d.M, d.H }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_mlx),
        });
        const x_bf_mlx_odd_fin = try case.input("x_bf_mlx_odd_fin", .bfloat16, &.{ d.M, d.H_odd }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .x, .metal_mlx),
            .set = .{ .literal_u16 = &bf_odd_fin_in },
        });
        const y_bf_mlx_odd_fin = try case.output("y_bf_mlx_odd_fin", .bfloat16, &.{ d.M, d.H_odd }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_mlx),
        });
        const x_bf_mlx_odd_nan = try case.input("x_bf_mlx_odd_nan", .bfloat16, &.{ d.M, d.H_odd }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .x, .metal_mlx),
            .set = .{ .literal_u16 = &bf_odd_nan_in },
        });
        const y_bf_mlx_odd_nan = try case.output("y_bf_mlx_odd_nan", .bfloat16, &.{ d.M, d.H_odd }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_mlx),
        });
        const x_f16 = try case.input("x_f16", .float16, &.{ d.M, d.H }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .x, .metal_mlx),
            .set = .{ .literal_u16 = &f16_in },
        });
        const y_f16 = try case.output("y_f16", .float16, &.{ d.M, d.H }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_mlx),
        });
        const x_f32 = try case.input("x_f32", .float32, &.{ d.M, d.H }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .x, .metal_mlx),
            .set = .{ .literal_f32 = &f32_in },
        });
        const y_f32 = try case.output("y_f32", .float32, &.{ d.M, d.H }, .{
            .layout = LS.fromContract(qs.ops.rms_norm_contract, .out, .metal_mlx),
        });

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_bf_fin.tensor, null, y_bf_fin.tensor, 16.0, .mlx);
            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_bf_nan.tensor, null, y_bf_nan1.tensor, 16.0, .mlx);
            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_bf_nan.tensor, null, y_bf_nan2.tensor, 16.0, .mlx);
            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_bf_mlx_odd_fin.tensor, null, y_bf_mlx_odd_fin.tensor, 16.0, .mlx);
            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_bf_mlx_odd_nan.tensor, null, y_bf_mlx_odd_nan.tensor, 16.0, .mlx);
            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_f16.tensor, null, y_f16.tensor, 16.0, .mlx);
            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x_f32.tensor, null, y_f32.tensor, 16.0, .mlx);
            enc.end();
            _ = try cb.commitAndWait();
        }

        try y_bf_fin.expectEqual(u16, &bf_fast_fin_want);
        try y_bf_nan1.expectSameAs(u16, y_bf_nan2);
        try y_bf_nan1.expectAllNan();
        try y_bf_nan2.expectAllNan();
        try y_bf_mlx_odd_fin.expectEqual(u16, &bf_odd_fin_want);
        try y_bf_mlx_odd_nan.expectAllNan();
        try y_f16.expectEqual(u16, &f16_want);
        try y_f32.expectEqual(f32, &f32_want);
        try case.finish();
    }
}

fn orderIsNanF32(bits: u32) bool {
    return (bits & 0x7FFF_FFFF) > 0x7F80_0000;
}

fn orderFmaxGe(a_bits: u32, b_bits: u32) u32 {
    if (orderIsNanF32(a_bits) or orderIsNanF32(b_bits)) return 0x7FC0_0000;
    const a: f32 = @bitCast(a_bits);
    const b: f32 = @bitCast(b_bits);
    return if (a >= b) a_bits else b_bits;
}

fn orderFminLe(a_bits: u32, b_bits: u32) u32 {
    if (orderIsNanF32(a_bits) or orderIsNanF32(b_bits)) return 0x7FC0_0000;
    const a: f32 = @bitCast(a_bits);
    const b: f32 = @bitCast(b_bits);
    return if (a <= b) a_bits else b_bits;
}

fn orderFmaxGt(a_bits: u32, b_bits: u32) u32 {
    if (orderIsNanF32(a_bits)) return a_bits;
    if (orderIsNanF32(b_bits)) return b_bits;
    const a: f32 = @bitCast(a_bits);
    const b: f32 = @bitCast(b_bits);
    return if (a > b) a_bits else b_bits;
}

fn orderFminLt(a_bits: u32, b_bits: u32) u32 {
    if (orderIsNanF32(a_bits)) return a_bits;
    if (orderIsNanF32(b_bits)) return b_bits;
    const a: f32 = @bitCast(a_bits);
    const b: f32 = @bitCast(b_bits);
    return if (a < b) a_bits else b_bits;
}

fn f32BitsToF16Bits(bits: u32) u16 {
    if (orderIsNanF32(bits)) {
        const sign: u16 = @intCast((bits >> 16) & 0x8000);
        const payload: u16 = @intCast((bits >> 13) & 0x03FF);
        return sign | 0x7E00 | payload;
    }
    const f: f32 = @bitCast(bits);
    const h: f16 = @floatCast(f);
    return @bitCast(h);
}

fn f32BitsToBf16Bits(bits: u32) u16 {
    if (orderIsNanF32(bits)) return 0x7FC0;
    return qs.f32ToBf16(@bitCast(bits));
}

fn evalAndReadU32(arr: qs.mlx.mlx_array, n: usize) ![]u32 {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    var dense = m.mlx_array_new();
    defer _ = m.mlx_array_free(dense);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&dense, arr, false, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(dense));
    const ptr = m.mlx_array_data_float32(dense) orelse return error.NullData;
    const out = try std.testing.allocator.alloc(u32, n);
    @memcpy(std.mem.sliceAsBytes(out), std.mem.sliceAsBytes(ptr[0..n]));
    return out;
}

fn evalAndReadU16(arr: qs.mlx.mlx_array, n: usize, is_bf16: bool) ![]u16 {
    const m = qs.mlx;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(arr));
    const raw: ?*const anyopaque = if (is_bf16) @ptrCast(m.mlx_array_data_bfloat16(arr)) else @ptrCast(m.mlx_array_data_float16(arr));
    const ptr: [*]const u16 = @ptrCast(@alignCast(raw orelse return error.NullData));
    const out = try std.testing.allocator.alloc(u16, n);
    @memcpy(out, ptr[0..n]);
    return out;
}

test "gpu: #1190 PR A float ordering exact (cummax, reduce max/min, binary max/min, clip on NaN, +-0, +-inf)" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x1190_0001 });
    defer case.deinit();

    const POS0: u32 = 0x0000_0000;
    const NEG0: u32 = 0x8000_0000;
    const POS1: u32 = 0x3F80_0000;
    const NEG1: u32 = 0xBF80_0000;
    const POS2: u32 = 0x4000_0000;
    const NEG2: u32 = 0xC000_0000;
    const PINF: u32 = 0x7F80_0000;
    const NINF: u32 = 0xFF80_0000;
    const QNAN: u32 = 0x7FC0_0000;
    const NNAN: u32 = 0xFFC0_0000;
    const PNAN: u32 = 0x7FC0_A000; // f16 0x7E05 payload NaN (exact in f32 and f16)

    // 1. Binary maximum / minimum across all 10x10 pairs (incl. -qNaN and payload qNaN) in f32, bf16, f16.
    const vals = [_]u32{ NINF, NEG2, NEG0, POS0, POS1, POS2, PINF, QNAN, NNAN, PNAN };
    const npairs = vals.len * vals.len;
    var pair_a_f32: [npairs]u32 = undefined;
    var pair_b_f32: [npairs]u32 = undefined;
    var pair_a_bf: [npairs]u16 = undefined;
    var pair_b_bf: [npairs]u16 = undefined;
    var pair_a_f16: [npairs]u16 = undefined;
    var pair_b_f16: [npairs]u16 = undefined;
    var want_max_f32: [npairs]u32 = undefined;
    var want_min_f32: [npairs]u32 = undefined;
    for (vals, 0..) |a, i| for (vals, 0..) |b, j| {
        const k = i * vals.len + j;
        pair_a_f32[k] = a;
        pair_b_f32[k] = b;
        pair_a_bf[k] = f32BitsToBf16Bits(a);
        pair_b_bf[k] = f32BitsToBf16Bits(b);
        pair_a_f16[k] = f32BitsToF16Bits(a);
        pair_b_f16[k] = f32BitsToF16Bits(b);
        want_max_f32[k] = orderFmaxGt(a, b);
        want_min_f32[k] = orderFminLt(a, b);
    };
    {
        const dims_i32 = [_]i32{@intCast(npairs)};
        const a_f32 = (try case.mlxInput("bin_a_f32", .float32, &dims_i32, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(&pair_a_f32)) } })).mlx_arr.?;
        const b_f32 = (try case.mlxInput("bin_b_f32", .float32, &dims_i32, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(&pair_b_f32)) } })).mlx_arr.?;
        var out_max = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_max);
        var out_min = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_min);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_maximum(&out_max, a_f32, b_f32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_minimum(&out_min, a_f32, b_f32, s));
        const got_max = try evalAndReadU32(out_max, npairs);
        defer std.testing.allocator.free(got_max);
        const got_min = try evalAndReadU32(out_min, npairs);
        defer std.testing.allocator.free(got_min);
        try std.testing.expectEqualSlices(u32, &want_max_f32, got_max);
        try std.testing.expectEqualSlices(u32, &want_min_f32, got_min);

        for ([_]bool{ true, false }) |is_bf16| {
            const dt: qs.DType = if (is_bf16) .bfloat16 else .float16;
            const a16 = (try case.mlxInput(if (is_bf16) "bin_a_bf" else "bin_a_f16", dt, &dims_i32, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = if (is_bf16) &pair_a_bf else &pair_a_f16 } })).mlx_arr.?;
            const b16 = (try case.mlxInput(if (is_bf16) "bin_b_bf" else "bin_b_f16", dt, &dims_i32, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = if (is_bf16) &pair_b_bf else &pair_b_f16 } })).mlx_arr.?;
            var om = m.mlx_array_new();
            defer _ = m.mlx_array_free(om);
            var on = m.mlx_array_new();
            defer _ = m.mlx_array_free(on);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_maximum(&om, a16, b16, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_minimum(&on, a16, b16, s));
            const gm = try evalAndReadU16(om, npairs, is_bf16);
            defer std.testing.allocator.free(gm);
            const gn = try evalAndReadU16(on, npairs, is_bf16);
            defer std.testing.allocator.free(gn);
            for (0..npairs) |k| {
                const wm = if (is_bf16) f32BitsToBf16Bits(want_max_f32[k]) else f32BitsToF16Bits(want_max_f32[k]);
                const wn = if (is_bf16) f32BitsToBf16Bits(want_min_f32[k]) else f32BitsToF16Bits(want_min_f32[k]);
                try std.testing.expectEqual(wm, gm[k]);
                try std.testing.expectEqual(wn, gn[k]);
            }
        }
    }

    // 2. clip(a, lo, hi) on NaN (-qNaN, +payload qNaN) in any operand, both +-0 orders, and +-inf (f32, bf16, f16).
    {
        const cx = [_]u32{ QNAN, NNAN, PNAN, POS0, POS0, POS0, NEG0, POS0, NEG0, POS0, NINF, PINF, NEG2, POS2, NEG0 };
        const clo = [_]u32{ NEG1, NEG1, NEG1, NNAN, PNAN, NEG1, POS0, NEG0, NEG1, NEG1, NEG1, NEG1, NEG1, NEG1, NEG0 };
        const chi = [_]u32{ POS1, POS1, POS1, POS1, POS1, NNAN, POS1, POS1, POS0, NEG0, POS1, POS1, POS1, POS1, POS0 };
        const nclip = cx.len;
        const dims_i32 = [_]i32{@intCast(nclip)};
        var want_clip: [nclip]u32 = undefined;
        for (0..nclip) |k| want_clip[k] = orderFminLt(orderFmaxGt(cx[k], clo[k]), chi[k]);

        const ax = (try case.mlxInput("clip_x_f32", .float32, &dims_i32, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(&cx)) } })).mlx_arr.?;
        const alo = (try case.mlxInput("clip_lo_f32", .float32, &dims_i32, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(&clo)) } })).mlx_arr.?;
        const ahi = (try case.mlxInput("clip_hi_f32", .float32, &dims_i32, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(&chi)) } })).mlx_arr.?;
        var oc = m.mlx_array_new();
        defer _ = m.mlx_array_free(oc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_clip(&oc, ax, alo, ahi, s));
        const got = try evalAndReadU32(oc, nclip);
        defer std.testing.allocator.free(got);
        try std.testing.expectEqualSlices(u32, &want_clip, got);

        for ([_]bool{ true, false }) |is_bf16| {
            const dt: qs.DType = if (is_bf16) .bfloat16 else .float16;
            var x16: [nclip]u16 = undefined;
            var lo16: [nclip]u16 = undefined;
            var hi16: [nclip]u16 = undefined;
            for (0..nclip) |k| {
                x16[k] = if (is_bf16) f32BitsToBf16Bits(cx[k]) else f32BitsToF16Bits(cx[k]);
                lo16[k] = if (is_bf16) f32BitsToBf16Bits(clo[k]) else f32BitsToF16Bits(clo[k]);
                hi16[k] = if (is_bf16) f32BitsToBf16Bits(chi[k]) else f32BitsToF16Bits(chi[k]);
            }
            const ax16 = (try case.mlxInput(if (is_bf16) "clip_x_bf" else "clip_x_f16", dt, &dims_i32, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &x16 } })).mlx_arr.?;
            const alo16 = (try case.mlxInput(if (is_bf16) "clip_lo_bf" else "clip_lo_f16", dt, &dims_i32, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &lo16 } })).mlx_arr.?;
            const ahi16 = (try case.mlxInput(if (is_bf16) "clip_hi_bf" else "clip_hi_f16", dt, &dims_i32, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &hi16 } })).mlx_arr.?;
            var oc16 = m.mlx_array_new();
            defer _ = m.mlx_array_free(oc16);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_clip(&oc16, ax16, alo16, ahi16, s));
            const got16 = try evalAndReadU16(oc16, nclip, is_bf16);
            defer std.testing.allocator.free(got16);
            for (0..nclip) |k| {
                const wc = if (is_bf16) f32BitsToBf16Bits(want_clip[k]) else f32BitsToF16Bits(want_clip[k]);
                try std.testing.expectEqual(wc, got16[k]);
            }
        }
    }

    // 3. Reduce max/min: small (R=17) and tree (R=64, R=300, R=2048 exercising 4-way unroll) in f32, bf16, f16.
    for ([_]usize{ 17, 64, 300, 2048 }) |R| {
        const rows: usize = 12;
        const data_f32 = try std.testing.allocator.alloc(u32, rows * R);
        defer std.testing.allocator.free(data_f32);
        for (0..rows) |r| {
            const fill: u32 = switch (r) {
                0, 1, 2, 3, 7, 10, 11 => NEG1,
                4, 8, 9 => POS1,
                5 => POS0,
                6 => PINF,
                else => POS0,
            };
            for (0..R) |c| data_f32[r * R + c] = fill;
        }
        // Row 0: NaN mid
        data_f32[0 * R + 0] = POS1;
        data_f32[0 * R + 5] = QNAN;
        data_f32[0 * R + R - 1] = POS2;
        // Row 1: -0 before +0 at indices 0, 1
        data_f32[1 * R + 0] = NEG0;
        data_f32[1 * R + 1] = POS0;
        // Row 2: +0 before -0 at indices 0, 1
        data_f32[2 * R + 0] = POS0;
        data_f32[2 * R + 1] = NEG0;
        // Row 3: [-1, -0, +0, -1, ...] -> kills descending-stride shuffle_down on max
        data_f32[3 * R + 1] = NEG0;
        data_f32[3 * R + 2] = POS0;
        // Row 4: [+1, -0, +0, +1, ...] -> kills descending-stride shuffle_down on min
        data_f32[4 * R + 1] = NEG0;
        data_f32[4 * R + 2] = POS0;
        // Row 5: infs
        data_f32[5 * R + 0] = NINF;
        data_f32[5 * R + R - 1] = PINF;
        // Row 6: infs + -qNaN at last element
        data_f32[6 * R + 0] = NINF;
        data_f32[6 * R + R - 1] = NNAN;
        // Row 7: cross-warp boundary (index 31 = -0, index 32 = +0 when R >= 64; else index 15/16)
        const bidx: usize = if (R >= 64) 31 else 15;
        data_f32[7 * R + bidx] = NEG0;
        data_f32[7 * R + bidx + 1] = POS0;
        // Rows 8..11: same-thread tid=0 +-0 tie in both orders (stride 256 for tree R>=300, 1 otherwise).
        const tstride: usize = if (R >= 300) 256 else 1;
        data_f32[8 * R + 0] = POS0;
        data_f32[8 * R + tstride] = NEG0;
        data_f32[9 * R + 0] = NEG0;
        data_f32[9 * R + tstride] = POS0;
        data_f32[10 * R + 0] = POS0;
        data_f32[10 * R + tstride] = NEG0;
        data_f32[11 * R + 0] = NEG0;
        data_f32[11 * R + tstride] = POS0;

        var want_rmax: [rows]u32 = undefined;
        var want_rmin: [rows]u32 = undefined;
        for (0..rows) |r| {
            var mx = data_f32[r * R + 0];
            var mn = data_f32[r * R + 0];
            for (1..R) |c| {
                mx = orderFmaxGe(mx, data_f32[r * R + c]);
                mn = orderFminLe(mn, data_f32[r * R + c]);
            }
            want_rmax[r] = mx;
            want_rmin[r] = mn;
        }

        const dims_i32 = [_]i32{ @intCast(rows), @intCast(R) };
        const ax_f32 = (try case.mlxInput("red_f32", .float32, &dims_i32, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(data_f32)) } })).mlx_arr.?;
        var omax = m.mlx_array_new();
        defer _ = m.mlx_array_free(omax);
        var omin = m.mlx_array_new();
        defer _ = m.mlx_array_free(omin);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_max_axis(&omax, ax_f32, 1, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_min_axis(&omin, ax_f32, 1, false, s));
        const gmax = try evalAndReadU32(omax, rows);
        defer std.testing.allocator.free(gmax);
        const gmin = try evalAndReadU32(omin, rows);
        defer std.testing.allocator.free(gmin);
        try std.testing.expectEqualSlices(u32, &want_rmax, gmax);
        try std.testing.expectEqualSlices(u32, &want_rmin, gmin);

        for ([_]bool{ true, false }) |is_bf16| {
            const dt: qs.DType = if (is_bf16) .bfloat16 else .float16;
            const d16 = try std.testing.allocator.alloc(u16, rows * R);
            defer std.testing.allocator.free(d16);
            for (0..rows * R) |i| d16[i] = if (is_bf16) f32BitsToBf16Bits(data_f32[i]) else f32BitsToF16Bits(data_f32[i]);
            const ax16 = (try case.mlxInput(if (is_bf16) "red_bf" else "red_f16", dt, &dims_i32, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = d16 } })).mlx_arr.?;
            var om16 = m.mlx_array_new();
            defer _ = m.mlx_array_free(om16);
            var on16 = m.mlx_array_new();
            defer _ = m.mlx_array_free(on16);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_max_axis(&om16, ax16, 1, false, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_min_axis(&on16, ax16, 1, false, s));
            const gm16 = try evalAndReadU16(om16, rows, is_bf16);
            defer std.testing.allocator.free(gm16);
            const gn16 = try evalAndReadU16(on16, rows, is_bf16);
            defer std.testing.allocator.free(gn16);
            for (0..rows) |r| {
                const wm = if (is_bf16) f32BitsToBf16Bits(want_rmax[r]) else f32BitsToF16Bits(want_rmax[r]);
                const wn = if (is_bf16) f32BitsToBf16Bits(want_rmin[r]) else f32BitsToF16Bits(want_rmin[r]);
                try std.testing.expectEqual(wm, gm16[r]);
                try std.testing.expectEqual(wn, gn16[r]);
            }
        }
    }

    // 3b. R=2048 4-way unroll-slot coverage: lone NaN, lone +inf, and lone -inf in each of v0/v1/v2/v3
    //     (cols 0+k, 256+k, 512+k, 768+k) for both max and min across f32, bf16, and f16.
    //     Kills deleting any individual `nan_chk = metal::fma(v{0..3}, 0.0f, nan_chk)` line.
    {
        const R: usize = 2048;
        const urows: usize = 12;
        const data_f32 = try std.testing.allocator.alloc(u32, urows * R);
        defer std.testing.allocator.free(data_f32);
        const slot_k: usize = 3;
        for (0..4) |slot| {
            const col = slot * 256 + slot_k;
            // Rows 0..3: lone NaN in v0/v1/v2/v3 amidst finite +1.0
            for (0..R) |c| data_f32[slot * R + c] = POS1;
            data_f32[slot * R + col] = QNAN;
            // Rows 4..7: lone +inf in v0/v1/v2/v3 amidst finite +1.0
            for (0..R) |c| data_f32[(4 + slot) * R + c] = POS1;
            data_f32[(4 + slot) * R + col] = PINF;
            // Rows 8..11: lone -inf in v0/v1/v2/v3 amidst finite -1.0
            for (0..R) |c| data_f32[(8 + slot) * R + c] = NEG1;
            data_f32[(8 + slot) * R + col] = NINF;
        }
        var want_umax: [urows]u32 = undefined;
        var want_umin: [urows]u32 = undefined;
        for (0..urows) |r| {
            var mx = data_f32[r * R + 0];
            var mn = data_f32[r * R + 0];
            for (1..R) |c| {
                mx = orderFmaxGe(mx, data_f32[r * R + c]);
                mn = orderFminLe(mn, data_f32[r * R + c]);
            }
            want_umax[r] = mx;
            want_umin[r] = mn;
        }
        const dims_i32 = [_]i32{ @intCast(urows), @intCast(R) };
        const ax_f32 = (try case.mlxInput("unroll_f32", .float32, &dims_i32, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(data_f32)) } })).mlx_arr.?;
        var omax = m.mlx_array_new();
        defer _ = m.mlx_array_free(omax);
        var omin = m.mlx_array_new();
        defer _ = m.mlx_array_free(omin);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_max_axis(&omax, ax_f32, 1, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_min_axis(&omin, ax_f32, 1, false, s));
        const gmax = try evalAndReadU32(omax, urows);
        defer std.testing.allocator.free(gmax);
        const gmin = try evalAndReadU32(omin, urows);
        defer std.testing.allocator.free(gmin);
        try std.testing.expectEqualSlices(u32, &want_umax, gmax);
        try std.testing.expectEqualSlices(u32, &want_umin, gmin);

        for ([_]bool{ true, false }) |is_bf16| {
            const dt: qs.DType = if (is_bf16) .bfloat16 else .float16;
            const d16 = try std.testing.allocator.alloc(u16, urows * R);
            defer std.testing.allocator.free(d16);
            for (0..urows * R) |i| d16[i] = if (is_bf16) f32BitsToBf16Bits(data_f32[i]) else f32BitsToF16Bits(data_f32[i]);
            const ax16 = (try case.mlxInput(if (is_bf16) "unroll_bf" else "unroll_f16", dt, &dims_i32, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = d16 } })).mlx_arr.?;
            var om16 = m.mlx_array_new();
            defer _ = m.mlx_array_free(om16);
            var on16 = m.mlx_array_new();
            defer _ = m.mlx_array_free(on16);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_max_axis(&om16, ax16, 1, false, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_min_axis(&on16, ax16, 1, false, s));
            const gm16 = try evalAndReadU16(om16, urows, is_bf16);
            defer std.testing.allocator.free(gm16);
            const gn16 = try evalAndReadU16(on16, urows, is_bf16);
            defer std.testing.allocator.free(gn16);
            for (0..urows) |r| {
                const wm = if (is_bf16) f32BitsToBf16Bits(want_umax[r]) else f32BitsToF16Bits(want_umax[r]);
                const wn = if (is_bf16) f32BitsToBf16Bits(want_umin[r]) else f32BitsToF16Bits(want_umin[r]);
                try std.testing.expectEqual(wm, gm16[r]);
                try std.testing.expectEqual(wn, gn16[r]);
            }
        }
    }

    // 4. CumMax: single-block (R=8) + multi-block (R=300 > 256) across all 4 (reverse, inclusive) modes in f32, bf16, f16.
    for ([_]usize{ 8, 300 }) |R| {
        const rows: usize = 4;
        const data_f32 = try std.testing.allocator.alloc(u32, rows * R);
        defer std.testing.allocator.free(data_f32);
        if (R == 8) {
            const r0 = [_]u32{ POS1, QNAN, POS2, NINF, NEG1, POS0, NEG0, PINF };
            const r1 = [_]u32{ POS0, NEG0, NEG0, NEG1, POS0, NEG0, POS0, NEG1 };
            const r2 = [_]u32{ NEG2, NEG0, POS0, POS1, POS1, NEG0, POS2, NEG2 };
            const r3 = [_]u32{ NINF, NEG0, POS0, PINF, NNAN, NEG1, POS2, POS0 };
            @memcpy(data_f32[0..8], &r0);
            @memcpy(data_f32[8..16], &r1);
            @memcpy(data_f32[16..24], &r2);
            @memcpy(data_f32[24..32], &r3);
        } else {
            // Row 0: [+0]*256 + [-0]*44 (tests block-carry tie-break: later -0 must beat carry +0!)
            for (0..R) |c| data_f32[0 * R + c] = if (c < 256) POS0 else NEG0;
            // Row 1: [-0]*256 + [+0]*44 (mirror)
            for (0..R) |c| data_f32[1 * R + c] = if (c < 256) NEG0 else POS0;
            // Row 2: [-1]*255 + [NaN] + [2]*44 (NaN at block boundary 255)
            for (0..R) |c| data_f32[2 * R + c] = if (c < 255) NEG1 else if (c == 255) QNAN else POS2;
            // Row 3: [-inf]*100 + [-0]*100 + [+0]*56 + [+inf]*44
            for (0..R) |c| data_f32[3 * R + c] = if (c < 100) NINF else if (c < 200) NEG0 else if (c < 256) POS0 else PINF;
        }

        const dims_i32 = [_]i32{ @intCast(rows), @intCast(R) };
        const ax_f32 = (try case.mlxInput("cum_f32", .float32, &dims_i32, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(data_f32)) } })).mlx_arr.?;
        const d_bf = try std.testing.allocator.alloc(u16, rows * R);
        defer std.testing.allocator.free(d_bf);
        const d_f16 = try std.testing.allocator.alloc(u16, rows * R);
        defer std.testing.allocator.free(d_f16);
        for (0..rows * R) |i| {
            d_bf[i] = f32BitsToBf16Bits(data_f32[i]);
            d_f16[i] = f32BitsToF16Bits(data_f32[i]);
        }
        const ax_bf = (try case.mlxInput("cum_bf", .bfloat16, &dims_i32, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = d_bf } })).mlx_arr.?;
        const ax_f16 = (try case.mlxInput("cum_f16", .float16, &dims_i32, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = d_f16 } })).mlx_arr.?;

        const want = try std.testing.allocator.alloc(u32, rows * R);
        defer std.testing.allocator.free(want);

        for ([_]bool{ false, true }) |rev| for ([_]bool{ true, false }) |incl| {
            for (0..rows) |r| {
                var acc: u32 = NINF;
                for (0..R) |step| {
                    const c = if (rev) (R - 1 - step) else step;
                    const x = data_f32[r * R + c];
                    if (incl) {
                        // Later element `x` wins on +-0 tie (matches Stock MLX CumMax::operator()(cur, prev)).
                        acc = orderFmaxGe(x, acc);
                        want[r * R + c] = acc;
                    } else {
                        want[r * R + c] = acc;
                        acc = orderFmaxGe(x, acc);
                    }
                }
            }

            var out_f32 = m.mlx_array_new();
            defer _ = m.mlx_array_free(out_f32);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_cummax_axis(&out_f32, ax_f32, 1, rev, incl, s));
            const got_f32 = try evalAndReadU32(out_f32, rows * R);
            defer std.testing.allocator.free(got_f32);
            try std.testing.expectEqualSlices(u32, want, got_f32);

            for ([_]bool{ true, false }) |is_bf16| {
                var out16 = m.mlx_array_new();
                defer _ = m.mlx_array_free(out16);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_cummax_axis(&out16, if (is_bf16) ax_bf else ax_f16, 1, rev, incl, s));
                const got16 = try evalAndReadU16(out16, rows * R, is_bf16);
                defer std.testing.allocator.free(got16);
                for (0..rows * R) |i| {
                    const w16 = if (is_bf16) f32BitsToBf16Bits(want[i]) else f32BitsToF16Bits(want[i]);
                    try std.testing.expectEqual(w16, got16[i]);
                }
            }
        };
    }

    // 5. BF16 NaN inputs (+qNaN 0x7FC0, -qNaN 0xFFC0, payload qNaN 0x7FC5) across vec8 binary
    //    maximum/minimum, reduce max/min, and cummax:
    //    - Fixed by Stock MLX 0.33.0's own source/AIR to exact 0x7FC0 on every GPU:
    //      * `maximum`/`minimum` on canonical `0x7FC0` input (`vv_Maximumbfloat16` selects the
    //        bfloat operand with zero `fptrunc`, so `0x7FC0` stays `0x7FC0` on all Apple GPUs);
    //      * `max_axis`/`min_axis` (`all_reduce_maxbfloat16`) and `cummax`
    //        (`contig_scan_inclusive_max_bfloat16_bfloat16`) emit literal `bfloat 0xR7FC0` on
    //        any NaN input (`0x7FC0`, `0xFFC0`, `0x7FC5`).
    //    - Fixed only by native-BF16 hardware (M5) in Stock MLX's `maximum`/`minimum`:
    //      * Non-canonical `0xFFC0`/`0x7FC5` inputs in `vv_Maximumbfloat16` select the bfloat
    //        operand in source; M5 hardware canonicalizes them to `0x7FC0`, while older GPUs
    //        may preserve the input payload. For those lanes we assert NaN-ness (and not the
    //        buggy Paravirtual `fptrunc` output `0x7FFF`).
    {
        const bf_v8_a = [_]u16{
            0x7FC0, 0xFFC0, 0x7FC5, 0x3F80, 0x3F80, 0x3F80, 0x8000, 0x0000,
            0x7FC0, 0xFFC0, 0x7FC5, 0xBF80, 0xBF80, 0xBF80, 0x0000, 0x8000,
            0x7FC0, 0xFFC0, 0x7FC5, 0x3F80, 0x3F80, 0x3F80, 0x8000, 0x0000,
            0x7FC0, 0xFFC0, 0x7FC5, 0xBF80, 0xBF80, 0xBF80, 0x0000, 0x8000,
        };
        const bf_v8_b = [_]u16{
            0x3F80, 0x3F80, 0x3F80, 0x7FC0, 0xFFC0, 0x7FC5, 0x0000, 0x8000,
            0xBF80, 0xBF80, 0xBF80, 0x7FC0, 0xFFC0, 0x7FC5, 0x8000, 0x0000,
            0x3F80, 0x3F80, 0x3F80, 0x7FC0, 0xFFC0, 0x7FC5, 0x0000, 0x8000,
            0xBF80, 0xBF80, 0xBF80, 0x7FC0, 0xFFC0, 0x7FC5, 0x8000, 0x0000,
        };
        const want_v8 = [_]u16{
            0x7FC0, 0x7FC0, 0x7FC0, 0x7FC0, 0x7FC0, 0x7FC0, 0x0000, 0x8000,
            0x7FC0, 0x7FC0, 0x7FC0, 0x7FC0, 0x7FC0, 0x7FC0, 0x8000, 0x0000,
            0x7FC0, 0x7FC0, 0x7FC0, 0x7FC0, 0x7FC0, 0x7FC0, 0x0000, 0x8000,
            0x7FC0, 0x7FC0, 0x7FC0, 0x7FC0, 0x7FC0, 0x7FC0, 0x8000, 0x0000,
        };
        const v8_dims = [_]i32{ 2, 16 };
        const a_v8 = (try case.mlxInput("bf_nan_v8_a", .bfloat16, &v8_dims, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &bf_v8_a } })).mlx_arr.?;
        const b_v8 = (try case.mlxInput("bf_nan_v8_b", .bfloat16, &v8_dims, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &bf_v8_b } })).mlx_arr.?;
        var om = m.mlx_array_new();
        defer _ = m.mlx_array_free(om);
        var on = m.mlx_array_new();
        defer _ = m.mlx_array_free(on);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_maximum(&om, a_v8, b_v8, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_minimum(&on, a_v8, b_v8, s));
        const gm = try evalAndReadU16(om, bf_v8_a.len, true);
        defer std.testing.allocator.free(gm);
        const gn = try evalAndReadU16(on, bf_v8_a.len, true);
        defer std.testing.allocator.free(gn);
        for (0..bf_v8_a.len) |i| {
            const non_canon_nan = (bf_v8_a[i] == 0xFFC0 or bf_v8_a[i] == 0x7FC5 or bf_v8_b[i] == 0xFFC0 or bf_v8_b[i] == 0x7FC5);
            if (non_canon_nan) {
                try std.testing.expect((gm[i] & 0x7FFF) > 0x7F80 and gm[i] != 0x7FFF);
                try std.testing.expect((gn[i] & 0x7FFF) > 0x7F80 and gn[i] != 0x7FFF);
            } else {
                try std.testing.expectEqual(want_v8[i], gm[i]);
                try std.testing.expectEqual(want_v8[i], gn[i]);
            }
        }

        // Reduce tree (R=64) + cummax on 0xFFC0 and 0x7FC5 -> exact 0x7FC0 (fixed by Stock MLX source).
        var r_tree: [2 * 64]u16 = @splat(0x3F80);
        r_tree[0 * 64 + 63] = 0xFFC0;
        r_tree[1 * 64 + 37] = 0x7FC5;
        const t_dims = [_]i32{ 2, 64 };
        const t_in = (try case.mlxInput("bf_nan_tree", .bfloat16, &t_dims, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &r_tree } })).mlx_arr.?;
        var t_max = m.mlx_array_new();
        defer _ = m.mlx_array_free(t_max);
        var t_min = m.mlx_array_new();
        defer _ = m.mlx_array_free(t_min);
        var t_cm = m.mlx_array_new();
        defer _ = m.mlx_array_free(t_cm);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_max_axis(&t_max, t_in, 1, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_min_axis(&t_min, t_in, 1, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_cummax_axis(&t_cm, t_in, 1, false, true, s));
        const gt_max = try evalAndReadU16(t_max, 2, true);
        defer std.testing.allocator.free(gt_max);
        const gt_min = try evalAndReadU16(t_min, 2, true);
        defer std.testing.allocator.free(gt_min);
        const gt_cm = try evalAndReadU16(t_cm, 2 * 64, true);
        defer std.testing.allocator.free(gt_cm);
        try std.testing.expectEqualSlices(u16, &.{ 0x7FC0, 0x7FC0 }, gt_max);
        try std.testing.expectEqualSlices(u16, &.{ 0x7FC0, 0x7FC0 }, gt_min);
        try std.testing.expectEqual(@as(u16, 0x7FC0), gt_cm[0 * 64 + 63]);
        try std.testing.expectEqual(@as(u16, 0x7FC0), gt_cm[1 * 64 + 37]);
        try std.testing.expectEqual(@as(u16, 0x7FC0), gt_cm[1 * 64 + 63]);
    }
    try case.finish();
}

fn mlx1209Sm64(x0: u64) u64 {
    var x = x0 +% 0x9E3779B97F4A7C15;
    x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
    x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

fn mlx1209NdF32(seed: u64, i: usize) f32 {
    const bits24: u32 = @truncate(mlx1209Sm64(seed +% @as(u64, @intCast(i))) >> 40);
    const t: f32 = @as(f32, @floatFromInt(bits24)) * @as(f32, @floatCast(std.math.ldexp(@as(f64, 1.0), -23))) - 1.0;
    return t / 1.3;
}

test "gpu: #1209 #1235 reduceAxis MathOrder.mlx (bf16 + f32, col/row/all, sum + mean) 0-ULP bit-exact vs Stock MLX 0.33.0" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();

    const LS = test_operands.LayoutSpec;
    const CaseSpec = struct {
        name: []const u8,
        shape: []const i32,
        out_shape: []const i32,
        axis: usize,
        seed: u64,
        route_bf16: qs.ops.ReduceAxisRoute,
        route_f32: qs.ops.ReduceAxisRoute,
        bf_sum: []const u16,
        bf_mean: []const u16,
        f_sum: []const u32,
        f_mean: []const u32,
    };

    const specs = [_]CaseSpec{
        // Column reductions (inner > 1): col_reduce_small (R < 32), col_reduce_looped (32 <= R <= 256),
        // col_reduce_2pass (R > 256 && out/32 < 1024), col_reduce_longcolumn (inner < 32 && R >= 1024).
        .{
            .name = "col_small_13",
            .shape = &.{ 2, 13, 5 },
            .out_shape = &.{ 2, 5 },
            .axis = 1,
            .seed = 0x9ED002,
            .route_bf16 = .mlx_small_bf16,
            .route_f32 = .mlx_small_f32,
            .bf_sum = &.{ 0xbfb0, 0xbf8b, 0x3f1e, 0x3fba, 0xbf88, 0x3ebe, 0xbfd0, 0x3ffd, 0xbf13, 0xc045 },
            .bf_mean = &.{ 0xbdd9, 0xbdac, 0x3d43, 0x3de6, 0xbda8, 0x3ceb, 0xbe00, 0x3e1c, 0xbd35, 0xbe73 },
            .f_sum = &.{ 0xbfaff298, 0xbf895c46, 0x3f1cf120, 0x3fb9676b, 0xbf876d3a, 0x3ebd8c38, 0xbfcf51ad, 0x3ffe511e, 0xbf13266c, 0xc0454503 },
            .f_mean = &.{ 0xbdd88d0a, 0xbda90f1b, 0x3d4128c5, 0x3de43084, 0xbda6add2, 0x3ce94a1e, 0xbdff2973, 0x3e1c80b0, 0xbd351b99, 0xbe72cb18 },
        },
        .{
            .name = "col_small_5",
            .shape = &.{ 2, 5, 5 },
            .out_shape = &.{ 2, 5 },
            .axis = 1,
            .seed = 0x9ED010,
            .route_bf16 = .mlx_small_bf16,
            .route_f32 = .mlx_small_f32,
            .bf_sum = &.{ 0xbf36, 0xbf45, 0xbb00, 0x3dbc, 0x3f0f, 0xbe85, 0xbf01, 0xbf51, 0x3d44, 0xbee8 },
            .bf_mean = &.{ 0xbe12, 0xbe1e, 0xb9cd, 0x3c97, 0x3de5, 0xbd55, 0xbdcf, 0xbe27, 0x3c1d, 0xbdba },
            .f_sum = &.{ 0xbf360ea4, 0xbf44cb43, 0xbb843c00, 0x3db228cc, 0x3f0f1362, 0xbe826ddb, 0xbf018bb7, 0xbf5175b7, 0x3d4b2614, 0xbee86001 },
            .f_mean = &.{ 0xbe11a550, 0xbe1d6f69, 0xba539333, 0x3c8e870a, 0x3de4ebd0, 0xbd50afc5, 0xbdcf45f2, 0xbe27915f, 0x3c2284dd, 0xbdb9e667 },
        },
        .{
            .name = "col_looped_32",
            .shape = &.{ 2, 32, 5 },
            .out_shape = &.{ 2, 5 },
            .axis = 1,
            .seed = 0x9ED012,
            .route_bf16 = .mlx_col_bf16,
            .route_f32 = .mlx_col_f32,
            .bf_sum = &.{ 0xc014, 0xbf3b, 0xbfef, 0xc0c1, 0x401b, 0x3ef2, 0xc012, 0x3fd6, 0x40be, 0x3fd9 },
            .bf_mean = &.{ 0xbd94, 0xbcbb, 0xbd6f, 0xbe41, 0x3d9b, 0x3c72, 0xbd92, 0x3d56, 0x3e3e, 0x3d59 },
            .f_sum = &.{ 0xc0140ba3, 0xbf3a3ae8, 0xbfee7926, 0xc0c08892, 0x401b09de, 0x3ef16dd8, 0xc0115610, 0x3fd6092a, 0x40bd9632, 0x3fd9f488 },
            .f_mean = &.{ 0xbd940ba3, 0xbcba3ae8, 0xbd6e7926, 0xbe408892, 0x3d9b09de, 0x3c716dd8, 0xbd915610, 0x3d56092a, 0x3e3d9632, 0x3d59f488 },
        },
        .{
            .name = "col_looped_137_5",
            .shape = &.{ 2, 137, 5 },
            .out_shape = &.{ 2, 5 },
            .axis = 1,
            .seed = 0x9ED01D,
            .route_bf16 = .mlx_col_bf16,
            .route_f32 = .mlx_col_f32,
            .bf_sum = &.{ 0xbfea, 0xc00d, 0x4009, 0x411d, 0xc05b, 0x40b4, 0xc106, 0xc026, 0x402d, 0xc09e },
            .bf_mean = &.{ 0xbc5a, 0xbc84, 0x3c80, 0x3d93, 0xbccc, 0x3d28, 0xbd7a, 0xbc9b, 0x3ca2, 0xbd14 },
            .f_sum = &.{ 0xbfe945ba, 0xc00d4a43, 0x40088f02, 0x411d78c0, 0xc05a5218, 0x40b35ecd, 0xc106587c, 0xc026a911, 0x402e801e, 0xc09dbc2b },
            .f_mean = &.{ 0xbc59f2aa, 0xbc84021d, 0x3c7f2cdc, 0x3d932078, 0xbccbfa7b, 0x3d27963d, 0xbd7b0a3f, 0xbc9bb640, 0x3ca30974, 0xbd135f75 },
        },
        .{
            .name = "col_2pass_300_5",
            .shape = &.{ 2, 300, 5 },
            .out_shape = &.{ 2, 5 },
            .axis = 1,
            .seed = 0x9ED014,
            .route_bf16 = .mlx_col_bf16,
            .route_f32 = .mlx_col_f32,
            .bf_sum = &.{ 0xc122, 0xc02a, 0x413c, 0xc0e0, 0x3fbc, 0x40f6, 0xc06f, 0x408e, 0x4094, 0x4123 },
            .bf_mean = &.{ 0xbd0a, 0xbc11, 0x3d20, 0xbcbf, 0x3ba0, 0x3cd1, 0xbc4c, 0x3c72, 0x3c7c, 0x3d0b },
            .f_sum = &.{ 0xc1228eec, 0xc029c12e, 0x413c39d2, 0xc0e10efd, 0x3fbb673a, 0x40f5f9ad, 0xc06ef11f, 0x408e7b87, 0x4093ce85, 0x4122ffbe },
            .f_mean = &.{ 0xbd0ab767, 0xbc10db76, 0x3d209e91, 0xbcc00ccb, 0x3b9feadc, 0x3cd1e620, 0xbc4be5a7, 0x3c732b91, 0x3c7c41be, 0x3d0b17ad },
        },
        .{
            .name = "col_long_1024_5",
            .shape = &.{ 2, 1024, 5 },
            .out_shape = &.{ 2, 5 },
            .axis = 1,
            .seed = 0x9ED016,
            .route_bf16 = .mlx_col_bf16,
            .route_f32 = .mlx_col_f32,
            .bf_sum = &.{ 0x41e9, 0xbfc0, 0x412e, 0xbfe7, 0x3fe9, 0x40ae, 0x410f, 0xc18f, 0x418f, 0x4165 },
            .bf_mean = &.{ 0x3ce9, 0xbac0, 0x3c2e, 0xbae7, 0x3ae9, 0x3bae, 0x3c0f, 0xbc8f, 0x3c8f, 0x3c65 },
            .f_sum = &.{ 0x41ea724f, 0xbfbfcf24, 0x412dbd73, 0xbfdcdc6c, 0x3fe9fce8, 0x40af61b0, 0x4110111d, 0xc18ecdf0, 0x418fc8a8, 0x4164bcc2 },
            .f_mean = &.{ 0x3cea724f, 0xbabfcf24, 0x3c2dbd73, 0xbadcdc6c, 0x3ae9fce8, 0x3baf61b0, 0x3c10111d, 0xbc8ecdf0, 0x3c8fc8a8, 0x3c64bcc2 },
        },
        .{
            .name = "col_long_32768_2",
            .shape = &.{ 1, 32768, 2 },
            .out_shape = &.{ 1, 2 },
            .axis = 1,
            .seed = 0x9ED01F,
            .route_bf16 = .mlx_col_bf16,
            .route_f32 = .mlx_col_f32,
            .bf_sum = &.{ 0x4285, 0x42c2 },
            .bf_mean = &.{ 0x3b05, 0x3b42 },
            .f_sum = &.{ 0x4283cb24, 0x42c35855 },
            .f_mean = &.{ 0x3b03cb24, 0x3b435855 },
        },
        // Row reductions (inner == 1, ndim >= 2): row_reduce_small (R <= 64) and row_reduce_{simple,looped} (R > 64).
        .{
            .name = "row_small_19",
            .shape = &.{ 3, 19 },
            .out_shape = &.{3},
            .axis = 1,
            .seed = 0x9ED001,
            .route_bf16 = .mlx_small_bf16,
            .route_f32 = .mlx_small_f32,
            .bf_sum = &.{ 0x3ff4, 0x3f28, 0xc048 },
            .bf_mean = &.{ 0x3dce, 0x3d0e, 0xbe29 },
            .f_sum = &.{ 0x3ff5e747, 0x3f2abbf1, 0xc0491be7 },
            .f_mean = &.{ 0x3dcf139a, 0x3d0fc6b0, 0xbe295ade },
        },
        .{
            .name = "row_small_48",
            .shape = &.{ 3, 48 },
            .out_shape = &.{3},
            .axis = 1,
            .seed = 0x9ED017,
            .route_bf16 = .mlx_small_bf16,
            .route_f32 = .mlx_small_f32,
            .bf_sum = &.{ 0xc040, 0xbf67, 0xc08f },
            .bf_mean = &.{ 0xbd80, 0xbc9a, 0xbdbf },
            .f_sum = &.{ 0xc040fa10, 0xbf684a12, 0xc08ec8fd },
            .f_mean = &.{ 0xbd80a6b6, 0xbc9adc0c, 0xbdbe6152 },
        },
        .{
            .name = "row_small_64",
            .shape = &.{ 3, 64 },
            .out_shape = &.{3},
            .axis = 1,
            .seed = 0x9ED018,
            .route_bf16 = .mlx_small_bf16,
            .route_f32 = .mlx_small_f32,
            .bf_sum = &.{ 0xc02a, 0xc08b, 0x3f66 },
            .bf_mean = &.{ 0xbd2a, 0xbd8b, 0x3c66 },
            .f_sum = &.{ 0xc02a6426, 0xc08928c1, 0x3f71eb73 },
            .f_mean = &.{ 0xbd2a6426, 0xbd8928c1, 0x3c71eb73 },
        },
        .{
            // #1235 regression: rows 4, 8, 9, 10, 11 diverge up to 2 ULP when tg_x=64 instead of Stock MLX lsize=32.
            .name = "row_137",
            .shape = &.{ 12, 137 },
            .out_shape = &.{12},
            .axis = 1,
            .seed = 0x9ED003,
            .route_bf16 = .mlx_row_bf16,
            .route_f32 = .mlx_row_f32,
            .bf_sum = &.{ 0xc07c, 0x3fd3, 0x4053, 0x3f18, 0x3f40, 0x4144, 0xc0d8, 0xc0de, 0x3f45, 0xc072, 0xc02b, 0x3f79 },
            .bf_mean = &.{ 0xbceb, 0x3c45, 0x3cc5, 0x3b8e, 0x3bb3, 0x3db7, 0xbd4a, 0xbd4f, 0x3bb8, 0xbce2, 0xbca0, 0x3be8 },
            .f_sum = &.{ 0xc07a5a51, 0x3fd5b2a4, 0x4051fe2b, 0x3f1a2b44, 0x3f4258fe, 0x4143d053, 0xc0d7ad96, 0xc0ddd99d, 0x3f41bd58, 0xc0719a32, 0xc02b889f, 0x3f729720 },
            .f_mean = &.{ 0xbce9e801, 0x3c47a8c6, 0x3cc4329c, 0x3b900a86, 0x3bb5948c, 0x3db6f339, 0xbd49826a, 0xbd4f46a5, 0x3bb50320, 0xbce1bb0b, 0xbca043da, 0x3be2a75b },
        },
        .{
            .name = "row_600",
            .shape = &.{ 3, 600 },
            .out_shape = &.{3},
            .axis = 1,
            .seed = 0x9ED019,
            .route_bf16 = .mlx_row_bf16,
            .route_f32 = .mlx_row_f32,
            .bf_sum = &.{ 0x4061, 0xbffb, 0xc03a },
            .bf_mean = &.{ 0x3bc0, 0xbb56, 0xbb9e },
            .f_sum = &.{ 0x405f4005, 0xbff84d7e, 0xc037d424 },
            .f_mean = &.{ 0x3bbe81b9, 0xbb53e28e, 0xbb9cddfd },
        },
        .{
            .name = "row_1200",
            .shape = &.{ 2, 1200 },
            .out_shape = &.{2},
            .axis = 1,
            .seed = 0x9ED01A,
            .route_bf16 = .mlx_row_bf16,
            .route_f32 = .mlx_row_f32,
            .bf_sum = &.{ 0x3f02, 0x40c2 },
            .bf_mean = &.{ 0x39dd, 0x3ba5 },
            .f_sum = &.{ 0x3f01d8b0, 0x40bffc50 },
            .f_mean = &.{ 0x39dd9ac6, 0x3ba3d3e5 },
        },
        // 1D all_reduce (ndim == 1): exercises all_reduce tg_x sizing across R <= 64 and R > 64.
        .{
            .name = "all_19",
            .shape = &.{19},
            .out_shape = &.{1},
            .axis = 0,
            .seed = 0x9ED01B,
            .route_bf16 = .mlx_row_bf16,
            .route_f32 = .mlx_row_f32,
            .bf_sum = &.{0x3e90},
            .bf_mean = &.{0x3c73},
            .f_sum = &.{0x3e90b144},
            .f_mean = &.{0x3c73b14a},
        },
        .{
            .name = "all_137",
            .shape = &.{137},
            .out_shape = &.{1},
            .axis = 0,
            .seed = 0x9ED01C,
            .route_bf16 = .mlx_row_bf16,
            .route_f32 = .mlx_row_f32,
            .bf_sum = &.{0xc0ea},
            .bf_mean = &.{0xbd5a},
            .f_sum = &.{0xc0e95f0e},
            .f_mean = &.{0xbd5a0a54},
        },
        .{
            .name = "all_5000",
            .shape = &.{5000},
            .out_shape = &.{1},
            .axis = 0,
            .seed = 0x9ED01E,
            .route_bf16 = .mlx_row_bf16,
            .route_f32 = .mlx_row_f32,
            .bf_sum = &.{0x4201},
            .bf_mean = &.{0x3bd4},
            .f_sum = &.{0x42014f14},
            .f_mean = &.{0x3bd3dc15},
        },
    };

    for (specs) |sp| {
        var total: usize = 1;
        for (sp.shape) |dim| total *= @intCast(dim);
        const f_in = try std.testing.allocator.alloc(f32, total);
        defer std.testing.allocator.free(f_in);
        const bf_in = try std.testing.allocator.alloc(u16, total);
        defer std.testing.allocator.free(bf_in);
        for (0..total) |i| {
            const v = mlx1209NdF32(sp.seed, i);
            f_in[i] = v;
            bf_in[i] = qs.f32ToBf16(v);
        }

        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1209_0000 ^ sp.seed });
        defer case.deinit();
        var need_unit = false;
        for (sp.shape) |dim| {
            if (dim == 1) need_unit = true;
        }
        for (sp.out_shape) |dim| {
            if (dim == 1) need_unit = true;
        }
        if (need_unit) {
            _ = try case.dimsAllow(.{ .U = @as(i32, 1) }, .{ .one = &.{.U} });
        }

        const src_bf = try case.input("src_bf", .bfloat16, sp.shape, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .src, sp.route_bf16),
            .set = .{ .literal_u16 = bf_in },
        });
        const src_f = try case.input("src_f", .float32, sp.shape, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .src, sp.route_f32),
            .set = .{ .literal_f32 = f_in },
        });
        const dst_bf_sum = try case.output("dst_bf_sum", .bfloat16, sp.out_shape, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .dst, sp.route_bf16),
        });
        const dst_bf_mean = try case.output("dst_bf_mean", .bfloat16, sp.out_shape, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .dst, sp.route_bf16),
        });
        const dst_f_sum = try case.output("dst_f_sum", .float32, sp.out_shape, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .dst, sp.route_f32),
        });
        const dst_f_mean = try case.output("dst_f_mean", .float32, sp.out_shape, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .dst, sp.route_f32),
        });

        const sc_bf_n = try qs.ops.reduceAxisScratchElems(ctx.dev, src_bf.tensor, dst_bf_sum.tensor, sp.axis, .sum, .mlx);
        const sc_f_n = try qs.ops.reduceAxisScratchElems(ctx.dev, src_f.tensor, dst_f_sum.tensor, sp.axis, .sum, .mlx);
        const sc_bf = if (sc_bf_n > 0) try case.scratch("sc_bf", .bfloat16, &.{@intCast(sc_bf_n)}, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .scratch, sp.route_bf16),
        }) else null;
        const sc_f = if (sc_f_n > 0) try case.scratch("sc_f", .float32, &.{@intCast(sc_f_n)}, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .scratch, sp.route_f32),
        }) else null;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.reduceAxisWithScratch(ctx.dev, &ctx.pipelines, &enc, src_bf.tensor, dst_bf_sum.tensor, sp.axis, .sum, if (sc_bf) |s| s.tensor else null, .mlx);
        try qs.ops.reduceAxisWithScratch(ctx.dev, &ctx.pipelines, &enc, src_bf.tensor, dst_bf_mean.tensor, sp.axis, .mean, if (sc_bf) |s| s.tensor else null, .mlx);
        try qs.ops.reduceAxisWithScratch(ctx.dev, &ctx.pipelines, &enc, src_f.tensor, dst_f_sum.tensor, sp.axis, .sum, if (sc_f) |s| s.tensor else null, .mlx);
        try qs.ops.reduceAxisWithScratch(ctx.dev, &ctx.pipelines, &enc, src_f.tensor, dst_f_mean.tensor, sp.axis, .mean, if (sc_f) |s| s.tensor else null, .mlx);
        enc.end();
        _ = try cb.commitAndWait();

        try dst_bf_sum.expectEqual(u16, sp.bf_sum);
        try dst_bf_mean.expectEqual(u16, sp.bf_mean);
        try dst_f_sum.expectEqual(u32, sp.f_sum);
        try dst_f_mean.expectEqual(u32, sp.f_mean);
        try case.finish();
    }

    // R == 1 identity copy must preserve -0.0 bit-for-bit (matching Stock MLX Reduce::eval_gpu).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1209_0099 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .O = @as(i32, 2), .R = @as(i32, 1), .I = @as(i32, 3) }, .{ .one = &.{.R} });
        const bf_neg0 = [_]u16{ 0x8000, 0x0000, 0xbf80, 0x8000, 0x3f80, 0x8000 };
        const f_neg0 = [_]f32{ -0.0, 0.0, -1.0, -0.0, 1.0, -0.0 };
        const f_neg0_u32 = [_]u32{ 0x80000000, 0x00000000, 0xbf800000, 0x80000000, 0x3f800000, 0x80000000 };

        const src_bf = try case.input("src_bf_r1", .bfloat16, &.{ 2, 1, 3 }, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .src, .mlx_small_bf16),
            .set = .{ .literal_u16 = &bf_neg0 },
        });
        const src_f = try case.input("src_f_r1", .float32, &.{ 2, 1, 3 }, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .src, .mlx_small_f32),
            .set = .{ .literal_f32 = &f_neg0 },
        });
        const dst_bf_sum = try case.output("dst_bf_r1_sum", .bfloat16, &.{ 2, 3 }, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .dst, .mlx_small_bf16),
        });
        const dst_f_mean = try case.output("dst_f_r1_mean", .float32, &.{ 2, 3 }, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .dst, .mlx_small_f32),
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, src_bf.tensor, dst_bf_sum.tensor, 1, .sum, .mlx);
        try qs.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, src_f.tensor, dst_f_mean.tensor, 1, .mean, .mlx);
        enc.end();
        _ = try cb.commitAndWait();

        try dst_bf_sum.expectEqual(u16, &bf_neg0);
        try dst_f_mean.expectEqual(u32, &f_neg0_u32);
        try case.finish();
    }
}

test "gpu: logsumexpLastDim block (<=4096) and looped (>4096, 248320 vocab) across f32/bf16/f16 + inf/nan" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const LS = test_operands.LayoutSpec;

    // 1. Wide vocab row [2, 248320] f32 and bf16 (looped_logsumexp) + [3, 4096] (block_logsumexp).
    const shapes = [_]struct { rows: usize, cols: usize, is_looped: bool }{
        .{ .rows = 3, .cols = 4096, .is_looped = false },
        .{ .rows = 2, .cols = 5003, .is_looped = true },
        .{ .rows = 2, .cols = 248320, .is_looped = true },
    };
    for (shapes, 0..) |sp, si| {
        const n = sp.rows * sp.cols;
        const f_in = try std.testing.allocator.alloc(f32, n);
        defer std.testing.allocator.free(f_in);
        const bf_in = try std.testing.allocator.alloc(u16, n);
        defer std.testing.allocator.free(bf_in);
        const exp_f = try std.testing.allocator.alloc(f32, sp.rows);
        defer std.testing.allocator.free(exp_f);
        const exp_bf = try std.testing.allocator.alloc(u16, sp.rows);
        defer std.testing.allocator.free(exp_bf);

        for (0..sp.rows) |r| {
            var m_f: f64 = -std.math.inf(f64);
            var m_bf: f64 = -std.math.inf(f64);
            for (0..sp.cols) |c| {
                const v_i = @as(i32, @intCast((r * 131 + c * 37 + si * 19) % 97)) - 48;
                const v: f32 = @as(f32, @floatFromInt(v_i)) * 0.125 + @as(f32, @floatFromInt(r)) * 3.0;
                const bv = qs.f32ToBf16(v);
                f_in[r * sp.cols + c] = v;
                bf_in[r * sp.cols + c] = bv;
                m_f = @max(m_f, @as(f64, v));
                m_bf = @max(m_bf, @as(f64, qs.bf16ToF32(bv)));
            }
            var s_f: f64 = 0.0;
            var s_bf: f64 = 0.0;
            for (0..sp.cols) |c| {
                s_f += @exp(@as(f64, f_in[r * sp.cols + c]) - m_f);
                s_bf += @exp(@as(f64, qs.bf16ToF32(bf_in[r * sp.cols + c])) - m_bf);
            }
            exp_f[r] = @floatCast(m_f + @log(s_f));
            exp_bf[r] = qs.f32ToBf16(@floatCast(m_bf + @log(s_bf)));
        }

        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1256_0010 +% @as(u64, si) });
        defer case.deinit();
        const r_f: qs.ops.LogsumexpLastDimRoute = if (sp.is_looped) .looped_f32 else .block_f32;
        const r_bf: qs.ops.LogsumexpLastDimRoute = if (sp.is_looped) .looped_bf16 else .block_bf16;
        const sf = try case.input("lse_f", .float32, &.{ @intCast(sp.rows), @intCast(sp.cols) }, .{
            .layout = LS.fromContract(qs.ops.logsumexp_last_dim_contract, .src, r_f),
            .set = .{ .literal_f32 = f_in },
        });
        const sbf = try case.input("lse_bf", .bfloat16, &.{ @intCast(sp.rows), @intCast(sp.cols) }, .{
            .layout = LS.fromContract(qs.ops.logsumexp_last_dim_contract, .src, r_bf),
            .set = .{ .literal_u16 = bf_in },
        });
        const df = try case.output("lse_f_out", .float32, &.{@intCast(sp.rows)}, .{
            .layout = LS.fromContract(qs.ops.logsumexp_last_dim_contract, .dst, r_f),
        });
        const dbf = try case.output("lse_bf_out", .bfloat16, &.{@intCast(sp.rows)}, .{
            .layout = LS.fromContract(qs.ops.logsumexp_last_dim_contract, .dst, r_bf),
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.logsumexpLastDim(ctx.dev, &ctx.pipelines, &enc, sf.tensor, df.tensor);
        try qs.ops.logsumexpLastDim(ctx.dev, &ctx.pipelines, &enc, sbf.tensor, dbf.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        try df.expectF32Rel(exp_f, 1e-4);
        try dbf.expectBf16Rel(exp_bf, 1e-2);
        try case.finish();
    }

    // 2. Special values (-inf, +inf, NaN) in looped_logsumexp (5003 cols > 4096)
    {
        const cols: usize = 5003;
        const inf_buf = try std.testing.allocator.alloc(f32, 2 * cols);
        defer std.testing.allocator.free(inf_buf);
        for (0..cols) |c| inf_buf[c] = -std.math.inf(f32);
        for (0..cols) |c| inf_buf[cols + c] = 1.0;
        inf_buf[cols + 4100] = std.math.inf(f32);

        const nan_buf = try std.testing.allocator.alloc(f32, 2 * cols);
        defer std.testing.allocator.free(nan_buf);
        for (0..2 * cols) |c| nan_buf[c] = 0.5;
        nan_buf[4500] = std.math.nan(f32);
        nan_buf[cols + 17] = std.math.nan(f32);

        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1256_0099 });
        defer case.deinit();
        const s_inf = try case.input("lse_inf", .float32, &.{ 2, @intCast(cols) }, .{
            .layout = LS.fromContract(qs.ops.logsumexp_last_dim_contract, .src, .looped_f32),
            .set = .{ .literal_f32 = inf_buf },
        });
        const s_nan = try case.input("lse_nan", .float32, &.{ 2, @intCast(cols) }, .{
            .layout = LS.fromContract(qs.ops.logsumexp_last_dim_contract, .src, .looped_f32),
            .set = .{ .literal_f32 = nan_buf },
        });
        const d_inf = try case.output("lse_inf_out", .float32, &.{2}, .{
            .layout = LS.fromContract(qs.ops.logsumexp_last_dim_contract, .dst, .looped_f32),
        });
        const d_nan = try case.output("lse_nan_out", .float32, &.{2}, .{
            .layout = LS.fromContract(qs.ops.logsumexp_last_dim_contract, .dst, .looped_f32),
        });
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.logsumexpLastDim(ctx.dev, &ctx.pipelines, &enc, s_inf.tensor, d_inf.tensor);
        try qs.ops.logsumexpLastDim(ctx.dev, &ctx.pipelines, &enc, s_nan.tensor, d_nan.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        try d_inf.expectEqual(f32, &.{ -std.math.inf(f32), std.math.inf(f32) });
        try d_nan.expectAllNan();
        try case.finish();
    }
}

test "gpu: reduce follow-up bool all/any (1pass/2pass/col_2pass) and argmax (1pass/2pass 248320/ties/strided)" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();

    const LS = test_operands.LayoutSpec;

    // 1. Bool all/any whole-array 2-pass (`all_2pass`, R = 5000 & 131072) + single false/true at boundary indices.
    const bool_1d_lens = [_]i32{ 1, 64, 5000, 131072 };
    for (bool_1d_lens) |len_i| {
        const len: usize = @intCast(len_i);
        const buf_all1 = try std.testing.allocator.alloc(u8, len);
        defer std.testing.allocator.free(buf_all1);
        @memset(buf_all1, 1);

        const buf_one0 = try std.testing.allocator.alloc(u8, len);
        defer std.testing.allocator.free(buf_one0);
        @memset(buf_one0, 1);
        buf_one0[len - 1] = 0;

        const buf_all0 = try std.testing.allocator.alloc(u8, len);
        defer std.testing.allocator.free(buf_all0);
        @memset(buf_all0, 0);

        const buf_one1 = try std.testing.allocator.alloc(u8, len);
        defer std.testing.allocator.free(buf_one1);
        @memset(buf_one1, 0);
        buf_one1[len / 2] = 1;

        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1241_0001 +% @as(u64, len) });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .U = @as(i32, 1) }, .{ .one = &.{.U} });
        const s_all1 = try case.input("b_all1", .bool_, &.{len_i}, .{ .layout = LS.fromContract(qs.ops.reduce_axis_contract, .src, .bool_row), .set = .{ .literal_u8 = buf_all1 } });
        const s_one0 = try case.input("b_one0", .bool_, &.{len_i}, .{ .layout = LS.fromContract(qs.ops.reduce_axis_contract, .src, .bool_row), .set = .{ .literal_u8 = buf_one0 } });
        const s_all0 = try case.input("b_all0", .bool_, &.{len_i}, .{ .layout = LS.fromContract(qs.ops.reduce_axis_contract, .src, .bool_row), .set = .{ .literal_u8 = buf_all0 } });
        const s_one1 = try case.input("b_one1", .bool_, &.{len_i}, .{ .layout = LS.fromContract(qs.ops.reduce_axis_contract, .src, .bool_row), .set = .{ .literal_u8 = buf_one1 } });

        const d_all_t = try case.output("d_all_t", .bool_, &.{1}, .{ .layout = LS.fromContract(qs.ops.reduce_axis_contract, .dst, .bool_row) });
        const d_all_f = try case.output("d_all_f", .bool_, &.{1}, .{ .layout = LS.fromContract(qs.ops.reduce_axis_contract, .dst, .bool_row) });
        const d_any_f = try case.output("d_any_f", .bool_, &.{1}, .{ .layout = LS.fromContract(qs.ops.reduce_axis_contract, .dst, .bool_row) });
        const d_any_t = try case.output("d_any_t", .bool_, &.{1}, .{ .layout = LS.fromContract(qs.ops.reduce_axis_contract, .dst, .bool_row) });

        const sc_n = try qs.ops.reduceAxisScratchElems(ctx.dev, s_all1.tensor, d_all_t.tensor, 0, .all, .mlx);
        const sc = if (sc_n > 0) try case.scratch("sc_b", .bool_, &.{@intCast(sc_n)}, .{ .layout = LS.fromContract(qs.ops.reduce_axis_contract, .scratch, .bool_row) }) else null;
        const sc_t: ?qs.Tensor = if (sc) |s| s.tensor else null;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.reduceAxisWithScratch(ctx.dev, &ctx.pipelines, &enc, s_all1.tensor, d_all_t.tensor, 0, .all, sc_t, .mlx);
        try qs.ops.reduceAxisWithScratch(ctx.dev, &ctx.pipelines, &enc, s_one0.tensor, d_all_f.tensor, 0, .all, sc_t, .mlx);
        try qs.ops.reduceAxisWithScratch(ctx.dev, &ctx.pipelines, &enc, s_all0.tensor, d_any_f.tensor, 0, .any, sc_t, .mlx);
        try qs.ops.reduceAxisWithScratch(ctx.dev, &ctx.pipelines, &enc, s_one1.tensor, d_any_t.tensor, 0, .any, sc_t, .mlx);
        enc.end();
        _ = try cb.commitAndWait();

        try d_all_t.expectEqual(u8, &.{1});
        try d_all_f.expectEqual(u8, &.{0});
        try d_any_f.expectEqual(u8, &.{0});
        try d_any_t.expectEqual(u8, &.{1});
        try case.finish();
    }

    // 2. Bool strided column reductions: col_looped ([64, 37] axis=0) and col_2pass ([2, 512, 37] axis=1).
    {
        const O: usize = 2;
        const R: usize = 512;
        const I: usize = 37;
        const data = try std.testing.allocator.alloc(u8, O * R * I);
        defer std.testing.allocator.free(data);
        var exp_all: [O * I]u8 = undefined;
        var exp_any: [O * I]u8 = undefined;
        for (0..O) |o| {
            for (0..I) |i| {
                const mode = (o * 37 + i) % 4;
                exp_all[o * I + i] = if (mode == 0) 1 else 0;
                exp_any[o * I + i] = if (mode == 3) 0 else 1;
                for (0..R) |r| {
                    const v: u8 = switch (mode) {
                        0 => 1, // all true
                        1 => if (r == R - 1) 0 else 1, // single false at end
                        2 => if (r == 257) 1 else 0, // single true mid-col
                        else => 0, // all false
                    };
                    data[(o * R + r) * I + i] = v;
                }
            }
        }
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1241_0002 });
        defer case.deinit();
        const src_b = try case.input("bc_src", .bool_, &.{ @intCast(O), @intCast(R), @intCast(I) }, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .src, .bool_col),
            .set = .{ .literal_u8 = data },
        });
        const dst_all = try case.output("bc_all", .bool_, &.{ @intCast(O), @intCast(I) }, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .dst, .bool_col),
        });
        const dst_any = try case.output("bc_any", .bool_, &.{ @intCast(O), @intCast(I) }, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .dst, .bool_col),
        });
        const sc_n = try qs.ops.reduceAxisScratchElems(ctx.dev, src_b.tensor, dst_all.tensor, 1, .all, .mlx);
        try std.testing.expectEqual(@as(u32, O * 32 * I), sc_n);
        const sc = try case.scratch("bc_sc", .bool_, &.{@intCast(sc_n)}, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .scratch, .bool_col),
        });
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.reduceAxisWithScratch(ctx.dev, &ctx.pipelines, &enc, src_b.tensor, dst_all.tensor, 1, .all, sc.tensor, .mlx);
        try qs.ops.reduceAxisWithScratch(ctx.dev, &ctx.pipelines, &enc, src_b.tensor, dst_any.tensor, 1, .any, sc.tensor, .mlx);
        enc.end();
        _ = try cb.commitAndWait();

        try dst_all.expectEqual(u8, &exp_all);
        try dst_any.expectEqual(u8, &exp_any);
        try case.finish();
    }

    // 3. ArgMax 2-pass multi-TG on vocab-sized rows ([2, 248320] f32/bf16, [3, 5000] i32) with exact lowest-index tie-breaking.
    {
        const rows: usize = 2;
        const vocab: usize = 248320;
        const f_buf = try std.testing.allocator.alloc(f32, rows * vocab);
        defer std.testing.allocator.free(f_buf);
        const bf_buf = try std.testing.allocator.alloc(u16, rows * vocab);
        defer std.testing.allocator.free(bf_buf);
        for (0..rows) |r| {
            for (0..vocab) |k| {
                const v: f32 = -10.0 + @as(f32, @floatFromInt(k % 17)) * 0.25;
                f_buf[r * vocab + k] = v;
                bf_buf[r * vocab + k] = qs.f32ToBf16(v);
            }
        }
        // Row 0: tie at 10003 and 200007 -> lowest index 10003 must win.
        f_buf[10003] = 42.5;
        f_buf[200007] = 42.5;
        bf_buf[10003] = qs.f32ToBf16(42.5);
        bf_buf[200007] = qs.f32ToBf16(42.5);
        // Row 1: unique max at the very last element (248319).
        f_buf[vocab + 248319] = 99.0;
        bf_buf[vocab + 248319] = qs.f32ToBf16(99.0);

        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1241_0003 });
        defer case.deinit();
        const sf = try case.input("am_f32", .float32, &.{ @intCast(rows), @intCast(vocab) }, .{
            .layout = LS.fromContract(qs.ops.argmax_axis_contract, .src, .mlx_stock),
            .set = .{ .literal_f32 = f_buf },
        });
        const sbf = try case.input("am_bf16", .bfloat16, &.{ @intCast(rows), @intCast(vocab) }, .{
            .layout = LS.fromContract(qs.ops.argmax_axis_contract, .src, .mlx_stock),
            .set = .{ .literal_u16 = bf_buf },
        });
        const df = try case.output("am_f32_out", .uint32, &.{@intCast(rows)}, .{
            .layout = LS.fromContract(qs.ops.argmax_axis_contract, .dst, .mlx_stock),
        });
        const dbf = try case.output("am_bf16_out", .uint32, &.{@intCast(rows)}, .{
            .layout = LS.fromContract(qs.ops.argmax_axis_contract, .dst, .mlx_stock),
        });
        try std.testing.expectEqual(@as(u32, 0), try qs.ops.argmaxAxisScratchElems(ctx.dev, sf.tensor, 1));

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.argmaxAxis(ctx.dev, &ctx.pipelines, &enc, sf.tensor, df.tensor, 1);
        try qs.ops.argmaxAxis(ctx.dev, &ctx.pipelines, &enc, sbf.tensor, dbf.tensor, 1);
        enc.end();
        _ = try cb.commitAndWait();

        try df.expectEqual(u32, &.{ 10003, 248319 });
        try dbf.expectEqual(u32, &.{ 10003, 248319 });
        try case.finish();
    }

    // 4. ArgMax int32 ([3, 5000], negative values + ties) on Stock MLX arg_reduce.metal (zero scratch).
    {
        const i_rows: usize = 3;
        const i_len: usize = 5000;
        const ibuf = try std.testing.allocator.alloc(i32, i_rows * i_len);
        defer std.testing.allocator.free(ibuf);
        @memset(ibuf, -100000);
        ibuf[0 * i_len + 0] = -5;
        ibuf[0 * i_len + 4999] = -5; // tie -> 0
        ibuf[1 * i_len + 2501] = 777;
        ibuf[1 * i_len + 4000] = 777; // tie -> 2501
        ibuf[2 * i_len + 4999] = 1234567; // last elem -> 4999

        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1241_0004 });
        defer case.deinit();
        const si = try case.input("am_i32", .int32, &.{ @intCast(i_rows), @intCast(i_len) }, .{
            .layout = LS.fromContract(qs.ops.argmax_axis_contract, .src, .mlx_stock),
            .set = .{ .literal_i32 = ibuf },
        });
        const di = try case.output("am_i32_out", .uint32, &.{@intCast(i_rows)}, .{
            .layout = LS.fromContract(qs.ops.argmax_axis_contract, .dst, .mlx_stock),
        });
        try std.testing.expectEqual(@as(u32, 0), try qs.ops.argmaxAxisScratchElems(ctx.dev, si.tensor, 1));
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.argmaxAxis(ctx.dev, &ctx.pipelines, &enc, si.tensor, di.tensor, 1);
        enc.end();
        _ = try cb.commitAndWait();
        try di.expectEqual(u32, &.{ 0, 2501, 4999 });
        try case.finish();
    }
}

test "gpu: #667 ops_norm_reduce softmaxAxis mlx looped fallback at 512-thread limit" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    const LS = test_operands.LayoutSpec;

    var cache_512 = qs.PipelineCache.init(std.testing.allocator);
    defer cache_512.deinit();

    // Populate cache_512 with the three MLX softmax pipelines via a tiny warm-up, then
    // cap every cached pipeline's max_tg_threads to 512 so R in (2048, 4096] exercises
    // both the host op=1 dispatch and the kernel's `p.op == 0u && R <= 4u * lsize` guard.
    {
        var warm = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1314_0001 });
        defer warm.deinit();
        const zeros_bf: [64]u16 = @splat(0);
        const zeros_f32: [64]f32 = @splat(0.0);
        const w_bf = try warm.input("w_bf", .bfloat16, &.{ 2, 32 }, .{
            .layout = LS.fromContract(qs.ops.softmax_axis_contract, .src, .mlx_row),
            .set = .{ .literal_u16 = &zeros_bf },
        });
        const w_f32 = try warm.input("w_f32", .float32, &.{ 2, 32 }, .{
            .layout = LS.fromContract(qs.ops.softmax_axis_contract, .src, .mlx_row),
            .set = .{ .literal_f32 = &zeros_f32 },
        });
        const wo_p = try warm.output("wo_p", .bfloat16, &.{ 2, 32 }, .{
            .layout = LS.fromContract(qs.ops.softmax_axis_contract, .dst, .mlx_row),
        });
        const wo_np = try warm.output("wo_np", .bfloat16, &.{ 2, 32 }, .{
            .layout = LS.fromContract(qs.ops.softmax_axis_contract, .dst, .mlx_row),
        });
        const wo_f32 = try warm.output("wo_f32", .float32, &.{ 2, 32 }, .{
            .layout = LS.fromContract(qs.ops.softmax_axis_contract, .dst, .mlx_row),
        });
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.softmaxAxisPrecise(ctx.dev, &cache_512, &enc, w_bf.tensor, wo_p.tensor, 1, true, .mlx);
        try qs.ops.softmaxAxisPrecise(ctx.dev, &cache_512, &enc, w_bf.tensor, wo_np.tensor, 1, false, .mlx);
        try qs.ops.softmaxAxisPrecise(ctx.dev, &cache_512, &enc, w_f32.tensor, wo_f32.tensor, 1, true, .mlx);
        enc.end();
        _ = try cb.commitAndWait();

        const u32_1_32: [64]f32 = @splat(1.0 / 32.0);
        const bf_1_32: [64]u16 = @splat(qs.f32ToBf16(1.0 / 32.0));
        try wo_p.expectNear(u16, &bf_1_32, 1e-3, 2e-2);
        try wo_np.expectNear(u16, &bf_1_32, 2e-3, 5e-2);
        try wo_f32.expectNear(f32, &u32_1_32, 1e-5, 1e-4);
        try warm.finish();
    }

    try std.testing.expect(cache_512.map.count() >= 3);
    var it = cache_512.map.valueIterator();
    while (it.next()) |ep| {
        ep.*.pipe.max_tg_threads = 512;
    }

    const row_lens = [_]usize{ 3000, 4096 };
    for (row_lens) |R| {
        const outer: usize = 2;
        const total = outer * R;
        const bf_host = try std.testing.allocator.alloc(u16, total);
        defer std.testing.allocator.free(bf_host);
        const f32_host = try std.testing.allocator.alloc(f32, total);
        defer std.testing.allocator.free(f32_host);

        var rng = test_operands.Rng.init(0x1314_5120 ^ @as(u64, R));
        for (0..outer) |o| {
            for (0..R) |r| {
                const idx = o * R + r;
                // Place peaks past 2048 (R - 1 in row 0, 2049 in row 1) so taking the single-pass
                // block path at lsize=512 leaves [2048..R) poisoned and corrupts the normalizer.
                const v: f32 = if (o == 0 and r == R - 1)
                    6.0
                else if (o == 1 and r == 100)
                    5.0
                else if (o == 1 and r == 2049)
                    4.5
                else
                    @as(f32, @floatFromInt(@as(i32, @intCast(rng.nextU64() % 23)) - 11)) * 0.25;
                bf_host[idx] = qs.f32ToBf16(v);
                f32_host[idx] = v;
            }
        }

        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1314_5121 ^ @as(u64, R) });
        defer case.deinit();
        const src_bf = try case.input("src_bf", .bfloat16, &.{ @intCast(outer), @intCast(R) }, .{
            .layout = LS.fromContract(qs.ops.softmax_axis_contract, .src, .mlx_row),
            .set = .{ .literal_u16 = bf_host },
        });
        const src_f32 = try case.input("src_f32", .float32, &.{ @intCast(outer), @intCast(R) }, .{
            .layout = LS.fromContract(qs.ops.softmax_axis_contract, .src, .mlx_row),
            .set = .{ .literal_f32 = f32_host },
        });
        const dst_p = try case.output("dst_p", .bfloat16, &.{ @intCast(outer), @intCast(R) }, .{
            .layout = LS.fromContract(qs.ops.softmax_axis_contract, .dst, .mlx_row),
        });
        const dst_np = try case.output("dst_np", .bfloat16, &.{ @intCast(outer), @intCast(R) }, .{
            .layout = LS.fromContract(qs.ops.softmax_axis_contract, .dst, .mlx_row),
        });
        const dst_f32 = try case.output("dst_f32", .float32, &.{ @intCast(outer), @intCast(R) }, .{
            .layout = LS.fromContract(qs.ops.softmax_axis_contract, .dst, .mlx_row),
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.softmaxAxisPrecise(ctx.dev, &cache_512, &enc, src_bf.tensor, dst_p.tensor, 1, true, .mlx);
        try qs.ops.softmaxAxisPrecise(ctx.dev, &cache_512, &enc, src_bf.tensor, dst_np.tensor, 1, false, .mlx);
        try qs.ops.softmaxAxisPrecise(ctx.dev, &cache_512, &enc, src_f32.tensor, dst_f32.tensor, 1, true, .mlx);
        enc.end();
        _ = try cb.commitAndWait();

        const want_bf = try std.testing.allocator.alloc(u16, total);
        defer std.testing.allocator.free(want_bf);
        const want_f32 = try std.testing.allocator.alloc(f32, total);
        defer std.testing.allocator.free(want_f32);
        for (0..outer) |o| {
            var m_bf: f64 = -std.math.inf(f64);
            var m_f: f64 = -std.math.inf(f64);
            for (0..R) |r| {
                const idx = o * R + r;
                m_bf = @max(m_bf, @as(f64, qs.bf16ToF32(bf_host[idx])));
                m_f = @max(m_f, @as(f64, f32_host[idx]));
            }
            var s_bf: f64 = 0.0;
            var s_f: f64 = 0.0;
            for (0..R) |r| {
                const idx = o * R + r;
                s_bf += @exp(@as(f64, qs.bf16ToF32(bf_host[idx])) - m_bf);
                s_f += @exp(@as(f64, f32_host[idx]) - m_f);
            }
            for (0..R) |r| {
                const idx = o * R + r;
                want_bf[idx] = qs.f32ToBf16(@floatCast(@exp(@as(f64, qs.bf16ToF32(bf_host[idx])) - m_bf) / s_bf));
                want_f32[idx] = @floatCast(@exp(@as(f64, f32_host[idx]) - m_f) / s_f);
            }
        }

        // Verify every element 0..R (including [2048..R)) against CPU f64 reference.
        try dst_p.expectNear(u16, want_bf, 5e-4, 2e-2);
        try dst_np.expectNear(u16, want_bf, 2e-3, 8e-2);
        try dst_f32.expectNear(f32, want_f32, 1e-5, 1e-4);
        try case.finish();
    }

    // Also exercise 1D all_2pass sum (n_rows=4096) at max_tg_threads=512 so pass2 runs with
    // blocks=2, extra=0 (reverting pass2Params to blocks=1 drops the second half of outer_blocks).
    {
        const R_big: usize = (1 << 24) + 4; // > 64 MiB in f32 -> n_rows = 4096
        const half: usize = R_big / 2;
        const big_host = try std.testing.allocator.alloc(f32, R_big);
        defer std.testing.allocator.free(big_host);
        @memset(big_host[0..half], 0.25);
        @memset(big_host[half..], 0.5);
        const want_sum: f32 = @as(f32, @floatFromInt(half)) * 0.25 + @as(f32, @floatFromInt(R_big - half)) * 0.5;

        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1314_5122 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .U = @as(i32, 1) }, .{ .one = &.{.U} });
        const src_big = try case.input("src_big", .float32, &.{@intCast(R_big)}, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .src, .mlx_row_f32),
            .set = .{ .literal_f32 = big_host },
        });
        const dst_big = try case.output("dst_big", .float32, &.{1}, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .dst, .mlx_row_f32),
        });
        const sc_elems = try qs.ops.reduceAxisScratchElems(ctx.dev, src_big.tensor, dst_big.tensor, 0, .sum, .mlx);
        try std.testing.expectEqual(@as(u32, 4096), sc_elems);
        const sc_big = try case.scratch("sc_big", .float32, &.{@intCast(sc_elems)}, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .scratch, .mlx_row_f32),
        });

        // Warm up qs_reduce_axis_mlx_row_f32 into cache_512 and cap its max_tg_threads to 512.
        {
            var cb_w = try ctx.beginCommandBuffer(true);
            var enc_w = try cb_w.beginCompute();
            try qs.ops.reduceAxisWithScratch(ctx.dev, &cache_512, &enc_w, src_big.tensor, dst_big.tensor, 0, .sum, sc_big.tensor, .mlx);
            enc_w.end();
            _ = try cb_w.commitAndWait();
        }
        var it2 = cache_512.map.valueIterator();
        while (it2.next()) |ep| {
            ep.*.pipe.max_tg_threads = 512;
        }

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.reduceAxisWithScratch(ctx.dev, &cache_512, &enc, src_big.tensor, dst_big.tensor, 0, .sum, sc_big.tensor, .mlx);
        enc.end();
        _ = try cb.commitAndWait();

        try dst_big.expectEqual(f32, &.{want_sum});
        try case.finish();
    }
}

fn evalAndReadIdxU32(arr: qs.mlx.mlx_array, n: usize) ![]u32 {
    const m = qs.mlx;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(arr));
    const ptr = m.mlx_array_data_uint32(arr) orelse return error.NullData;
    const out = try std.testing.allocator.alloc(u32, n);
    @memcpy(out, ptr[0..n]);
    return out;
}

test "gpu: #1190 PR B / #922 K01-K06 argmax, greedyArgmax, argsort/sort/topk, and categorical exact on NaN, +-0, subnormals, +-inf" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const mlx_ctx = try m.getContext();
    var mlx_case = try test_operands.Case.init(mlx_ctx, std.testing.allocator, .{ .seed = 0x1190_0B00 });
    defer mlx_case.deinit();

    const POS0: u32 = 0x0000_0000;
    const NEG0: u32 = 0x8000_0000;
    const PSUB: u32 = 0x0000_0001;
    const NSUB: u32 = 0x8000_0001;
    const POS1: u32 = 0x3F80_0000;
    const NEG1: u32 = 0xBF80_0000;
    const POS2: u32 = 0x4000_0000;
    const PINF: u32 = 0x7F80_0000;
    const NINF: u32 = 0xFF80_0000;
    const QNAN: u32 = 0x7FC0_0000;
    const NNAN: u32 = 0xFFC0_0000;

    // 1. mlx_argmax_axis: small (R=8) and multi-thread >256 (R=300) across f32, bf16, f16,
    //    including subnormal-vs-zero rows [+0,+sub], [+sub,+0], [-sub,-0].
    for ([_]usize{ 8, 300 }) |R| {
        const rows: usize = 9;
        const data_f32 = try std.testing.allocator.alloc(u32, rows * R);
        defer std.testing.allocator.free(data_f32);
        for (0..rows * R) |i| data_f32[i] = NEG1;

        // Row 0: [1, NaN, 2, ...] -> 1 (first NaN beats larger finite)
        data_f32[0 * R + 0] = POS1;
        data_f32[0 * R + 1] = QNAN;
        data_f32[0 * R + 2] = POS2;
        // Row 1: [+inf, -qNaN, -inf, ...] -> 1 (NaN beats +inf)
        data_f32[1 * R + 0] = PINF;
        data_f32[1 * R + 1] = NNAN;
        data_f32[1 * R + 2] = NINF;
        // Row 2: multi-NaN across threads (if R==300: NaN at 257 and 3 -> 3; else 4 and 2 -> 2)
        data_f32[2 * R + 0] = POS2;
        const c_hi: usize = if (R >= 300) 257 else 4;
        const c_lo: usize = if (R >= 300) 3 else 2;
        data_f32[2 * R + c_hi] = QNAN;
        data_f32[2 * R + c_lo] = NNAN;
        // Row 3: NaN at very last index R-1 (cross-thread >256 when R=300)
        data_f32[3 * R + 0] = PINF;
        data_f32[3 * R + (R - 1)] = QNAN;
        // Row 4: [+0, -0, ...] -> 0
        data_f32[4 * R + 0] = POS0;
        data_f32[4 * R + 1] = NEG0;
        // Row 5: [-0, +0, ...] -> 0
        data_f32[5 * R + 0] = NEG0;
        data_f32[5 * R + 1] = POS0;
        // Row 6: [+0, +sub, ...] -> 0 (f32/bf16 DAZ), 1 (f16 subnormal is normal in f32)
        data_f32[6 * R + 0] = POS0;
        data_f32[6 * R + 1] = PSUB;
        // Row 7: [+sub, +0, ...] -> 0 (all dtypes)
        data_f32[7 * R + 0] = PSUB;
        data_f32[7 * R + 1] = POS0;
        // Row 8: [-sub, -0, ...] -> 0 (f32/bf16 DAZ), 1 (f16 -0 > -sub)
        data_f32[8 * R + 0] = NSUB;
        data_f32[8 * R + 1] = NEG0;

        var want_ids: [rows]u32 = undefined;
        for (0..rows) |r| {
            var best_i: usize = 0;
            var best_v: f32 = @bitCast(data_f32[r * R + 0]);
            for (1..R) |c| {
                const fv: f32 = @bitCast(data_f32[r * R + c]);
                if (qs.llm_ref.argmaxBetterMlx(fv, c, best_v, best_i)) {
                    best_v = fv;
                    best_i = c;
                }
            }
            want_ids[r] = @intCast(best_i);
        }

        const ax_f32_op = try mlx_case.mlxInput("am_f32", .float32, &.{ @intCast(rows), @intCast(R) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = @ptrCast(data_f32) },
        });
        var o32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(o32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argmax_axis(&o32, ax_f32_op.mlx_arr.?, 1, false, s));
        const g32 = try evalAndReadIdxU32(o32, rows);
        defer std.testing.allocator.free(g32);
        try std.testing.expectEqualSlices(u32, &want_ids, g32);

        for ([_]bool{ true, false }) |is_bf16| {
            const dt: qs.DType = if (is_bf16) .bfloat16 else .float16;
            const d16 = try std.testing.allocator.alloc(u16, rows * R);
            defer std.testing.allocator.free(d16);
            for (0..rows * R) |i| {
                if (data_f32[i] == PSUB) {
                    d16[i] = 0x0001;
                } else if (data_f32[i] == NSUB) {
                    d16[i] = 0x8001;
                } else {
                    d16[i] = if (is_bf16) f32BitsToBf16Bits(data_f32[i]) else f32BitsToF16Bits(data_f32[i]);
                }
            }
            var want16 = want_ids;
            if (!is_bf16) {
                want16[6] = 1;
                want16[8] = 1;
            }
            const ax16_op = try mlx_case.mlxInput(if (is_bf16) "am_bf16" else "am_f16", dt, &.{ @intCast(rows), @intCast(R) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = d16 },
            });
            var o16 = m.mlx_array_new();
            defer _ = m.mlx_array_free(o16);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_argmax_axis(&o16, ax16_op.mlx_arr.?, 1, false, s));
            const g16 = try evalAndReadIdxU32(o16, rows);
            defer std.testing.allocator.free(g16);
            try std.testing.expectEqualSlices(u32, &want16, g16);
        }
    }

    // 1b. Wide 2-pass argmax (V = 248320, qs_argmax_axis_p1_{f32,bf16} + qs_argmax_axis_p2_f32):
    //     Row 0: +inf at 200000, NaN at 150000 (later chunk) -> 150000.
    //     Row 1: NaN at 3 (chunk 0) and NaN at 200000 (later chunk) -> 3 (lowest NaN across chunks).
    //     Row 2: finite tie 5.0 at 100 and 200000 -> 100 (lowest index across chunks).
    {
        const rows: usize = 3;
        const V: usize = 248320;
        const data_f32 = try std.testing.allocator.alloc(u32, rows * V);
        defer std.testing.allocator.free(data_f32);
        @memset(data_f32, NEG1);
        data_f32[0 * V + 200000] = PINF;
        data_f32[0 * V + 150000] = QNAN;
        data_f32[1 * V + 3] = QNAN;
        data_f32[1 * V + 200000] = QNAN;
        data_f32[2 * V + 100] = @bitCast(@as(f32, 5.0));
        data_f32[2 * V + 200000] = @bitCast(@as(f32, 5.0));
        const want = [_]u32{ 150000, 3, 100 };
        const ax_f32_op = try mlx_case.mlxInput("am2p_f32", .float32, &.{ @intCast(rows), @intCast(V) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = @ptrCast(data_f32) },
        });
        var o32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(o32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argmax_axis(&o32, ax_f32_op.mlx_arr.?, 1, false, s));
        const g32 = try evalAndReadIdxU32(o32, rows);
        defer std.testing.allocator.free(g32);
        try std.testing.expectEqualSlices(u32, &want, g32);

        const data_bf = try std.testing.allocator.alloc(u16, rows * V);
        defer std.testing.allocator.free(data_bf);
        for (0..rows * V) |i| data_bf[i] = f32BitsToBf16Bits(data_f32[i]);
        const ax_bf_op = try mlx_case.mlxInput("am2p_bf16", .bfloat16, &.{ @intCast(rows), @intCast(V) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = data_bf },
        });
        var obf = m.mlx_array_new();
        defer _ = m.mlx_array_free(obf);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argmax_axis(&obf, ax_bf_op.mlx_arr.?, 1, false, s));
        const gbf = try evalAndReadIdxU32(obf, rows);
        defer std.testing.allocator.free(gbf);
        try std.testing.expectEqualSlices(u32, &want, gbf);
    }

    // 2. qs.ext.llm.greedyArgmax (K05 / PD7): bf16 + f32 at V=300 (>256) vs CPU twin qs.llm_ref.greedyArgmax.
    {
        var case = try test_operands.Case.init(mlx_ctx, std.testing.allocator, .{ .seed = 0x1190_0b02 });
        defer case.deinit();
        const B: usize = 4;
        const V: usize = 300;
        const lg_f32 = try std.testing.allocator.alloc(f32, B * V);
        defer std.testing.allocator.free(lg_f32);
        const lg_bf = try std.testing.allocator.alloc(u16, B * V);
        defer std.testing.allocator.free(lg_bf);
        for (0..B * V) |i| lg_f32[i] = -1.0;
        // Row 0: NaN at idx 257 and idx 2 -> must pick 2 (and val is NaN)
        lg_f32[0 * V + 0] = 5.0;
        lg_f32[0 * V + 257] = @bitCast(QNAN);
        lg_f32[0 * V + 2] = @bitCast(QNAN);
        // Row 1: NaN only at idx 299 (second stride of thread 43) -> must pick 299
        lg_f32[1 * V + 0] = @bitCast(PINF);
        lg_f32[1 * V + 299] = @bitCast(QNAN);
        // Row 2: +0 at idx 1, -0 at idx 257 -> must pick 1
        lg_f32[2 * V + 1] = @bitCast(POS0);
        lg_f32[2 * V + 257] = @bitCast(NEG0);
        // Row 3: -0 at idx 1, +0 at idx 257 -> must pick 1
        lg_f32[3 * V + 1] = @bitCast(NEG0);
        lg_f32[3 * V + 257] = @bitCast(POS0);
        for (0..B * V) |i| lg_bf[i] = f32BitsToBf16Bits(@bitCast(lg_f32[i]));

        var ref_ids_f: [B]i32 = undefined;
        var ref_vals_f: [B]f32 = undefined;
        try qs.llm_ref.greedyArgmax(f32, lg_f32, &ref_ids_f, &ref_vals_f, B, V);
        var ref_ids_b: [B]i32 = undefined;
        var ref_vals_b: [B]f32 = undefined;
        try qs.llm_ref.greedyArgmax(u16, lg_bf, &ref_ids_b, &ref_vals_b, B, V);
        try std.testing.expectEqualSlices(i32, &.{ 2, 299, 1, 1 }, &ref_ids_f);
        try std.testing.expectEqualSlices(i32, &.{ 2, 299, 1, 1 }, &ref_ids_b);

        const in_f32 = try case.input("lg_f32", .float32, &.{ @intCast(B), @intCast(V) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = lg_f32 },
        });
        const in_bf = try case.input("lg_bf", .bfloat16, &.{ @intCast(B), @intCast(V) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = lg_bf },
        });
        const out_id_f = try case.output("id_f", .int32, &.{@intCast(B)}, .{ .layout = .packed_no_contract });
        const out_vl_f = try case.output("vl_f", .float32, &.{@intCast(B)}, .{ .layout = .packed_no_contract });
        const out_id_b = try case.output("id_b", .int32, &.{@intCast(B)}, .{ .layout = .packed_no_contract });
        const out_vl_b = try case.output("vl_b", .float32, &.{@intCast(B)}, .{ .layout = .packed_no_contract });

        var cb = try mlx_ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.greedyArgmax(mlx_ctx.dev, &mlx_ctx.pipelines, &enc, in_f32.tensor, out_id_f.tensor, out_vl_f.tensor);
        try qs.ext.llm.greedyArgmax(mlx_ctx.dev, &mlx_ctx.pipelines, &enc, in_bf.tensor, out_id_b.tensor, out_vl_b.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        try out_id_f.expectEqual(i32, &ref_ids_f);
        try out_vl_f.expectEqual(f32, &ref_vals_f);
        try out_id_b.expectEqual(i32, &ref_ids_b);
        try out_vl_b.expectEqual(f32, &ref_vals_b);
        try case.finish();
    }

    // 3. argsort / sort / topk: TG path (n=8 <= 1024) and multi-stage global bitonic path (n=1100 > 1024).
    for ([_]usize{ 8, 1100 }) |N| {
        const rows: usize = 3;
        const data_f32 = try std.testing.allocator.alloc(u32, rows * N);
        defer std.testing.allocator.free(data_f32);
        for (0..rows * N) |i| data_f32[i] = POS1;
        // Row 0: [+0, -0, +sub, -sub, -1, +inf, NaN, -inf] prefix
        const p0 = [_]u32{ POS0, NEG0, PSUB, NSUB, NEG1, PINF, QNAN, NINF };
        @memcpy(data_f32[0 * N ..][0..8], &p0);
        // Row 1: [-0, +0, NaN, -qNaN, +0, -0, 2, -1] prefix
        const p1 = [_]u32{ NEG0, POS0, QNAN, NNAN, POS0, NEG0, POS2, NEG1 };
        @memcpy(data_f32[1 * N ..][0..8], &p1);
        // Row 2: [NaN, +0, -0, +inf, -inf, +0, -0, 1] prefix
        const p2 = [_]u32{ QNAN, POS0, NEG0, PINF, NINF, POS0, NEG0, POS1 };
        @memcpy(data_f32[2 * N ..][0..8], &p2);

        const Pair = struct {
            key: u32,
            idx: u32,
            fn less(_: void, a: @This(), b: @This()) bool {
                return if (a.key != b.key) a.key < b.key else a.idx < b.idx;
            }
        };
        const want_idx = try std.testing.allocator.alloc(u32, rows * N);
        defer std.testing.allocator.free(want_idx);
        const want_sorted = try std.testing.allocator.alloc(u32, rows * N);
        defer std.testing.allocator.free(want_sorted);
        const tmp_pairs = try std.testing.allocator.alloc(Pair, N);
        defer std.testing.allocator.free(tmp_pairs);

        for (0..rows) |r| {
            for (0..N) |c| {
                tmp_pairs[c] = .{ .key = m.floatToSortKey(@bitCast(data_f32[r * N + c])), .idx = @intCast(c) };
            }
            std.sort.pdq(Pair, tmp_pairs, {}, Pair.less);
            for (0..N) |c| {
                want_idx[r * N + c] = tmp_pairs[c].idx;
                want_sorted[r * N + c] = data_f32[r * N + tmp_pairs[c].idx];
            }
        }

        const ax_f32_op = try mlx_case.mlxInput("sort_f32", .float32, &.{ @intCast(rows), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = @ptrCast(data_f32) },
        });
        var oi = m.mlx_array_new();
        defer _ = m.mlx_array_free(oi);
        var os = m.mlx_array_new();
        defer _ = m.mlx_array_free(os);
        var ot = m.mlx_array_new();
        defer _ = m.mlx_array_free(ot);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argsort_axis(&oi, ax_f32_op.mlx_arr.?, 1, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sort_axis(&os, ax_f32_op.mlx_arr.?, 1, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_topk_axis(&ot, ax_f32_op.mlx_arr.?, 2, 1, s));
        const gi = try evalAndReadIdxU32(oi, rows * N);
        defer std.testing.allocator.free(gi);
        const gs = try evalAndReadU32(os, rows * N);
        defer std.testing.allocator.free(gs);
        const gt = try evalAndReadU32(ot, rows * 2);
        defer std.testing.allocator.free(gt);
        try std.testing.expectEqualSlices(u32, want_idx, gi);
        try std.testing.expectEqualSlices(u32, want_sorted, gs);
        for (0..rows) |r| {
            try std.testing.expectEqual(want_sorted[r * N + N - 2], gt[r * 2 + 0]);
            try std.testing.expectEqual(want_sorted[r * N + N - 1], gt[r * 2 + 1]);
        }

        // Also verify bf16 (subnormals flush to 0) and f16 (subnormals are normal f32 -> [-sub, +0, -0, +sub]) at N=8.
        if (N == 8) {
            const sub_bf = [_]u16{ 0x0001, 0x8001, 0x0000, 0x8000 };
            const sub_f16 = [_]u16{ 0x0001, 0x8001, 0x0000, 0x8000 };
            const abf_op = try mlx_case.mlxInput("sub_bf", .bfloat16, &.{4}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = &sub_bf },
            });
            const af16_op = try mlx_case.mlxInput("sub_f16", .float16, &.{4}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = &sub_f16 },
            });
            var obf = m.mlx_array_new();
            defer _ = m.mlx_array_free(obf);
            var of16 = m.mlx_array_new();
            defer _ = m.mlx_array_free(of16);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_argsort_axis(&obf, abf_op.mlx_arr.?, 0, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_argsort_axis(&of16, af16_op.mlx_arr.?, 0, s));
            const gbf = try evalAndReadIdxU32(obf, 4);
            defer std.testing.allocator.free(gbf);
            const gf16 = try evalAndReadIdxU32(of16, 4);
            defer std.testing.allocator.free(gf16);
            try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3 }, gbf);
            try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3, 0 }, gf16);
        }
    }

    // 4. mlx_random_categorical: NaN logit wins at first NaN index (f32 + bf16).
    {
        var key = m.mlx_array_new();
        defer _ = m.mlx_array_free(key);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_key(&key, 42));
        const lg = [_]u32{
            POS1, QNAN, POS2, POS0,
            QNAN, POS1, POS2, POS0,
            POS1, POS2, QNAN, POS0,
        };
        const a32_op = try mlx_case.mlxInput("cat_f32", .float32, &.{ 3, 4 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = @ptrCast(&lg) },
        });
        var c32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(c32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_categorical(&c32, a32_op.mlx_arr.?, -1, key, s));
        const g32 = try evalAndReadIdxU32(c32, 3);
        defer std.testing.allocator.free(g32);
        try std.testing.expectEqualSlices(u32, &.{ 1, 0, 2 }, g32);

        var lg_bf: [12]u16 = undefined;
        for (lg, 0..) |b, i| lg_bf[i] = f32BitsToBf16Bits(b);
        const abf_op = try mlx_case.mlxInput("cat_bf16", .bfloat16, &.{ 3, 4 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &lg_bf },
        });
        var cbf = m.mlx_array_new();
        defer _ = m.mlx_array_free(cbf);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_categorical(&cbf, abf_op.mlx_arr.?, -1, key, s));
        const gbf = try evalAndReadIdxU32(cbf, 3);
        defer std.testing.allocator.free(gbf);
        try std.testing.expectEqualSlices(u32, &.{ 1, 0, 2 }, gbf);

        // 4b. Wide categorical (axis_len = 300 > 256) so each thread executes >= 2 loop iterations:
        //   Row 0: finite everywhere except QNAN at col 260 (tid=4, 2nd iter) -> 260 (kills M11 drop_nan).
        //   Row 1: QNAN at col 4 (tid=4, 1st iter) and col 260 (tid=4, 2nd iter) -> 4 (kills M12 swap).
        const cw: usize = 300;
        var wlg: [2 * cw]u32 = @splat(POS1);
        wlg[0 * cw + 260] = QNAN;
        wlg[1 * cw + 4] = QNAN;
        wlg[1 * cw + 260] = QNAN;
        const wa32_op = try mlx_case.mlxInput("wcat_f32", .float32, &.{ 2, @intCast(cw) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = @ptrCast(&wlg) },
        });
        var wc32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(wc32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_categorical(&wc32, wa32_op.mlx_arr.?, -1, key, s));
        const wg32 = try evalAndReadIdxU32(wc32, 2);
        defer std.testing.allocator.free(wg32);
        try std.testing.expectEqualSlices(u32, &.{ 260, 4 }, wg32);

        var wlg_bf: [2 * cw]u16 = undefined;
        for (wlg, 0..) |b, i| wlg_bf[i] = f32BitsToBf16Bits(b);
        const wabf_op = try mlx_case.mlxInput("wcat_bf16", .bfloat16, &.{ 2, @intCast(cw) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &wlg_bf },
        });
        var wcbf = m.mlx_array_new();
        defer _ = m.mlx_array_free(wcbf);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_categorical(&wcbf, wabf_op.mlx_arr.?, -1, key, s));
        const wgbf = try evalAndReadIdxU32(wcbf, 2);
        defer std.testing.allocator.free(wgbf);
        try std.testing.expectEqualSlices(u32, &.{ 260, 4 }, wgbf);
    }

    try mlx_case.finish();
}

test "gpu: #1190 PR C softmax NaN and +-inf exact (ops.softmaxAxis small/tree and mlx_softmax_axis axis=0, f32/bf16/f16)" {
    const m = qs.mlx;
    const ctx = try m.getContext();
    const LS = test_operands.LayoutSpec;

    const QNAN_F32: u32 = 0x7FC0_0000;
    const PINF_F32: u32 = 0x7F80_0000;
    const NINF_F32: u32 = 0xFF80_0000;
    const QNAN_BF16: u16 = 0x7FC0;
    const QNAN_F16: u16 = 0x7E00;

    // 1. Direct qs.ops.softmaxAxis (.fast_lossless) on both .small (R=7) and .tree (R=601, multi-pass + 8 simdgroups)
    //    for bf16->bf16, bf16->f32, and f32->f32 across all 6 edge columns (inner=6):
    //      col 0: nan_mix (NaN at r=R-1) -> all NaN
    //      col 1: all_nan                -> all NaN
    //      col 2: pinf_mix (+inf at R-1) -> all NaN
    //      col 3: pinf_ninf (+inf, -inf) -> all NaN
    //      col 4: all_ninf (all -inf)    -> all NaN
    //      col 5: ninf_mix (-inf at r=1) -> 0.0 at r=1, finite > 0 elsewhere
    for ([_]usize{ 7, 601 }) |R| {
        const inner: usize = 6;
        const total = R * inner;
        const route: qs.ops.SoftmaxAxisRoute = if (R <= 32) .small else .tree;
        var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x1190_0c00 ^ @as(u64, R) });
        defer case.deinit();

        const f32_in = try std.testing.allocator.alloc(f32, total);
        defer std.testing.allocator.free(f32_in);
        const bf_in = try std.testing.allocator.alloc(u16, total);
        defer std.testing.allocator.free(bf_in);

        for (0..R) |r| {
            const base_v: f32 = if (r == 0) 1.0 else if (r == 2) 2.0 else 0.0;
            const col_vals = [inner]f32{
                if (r == R - 1) @bitCast(QNAN_F32) else base_v,
                @bitCast(QNAN_F32),
                if (r == R - 1) @bitCast(PINF_F32) else base_v,
                if (r == 0) @bitCast(PINF_F32) else if (r == 1) @bitCast(NINF_F32) else base_v,
                @bitCast(NINF_F32),
                if (r == 1) @bitCast(NINF_F32) else base_v,
            };
            for (0..inner) |c| {
                f32_in[r * inner + c] = col_vals[c];
                bf_in[r * inner + c] = f32BitsToBf16Bits(@bitCast(col_vals[c]));
            }
        }

        const s_f32 = try case.input("s_f32", .float32, &.{ @intCast(R), @intCast(inner) }, .{
            .layout = LS.fromContract(qs.ops.softmax_axis_contract, .src, route),
            .set = .{ .literal_f32 = f32_in },
        });
        const s_bf = try case.input("s_bf", .bfloat16, &.{ @intCast(R), @intCast(inner) }, .{
            .layout = LS.fromContract(qs.ops.softmax_axis_contract, .src, route),
            .set = .{ .literal_u16 = bf_in },
        });
        const d_f32 = try case.output("d_f32", .float32, &.{ @intCast(R), @intCast(inner) }, .{
            .layout = LS.fromContract(qs.ops.softmax_axis_contract, .dst, route),
        });
        const d_bf = try case.output("d_bf", .bfloat16, &.{ @intCast(R), @intCast(inner) }, .{
            .layout = LS.fromContract(qs.ops.softmax_axis_contract, .dst, route),
        });
        const d_bf_f32 = try case.output("d_bf_f32", .float32, &.{ @intCast(R), @intCast(inner) }, .{
            .layout = LS.fromContract(qs.ops.softmax_axis_contract, .dst, route),
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.softmaxAxis(ctx.dev, &ctx.pipelines, &enc, s_f32.tensor, d_f32.tensor, 0, .fast_lossless);
        try qs.ops.softmaxAxis(ctx.dev, &ctx.pipelines, &enc, s_bf.tensor, d_bf.tensor, 0, .fast_lossless);
        try qs.ops.softmaxAxis(ctx.dev, &ctx.pipelines, &enc, s_bf.tensor, d_bf_f32.tensor, 0, .fast_lossless);
        enc.end();
        _ = try cb.commitAndWait();

        const got_f32 = try d_f32.logical(u32);
        const got_bf = try d_bf.logical(u16);
        const got_bf_f32 = try d_bf_f32.logical(u32);

        for (0..R) |r| {
            for (0..5) |c| {
                const idx = r * inner + c;
                try std.testing.expectEqual(QNAN_F32, got_f32[idx]);
                try std.testing.expect((got_bf[idx] & 0x7FFF) > 0x7F80);
                try std.testing.expectEqual(QNAN_F32, got_bf_f32[idx]);
            }
            const idx5 = r * inner + 5;
            if (r == 1) {
                try std.testing.expectEqual(@as(u32, 0), got_f32[idx5]);
                try std.testing.expectEqual(@as(u16, 0), got_bf[idx5]);
                try std.testing.expectEqual(@as(u32, 0), got_bf_f32[idx5]);
            } else {
                const v_f: f32 = @bitCast(got_f32[idx5]);
                const v_bf: f32 = qs.bf16ToF32(got_bf[idx5]);
                const v_bff: f32 = @bitCast(got_bf_f32[idx5]);
                try std.testing.expect(std.math.isFinite(v_f) and v_f > 0.0);
                try std.testing.expect(std.math.isFinite(v_bf) and v_bf > 0.0);
                try std.testing.expect(std.math.isFinite(v_bff) and v_bff > 0.0);
            }
        }
        try d_f32.checkPads();
        d_f32.checked = true;
        try d_bf.checkPads();
        d_bf.checked = true;
        try d_bf_f32.checkPads();
        d_bf_f32.checked = true;
        try case.finish();
    }

    // 2. mlx_softmax_axis on non-last axis (axis=0, 4x6 and 64x6) and wide looped last axis (axis=-1, 6x5000)
    //    across f32, bf16 (precise=true/false), and f16 (precise=true).
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const edge6 = [6][4]u32{
        .{ @bitCast(@as(f32, 1.0)), QNAN_F32, @bitCast(@as(f32, 2.0)), 0 },
        .{ QNAN_F32, QNAN_F32, QNAN_F32, QNAN_F32 },
        .{ @bitCast(@as(f32, 1.0)), PINF_F32, @bitCast(@as(f32, 2.0)), 0 },
        .{ PINF_F32, NINF_F32, @bitCast(@as(f32, 1.0)), 0 },
        .{ NINF_F32, NINF_F32, NINF_F32, NINF_F32 },
        .{ @bitCast(@as(f32, 1.0)), NINF_F32, @bitCast(@as(f32, 2.0)), 0 },
    };
    for ([_]usize{ 4, 64 }) |R| {
        const C: usize = 6;
        const data_f32 = try std.testing.allocator.alloc(u32, R * C);
        defer std.testing.allocator.free(data_f32);
        for (0..R) |r| {
            for (0..C) |c| {
                data_f32[r * C + c] = if (r < 4)
                    edge6[c][r]
                else if (c == 1)
                    QNAN_F32
                else if (c == 4)
                    NINF_F32
                else
                    @bitCast(@as(f32, 0.25));
            }
        }
        var mlx_case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x1190_0c10 ^ @as(u64, R) });
        defer mlx_case.deinit();
        // f32
        {
            const a_op = try mlx_case.mlxInput("sm_f32", .float32, &.{ @intCast(R), @intCast(C) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = @ptrCast(data_f32) },
            });
            var y = m.mlx_array_new();
            defer _ = m.mlx_array_free(y);
            var yc = m.mlx_array_new();
            defer _ = m.mlx_array_free(yc);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_softmax_axis(&y, a_op.mlx_arr.?, 0, true, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&yc, y, false, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(yc));
            const p: [*]const u32 = @ptrCast(m.mlx_array_data_float32(yc).?);
            for (0..R) |r| {
                for (0..5) |c| try std.testing.expectEqual(QNAN_F32, p[r * C + c]);
                if (r == 1) try std.testing.expectEqual(@as(u32, 0), p[r * C + 5]) else {
                    const vf: f32 = @bitCast(p[r * C + 5]);
                    try std.testing.expect(std.math.isFinite(vf) and vf > 0.0);
                }
            }
        }
        // bf16 (precise=true and precise=false) + f16 (precise=true)
        const d16 = try std.testing.allocator.alloc(u16, R * C);
        defer std.testing.allocator.free(d16);
        for ([_]struct { name: []const u8, dt: qs.ext.DType, prec: bool, qnan: u16, is_bf: bool }{
            .{ .name = "sm_bf16_p1", .dt = .bfloat16, .prec = true, .qnan = QNAN_BF16, .is_bf = true },
            .{ .name = "sm_bf16_p0", .dt = .bfloat16, .prec = false, .qnan = QNAN_BF16, .is_bf = true },
            .{ .name = "sm_f16_p1", .dt = .float16, .prec = true, .qnan = QNAN_F16, .is_bf = false },
        }) |cfg| {
            for (0..R * C) |i| d16[i] = if (cfg.is_bf) f32BitsToBf16Bits(data_f32[i]) else f32BitsToF16Bits(data_f32[i]);
            const a_op = try mlx_case.mlxInput(cfg.name, cfg.dt, &.{ @intCast(R), @intCast(C) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = d16 },
            });
            var y = m.mlx_array_new();
            defer _ = m.mlx_array_free(y);
            var yc = m.mlx_array_new();
            defer _ = m.mlx_array_free(yc);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_softmax_axis(&y, a_op.mlx_arr.?, 0, cfg.prec, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&yc, y, false, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(yc));
            const p: [*]const u16 = if (cfg.is_bf)
                @ptrCast(m.mlx_array_data_bfloat16(yc).?)
            else
                @ptrCast(m.mlx_array_data_float16(yc).?);
            for (0..R) |r| {
                for (0..5) |c| {
                    const bits = p[r * C + c];
                    if (cfg.is_bf) {
                        try std.testing.expect((bits & 0x7FFF) > 0x7F80);
                    } else {
                        try std.testing.expectEqual(cfg.qnan, bits);
                    }
                }
                if (r == 1) try std.testing.expectEqual(@as(u16, 0), p[r * C + 5]) else {
                    const bits = p[r * C + 5];
                    const is_nan = if (cfg.is_bf) ((bits & 0x7FFF) > 0x7F80) else ((bits & 0x7FFF) > 0x7C00);
                    try std.testing.expect(bits != 0 and !is_nan);
                }
            }
        }
        try mlx_case.finish();
    }
}

test "gpu: #1328 bf16 zero-fptrunc reduce minmax (small & tree) payload NaN, signed zero, subnormal" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const LS = test_operands.LayoutSpec;

    inline for (.{ .{ 16, .small }, .{ 64, .tree } }) |cfg| {
        const cols: usize = cfg[0];
        const route = cfg[1];
        const rows: usize = 6;
        var host: [rows * cols]u16 = undefined;
        for (0..cols) |c| {
            // row 0: payload NaN 0x7fc5 among ordinary values
            host[0 * cols + c] = if (c == cols / 2) 0x7fc5 else 0x3fc0;
            // row 1: -qNaN 0xffc0 among ordinary values
            host[1 * cols + c] = if (c == cols / 2) 0xffc0 else 0xbfc0;
            // row 2: +0.0 first then -0.0 -> Stock MLX tie-break keeps first arg: max=+0.0, min=+0.0;
            //        (row 5 tests all -0.0; order.{max,min}_axis.* parity rows verify both +-0 orders vs Stock).
            host[2 * cols + c] = if (c == 0) 0x0000 else 0x8000;
            // row 3: subnormals 0x8001, 0x0001 + min normal 0x0080 -> max = 0x0080, min = 0x8000 (FTZ -0.0) or 0x8001
            host[3 * cols + c] = if (c == 0) 0x8001 else if (c == cols / 2) 0x0080 else 0x0001;
            // row 4: ordinary [-1.5, +1.5]
            host[4 * cols + c] = if ((c & 1) == 0) 0xbfc0 else 0x3fc0;
            // row 5: all -0.0
            host[5 * cols + c] = 0x8000;
        }

        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1328_0300 + cols });
        defer case.deinit();
        const d = try case.dims(.{ .R = @as(i32, @intCast(rows)), .C = @as(i32, @intCast(cols)) });
        const src = try case.input("src", .bfloat16, &.{ d.R, d.C }, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .src, route),
            .set = .{ .literal_u16 = &host },
        });
        const out_max = try case.output("out_max", .bfloat16, &.{d.R}, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .dst, route),
        });
        const out_min = try case.output("out_min", .bfloat16, &.{d.R}, .{
            .layout = LS.fromContract(qs.ops.reduce_axis_contract, .dst, route),
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, src.tensor, out_max.tensor, 1, .max, .fast_lossless);
        try qs.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, src.tensor, out_min.tensor, 1, .min, .fast_lossless);
        enc.end();
        _ = try cb.commitAndWait();

        const got_max = try out_max.logical(u16);
        const got_min = try out_min.logical(u16);
        // NaN rows produce NaN (bit-exact vs Stock MLX is verified in bf16_edge.reduce.{max,min}.* parity rows).
        try std.testing.expect((got_max[0] & 0x7fff) > 0x7f80);
        try std.testing.expect((got_min[0] & 0x7fff) > 0x7f80);
        try std.testing.expect((got_max[1] & 0x7fff) > 0x7f80);
        try std.testing.expect((got_min[1] & 0x7fff) > 0x7f80);
        try std.testing.expectEqual(@as(u16, 0x0000), got_max[2]);
        try std.testing.expectEqual(@as(u16, 0x0000), got_min[2]);
        try std.testing.expectEqual(@as(u16, 0x0080), got_max[3]);
        try std.testing.expect(got_min[3] == 0x8000 or got_min[3] == 0x8001);
        try std.testing.expectEqual(@as(u16, 0x3fc0), got_max[4]);
        try std.testing.expectEqual(@as(u16, 0xbfc0), got_min[4]);
        try std.testing.expectEqual(@as(u16, 0x8000), got_max[5]);
        try std.testing.expectEqual(@as(u16, 0x8000), got_min[5]);
        try out_max.expectEqual(u16, got_max);
        try out_min.expectEqual(u16, got_min);
        try case.finish();
    }
}

test "gpu: #1356 f16 mlx_fast_rope zero-cast single-dispatch (stock MLX rope.metal)" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1356_F160 });
    defer case.deinit();

    const d_pre = try case.dims(.{ .B = 2, .H = 4, .S = 5, .D = 64 });
    const x_op = try case.mlxInput("x_f16", .float16, &.{ d_pre.B, d_pre.H, d_pre.S, d_pre.D }, .{
        .layout = .packed_no_contract,
        .set = .seeded,
    });
    const d_dec = try case.dimsAllow(.{ .B = 2, .H = 4, .S = 1, .D = 64 }, .{ .one = &.{.S} });
    const x1_op = try case.mlxInput("x1_f16", .float16, &.{ d_dec.B, d_dec.H, d_dec.S, d_dec.D }, .{
        .layout = .packed_no_contract,
        .set = .seeded,
    });
    const off_op = try case.mlxScalar("off_i32", .int32, .{ .literal_i32 = &.{13} });
    var freqs_host: [32]f32 = undefined;
    for (&freqs_host, 0..) |*f, i| f.* = @floatCast(std.math.pow(f64, 500000.0, @as(f64, @floatFromInt(2 * i)) / 64.0));
    const freqs_op = try case.mlxInput("freqs_f32", .float32, &.{32}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = &freqs_host },
    });

    const empty = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty);
    const rope_base: m.mlx_optional_float = .{ .value = 500000.0, .has_value = true };
    const no_base: m.mlx_optional_float = .{ .value = 0.0, .has_value = false };

    // Each f16 RoPE call (prefill + single-token decode, base + freqs, static + dynamic offset)
    // must emit strictly 1 GPU dispatch (0 qs_cast_any calls).
    var sess = m.NativeDirectSession.init();
    defer sess.deinit();
    try sess.begin(null);

    var y1 = m.mlx_array_new();
    defer _ = m.mlx_array_free(y1);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rope(&y1, x_op.mlx_arr.?, 64, false, rope_base, 1.0, 13, empty, s));
    try std.testing.expectEqual(@as(u32, 1), sess.dispatchCount());
    try std.testing.expectEqual(m.mlx_dtype.float16, m.mlx_array_dtype(y1));

    var y2 = m.mlx_array_new();
    defer _ = m.mlx_array_free(y2);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rope_dynamic(&y2, x_op.mlx_arr.?, 64, false, rope_base, 1.0, off_op.mlx_arr.?, empty, s));
    try std.testing.expectEqual(@as(u32, 2), sess.dispatchCount());
    try std.testing.expectEqual(m.mlx_dtype.float16, m.mlx_array_dtype(y2));

    var y3 = m.mlx_array_new();
    defer _ = m.mlx_array_free(y3);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rope(&y3, x1_op.mlx_arr.?, 64, false, no_base, 1.0, 13, freqs_op.mlx_arr.?, s));
    try std.testing.expectEqual(@as(u32, 3), sess.dispatchCount());
    try std.testing.expectEqual(m.mlx_dtype.float16, m.mlx_array_dtype(y3));

    var y4 = m.mlx_array_new();
    defer _ = m.mlx_array_free(y4);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rope_dynamic(&y4, x1_op.mlx_arr.?, 64, false, no_base, 1.0, off_op.mlx_arr.?, freqs_op.mlx_arr.?, s));
    try std.testing.expectEqual(@as(u32, 4), sess.dispatchCount());
    try std.testing.expectEqual(m.mlx_dtype.float16, m.mlx_array_dtype(y4));

    _ = try sess.commitAndWait();
    try case.finish();
}

test "gpu: #1356 f16 mlx_fast_rms_norm and mlx_fast_layer_norm zero-cast single-dispatch (stock MLX rms_norm.metal + layer_norm.metal)" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1356_9001 });
    defer case.deinit();

    const d_small = try case.dims(.{ .M = 2, .H = 197, .H2 = 394 });
    const d_large = try case.dims(.{ .M = 2, .HR = 4103, .HL = 6657 });

    const x_s = try case.mlxInput("x_s", .float16, &.{ d_small.M, d_small.H }, .{ .layout = .packed_no_contract, .set = .seeded });
    const w_s = try case.mlxInput("w_s", .float16, &.{d_small.H}, .{ .layout = .packed_no_contract, .set = .seeded });
    const b_s = try case.mlxInput("b_s", .float16, &.{d_small.H}, .{ .layout = .packed_no_contract, .set = .seeded });
    const w_wide = try case.mlxInput("w_wide", .float16, &.{d_small.H2}, .{ .layout = .packed_no_contract, .set = .seeded });

    const x_rl = try case.mlxInput("x_rl", .float16, &.{ d_large.M, d_large.HR }, .{ .layout = .packed_no_contract, .set = .seeded });
    const w_rl = try case.mlxInput("w_rl", .float16, &.{d_large.HR}, .{ .layout = .packed_no_contract, .set = .seeded });

    const x_ll = try case.mlxInput("x_ll", .float16, &.{ d_large.M, d_large.HL }, .{ .layout = .packed_no_contract, .set = .seeded });
    const w_ll = try case.mlxInput("w_ll", .float16, &.{d_large.HL}, .{ .layout = .packed_no_contract, .set = .seeded });
    const b_ll = try case.mlxInput("b_ll", .float16, &.{d_large.HL}, .{ .layout = .packed_no_contract, .set = .seeded });

    // Create a strided 1D slice (step=2) before opening the direct session so its metadata view
    // is ready and mlx_fast_* must consume it with w_stride=2 in strictly 1 dispatch (no copy).
    var w_strided = m.mlx_array_new();
    defer _ = m.mlx_array_free(w_strided);
    const start1 = [_]c_int{0};
    const stop1 = [_]c_int{d_small.H2};
    const step1 = [_]c_int{2};
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&w_strided, w_wide.mlx_arr.?, &start1, 1, &stop1, 1, &step1, 1, s));

    const empty = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty);

    var sess = m.NativeDirectSession.init();
    defer sess.deinit();
    try sess.begin(null);

    // 1. RMSNorm single-row with contiguous weight
    var y1 = m.mlx_array_new();
    defer _ = m.mlx_array_free(y1);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&y1, x_s.mlx_arr.?, w_s.mlx_arr.?, 1e-5, s));
    try std.testing.expectEqual(@as(u32, 1), sess.dispatchCount());
    try std.testing.expectEqual(m.mlx_dtype.float16, m.mlx_array_dtype(y1));

    // 2. RMSNorm single-row with null weight (inline scalar 1.0, w_stride=0)
    var y2 = m.mlx_array_new();
    defer _ = m.mlx_array_free(y2);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&y2, x_s.mlx_arr.?, empty, 1e-5, s));
    try std.testing.expectEqual(@as(u32, 2), sess.dispatchCount());
    try std.testing.expectEqual(m.mlx_dtype.float16, m.mlx_array_dtype(y2));

    // 3. RMSNorm single-row with strided 1D weight (w_stride=2, zero copy)
    var y3 = m.mlx_array_new();
    defer _ = m.mlx_array_free(y3);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&y3, x_s.mlx_arr.?, w_strided, 1e-5, s));
    try std.testing.expectEqual(@as(u32, 3), sess.dispatchCount());
    try std.testing.expectEqual(m.mlx_dtype.float16, m.mlx_array_dtype(y3));

    // 4. RMSNorm looped (> 4096) with weight
    var y4 = m.mlx_array_new();
    defer _ = m.mlx_array_free(y4);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&y4, x_rl.mlx_arr.?, w_rl.mlx_arr.?, 1e-5, s));
    try std.testing.expectEqual(@as(u32, 4), sess.dispatchCount());
    try std.testing.expectEqual(m.mlx_dtype.float16, m.mlx_array_dtype(y4));

    // 5. LayerNorm single-row affine (contiguous w + b)
    var y5 = m.mlx_array_new();
    defer _ = m.mlx_array_free(y5);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_layer_norm(&y5, x_s.mlx_arr.?, w_s.mlx_arr.?, b_s.mlx_arr.?, 1e-5, s));
    try std.testing.expectEqual(@as(u32, 5), sess.dispatchCount());
    try std.testing.expectEqual(m.mlx_dtype.float16, m.mlx_array_dtype(y5));

    // 6. LayerNorm single-row null weight + null bias
    var y6 = m.mlx_array_new();
    defer _ = m.mlx_array_free(y6);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_layer_norm(&y6, x_s.mlx_arr.?, empty, empty, 1e-5, s));
    try std.testing.expectEqual(@as(u32, 6), sess.dispatchCount());
    try std.testing.expectEqual(m.mlx_dtype.float16, m.mlx_array_dtype(y6));

    // 7. LayerNorm single-row strided weight + null bias (zero copy)
    var y7 = m.mlx_array_new();
    defer _ = m.mlx_array_free(y7);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_layer_norm(&y7, x_s.mlx_arr.?, w_strided, empty, 1e-5, s));
    try std.testing.expectEqual(@as(u32, 7), sess.dispatchCount());
    try std.testing.expectEqual(m.mlx_dtype.float16, m.mlx_array_dtype(y7));

    // 8. LayerNorm looped (> 6656) affine
    var y8 = m.mlx_array_new();
    defer _ = m.mlx_array_free(y8);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_layer_norm(&y8, x_ll.mlx_arr.?, w_ll.mlx_arr.?, b_ll.mlx_arr.?, 1e-5, s));
    try std.testing.expectEqual(@as(u32, 8), sess.dispatchCount());
    try std.testing.expectEqual(m.mlx_dtype.float16, m.mlx_array_dtype(y8));

    _ = try sess.commitAndWait();

    // 9. Negative-stride 1D weight fallback (materializes safely instead of wrapping u32 stride):
    // must match mlx_contiguous(w_rev) bit-for-bit.
    var w_rev = m.mlx_array_new();
    defer _ = m.mlx_array_free(w_rev);
    const rev_start = [_]c_int{d_small.H};
    const rev_stop = [_]c_int{0};
    const rev_step = [_]c_int{-1};
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&w_rev, w_wide.mlx_arr.?, &rev_start, 1, &rev_stop, 1, &rev_step, 1, s));
    var w_rev_dense = m.mlx_array_new();
    defer _ = m.mlx_array_free(w_rev_dense);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&w_rev_dense, w_rev, false, s));
    var y_rev = m.mlx_array_new();
    defer _ = m.mlx_array_free(y_rev);
    var y_rev_ref = m.mlx_array_new();
    defer _ = m.mlx_array_free(y_rev_ref);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&y_rev, x_s.mlx_arr.?, w_rev, 1e-5, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&y_rev_ref, x_s.mlx_arr.?, w_rev_dense, 1e-5, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_rev));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_rev_ref));
    const rev_n: usize = @intCast(d_small.M * d_small.H);
    const rev_got: [*]const u16 = @ptrCast(m.mlx_array_data_float16(y_rev).?);
    const rev_want: [*]const u16 = @ptrCast(m.mlx_array_data_float16(y_rev_ref).?);
    try std.testing.expectEqualSlices(u16, rev_want[0..rev_n], rev_got[0..rev_n]);

    try case.finish();
}
