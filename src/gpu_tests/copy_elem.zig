//! Copy, layout and elementwise ops (embedTake, slice/concat, qs_ops_copy, cast, fill, tile, broadcast, sigmoid).
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_operands");
const common = @import("common.zig");
const handleMissingDevice = common.handleMissingDevice;
const randUniform = common.randUniform;
const GuardedOutTensor = common.GuardedOutTensor;

test "gpu: embedTake & fused embedTakeTile (Qwen4 Seg-0 hc=4) 0-ULP bit-exact" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const V: i32 = 128;
    const H: i32 = 2048;
    const M: i32 = 12;
    const HC: u32 = 4;

    const table = try arena.allocTensor(&.{ V, H }, .bfloat16);
    const ids = try arena.allocTensor(&.{M}, .int32);
    const out = try arena.allocTensor(&.{ M, @as(i32, @intCast(HC)) * H }, .bfloat16);

    var rng: u64 = 0x1111_2222_3333_4444;
    const t_slice = table.hostSlice(u16).?;
    for (t_slice) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
    const id_slice = ids.hostSlice(i32).?;
    for (id_slice, 0..) |*id, i| id.* = @intCast((i * 17 + 5) % @as(usize, @intCast(V)));

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.embedTakeTile(ctx.dev, &ctx.pipelines, &enc, table, ids, out, HC);
    enc.end();
    _ = try cb.commitAndWait();

    const o_slice = out.hostSlice(u16).?;
    for (0..@intCast(M)) |m| {
        const row: usize = @intCast(id_slice[m]);
        for (0..HC) |c| {
            for (0..@intCast(H)) |h| {
                const exp = t_slice[row * @as(usize, @intCast(H)) + h];
                const got = o_slice[(m * HC + c) * @as(usize, @intCast(H)) + h];
                try std.testing.expectEqual(exp, got);
            }
        }
    }
}

test "gpu: stridedSliceCopyBf16 & concatAxis2 0-ULP exact" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_1201 });
    defer case.deinit();

    // 1. Strided slice `[B=4, Q=7, H=64]` -> `[B*E_d=12, H=64]` starting at non-zero `q_start`, E_d=3.
    const sd = try case.dims(.{ .B = 4, .Q = 7, .E_d = 3, .H = 64 });
    const q_start: i32 = try case.offset("q_start", 1, sd.Q - sd.E_d + 1);
    const src = try case.input("src", .bfloat16, &.{ sd.B, sd.Q, sd.H }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.strided_slice_copy_bf16_contract, .src, .metal),
    });
    const dst = try case.output("dst", .bfloat16, &.{ sd.B * sd.E_d, sd.H }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.strided_slice_copy_bf16_contract, .dst, .metal),
    });

    // 2. Concat `[outer=2, a_dim=3, inner=8]` + `[outer=2, b_dim=5, inner=8]` (distinct dims + vec16).
    const cd = try case.dims(.{ .OUTER = 2, .A = 3, .B_DIM = 5, .INNER = 8 });
    const ca = try case.input("ca", .bfloat16, &.{ cd.OUTER, cd.A, cd.INNER }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.concat_axis2_contract, .a, .vec16),
    });
    const cb_t = try case.input("cb", .bfloat16, &.{ cd.OUTER, cd.B_DIM, cd.INNER }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.concat_axis2_contract, .b, .vec16),
    });
    const co = try case.output("co", .bfloat16, &.{ cd.OUTER, cd.A + cd.B_DIM, cd.INNER }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.concat_axis2_contract, .out, .vec16),
    });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.stridedSliceCopyBf16(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        src.tensor,
        dst.tensor,
        @intCast(sd.B),
        @intCast(sd.Q),
        @intCast(q_start),
        @intCast(sd.E_d),
        @intCast(sd.H),
    );
    try qs.ops.concatAxis2(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        ca.tensor,
        cb_t.tensor,
        co.tensor,
        @intCast(cd.OUTER),
        @intCast(cd.A),
        @intCast(cd.B_DIM),
        @intCast(cd.INNER),
    );
    enc.end();
    _ = try cb.commitAndWait();

    const ss = try src.logical(u16);
    const b_u: usize = @intCast(sd.B);
    const q_u: usize = @intCast(sd.Q);
    const e_u: usize = @intCast(sd.E_d);
    const h_u: usize = @intCast(sd.H);
    const qs_u: usize = @intCast(q_start);
    const want_dst = try std.testing.allocator.alloc(u16, b_u * e_u * h_u);
    defer std.testing.allocator.free(want_dst);
    for (0..b_u) |b| {
        for (0..e_u) |e| {
            for (0..h_u) |h| {
                want_dst[(b * e_u + e) * h_u + h] = ss[(b * q_u + (qs_u + e)) * h_u + h];
            }
        }
    }
    try dst.expectEqual(u16, want_dst);

    const cas = try ca.logical(u16);
    const cbs = try cb_t.logical(u16);
    const o_u: usize = @intCast(cd.OUTER);
    const a_u: usize = @intCast(cd.A);
    const bd_u: usize = @intCast(cd.B_DIM);
    const in_u: usize = @intCast(cd.INNER);
    const want_co = try std.testing.allocator.alloc(u16, o_u * (a_u + bd_u) * in_u);
    defer std.testing.allocator.free(want_co);
    for (0..o_u) |o| {
        for (0..a_u + bd_u) |ax| {
            for (0..in_u) |in_i| {
                want_co[(o * (a_u + bd_u) + ax) * in_u + in_i] = if (ax < a_u)
                    cas[(o * a_u + ax) * in_u + in_i]
                else
                    cbs[(o * bd_u + (ax - a_u)) * in_u + in_i];
            }
        }
    }
    try co.expectEqual(u16, want_co);
    try case.finish();
}

fn refSigmoidMlxBf16(bits: u16) u16 {
    const xf: f32 = qs.bf16ToF32(bits);
    const ax_u16: u16 = qs.f32ToBf16(@abs(xf));
    const ex_u16: u16 = qs.f32ToBf16(@exp(qs.bf16ToF32(ax_u16)));
    const den_u16: u16 = qs.f32ToBf16(1.0 + qs.bf16ToF32(ex_u16));
    const y_raw: f32 = 1.0 / qs.bf16ToF32(den_u16);
    // Apple Silicon Metal GPU flushes FP32 subnormals to zero (FTZ) on `1.0f / den`.
    const y_ftz: f32 = if (@abs(y_raw) < std.math.floatMin(f32)) 0.0 else y_raw;
    const y_u16: u16 = qs.f32ToBf16(y_ftz);
    return if (xf < 0.0) y_u16 else qs.f32ToBf16(1.0 - qs.bf16ToF32(y_u16));
}

test "gpu: Wave 5 sigmoid MathOrder.mlx exact across all 65,536 BF16 bit patterns" {
    defer qs.types.setMathOrder(null);
    qs.types.setMathOrder(.mlx);
    try std.testing.expect(try qs.types.isMlxMathOrder());

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const total: i32 = 65536;
    const src = try arena.allocTensor(&.{total}, .bfloat16);
    const dst1 = try arena.allocTensor(&.{total}, .bfloat16);
    const dst2 = try arena.allocTensor(&.{total}, .bfloat16);

    const src_s = src.hostSlice(u16).?;
    for (src_s, 0..) |*v, idx| v.* = @intCast(idx);

    inline for (.{ dst1, dst2 }) |dst| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.sigmoid(ctx.dev, &ctx.pipelines, &enc, src, dst);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const d1 = dst1.hostSlice(u16).?;
    const d2 = dst2.hostSlice(u16).?;
    try std.testing.expectEqualSlices(u16, d1, d2);

    var mismatches: usize = 0;
    for (0..65536) |idx| {
        const bits: u16 = @intCast(idx);
        if ((bits & 0x7fff) > 0x7f80) continue; // Exclude NaN.
        const exp = refSigmoidMlxBf16(bits);
        const got = d1[idx];
        if (got != exp) {
            if (mismatches < 8) {
                std.debug.print(
                    "[wave5-sigmoid] mismatch at bits=0x{x:0>4} (f32={d}): exp=0x{x:0>4}, got=0x{x:0>4}\n",
                    .{ bits, qs.bf16ToF32(bits), exp, got },
                );
            }
            mismatches += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), mismatches);
}

test "gpu: #667 qs_ops_copy concat2 u8/u16/u32/vec16 bit-exact + guard tail" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    // 1. qs_concat2_u8: outer=3, a_dim=2, b_dim=4, inner=5 (inner_bytes=5, scalar u8 path).
    const u8_a = try arena.allocTensor(&.{ 3, 2, 5 }, .uint8);
    const u8_b = try arena.allocTensor(&.{ 3, 4, 5 }, .uint8);
    var u8_o = try GuardedOutTensor.init(&ctx, &.{ 3, 6, 5 }, .uint8);
    defer u8_o.deinit();
    for (u8_a.hostSlice(u8).?, 0..) |*v, i| v.* = @intCast((i * 7 + 3) & 0xff);
    for (u8_b.hostSlice(u8).?, 0..) |*v, i| v.* = @intCast((i * 11 + 129) & 0xff);

    // 2. qs_concat2_u16: outer=3, a_dim=2, b_dim=3, inner=5 (inner_bytes=10, scalar u16 path).
    // Guard tail immediately after out_bytes catches u32-for-u16 width overrun.
    const u16_a = try arena.allocTensor(&.{ 3, 2, 5 }, .bfloat16);
    const u16_b = try arena.allocTensor(&.{ 3, 3, 5 }, .bfloat16);
    var u16_o = try GuardedOutTensor.init(&ctx, &.{ 3, 5, 5 }, .bfloat16);
    defer u16_o.deinit();
    for (u16_a.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x1000 + i * 13);
    for (u16_b.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x4000 + i * 17);

    // 3. qs_concat2_u32: outer=2, a_dim=3, b_dim=2, inner=3 (inner_bytes=12, scalar u32 path).
    const u32_a = try arena.allocTensor(&.{ 2, 3, 3 }, .uint32);
    const u32_b = try arena.allocTensor(&.{ 2, 2, 3 }, .uint32);
    var u32_o = try GuardedOutTensor.init(&ctx, &.{ 2, 5, 3 }, .uint32);
    defer u32_o.deinit();
    for (u32_a.hostSlice(u32).?, 0..) |*v, i| v.* = @intCast(0x1100_0000 + i * 23);
    for (u32_b.hostSlice(u32).?, 0..) |*v, i| v.* = @intCast(0x2200_0000 + i * 31);

    // 4. qs_concat2_vec16: outer=2, a_dim=2, b_dim=3, inner=24 bf16 (inner_bytes=48 -> inner_v=3,
    //    so vx=0,1,2 are all exercised and dropping vx in index math fails).
    const v16_a = try arena.allocTensor(&.{ 2, 2, 24 }, .bfloat16);
    const v16_b = try arena.allocTensor(&.{ 2, 3, 24 }, .bfloat16);
    var v16_o = try GuardedOutTensor.init(&ctx, &.{ 2, 5, 24 }, .bfloat16);
    defer v16_o.deinit();
    for (v16_a.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x3000 + i * 5);
    for (v16_b.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x6000 + i * 7);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.concatAxis2(ctx.dev, &ctx.pipelines, &enc, u8_a, u8_b, u8_o.tensor, 3, 2, 4, 5);
    try qs.ops.concatAxis2(ctx.dev, &ctx.pipelines, &enc, u16_a, u16_b, u16_o.tensor, 3, 2, 3, 5);
    try qs.ops.concatAxis2(ctx.dev, &ctx.pipelines, &enc, u32_a, u32_b, u32_o.tensor, 2, 3, 2, 3);
    try qs.ops.concatAxis2(ctx.dev, &ctx.pipelines, &enc, v16_a, v16_b, v16_o.tensor, 2, 2, 3, 24);
    enc.end();
    _ = try cb.commitAndWait();

    for (0..3) |o| {
        for (0..6) |ax| {
            for (0..5) |in_i| {
                const exp = if (ax < 2) u8_a.hostSlice(u8).?[(o * 2 + ax) * 5 + in_i] else u8_b.hostSlice(u8).?[(o * 4 + (ax - 2)) * 5 + in_i];
                try std.testing.expectEqual(exp, u8_o.tensor.hostSlice(u8).?[(o * 6 + ax) * 5 + in_i]);
            }
        }
    }
    try u8_o.expectGuardIntact();

    for (0..3) |o| {
        for (0..5) |ax| {
            for (0..5) |in_i| {
                const exp = if (ax < 2) u16_a.hostSlice(u16).?[(o * 2 + ax) * 5 + in_i] else u16_b.hostSlice(u16).?[(o * 3 + (ax - 2)) * 5 + in_i];
                try std.testing.expectEqual(exp, u16_o.tensor.hostSlice(u16).?[(o * 5 + ax) * 5 + in_i]);
            }
        }
    }
    try u16_o.expectGuardIntact();

    for (0..2) |o| {
        for (0..5) |ax| {
            for (0..3) |in_i| {
                const exp = if (ax < 3) u32_a.hostSlice(u32).?[(o * 3 + ax) * 3 + in_i] else u32_b.hostSlice(u32).?[(o * 2 + (ax - 3)) * 3 + in_i];
                try std.testing.expectEqual(exp, u32_o.tensor.hostSlice(u32).?[(o * 5 + ax) * 3 + in_i]);
            }
        }
    }
    try u32_o.expectGuardIntact();

    for (0..2) |o| {
        for (0..5) |ax| {
            for (0..24) |in_i| {
                const exp = if (ax < 2) v16_a.hostSlice(u16).?[(o * 2 + ax) * 24 + in_i] else v16_b.hostSlice(u16).?[(o * 3 + (ax - 2)) * 24 + in_i];
                try std.testing.expectEqual(exp, v16_o.tensor.hostSlice(u16).?[(o * 5 + ax) * 24 + in_i]);
            }
        }
    }
    try v16_o.expectGuardIntact();
}

test "gpu: #667 qs_ops_copy fill bf16/u32/f32 scalar and vec4/vec8/vec16 bit-exact + guard tail" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();

    var bf16_scalar = try GuardedOutTensor.init(&ctx, &.{5}, .bfloat16); // < 8 -> qs_fill_bf16
    defer bf16_scalar.deinit();
    var bf16_vec8 = try GuardedOutTensor.init(&ctx, &.{19}, .bfloat16); // >= 8, 2*8+3 -> qs_fill_bf16_vec8 (vec + tail)
    defer bf16_vec8.deinit();

    var u32_scalar = try GuardedOutTensor.init(&ctx, &.{3}, .uint32); // < 4 -> qs_fill_u32
    defer u32_scalar.deinit();
    var u32_vec4 = try GuardedOutTensor.init(&ctx, &.{13}, .uint32); // 4..63, 3*4+1 -> qs_fill_u32_vec4 (vec + tail)
    defer u32_vec4.deinit();
    var u32_vec16 = try GuardedOutTensor.init(&ctx, &.{75}, .uint32); // >= 64, 4*16+2*4+3 -> qs_fill_u32_vec16
    defer u32_vec16.deinit();

    var f32_scalar = try GuardedOutTensor.init(&ctx, &.{3}, .float32); // < 4 -> qs_fill_f32
    defer f32_scalar.deinit();
    var f32_vec4 = try GuardedOutTensor.init(&ctx, &.{15}, .float32); // 4..63, 3*4+3 -> qs_fill_f32_vec4 (vec + tail)
    defer f32_vec4.deinit();
    var f32_vec16 = try GuardedOutTensor.init(&ctx, &.{71}, .float32); // >= 64 -> qs_fill_u32_vec16 via fillF32
    defer f32_vec16.deinit();

    // Non-exact f32 values whose IEEE-754 RNE bf16 rounding differs from truncation:
    // -2.01171875 (0xc000c000: trunc 0xc000 vs RNE 0xc001) and 1.01171875 (0x3f818000: tie-to-even UP 0x3f82 vs trunc 0x3f81).
    const bf16_s_val: f32 = -2.01171875;
    const bf16_v_val: f32 = 1.01171875;
    const u32_s_val: u32 = 0xDEAD_BEEF;
    const u32_v4_val: u32 = 0xCAFE_BABE;
    const u32_v16_val: u32 = 0x1357_9BDF;
    const f32_s_val: f32 = -3.375;
    const f32_v4_val: f32 = 11.625;
    const f32_v16_val: f32 = -7.125;

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.fillBf16(ctx.dev, &ctx.pipelines, &enc, bf16_scalar.tensor, bf16_s_val);
    try qs.ops.fillBf16(ctx.dev, &ctx.pipelines, &enc, bf16_vec8.tensor, bf16_v_val);
    try qs.ops.fillU32(ctx.dev, &ctx.pipelines, &enc, u32_scalar.tensor, u32_s_val);
    try qs.ops.fillU32(ctx.dev, &ctx.pipelines, &enc, u32_vec4.tensor, u32_v4_val);
    try qs.ops.fillU32(ctx.dev, &ctx.pipelines, &enc, u32_vec16.tensor, u32_v16_val);
    try qs.ops.fillF32(ctx.dev, &ctx.pipelines, &enc, f32_scalar.tensor, f32_s_val);
    try qs.ops.fillF32(ctx.dev, &ctx.pipelines, &enc, f32_vec4.tensor, f32_v4_val);
    try qs.ops.fillF32(ctx.dev, &ctx.pipelines, &enc, f32_vec16.tensor, f32_v16_val);
    enc.end();
    _ = try cb.commitAndWait();

    for (bf16_scalar.tensor.hostSlice(u16).?) |got| try std.testing.expectEqual(qs.f32ToBf16(bf16_s_val), got);
    try bf16_scalar.expectGuardIntact();
    for (bf16_vec8.tensor.hostSlice(u16).?) |got| try std.testing.expectEqual(qs.f32ToBf16(bf16_v_val), got);
    try bf16_vec8.expectGuardIntact();

    for (u32_scalar.tensor.hostSlice(u32).?) |got| try std.testing.expectEqual(u32_s_val, got);
    try u32_scalar.expectGuardIntact();
    for (u32_vec4.tensor.hostSlice(u32).?) |got| try std.testing.expectEqual(u32_v4_val, got);
    try u32_vec4.expectGuardIntact();
    for (u32_vec16.tensor.hostSlice(u32).?) |got| try std.testing.expectEqual(u32_v16_val, got);
    try u32_vec16.expectGuardIntact();

    for (f32_scalar.tensor.hostSlice(u32).?) |got| try std.testing.expectEqual(@as(u32, @bitCast(f32_s_val)), got);
    try f32_scalar.expectGuardIntact();
    for (f32_vec4.tensor.hostSlice(u32).?) |got| try std.testing.expectEqual(@as(u32, @bitCast(f32_v4_val)), got);
    try f32_vec4.expectGuardIntact();
    for (f32_vec16.tensor.hostSlice(u32).?) |got| try std.testing.expectEqual(@as(u32, @bitCast(f32_v16_val)), got);
    try f32_vec16.expectGuardIntact();
}

test "gpu: #667 qs_ops_copy copyStrided u8/u16/u32 generic N-D bit-exact + guard tail" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    // 1. qs_copy_strided_u16: 4D reversed-axis view [2, 3, 2, 3] with strides [1, 2, 6, 12]
    //    (cannot coalesce below 4D and innermost stride != 1 -> skips vec16/bf16x4/transpose/2d/3d).
    const u16_backing = try arena.allocTensor(&.{36}, .uint16);
    for (u16_backing.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x1000 + i * 17);
    var u16_src = u16_backing;
    u16_src.ndim = 4;
    u16_src.shape = .{ 2, 3, 2, 3, 0, 0, 0, 0 };
    u16_src.strides = .{ 1, 2, 6, 12, 0, 0, 0, 0 };
    var u16_dst = try GuardedOutTensor.init(&ctx, &.{ 2, 3, 2, 3 }, .uint16);
    defer u16_dst.deinit();

    // 2. qs_copy_strided_u8: 3D non-coalescing non-contiguous view [2, 3, 5] with strides [1, 12, 2]
    //    (strides[1]=12 != strides[2]*shape[2]=10, so all 3 dims stay distinct; skips vec16).
    const u8_backing = try arena.allocTensor(&.{36}, .uint8);
    for (u8_backing.hostSlice(u8).?, 0..) |*v, i| v.* = @intCast((i * 29 + 7) & 0xff);
    var u8_src = u8_backing;
    u8_src.ndim = 3;
    u8_src.shape = .{ 2, 3, 5, 0, 0, 0, 0, 0 };
    u8_src.strides = .{ 1, 12, 2, 0, 0, 0, 0, 0 };
    var u8_dst = try GuardedOutTensor.init(&ctx, &.{ 2, 3, 5 }, .uint8);
    defer u8_dst.deinit();

    // 3. qs_copy_strided_u32: 3D non-coalescing non-contiguous view [2, 3, 5] with strides [1, 12, 2].
    const u32_backing = try arena.allocTensor(&.{36}, .uint32);
    for (u32_backing.hostSlice(u32).?, 0..) |*v, i| v.* = @intCast(0x2000_0000 + i * 97);
    var u32_src = u32_backing;
    u32_src.ndim = 3;
    u32_src.shape = .{ 2, 3, 5, 0, 0, 0, 0, 0 };
    u32_src.strides = .{ 1, 12, 2, 0, 0, 0, 0, 0 };
    var u32_dst = try GuardedOutTensor.init(&ctx, &.{ 2, 3, 5 }, .uint32);
    defer u32_dst.deinit();

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, u16_src, u16_dst.tensor);
    try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, u8_src, u8_dst.tensor);
    try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, u32_src, u32_dst.tensor);
    enc.end();
    _ = try cb.commitAndWait();

    const u16_s = u16_backing.hostSlice(u16).?;
    const u16_d = u16_dst.tensor.hostSlice(u16).?;
    var idx16: usize = 0;
    for (0..2) |d0| {
        for (0..3) |d1| {
            for (0..2) |d2| {
                for (0..3) |d3| {
                    const off = d0 * 1 + d1 * 2 + d2 * 6 + d3 * 12;
                    try std.testing.expectEqual(u16_s[off], u16_d[idx16]);
                    idx16 += 1;
                }
            }
        }
    }
    try u16_dst.expectGuardIntact();

    const u8_s = u8_backing.hostSlice(u8).?;
    const u8_d = u8_dst.tensor.hostSlice(u8).?;
    const u32_s = u32_backing.hostSlice(u32).?;
    const u32_d = u32_dst.tensor.hostSlice(u32).?;
    var idx3d: usize = 0;
    for (0..2) |d0| {
        for (0..3) |d1| {
            for (0..5) |d2| {
                const off = d0 * 1 + d1 * 12 + d2 * 2;
                try std.testing.expectEqual(u8_s[off], u8_d[idx3d]);
                try std.testing.expectEqual(u32_s[off], u32_d[idx3d]);
                idx3d += 1;
            }
        }
    }
    try u8_dst.expectGuardIntact();
    try u32_dst.expectGuardIntact();
}

test "gpu: #667 qs_ops_copy cast all 7 dtype pairs bit-exact + guard tail" {
    // Reference semantics: exact IEEE-754 RNE for integer/float -> f32/bf16 and truncation toward
    // zero for finite in-range f32/bf16 -> i32 (matching Metal/MLX on all tested inputs).
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    // 1. qs_cast_u32_to_u32 (int32 -> uint32 and uint32 -> int32).
    const u32_vals = [_]u32{ 0, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 0x1234_5678 };
    const i32_as_src = try arena.allocTensor(&.{u32_vals.len}, .int32);
    @memcpy(i32_as_src.hostSlice(u32).?, &u32_vals);
    var u32_from_i32 = try GuardedOutTensor.init(&ctx, &.{u32_vals.len}, .uint32);
    defer u32_from_i32.deinit();
    const u32_as_src = try arena.allocTensor(&.{u32_vals.len}, .uint32);
    @memcpy(u32_as_src.hostSlice(u32).?, &u32_vals);
    var i32_from_u32 = try GuardedOutTensor.init(&ctx, &.{u32_vals.len}, .int32);
    defer i32_from_u32.deinit();

    // 2. qs_cast_i32_to_f32 (includes 2^24+1 tie-down and 2^24+3=16_777_219 tie-up under RNE).
    const i32_f32_vals = [_]i32{ -16_777_219, -16_777_217, -16_777_216, -42, -1, 0, 1, 42, 16_777_216, 16_777_217, 16_777_219, 2_147_483_520 };
    const i32_src_f = try arena.allocTensor(&.{i32_f32_vals.len}, .int32);
    @memcpy(i32_src_f.hostSlice(i32).?, &i32_f32_vals);
    var f32_from_i32 = try GuardedOutTensor.init(&ctx, &.{i32_f32_vals.len}, .float32);
    defer f32_from_i32.deinit();

    // 3. qs_cast_f32_to_i32 (truncation toward zero) and qs_cast_f32_to_bf16 (includes 1.01171875 RNE tie-up).
    const f32_i32_vals = [_]f32{ -123.75, -1.9, -0.5, -0.0, 0.0, 0.9, 1.01171875, 1.1, 42.75, 1_000_000.0 };
    const f32_src_i = try arena.allocTensor(&.{f32_i32_vals.len}, .float32);
    @memcpy(f32_src_i.hostSlice(f32).?, &f32_i32_vals);
    var i32_from_f32 = try GuardedOutTensor.init(&ctx, &.{f32_i32_vals.len}, .int32);
    defer i32_from_f32.deinit();

    // 4. qs_cast_i32_to_bf16 (RNE rounding ties: 257 ties down, 259/-259/511/16_777_215 round up vs truncation).
    const i32_bf_vals = [_]i32{ -1024, -259, -257, -256, -13, -1, 0, 1, 13, 255, 256, 257, 258, 259, 511, 1024, 65536, 16_777_215 };
    const i32_src_bf = try arena.allocTensor(&.{i32_bf_vals.len}, .int32);
    @memcpy(i32_src_bf.hostSlice(i32).?, &i32_bf_vals);
    var bf16_from_i32 = try GuardedOutTensor.init(&ctx, &.{i32_bf_vals.len}, .bfloat16);
    defer bf16_from_i32.deinit();

    // 5. qs_cast_bf16_to_i32 (truncation toward zero).
    const bf_i32_floats = [_]f32{ -128.0, -3.5, -0.5, -0.0, 0.0, 0.75, 1.5, 42.0, 1024.0 };
    const bf_src_i = try arena.allocTensor(&.{bf_i32_floats.len}, .bfloat16);
    for (bf_i32_floats, 0..) |fv, i| bf_src_i.hostSlice(u16).?[i] = qs.f32ToBf16(fv);
    var i32_from_bf16 = try GuardedOutTensor.init(&ctx, &.{bf_i32_floats.len}, .int32);
    defer i32_from_bf16.deinit();

    // 6 & 7. qs_cast_bf16_to_f32 and qs_cast_f32_to_bf16.
    var f32_from_bf16 = try GuardedOutTensor.init(&ctx, &.{bf_i32_floats.len}, .float32);
    defer f32_from_bf16.deinit();
    var bf16_from_f32 = try GuardedOutTensor.init(&ctx, &.{f32_i32_vals.len}, .bfloat16);
    defer bf16_from_f32.deinit();

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, i32_as_src, u32_from_i32.tensor);
    try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, u32_as_src, i32_from_u32.tensor);
    try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, i32_src_f, f32_from_i32.tensor);
    try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, f32_src_i, i32_from_f32.tensor);
    try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, i32_src_bf, bf16_from_i32.tensor);
    try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, bf_src_i, i32_from_bf16.tensor);
    try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, bf_src_i, f32_from_bf16.tensor);
    try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, f32_src_i, bf16_from_f32.tensor);
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqualSlices(u32, &u32_vals, u32_from_i32.tensor.hostSlice(u32).?);
    try u32_from_i32.expectGuardIntact();
    try std.testing.expectEqualSlices(u32, &u32_vals, i32_from_u32.tensor.hostSlice(u32).?);
    try i32_from_u32.expectGuardIntact();

    for (i32_f32_vals, 0..) |iv, i| {
        const exp: f32 = @floatFromInt(iv);
        try std.testing.expectEqual(@as(u32, @bitCast(exp)), f32_from_i32.tensor.hostSlice(u32).?[i]);
    }
    try f32_from_i32.expectGuardIntact();

    for (f32_i32_vals, 0..) |fv, i| {
        const exp: i32 = @intFromFloat(fv);
        try std.testing.expectEqual(exp, i32_from_f32.tensor.hostSlice(i32).?[i]);
    }
    try i32_from_f32.expectGuardIntact();

    for (i32_bf_vals, 0..) |iv, i| {
        const exp = qs.f32ToBf16(@floatFromInt(iv));
        try std.testing.expectEqual(exp, bf16_from_i32.tensor.hostSlice(u16).?[i]);
    }
    try bf16_from_i32.expectGuardIntact();

    for (bf_i32_floats, 0..) |_, i| {
        const bf = bf_src_i.hostSlice(u16).?[i];
        const exp_f = qs.bf16ToF32(bf);
        const exp_i: i32 = @intFromFloat(exp_f);
        try std.testing.expectEqual(exp_i, i32_from_bf16.tensor.hostSlice(i32).?[i]);
        try std.testing.expectEqual(@as(u32, @bitCast(exp_f)), f32_from_bf16.tensor.hostSlice(u32).?[i]);
    }
    try i32_from_bf16.expectGuardIntact();
    try f32_from_bf16.expectGuardIntact();

    for (f32_i32_vals, 0..) |fv, i| {
        try std.testing.expectEqual(qs.f32ToBf16(fv), bf16_from_f32.tensor.hostSlice(u16).?[i]);
    }
    try bf16_from_f32.expectGuardIntact();
}

test "gpu: #667 qs_ops_copy takeAxisVec16Bf16 negative wrap and int32/uint32 OOB clamp bit-exact" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const V: usize = 5;
    const D: usize = 32; // multiple of 16 -> 2 x uint4 per row
    const table = try arena.allocTensor(&.{ V, D }, .bfloat16);
    const tbl = table.hostSlice(u16).?;
    for (0..V) |r| {
        for (0..D) |c| {
            tbl[r * D + c] = @intCast(0x3800 + r * 64 + c);
        }
    }

    const i32_ids_vals = [_]i32{ 0, 2, 4, -1, -5, -6, -99, 5, 100 };
    const i32_exp_rows = [_]usize{ 0, 2, 4, 4, 0, 0, 0, 0, 0 };
    const i32_ids = try arena.allocTensor(&.{i32_ids_vals.len}, .int32);
    @memcpy(i32_ids.hostSlice(i32).?, &i32_ids_vals);
    var i32_out = try GuardedOutTensor.init(&ctx, &.{ i32_ids_vals.len, D }, .bfloat16);
    defer i32_out.deinit();

    const u32_ids_vals = [_]u32{ 4, 1, 0, 5, 99, 0xFFFF_FFFF };
    const u32_exp_rows = [_]usize{ 4, 1, 0, 0, 0, 0 };
    const u32_ids = try arena.allocTensor(&.{u32_ids_vals.len}, .uint32);
    @memcpy(u32_ids.hostSlice(u32).?, &u32_ids_vals);
    var u32_out = try GuardedOutTensor.init(&ctx, &.{ u32_ids_vals.len, D }, .bfloat16);
    defer u32_out.deinit();

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.takeAxisVec16Bf16(ctx.dev, &ctx.pipelines, &enc, table, i32_ids, i32_out.tensor);
    try qs.ops.takeAxisVec16Bf16(ctx.dev, &ctx.pipelines, &enc, table, u32_ids, u32_out.tensor);
    enc.end();
    _ = try cb.commitAndWait();

    const i32_got = i32_out.tensor.hostSlice(u16).?;
    for (i32_exp_rows, 0..) |exp_r, m| {
        try std.testing.expectEqualSlices(u16, tbl[exp_r * D .. (exp_r + 1) * D], i32_got[m * D .. (m + 1) * D]);
    }
    try i32_out.expectGuardIntact();

    const u32_got = u32_out.tensor.hostSlice(u16).?;
    for (u32_exp_rows, 0..) |exp_r, m| {
        try std.testing.expectEqualSlices(u16, tbl[exp_r * D .. (exp_r + 1) * D], u32_got[m * D .. (m + 1) * D]);
    }
    try u32_out.expectGuardIntact();
}

test "gpu: restored ops.tileBf16 and ops.elemwiseBroadcast (bf16 + f32 broadcast)" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var arena = try ctx.createArena(1024 * 1024);
    defer arena.deinit();

    // 1. ops.tileBf16 (qs_tile_bf16): outer=2, inner=4, reps=3 -> [2, 3, 4] (24 elements)
    {
        const outer: u32 = 2;
        const inner: u32 = 4;
        const reps: u32 = 3;
        const src_t = try arena.allocTensor(&.{ @intCast(outer), @intCast(inner) }, .bfloat16);
        const dst_t = try arena.allocTensor(&.{ @intCast(outer), @intCast(reps), @intCast(inner) }, .bfloat16);

        const src_host = src_t.hostSlice(u16).?;
        for (src_host, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt(i + 1)) * 0.5);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.tileBf16(ctx.dev, &ctx.pipelines, &enc, src_t, dst_t, outer, inner, reps);
        enc.end();
        _ = try cb.commitAndWait();

        const dst_host = dst_t.hostSlice(u16).?;
        for (0..outer) |o| {
            for (0..reps) |r| {
                for (0..inner) |k| {
                    try std.testing.expectEqual(src_host[o * inner + k], dst_host[(o * reps + r) * inner + k]);
                }
            }
        }
    }

    // 2. ops.elemwiseBroadcast (qs_elemwise_bcast_bf16): [3, 4] op [1, 4] across all ElemOp variants
    {
        const a_t = try arena.allocTensor(&.{ 3, 4 }, .bfloat16);
        const b_t = try arena.allocTensor(&.{ 1, 4 }, .bfloat16);
        const out_t = try arena.allocTensor(&.{ 3, 4 }, .bfloat16);

        const a_h = a_t.hostSlice(u16).?;
        const b_h = b_t.hostSlice(u16).?;
        for (a_h, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt(i + 1)) * 0.25);
        for (b_h, 0..) |*v, j| v.* = qs.f32ToBf16(@as(f32, @floatFromInt(j + 1)) * 0.5);

        for ([_]qs.ops.ElemOp{ .add, .mul, .sub, .div, .silu_mul }) |op| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_t, b_t, out_t, op);
            enc.end();
            _ = try cb.commitAndWait();

            const out_h = out_t.hostSlice(u16).?;
            for (0..3) |r| {
                for (0..4) |c| {
                    const fa = qs.bf16ToF32(a_h[r * 4 + c]);
                    const fb = qs.bf16ToF32(b_h[c]);
                    const ref_f: f32 = switch (op) {
                        .add => fa + fb,
                        .mul => fa * fb,
                        .sub => fa - fb,
                        .div => fa / fb,
                        .silu_mul => (fa / (1.0 + @exp(-fa))) * fb,
                    };
                    const got = qs.bf16ToF32(out_h[r * 4 + c]);
                    try std.testing.expect(@abs(got - qs.bf16ToF32(qs.f32ToBf16(ref_f))) <= 2e-2);
                }
            }
        }
    }

    // 3. ops.elemwiseBroadcast (qs_elemwise_bcast_f32): [3, 4] op [3, 1] across all ElemOp variants
    {
        const a_t = try arena.allocTensor(&.{ 3, 4 }, .float32);
        const b_t = try arena.allocTensor(&.{ 3, 1 }, .float32);
        const out_t = try arena.allocTensor(&.{ 3, 4 }, .float32);

        const a_h = a_t.hostSlice(f32).?;
        const b_h = b_t.hostSlice(f32).?;
        for (a_h, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i + 1)) * 0.5;
        for (b_h, 0..) |*v, r| v.* = @as(f32, @floatFromInt(r + 1)) * 2.0;

        for ([_]qs.ops.ElemOp{ .add, .mul, .sub, .div, .silu_mul }) |op| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_t, b_t, out_t, op);
            enc.end();
            _ = try cb.commitAndWait();

            const out_h = out_t.hostSlice(f32).?;
            for (0..3) |r| {
                for (0..4) |c| {
                    const fa = a_h[r * 4 + c];
                    const fb = b_h[r];
                    const ref_f: f32 = switch (op) {
                        .add => fa + fb,
                        .mul => fa * fb,
                        .sub => fa - fb,
                        .div => fa / fb,
                        .silu_mul => (fa / (1.0 + @exp(-fa))) * fb,
                    };
                    try std.testing.expect(@abs(out_h[r * 4 + c] - ref_f) <= 1e-5);
                }
            }
        }
    }
}

fn refSafeSigmoidF32(x: f32) f32 {
    if (x >= 0.0) return 1.0 / (1.0 + @exp(-x));
    const ex = @exp(x);
    return ex / (1.0 + ex);
}

fn layoutUlpDiffF32(a: f32, b: f32) u32 {
    if (std.math.isNan(a) or std.math.isNan(b)) return std.math.maxInt(u32);
    const ua: u32 = @bitCast(a);
    const ub: u32 = @bitCast(b);
    const oa: u32 = if ((ua & 0x8000_0000) != 0) ~ua else (ua | 0x8000_0000);
    const ob: u32 = if ((ub & 0x8000_0000) != 0) ~ub else (ub | 0x8000_0000);
    return if (oa >= ob) oa - ob else ob - oa;
}

test "gpu: #667 qs_ops_layout sigmoid fast_lossless (bf16 + f32) exact + guard tail" {
    defer qs.types.setMathOrder(null);

    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const vals = [_]f32{ -100.0, -10.0, -3.5, -1.25, -0.5, -0.0, 0.0, 0.5, 1.25, 3.5, 10.0, 100.0 };
    const f32_src = try arena.allocTensor(&.{vals.len}, .float32);
    @memcpy(f32_src.hostSlice(f32).?, &vals);
    const bf16_src = try arena.allocTensor(&.{vals.len}, .bfloat16);
    for (vals, 0..) |v, i| bf16_src.hostSlice(u16).?[i] = qs.f32ToBf16(v);

    var bf16_fl = try GuardedOutTensor.init(&ctx, &.{vals.len}, .bfloat16);
    defer bf16_fl.deinit();
    var f32_fl = try GuardedOutTensor.init(&ctx, &.{vals.len}, .float32);
    defer f32_fl.deinit();

    qs.types.setMathOrder(.fast_lossless);
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.sigmoid(ctx.dev, &ctx.pipelines, &enc, bf16_src, bf16_fl.tensor);
    try qs.ops.sigmoid(ctx.dev, &ctx.pipelines, &enc, f32_src, f32_fl.tensor);
    enc.end();
    _ = try cb.commitAndWait();

    for (vals, 0..) |v, i| {
        const bf_in = bf16_src.hostSlice(u16).?[i];
        try std.testing.expectEqual(qs.f32ToBf16(refSafeSigmoidF32(qs.bf16ToF32(bf_in))), bf16_fl.tensor.hostSlice(u16).?[i]);

        const got_fl = f32_fl.tensor.hostSlice(f32).?[i];
        if (v <= -88.0) {
            // Metal flushes subnormal exp(-100) to 0.0; verify exact finite zero (no NaN/Inf).
            try std.testing.expectEqual(@as(f32, 0.0), got_fl);
        } else if (v >= 88.0) {
            try std.testing.expectEqual(@as(f32, 1.0), got_fl);
        } else {
            // qs_sigmoid_f32 compiles with `.precise` (src/ops.zig), using `metal::exp` (<= 3 f32 ULP vs CPU libm `@exp`).
            const want = refSafeSigmoidF32(v);
            const ulp = layoutUlpDiffF32(want, got_fl);
            if (ulp > 3) {
                std.debug.print("sigmoid fast f32 idx={d} x={d} got={d} (0x{x:0>8}) want={d} (0x{x:0>8}) ulp={d}\n", .{ i, v, got_fl, @as(u32, @bitCast(got_fl)), want, @as(u32, @bitCast(want)), ulp });
                return error.TestExpectedEqual;
            }
        }
    }
    try bf16_fl.expectGuardIntact();
    try f32_fl.expectGuardIntact();
}

test "gpu: #667 qs_ops_layout elemwiseBroadcast 3D asymmetric bf16/f32 bit-exact + guard tail" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    // Asymmetric 3D broadcast: a [2, 1, 5] sub b [1, 3, 5] -> out [2, 3, 5].
    // Exact multiples of 0.25 give 0-ULP bit-exact results for both bf16 and f32 and kill
    // a_strides/b_strides swap mutants in qs_elemwise_bcast_{bf16,f32}.
    const a_bf = try arena.allocTensor(&.{ 2, 1, 5 }, .bfloat16);
    const b_bf = try arena.allocTensor(&.{ 1, 3, 5 }, .bfloat16);
    const a_f32 = try arena.allocTensor(&.{ 2, 1, 5 }, .float32);
    const b_f32 = try arena.allocTensor(&.{ 1, 3, 5 }, .float32);

    for (0..10) |i| {
        const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i)) + 1)) * 0.5;
        a_bf.hostSlice(u16).?[i] = qs.f32ToBf16(v);
        a_f32.hostSlice(f32).?[i] = v;
    }
    for (0..15) |i| {
        const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i)) * 3 - 20)) * 0.25;
        b_bf.hostSlice(u16).?[i] = qs.f32ToBf16(v);
        b_f32.hostSlice(f32).?[i] = v;
    }

    var out_bf = try GuardedOutTensor.init(&ctx, &.{ 2, 3, 5 }, .bfloat16);
    defer out_bf.deinit();
    var out_f32 = try GuardedOutTensor.init(&ctx, &.{ 2, 3, 5 }, .float32);
    defer out_f32.deinit();

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_bf, b_bf, out_bf.tensor, .sub);
    try qs.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_f32, b_f32, out_f32.tensor, .sub);
    enc.end();
    _ = try cb.commitAndWait();

    const got_bf = out_bf.tensor.hostSlice(u16).?;
    const got_f32 = out_f32.tensor.hostSlice(f32).?;
    for (0..2) |d0| {
        for (0..3) |d1| {
            for (0..5) |d2| {
                const idx = (d0 * 3 + d1) * 5 + d2;
                const fa_bf = qs.bf16ToF32(a_bf.hostSlice(u16).?[d0 * 5 + d2]);
                const fb_bf = qs.bf16ToF32(b_bf.hostSlice(u16).?[d1 * 5 + d2]);
                try std.testing.expectEqual(qs.f32ToBf16(fa_bf - fb_bf), got_bf[idx]);

                const fa_f = a_f32.hostSlice(f32).?[d0 * 5 + d2];
                const fb_f = b_f32.hostSlice(f32).?[d1 * 5 + d2];
                try std.testing.expectEqual(@as(u32, @bitCast(fa_f - fb_f)), @as(u32, @bitCast(got_f32[idx])));
            }
        }
    }
    try out_bf.expectGuardIntact();
    try out_f32.expectGuardIntact();
}

test "gpu: #667 qs_ops_layout sliceUpdate scalar u8/u16/u32 bit-exact + guard tail" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x7690_0001 });
    defer case.deinit();

    // Distinct non-degenerate dims; U2=3 keeps inner_bytes in {3, 6, 12} (< 16) -> scalar route.
    const d = try case.dims(.{ .D0 = 5, .D1 = 7, .D2 = 9, .U0 = 2, .U1 = 4, .U2 = 3 });
    const u8_starts = [_]i32{
        try case.offset("u8_s0", 1, d.D0 - d.U0 + 1),
        try case.offset("u8_s1", 1, d.D1 - d.U1 + 1),
        try case.offset("u8_s2", 1, d.D2 - d.U2 + 1),
    };
    const u16_starts = [_]i32{
        try case.offset("u16_s0", 1, d.D0 - d.U0 + 1),
        try case.offset("u16_s1", 1, d.D1 - d.U1 + 1),
        try case.offset("u16_s2", 1, d.D2 - d.U2 + 1),
    };
    const u32_starts = [_]i32{
        try case.offset("u32_s0", 1, d.D0 - d.U0 + 1),
        try case.offset("u32_s1", 1, d.D1 - d.U1 + 1),
        try case.offset("u32_s2", 1, d.D2 - d.U2 + 1),
    };

    const dst_layout = test_operands.LayoutSpec.fromContract(qs.ops.slice_update_contract, .dst, .scalar);
    const upd_layout = test_operands.LayoutSpec.fromContract(qs.ops.slice_update_contract, .update, .scalar);

    // 1. qs_slice_update_u8 (strided dst & update, non-zero offsets & starts)
    const u8_dst = try case.inout("u8_dst", .uint8, &.{ d.D0, d.D1, d.D2 }, .{ .layout = dst_layout });
    const u8_upd = try case.input("u8_upd", .uint8, &.{ d.U0, d.U1, d.U2 }, .{ .layout = upd_layout });
    const u8_init = try u8_dst.logical(u8);
    const u8_upd_l = try u8_upd.logical(u8);

    // 2. qs_slice_update_u16 (strided dst & update, non-zero offsets & starts)
    const u16_dst = try case.inout("u16_dst", .uint16, &.{ d.D0, d.D1, d.D2 }, .{ .layout = dst_layout });
    const u16_upd = try case.input("u16_upd", .uint16, &.{ d.U0, d.U1, d.U2 }, .{ .layout = upd_layout });
    const u16_init = try u16_dst.logical(u16);
    const u16_upd_l = try u16_upd.logical(u16);

    // 3. qs_slice_update_u32 (strided dst & update, non-zero offsets & starts)
    const u32_dst = try case.inout("u32_dst", .uint32, &.{ d.D0, d.D1, d.D2 }, .{ .layout = dst_layout });
    const u32_upd = try case.input("u32_upd", .uint32, &.{ d.U0, d.U1, d.U2 }, .{ .layout = upd_layout });
    const u32_init = try u32_dst.logical(u32);
    const u32_upd_l = try u32_upd.logical(u32);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.sliceUpdate(ctx.dev, &ctx.pipelines, &enc, u8_dst.tensor, u8_upd.tensor, &u8_starts);
    try qs.ops.sliceUpdate(ctx.dev, &ctx.pipelines, &enc, u16_dst.tensor, u16_upd.tensor, &u16_starts);
    try qs.ops.sliceUpdate(ctx.dev, &ctx.pipelines, &enc, u32_dst.tensor, u32_upd.tensor, &u32_starts);
    enc.end();
    _ = try cb.commitAndWait();

    const D1: usize = @intCast(d.D1);
    const D2: usize = @intCast(d.D2);
    const U0: usize = @intCast(d.U0);
    const U1: usize = @intCast(d.U1);
    const U2: usize = @intCast(d.U2);

    const want_u8 = try std.testing.allocator.dupe(u8, u8_init);
    defer std.testing.allocator.free(want_u8);
    const want_u16 = try std.testing.allocator.dupe(u16, u16_init);
    defer std.testing.allocator.free(want_u16);
    const want_u32 = try std.testing.allocator.dupe(u32, u32_init);
    defer std.testing.allocator.free(want_u32);

    for (0..U0) |a0| {
        for (0..U1) |a1| {
            for (0..U2) |a2| {
                const src_i = (a0 * U1 + a1) * U2 + a2;
                const d_u8 = ((@as(usize, @intCast(u8_starts[0])) + a0) * D1 + (@as(usize, @intCast(u8_starts[1])) + a1)) * D2 + (@as(usize, @intCast(u8_starts[2])) + a2);
                const d_u16 = ((@as(usize, @intCast(u16_starts[0])) + a0) * D1 + (@as(usize, @intCast(u16_starts[1])) + a1)) * D2 + (@as(usize, @intCast(u16_starts[2])) + a2);
                const d_u32 = ((@as(usize, @intCast(u32_starts[0])) + a0) * D1 + (@as(usize, @intCast(u32_starts[1])) + a1)) * D2 + (@as(usize, @intCast(u32_starts[2])) + a2);
                want_u8[d_u8] = u8_upd_l[src_i];
                want_u16[d_u16] = u16_upd_l[src_i];
                want_u32[d_u32] = u32_upd_l[src_i];
            }
        }
    }

    try u8_dst.expectEqual(u8, want_u8);
    try u16_dst.expectEqual(u16, want_u16);
    try u32_dst.expectEqual(u32, want_u32);
    try case.finish();
}

test "gpu: #667 qs_ops_layout concatAxis 3-way concat_place u8/u16/u32/vec16 bit-exact + guard tail" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_1301 });
    defer case.deinit();

    // 3 inputs forces concat_place_* (inputs.len == 2 routes to concatAxis2); all dims >= 2 and pairwise distinct.
    const d = try case.dims(.{ .O = 2, .A0 = 3, .A1 = 4, .A2 = 5, .IN_S = 7, .IN_V = 8 });
    const sum_a = d.A0 + d.A1 + d.A2; // 12
    const out_place = test_operands.LayoutSpec.fromContract(qs.ops.concat_axis_contract, .out, .place);

    // 1. qs_concat_place_u8: [2,3,7] + [2,4,7] + [2,5,7] along axis=1.
    //    `concat_axis_contract` covers `out`; variadic `inputs` are row-contiguous without per-input arg contracts.
    const u8_0 = try case.input("u8_0", .uint8, &.{ d.O, d.A0, d.IN_S }, .{ .layout = .packed_no_contract });
    const u8_1 = try case.input("u8_1", .uint8, &.{ d.O, d.A1, d.IN_S }, .{ .layout = .packed_no_contract });
    const u8_2 = try case.input("u8_2", .uint8, &.{ d.O, d.A2, d.IN_S }, .{ .layout = .packed_no_contract });
    const u8_o = try case.output("u8_o", .uint8, &.{ d.O, sum_a, d.IN_S }, .{ .layout = out_place });

    // 2. qs_concat_place_u16: [2,3,7] + [2,4,7] + [2,5,7] bf16 along axis=1.
    const u16_0 = try case.input("u16_0", .bfloat16, &.{ d.O, d.A0, d.IN_S }, .{ .layout = .packed_no_contract });
    const u16_1 = try case.input("u16_1", .bfloat16, &.{ d.O, d.A1, d.IN_S }, .{ .layout = .packed_no_contract });
    const u16_2 = try case.input("u16_2", .bfloat16, &.{ d.O, d.A2, d.IN_S }, .{ .layout = .packed_no_contract });
    const u16_o = try case.output("u16_o", .bfloat16, &.{ d.O, sum_a, d.IN_S }, .{ .layout = out_place });

    // 3. qs_concat_place_u32: [2,3,7] + [2,4,7] + [2,5,7] u32 along axis=1 (inner_bytes=28 -> scalar).
    const u32_0 = try case.input("u32_0", .uint32, &.{ d.O, d.A0, d.IN_S }, .{ .layout = .packed_no_contract });
    const u32_1 = try case.input("u32_1", .uint32, &.{ d.O, d.A1, d.IN_S }, .{ .layout = .packed_no_contract });
    const u32_2 = try case.input("u32_2", .uint32, &.{ d.O, d.A2, d.IN_S }, .{ .layout = .packed_no_contract });
    const u32_o = try case.output("u32_o", .uint32, &.{ d.O, sum_a, d.IN_S }, .{ .layout = out_place });

    // 4. qs_concat_place_vec16: [2,3,8] + [2,4,8] + [2,5,8] bf16 along axis=1 (inner_bytes=16 -> vec16).
    const v16_0 = try case.input("v16_0", .bfloat16, &.{ d.O, d.A0, d.IN_V }, .{ .layout = .packed_no_contract });
    const v16_1 = try case.input("v16_1", .bfloat16, &.{ d.O, d.A1, d.IN_V }, .{ .layout = .packed_no_contract });
    const v16_2 = try case.input("v16_2", .bfloat16, &.{ d.O, d.A2, d.IN_V }, .{ .layout = .packed_no_contract });
    const v16_o = try case.output("v16_o", .bfloat16, &.{ d.O, sum_a, d.IN_V }, .{ .layout = out_place });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.concatAxis(ctx.dev, &ctx.pipelines, &enc, &.{ u8_0.tensor, u8_1.tensor, u8_2.tensor }, u8_o.tensor, 1);
    try qs.ops.concatAxis(ctx.dev, &ctx.pipelines, &enc, &.{ u16_0.tensor, u16_1.tensor, u16_2.tensor }, u16_o.tensor, 1);
    try qs.ops.concatAxis(ctx.dev, &ctx.pipelines, &enc, &.{ u32_0.tensor, u32_1.tensor, u32_2.tensor }, u32_o.tensor, 1);
    try qs.ops.concatAxis(ctx.dev, &ctx.pipelines, &enc, &.{ v16_0.tensor, v16_1.tensor, v16_2.tensor }, v16_o.tensor, 1);
    enc.end();
    _ = try cb.commitAndWait();

    const o_u: usize = @intCast(d.O);
    const a0_u: usize = @intCast(d.A0);
    const a1_u: usize = @intCast(d.A1);
    const a2_u: usize = @intCast(d.A2);
    const sa_u: usize = @intCast(sum_a);
    const ins_u: usize = @intCast(d.IN_S);
    const inv_u: usize = @intCast(d.IN_V);

    const w_u8 = try std.testing.allocator.alloc(u8, o_u * sa_u * ins_u);
    defer std.testing.allocator.free(w_u8);
    const w_u16 = try std.testing.allocator.alloc(u16, o_u * sa_u * ins_u);
    defer std.testing.allocator.free(w_u16);
    const w_u32 = try std.testing.allocator.alloc(u32, o_u * sa_u * ins_u);
    defer std.testing.allocator.free(w_u32);
    const w_v16 = try std.testing.allocator.alloc(u16, o_u * sa_u * inv_u);
    defer std.testing.allocator.free(w_v16);

    const s_u8_0 = try u8_0.logical(u8);
    const s_u8_1 = try u8_1.logical(u8);
    const s_u8_2 = try u8_2.logical(u8);
    const s_u16_0 = try u16_0.logical(u16);
    const s_u16_1 = try u16_1.logical(u16);
    const s_u16_2 = try u16_2.logical(u16);
    const s_u32_0 = try u32_0.logical(u32);
    const s_u32_1 = try u32_1.logical(u32);
    const s_u32_2 = try u32_2.logical(u32);
    const s_v16_0 = try v16_0.logical(u16);
    const s_v16_1 = try v16_1.logical(u16);
    const s_v16_2 = try v16_2.logical(u16);

    for (0..o_u) |o| {
        for (0..sa_u) |ax| {
            for (0..ins_u) |k| {
                const dst_i = (o * sa_u + ax) * ins_u + k;
                if (ax < a0_u) {
                    const si = (o * a0_u + ax) * ins_u + k;
                    w_u8[dst_i] = s_u8_0[si];
                    w_u16[dst_i] = s_u16_0[si];
                    w_u32[dst_i] = s_u32_0[si];
                } else if (ax < a0_u + a1_u) {
                    const si = (o * a1_u + (ax - a0_u)) * ins_u + k;
                    w_u8[dst_i] = s_u8_1[si];
                    w_u16[dst_i] = s_u16_1[si];
                    w_u32[dst_i] = s_u32_1[si];
                } else {
                    const si = (o * a2_u + (ax - a0_u - a1_u)) * ins_u + k;
                    w_u8[dst_i] = s_u8_2[si];
                    w_u16[dst_i] = s_u16_2[si];
                    w_u32[dst_i] = s_u32_2[si];
                }
            }
            for (0..inv_u) |k| {
                const dst_i = (o * sa_u + ax) * inv_u + k;
                w_v16[dst_i] = if (ax < a0_u)
                    s_v16_0[(o * a0_u + ax) * inv_u + k]
                else if (ax < a0_u + a1_u)
                    s_v16_1[(o * a1_u + (ax - a0_u)) * inv_u + k]
                else
                    s_v16_2[(o * a2_u + (ax - a0_u - a1_u)) * inv_u + k];
            }
        }
    }
    try u8_o.expectEqual(u8, w_u8);
    try u16_o.expectEqual(u16, w_u16);
    try u32_o.expectEqual(u32, w_u32);
    try v16_o.expectEqual(u16, w_v16);
    try case.finish();
}

test "gpu: #667 qs_ops_layout copyStrided bf16x4/nd_vec16/transpose_tiled/2d_u16/3d_u16 bit-exact + guard tail" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    // 1. qs_copy_strided_nd_vec16: 3D bf16 [2, 3, 8] with swapped outer strides [8, 16, 1]
    //    (row_bytes=16, collapsible_2d=false; shape 2!=3 vs strides 8!=16 kills shape-for-stride mutant).
    const ndv16_backing = try arena.allocTensor(&.{ 3, 2, 8 }, .bfloat16);
    for (ndv16_backing.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x1000 + i * 3);
    var ndv16_src = ndv16_backing;
    ndv16_src.ndim = 3;
    ndv16_src.shape = .{ 2, 3, 8, 0, 0, 0, 0, 0 };
    ndv16_src.strides = .{ 8, 16, 1, 0, 0, 0, 0, 0 };
    var ndv16_dst = try GuardedOutTensor.init(&ctx, &.{ 2, 3, 8 }, .bfloat16);
    defer ndv16_dst.deinit();

    // 2. qs_copy_strided_2d_bf16x4: 2D bf16 [5, 4] with strides [7, 1] (cols=4 -> row_bytes=8, skips vec16).
    const b2d_backing = try arena.allocTensor(&.{35}, .bfloat16);
    for (b2d_backing.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x2000 + i * 5);
    var b2d_src = b2d_backing;
    b2d_src.ndim = 2;
    b2d_src.shape = .{ 5, 4, 0, 0, 0, 0, 0, 0 };
    b2d_src.strides = .{ 7, 1, 0, 0, 0, 0, 0, 0 };
    var b2d_dst = try GuardedOutTensor.init(&ctx, &.{ 5, 4 }, .bfloat16);
    defer b2d_dst.deinit();

    // 3. qs_copy_strided_nd_bf16x4: 3D bf16 [2, 3, 4] with swapped outer strides [4, 8, 1].
    const bnd_backing = try arena.allocTensor(&.{ 3, 2, 4 }, .bfloat16);
    for (bnd_backing.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x3000 + i * 7);
    var bnd_src = bnd_backing;
    bnd_src.ndim = 3;
    bnd_src.shape = .{ 2, 3, 4, 0, 0, 0, 0, 0 };
    bnd_src.strides = .{ 4, 8, 1, 0, 0, 0, 0, 0 };
    var bnd_dst = try GuardedOutTensor.init(&ctx, &.{ 2, 3, 4 }, .bfloat16);
    defer bnd_dst.deinit();

    // 4a. qs_transpose_tiled_u16 (2D): non-square [35, 11] with padded stride [1, 37] (>1 tile, R!=C, stride_c!=R).
    const tr2_backing = try arena.allocTensor(&.{ 11, 37 }, .uint16);
    for (tr2_backing.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x4000 + i);
    var tr2_src = tr2_backing;
    tr2_src.ndim = 2;
    tr2_src.shape = .{ 35, 11, 0, 0, 0, 0, 0, 0 };
    tr2_src.strides = .{ 1, 37, 0, 0, 0, 0, 0, 0 };
    var tr2_dst = try GuardedOutTensor.init(&ctx, &.{ 35, 11 }, .uint16);
    defer tr2_dst.deinit();

    // 4b. qs_transpose_tiled_u16 (batched 3D): [2, 13, 9] with non-packed strides [150, 1, 15]
    //     (stride_b=150 != R*C=117, stride_c=15 != R=13; kills b*R*C and c*R mutants).
    const tr3_backing = try arena.allocTensor(&.{ 2, 10, 15 }, .uint16);
    for (tr3_backing.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x5000 + i);
    var tr3_src = tr3_backing;
    tr3_src.ndim = 3;
    tr3_src.shape = .{ 2, 13, 9, 0, 0, 0, 0, 0 };
    tr3_src.strides = .{ 150, 1, 15, 0, 0, 0, 0, 0 };
    var tr3_dst = try GuardedOutTensor.init(&ctx, &.{ 2, 13, 9 }, .uint16);
    defer tr3_dst.deinit();

    // 5. qs_copy_strided_2d_u16: [5, 7] with padded strides [1, 6] (R<8 -> skips tiled transpose, hits 2d_u16).
    const u2d_backing = try arena.allocTensor(&.{ 7, 6 }, .uint16);
    for (u2d_backing.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x6000 + i * 11);
    var u2d_src = u2d_backing;
    u2d_src.ndim = 2;
    u2d_src.shape = .{ 5, 7, 0, 0, 0, 0, 0, 0 };
    u2d_src.strides = .{ 1, 6, 0, 0, 0, 0, 0, 0 };
    var u2d_dst = try GuardedOutTensor.init(&ctx, &.{ 5, 7 }, .uint16);
    defer u2d_dst.deinit();

    // 6. qs_copy_strided_3d_u16: [2, 5, 7] with non-packed strides [48, 1, 6]
    //    (d1<8 -> hits 3d_u16; stride0=48 != d1*d2=35 kills gid.z*d1*d2 mutant).
    const u3d_backing = try arena.allocTensor(&.{ 2, 8, 6 }, .uint16);
    for (u3d_backing.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x7000 + i * 13);
    var u3d_src = u3d_backing;
    u3d_src.ndim = 3;
    u3d_src.shape = .{ 2, 5, 7, 0, 0, 0, 0, 0 };
    u3d_src.strides = .{ 48, 1, 6, 0, 0, 0, 0, 0 };
    var u3d_dst = try GuardedOutTensor.init(&ctx, &.{ 2, 5, 7 }, .uint16);
    defer u3d_dst.deinit();

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, ndv16_src, ndv16_dst.tensor);
    try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, b2d_src, b2d_dst.tensor);
    try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, bnd_src, bnd_dst.tensor);
    try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, tr2_src, tr2_dst.tensor);
    try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, tr3_src, tr3_dst.tensor);
    try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, u2d_src, u2d_dst.tensor);
    try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, u3d_src, u3d_dst.tensor);
    enc.end();
    _ = try cb.commitAndWait();

    // Verify 1: nd_vec16
    for (0..2) |d0| for (0..3) |d1| for (0..8) |d2| {
        try std.testing.expectEqual(ndv16_backing.hostSlice(u16).?[d0 * 8 + d1 * 16 + d2], ndv16_dst.tensor.hostSlice(u16).?[(d0 * 3 + d1) * 8 + d2]);
    };
    try ndv16_dst.expectGuardIntact();

    // Verify 2: 2d_bf16x4
    for (0..5) |r| for (0..4) |c| {
        try std.testing.expectEqual(b2d_backing.hostSlice(u16).?[r * 7 + c], b2d_dst.tensor.hostSlice(u16).?[r * 4 + c]);
    };
    try b2d_dst.expectGuardIntact();

    // Verify 3: nd_bf16x4
    for (0..2) |d0| for (0..3) |d1| for (0..4) |d2| {
        try std.testing.expectEqual(bnd_backing.hostSlice(u16).?[d0 * 4 + d1 * 8 + d2], bnd_dst.tensor.hostSlice(u16).?[(d0 * 3 + d1) * 4 + d2]);
    };
    try bnd_dst.expectGuardIntact();

    // Verify 4a & 4b: transpose_tiled_u16
    for (0..35) |r| for (0..11) |c| {
        try std.testing.expectEqual(tr2_backing.hostSlice(u16).?[r + c * 37], tr2_dst.tensor.hostSlice(u16).?[r * 11 + c]);
    };
    try tr2_dst.expectGuardIntact();
    for (0..2) |b| for (0..13) |r| for (0..9) |c| {
        try std.testing.expectEqual(tr3_backing.hostSlice(u16).?[b * 150 + r + c * 15], tr3_dst.tensor.hostSlice(u16).?[(b * 13 + r) * 9 + c]);
    };
    try tr3_dst.expectGuardIntact();

    // Verify 5: 2d_u16
    for (0..5) |r| for (0..7) |c| {
        try std.testing.expectEqual(u2d_backing.hostSlice(u16).?[r + c * 6], u2d_dst.tensor.hostSlice(u16).?[r * 7 + c]);
    };
    try u2d_dst.expectGuardIntact();

    // Verify 6: 3d_u16
    for (0..2) |b| for (0..5) |r| for (0..7) |c| {
        try std.testing.expectEqual(u3d_backing.hostSlice(u16).?[b * 48 + r + c * 6], u3d_dst.tensor.hostSlice(u16).?[(b * 5 + r) * 7 + c]);
    };
    try u3d_dst.expectGuardIntact();
}

// ============================================================================
// #667 quickgroup-elem Slice 1 (#649): 17 previously untested kernels
// (qs_unary_{bf16,f16,i32,u32}, qs_isfinite_{bf16,f16},
//  qs_bin_{bf16,f16,u32}, qs_cmp_{bf16,f16,i32,u32,i64,u64,u8},
//  qs_copy_strided_u64)
// ============================================================================

fn elemSlice1RintF32(x: f32) f32 {
    if (!std.math.isFinite(x)) return x;
    const fl = @floor(x);
    const diff = x - fl;
    const r = if (diff < 0.5)
        fl
    else if (diff > 0.5)
        fl + 1.0
    else if (@mod(fl, 2.0) == 0.0)
        fl
    else
        fl + 1.0;
    return std.math.copysign(r, x);
}

fn elemSlice1EvalAndRead(comptime T: type, arr: qs.mlx.mlx_array, n: usize) ![]const T {
    const m = qs.mlx;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(arr));
    const ptr: ?[*]const T = switch (T) {
        u16 => m.mlx_array_data_bfloat16(arr),
        f16 => m.mlx_array_data_float16(arr),
        f32 => m.mlx_array_data_float32(arr),
        i32 => m.mlx_array_data_int32(arr),
        u32 => m.mlx_array_data_uint32(arr),
        i64 => m.mlx_array_data_int64(arr),
        u64 => m.mlx_array_data_uint64(arr),
        u8 => m.mlx_array_data_uint8(arr),
        bool => m.mlx_array_data_bool(arr),
        else => @compileError("unsupported elemSlice1EvalAndRead type"),
    };
    try std.testing.expect(ptr != null);
    return ptr.?[0..n];
}

fn elemSlice1MakeStridedView(
    a: qs.mlx.mlx_array,
    s: qs.mlx.mlx_stream,
) !qs.mlx.mlx_array {
    // Input backing has shape [2, 7]; slice [0..2, 1..6] -> [2, 5] (padded stride [7, 1],
    // non-zero byte_offset), then transpose axes [1, 0] -> [5, 2] with strides [1, 7].
    const m = qs.mlx;
    const st = [_]c_int{ 0, 1 };
    const sp = [_]c_int{ 2, 6 };
    const sr = [_]c_int{ 1, 1 };
    var sl = m.mlx_array_new();
    defer _ = m.mlx_array_free(sl);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&sl, a, &st, 2, &sp, 2, &sr, 2, s));
    const perm = [_]c_int{ 1, 0 };
    var tr = m.mlx_array_new();
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&tr, sl, &perm, 2, s));
    return tr;
}

test "gpu: #667 qs_elem_slice1 unary (bf16, f16, i32, u32) contiguous + strided exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1. qs_unary_bf16: contiguous [14] and padded-slice-transposed [5, 2] (from [2, 7]).
    // Includes half-to-even ties (1.5, 2.5, -1.5, -2.5), rounding-up squares (1.5078125^2),
    // zero, negative, positive, and NaN (for sign).
    const bf_vals = [_]f32{
        -3.5, -2.5, -2.265625, -1.5, -0.375, 0.0, 0.625,
        1.5,  1.5078125, 2.5,  3.25, -4.75,  5.125, std.math.nan(f32),
    };
    var bf_bits: [14]u16 = undefined;
    for (bf_vals, 0..) |v, i| bf_bits[i] = if (std.math.isNan(v)) 0x7FC0 else qs.f32ToBf16(v);
    const sh2x7 = [_]c_int{ 2, 7 };
    const bf_arr = m.mlx_array_new_data(@ptrCast(&bf_bits), &sh2x7, 2, .bfloat16);
    defer _ = m.mlx_array_free(bf_arr);
    const bf_strided = try elemSlice1MakeStridedView(bf_arr, s);
    defer _ = m.mlx_array_free(bf_strided);

    const FloatUnaryOp = enum { abs, sign, neg, sq, flr, cl, rnt };
    for ([_]FloatUnaryOp{ .abs, .sign, .neg, .sq, .flr, .cl, .rnt }) |uop| {
        for ([_]bool{ true, false }) |is_contig| {
            const inp = if (is_contig) bf_arr else bf_strided;
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            const rc = switch (uop) {
                .abs => m.mlx_abs(&out, inp, s),
                .sign => m.mlx_sign(&out, inp, s),
                .neg => m.mlx_negative(&out, inp, s),
                .sq => m.mlx_square(&out, inp, s),
                .flr => m.mlx_floor(&out, inp, s),
                .cl => m.mlx_ceil(&out, inp, s),
                .rnt => m.mlx_round(&out, inp, 0, s),
            };
            try std.testing.expectEqual(@as(c_int, 0), rc);
            const n: usize = if (is_contig) 14 else 10;
            const got = try elemSlice1EvalAndRead(u16, out, n);
            for (0..n) |i| {
                const src_idx = if (is_contig) i else (i % 2) * 7 + (i / 2 + 1);
                const x = qs.bf16ToF32(bf_bits[src_idx]);
                const ref_f: f32 = switch (uop) {
                    .abs => @abs(x),
                    .sign => if (std.math.isNan(x)) std.math.nan(f32) else if (x > 0.0) 1.0 else if (x < 0.0) -1.0 else 0.0,
                    .neg => -x,
                    .sq => x * x,
                    .flr => @floor(x),
                    .cl => @ceil(x),
                    .rnt => elemSlice1RintF32(x),
                };
                if (std.math.isNan(ref_f)) {
                    try std.testing.expect(std.math.isNan(qs.bf16ToF32(got[i])));
                } else {
                    try std.testing.expectEqual(qs.f32ToBf16(ref_f), got[i]);
                }
            }
        }
    }

    // 2. qs_unary_f16: contiguous [14] and strided [5, 2].
    const f16_vals = [_]f32{
        -3.5, -2.5, -1.751953125, -1.5, -0.375, 0.0, 0.625,
        1.5,  1.5009765625, 2.5,  3.25, -4.75,  5.125, std.math.nan(f32),
    };
    var f16_host: [14]f16 = undefined;
    for (f16_vals, 0..) |v, i| f16_host[i] = @floatCast(v);
    const f16_arr = m.mlx_array_new_data(@ptrCast(&f16_host), &sh2x7, 2, .float16);
    defer _ = m.mlx_array_free(f16_arr);
    const f16_strided = try elemSlice1MakeStridedView(f16_arr, s);
    defer _ = m.mlx_array_free(f16_strided);

    for ([_]FloatUnaryOp{ .abs, .sign, .neg, .sq, .flr, .cl, .rnt }) |uop| {
        for ([_]bool{ true, false }) |is_contig| {
            const inp = if (is_contig) f16_arr else f16_strided;
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            const rc = switch (uop) {
                .abs => m.mlx_abs(&out, inp, s),
                .sign => m.mlx_sign(&out, inp, s),
                .neg => m.mlx_negative(&out, inp, s),
                .sq => m.mlx_square(&out, inp, s),
                .flr => m.mlx_floor(&out, inp, s),
                .cl => m.mlx_ceil(&out, inp, s),
                .rnt => m.mlx_round(&out, inp, 0, s),
            };
            try std.testing.expectEqual(@as(c_int, 0), rc);
            const n: usize = if (is_contig) 14 else 10;
            const got = try elemSlice1EvalAndRead(f16, out, n);
            for (0..n) |i| {
                const src_idx = if (is_contig) i else (i % 2) * 7 + (i / 2 + 1);
                const x: f32 = @floatCast(f16_host[src_idx]);
                const ref_f: f32 = switch (uop) {
                    .abs => @abs(x),
                    .sign => if (std.math.isNan(x)) std.math.nan(f32) else if (x > 0.0) 1.0 else if (x < 0.0) -1.0 else 0.0,
                    .neg => -x,
                    .sq => x * x,
                    .flr => @floor(x),
                    .cl => @ceil(x),
                    .rnt => elemSlice1RintF32(x),
                };
                if (std.math.isNan(ref_f)) {
                    try std.testing.expect(std.math.isNan(@as(f32, @floatCast(got[i]))));
                } else {
                    const ref_h: f16 = @floatCast(ref_f);
                    try std.testing.expectEqual(@as(u16, @bitCast(ref_h)), @as(u16, @bitCast(got[i])));
                }
            }
        }
    }

    // 3. qs_unary_i32: contiguous [14] and strided [5, 2] across abs, sign, negative, square.
    const i32_host = [_]i32{ -1000, -47, -1, 0, 1, 13, 321, -7, 29, -512, 88, -3, 19, 4096 };
    const i32_arr = m.mlx_array_new_data(@ptrCast(&i32_host), &sh2x7, 2, .int32);
    defer _ = m.mlx_array_free(i32_arr);
    const i32_strided = try elemSlice1MakeStridedView(i32_arr, s);
    defer _ = m.mlx_array_free(i32_strided);

    const IntUnaryOp = enum { abs, sign, neg, sq };
    for ([_]IntUnaryOp{ .abs, .sign, .neg, .sq }) |uop| {
        for ([_]bool{ true, false }) |is_contig| {
            const inp = if (is_contig) i32_arr else i32_strided;
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            const rc = switch (uop) {
                .abs => m.mlx_abs(&out, inp, s),
                .sign => m.mlx_sign(&out, inp, s),
                .neg => m.mlx_negative(&out, inp, s),
                .sq => m.mlx_square(&out, inp, s),
            };
            try std.testing.expectEqual(@as(c_int, 0), rc);
            const n: usize = if (is_contig) 14 else 10;
            const got = try elemSlice1EvalAndRead(i32, out, n);
            for (0..n) |i| {
                const src_idx = if (is_contig) i else (i % 2) * 7 + (i / 2 + 1);
                const v = i32_host[src_idx];
                const ref_v: i32 = switch (uop) {
                    .abs => if (v < 0) -v else v,
                    .sign => if (v > 0) 1 else if (v < 0) -1 else 0,
                    .neg => -v,
                    .sq => v * v,
                };
                try std.testing.expectEqual(ref_v, got[i]);
            }
        }
    }

    // 4. qs_unary_u32: contiguous [14] and strided [5, 2] across sign, negative, square (wrapping + >2^31).
    const u32_host = [_]u32{
        0, 1, 7, 19, 65537, 0x8000_0005, 0xFFFF_FFFF,
        2, 11, 0x8000_0000, 300, 0x10003, 99991, 0xDEAD_BEEF,
    };
    const u32_arr = m.mlx_array_new_data(@ptrCast(&u32_host), &sh2x7, 2, .uint32);
    defer _ = m.mlx_array_free(u32_arr);
    const u32_strided = try elemSlice1MakeStridedView(u32_arr, s);
    defer _ = m.mlx_array_free(u32_strided);

    for ([_]IntUnaryOp{ .sign, .neg, .sq }) |uop| {
        for ([_]bool{ true, false }) |is_contig| {
            const inp = if (is_contig) u32_arr else u32_strided;
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            const rc = switch (uop) {
                .abs => unreachable,
                .sign => m.mlx_sign(&out, inp, s),
                .neg => m.mlx_negative(&out, inp, s),
                .sq => m.mlx_square(&out, inp, s),
            };
            try std.testing.expectEqual(@as(c_int, 0), rc);
            const n: usize = if (is_contig) 14 else 10;
            const got = try elemSlice1EvalAndRead(u32, out, n);
            for (0..n) |i| {
                const src_idx = if (is_contig) i else (i % 2) * 7 + (i / 2 + 1);
                const v = u32_host[src_idx];
                const ref_v: u32 = switch (uop) {
                    .abs => unreachable,
                    .sign => if (v > 0) 1 else 0,
                    .neg => 0 -% v,
                    .sq => v *% v,
                };
                try std.testing.expectEqual(ref_v, got[i]);
            }
        }
    }
}

test "gpu: #667 qs_elem_slice1 isfinite (bf16, f16) contiguous + strided exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const sh2x7 = [_]c_int{ 2, 7 };

    // 1. qs_isfinite_bf16: finite (+/-0, normal, subnormal, max), +/-inf, +qNaN, -sNaN.
    const bf_bits = [_]u16{
        0x0000, // +0.0 (finite)
        0x8000, // -0.0 (finite)
        0x7F80, // +inf (non-finite)
        0x0001, // min positive subnormal (finite)
        0x7FC0, // +qNaN (non-finite)
        0x7F7F, // max finite bf16 (finite)
        0xFF80, // -inf (non-finite)
        0xC060, // -3.5 (finite)
        0xFFC1, // -NaN (non-finite)
        0x4228, // 42.0 (finite)
        0xFF7F, // -max finite bf16 (finite)
        0x7F80, // +inf (non-finite)
        0x8001, // -subnormal (finite)
        0x7FA1, // sNaN (non-finite)
    };
    const bf_arr = m.mlx_array_new_data(@ptrCast(&bf_bits), &sh2x7, 2, .bfloat16);
    defer _ = m.mlx_array_free(bf_arr);
    const bf_strided = try elemSlice1MakeStridedView(bf_arr, s);
    defer _ = m.mlx_array_free(bf_strided);

    for ([_]bool{ true, false }) |is_contig| {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_isfinite(&out, if (is_contig) bf_arr else bf_strided, s));
        const n: usize = if (is_contig) 14 else 10;
        const got = try elemSlice1EvalAndRead(bool, out, n);
        for (0..n) |i| {
            const src_idx = if (is_contig) i else (i % 2) * 7 + (i / 2 + 1);
            const expected = std.math.isFinite(qs.bf16ToF32(bf_bits[src_idx]));
            try std.testing.expectEqual(expected, got[i]);
        }
    }

    // 2. qs_isfinite_f16: finite (+/-0, normal, subnormal, max), +/-inf, +qNaN, -sNaN.
    const f16_bits = [_]u16{
        0x0000, // +0.0 (finite)
        0x8000, // -0.0 (finite)
        0x7C00, // +inf (non-finite)
        0x0001, // min positive subnormal (finite)
        0x7E00, // +qNaN (non-finite)
        0x7BFF, // max finite f16 (finite)
        0xFC00, // -inf (non-finite)
        0xC300, // -3.5 (finite)
        0xFE01, // -NaN (non-finite)
        0x5140, // 42.0 (finite)
        0xFBFF, // -max finite f16 (finite)
        0x7C00, // +inf (non-finite)
        0x8001, // -subnormal (finite)
        0x7D01, // sNaN (non-finite)
    };
    const f16_arr = m.mlx_array_new_data(@ptrCast(&f16_bits), &sh2x7, 2, .float16);
    defer _ = m.mlx_array_free(f16_arr);
    const f16_strided = try elemSlice1MakeStridedView(f16_arr, s);
    defer _ = m.mlx_array_free(f16_strided);

    for ([_]bool{ true, false }) |is_contig| {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_isfinite(&out, if (is_contig) f16_arr else f16_strided, s));
        const n: usize = if (is_contig) 14 else 10;
        const got = try elemSlice1EvalAndRead(bool, out, n);
        for (0..n) |i| {
            const src_idx = if (is_contig) i else (i % 2) * 7 + (i / 2 + 1);
            const h: f16 = @bitCast(f16_bits[src_idx]);
            const expected = std.math.isFinite(@as(f32, @floatCast(h)));
            try std.testing.expectEqual(expected, got[i]);
        }
    }
}

// Stock binary_ops.h Remainder for floats: fmod, then + b when the result is nonzero and differs
// from b in sign.
fn stockRemainder(a: f32, b: f32) f32 {
    const r = @rem(a, b);
    return if (r != 0 and (r < 0) != (b < 0)) r + b else r;
}
// float16 uses Metal's half fmod, which returns +0 when a nonzero x has a zero remainder (-3.5 % -0.5).
fn stockRemainderF16(a: f32, b: f32) f32 {
    const r = stockRemainder(a, b);
    return if (r == 0 and a != 0) 0 else r;
}

test "gpu: #667 qs_elem_slice1 binary (qs_bin_bf16 unaligned/non-v8, qs_bin_f16, qs_bin_u32) exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const FloatBinOp = enum { add, sub, mul, div, fdiv, max, min, rem };

    // 1. qs_bin_bf16: broadcast [3, 1] x [1, 7] -> [3, 7] (cols=7 < 8 and non-contig, so
    //    mlx.zig bypasses both ext.ops.elemwiseBf16 and qs_bin_bf16_bcast_v8 and dispatches
    //    qs_bin_bf16 directly for every op including add and mul).
    const bf_a_vals = [_]f32{ -3.5, 1.25, 6.75 };
    const bf_b_vals = [_]f32{ -2.0, -0.5, 0.75, 1.5, 2.25, 4.0, std.math.nan(f32) };
    var bf_a_bits: [3]u16 = undefined;
    var bf_b_bits: [7]u16 = undefined;
    for (bf_a_vals, 0..) |v, i| bf_a_bits[i] = qs.f32ToBf16(v);
    for (bf_b_vals, 0..) |v, i| bf_b_bits[i] = if (std.math.isNan(v)) 0x7FC0 else qs.f32ToBf16(v);
    const sh3x1 = [_]c_int{ 3, 1 };
    const sh1x7 = [_]c_int{ 1, 7 };
    const bf_a = m.mlx_array_new_data(@ptrCast(&bf_a_bits), &sh3x1, 2, .bfloat16);
    defer _ = m.mlx_array_free(bf_a);
    const bf_b = m.mlx_array_new_data(@ptrCast(&bf_b_bits), &sh1x7, 2, .bfloat16);
    defer _ = m.mlx_array_free(bf_b);

    for ([_]FloatBinOp{ .add, .sub, .mul, .div, .fdiv, .max, .min, .rem }) |bop| {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        const rc = switch (bop) {
            .add => m.mlx_add(&out, bf_a, bf_b, s),
            .sub => m.mlx_subtract(&out, bf_a, bf_b, s),
            .mul => m.mlx_multiply(&out, bf_a, bf_b, s),
            .div => m.mlx_divide(&out, bf_a, bf_b, s),
            .fdiv => m.mlx_floor_divide(&out, bf_a, bf_b, s),
            .max => m.mlx_maximum(&out, bf_a, bf_b, s),
            .min => m.mlx_minimum(&out, bf_a, bf_b, s),
            .rem => m.mlx_remainder(&out, bf_a, bf_b, s),
        };
        try std.testing.expectEqual(@as(c_int, 0), rc);
        const got = try elemSlice1EvalAndRead(u16, out, 21);
        for (0..3) |r| for (0..7) |c| {
            const a = qs.bf16ToF32(bf_a_bits[r]);
            const b = qs.bf16ToF32(bf_b_bits[c]);
            const ref_f: f32 = switch (bop) {
                .add => a + b,
                .sub => a - b,
                .mul => a * b,
                .div => a / b,
                .fdiv => @floor(qs.bf16ToF32(qs.f32ToBf16(a / b))),
                .max => if (std.math.isNan(a) or std.math.isNan(b)) std.math.nan(f32) else @max(a, b),
                .min => if (std.math.isNan(a) or std.math.isNan(b)) std.math.nan(f32) else @min(a, b),
                .rem => stockRemainder(a, b),
            };
            const got_u = got[r * 7 + c];
            if (std.math.isNan(ref_f)) {
                try std.testing.expect(std.math.isNan(qs.bf16ToF32(got_u)));
            } else {
                try std.testing.expectEqual(qs.f32ToBf16(ref_f), got_u);
            }
        };
    }
    // Also exercise qs_bin_bf16 contiguous (is_contig=1, non-multiple-of-8 len=10) and op=7 (logaddexp).
    {
        const sh10 = [_]c_int{10};
        const la_bits = [_]u16{
            0x0000,               // [0] (0, 0) -> ln(2)
            0x7F80,               // [1] (+inf, +inf) -> +inf (infinity guard)
            0xFF80,               // [2] (-inf, -inf) -> -inf (infinity guard)
            0xFF80,               // [3] (-inf, 1.25) -> 1.25
            0x7F80,               // [4] (+inf, -4.0) -> +inf
            qs.f32ToBf16(100.0),  // [5] (100, -10) -> 100 (kills max/min swap -> +inf)
            qs.f32ToBf16(-10.0),  // [6] (-10, 100) -> 100 (kills max/min swap -> +inf)
            qs.f32ToBf16(2.5),    // [7] (2.5, -inf) -> 2.5
            0x7FC0,               // [8] (NaN, 1.0) -> NaN
            qs.f32ToBf16(3.0),    // [9] (3.0, NaN) -> NaN
        };
        const lb_bits = [_]u16{
            0x0000,
            0x7F80,
            0xFF80,
            qs.f32ToBf16(1.25),
            qs.f32ToBf16(-4.0),
            qs.f32ToBf16(-10.0),
            qs.f32ToBf16(100.0),
            0xFF80,
            qs.f32ToBf16(1.0),
            0x7FC0,
        };
        const la = m.mlx_array_new_data(@ptrCast(&la_bits), &sh10, 1, .bfloat16);
        defer _ = m.mlx_array_free(la);
        const lb = m.mlx_array_new_data(@ptrCast(&lb_bits), &sh10, 1, .bfloat16);
        defer _ = m.mlx_array_free(lb);

        var sub_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(sub_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_subtract(&sub_c, la, lb, s));
        const got_sub = try elemSlice1EvalAndRead(u16, sub_c, 10);
        for (0..10) |i| {
            const ref_s = qs.bf16ToF32(la_bits[i]) - qs.bf16ToF32(lb_bits[i]);
            if (std.math.isNan(ref_s)) {
                try std.testing.expect(std.math.isNan(qs.bf16ToF32(got_sub[i])));
            } else {
                try std.testing.expectEqual(qs.f32ToBf16(ref_s), got_sub[i]);
            }
        }

        var lae = m.mlx_array_new();
        defer _ = m.mlx_array_free(lae);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_logaddexp(&lae, la, lb, s));
        const got_lae = try elemSlice1EvalAndRead(u16, lae, 10);
        try std.testing.expectEqual(qs.f32ToBf16(@log(@as(f32, 2.0))), got_lae[0]);
        try std.testing.expectEqual(@as(u16, 0x7F80), got_lae[1]);
        try std.testing.expectEqual(@as(u16, 0xFF80), got_lae[2]);
        try std.testing.expectEqual(qs.f32ToBf16(1.25), got_lae[3]);
        try std.testing.expectEqual(@as(u16, 0x7F80), got_lae[4]);
        try std.testing.expectEqual(qs.f32ToBf16(100.0), got_lae[5]);
        try std.testing.expectEqual(qs.f32ToBf16(100.0), got_lae[6]);
        try std.testing.expectEqual(qs.f32ToBf16(2.5), got_lae[7]);
        try std.testing.expect(std.math.isNan(qs.bf16ToF32(got_lae[8])));
        try std.testing.expect(std.math.isNan(qs.bf16ToF32(got_lae[9])));
    }

    // 2. qs_bin_f16: broadcast [3, 1] x [1, 7] -> [3, 7] (strided broadcast) and contiguous [7].
    var f16_a_host: [3]f16 = undefined;
    var f16_b_host: [7]f16 = undefined;
    for (bf_a_vals, 0..) |v, i| f16_a_host[i] = @floatCast(v);
    for (bf_b_vals, 0..) |v, i| f16_b_host[i] = @floatCast(v);
    const f16_a = m.mlx_array_new_data(@ptrCast(&f16_a_host), &sh3x1, 2, .float16);
    defer _ = m.mlx_array_free(f16_a);
    const f16_b = m.mlx_array_new_data(@ptrCast(&f16_b_host), &sh1x7, 2, .float16);
    defer _ = m.mlx_array_free(f16_b);

    for ([_]FloatBinOp{ .add, .sub, .mul, .div, .fdiv, .max, .min, .rem }) |bop| {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        const rc = switch (bop) {
            .add => m.mlx_add(&out, f16_a, f16_b, s),
            .sub => m.mlx_subtract(&out, f16_a, f16_b, s),
            .mul => m.mlx_multiply(&out, f16_a, f16_b, s),
            .div => m.mlx_divide(&out, f16_a, f16_b, s),
            .fdiv => m.mlx_floor_divide(&out, f16_a, f16_b, s),
            .max => m.mlx_maximum(&out, f16_a, f16_b, s),
            .min => m.mlx_minimum(&out, f16_a, f16_b, s),
            .rem => m.mlx_remainder(&out, f16_a, f16_b, s),
        };
        try std.testing.expectEqual(@as(c_int, 0), rc);
        const got = try elemSlice1EvalAndRead(f16, out, 21);
        for (0..3) |r| for (0..7) |c| {
            const a: f32 = @floatCast(f16_a_host[r]);
            const b: f32 = @floatCast(f16_b_host[c]);
            const ref_f: f32 = switch (bop) {
                .add => a + b,
                .sub => a - b,
                .mul => a * b,
                .div => a / b,
                .fdiv => @floor(@as(f32, @as(f16, @floatCast(a / b)))),
                .max => if (std.math.isNan(a) or std.math.isNan(b)) std.math.nan(f32) else @max(a, b),
                .min => if (std.math.isNan(a) or std.math.isNan(b)) std.math.nan(f32) else @min(a, b),
                .rem => stockRemainderF16(a, b),
            };
            const got_h = got[r * 7 + c];
            if (std.math.isNan(ref_f)) {
                try std.testing.expect(std.math.isNan(@as(f32, @floatCast(got_h))));
            } else {
                const ref_h: f16 = @floatCast(ref_f);
                try std.testing.expectEqual(@as(u16, @bitCast(ref_h)), @as(u16, @bitCast(got_h)));
            }
        };
    }
    // Contiguous [7] x [7] (is_contig=1) path for qs_bin_f16 (incl. logaddexp same-sign infinities).
    {
        const sh7 = [_]c_int{7};
        const f16_ca = [_]f16{ -3.5, 0.0, @bitCast(@as(u16, 0x7C00)), @bitCast(@as(u16, 0xFC00)), 100.0, -10.0, @bitCast(@as(u16, 0x7E00)) };
        const f16_cb = [_]f16{ 1.25, 0.0, @bitCast(@as(u16, 0x7C00)), @bitCast(@as(u16, 0xFC00)), -10.0, 100.0, 1.0 };
        const ca = m.mlx_array_new_data(@ptrCast(&f16_ca), &sh7, 1, .float16);
        defer _ = m.mlx_array_free(ca);
        const cb = m.mlx_array_new_data(@ptrCast(&f16_cb), &sh7, 1, .float16);
        defer _ = m.mlx_array_free(cb);

        var out_sub = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_sub);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_subtract(&out_sub, ca, cb, s));
        const got_sub = try elemSlice1EvalAndRead(f16, out_sub, 7);
        for (0..7) |i| {
            const ref_s: f32 = @as(f32, @floatCast(f16_ca[i])) - @as(f32, @floatCast(f16_cb[i]));
            if (std.math.isNan(ref_s)) {
                try std.testing.expect(std.math.isNan(@as(f32, @floatCast(got_sub[i]))));
            } else {
                const ref_h: f16 = @floatCast(ref_s);
                try std.testing.expectEqual(@as(u16, @bitCast(ref_h)), @as(u16, @bitCast(got_sub[i])));
            }
        }

        var out_lae = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_lae);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_logaddexp(&out_lae, ca, cb, s));
        const got_lae = try elemSlice1EvalAndRead(f16, out_lae, 7);
        try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, @floatCast(@log(@as(f32, 2.0)))))), @as(u16, @bitCast(got_lae[1])));
        try std.testing.expectEqual(@as(u16, 0x7C00), @as(u16, @bitCast(got_lae[2])));
        try std.testing.expectEqual(@as(u16, 0xFC00), @as(u16, @bitCast(got_lae[3])));
        try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, 100.0))), @as(u16, @bitCast(got_lae[4])));
        try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, 100.0))), @as(u16, @bitCast(got_lae[5])));
        try std.testing.expect(std.math.isNan(@as(f32, @floatCast(got_lae[6]))));
    }

    // 3. qs_bin_u32: broadcast [3, 1] x [1, 7] -> [3, 7] and contiguous [7] with >2^31 values
    //    (catches signed bugs), y == 0, and shift counts >= 32. Stock's kernel has no guards: a
    //    shift count outside [0, 32) gives 0, and x / 0 and x % 0 are whatever the GPU's division
    //    gives, so those cells are not checked here (the binary.* parity rows compare them with
    //    stock bit for bit).
    const u32_a_host = [_]u32{ 0, 0x8000_0005, 0xFEDC_BA98 };
    const u32_b_host = [_]u32{ 0, 1, 3, 7, 33, 0x8000_0001, 0x0F0F_0F0F };
    const u32_a = m.mlx_array_new_data(@ptrCast(&u32_a_host), &sh3x1, 2, .uint32);
    defer _ = m.mlx_array_free(u32_a);
    const u32_b = m.mlx_array_new_data(@ptrCast(&u32_b_host), &sh1x7, 2, .uint32);
    defer _ = m.mlx_array_free(u32_b);

    const U32BinOp = enum { add, sub, mul, fdiv, max, min, rem, band, bxor, lsh, rsh };
    for ([_]U32BinOp{ .add, .sub, .mul, .fdiv, .max, .min, .rem, .band, .bxor, .lsh, .rsh }) |uop| {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        const rc = switch (uop) {
            .add => m.mlx_add(&out, u32_a, u32_b, s),
            .sub => m.mlx_subtract(&out, u32_a, u32_b, s),
            .mul => m.mlx_multiply(&out, u32_a, u32_b, s),
            .fdiv => m.mlx_floor_divide(&out, u32_a, u32_b, s),
            .max => m.mlx_maximum(&out, u32_a, u32_b, s),
            .min => m.mlx_minimum(&out, u32_a, u32_b, s),
            .rem => m.mlx_remainder(&out, u32_a, u32_b, s),
            .band => m.mlx_bitwise_and(&out, u32_a, u32_b, s),
            .bxor => m.mlx_bitwise_xor(&out, u32_a, u32_b, s),
            .lsh => m.mlx_left_shift(&out, u32_a, u32_b, s),
            .rsh => m.mlx_right_shift(&out, u32_a, u32_b, s),
        };
        try std.testing.expectEqual(@as(c_int, 0), rc);
        const got = try elemSlice1EvalAndRead(u32, out, 21);
        for (0..3) |r| for (0..7) |c| {
            const x = u32_a_host[r];
            const y = u32_b_host[c];
            if (y == 0 and (uop == .fdiv or uop == .rem)) continue;
            const ref_u: u32 = switch (uop) {
                .add => x +% y,
                .sub => x -% y,
                .mul => x *% y,
                .fdiv => x / y,
                .max => @max(x, y),
                .min => @min(x, y),
                .rem => x % y,
                .band => x & y,
                .bxor => x ^ y,
                .lsh => if (y < 32) x << @as(u5, @intCast(y)) else 0,
                .rsh => if (y < 32) x >> @as(u5, @intCast(y)) else 0,
            };
            try std.testing.expectEqual(ref_u, got[r * 7 + c]);
        };
    }
    // Contiguous [7] x [7] (is_contig=1) path for qs_bin_u32.
    {
        const sh7 = [_]c_int{7};
        const u32_ca = [_]u32{ 0x8000_0005, 17, 0xFEDC_BA98, 0, 0xFFFF_FFFF, 42, 0x1234_5678 };
        const u32_cb = [_]u32{ 1, 33, 3, 0, 0x8000_0001, 7, 0x0F0F_0F0F };
        const ca = m.mlx_array_new_data(@ptrCast(&u32_ca), &sh7, 1, .uint32);
        defer _ = m.mlx_array_free(ca);
        const cb = m.mlx_array_new_data(@ptrCast(&u32_cb), &sh7, 1, .uint32);
        defer _ = m.mlx_array_free(cb);
        var out_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_subtract(&out_c, ca, cb, s));
        const got_c = try elemSlice1EvalAndRead(u32, out_c, 7);
        for (0..7) |i| try std.testing.expectEqual(u32_ca[i] -% u32_cb[i], got_c[i]);
    }
}

test "gpu: #667 qs_elem_slice1 compare (bf16, f16, i32, u32, i64, u64, u8) broadcast exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const sh3x1 = [_]c_int{ 3, 1 };
    const sh1x5 = [_]c_int{ 1, 5 };
    const CmpOp = enum { eq, gt, ge, lt, le };

    // 1. qs_cmp_bf16 (incl. -0.0 == +0.0, +/-inf, NaN, and equal_nan via mlx_array_equal).
    const bf_a_bits = [_]u16{ 0x8000, qs.f32ToBf16(-2.5), 0x7FC0 }; // -0.0, -2.5, NaN
    const bf_b_bits = [_]u16{ 0x0000, qs.f32ToBf16(-2.5), qs.f32ToBf16(1.5), 0x7F80, 0x7FC0 }; // +0.0, -2.5, 1.5, +inf, NaN
    const bf_a = m.mlx_array_new_data(@ptrCast(&bf_a_bits), &sh3x1, 2, .bfloat16);
    defer _ = m.mlx_array_free(bf_a);
    const bf_b = m.mlx_array_new_data(@ptrCast(&bf_b_bits), &sh1x5, 2, .bfloat16);
    defer _ = m.mlx_array_free(bf_b);

    for ([_]CmpOp{ .eq, .gt, .ge, .lt, .le }) |cop| {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        const rc = switch (cop) {
            .eq => m.mlx_equal(&out, bf_a, bf_b, s),
            .gt => m.mlx_greater(&out, bf_a, bf_b, s),
            .ge => m.mlx_greater_equal(&out, bf_a, bf_b, s),
            .lt => m.mlx_less(&out, bf_a, bf_b, s),
            .le => m.mlx_less_equal(&out, bf_a, bf_b, s),
        };
        try std.testing.expectEqual(@as(c_int, 0), rc);
        const got = try elemSlice1EvalAndRead(bool, out, 15);
        for (0..3) |r| for (0..5) |c| {
            const x = qs.bf16ToF32(bf_a_bits[r]);
            const y = qs.bf16ToF32(bf_b_bits[c]);
            const ref_b = switch (cop) {
                .eq => x == y,
                .gt => x > y,
                .ge => x >= y,
                .lt => x < y,
                .le => x <= y,
            };
            try std.testing.expectEqual(ref_b, got[r * 5 + c]);
        };
    }
    {
        // Distinct arrays for equal_nan positive and negative cases (kills `case 6u: return true`,
        // `(a==b)||isnan(a)`, `(a==b)||isnan(b)`, and `(a==b)||isnan(a)||isnan(b)`).
        const sh3 = [_]c_int{3};
        const eq_x_bits = [_]u16{ 0x7FC0, qs.f32ToBf16(-2.5), 0x8000 }; // NaN, -2.5, -0.0
        const eq_y_bits = [_]u16{ 0x7FC0, qs.f32ToBf16(-2.5), 0x0000 }; // NaN, -2.5, +0.0
        const ne_fin_bits = [_]u16{ 0x7FC0, qs.f32ToBf16(1.5), 0x0000 }; // finite mismatch
        const ne_r_bits = [_]u16{ qs.f32ToBf16(1.0), qs.f32ToBf16(-2.5), 0x0000 }; // left NaN, right finite
        const eq_x = m.mlx_array_new_data(@ptrCast(&eq_x_bits), &sh3, 1, .bfloat16);
        defer _ = m.mlx_array_free(eq_x);
        const eq_y = m.mlx_array_new_data(@ptrCast(&eq_y_bits), &sh3, 1, .bfloat16);
        defer _ = m.mlx_array_free(eq_y);
        const ne_fin = m.mlx_array_new_data(@ptrCast(&ne_fin_bits), &sh3, 1, .bfloat16);
        defer _ = m.mlx_array_free(ne_fin);
        const ne_r = m.mlx_array_new_data(@ptrCast(&ne_r_bits), &sh3, 1, .bfloat16);
        defer _ = m.mlx_array_free(ne_r);

        var r_f = m.mlx_array_new();
        defer _ = m.mlx_array_free(r_f);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_equal(&r_f, eq_x, eq_y, false, s));
        try std.testing.expectEqual(false, (try elemSlice1EvalAndRead(bool, r_f, 1))[0]);

        var r_t = m.mlx_array_new();
        defer _ = m.mlx_array_free(r_t);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_equal(&r_t, eq_x, eq_y, true, s));
        try std.testing.expectEqual(true, (try elemSlice1EvalAndRead(bool, r_t, 1))[0]);

        var r_ne_fin = m.mlx_array_new();
        defer _ = m.mlx_array_free(r_ne_fin);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_equal(&r_ne_fin, eq_x, ne_fin, true, s));
        try std.testing.expectEqual(false, (try elemSlice1EvalAndRead(bool, r_ne_fin, 1))[0]);

        var r_ne_l = m.mlx_array_new();
        defer _ = m.mlx_array_free(r_ne_l);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_equal(&r_ne_l, eq_x, ne_r, true, s));
        try std.testing.expectEqual(false, (try elemSlice1EvalAndRead(bool, r_ne_l, 1))[0]);

        var r_ne_r = m.mlx_array_new();
        defer _ = m.mlx_array_free(r_ne_r);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_equal(&r_ne_r, ne_r, eq_x, true, s));
        try std.testing.expectEqual(false, (try elemSlice1EvalAndRead(bool, r_ne_r, 1))[0]);
    }

    // 2. qs_cmp_f16 (incl. -0.0 == +0.0, +/-inf, NaN, and equal_nan).
    const f16_a_bits = [_]u16{ 0x8000, @bitCast(@as(f16, -2.5)), 0x7E00 };
    const f16_b_bits = [_]u16{ 0x0000, @bitCast(@as(f16, -2.5)), @bitCast(@as(f16, 1.5)), 0x7C00, 0x7E00 };
    const f16_a = m.mlx_array_new_data(@ptrCast(&f16_a_bits), &sh3x1, 2, .float16);
    defer _ = m.mlx_array_free(f16_a);
    const f16_b = m.mlx_array_new_data(@ptrCast(&f16_b_bits), &sh1x5, 2, .float16);
    defer _ = m.mlx_array_free(f16_b);

    for ([_]CmpOp{ .eq, .gt, .ge, .lt, .le }) |cop| {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        const rc = switch (cop) {
            .eq => m.mlx_equal(&out, f16_a, f16_b, s),
            .gt => m.mlx_greater(&out, f16_a, f16_b, s),
            .ge => m.mlx_greater_equal(&out, f16_a, f16_b, s),
            .lt => m.mlx_less(&out, f16_a, f16_b, s),
            .le => m.mlx_less_equal(&out, f16_a, f16_b, s),
        };
        try std.testing.expectEqual(@as(c_int, 0), rc);
        const got = try elemSlice1EvalAndRead(bool, out, 15);
        for (0..3) |r| for (0..5) |c| {
            const x: f32 = @floatCast(@as(f16, @bitCast(f16_a_bits[r])));
            const y: f32 = @floatCast(@as(f16, @bitCast(f16_b_bits[c])));
            const ref_b = switch (cop) {
                .eq => x == y,
                .gt => x > y,
                .ge => x >= y,
                .lt => x < y,
                .le => x <= y,
            };
            try std.testing.expectEqual(ref_b, got[r * 5 + c]);
        };
    }
    {
        // Distinct arrays for equal_nan positive, equal_nan=false, and negative cases on f16.
        const sh3 = [_]c_int{3};
        const eq_x_bits = [_]u16{ 0x7E00, @bitCast(@as(f16, -2.5)), 0x8000 }; // NaN, -2.5, -0.0
        const eq_y_bits = [_]u16{ 0x7E00, @bitCast(@as(f16, -2.5)), 0x0000 }; // NaN, -2.5, +0.0
        const ne_fin_bits = [_]u16{ 0x7E00, @bitCast(@as(f16, 1.5)), 0x0000 };
        const ne_r_bits = [_]u16{ @bitCast(@as(f16, 1.0)), @bitCast(@as(f16, -2.5)), 0x0000 };
        const eq_x = m.mlx_array_new_data(@ptrCast(&eq_x_bits), &sh3, 1, .float16);
        defer _ = m.mlx_array_free(eq_x);
        const eq_y = m.mlx_array_new_data(@ptrCast(&eq_y_bits), &sh3, 1, .float16);
        defer _ = m.mlx_array_free(eq_y);
        const ne_fin = m.mlx_array_new_data(@ptrCast(&ne_fin_bits), &sh3, 1, .float16);
        defer _ = m.mlx_array_free(ne_fin);
        const ne_r = m.mlx_array_new_data(@ptrCast(&ne_r_bits), &sh3, 1, .float16);
        defer _ = m.mlx_array_free(ne_r);

        var r_f = m.mlx_array_new();
        defer _ = m.mlx_array_free(r_f);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_equal(&r_f, eq_x, eq_y, false, s));
        try std.testing.expectEqual(false, (try elemSlice1EvalAndRead(bool, r_f, 1))[0]);

        var r_t = m.mlx_array_new();
        defer _ = m.mlx_array_free(r_t);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_equal(&r_t, eq_x, eq_y, true, s));
        try std.testing.expectEqual(true, (try elemSlice1EvalAndRead(bool, r_t, 1))[0]);

        var r_ne_fin = m.mlx_array_new();
        defer _ = m.mlx_array_free(r_ne_fin);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_equal(&r_ne_fin, eq_x, ne_fin, true, s));
        try std.testing.expectEqual(false, (try elemSlice1EvalAndRead(bool, r_ne_fin, 1))[0]);

        var r_ne_l = m.mlx_array_new();
        defer _ = m.mlx_array_free(r_ne_l);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_equal(&r_ne_l, eq_x, ne_r, true, s));
        try std.testing.expectEqual(false, (try elemSlice1EvalAndRead(bool, r_ne_l, 1))[0]);

        var r_ne_r = m.mlx_array_new();
        defer _ = m.mlx_array_free(r_ne_r);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_equal(&r_ne_r, ne_r, eq_x, true, s));
        try std.testing.expectEqual(false, (try elemSlice1EvalAndRead(bool, r_ne_r, 1))[0]);
    }

    // 3-7. Integer compare kernels: i32, u32, i64, u64, u8 (each with sign-bit boundary values).
    const IntCmpHelper = struct {
        fn run(comptime T: type, dt: m.mlx_dtype, a_vals: *const [3]T, b_vals: *const [5]T, stream: m.mlx_stream) !void {
            const a_sh = [_]c_int{ 3, 1 };
            const b_sh = [_]c_int{ 1, 5 };
            const a_arr = m.mlx_array_new_data(@ptrCast(a_vals), &a_sh, 2, dt);
            defer _ = m.mlx_array_free(a_arr);
            const b_arr = m.mlx_array_new_data(@ptrCast(b_vals), &b_sh, 2, dt);
            defer _ = m.mlx_array_free(b_arr);

            for ([_]CmpOp{ .eq, .gt, .ge, .lt, .le }) |cop| {
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                const rc = switch (cop) {
                    .eq => m.mlx_equal(&out, a_arr, b_arr, stream),
                    .gt => m.mlx_greater(&out, a_arr, b_arr, stream),
                    .ge => m.mlx_greater_equal(&out, a_arr, b_arr, stream),
                    .lt => m.mlx_less(&out, a_arr, b_arr, stream),
                    .le => m.mlx_less_equal(&out, a_arr, b_arr, stream),
                };
                try std.testing.expectEqual(@as(c_int, 0), rc);
                const got = try elemSlice1EvalAndRead(bool, out, 15);
                for (0..3) |r| for (0..5) |c| {
                    const x = a_vals[r];
                    const y = b_vals[c];
                    const ref_b = switch (cop) {
                        .eq => x == y,
                        .gt => x > y,
                        .ge => x >= y,
                        .lt => x < y,
                        .le => x <= y,
                    };
                    try std.testing.expectEqual(ref_b, got[r * 5 + c]);
                };
            }
        }
    };

    const i32_a = [_]i32{ std.math.minInt(i32), -5, 17 };
    const i32_b = [_]i32{ std.math.minInt(i32), -5, 0, 17, std.math.maxInt(i32) };
    try IntCmpHelper.run(i32, .int32, &i32_a, &i32_b, s);

    const u32_a = [_]u32{ 0, 17, 0x8000_0001 };
    const u32_b = [_]u32{ 0, 5, 17, 0x8000_0001, 0xFFFF_FFFF };
    try IntCmpHelper.run(u32, .uint32, &u32_a, &u32_b, s);

    const i64_a = [_]i64{ std.math.minInt(i64), -0x1_0000_0005, 0x2_0000_0011 };
    const i64_b = [_]i64{ std.math.minInt(i64), -0x1_0000_0005, 0, 0x2_0000_0011, std.math.maxInt(i64) };
    try IntCmpHelper.run(i64, .int64, &i64_a, &i64_b, s);

    const u64_a = [_]u64{ 0, 0x1_0000_0011, 0x8000_0000_0000_0001 };
    const u64_b = [_]u64{ 0, 5, 0x1_0000_0011, 0x8000_0000_0000_0001, 0xFFFF_FFFF_FFFF_FFFF };
    try IntCmpHelper.run(u64, .uint64, &u64_a, &u64_b, s);

    const u8_a = [_]u8{ 0, 127, 200 };
    const u8_b = [_]u8{ 0, 1, 127, 128, 255 };
    try IntCmpHelper.run(u8, .uint8, &u8_a, &u8_b, s);
}

test "gpu: #667 qs_elem_slice1 copy_strided_u64 (uint64 + int64) padded 3D transpose exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1. uint64: 3D padded backing [2, 6, 7] -> slice [0..2, 1..5, 1..6] -> [2, 4, 5]
    //    (non-packed strides [42, 7, 1], non-zero byte_offset) -> transpose [0, 2, 1] -> [2, 5, 4]
    //    (strides [42, 1, 7]) -> mlx_contiguous dispatches qs_copy_strided_u64.
    //    Every element carries distinct non-zero upper and lower 32-bit halves.
    var u64_backing: [2 * 6 * 7]u64 = undefined;
    for (&u64_backing, 0..) |*v, idx| {
        const hi: u64 = 0xA500_0000 +% @as(u64, @intCast(idx * 131 + 17));
        const lo: u64 = 0x1020_3040 +% @as(u64, @intCast(idx * 977 + 3));
        v.* = (hi << 32) | (lo & 0xFFFF_FFFF);
    }
    const sh = [_]c_int{ 2, 6, 7 };
    const base_u64 = m.mlx_array_new_data(@ptrCast(&u64_backing), &sh, 3, .uint64);
    defer _ = m.mlx_array_free(base_u64);

    const st = [_]c_int{ 0, 1, 1 };
    const sp = [_]c_int{ 2, 5, 6 };
    const sr = [_]c_int{ 1, 1, 1 };
    var sl = m.mlx_array_new();
    defer _ = m.mlx_array_free(sl);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&sl, base_u64, &st, 3, &sp, 3, &sr, 3, s));

    const perm = [_]c_int{ 0, 2, 1 };
    var tr = m.mlx_array_new();
    defer _ = m.mlx_array_free(tr);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&tr, sl, &perm, 3, s));

    var out_u64 = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_u64);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&out_u64, tr, false, s));

    const got_u64 = try elemSlice1EvalAndRead(u64, out_u64, 2 * 5 * 4);
    for (0..2) |b| for (0..5) |r| for (0..4) |c| {
        const src_idx = b * 42 + (c + 1) * 7 + (r + 1);
        const dst_idx = (b * 5 + r) * 4 + c;
        try std.testing.expectEqual(u64_backing[src_idx], got_u64[dst_idx]);
    };

    // 2. int64: strided step-2 slice [0..2, 1..6:2, 0..7:2] -> [2, 3, 4] via mlx_copy -> qs_copy_strided_u64.
    var i64_backing: [2 * 6 * 7]i64 = undefined;
    for (&i64_backing, 0..) |*v, idx| {
        const mag: i64 = (@as(i64, @intCast(idx + 1)) << 35) + @as(i64, @intCast(idx * 53 + 11));
        v.* = if ((idx & 1) == 0) mag else -mag;
    }
    const base_i64 = m.mlx_array_new_data(@ptrCast(&i64_backing), &sh, 3, .int64);
    defer _ = m.mlx_array_free(base_i64);

    const st2 = [_]c_int{ 0, 1, 0 };
    const sp2 = [_]c_int{ 2, 6, 7 };
    const sr2 = [_]c_int{ 1, 2, 2 };
    var sl2 = m.mlx_array_new();
    defer _ = m.mlx_array_free(sl2);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&sl2, base_i64, &st2, 3, &sp2, 3, &sr2, 3, s));

    var out_i64 = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_i64);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&out_i64, sl2, s));

    const got_i64 = try elemSlice1EvalAndRead(i64, out_i64, 2 * 3 * 4);
    for (0..2) |b| for (0..3) |r| for (0..4) |c| {
        const src_idx = b * 42 + (1 + r * 2) * 7 + (c * 2);
        const dst_idx = (b * 3 + r) * 4 + c;
        try std.testing.expectEqual(i64_backing[src_idx], got_i64[dst_idx]);
    };
}

test "gpu: op_contract embedTakeTile refuses strided views on contiguous-only routes" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();
    defer qs.types.setMathOrder(null);

    // ops.embedTakeTile: column-slice strided table (f32, bf16 scalar H%16!=0, bf16 vec16 H%16==0)
    // must be refused with InvalidShape, while contiguous controls gather bit-exact rows.
    qs.types.setMathOrder(.fast_lossless);
    {
        const V: usize = 4;
        const Hf32: usize = 8;
        const t_backing = try arena.allocTensor(&.{ @intCast(V), @intCast(2 * Hf32) }, .float32);
        const t_contig = try arena.allocTensor(&.{ @intCast(V), @intCast(Hf32) }, .float32);
        const ids = try arena.allocTensor(&.{2}, .int32);
        const out = try arena.allocTensor(&.{ 2, @intCast(Hf32) }, .float32);

        const tb = t_backing.hostSlice(f32).?;
        const tc = t_contig.hostSlice(f32).?;
        for (0..V) |r| {
            for (0..Hf32) |c| {
                const v: f32 = @floatFromInt(r * 100 + c);
                tb[r * (2 * Hf32) + c] = v;
                tb[r * (2 * Hf32) + Hf32 + c] = -555.0;
                tc[r * Hf32 + c] = v;
            }
        }
        ids.hostSlice(i32).?[0] = 2;
        ids.hostSlice(i32).?[1] = 1;

        var t_strided = t_backing;
        t_strided.shape[1] = @intCast(Hf32);

        var cb = try ctx.beginCommandBuffer(true);
        defer cb.release();
        var enc = try cb.beginCompute();
        try std.testing.expectError(qs.Error.InvalidShape, qs.ops.embedTakeTile(ctx.dev, &ctx.pipelines, &enc, t_strided, ids, out, 1));
        try qs.ops.embedTakeTile(ctx.dev, &ctx.pipelines, &enc, t_contig, ids, out, 1);
        enc.end();
        _ = try cb.commitAndWait();

        const got = out.hostSlice(f32).?;
        for (0..Hf32) |c| {
            try std.testing.expectEqual(@as(f32, @floatFromInt(200 + c)), got[c]);
            try std.testing.expectEqual(@as(f32, @floatFromInt(100 + c)), got[Hf32 + c]);
        }
    }
    // BF16 scalar (H=12, not multiple of 16) and vec16 (H=16) routes
    for ([_]usize{ 12, 16 }) |h_bf| {
        try arena.reset();
        const V: usize = 4;
        const t_backing = try arena.allocTensor(&.{ @intCast(V), @intCast(2 * h_bf) }, .bfloat16);
        const t_contig = try arena.allocTensor(&.{ @intCast(V), @intCast(h_bf) }, .bfloat16);
        const ids = try arena.allocTensor(&.{2}, .int32);
        const out = try arena.allocTensor(&.{ 2, @intCast(h_bf) }, .bfloat16);

        const tb = t_backing.hostSlice(u16).?;
        const tc = t_contig.hostSlice(u16).?;
        for (0..V) |r| {
            for (0..h_bf) |c| {
                const v = qs.f32ToBf16(@floatFromInt(r * 32 + c + 1));
                tb[r * (2 * h_bf) + c] = v;
                tb[r * (2 * h_bf) + h_bf + c] = qs.f32ToBf16(-999.0);
                tc[r * h_bf + c] = v;
            }
        }
        ids.hostSlice(i32).?[0] = 3;
        ids.hostSlice(i32).?[1] = 0;

        var t_strided = t_backing;
        t_strided.shape[1] = @intCast(h_bf);

        var cb = try ctx.beginCommandBuffer(true);
        defer cb.release();
        var enc = try cb.beginCompute();
        try std.testing.expectError(qs.Error.InvalidShape, qs.ops.embedTakeTile(ctx.dev, &ctx.pipelines, &enc, t_strided, ids, out, 1));
        try qs.ops.embedTakeTile(ctx.dev, &ctx.pipelines, &enc, t_contig, ids, out, 1);
        enc.end();
        _ = try cb.commitAndWait();

        const got = out.hostSlice(u16).?;
        try std.testing.expectEqualSlices(u16, tc[3 * h_bf .. 4 * h_bf], got[0..h_bf]);
        try std.testing.expectEqualSlices(u16, tc[0..h_bf], got[h_bf .. 2 * h_bf]);
    }
}

test "gpu: op_contract tileBf16 and elemwiseBroadcast refuse forbidden aliases and strided outputs" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    // 1. tileBf16: aliasing src/dst and strided src refused; valid contiguous tile succeeds bit-exact.
    {
        const src_backing = try arena.allocTensor(&.{ 2, 8 }, .bfloat16);
        const src = try arena.allocTensor(&.{ 2, 4 }, .bfloat16);
        const dst = try arena.allocTensor(&.{ 2, 3, 4 }, .bfloat16);
        const alias_buf = try arena.allocTensor(&.{ 2, 3, 4 }, .bfloat16);

        const s = src.hostSlice(u16).?;
        for (s, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt(i + 1)) * 0.5);

        var src_strided = src_backing;
        src_strided.shape[1] = 4;

        var src_alias = alias_buf;
        src_alias.ndim = 2;
        src_alias.shape = .{ 2, 4, 0, 0, 0, 0, 0, 0 };
        src_alias.strides = .{ 4, 1, 0, 0, 0, 0, 0, 0 };

        var cb = try ctx.beginCommandBuffer(true);
        defer cb.release();
        var enc = try cb.beginCompute();
        try std.testing.expectError(qs.Error.InvalidShape, qs.ops.tileBf16(ctx.dev, &ctx.pipelines, &enc, src_strided, dst, 2, 4, 3));
        try std.testing.expectError(qs.Error.InvalidShape, qs.ops.tileBf16(ctx.dev, &ctx.pipelines, &enc, src_alias, alias_buf, 2, 4, 3));
        try qs.ops.tileBf16(ctx.dev, &ctx.pipelines, &enc, src, dst, 2, 4, 3);
        enc.end();
        _ = try cb.commitAndWait();

        const d = dst.hostSlice(u16).?;
        for (0..2) |o| {
            for (0..3) |r| {
                for (0..4) |k| {
                    try std.testing.expectEqual(s[o * 4 + k], d[(o * 3 + r) * 4 + k]);
                }
            }
        }
    }

    // 2. elemwiseBroadcast: out aliasing b, strided out, and out aliasing broadcast a refused;
    //    strided input a with contiguous non-aliasing out and exact in-place out == a succeed.
    try arena.reset();
    {
        const a_backing = try arena.allocTensor(&.{ 2, 16 }, .bfloat16);
        const b = try arena.allocTensor(&.{ 1, 8 }, .bfloat16);
        const out = try arena.allocTensor(&.{ 2, 8 }, .bfloat16);
        const out_backing = try arena.allocTensor(&.{ 2, 16 }, .bfloat16);
        const b_same = try arena.allocTensor(&.{ 2, 8 }, .bfloat16);
        const a_inplace = try arena.allocTensor(&.{ 2, 8 }, .bfloat16);

        const ab = a_backing.hostSlice(u16).?;
        const bh = b.hostSlice(u16).?;
        const bsh = b_same.hostSlice(u16).?;
        const aih = a_inplace.hostSlice(u16).?;
        for (0..2) |r| {
            for (0..8) |c| {
                const va = qs.f32ToBf16(@as(f32, @floatFromInt(r * 8 + c + 1)) * 0.25);
                ab[r * 16 + c] = va;
                ab[r * 16 + 8 + c] = qs.f32ToBf16(-99.0);
                aih[r * 8 + c] = va;
                bsh[r * 8 + c] = qs.f32ToBf16(@as(f32, @floatFromInt(c + 1)) * 0.5);
            }
        }
        for (0..8) |c| bh[c] = qs.f32ToBf16(@as(f32, @floatFromInt(c + 1)) * 0.5);

        var a_strided = a_backing;
        a_strided.shape[1] = 8;

        var out_strided = out_backing;
        out_strided.shape[1] = 8;

        var a_bcast_alias = out;
        a_bcast_alias.shape = .{ 1, 8, 0, 0, 0, 0, 0, 0 };
        a_bcast_alias.strides = .{ 8, 1, 0, 0, 0, 0, 0, 0 };

        var cb = try ctx.beginCommandBuffer(true);
        defer cb.release();
        var enc = try cb.beginCompute();
        try std.testing.expectError(qs.Error.InvalidShape, qs.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_inplace, b_same, b_same, .sub));
        try std.testing.expectError(qs.Error.InvalidShape, qs.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_bcast_alias, b, out, .add));
        try std.testing.expectError(qs.Error.InvalidShape, qs.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_inplace, b_same, out_strided, .add));
        try qs.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_strided, b, out, .add);
        try qs.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_inplace, b_same, a_inplace, .sub);
        enc.end();
        _ = try cb.commitAndWait();

        const oh = out.hostSlice(u16).?;
        for (0..2) |r| {
            for (0..8) |c| {
                const fa = qs.bf16ToF32(ab[r * 16 + c]);
                const fb = qs.bf16ToF32(bh[c]);
                try std.testing.expectApproxEqAbs(fa + fb, qs.bf16ToF32(oh[r * 8 + c]), 2e-2);
                try std.testing.expectApproxEqAbs(fa - fb, qs.bf16ToF32(aih[r * 8 + c]), 2e-2);
            }
        }
    }
}

test "gpu: op_contract stride-capable sliceUpdate and copyStrided accept strided inputs bit-exact" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();

    // 1. sliceUpdate scalar route: strided update + strided dst (non-unit inner stride + padded outer stride).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_1401 });
        defer case.deinit();
        const d = try case.dims(.{ .DR = 5, .DC = 9, .UR = 2, .UC = 4 });
        const st_r: i32 = try case.offset("st_r", 1, d.DR - d.UR + 1);
        const st_c: i32 = try case.offset("st_c", 1, d.DC - d.UC + 1);
        const dst = try case.inout("dst", .bfloat16, &.{ d.DR, d.DC }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.slice_update_contract, .dst, .scalar),
        });
        const upd = try case.input("upd", .bfloat16, &.{ d.UR, d.UC }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.slice_update_contract, .update, .scalar),
        });

        const want = try std.testing.allocator.dupe(u16, try dst.logical(u16));
        defer std.testing.allocator.free(want);
        const upd_log = try upd.logical(u16);
        const dc_u: usize = @intCast(d.DC);
        const ur_u: usize = @intCast(d.UR);
        const uc_u: usize = @intCast(d.UC);
        const sr_u: usize = @intCast(st_r);
        const sc_u: usize = @intCast(st_c);
        for (0..ur_u) |r| {
            for (0..uc_u) |c| {
                want[(r + sr_u) * dc_u + (c + sc_u)] = upd_log[r * uc_u + c];
            }
        }

        var cb = try ctx.beginCommandBuffer(true);
        defer cb.release();
        var enc = try cb.beginCompute();
        try qs.ops.sliceUpdate(ctx.dev, &ctx.pipelines, &enc, dst.tensor, upd.tensor, &.{ st_r, st_c });
        enc.end();
        _ = try cb.commitAndWait();

        try dst.expectEqual(u16, want);
        try case.finish();
    }

    // 2. sliceUpdate vec16 route: padded 16B-aligned inner-unit update and dst (`stride_align = 8` for bf16 = 16B).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_1402 });
        defer case.deinit();
        const d = try case.dims(.{ .DR = 5, .DC = 32, .UR = 3, .UC = 16 });
        const st_r: i32 = try case.offset("st_r", 1, d.DR - d.UR + 1);
        const st_c: i32 = 8; // 8 * 2B = 16B aligned non-zero inner start for vec16.
        const dst = try case.inout("dst", .bfloat16, &.{ d.DR, d.DC }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.slice_update_contract, .dst, .vec16),
            .stride_align = 8,
        });
        const upd = try case.input("upd", .bfloat16, &.{ d.UR, d.UC }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.slice_update_contract, .update, .vec16),
            .stride_align = 8,
        });

        const want = try std.testing.allocator.dupe(u16, try dst.logical(u16));
        defer std.testing.allocator.free(want);
        const upd_log = try upd.logical(u16);
        const dc_u: usize = @intCast(d.DC);
        const ur_u: usize = @intCast(d.UR);
        const uc_u: usize = @intCast(d.UC);
        const sr_u: usize = @intCast(st_r);
        const sc_u: usize = @intCast(st_c);
        for (0..ur_u) |r| {
            for (0..uc_u) |c| {
                want[(r + sr_u) * dc_u + (c + sc_u)] = upd_log[r * uc_u + c];
            }
        }

        var cb = try ctx.beginCommandBuffer(true);
        defer cb.release();
        var enc = try cb.beginCompute();
        try qs.ops.sliceUpdate(ctx.dev, &ctx.pipelines, &enc, dst.tensor, upd.tensor, &.{ st_r, st_c });
        enc.end();
        _ = try cb.commitAndWait();

        try dst.expectEqual(u16, want);
        try case.finish();
    }

    // 3. copyStrided: strided src (inner stride >= 2 AND transposed view) into contiguous dst.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_1403 });
        defer case.deinit();
        const d = try case.dims(.{ .R = 7, .C = 11 });
        const src_base = try case.input("src_base", .bfloat16, &.{ d.R, d.C }, .{
            .layout = .packed_no_contract,
        });
        const src_strided = try case.input("src_strided", .bfloat16, &.{ d.R, d.C }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.copy_strided_contract, .src, .generic_nd),
        });
        const dst_trans = try case.output("dst_trans", .bfloat16, &.{ d.C, d.R }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.copy_strided_contract, .dst, .generic_nd),
        });
        const dst_strided = try case.output("dst_strided", .bfloat16, &.{ d.R, d.C }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.copy_strided_contract, .dst, .generic_nd),
        });

        var src_trans = src_base.tensor;
        src_trans.shape[0] = d.C;
        src_trans.shape[1] = d.R;
        src_trans.strides[0] = 1;
        src_trans.strides[1] = d.C;

        var cb = try ctx.beginCommandBuffer(true);
        defer cb.release();
        var enc = try cb.beginCompute();
        try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, src_trans, dst_trans.tensor);
        try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, src_strided.tensor, dst_strided.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        const sb = try src_base.logical(u16);
        const r_u: usize = @intCast(d.R);
        const c_u: usize = @intCast(d.C);
        const want_t = try std.testing.allocator.alloc(u16, r_u * c_u);
        defer std.testing.allocator.free(want_t);
        for (0..c_u) |r| {
            for (0..r_u) |c| {
                want_t[r * r_u + c] = sb[c * c_u + r];
            }
        }
        try dst_trans.expectEqual(u16, want_t);
        try dst_strided.expectEqual(u16, try src_strided.logical(u16));
        try case.finish();
    }
}

// ============================================================================
// #667 quickgroup-elem Slice 2 (#651): 18 previously untested movement kernels
// (qs_where_{u8,u16,u64}, qs_arange_{bf16,f16,i32,u32}, qs_fill_{u8,u16},
//  qs_pad_{u8,u64}, qs_elem_slice_update_{u8,u16,u32,u64},
//  qs_dyn_slice_update_{u8,u16,u64})
// ============================================================================

fn elemSlice2EvalAndRead(comptime T: type, arr: qs.mlx.mlx_array, n: usize) ![]const T {
    const m = qs.mlx;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(arr));
    try std.testing.expectEqual(n, m.mlx_array_size(arr));
    const ptr: ?[*]const T = switch (T) {
        u8 => m.mlx_array_data_uint8(arr),
        u16 => m.mlx_array_data_uint16(arr),
        f16 => m.mlx_array_data_float16(arr),
        i32 => m.mlx_array_data_int32(arr),
        u32 => m.mlx_array_data_uint32(arr),
        u64 => m.mlx_array_data_uint64(arr),
        else => @compileError("unsupported elemSlice2EvalAndRead type"),
    };
    try std.testing.expect(ptr != null);
    return ptr.?[0..n];
}

test "gpu: #667 qs_elem_slice2 where (u8, u16, u64) contiguous + 3-way broadcast exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 3-way broadcast: cond [3, 1, 5], a [1, 4, 5], b [3, 4, 1] -> [3, 4, 5] (60 elems)
    // plus contiguous [15] -> exercises both is_contig=0 (qs_decode_where) and is_contig=1.
    var cond_bc: [3 * 5]bool = undefined;
    for (&cond_bc, 0..) |*v, i| v.* = ((i * 5 + 2) % 3) != 0;
    var cond_ct: [15]bool = undefined;
    for (&cond_ct, 0..) |*v, i| v.* = ((i * 7 + 1) % 4) < 2;

    const sh_c = [_]c_int{ 3, 1, 5 };
    const sh_a = [_]c_int{ 1, 4, 5 };
    const sh_b = [_]c_int{ 3, 4, 1 };
    const sh_15 = [_]c_int{15};

    const cond_bc_arr = m.mlx_array_new_data(@ptrCast(&cond_bc), &sh_c, 3, .bool_);
    defer _ = m.mlx_array_free(cond_bc_arr);
    const cond_ct_arr = m.mlx_array_new_data(@ptrCast(&cond_ct), &sh_15, 1, .bool_);
    defer _ = m.mlx_array_free(cond_ct_arr);

    // 1. qs_where_u8
    {
        var a_bc: [4 * 5]u8 = undefined;
        var b_bc: [3 * 4]u8 = undefined;
        for (&a_bc, 0..) |*v, i| v.* = @intCast((i * 11 + 17) & 0xFF);
        for (&b_bc, 0..) |*v, i| v.* = @intCast((i * 19 + 131) & 0xFF);
        const a_arr = m.mlx_array_new_data(@ptrCast(&a_bc), &sh_a, 3, .uint8);
        defer _ = m.mlx_array_free(a_arr);
        const b_arr = m.mlx_array_new_data(@ptrCast(&b_bc), &sh_b, 3, .uint8);
        defer _ = m.mlx_array_free(b_arr);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_where(&out, cond_bc_arr, a_arr, b_arr, s));
        const got = try elemSlice2EvalAndRead(u8, out, 60);
        for (0..3) |d0| for (0..4) |d1| for (0..5) |d2| {
            const ref = if (cond_bc[d0 * 5 + d2]) a_bc[d1 * 5 + d2] else b_bc[d0 * 4 + d1];
            try std.testing.expectEqual(ref, got[(d0 * 4 + d1) * 5 + d2]);
        };

        var a_ct: [15]u8 = undefined;
        var b_ct: [15]u8 = undefined;
        for (&a_ct, 0..) |*v, i| v.* = @intCast((i * 13 + 5) & 0xFF);
        for (&b_ct, 0..) |*v, i| v.* = @intCast((i * 23 + 140) & 0xFF);
        const ac = m.mlx_array_new_data(@ptrCast(&a_ct), &sh_15, 1, .uint8);
        defer _ = m.mlx_array_free(ac);
        const bc = m.mlx_array_new_data(@ptrCast(&b_ct), &sh_15, 1, .uint8);
        defer _ = m.mlx_array_free(bc);
        var out_ct = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_ct);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_where(&out_ct, cond_ct_arr, ac, bc, s));
        const got_ct = try elemSlice2EvalAndRead(u8, out_ct, 15);
        for (0..15) |i| try std.testing.expectEqual(if (cond_ct[i]) a_ct[i] else b_ct[i], got_ct[i]);
    }

    // 2. qs_where_u16
    {
        var a_bc: [4 * 5]u16 = undefined;
        var b_bc: [3 * 4]u16 = undefined;
        for (&a_bc, 0..) |*v, i| v.* = @intCast(0x1200 + i * 257);
        for (&b_bc, 0..) |*v, i| v.* = @intCast(0xA400 + i * 313);
        const a_arr = m.mlx_array_new_data(@ptrCast(&a_bc), &sh_a, 3, .uint16);
        defer _ = m.mlx_array_free(a_arr);
        const b_arr = m.mlx_array_new_data(@ptrCast(&b_bc), &sh_b, 3, .uint16);
        defer _ = m.mlx_array_free(b_arr);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_where(&out, cond_bc_arr, a_arr, b_arr, s));
        const got = try elemSlice2EvalAndRead(u16, out, 60);
        for (0..3) |d0| for (0..4) |d1| for (0..5) |d2| {
            const ref = if (cond_bc[d0 * 5 + d2]) a_bc[d1 * 5 + d2] else b_bc[d0 * 4 + d1];
            try std.testing.expectEqual(ref, got[(d0 * 4 + d1) * 5 + d2]);
        };
    }

    // 3. qs_where_u64 (distinct upper and lower 32-bit halves)
    {
        var a_bc: [4 * 5]u64 = undefined;
        var b_bc: [3 * 4]u64 = undefined;
        for (&a_bc, 0..) |*v, i| v.* = (@as(u64, 0x1100_0000 + i * 19) << 32) | @as(u64, 0x2200_0000 + i * 37);
        for (&b_bc, 0..) |*v, i| v.* = (@as(u64, 0xCC00_0000 + i * 29) << 32) | @as(u64, 0xDD00_0000 + i * 41);
        const a_arr = m.mlx_array_new_data(@ptrCast(&a_bc), &sh_a, 3, .uint64);
        defer _ = m.mlx_array_free(a_arr);
        const b_arr = m.mlx_array_new_data(@ptrCast(&b_bc), &sh_b, 3, .uint64);
        defer _ = m.mlx_array_free(b_arr);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_where(&out, cond_bc_arr, a_arr, b_arr, s));
        const got = try elemSlice2EvalAndRead(u64, out, 60);
        for (0..3) |d0| for (0..4) |d1| for (0..5) |d2| {
            const ref = if (cond_bc[d0 * 5 + d2]) a_bc[d1 * 5 + d2] else b_bc[d0 * 4 + d1];
            try std.testing.expectEqual(ref, got[(d0 * 4 + d1) * 5 + d2]);
        };
    }
}

test "gpu: arange refuses bool and a length above INT_MAX, and takes an infinite step as stock does" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const inf = std.math.inf(f64);

    // Stock's arange (ops.cpp) refuses bool before anything else, so even at length 0.
    {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expect(m.mlx_arange(&out, 0, 0, 1, .bool_, s) != 0);
    }
    // It refuses ceil((stop - start) / step) > INT_MAX.
    {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expect(m.mlx_arange(&out, 0, 3e9, 1, .float32, s) != 0);
    }
    // An infinite step toward stop gives one element, start in the output dtype.
    {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&out, 2.75, 10, inf, .int32, s));
        const got = try elemSlice2EvalAndRead(i32, out, 1);
        try std.testing.expectEqual(@as(i32, 2), got[0]);
    }
    {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&out, 2.75, -10, -inf, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try std.testing.expectEqual(@as(usize, 1), m.mlx_array_size(out));
        try std.testing.expectEqual(@as(f32, 2.75), m.mlx_array_data_float32(out).?[0]);
    }
    // Away from stop, it gives none.
    {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&out, 2.75, 10, -inf, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try std.testing.expectEqual(@as(usize, 0), m.mlx_array_size(out));
    }
}

test "gpu: #667 qs_elem_slice2 arange (bf16, f16, i32, u32) + fill (u8, u16) exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1. qs_arange_bf16: non-bf16-exact start/step so RNE differs from truncation on 3/14
    //    elements, with exact quotient 14.0 so mlx_array_size == n kills floor+1 count bugs.
    //    Stock steps by bf16(start + step) - bf16(start), not by bf16(step). The reference rounds
    //    once from f32; on these inputs that equals stock's in-dtype kernel, and the arange.p6/p7
    //    parity rows pin the kernel arithmetic itself.
    {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        const start: f64 = -7.0234375;
        const stop: f64 = 12.28125;
        const step: f64 = 1.37890625;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&out, start, stop, step, .bfloat16, s));
        const n: usize = 14; // ceil((12.28125 - (-7.0234375)) / 1.37890625) = ceil(14.0) = 14
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try std.testing.expectEqual(n, m.mlx_array_size(out));
        const got = m.mlx_array_data_bfloat16(out).?[0..n];
        const start_bf = qs.bf16ToF32(qs.f32ToBf16(@floatCast(start)));
        const step_bf = qs.bf16ToF32(qs.f32ToBf16(qs.bf16ToF32(qs.f32ToBf16(@floatCast(start + step))) - start_bf));
        for (0..n) |i| {
            try std.testing.expectEqual(qs.f32ToBf16(start_bf + @as(f32, @floatFromInt(i)) * step_bf), got[i]);
        }
    }

    // 2. qs_arange_f16: descending non-f16-exact step (10/13 differ from f16-via-bf16, 4/13 round up).
    //    Stock steps by f16(start + step) - f16(start), not by f16(step). As in case 1, the
    //    reference rounds once from f32, which equals stock's kernel on these inputs.
    {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        const start: f64 = 9.005859375;
        const stop: f64 = -8.0;
        const step: f64 = -1.37548828125;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&out, start, stop, step, .float16, s));
        const n: usize = 13; // ceil(17.005859375 / 1.37548828125) = ceil(12.3635...) = 13
        const got = try elemSlice2EvalAndRead(f16, out, n);
        const start_h: f16 = @floatCast(start);
        const step_h: f16 = @as(f16, @floatCast(start + step)) - start_h;
        for (0..n) |i| {
            const ref_f: f32 = @as(f32, start_h) + @as(f32, @floatFromInt(i)) * @as(f32, step_h);
            const ref_h: f16 = @floatCast(ref_f);
            try std.testing.expectEqual(@as(u16, @bitCast(ref_h)), @as(u16, @bitCast(got[i])));
        }
    }

    // 3. qs_arange_i32: negative start and descending negative step (kills abs(start_i) mutant).
    {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&out, -17.0, -55.0, -5.0, .int32, s));
        const n: usize = 8; // -17, -22, -27, -32, -37, -42, -47, -52
        const got = try elemSlice2EvalAndRead(i32, out, n);
        for (0..n) |i| {
            const ref: i32 = -17 + @as(i32, @intCast(i)) * (-5);
            try std.testing.expectEqual(ref, got[i]);
        }
    }

    // 4. qs_arange_u32: > 2^31 start with non-unit step (kills float32-path precision loss and saturating signed cast).
    {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        const start_u: u32 = 0x8000_0005;
        const step_u: u32 = 7;
        const n: usize = 11;
        const stop_f: f64 = @floatFromInt(@as(u64, start_u) + @as(u64, step_u) * n);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&out, @floatFromInt(start_u), stop_f, @floatFromInt(step_u), .uint32, s));
        const got = try elemSlice2EvalAndRead(u32, out, n);
        for (0..n) |i| {
            try std.testing.expectEqual(start_u + @as(u32, @intCast(i)) * step_u, got[i]);
        }
    }

    // 5. qs_fill_u8: len=37 (nbytes=37 < 64 and not multiple of 8 -> bypasses qs_fill_u64/u128x4).
    {
        const val_u8: u8 = 0xA7;
        const val_arr = m.mlx_array_new_data(@ptrCast(&val_u8), null, 0, .uint8);
        defer _ = m.mlx_array_free(val_arr);
        const sh = [_]c_int{37};
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&out, &sh, 1, val_arr, .uint8, s));
        const got = try elemSlice2EvalAndRead(u8, out, 37);
        for (got) |v| try std.testing.expectEqual(val_u8, v);
    }

    // 6. qs_fill_u16: len=23 (nbytes=46 < 64 and not multiple of 8 -> bypasses qs_fill_u64/u128x4).
    {
        const val_u16: u16 = 0xBEEF;
        const val_arr = m.mlx_array_new_data(@ptrCast(&val_u16), null, 0, .uint16);
        defer _ = m.mlx_array_free(val_arr);
        const sh = [_]c_int{23};
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&out, &sh, 1, val_arr, .uint16, s));
        const got = try elemSlice2EvalAndRead(u16, out, 23);
        for (got) |v| try std.testing.expectEqual(val_u16, v);
    }
}

test "gpu: #667 qs_elem_slice2 pad (u8, u64) strided constant + edge exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // Padded backing [3, 7] -> slice [0..3, 1..5] -> [3, 4] -> transpose [1, 0] -> [4, 3]
    // (non-contiguous strides [1, 7], non-zero byte_offset). Pad axes [0, 1] with
    // low=[2, 1], high=[1, 3] -> output shape [7, 7].
    const sh_back = [_]c_int{ 3, 7 };
    const st = [_]c_int{ 0, 1 };
    const sp = [_]c_int{ 3, 5 };
    const sr = [_]c_int{ 1, 1 };
    const perm = [_]c_int{ 1, 0 };
    const axes = [_]c_int{ 0, 1 };
    const lo = [_]c_int{ 2, 1 };
    const hi = [_]c_int{ 1, 3 };

    // 1. qs_pad_u8 (constant + edge)
    {
        var back: [3 * 7]u8 = undefined;
        for (&back, 0..) |*v, i| v.* = @intCast(0x20 + i * 7);
        const base = m.mlx_array_new_data(@ptrCast(&back), &sh_back, 2, .uint8);
        defer _ = m.mlx_array_free(base);
        var sl = m.mlx_array_new();
        defer _ = m.mlx_array_free(sl);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&sl, base, &st, 2, &sp, 2, &sr, 2, s));
        var tr = m.mlx_array_new();
        defer _ = m.mlx_array_free(tr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&tr, sl, &perm, 2, s));

        const pv_u8: u8 = 0xC3;
        const pv_arr = m.mlx_array_new_data(@ptrCast(&pv_u8), null, 0, .uint8);
        defer _ = m.mlx_array_free(pv_arr);

        for ([_][:0]const u8{ "constant", "edge" }) |mode| {
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad(&out, tr, &axes, 2, &lo, 2, &hi, 2, pv_arr, mode, s));
            const got = try elemSlice2EvalAndRead(u8, out, 7 * 7);
            for (0..7) |r| for (0..7) |c| {
                const sr_i: i32 = @as(i32, @intCast(r)) - 2;
                const sc_i: i32 = @as(i32, @intCast(c)) - 1;
                const oob = (sr_i < 0 or sr_i >= 4 or sc_i < 0 or sc_i >= 3);
                const expected: u8 = if (oob and std.mem.eql(u8, mode, "constant"))
                    pv_u8
                else blk: {
                    const cr: usize = @intCast(std.math.clamp(sr_i, 0, 3));
                    const cc: usize = @intCast(std.math.clamp(sc_i, 0, 2));
                    break :blk back[cc * 7 + (cr + 1)];
                };
                try std.testing.expectEqual(expected, got[r * 7 + c]);
            };
        }
    }

    // 2. qs_pad_u64 (constant with full 64-bit pad value + edge)
    {
        var back: [3 * 7]u64 = undefined;
        for (&back, 0..) |*v, i| {
            v.* = (@as(u64, 0x9000_0000 + i * 31) << 32) | @as(u64, 0x0500_0000 + i * 47);
        }
        const base = m.mlx_array_new_data(@ptrCast(&back), &sh_back, 2, .uint64);
        defer _ = m.mlx_array_free(base);
        var sl = m.mlx_array_new();
        defer _ = m.mlx_array_free(sl);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&sl, base, &st, 2, &sp, 2, &sr, 2, s));
        var tr = m.mlx_array_new();
        defer _ = m.mlx_array_free(tr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&tr, sl, &perm, 2, s));

        const pv_u64: u64 = 0xCAFE_BABE_1234_5678;
        const pv_arr = m.mlx_array_new_data(@ptrCast(&pv_u64), null, 0, .uint64);
        defer _ = m.mlx_array_free(pv_arr);

        for ([_][:0]const u8{ "constant", "edge" }) |mode| {
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad(&out, tr, &axes, 2, &lo, 2, &hi, 2, pv_arr, mode, s));
            const got = try elemSlice2EvalAndRead(u64, out, 7 * 7);
            for (0..7) |r| for (0..7) |c| {
                const sr_i: i32 = @as(i32, @intCast(r)) - 2;
                const sc_i: i32 = @as(i32, @intCast(c)) - 1;
                const oob = (sr_i < 0 or sr_i >= 4 or sc_i < 0 or sc_i >= 3);
                const expected: u64 = if (oob and std.mem.eql(u8, mode, "constant"))
                    pv_u64
                else blk: {
                    const cr: usize = @intCast(std.math.clamp(sr_i, 0, 3));
                    const cc: usize = @intCast(std.math.clamp(sc_i, 0, 2));
                    break :blk back[cc * 7 + (cr + 1)];
                };
                try std.testing.expectEqual(expected, got[r * 7 + c]);
            };
        }
    }
}

test "gpu: #667 qs_elem_slice2 elem_slice_update (u8, u16, u32, u64) stepped + transposed upd exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 3D dst [2, 6, 7], stepped slice [0..2:1, 1..6:2, 1..7:2] -> target slice shape [2, 3, 3].
    // step != 1 forces qs_elem_slice_update_{u8,u16,u32,u64} (bypassing ext.ops.sliceUpdate).
    // Update tensor is transposed from [2, 3, 3] with axes [0, 2, 1] so upd_strides are non-contiguous.
    const Helper = struct {
        fn run(comptime T: type, dt: m.mlx_dtype, base_seed: u64, upd_seed: u64, stream: m.mlx_stream) !void {
            var dst_h: [2 * 6 * 7]T = undefined;
            for (&dst_h, 0..) |*v, i| {
                const raw: u64 = base_seed +% @as(u64, @intCast(i * 17 + 3));
                v.* = if (T == u64) (raw << 32) | (raw ^ 0x55AA_1234) else @truncate(raw);
            }
            var upd_h: [2 * 3 * 3]T = undefined;
            for (&upd_h, 0..) |*v, i| {
                const raw: u64 = upd_seed +% @as(u64, @intCast(i * 29 + 7));
                v.* = if (T == u64) (raw << 32) | (raw ^ 0xA55A_9876) else @truncate(raw);
            }
            const dst_sh = [_]c_int{ 2, 6, 7 };
            const upd_sh = [_]c_int{ 2, 3, 3 };
            const dst_arr = m.mlx_array_new_data(@ptrCast(&dst_h), &dst_sh, 3, dt);
            defer _ = m.mlx_array_free(dst_arr);
            const upd_raw = m.mlx_array_new_data(@ptrCast(&upd_h), &upd_sh, 3, dt);
            defer _ = m.mlx_array_free(upd_raw);

            const perm = [_]c_int{ 0, 2, 1 };
            var upd_tr = m.mlx_array_new();
            defer _ = m.mlx_array_free(upd_tr);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&upd_tr, upd_raw, &perm, 3, stream));

            const st = [_]c_int{ 0, 1, 1 };
            const sp = [_]c_int{ 2, 6, 7 };
            const sr = [_]c_int{ 1, 2, 2 };
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&out, dst_arr, upd_tr, &st, 3, &sp, 3, &sr, 3, stream));

            var ref = dst_h;
            for (0..2) |b| for (0..3) |r| for (0..3) |c| {
                // upd_tr[b, r, c] == upd_h[b, c, r]
                ref[(b * 6 + (1 + r * 2)) * 7 + (1 + c * 2)] = upd_h[(b * 3 + c) * 3 + r];
            };
            const got = try elemSlice2EvalAndRead(T, out, dst_h.len);
            try std.testing.expectEqualSlices(T, &ref, got);
        }
    };

    try Helper.run(u8, .uint8, 0x10, 0xA0, s);
    try Helper.run(u16, .uint16, 0x1200, 0xB300, s);
    try Helper.run(u32, .uint32, 0x2000_1000, 0xD000_5000, s);
    try Helper.run(u64, .uint64, 0x3000_0001, 0xE000_0009, s);
}

test "gpu: #667 qs_elem_slice2 dyn_slice_update (u8, u16, u64) in-range, neg-wrap, clamp exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 3D dst [2, 6, 7], upd [2, 2, 3] (transposed from [2, 3, 2] -> non-contiguous upd_strides),
    // axes=[1, 2]. Exercises in-range [2, 3], negative wrap [-2, -4] -> [4, 3], and OOB clamp [-99, 99] -> [0, 4].
    const Helper = struct {
        fn run(comptime T: type, dt: m.mlx_dtype, base_seed: u64, upd_seed: u64, stream: m.mlx_stream) !void {
            var dst_h: [2 * 6 * 7]T = undefined;
            for (&dst_h, 0..) |*v, i| {
                const raw: u64 = base_seed +% @as(u64, @intCast(i * 13 + 5));
                v.* = if (T == u64) (raw << 32) | (raw ^ 0x1122_3344) else @truncate(raw);
            }
            var upd_h: [2 * 3 * 2]T = undefined;
            for (&upd_h, 0..) |*v, i| {
                const raw: u64 = upd_seed +% @as(u64, @intCast(i * 23 + 9));
                v.* = if (T == u64) (raw << 32) | (raw ^ 0x8877_6655) else @truncate(raw);
            }
            const dst_sh = [_]c_int{ 2, 6, 7 };
            const upd_sh = [_]c_int{ 2, 3, 2 };
            const dst_arr = m.mlx_array_new_data(@ptrCast(&dst_h), &dst_sh, 3, dt);
            defer _ = m.mlx_array_free(dst_arr);
            const upd_raw = m.mlx_array_new_data(@ptrCast(&upd_h), &upd_sh, 3, dt);
            defer _ = m.mlx_array_free(upd_raw);

            const perm = [_]c_int{ 0, 2, 1 };
            var upd_tr = m.mlx_array_new();
            defer _ = m.mlx_array_free(upd_tr);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&upd_tr, upd_raw, &perm, 3, stream));

            const axes = [_]c_int{ 1, 2 };
            const cases = [_]struct { starts: [2]i32, eff: [2]usize }{
                .{ .starts = .{ 2, 3 }, .eff = .{ 2, 3 } },
                .{ .starts = .{ -2, -4 }, .eff = .{ 4, 3 } },
                .{ .starts = .{ -99, 99 }, .eff = .{ 0, 4 } },
            };
            const st_sh = [_]c_int{2};
            for (cases) |tc| {
                const st_arr = m.mlx_array_new_data(@ptrCast(&tc.starts), &st_sh, 1, .int32);
                defer _ = m.mlx_array_free(st_arr);

                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_dynamic(&out, dst_arr, upd_tr, st_arr, &axes, 2, stream));

                var ref = dst_h;
                for (0..2) |b| for (0..2) |r| for (0..3) |c| {
                    // upd_tr[b, r, c] == upd_h[b, c, r]
                    ref[(b * 6 + (tc.eff[0] + r)) * 7 + (tc.eff[1] + c)] = upd_h[(b * 3 + c) * 2 + r];
                };
                const got = try elemSlice2EvalAndRead(T, out, dst_h.len);
                try std.testing.expectEqualSlices(T, &ref, got);
            }
        }
    };

    try Helper.run(u8, .uint8, 0x11, 0xC0, s);
    try Helper.run(u16, .uint16, 0x2100, 0xD400, s);
    try Helper.run(u32, .uint32, 0x3000_0001, 0xE000_0005, s);
    try Helper.run(u64, .uint64, 0x4000_0003, 0xF000_0007, s);
}

// ============================================================================
// #667 quickgroup-elem Slice 3b (#653): 6 remaining copy-into-slice / tile
// kernels (qs_copy_into_slice_{u8,u64}, qs_tile_general_{u8,u16,u64},
// qs_tile_vec16)
// ============================================================================

fn elemSlice3bExpectShape(arr: qs.mlx.mlx_array, expected: []const c_int) !void {
    const m = qs.mlx;
    try std.testing.expectEqual(expected.len, m.mlx_array_ndim(arr));
    for (expected, 0..) |dim, d| {
        try std.testing.expectEqual(dim, m.mlx_array_dim(arr, @intCast(d)));
    }
}

test "gpu: #667 qs_elem_slice3b copy_into_slice (u8, u64) strided 3-way concat exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // Concatenate 3 3D arrays along middle axis=1: [2,2,5] + [2,3,5] (non-contig slice+transpose)
    // + [2,4,5] -> [2,9,5]. Non-contiguous input forces qs_copy_into_slice_u8 (bypassing
    // ext.ops.concatAxis); 8-byte dtype always dispatches qs_copy_into_slice_u64.
    const Helper = struct {
        fn run(comptime T: type, dt: m.mlx_dtype, seed: u64, stream: m.mlx_stream) !void {
            var a0_h: [2 * 2 * 5]T = undefined;
            for (&a0_h, 0..) |*v, i| {
                const raw = seed +% @as(u64, @intCast(i * 11 + 1));
                v.* = if (T == u64) (raw << 32) | (raw ^ 0x1357_2468) else @truncate(raw);
            }
            // Backing [2, 7, 5] -> slice [0..2, 1..6, 1..4] -> [2, 5, 3] -> transpose [0, 2, 1] -> [2, 3, 5]
            var a1_back: [2 * 7 * 5]T = undefined;
            for (&a1_back, 0..) |*v, i| {
                const raw = (seed +% 0x40) +% @as(u64, @intCast(i * 19 + 3));
                v.* = if (T == u64) (raw << 32) | (raw ^ 0x9ABC_DEF0) else @truncate(raw);
            }
            var a2_h: [2 * 4 * 5]T = undefined;
            for (&a2_h, 0..) |*v, i| {
                const raw = (seed +% 0x90) +% @as(u64, @intCast(i * 23 + 7));
                v.* = if (T == u64) (raw << 32) | (raw ^ 0x55AA_33CC) else @truncate(raw);
            }

            const sh0 = [_]c_int{ 2, 2, 5 };
            const sh1b = [_]c_int{ 2, 7, 5 };
            const sh2 = [_]c_int{ 2, 4, 5 };
            const a0 = m.mlx_array_new_data(@ptrCast(&a0_h), &sh0, 3, dt);
            defer _ = m.mlx_array_free(a0);
            const a1_base = m.mlx_array_new_data(@ptrCast(&a1_back), &sh1b, 3, dt);
            defer _ = m.mlx_array_free(a1_base);
            const a2 = m.mlx_array_new_data(@ptrCast(&a2_h), &sh2, 3, dt);
            defer _ = m.mlx_array_free(a2);

            const st = [_]c_int{ 0, 1, 1 };
            const sp = [_]c_int{ 2, 6, 4 };
            const sr = [_]c_int{ 1, 1, 1 };
            var a1_sl = m.mlx_array_new();
            defer _ = m.mlx_array_free(a1_sl);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&a1_sl, a1_base, &st, 3, &sp, 3, &sr, 3, stream));
            const perm = [_]c_int{ 0, 2, 1 };
            var a1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(a1);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&a1, a1_sl, &perm, 3, stream));

            const vec = m.mlx_vector_array_new();
            defer _ = m.mlx_vector_array_free(vec);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_append_value(vec, a0));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_append_value(vec, a1));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_append_value(vec, a2));

            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&out, vec, 1, stream));
            try elemSlice3bExpectShape(out, &.{ 2, 9, 5 });
            const got = try elemSlice2EvalAndRead(T, out, 2 * 9 * 5);

            for (0..2) |b| for (0..9) |r| for (0..5) |c| {
                const expected: T = if (r < 2)
                    a0_h[(b * 2 + r) * 5 + c]
                else if (r < 5)
                    // a1[b, r-2, c] = a1_sl[b, c, r-2] = a1_back[b, c+1, (r-2)+1]
                    a1_back[(b * 7 + (c + 1)) * 5 + (r - 1)]
                else
                    a2_h[(b * 4 + (r - 5)) * 5 + c];
                try std.testing.expectEqual(expected, got[(b * 9 + r) * 5 + c]);
            };
        }
    };

    try Helper.run(u8, .uint8, 0x05, s);
    try Helper.run(u64, .uint64, 0x7000_0001, s);
}

test "gpu: #667 qs_elem_slice3b tile (general u8/u16/u64 + vec16) padded/strided exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1-3. qs_tile_general_{u8,u16,u64}: non-16B-aligned inner widths (5B, 10B, 24B) + transposed
    //      strided inputs guarantee bypass of qs_tile_vec16 and exercise qs_tile_coord strides.
    const GenHelper = struct {
        fn run(comptime T: type, dt: m.mlx_dtype, comptime C: usize, seed: u64, stream: m.mlx_stream) !void {
            // Backing [2, C+2, 5] -> slice [0..2, 1..C+1, 1..4] -> [2, C, 3] -> transpose [0, 2, 1] -> [2, 3, C]
            const B1 = C + 2;
            var back: [2 * B1 * 5]T = undefined;
            for (&back, 0..) |*v, i| {
                const raw = seed +% @as(u64, @intCast(i * 17 + 5));
                v.* = if (T == u64) (raw << 32) | (raw ^ 0xA5A5_1234) else @truncate(raw);
            }
            const sh_b = [_]c_int{ 2, @intCast(B1), 5 };
            const base = m.mlx_array_new_data(@ptrCast(&back), &sh_b, 3, dt);
            defer _ = m.mlx_array_free(base);

            const st = [_]c_int{ 0, 1, 1 };
            const sp = [_]c_int{ 2, @intCast(C + 1), 4 };
            const sr = [_]c_int{ 1, 1, 1 };
            var sl = m.mlx_array_new();
            defer _ = m.mlx_array_free(sl);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&sl, base, &st, 3, &sp, 3, &sr, 3, stream));
            const perm = [_]c_int{ 0, 2, 1 };
            var tr = m.mlx_array_new();
            defer _ = m.mlx_array_free(tr);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&tr, sl, &perm, 3, stream));

            const reps = [_]c_int{ 2, 3, 2 };
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_tile(&out, tr, &reps, 3, stream));
            try elemSlice3bExpectShape(out, &.{ 4, 9, @intCast(C * 2) });

            const got = try elemSlice2EvalAndRead(T, out, 4 * 9 * (C * 2));
            for (0..4) |b| for (0..9) |r| for (0..C * 2) |c| {
                const sb = b % 2;
                const sr_i = r % 3;
                const sc = c % C;
                // tr[sb, sr_i, sc] = sl[sb, sc, sr_i] = back[sb, sc+1, sr_i+1]
                const expected = back[(sb * B1 + (sc + 1)) * 5 + (sr_i + 1)];
                try std.testing.expectEqual(expected, got[(b * 9 + r) * (C * 2) + c]);
            };
        }
    };

    try GenHelper.run(u8, .uint8, 5, 0x10, s); // inner = 5B
    try GenHelper.run(u16, .uint16, 5, 0x2200, s); // inner = 10B
    try GenHelper.run(u64, .uint64, 3, 0x8000_0001, s); // inner = 24B

    // 4. qs_tile_vec16: 16B-aligned contiguous inner dim (16 uint16 = 32B) with padded 16B-aligned
    //    outer stride ([2, 5, 16] sliced to [2, 3, 16] -> outer stride 160B, byte_offset=0).
    //    Exercises both rep[last]==1 (out_inner_v4 == in_inner_v4) and rep[last]==3 (col % in_inner_v4).
    {
        var back: [2 * 5 * 16]u16 = undefined;
        for (&back, 0..) |*v, i| v.* = @intCast(0x3000 + i * 29 + 7);
        const sh_b = [_]c_int{ 2, 5, 16 };
        const base = m.mlx_array_new_data(@ptrCast(&back), &sh_b, 3, .uint16);
        defer _ = m.mlx_array_free(base);

        // Slice [0..2, 0..3, 0..16] -> shape [2, 3, 16], strides [80, 16, 1], byte_offset=0.
        const st = [_]c_int{ 0, 0, 0 };
        const sp = [_]c_int{ 2, 3, 16 };
        const sr = [_]c_int{ 1, 1, 1 };
        var view = m.mlx_array_new();
        defer _ = m.mlx_array_free(view);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&view, base, &st, 3, &sp, 3, &sr, 3, s));

        for ([_]c_int{ 1, 3 }) |rep_last| {
            const reps = [_]c_int{ 2, 2, rep_last };
            const out_c: usize = @intCast(16 * rep_last);
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_tile(&out, view, &reps, 3, s));
            try elemSlice3bExpectShape(out, &.{ 4, 6, @intCast(out_c) });

            const got = try elemSlice2EvalAndRead(u16, out, 4 * 6 * out_c);
            for (0..4) |b| for (0..6) |r| for (0..out_c) |c| {
                const expected = back[((b % 2) * 5 + (r % 3)) * 16 + (c % 16)];
                try std.testing.expectEqual(expected, got[(b * 6 + r) * out_c + c]);
            };
        }
    }
}
