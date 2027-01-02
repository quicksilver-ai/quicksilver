//! Copy, layout and elementwise ops (embedTake, slice/concat, qs_ops_copy, cast, fill, tile, broadcast, sigmoid).
//! gpu_tests.zig imports this file.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const ops_host = @import("quickgroup_ops_host");
const quickmlx = @import("quickmlx");
const test_operands = @import("qs_test_support").test_operands;
const common = @import("qs_test_support").gpu_common;
const handleMissingDevice = common.handleMissingDevice;

test "gpu: embedTake & fused embedTakeTile (Qwen4 Seg-0 hc=4) 0-ULP bit-exact" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const LS = test_operands.LayoutSpec;

    // 1. Vectorized 16B-aligned path (H=2048, HC=4) with negative wrapping indices (`id < 0 -> id + V`,
    //    pinning `if (id < 0) id += int(p.V)` at qs_ops_copy.qk.hpp:32).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1111_2222 });
        defer case.deinit();

        const d = try case.dims(.{ .V = 128, .H = 2048, .M = 12, .HC = 4 });
        const V: usize = @intCast(d.V);
        const H: usize = @intCast(d.H);
        const M: usize = @intCast(d.M);
        const HC: u32 = @intCast(d.HC);

        const id_vals = [_]i32{ 5, -1, 39, -17, 73, -128, 107, -5, 13, 47, -64, 115 };
        const table = try case.input("table", .bfloat16, &.{ d.V, d.H }, .{
            .layout = LS.fromContract(ops_host.ops.embed_take_tile_contract, .table, .vec16_bf16),
        });
        const ids = try case.input("ids", .int32, &.{d.M}, .{
            .layout = LS.fromContract(ops_host.ops.embed_take_tile_contract, .ids, .vec16_bf16),
            .set = .{ .literal_i32 = &id_vals },
        });
        const out = try case.output("out", .bfloat16, &.{ d.M, d.HC * d.H }, .{
            .layout = LS.fromContract(ops_host.ops.embed_take_tile_contract, .out, .vec16_bf16),
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try ops_host.ops.embedTakeTile(ctx.dev, &ctx.pipelines, &enc, table.tensor, ids.tensor, out.tensor, HC);
        enc.end();
        _ = try cb.commitAndWait();

        const t_slice = try table.logical(u16);
        const want = try std.testing.allocator.alloc(u16, M * HC * H);
        defer std.testing.allocator.free(want);
        for (0..M) |m| {
            var id = id_vals[m];
            if (id < 0) id += @intCast(V);
            const row: usize = if (id >= 0 and @as(usize, @intCast(id)) < V) @intCast(id) else 0;
            for (0..HC) |c| {
                @memcpy(want[(m * HC + c) * H ..][0..H], t_slice[row * H ..][0..H]);
            }
        }
        try out.expectEqual(u16, want);
        try case.finish();
    }

    // 2. Non-8-aligned scalar branch (`H = 19`, `HC = 3`, exercising qs_ops_copy.qk.hpp:49-54 + negative wrap).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1111_2223 });
        defer case.deinit();

        const d = try case.dims(.{ .V = 11, .H = 19, .M = 5, .HC = 3 });
        const V: usize = @intCast(d.V);
        const H: usize = @intCast(d.H);
        const M: usize = @intCast(d.M);
        const HC: u32 = @intCast(d.HC);

        const id_vals = [_]i32{ 4, -1, 9, -11, 2 };
        const table = try case.input("table_s", .bfloat16, &.{ d.V, d.H }, .{
            .layout = LS.fromContract(ops_host.ops.embed_take_tile_contract, .table, .scalar_bf16),
        });
        const ids = try case.input("ids_s", .int32, &.{d.M}, .{
            .layout = LS.fromContract(ops_host.ops.embed_take_tile_contract, .ids, .scalar_bf16),
            .set = .{ .literal_i32 = &id_vals },
        });
        const out = try case.output("out_s", .bfloat16, &.{ d.M, d.HC * d.H }, .{
            .layout = LS.fromContract(ops_host.ops.embed_take_tile_contract, .out, .scalar_bf16),
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try ops_host.ops.embedTakeTile(ctx.dev, &ctx.pipelines, &enc, table.tensor, ids.tensor, out.tensor, HC);
        enc.end();
        _ = try cb.commitAndWait();

        const t_slice = try table.logical(u16);
        const want = try std.testing.allocator.alloc(u16, M * HC * H);
        defer std.testing.allocator.free(want);
        for (0..M) |m| {
            var id = id_vals[m];
            if (id < 0) id += @intCast(V);
            const row: usize = if (id >= 0 and @as(usize, @intCast(id)) < V) @intCast(id) else 0;
            for (0..HC) |c| {
                @memcpy(want[(m * HC + c) * H ..][0..H], t_slice[row * H ..][0..H]);
            }
        }
        try out.expectEqual(u16, want);
        try case.finish();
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
        .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.strided_slice_copy_bf16_contract, .src, .metal),
    });
    const dst = try case.output("dst", .bfloat16, &.{ sd.B * sd.E_d, sd.H }, .{
        .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.strided_slice_copy_bf16_contract, .dst, .metal),
    });

    // 2. Concat `[outer=2, a_dim=3, inner=8]` + `[outer=2, b_dim=5, inner=8]` (distinct dims + vec16).
    const cd = try case.dims(.{ .OUTER = 2, .A = 3, .B_DIM = 5, .INNER = 8 });
    const ca = try case.input("ca", .bfloat16, &.{ cd.OUTER, cd.A, cd.INNER }, .{
        .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.concat_axis2_contract, .a, .vec16),
    });
    const cb_t = try case.input("cb", .bfloat16, &.{ cd.OUTER, cd.B_DIM, cd.INNER }, .{
        .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.concat_axis2_contract, .b, .vec16),
    });
    const co = try case.output("co", .bfloat16, &.{ cd.OUTER, cd.A + cd.B_DIM, cd.INNER }, .{
        .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.concat_axis2_contract, .out, .vec16),
    });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try ops_host.ops.stridedSliceCopyBf16(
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
    try ops_host.ops.concatAxis2(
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

fn refSigmoidMlxBf16(bits: u16, fp32_mode: common.Fp32SubnormalMode) u16 {
    const xf: f32 = qs.bf16ToF32(bits);
    const ax_u16: u16 = qs.f32ToBf16(@abs(xf));
    const ex_u16: u16 = qs.f32ToBf16(@exp(qs.bf16ToF32(ax_u16)));
    const den_u16: u16 = qs.f32ToBf16(1.0 + qs.bf16ToF32(ex_u16));
    const y_raw: f32 = 1.0 / qs.bf16ToF32(den_u16);
    // On `.ftz` GPUs `1.0f / den` flushes FP32 subnormals to 0.0; on `.ieee_subnormals` GPUs
    // it preserves exact IEEE-754 subnormals before rounding to BF16.
    const y_val: f32 = if (fp32_mode == .ftz and @abs(y_raw) < std.math.floatMin(f32)) 0.0 else y_raw;
    const y_u16: u16 = qs.f32ToBf16(y_val);
    return if (xf < 0.0) y_u16 else qs.f32ToBf16(1.0 - qs.bf16ToF32(y_u16));
}

test "gpu: Wave 5 sigmoid MathOrder.mlx exact across all 65,536 BF16 bit patterns" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const fp32_mode = try common.probeFp32SubnormalMode(&ctx, qs.op_contract.mintTestTicket());
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_5101 });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    const d = try case.dims(.{ .TOTAL = 65536 });
    const all_bits = try std.testing.allocator.alloc(u16, 65536);
    defer std.testing.allocator.free(all_bits);
    for (all_bits, 0..) |*v, idx| v.* = @intCast(idx);

    const src = try case.input("src", .bfloat16, &.{d.TOTAL}, .{
        .layout = LS.fromContract(ops_host.ops.sigmoid_contract, .src, .metal_mlx_bf16),
        .set = .{ .literal_u16 = all_bits },
    });
    const dst1 = try case.output("dst1", .bfloat16, &.{d.TOTAL}, .{
        .layout = LS.fromContract(ops_host.ops.sigmoid_contract, .dst, .metal_mlx_bf16),
    });
    const dst2 = try case.output("dst2", .bfloat16, &.{d.TOTAL}, .{
        .layout = LS.fromContract(ops_host.ops.sigmoid_contract, .dst, .metal_mlx_bf16),
    });

    inline for (.{ dst1, dst2 }) |dst| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try ops_host.ops.sigmoid(ctx.dev, &ctx.pipelines, &enc, src.tensor, dst.tensor, .mlx);
        enc.end();
        _ = try cb.commitAndWait();
    }

    try dst1.expectSameAs(u16, dst2);

    const d1 = try dst1.logical(u16);
    const want = try std.testing.allocator.alloc(u16, 65536);
    defer std.testing.allocator.free(want);
    for (0..65536) |idx| {
        const bits: u16 = @intCast(idx);
        if ((bits & 0x7fff) > 0x7f80) {
            // NaN input must produce a NaN output; record actual NaN payload for exact slice check.
            try std.testing.expect((d1[idx] & 0x7fff) > 0x7f80);
            want[idx] = d1[idx];
        } else {
            want[idx] = refSigmoidMlxBf16(bits, fp32_mode);
        }
    }
    try dst1.expectEqual(u16, want);
    try dst2.expectEqual(u16, want);
    try case.finish();
}

test "gpu: #667 qs_ops_copy concat2 u8/u16/u32/vec16 bit-exact + guard tail" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_5201 });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    // 1. qs_concat2_u8: outer=3, a_dim=2, b_dim=4, inner=5 (inner_bytes=5, scalar u8 path).
    const d8 = try case.dims(.{ .O = 3, .A = 2, .B = 4, .IN = 5 });
    const u8_a = try case.input("u8_a", .uint8, &.{ d8.O, d8.A, d8.IN }, .{ .layout = LS.fromContract(ops_host.ops.concat_axis2_contract, .a, .scalar) });
    const u8_b = try case.input("u8_b", .uint8, &.{ d8.O, d8.B, d8.IN }, .{ .layout = LS.fromContract(ops_host.ops.concat_axis2_contract, .b, .scalar) });
    const u8_o = try case.output("u8_o", .uint8, &.{ d8.O, d8.A + d8.B, d8.IN }, .{ .layout = LS.fromContract(ops_host.ops.concat_axis2_contract, .out, .scalar) });

    // 2. qs_concat2_u16: outer=3, a_dim=2, b_dim=4, inner=5 (inner_bytes=10, scalar u16 path).
    const u16_a = try case.input("u16_a", .bfloat16, &.{ d8.O, d8.A, d8.IN }, .{ .layout = LS.fromContract(ops_host.ops.concat_axis2_contract, .a, .scalar) });
    const u16_b = try case.input("u16_b", .bfloat16, &.{ d8.O, d8.B, d8.IN }, .{ .layout = LS.fromContract(ops_host.ops.concat_axis2_contract, .b, .scalar) });
    const u16_o = try case.output("u16_o", .bfloat16, &.{ d8.O, d8.A + d8.B, d8.IN }, .{ .layout = LS.fromContract(ops_host.ops.concat_axis2_contract, .out, .scalar) });

    // 3. qs_concat2_u32: outer=2, a_dim=3, b_dim=5, inner=7 (inner_bytes=28, scalar u32 path).
    const d32 = try case.dims(.{ .O = 2, .A = 3, .B = 5, .IN = 7 });
    const u32_a = try case.input("u32_a", .uint32, &.{ d32.O, d32.A, d32.IN }, .{ .layout = LS.fromContract(ops_host.ops.concat_axis2_contract, .a, .scalar) });
    const u32_b = try case.input("u32_b", .uint32, &.{ d32.O, d32.B, d32.IN }, .{ .layout = LS.fromContract(ops_host.ops.concat_axis2_contract, .b, .scalar) });
    const u32_o = try case.output("u32_o", .uint32, &.{ d32.O, d32.A + d32.B, d32.IN }, .{ .layout = LS.fromContract(ops_host.ops.concat_axis2_contract, .out, .scalar) });

    // 4. qs_concat2_vec16: outer=2, a_dim=3, b_dim=5, inner=24 bf16 (inner_bytes=48 -> inner_v=3,
    //    so vx=0,1,2 are all exercised and dropping vx in index math fails).
    const dv16 = try case.dims(.{ .O = 2, .A = 3, .B = 5, .IN = 24 });
    const v16_a = try case.input("v16_a", .bfloat16, &.{ dv16.O, dv16.A, dv16.IN }, .{ .layout = LS.fromContract(ops_host.ops.concat_axis2_contract, .a, .vec16) });
    const v16_b = try case.input("v16_b", .bfloat16, &.{ dv16.O, dv16.B, dv16.IN }, .{ .layout = LS.fromContract(ops_host.ops.concat_axis2_contract, .b, .vec16) });
    const v16_o = try case.output("v16_o", .bfloat16, &.{ dv16.O, dv16.A + dv16.B, dv16.IN }, .{ .layout = LS.fromContract(ops_host.ops.concat_axis2_contract, .out, .vec16) });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try ops_host.ops.concatAxis2(ctx.dev, &ctx.pipelines, &enc, u8_a.tensor, u8_b.tensor, u8_o.tensor, 3, 2, 4, 5);
    try ops_host.ops.concatAxis2(ctx.dev, &ctx.pipelines, &enc, u16_a.tensor, u16_b.tensor, u16_o.tensor, 3, 2, 4, 5);
    try ops_host.ops.concatAxis2(ctx.dev, &ctx.pipelines, &enc, u32_a.tensor, u32_b.tensor, u32_o.tensor, 2, 3, 5, 7);
    try ops_host.ops.concatAxis2(ctx.dev, &ctx.pipelines, &enc, v16_a.tensor, v16_b.tensor, v16_o.tensor, 2, 3, 5, 24);
    enc.end();
    _ = try cb.commitAndWait();

    const u8_al = try u8_a.logical(u8);
    const u8_bl = try u8_b.logical(u8);
    var want_u8: [3 * 6 * 5]u8 = undefined;
    for (0..3) |o| for (0..6) |ax| for (0..5) |in_i| {
        want_u8[(o * 6 + ax) * 5 + in_i] = if (ax < 2) u8_al[(o * 2 + ax) * 5 + in_i] else u8_bl[(o * 4 + (ax - 2)) * 5 + in_i];
    };
    try u8_o.expectEqual(u8, &want_u8);

    const u16_al = try u16_a.logical(u16);
    const u16_bl = try u16_b.logical(u16);
    var want_u16: [3 * 6 * 5]u16 = undefined;
    for (0..3) |o| for (0..6) |ax| for (0..5) |in_i| {
        want_u16[(o * 6 + ax) * 5 + in_i] = if (ax < 2) u16_al[(o * 2 + ax) * 5 + in_i] else u16_bl[(o * 4 + (ax - 2)) * 5 + in_i];
    };
    try u16_o.expectEqual(u16, &want_u16);

    const u32_al = try u32_a.logical(u32);
    const u32_bl = try u32_b.logical(u32);
    var want_u32: [2 * 8 * 7]u32 = undefined;
    for (0..2) |o| for (0..8) |ax| for (0..7) |in_i| {
        want_u32[(o * 8 + ax) * 7 + in_i] = if (ax < 3) u32_al[(o * 3 + ax) * 7 + in_i] else u32_bl[(o * 5 + (ax - 3)) * 7 + in_i];
    };
    try u32_o.expectEqual(u32, &want_u32);

    const v16_al = try v16_a.logical(u16);
    const v16_bl = try v16_b.logical(u16);
    var want_v16: [2 * 8 * 24]u16 = undefined;
    for (0..2) |o| for (0..8) |ax| for (0..24) |in_i| {
        want_v16[(o * 8 + ax) * 24 + in_i] = if (ax < 3) v16_al[(o * 3 + ax) * 24 + in_i] else v16_bl[(o * 5 + (ax - 3)) * 24 + in_i];
    };
    try v16_o.expectEqual(u16, &want_v16);
    try case.finish();
}

test "gpu: #667 qs_ops_copy fill bf16/u32/f32 scalar and vec4/vec8/vec16 bit-exact + guard tail" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_5301 });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    const d = try case.dims(.{ .N5 = 5, .N19 = 19, .N3 = 3, .N13 = 13, .N75 = 75, .N15 = 15, .N71 = 71 });
    const bf16_scalar = try case.output("bf16_scalar", .bfloat16, &.{d.N5}, .{ .layout = LS.fromContract(ops_host.ops.fill_bf16_contract, .out, .scalar) });
    const bf16_vec8 = try case.output("bf16_vec8", .bfloat16, &.{d.N19}, .{ .layout = LS.fromContract(ops_host.ops.fill_bf16_contract, .out, .vec8) });

    const u32_scalar = try case.output("u32_scalar", .uint32, &.{d.N3}, .{ .layout = LS.fromContract(ops_host.ops.fill_u32_contract, .out, .scalar) });
    const u32_vec4 = try case.output("u32_vec4", .uint32, &.{d.N13}, .{ .layout = LS.fromContract(ops_host.ops.fill_u32_contract, .out, .vec4) });
    const u32_vec16 = try case.output("u32_vec16", .uint32, &.{d.N75}, .{ .layout = LS.fromContract(ops_host.ops.fill_u32_contract, .out, .vec16) });

    const f32_scalar = try case.output("f32_scalar", .float32, &.{d.N3}, .{ .layout = LS.fromContract(ops_host.ops.fill_f32_contract, .out, .scalar) });
    const f32_vec4 = try case.output("f32_vec4", .float32, &.{d.N15}, .{ .layout = LS.fromContract(ops_host.ops.fill_f32_contract, .out, .vec4) });
    const f32_vec16 = try case.output("f32_vec16", .float32, &.{d.N71}, .{ .layout = LS.fromContract(ops_host.ops.fill_f32_contract, .out, .vec16) });

    // Non-exact f32 values whose IEEE-754 RNE bf16 rounding differs from truncation.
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
    try ops_host.ops.fillBf16(ctx.dev, &ctx.pipelines, &enc, bf16_scalar.tensor, bf16_s_val);
    try ops_host.ops.fillBf16(ctx.dev, &ctx.pipelines, &enc, bf16_vec8.tensor, bf16_v_val);
    try ops_host.ops.fillU32(ctx.dev, &ctx.pipelines, &enc, u32_scalar.tensor, u32_s_val);
    try ops_host.ops.fillU32(ctx.dev, &ctx.pipelines, &enc, u32_vec4.tensor, u32_v4_val);
    try ops_host.ops.fillU32(ctx.dev, &ctx.pipelines, &enc, u32_vec16.tensor, u32_v16_val);
    try ops_host.ops.fillF32(ctx.dev, &ctx.pipelines, &enc, f32_scalar.tensor, f32_s_val);
    try ops_host.ops.fillF32(ctx.dev, &ctx.pipelines, &enc, f32_vec4.tensor, f32_v4_val);
    try ops_host.ops.fillF32(ctx.dev, &ctx.pipelines, &enc, f32_vec16.tensor, f32_v16_val);
    enc.end();
    _ = try cb.commitAndWait();

    try bf16_scalar.expectEqual(u16, &@as([5]u16, @splat(qs.f32ToBf16(bf16_s_val))));
    try bf16_vec8.expectEqual(u16, &@as([19]u16, @splat(qs.f32ToBf16(bf16_v_val))));
    try u32_scalar.expectEqual(u32, &@as([3]u32, @splat(u32_s_val)));
    try u32_vec4.expectEqual(u32, &@as([13]u32, @splat(u32_v4_val)));
    try u32_vec16.expectEqual(u32, &@as([75]u32, @splat(u32_v16_val)));
    try f32_scalar.expectEqual(f32, &@as([3]f32, @splat(f32_s_val)));
    try f32_vec4.expectEqual(f32, &@as([15]f32, @splat(f32_v4_val)));
    try f32_vec16.expectEqual(f32, &@as([71]f32, @splat(f32_v16_val)));
    try case.finish();
}

test "gpu: #667 qs_ops_copy copyStrided u8/u16/u32 generic N-D bit-exact + guard tail" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_5401 });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    // 1. qs_copy_strided_u16: 4D reversed-axis view [2, 3, 4, 5] with strides [1, 2, 6, 24]
    //    (cannot coalesce below 4D and innermost stride != 1 -> skips vec16/bf16x4/transpose/2d/3d).
    const d4 = try case.dims(.{ .D0 = 2, .D1 = 3, .D2 = 4, .D3 = 5, .TOT4 = 120 });
    const u16_backing = try case.input("u16_backing", .uint16, &.{d4.TOT4}, .{ .layout = .packed_no_contract });
    var u16_src = u16_backing.tensor;
    u16_src.ndim = 4;
    u16_src.shape = .{ d4.D0, d4.D1, d4.D2, d4.D3, 0, 0, 0, 0 };
    u16_src.strides = .{ 1, 2, 6, 24, 0, 0, 0, 0 };
    const u16_dst = try case.output("u16_dst", .uint16, &.{ d4.D0, d4.D1, d4.D2, d4.D3 }, .{
        .layout = LS.fromContract(ops_host.ops.copy_strided_contract, .dst, .generic_nd),
    });

    // 2. qs_copy_strided_u8 & 3. qs_copy_strided_u32: 3D non-coalescing non-contiguous view [2, 3, 5]
    //    with strides [1, 12, 2] (innermost stride != 1 -> hits generic_nd).
    const d3 = try case.dims(.{ .A = 2, .B = 3, .C = 5, .BAK = 36 });
    const u8_backing = try case.input("u8_backing", .uint8, &.{d3.BAK}, .{ .layout = .packed_no_contract });
    var u8_src = u8_backing.tensor;
    u8_src.ndim = 3;
    u8_src.shape = .{ d3.A, d3.B, d3.C, 0, 0, 0, 0, 0 };
    u8_src.strides = .{ 1, 12, 2, 0, 0, 0, 0, 0 };
    const u8_dst = try case.output("u8_dst", .uint8, &.{ d3.A, d3.B, d3.C }, .{
        .layout = LS.fromContract(ops_host.ops.copy_strided_contract, .dst, .generic_nd),
    });

    const u32_backing = try case.input("u32_backing", .uint32, &.{d3.BAK}, .{ .layout = .packed_no_contract });
    var u32_src = u32_backing.tensor;
    u32_src.ndim = 3;
    u32_src.shape = .{ d3.A, d3.B, d3.C, 0, 0, 0, 0, 0 };
    u32_src.strides = .{ 1, 12, 2, 0, 0, 0, 0, 0 };
    const u32_dst = try case.output("u32_dst", .uint32, &.{ d3.A, d3.B, d3.C }, .{
        .layout = LS.fromContract(ops_host.ops.copy_strided_contract, .dst, .generic_nd),
    });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try ops_host.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, u16_src, u16_dst.tensor);
    try ops_host.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, u8_src, u8_dst.tensor);
    try ops_host.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, u32_src, u32_dst.tensor);
    enc.end();
    _ = try cb.commitAndWait();

    const u16_s = try u16_backing.logical(u16);
    var want_u16: [120]u16 = undefined;
    var idx16: usize = 0;
    for (0..2) |d0| for (0..3) |d1| for (0..4) |d2| for (0..5) |d3_i| {
        want_u16[idx16] = u16_s[d0 * 1 + d1 * 2 + d2 * 6 + d3_i * 24];
        idx16 += 1;
    };
    try u16_dst.expectEqual(u16, &want_u16);

    const u8_s = try u8_backing.logical(u8);
    const u32_s = try u32_backing.logical(u32);
    var want_u8: [30]u8 = undefined;
    var want_u32: [30]u32 = undefined;
    var idx3d: usize = 0;
    for (0..2) |d0| for (0..3) |d1| for (0..5) |d2| {
        const off = d0 * 1 + d1 * 12 + d2 * 2;
        want_u8[idx3d] = u8_s[off];
        want_u32[idx3d] = u32_s[off];
        idx3d += 1;
    };
    try u8_dst.expectEqual(u8, &want_u8);
    try u32_dst.expectEqual(u32, &want_u32);
    try case.finish();
}

test "gpu: #667 qs_ops_copy cast all 7 dtype pairs bit-exact + guard tail" {
    // Reference semantics: exact IEEE-754 RNE for integer/float -> f32/bf16 and truncation toward
    // zero for finite in-range f32/bf16 -> i32 (matching Metal/MLX on all tested inputs).
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_5501 });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    const u32_vals = [_]u32{ 0, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 0x1234_5678 };
    const i32_as_u32: [u32_vals.len]i32 = @bitCast(u32_vals);
    const i32_f32_vals = [_]i32{ -16_777_219, -16_777_217, -16_777_216, -42, -1, 0, 1, 42, 16_777_216, 16_777_217, 16_777_219, 2_147_483_520 };
    const f32_i32_vals = [_]f32{ -123.75, -1.9, -0.5, -0.0, 0.0, 0.9, 1.01171875, 1.1, 42.75, 1_000_000.0 };
    const i32_bf_vals = [_]i32{ -1_077_936_129, -1024, -259, -257, -256, -13, -1, 0, 1, 13, 255, 256, 257, 258, 259, 511, 1024, 65536, 16_777_215, 1_077_936_129 };
    const bf_i32_floats = [_]f32{ -128.0, -3.5, -0.5, -0.0, 0.0, 0.75, 1.5, 42.0, 1024.0 };
    var bf_i32_bits: [bf_i32_floats.len]u16 = undefined;
    for (bf_i32_floats, 0..) |fv, i| bf_i32_bits[i] = qs.f32ToBf16(fv);

    const d = try case.dims(.{
        .NU = @as(i32, @intCast(u32_vals.len)),
        .NIF = @as(i32, @intCast(i32_f32_vals.len)),
        .NFI = @as(i32, @intCast(f32_i32_vals.len)),
        .NIB = @as(i32, @intCast(i32_bf_vals.len)),
        .NBI = @as(i32, @intCast(bf_i32_floats.len)),
    });

    const i32_as_src = try case.input("i32_as_src", .int32, &.{d.NU}, .{ .layout = LS.fromContract(ops_host.ops.cast_contract, .src, .u32_to_u32), .set = .{ .literal_i32 = &i32_as_u32 } });
    const u32_from_i32 = try case.output("u32_from_i32", .uint32, &.{d.NU}, .{ .layout = LS.fromContract(ops_host.ops.cast_contract, .dst, .u32_to_u32) });
    const u32_as_src = try case.input("u32_as_src", .uint32, &.{d.NU}, .{ .layout = LS.fromContract(ops_host.ops.cast_contract, .src, .u32_to_u32), .set = .{ .literal_u32 = &u32_vals } });
    const i32_from_u32 = try case.output("i32_from_u32", .int32, &.{d.NU}, .{ .layout = LS.fromContract(ops_host.ops.cast_contract, .dst, .u32_to_u32) });

    const i32_src_f = try case.input("i32_src_f", .int32, &.{d.NIF}, .{ .layout = LS.fromContract(ops_host.ops.cast_contract, .src, .i32_to_f32), .set = .{ .literal_i32 = &i32_f32_vals } });
    const f32_from_i32 = try case.output("f32_from_i32", .float32, &.{d.NIF}, .{ .layout = LS.fromContract(ops_host.ops.cast_contract, .dst, .i32_to_f32) });

    const f32_src_i = try case.input("f32_src_i", .float32, &.{d.NFI}, .{ .layout = LS.fromContract(ops_host.ops.cast_contract, .src, .f32_to_i32), .set = .{ .literal_f32 = &f32_i32_vals } });
    const i32_from_f32 = try case.output("i32_from_f32", .int32, &.{d.NFI}, .{ .layout = LS.fromContract(ops_host.ops.cast_contract, .dst, .f32_to_i32) });

    const i32_src_bf = try case.input("i32_src_bf", .int32, &.{d.NIB}, .{ .layout = LS.fromContract(ops_host.ops.cast_contract, .src, .i32_to_bf16), .set = .{ .literal_i32 = &i32_bf_vals } });
    const bf16_from_i32 = try case.output("bf16_from_i32", .bfloat16, &.{d.NIB}, .{ .layout = LS.fromContract(ops_host.ops.cast_contract, .dst, .i32_to_bf16) });

    const bf_src_i = try case.input("bf_src_i", .bfloat16, &.{d.NBI}, .{ .layout = LS.fromContract(ops_host.ops.cast_contract, .src, .bf16_to_i32), .set = .{ .literal_u16 = &bf_i32_bits } });
    const i32_from_bf16 = try case.output("i32_from_bf16", .int32, &.{d.NBI}, .{ .layout = LS.fromContract(ops_host.ops.cast_contract, .dst, .bf16_to_i32) });
    const f32_from_bf16 = try case.output("f32_from_bf16", .float32, &.{d.NBI}, .{ .layout = LS.fromContract(ops_host.ops.cast_contract, .dst, .bf16_to_f32) });
    const bf16_from_f32 = try case.output("bf16_from_f32", .bfloat16, &.{d.NFI}, .{ .layout = LS.fromContract(ops_host.ops.cast_contract, .dst, .f32_to_bf16) });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try ops_host.ops.cast(ctx.dev, &ctx.pipelines, &enc, i32_as_src.tensor, u32_from_i32.tensor);
    try ops_host.ops.cast(ctx.dev, &ctx.pipelines, &enc, u32_as_src.tensor, i32_from_u32.tensor);
    try ops_host.ops.cast(ctx.dev, &ctx.pipelines, &enc, i32_src_f.tensor, f32_from_i32.tensor);
    try ops_host.ops.cast(ctx.dev, &ctx.pipelines, &enc, f32_src_i.tensor, i32_from_f32.tensor);
    try ops_host.ops.cast(ctx.dev, &ctx.pipelines, &enc, i32_src_bf.tensor, bf16_from_i32.tensor);
    try ops_host.ops.cast(ctx.dev, &ctx.pipelines, &enc, bf_src_i.tensor, i32_from_bf16.tensor);
    try ops_host.ops.cast(ctx.dev, &ctx.pipelines, &enc, bf_src_i.tensor, f32_from_bf16.tensor);
    try ops_host.ops.cast(ctx.dev, &ctx.pipelines, &enc, f32_src_i.tensor, bf16_from_f32.tensor);
    enc.end();
    _ = try cb.commitAndWait();

    try u32_from_i32.expectEqual(u32, &u32_vals);
    try i32_from_u32.expectEqual(i32, &i32_as_u32);

    var want_f32_i32: [i32_f32_vals.len]f32 = undefined;
    for (i32_f32_vals, 0..) |iv, i| want_f32_i32[i] = @floatFromInt(iv);
    try f32_from_i32.expectEqual(f32, &want_f32_i32);

    var want_i32_f32: [f32_i32_vals.len]i32 = undefined;
    var want_bf_f32: [f32_i32_vals.len]u16 = undefined;
    for (f32_i32_vals, 0..) |fv, i| {
        want_i32_f32[i] = @intFromFloat(fv);
        want_bf_f32[i] = qs.f32ToBf16(fv);
    }
    try i32_from_f32.expectEqual(i32, &want_i32_f32);
    try bf16_from_f32.expectEqual(u16, &want_bf_f32);

    var want_bf_i32: [i32_bf_vals.len]u16 = undefined;
    for (i32_bf_vals, 0..) |iv, i| {
        // Direct single-rounding IEEE-754 RNE i32 -> bf16 (via exact f64 significand; no f32 double rounding).
        if (iv == 0) {
            want_bf_i32[i] = 0;
        } else {
            const d64: f64 = @floatFromInt(iv);
            const u64_bits: u64 = @bitCast(d64);
            const sign: u16 = @intCast((u64_bits >> 63) & 1);
            const exp64: i32 = @intCast((u64_bits >> 52) & 0x7ff);
            const frac52: u64 = u64_bits & ((@as(u64, 1) << 52) - 1);
            const exp_bf: u16 = @intCast(exp64 - 1023 + 127);
            const top7: u16 = @intCast(frac52 >> 45);
            const round_bit: u64 = (frac52 >> 44) & 1;
            const sticky: u64 = frac52 & ((@as(u64, 1) << 44) - 1);
            const inc: u16 = if (round_bit != 0 and (sticky != 0 or (top7 & 1) != 0)) 1 else 0;
            want_bf_i32[i] = (sign << 15) | ((exp_bf << 7) + top7 + inc);
        }
    }
    try bf16_from_i32.expectEqual(u16, &want_bf_i32);

    var want_i32_bf: [bf_i32_floats.len]i32 = undefined;
    var want_f32_bf: [bf_i32_floats.len]f32 = undefined;
    for (bf_i32_bits, 0..) |bf, i| {
        const exp_f = qs.bf16ToF32(bf);
        want_i32_bf[i] = @intFromFloat(exp_f);
        want_f32_bf[i] = exp_f;
    }
    try i32_from_bf16.expectEqual(i32, &want_i32_bf);
    try f32_from_bf16.expectEqual(f32, &want_f32_bf);
    try case.finish();
}

test "gpu: #667 qs_ops_copy takeAxisVec16Bf16 negative wrap and int32/uint32 OOB clamp bit-exact" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_5601 });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    const i32_ids_vals = [_]i32{ 0, 2, 4, -1, -5, -6, -99, 5, 100 };
    const i32_exp_rows = [_]usize{ 0, 2, 4, 4, 0, 0, 0, 0, 0 };
    const u32_ids_vals = [_]u32{ 4, 1, 0, 5, 99, 0xFFFF_FFFF };
    const u32_exp_rows = [_]usize{ 4, 1, 0, 0, 0, 0 };

    const d = try case.dims(.{ .V = 5, .D = 32, .MI = @as(i32, @intCast(i32_ids_vals.len)), .MU = @as(i32, @intCast(u32_ids_vals.len)), .UNAL = 5 * 32 + 1 });
    const D: usize = @intCast(d.D);

    const table = try case.input("table", .bfloat16, &.{ d.V, d.D }, .{
        .layout = LS.fromContract(ops_host.ops.take_axis_vec16_contract, .table, .metal),
    });
    const tbl = try table.logical(u16);

    // Unaligned table view (`byte_offset + 2`, not 16B-aligned) forces the scalar fallback branch
    // (`qs_ops_copy.qk.hpp:118-126`, pinning `table + size_t(uid) * row_elems + elem_base`).
    const unal_host = try std.testing.allocator.alloc(u16, 5 * 32 + 1);
    defer std.testing.allocator.free(unal_host);
    unal_host[0] = qs.f32ToBf16(-77.0);
    @memcpy(unal_host[1..], tbl);
    const table_unal_bak = try case.input("table_unal_bak", .bfloat16, &.{d.UNAL}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = unal_host },
    });
    var table_unal = table_unal_bak.tensor;
    table_unal = try table_unal.advanceBytes(2);
    table_unal.ndim = 2;
    table_unal.shape = .{ d.V, d.D, 0, 0, 0, 0, 0, 0 };
    table_unal.strides = .{ d.D, 1, 0, 0, 0, 0, 0, 0 };

    const i32_ids = try case.input("i32_ids", .int32, &.{d.MI}, .{
        .layout = LS.fromContract(ops_host.ops.take_axis_vec16_contract, .ids, .metal),
        .set = .{ .literal_i32 = &i32_ids_vals },
    });
    const u32_ids = try case.input("u32_ids", .uint32, &.{d.MU}, .{
        .layout = LS.fromContract(ops_host.ops.take_axis_vec16_contract, .ids, .metal),
        .set = .{ .literal_u32 = &u32_ids_vals },
    });

    const i32_out = try case.output("i32_out", .bfloat16, &.{ d.MI, d.D }, .{
        .layout = LS.fromContract(ops_host.ops.take_axis_vec16_contract, .out, .metal),
    });
    const i32_unal_out = try case.output("i32_unal_out", .bfloat16, &.{ d.MI, d.D }, .{
        .layout = LS.fromContract(ops_host.ops.take_axis_vec16_contract, .out, .metal),
    });
    const u32_out = try case.output("u32_out", .bfloat16, &.{ d.MU, d.D }, .{
        .layout = LS.fromContract(ops_host.ops.take_axis_vec16_contract, .out, .metal),
    });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try ops_host.ops.takeAxisVec16Bf16(ctx.dev, &ctx.pipelines, &enc, table.tensor, i32_ids.tensor, i32_out.tensor);
    try ops_host.ops.takeAxisVec16Bf16(ctx.dev, &ctx.pipelines, &enc, table_unal, i32_ids.tensor, i32_unal_out.tensor);
    try ops_host.ops.takeAxisVec16Bf16(ctx.dev, &ctx.pipelines, &enc, table.tensor, u32_ids.tensor, u32_out.tensor);
    enc.end();
    _ = try cb.commitAndWait();

    const want_i32 = try std.testing.allocator.alloc(u16, i32_exp_rows.len * D);
    defer std.testing.allocator.free(want_i32);
    for (i32_exp_rows, 0..) |exp_r, m| @memcpy(want_i32[m * D ..][0..D], tbl[exp_r * D ..][0..D]);
    try i32_out.expectEqual(u16, want_i32);
    try i32_unal_out.expectEqual(u16, want_i32);

    const want_u32 = try std.testing.allocator.alloc(u16, u32_exp_rows.len * D);
    defer std.testing.allocator.free(want_u32);
    for (u32_exp_rows, 0..) |exp_r, m| @memcpy(want_u32[m * D ..][0..D], tbl[exp_r * D ..][0..D]);
    try u32_out.expectEqual(u16, want_u32);
    try case.finish();
}

test "gpu: restored ops.tileBf16 and ops.elemwiseBroadcast (bf16 + f32 broadcast)" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    const LS = test_operands.LayoutSpec;

    // 1. ops.tileBf16 (qs_tile_bf16): outer=2, inner=4, reps=3 -> [2, 3, 4] (24 elements)
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_5701 });
        defer case.deinit();
        const d = try case.dims(.{ .O = 2, .R = 3, .IN = 4 });
        const outer: usize = @intCast(d.O);
        const reps: usize = @intCast(d.R);
        const inner: usize = @intCast(d.IN);
        const src_t = try case.input("src", .bfloat16, &.{ d.O, d.IN }, .{ .layout = LS.fromContract(ops_host.ops.tile_bf16_contract, .src, .metal) });
        const dst_t = try case.output("dst", .bfloat16, &.{ d.O, d.R, d.IN }, .{ .layout = LS.fromContract(ops_host.ops.tile_bf16_contract, .dst, .metal) });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try ops_host.ops.tileBf16(ctx.dev, &ctx.pipelines, &enc, src_t.tensor, dst_t.tensor, @intCast(outer), @intCast(inner), @intCast(reps));
        enc.end();
        _ = try cb.commitAndWait();

        const src_l = try src_t.logical(u16);
        var want: [2 * 3 * 4]u16 = undefined;
        for (0..outer) |o| for (0..reps) |r| for (0..inner) |k| {
            want[(o * reps + r) * inner + k] = src_l[o * inner + k];
        };
        try dst_t.expectEqual(u16, &want);
        try case.finish();
    }

    // 2. ops.elemwiseBroadcast (qs_elemwise_bcast_bf16): strided [3, 4] op strided [1, 4] across all ElemOp variants.
    //    `fromContract(..., .bcast_bf16)` gives non-unit strided `a` and `b` (pins `a[oa]` at qs_ops_layout.qk.hpp:193).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_5702 });
        defer case.deinit();
        const d = try case.dimsAllow(.{ .R = 3, .R1 = 1, .C = 4 }, .{ .one = &.{.R1} });
        const a_t = try case.input("a_bf", .bfloat16, &.{ d.R, d.C }, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .a, .bcast_bf16),
        });
        var b_rng = test_operands.Rng.init(0x5d9a_5703);
        var b_host: [4]u16 = undefined;
        for (&b_host) |*v| v.* = qs.f32ToBf16(0.5 + (b_rng.nextUnitF32() + 1.0) * 1.25);
        const b_t = try case.input("b_bf", .bfloat16, &.{ d.R1, d.C }, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .b, .bcast_bf16),
            .set = .{ .literal_u16 = &b_host },
        });
        const a_l = try a_t.logical(u16);
        const b_l = try b_t.logical(u16);

        for ([_]ops_host.ops.ElemOp{ .add, .mul, .sub, .div, .silu_mul }) |op| {
            const out_t = try case.output("out_bf", .bfloat16, &.{ d.R, d.C }, .{
                .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .out, .bcast_bf16),
            });
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try ops_host.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_t.tensor, b_t.tensor, out_t.tensor, op);
            enc.end();
            _ = try cb.commitAndWait();

            var want: [3 * 4]u16 = undefined;
            for (0..3) |r| for (0..4) |c| {
                const fa = qs.bf16ToF32(a_l[r * 4 + c]);
                const fb = qs.bf16ToF32(b_l[c]);
                const ref_f: f32 = switch (op) {
                    .add => fa + fb,
                    .mul => fa * fb,
                    .sub => fa - fb,
                    .div => fa / fb,
                    .silu_mul => (fa / (1.0 + @exp(-fa))) * fb,
                };
                want[r * 4 + c] = qs.f32ToBf16(ref_f);
            };
            if (op == .silu_mul) {
                try out_t.expectUlp(u16, &want, 1);
            } else {
                try out_t.expectEqual(u16, &want);
            }
        }
        try case.finish();
    }

    // 3. ops.elemwiseBroadcast (qs_elemwise_bcast_f32): strided [3, 4] op strided [3, 1] across all ElemOp variants.
    //    `fromContract(..., .bcast_f32)` gives non-unit strided `a` and `b` (pins `a[oa]` at qs_ops_layout.qk.hpp:213).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_5704 });
        defer case.deinit();
        const d = try case.dimsAllow(.{ .R = 3, .C = 4, .C1 = 1 }, .{ .one = &.{.C1} });
        const a_t = try case.input("a_f32", .float32, &.{ d.R, d.C }, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .a, .bcast_f32),
        });
        var b_rng = test_operands.Rng.init(0x5d9a_5705);
        var b_host: [3]f32 = undefined;
        for (&b_host) |*v| v.* = 0.5 + (b_rng.nextUnitF32() + 1.0) * 1.25;
        const b_t = try case.input("b_f32", .float32, &.{ d.R, d.C1 }, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .b, .bcast_f32),
            .set = .{ .literal_f32 = &b_host },
        });
        const a_l = try a_t.logical(f32);
        const b_l = try b_t.logical(f32);

        for ([_]ops_host.ops.ElemOp{ .add, .mul, .sub, .div, .silu_mul }) |op| {
            const out_t = try case.output("out_f32", .float32, &.{ d.R, d.C }, .{
                .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .out, .bcast_f32),
            });
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try ops_host.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_t.tensor, b_t.tensor, out_t.tensor, op);
            enc.end();
            _ = try cb.commitAndWait();

            var want: [3 * 4]f32 = undefined;
            for (0..3) |r| for (0..4) |c| {
                const fa = a_l[r * 4 + c];
                const fb = b_l[r];
                want[r * 4 + c] = switch (op) {
                    .add => fa + fb,
                    .mul => fa * fb,
                    .sub => fa - fb,
                    .div => fa / fb,
                    .silu_mul => (fa / (1.0 + @exp(-fa))) * fb,
                };
            };
            if (op == .div or op == .silu_mul) {
                try out_t.expectUlp(f32, &want, 4);
            } else {
                try out_t.expectEqual(f32, &want);
            }
        }
        try case.finish();
    }
}

fn refMlxSigmoidF32(x: f32) f32 {
    const tail: f32 = 1.0 / (1.0 + @exp(@abs(x)));
    return if (x < 0.0) tail else 1.0 - tail;
}

fn refMlxSigmoidBf16(x_u16: u16) u16 {
    const x = qs.bf16ToF32(x_u16);
    const ax = qs.bf16ToF32(qs.f32ToBf16(@abs(x)));
    const ex = qs.bf16ToF32(qs.f32ToBf16(@exp(ax)));
    const den = qs.bf16ToF32(qs.f32ToBf16(1.0 + ex));
    const y = qs.bf16ToF32(qs.f32ToBf16(1.0 / den));
    return if (x < 0.0) qs.f32ToBf16(y) else qs.f32ToBf16(1.0 - y);
}

test "gpu: #667 qs_ops_layout sigmoid fast_lossless (bf16 + f32) exact + guard tail" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_5801 });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    const vals = [_]f32{ -100.0, -10.0, -3.5, -1.25, -0.5, -0.0, 0.0, 0.5, 1.25, 3.5, 10.0, 100.0 };
    var bf_in_vals: [vals.len]u16 = undefined;
    for (vals, 0..) |v, i| bf_in_vals[i] = qs.f32ToBf16(v);
    const d = try case.dims(.{ .N = @as(i32, @intCast(vals.len)) });

    const f32_src = try case.input("f32_src", .float32, &.{d.N}, .{
        .layout = LS.fromContract(ops_host.ops.sigmoid_contract, .src, .metal_fast_f32),
        .set = .{ .literal_f32 = &vals },
    });
    const bf16_src = try case.input("bf16_src", .bfloat16, &.{d.N}, .{
        .layout = LS.fromContract(ops_host.ops.sigmoid_contract, .src, .metal_fast_bf16),
        .set = .{ .literal_u16 = &bf_in_vals },
    });
    const bf16_fl = try case.output("bf16_fl", .bfloat16, &.{d.N}, .{
        .layout = LS.fromContract(ops_host.ops.sigmoid_contract, .dst, .metal_fast_bf16),
    });
    const f32_fl = try case.output("f32_fl", .float32, &.{d.N}, .{
        .layout = LS.fromContract(ops_host.ops.sigmoid_contract, .dst, .metal_fast_f32),
    });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try ops_host.ops.sigmoid(ctx.dev, &ctx.pipelines, &enc, bf16_src.tensor, bf16_fl.tensor, .fast_lossless);
    try ops_host.ops.sigmoid(ctx.dev, &ctx.pipelines, &enc, f32_src.tensor, f32_fl.tensor, .fast_lossless);
    enc.end();
    _ = try cb.commitAndWait();

    var want_bf: [vals.len]u16 = undefined;
    var want_f32: [vals.len]f32 = undefined;
    for (vals, 0..) |v, i| {
        want_bf[i] = refMlxSigmoidBf16(bf_in_vals[i]);
        want_f32[i] = if (v <= -88.75) 0.0 else if (v >= 88.75) 1.0 else refMlxSigmoidF32(v);
    }
    try bf16_fl.expectEqual(u16, &want_bf);
    // qs_ops_sigmoid_f32 uses single-owner qs_sigmoid_mlx_f32 (`1 / (1 + precise::exp(|x|))`),
    // where `exp(100.0)` overflows to `+inf` and `1 / (1 + +inf) == 0.0` on all hosts.
    try f32_fl.expectUlp(f32, &want_f32, 3);
    const got_f32 = try f32_fl.logical(f32);
    for (vals, 0..) |v, i| {
        if (v <= -88.75) {
            try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, 0.0))), @as(u32, @bitCast(got_f32[i])));
        } else if (v >= 88.75) {
            try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, 1.0))), @as(u32, @bitCast(got_f32[i])));
        }
    }
    try case.finish();
}

test "gpu: #667 qs_ops_layout elemwiseBroadcast 3D asymmetric bf16/f32 bit-exact + guard tail" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_5901 });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    // Asymmetric 3D broadcast: strided `a [2, 1, 5]` sub strided `b [1, 3, 5]` -> `out [2, 3, 5]`.
    // `fromContract(..., .bcast_bf16/.bcast_f32)` assigns non-unit innermost strides (`strides[2] >= 2`)
    // to both `a` and `b`, pinning `oa += idx * p.a_strides[d]` and `ob += idx * p.b_strides[d]`
    // for `d == ndim - 1` (`qs_ops_layout.qk.hpp:190/:191/:210/:211`).
    const d = try case.dimsAllow(.{ .D0 = 2, .D1 = 3, .D2 = 5, .ONE = 1 }, .{ .one = &.{.ONE} });
    const a_bf = try case.input("a_bf", .bfloat16, &.{ d.D0, d.ONE, d.D2 }, .{
        .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .a, .bcast_bf16),
    });
    const b_bf = try case.input("b_bf", .bfloat16, &.{ d.ONE, d.D1, d.D2 }, .{
        .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .b, .bcast_bf16),
    });
    const a_f32 = try case.input("a_f32", .float32, &.{ d.D0, d.ONE, d.D2 }, .{
        .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .a, .bcast_f32),
    });
    const b_f32 = try case.input("b_f32", .float32, &.{ d.ONE, d.D1, d.D2 }, .{
        .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .b, .bcast_f32),
    });
    try std.testing.expect(a_bf.tensor.strides[2] > 1 and b_bf.tensor.strides[2] > 1);
    try std.testing.expect(a_f32.tensor.strides[2] > 1 and b_f32.tensor.strides[2] > 1);

    const out_bf = try case.output("out_bf", .bfloat16, &.{ d.D0, d.D1, d.D2 }, .{
        .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .out, .bcast_bf16),
    });
    const out_f32 = try case.output("out_f32", .float32, &.{ d.D0, d.D1, d.D2 }, .{
        .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .out, .bcast_f32),
    });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try ops_host.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_bf.tensor, b_bf.tensor, out_bf.tensor, .sub);
    try ops_host.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_f32.tensor, b_f32.tensor, out_f32.tensor, .sub);
    enc.end();
    _ = try cb.commitAndWait();

    const ab_l = try a_bf.logical(u16);
    const bb_l = try b_bf.logical(u16);
    const af_l = try a_f32.logical(f32);
    const bf_l = try b_f32.logical(f32);
    var want_bf: [2 * 3 * 5]u16 = undefined;
    var want_f32: [2 * 3 * 5]f32 = undefined;
    for (0..2) |d0| for (0..3) |d1| for (0..5) |d2| {
        const idx = (d0 * 3 + d1) * 5 + d2;
        want_bf[idx] = qs.f32ToBf16(qs.bf16ToF32(ab_l[d0 * 5 + d2]) - qs.bf16ToF32(bb_l[d1 * 5 + d2]));
        want_f32[idx] = af_l[d0 * 5 + d2] - bf_l[d1 * 5 + d2];
    };
    try out_bf.expectEqual(u16, &want_bf);
    try out_f32.expectEqual(f32, &want_f32);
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
    const out_place = test_operands.LayoutSpec.fromContract(ops_host.ops.concat_axis_contract, .out, .place);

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
    try ops_host.ops.concatAxis(ctx.dev, &ctx.pipelines, &enc, &.{ u8_0.tensor, u8_1.tensor, u8_2.tensor }, u8_o.tensor, 1);
    try ops_host.ops.concatAxis(ctx.dev, &ctx.pipelines, &enc, &.{ u16_0.tensor, u16_1.tensor, u16_2.tensor }, u16_o.tensor, 1);
    try ops_host.ops.concatAxis(ctx.dev, &ctx.pipelines, &enc, &.{ u32_0.tensor, u32_1.tensor, u32_2.tensor }, u32_o.tensor, 1);
    try ops_host.ops.concatAxis(ctx.dev, &ctx.pipelines, &enc, &.{ v16_0.tensor, v16_1.tensor, v16_2.tensor }, v16_o.tensor, 1);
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
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_5a01 });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    // 1. qs_copy_strided_nd_vec16: 3D bf16 [2, 3, 24] with swapped outer strides [24, 48, 1]
    //    (row_bytes=48 -> cols_v16=3 -> cx16=0,1,2, pinning `cx16 * 16ul` at qs_ops_layout.qk.hpp:554).
    const d1 = try case.dims(.{ .A = 2, .B = 3, .C24 = 24 });
    const ndv16_backing = try case.input("ndv16_bak", .bfloat16, &.{ d1.B, d1.A, d1.C24 }, .{ .layout = .packed_no_contract });
    var ndv16_src = ndv16_backing.tensor;
    ndv16_src.ndim = 3;
    ndv16_src.shape = .{ d1.A, d1.B, d1.C24, 0, 0, 0, 0, 0 };
    ndv16_src.strides = .{ 24, 48, 1, 0, 0, 0, 0, 0 };
    const ndv16_dst = try case.output("ndv16_dst", .bfloat16, &.{ d1.A, d1.B, d1.C24 }, .{
        .layout = LS.fromContract(ops_host.ops.copy_strided_contract, .dst, .vec16_nd),
    });

    // 2. qs_copy_strided_2d_bf16x4: 2D bf16 [5, 12] with strides [17, 1]
    //    (cols=12 -> row_bytes=24 % 16 != 0 skips vec16; cols_v4=3 -> cx4=0,1,2, pinning `cx4 * 4u` at :461).
    const d2 = try case.dims(.{ .R = 5, .C12 = 12, .BAK = 5 * 17 });
    const b2d_backing = try case.input("b2d_bak", .bfloat16, &.{d2.BAK}, .{ .layout = .packed_no_contract });
    var b2d_src = b2d_backing.tensor;
    b2d_src.ndim = 2;
    b2d_src.shape = .{ d2.R, d2.C12, 0, 0, 0, 0, 0, 0 };
    b2d_src.strides = .{ 17, 1, 0, 0, 0, 0, 0, 0 };
    const b2d_dst = try case.output("b2d_dst", .bfloat16, &.{ d2.R, d2.C12 }, .{
        .layout = LS.fromContract(ops_host.ops.copy_strided_contract, .dst, .bf16x4_2d),
    });

    // 3. qs_copy_strided_nd_bf16x4: 3D bf16 [2, 3, 12] with swapped outer strides [12, 24, 1]
    //    (cols_v4=3 -> cx4=0,1,2, pinning `cx4 * 4u` at :489).
    const d3 = try case.dims(.{ .A = 2, .B = 3, .C12 = 12 });
    const bnd_backing = try case.input("bnd_bak", .bfloat16, &.{ d3.B, d3.A, d3.C12 }, .{ .layout = .packed_no_contract });
    var bnd_src = bnd_backing.tensor;
    bnd_src.ndim = 3;
    bnd_src.shape = .{ d3.A, d3.B, d3.C12, 0, 0, 0, 0, 0 };
    bnd_src.strides = .{ 12, 24, 1, 0, 0, 0, 0, 0 };
    const bnd_dst = try case.output("bnd_dst", .bfloat16, &.{ d3.A, d3.B, d3.C12 }, .{
        .layout = LS.fromContract(ops_host.ops.copy_strided_contract, .dst, .bf16x4_nd),
    });

    // 4a. qs_transpose_tiled_u16 (2D): [35, 37] with padded stride [1, 41]
    //     (R=35 > 32 and C=37 > 32 -> grid.y=2, c_base=0,32, pinning `tgid.y * 32u` at :599).
    const d4a = try case.dims(.{ .R = 35, .C = 37, .SC = 41 });
    const tr2_backing = try case.input("tr2_bak", .uint16, &.{ d4a.C, d4a.SC }, .{ .layout = .packed_no_contract });
    var tr2_src = tr2_backing.tensor;
    tr2_src.ndim = 2;
    tr2_src.shape = .{ d4a.R, d4a.C, 0, 0, 0, 0, 0, 0 };
    tr2_src.strides = .{ 1, d4a.SC, 0, 0, 0, 0, 0, 0 };
    const tr2_dst = try case.output("tr2_dst", .uint16, &.{ d4a.R, d4a.C }, .{
        .layout = LS.fromContract(ops_host.ops.copy_strided_contract, .dst, .transpose_tiled_u16),
    });

    // 4b. qs_transpose_tiled_u16 (batched 3D): [2, 13, 9] with non-packed strides [150, 1, 15].
    const d4b = try case.dims(.{ .B = 2, .R = 13, .C = 9, .C_BAK = 10, .SC = 15 });
    const tr3_backing = try case.input("tr3_bak", .uint16, &.{ d4b.B, d4b.C_BAK, d4b.SC }, .{ .layout = .packed_no_contract });
    var tr3_src = tr3_backing.tensor;
    tr3_src.ndim = 3;
    tr3_src.shape = .{ d4b.B, d4b.R, d4b.C, 0, 0, 0, 0, 0 };
    tr3_src.strides = .{ 150, 1, 15, 0, 0, 0, 0, 0 };
    const tr3_dst = try case.output("tr3_dst", .uint16, &.{ d4b.B, d4b.R, d4b.C }, .{
        .layout = LS.fromContract(ops_host.ops.copy_strided_contract, .dst, .transpose_tiled_u16),
    });

    // 5. qs_copy_strided_2d_u16: [5, 7] with padded strides [1, 6] (R<8 -> skips tiled transpose, hits 2d_u16).
    const d5 = try case.dims(.{ .R = 5, .C = 7, .SC = 6 });
    const u2d_backing = try case.input("u2d_bak", .uint16, &.{ d5.C, d5.SC }, .{ .layout = .packed_no_contract });
    var u2d_src = u2d_backing.tensor;
    u2d_src.ndim = 2;
    u2d_src.shape = .{ d5.R, d5.C, 0, 0, 0, 0, 0, 0 };
    u2d_src.strides = .{ 1, d5.SC, 0, 0, 0, 0, 0, 0 };
    const u2d_dst = try case.output("u2d_dst", .uint16, &.{ d5.R, d5.C }, .{
        .layout = LS.fromContract(ops_host.ops.copy_strided_contract, .dst, .gen_2d_u16),
    });

    // 6. qs_copy_strided_3d_u16: [2, 5, 7] with non-packed strides [48, 1, 6].
    const d6 = try case.dims(.{ .B = 2, .R = 5, .C = 7, .C_BAK = 8, .SC = 6 });
    const u3d_backing = try case.input("u3d_bak", .uint16, &.{ d6.B, d6.C_BAK, d6.SC }, .{ .layout = .packed_no_contract });
    var u3d_src = u3d_backing.tensor;
    u3d_src.ndim = 3;
    u3d_src.shape = .{ d6.B, d6.R, d6.C, 0, 0, 0, 0, 0 };
    u3d_src.strides = .{ 48, 1, 6, 0, 0, 0, 0, 0 };
    const u3d_dst = try case.output("u3d_dst", .uint16, &.{ d6.B, d6.R, d6.C }, .{
        .layout = LS.fromContract(ops_host.ops.copy_strided_contract, .dst, .gen_3d_u16),
    });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try ops_host.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, ndv16_src, ndv16_dst.tensor);
    try ops_host.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, b2d_src, b2d_dst.tensor);
    try ops_host.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, bnd_src, bnd_dst.tensor);
    try ops_host.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, tr2_src, tr2_dst.tensor);
    try ops_host.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, tr3_src, tr3_dst.tensor);
    try ops_host.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, u2d_src, u2d_dst.tensor);
    try ops_host.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, u3d_src, u3d_dst.tensor);
    enc.end();
    _ = try cb.commitAndWait();

    const ndv16_l = try ndv16_backing.logical(u16);
    var want_ndv16: [2 * 3 * 24]u16 = undefined;
    for (0..2) |a| for (0..3) |b| for (0..24) |c| {
        want_ndv16[(a * 3 + b) * 24 + c] = ndv16_l[a * 24 + b * 48 + c];
    };
    try ndv16_dst.expectEqual(u16, &want_ndv16);

    const b2d_l = try b2d_backing.logical(u16);
    var want_b2d: [5 * 12]u16 = undefined;
    for (0..5) |r| for (0..12) |c| {
        want_b2d[r * 12 + c] = b2d_l[r * 17 + c];
    };
    try b2d_dst.expectEqual(u16, &want_b2d);

    const bnd_l = try bnd_backing.logical(u16);
    var want_bnd: [2 * 3 * 12]u16 = undefined;
    for (0..2) |a| for (0..3) |b| for (0..12) |c| {
        want_bnd[(a * 3 + b) * 12 + c] = bnd_l[a * 12 + b * 24 + c];
    };
    try bnd_dst.expectEqual(u16, &want_bnd);

    const tr2_l = try tr2_backing.logical(u16);
    const want_tr2 = try std.testing.allocator.alloc(u16, 35 * 37);
    defer std.testing.allocator.free(want_tr2);
    for (0..35) |r| for (0..37) |c| {
        want_tr2[r * 37 + c] = tr2_l[r + c * 41];
    };
    try tr2_dst.expectEqual(u16, want_tr2);

    const tr3_l = try tr3_backing.logical(u16);
    var want_tr3: [2 * 13 * 9]u16 = undefined;
    for (0..2) |b| for (0..13) |r| for (0..9) |c| {
        want_tr3[(b * 13 + r) * 9 + c] = tr3_l[b * 150 + r + c * 15];
    };
    try tr3_dst.expectEqual(u16, &want_tr3);

    const u2d_l = try u2d_backing.logical(u16);
    var want_u2d: [5 * 7]u16 = undefined;
    for (0..5) |r| for (0..7) |c| {
        want_u2d[r * 7 + c] = u2d_l[r + c * 6];
    };
    try u2d_dst.expectEqual(u16, &want_u2d);

    const u3d_l = try u3d_backing.logical(u16);
    var want_u3d: [2 * 5 * 7]u16 = undefined;
    for (0..2) |b| for (0..5) |r| for (0..7) |c| {
        want_u3d[(b * 5 + r) * 7 + c] = u3d_l[b * 48 + r + c * 6];
    };
    try u3d_dst.expectEqual(u16, &want_u3d);
    try case.finish();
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

fn mlxLiteral(
    case: *test_operands.Case,
    name: []const u8,
    comptime T: type,
    dt: qs.DType,
    shape: []const i32,
    vals: []const T,
    layout: test_operands.LayoutSpec,
) !quickmlx.mlx.mlx_array {
    const set: test_operands.ValueSet = switch (T) {
        bool => .{ .literal_u8 = std.mem.sliceAsBytes(vals) },
        u8 => .{ .literal_u8 = vals },
        u16 => .{ .literal_u16 = vals },
        f16 => .{ .literal_u16 = @as([*]const u16, @ptrCast(vals.ptr))[0..vals.len] },
        u32 => .{ .literal_u32 = vals },
        i32 => .{ .literal_i32 = vals },
        u64 => .{ .literal_u64 = vals },
        i64 => .{ .literal_i64 = vals },
        f32 => .{ .literal_f32 = vals },
        else => @compileError("unsupported mlxLiteral type"),
    };
    const op = try case.mlxInput(name, dt, shape, .{
        .layout = layout,
        .set = set,
    });
    return op.mlx_arr.?;
}

fn elemSlice1EvalAndRead(comptime T: type, arr: quickmlx.mlx.mlx_array, n: usize) ![]const T {
    const m = quickmlx.mlx;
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
    a: quickmlx.mlx.mlx_array,
    s: quickmlx.mlx.mlx_stream,
) !quickmlx.mlx.mlx_array {
    // Input backing has shape [2, 7]; slice [0..2, 1..6] -> [2, 5] (padded stride [7, 1],
    // non-zero byte_offset), then transpose axes [1, 0] -> [5, 2] with strides [1, 7].
    const m = quickmlx.mlx;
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
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6671_0001 });
    defer case.deinit();

    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1. qs_unary_bf16: contiguous [14] and padded-slice-transposed [5, 2] (from [2, 7]).
    // Includes half-to-even ties (1.5, 2.5, -1.5, -2.5), rounding-up squares (1.5078125^2),
    // zero, negative, positive, and NaN (for sign).
    const bf_vals = [_]f32{
        -3.5, -2.5,      -2.265625, -1.5, -0.375, 0.0,   0.625,
        1.5,  1.5078125, 2.5,       3.25, -4.75,  5.125, std.math.nan(f32),
    };
    var bf_bits: [14]u16 = undefined;
    for (bf_vals, 0..) |v, i| bf_bits[i] = if (std.math.isNan(v)) 0x7FC0 else qs.f32ToBf16(v);
    const bf_arr = try mlxLiteral(&case, "bf", u16, .bfloat16, &.{ 2, 7 }, &bf_bits, .packed_no_contract);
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
                    .sign => if (x > 0.0) 1.0 else if (x < 0.0) -1.0 else 0.0,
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
        -3.5, -2.5,         -1.751953125, -1.5, -0.375, 0.0,   0.625,
        1.5,  1.5009765625, 2.5,          3.25, -4.75,  5.125, std.math.nan(f32),
    };
    var f16_host: [14]f16 = undefined;
    for (f16_vals, 0..) |v, i| f16_host[i] = @floatCast(v);
    const f16_arr = try mlxLiteral(&case, "f16", f16, .float16, &.{ 2, 7 }, &f16_host, .packed_no_contract);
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
                    .sign => if (x > 0.0) 1.0 else if (x < 0.0) -1.0 else 0.0,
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
    const i32_arr = try mlxLiteral(&case, "i32", i32, .int32, &.{ 2, 7 }, &i32_host, .packed_no_contract);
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
        0, 1,  7,           19,  65537,   0x8000_0005, 0xFFFF_FFFF,
        2, 11, 0x8000_0000, 300, 0x10003, 99991,       0xDEAD_BEEF,
    };
    const u32_arr = try mlxLiteral(&case, "u32", u32, .uint32, &.{ 2, 7 }, &u32_host, .packed_no_contract);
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
    try case.finish();
}

test "gpu: #667 qs_elem_slice1 isfinite (bf16, f16) contiguous + strided exact" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6671_0002 });
    defer case.deinit();

    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1. bf16 isfinite: finite (+/-0, normal, subnormal, max), +/-inf, +qNaN, -sNaN.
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
    const bf_arr = try mlxLiteral(&case, "bf", u16, .bfloat16, &.{ 2, 7 }, &bf_bits, .packed_no_contract);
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

    // 2. f16 isfinite: finite (+/-0, normal, subnormal, max), +/-inf, +qNaN, -sNaN.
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
    const f16_arr = try mlxLiteral(&case, "f16", u16, .float16, &.{ 2, 7 }, &f16_bits, .packed_no_contract);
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
    try case.finish();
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
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6671_0003 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });

    const m = quickmlx.mlx;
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
    const bf_a = try mlxLiteral(&case, "bf_a", u16, .bfloat16, &.{ 3, 1 }, &bf_a_bits, .default_inner_unit);
    const bf_b = try mlxLiteral(&case, "bf_b", u16, .bfloat16, &.{ 1, 7 }, &bf_b_bits, .default_inner_unit);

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
        const la_bits = [_]u16{
            0x0000, // [0] (0, 0) -> ln(2)
            0x7F80, // [1] (+inf, +inf) -> +inf (infinity guard)
            0xFF80, // [2] (-inf, -inf) -> -inf (infinity guard)
            0xFF80, // [3] (-inf, 1.25) -> 1.25
            0x7F80, // [4] (+inf, -4.0) -> +inf
            qs.f32ToBf16(100.0), // [5] (100, -10) -> 100 (kills max/min swap -> +inf)
            qs.f32ToBf16(-10.0), // [6] (-10, 100) -> 100 (kills max/min swap -> +inf)
            qs.f32ToBf16(2.5), // [7] (2.5, -inf) -> 2.5
            0x7FC0, // [8] (NaN, 1.0) -> NaN
            qs.f32ToBf16(3.0), // [9] (3.0, NaN) -> NaN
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
        const la = try mlxLiteral(&case, "la", u16, .bfloat16, &.{10}, &la_bits, .packed_no_contract);
        const lb = try mlxLiteral(&case, "lb", u16, .bfloat16, &.{10}, &lb_bits, .packed_no_contract);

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
    const f16_a = try mlxLiteral(&case, "f16_a", f16, .float16, &.{ 3, 1 }, &f16_a_host, .default_inner_unit);
    const f16_b = try mlxLiteral(&case, "f16_b", f16, .float16, &.{ 1, 7 }, &f16_b_host, .default_inner_unit);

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
        const f16_ca = [_]f16{ -3.5, 0.0, @bitCast(@as(u16, 0x7C00)), @bitCast(@as(u16, 0xFC00)), 100.0, -10.0, @bitCast(@as(u16, 0x7E00)) };
        const f16_cb = [_]f16{ 1.25, 0.0, @bitCast(@as(u16, 0x7C00)), @bitCast(@as(u16, 0xFC00)), -10.0, 100.0, 1.0 };
        const ca = try mlxLiteral(&case, "f16_ca", f16, .float16, &.{7}, &f16_ca, .packed_no_contract);
        const cb = try mlxLiteral(&case, "f16_cb", f16, .float16, &.{7}, &f16_cb, .packed_no_contract);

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
    const u32_a = try mlxLiteral(&case, "u32_a", u32, .uint32, &.{ 3, 1 }, &u32_a_host, .default_inner_unit);
    const u32_b = try mlxLiteral(&case, "u32_b", u32, .uint32, &.{ 1, 7 }, &u32_b_host, .default_inner_unit);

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
        const u32_ca = [_]u32{ 0x8000_0005, 17, 0xFEDC_BA98, 0, 0xFFFF_FFFF, 42, 0x1234_5678 };
        const u32_cb = [_]u32{ 1, 33, 3, 0, 0x8000_0001, 7, 0x0F0F_0F0F };
        const ca = try mlxLiteral(&case, "u32_ca", u32, .uint32, &.{7}, &u32_ca, .packed_no_contract);
        const cb = try mlxLiteral(&case, "u32_cb", u32, .uint32, &.{7}, &u32_cb, .packed_no_contract);
        var out_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_subtract(&out_c, ca, cb, s));
        const got_c = try elemSlice1EvalAndRead(u32, out_c, 7);
        for (0..7) |i| try std.testing.expectEqual(u32_ca[i] -% u32_cb[i], got_c[i]);
    }
    try case.finish();
}

test "gpu: #667 qs_elem_slice1 compare (bf16, f16, i32, u32, i64, u64, u8) broadcast exact" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6671_0004 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });

    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const CmpOp = enum { eq, gt, ge, lt, le };

    // 1. qs_cmp_bf16 (incl. -0.0 == +0.0, +/-inf, NaN, and equal_nan via mlx_array_equal).
    const bf_a_bits = [_]u16{ 0x8000, qs.f32ToBf16(-2.5), 0x7FC0 }; // -0.0, -2.5, NaN
    const bf_b_bits = [_]u16{ 0x0000, qs.f32ToBf16(-2.5), qs.f32ToBf16(1.5), 0x7F80, 0x7FC0 }; // +0.0, -2.5, 1.5, +inf, NaN
    const bf_a = try mlxLiteral(&case, "bf_a", u16, .bfloat16, &.{ 3, 1 }, &bf_a_bits, .default_inner_unit);
    const bf_b = try mlxLiteral(&case, "bf_b", u16, .bfloat16, &.{ 1, 5 }, &bf_b_bits, .default_inner_unit);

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
        const eq_x_bits = [_]u16{ 0x7FC0, qs.f32ToBf16(-2.5), 0x8000 }; // NaN, -2.5, -0.0
        const eq_y_bits = [_]u16{ 0x7FC0, qs.f32ToBf16(-2.5), 0x0000 }; // NaN, -2.5, +0.0
        const ne_fin_bits = [_]u16{ 0x7FC0, qs.f32ToBf16(1.5), 0x0000 }; // finite mismatch
        const ne_r_bits = [_]u16{ qs.f32ToBf16(1.0), qs.f32ToBf16(-2.5), 0x0000 }; // left NaN, right finite
        const eq_x = try mlxLiteral(&case, "bf_eq_x", u16, .bfloat16, &.{3}, &eq_x_bits, .default_inner_unit);
        const eq_y = try mlxLiteral(&case, "bf_eq_y", u16, .bfloat16, &.{3}, &eq_y_bits, .default_inner_unit);
        const ne_fin = try mlxLiteral(&case, "bf_ne_fin", u16, .bfloat16, &.{3}, &ne_fin_bits, .default_inner_unit);
        const ne_r = try mlxLiteral(&case, "bf_ne_r", u16, .bfloat16, &.{3}, &ne_r_bits, .default_inner_unit);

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
    const f16_a = try mlxLiteral(&case, "f16_a", u16, .float16, &.{ 3, 1 }, &f16_a_bits, .default_inner_unit);
    const f16_b = try mlxLiteral(&case, "f16_b", u16, .float16, &.{ 1, 5 }, &f16_b_bits, .default_inner_unit);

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
        const eq_x_bits = [_]u16{ 0x7E00, @bitCast(@as(f16, -2.5)), 0x8000 }; // NaN, -2.5, -0.0
        const eq_y_bits = [_]u16{ 0x7E00, @bitCast(@as(f16, -2.5)), 0x0000 }; // NaN, -2.5, +0.0
        const ne_fin_bits = [_]u16{ 0x7E00, @bitCast(@as(f16, 1.5)), 0x0000 };
        const ne_r_bits = [_]u16{ @bitCast(@as(f16, 1.0)), @bitCast(@as(f16, -2.5)), 0x0000 };
        const eq_x = try mlxLiteral(&case, "f16_eq_x", u16, .float16, &.{3}, &eq_x_bits, .default_inner_unit);
        const eq_y = try mlxLiteral(&case, "f16_eq_y", u16, .float16, &.{3}, &eq_y_bits, .default_inner_unit);
        const ne_fin = try mlxLiteral(&case, "f16_ne_fin", u16, .float16, &.{3}, &ne_fin_bits, .default_inner_unit);
        const ne_r = try mlxLiteral(&case, "f16_ne_r", u16, .float16, &.{3}, &ne_r_bits, .default_inner_unit);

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
        fn run(case_ptr: *test_operands.Case, comptime T: type, dt: qs.DType, a_vals: *const [3]T, b_vals: *const [5]T, stream: m.mlx_stream) !void {
            const a_arr = try mlxLiteral(case_ptr, "int_a", T, dt, &.{ 3, 1 }, a_vals, .default_inner_unit);
            const b_arr = try mlxLiteral(case_ptr, "int_b", T, dt, &.{ 1, 5 }, b_vals, .default_inner_unit);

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
    try IntCmpHelper.run(&case, i32, .int32, &i32_a, &i32_b, s);

    const u32_a = [_]u32{ 0, 17, 0x8000_0001 };
    const u32_b = [_]u32{ 0, 5, 17, 0x8000_0001, 0xFFFF_FFFF };
    try IntCmpHelper.run(&case, u32, .uint32, &u32_a, &u32_b, s);

    const i64_a = [_]i64{ std.math.minInt(i64), -0x1_0000_0005, 0x2_0000_0011 };
    const i64_b = [_]i64{ std.math.minInt(i64), -0x1_0000_0005, 0, 0x2_0000_0011, std.math.maxInt(i64) };
    try IntCmpHelper.run(&case, i64, .int64, &i64_a, &i64_b, s);

    const u64_a = [_]u64{ 0, 0x1_0000_0011, 0x8000_0000_0000_0001 };
    const u64_b = [_]u64{ 0, 5, 0x1_0000_0011, 0x8000_0000_0000_0001, 0xFFFF_FFFF_FFFF_FFFF };
    try IntCmpHelper.run(&case, u64, .uint64, &u64_a, &u64_b, s);

    const u8_a = [_]u8{ 0, 127, 200 };
    const u8_b = [_]u8{ 0, 1, 127, 128, 255 };
    try IntCmpHelper.run(&case, u8, .uint8, &u8_a, &u8_b, s);
    try case.finish();
}

test "gpu: #667 qs_elem_slice1 copy_strided_u64 (uint64 + int64) padded 3D transpose exact" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6671_0005 });
    defer case.deinit();

    const m = quickmlx.mlx;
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
    const base_u64 = try mlxLiteral(&case, "base_u64", u64, .uint64, &.{ 2, 6, 7 }, &u64_backing, .default_inner_unit);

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
    const base_i64 = try mlxLiteral(&case, "base_i64", i64, .int64, &.{ 2, 6, 7 }, &i64_backing, .default_inner_unit);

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
    try case.finish();
}

test "gpu: op_contract embedTakeTile refuses strided views on contiguous-only routes" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    const LS = test_operands.LayoutSpec;

    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_5b01 });
        defer case.deinit();
        const d = try case.dims(.{ .V = 4, .H = 8, .M = 2 });
        const H: usize = @intCast(d.H);
        const t_strided = try case.input("t_strided", .float32, &.{ d.V, d.H }, .{ .layout = .default_inner_unit });
        const t_contig = try case.input("t_contig", .float32, &.{ d.V, d.H }, .{ .layout = LS.fromContract(ops_host.ops.embed_take_tile_contract, .table, .scalar_f32) });
        const id_vals = [_]i32{ 2, 1 };
        const ids = try case.input("ids", .int32, &.{d.M}, .{
            .layout = LS.fromContract(ops_host.ops.embed_take_tile_contract, .ids, .scalar_f32),
            .set = .{ .literal_i32 = &id_vals },
        });
        const out = try case.output("out", .float32, &.{ d.M, d.H }, .{ .layout = LS.fromContract(ops_host.ops.embed_take_tile_contract, .out, .scalar_f32) });

        var cb = try ctx.beginCommandBuffer(true);
        defer cb.release();
        var enc = try cb.beginCompute();
        try std.testing.expectError(qs.Error.InvalidShape, ops_host.ops.embedTakeTile(ctx.dev, &ctx.pipelines, &enc, t_strided.tensor, ids.tensor, out.tensor, 1));
        try ops_host.ops.embedTakeTile(ctx.dev, &ctx.pipelines, &enc, t_contig.tensor, ids.tensor, out.tensor, 1);
        enc.end();
        _ = try cb.commitAndWait();

        const tc = try t_contig.logical(f32);
        var want: [2 * 8]f32 = undefined;
        @memcpy(want[0..H], tc[2 * H ..][0..H]);
        @memcpy(want[H .. 2 * H], tc[1 * H ..][0..H]);
        try out.expectEqual(f32, &want);
        try case.finish();
    }
    // BF16 scalar (H=12, not multiple of 16) and vec16 (H=16) routes
    for ([_]i32{ 12, 16 }) |h_bf| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_5b10 ^ @as(u64, @intCast(h_bf)) });
        defer case.deinit();
        const route: ops_host.ops.EmbedTakeTileRoute = if (h_bf == 16) .vec16_bf16 else .scalar_bf16;
        const d = try case.dims(.{ .V = 4, .H = h_bf, .M = 2 });
        const H: usize = @intCast(d.H);
        const t_strided = try case.input("t_strided", .bfloat16, &.{ d.V, d.H }, .{ .layout = .default_inner_unit });
        const t_contig = try case.input("t_contig", .bfloat16, &.{ d.V, d.H }, .{ .layout = LS.fromContract(ops_host.ops.embed_take_tile_contract, .table, route) });
        const id_vals = [_]i32{ 3, 0 };
        const ids = try case.input("ids", .int32, &.{d.M}, .{
            .layout = LS.fromContract(ops_host.ops.embed_take_tile_contract, .ids, route),
            .set = .{ .literal_i32 = &id_vals },
        });
        const out = try case.output("out", .bfloat16, &.{ d.M, d.H }, .{ .layout = LS.fromContract(ops_host.ops.embed_take_tile_contract, .out, route) });

        var cb = try ctx.beginCommandBuffer(true);
        defer cb.release();
        var enc = try cb.beginCompute();
        try std.testing.expectError(qs.Error.InvalidShape, ops_host.ops.embedTakeTile(ctx.dev, &ctx.pipelines, &enc, t_strided.tensor, ids.tensor, out.tensor, 1));
        try ops_host.ops.embedTakeTile(ctx.dev, &ctx.pipelines, &enc, t_contig.tensor, ids.tensor, out.tensor, 1);
        enc.end();
        _ = try cb.commitAndWait();

        const tc = try t_contig.logical(u16);
        const want = try std.testing.allocator.alloc(u16, 2 * H);
        defer std.testing.allocator.free(want);
        @memcpy(want[0..H], tc[3 * H ..][0..H]);
        @memcpy(want[H .. 2 * H], tc[0..H]);
        try out.expectEqual(u16, want);
        try case.finish();
    }
}

test "gpu: op_contract tileBf16 and elemwiseBroadcast refuse forbidden aliases and strided outputs" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    const LS = test_operands.LayoutSpec;

    // 1. tileBf16: aliasing src/dst and strided src refused; valid contiguous tile succeeds bit-exact.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_5c01 });
        defer case.deinit();
        const d = try case.dims(.{ .O = 2, .R = 3, .IN = 4 });
        const src_strided = try case.input("src_strided", .bfloat16, &.{ d.O, d.IN }, .{ .layout = .default_inner_unit });
        const src = try case.input("src", .bfloat16, &.{ d.O, d.IN }, .{ .layout = LS.fromContract(ops_host.ops.tile_bf16_contract, .src, .metal) });
        const dst = try case.output("dst", .bfloat16, &.{ d.O, d.R, d.IN }, .{ .layout = LS.fromContract(ops_host.ops.tile_bf16_contract, .dst, .metal) });
        const alias_buf = try case.scratch("alias_buf", .bfloat16, &.{ d.O, d.R, d.IN }, .{ .layout = LS.fromContract(ops_host.ops.tile_bf16_contract, .dst, .metal) });

        var src_alias = alias_buf.tensor;
        src_alias.ndim = 2;
        src_alias.shape = .{ d.O, d.IN, 0, 0, 0, 0, 0, 0 };
        src_alias.strides = .{ d.IN, 1, 0, 0, 0, 0, 0, 0 };

        var cb = try ctx.beginCommandBuffer(true);
        defer cb.release();
        var enc = try cb.beginCompute();
        try std.testing.expectError(qs.Error.InvalidShape, ops_host.ops.tileBf16(ctx.dev, &ctx.pipelines, &enc, src_strided.tensor, dst.tensor, 2, 4, 3));
        try std.testing.expectError(qs.Error.InvalidShape, ops_host.ops.tileBf16(ctx.dev, &ctx.pipelines, &enc, src_alias, alias_buf.tensor, 2, 4, 3));
        try ops_host.ops.tileBf16(ctx.dev, &ctx.pipelines, &enc, src.tensor, dst.tensor, 2, 4, 3);
        enc.end();
        _ = try cb.commitAndWait();

        const s = try src.logical(u16);
        var want: [2 * 3 * 4]u16 = undefined;
        for (0..2) |o| for (0..3) |r| for (0..4) |k| {
            want[(o * 3 + r) * 4 + k] = s[o * 4 + k];
        };
        try dst.expectEqual(u16, &want);
        try case.finish();
    }

    // 2. elemwiseBroadcast: out aliasing b, strided out, and out aliasing broadcast a refused;
    //    strided input a with contiguous non-aliasing out and exact in-place out == a succeed bit-exact.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_5c02 });
        defer case.deinit();
        const d = try case.dimsAllow(.{ .R = 2, .R1 = 1, .C = 8 }, .{ .one = &.{.R1} });
        const a_strided = try case.input("a_strided", .bfloat16, &.{ d.R, d.C }, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .a, .bcast_bf16),
        });
        const b = try case.input("b", .bfloat16, &.{ d.R1, d.C }, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .b, .bcast_bf16),
        });
        const out = try case.output("out", .bfloat16, &.{ d.R, d.C }, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .out, .bcast_bf16),
        });
        const out_strided = try case.scratch("out_strided", .bfloat16, &.{ d.R, d.C }, .{ .layout = .default_inner_unit });
        const b_same = try case.input("b_same", .bfloat16, &.{ d.R, d.C }, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .b, .fast_bf16),
        });
        const a_inplace = try case.inout("a_inplace", .bfloat16, &.{ d.R, d.C }, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .a, .fast_bf16),
        });
        const a_in_init = try std.testing.allocator.dupe(u16, try a_inplace.logical(u16));
        defer std.testing.allocator.free(a_in_init);

        var a_bcast_alias = out.tensor;
        a_bcast_alias.shape = .{ d.R1, d.C, 0, 0, 0, 0, 0, 0 };
        a_bcast_alias.strides = .{ d.C, 1, 0, 0, 0, 0, 0, 0 };

        var cb = try ctx.beginCommandBuffer(true);
        defer cb.release();
        var enc = try cb.beginCompute();
        try std.testing.expectError(qs.Error.InvalidShape, ops_host.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_inplace.tensor, b_same.tensor, b_same.tensor, .sub));
        try std.testing.expectError(qs.Error.InvalidShape, ops_host.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_bcast_alias, b.tensor, out.tensor, .add));
        try std.testing.expectError(qs.Error.InvalidShape, ops_host.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_inplace.tensor, b_same.tensor, out_strided.tensor, .add));
        try ops_host.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_strided.tensor, b.tensor, out.tensor, .add);
        try ops_host.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_inplace.tensor, b_same.tensor, a_inplace.tensor, .sub);
        enc.end();
        _ = try cb.commitAndWait();

        const as_l = try a_strided.logical(u16);
        const b_l = try b.logical(u16);
        const bs_l = try b_same.logical(u16);
        var want_add: [2 * 8]u16 = undefined;
        var want_sub: [2 * 8]u16 = undefined;
        for (0..2) |r| for (0..8) |c| {
            want_add[r * 8 + c] = qs.f32ToBf16(qs.bf16ToF32(as_l[r * 8 + c]) + qs.bf16ToF32(b_l[c]));
            want_sub[r * 8 + c] = qs.f32ToBf16(qs.bf16ToF32(a_in_init[r * 8 + c]) - qs.bf16ToF32(bs_l[r * 8 + c]));
        };
        try out.expectEqual(u16, &want_add);
        try a_inplace.expectEqual(u16, &want_sub);
        try case.finish();
    }
}

test "gpu: op_contract stride-capable copyStrided accepts strided inputs bit-exact" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();

    // 3. copyStrided: strided src (inner stride >= 2 AND transposed view >= 8x8 -> tiled transpose) into contiguous dst.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_1403 });
        defer case.deinit();
        const d = try case.dims(.{ .R = 9, .C = 11 });
        const src_base = try case.input("src_base", .bfloat16, &.{ d.R, d.C }, .{
            .layout = .packed_no_contract,
        });
        const src_strided = try case.input("src_strided", .bfloat16, &.{ d.R, d.C }, .{
            .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.copy_strided_contract, .src, .generic_nd),
        });
        const dst_trans = try case.output("dst_trans", .bfloat16, &.{ d.C, d.R }, .{
            .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.copy_strided_contract, .dst, .generic_nd),
        });
        const dst_strided = try case.output("dst_strided", .bfloat16, &.{ d.R, d.C }, .{
            .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.copy_strided_contract, .dst, .generic_nd),
        });

        var src_trans = src_base.tensor;
        src_trans.shape[0] = d.C;
        src_trans.shape[1] = d.R;
        src_trans.strides[0] = 1;
        src_trans.strides[1] = d.C;

        var cb = try ctx.beginCommandBuffer(true);
        defer cb.release();
        var enc = try cb.beginCompute();
        try ops_host.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, src_trans, dst_trans.tensor);
        try ops_host.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, src_strided.tensor, dst_strided.tensor);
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
// (mlx_where {u8,u16,u64}, mlx_arange {bf16,f16,i32,u32}, qs_fill_{u8,u16},
//  qs_pad_{u8,u64}, qs_elem_slice_update_{u8,u16,u32,u64},
//  mlx_slice_update_dynamic {u8,u16,u32,u64})
// ============================================================================

fn elemSlice2EvalAndRead(comptime T: type, arr: quickmlx.mlx.mlx_array, n: usize) ![]const T {
    const m = quickmlx.mlx;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(arr));
    try std.testing.expectEqual(n, m.mlx_array_size(arr));
    const ptr: ?[*]const T = switch (T) {
        u8 => m.mlx_array_data_uint8(arr),
        u16 => m.mlx_array_data_uint16(arr),
        f16 => m.mlx_array_data_float16(arr),
        i32 => m.mlx_array_data_int32(arr),
        u32 => m.mlx_array_data_uint32(arr),
        u64 => m.mlx_array_data_uint64(arr),
        f32 => m.mlx_array_data_float32(arr),
        else => @compileError("unsupported elemSlice2EvalAndRead type"),
    };
    try std.testing.expect(ptr != null);
    return ptr.?[0..n];
}

test "gpu: #667 qs_elem_slice2 where (u8, u16, u64) contiguous + 3-way broadcast exact" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6672_0001 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });

    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 3-way broadcast: cond [3, 1, 5], a [1, 4, 5], b [3, 4, 1] -> [3, 4, 5] (60 elems)
    // plus contiguous [15] -> exercises both is_contig=0 (qs_decode_where) and is_contig=1.
    var cond_bc: [3 * 5]bool = undefined;
    for (&cond_bc, 0..) |*v, i| v.* = ((i * 5 + 2) % 3) != 0;
    var cond_ct: [15]bool = undefined;
    for (&cond_ct, 0..) |*v, i| v.* = ((i * 7 + 1) % 4) < 2;

    const cond_bc_arr = try mlxLiteral(&case, "cond_bc", bool, .bool_, &.{ 3, 1, 5 }, &cond_bc, .default_inner_unit);
    const cond_ct_arr = try mlxLiteral(&case, "cond_ct", bool, .bool_, &.{15}, &cond_ct, .packed_no_contract);

    // 1. mlx_where u8
    {
        var a_bc: [4 * 5]u8 = undefined;
        var b_bc: [3 * 4]u8 = undefined;
        for (&a_bc, 0..) |*v, i| v.* = @intCast((i * 11 + 17) & 0xFF);
        for (&b_bc, 0..) |*v, i| v.* = @intCast((i * 19 + 131) & 0xFF);
        const a_arr = try mlxLiteral(&case, "a_u8_bc", u8, .uint8, &.{ 1, 4, 5 }, &a_bc, .default_inner_unit);
        const b_arr = try mlxLiteral(&case, "b_u8_bc", u8, .uint8, &.{ 3, 4, 1 }, &b_bc, .default_inner_unit);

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
        const ac = try mlxLiteral(&case, "a_u8_ct", u8, .uint8, &.{15}, &a_ct, .packed_no_contract);
        const bc = try mlxLiteral(&case, "b_u8_ct", u8, .uint8, &.{15}, &b_ct, .packed_no_contract);
        var out_ct = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_ct);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_where(&out_ct, cond_ct_arr, ac, bc, s));
        const got_ct = try elemSlice2EvalAndRead(u8, out_ct, 15);
        for (0..15) |i| try std.testing.expectEqual(if (cond_ct[i]) a_ct[i] else b_ct[i], got_ct[i]);
    }

    // 2. mlx_where u16
    {
        var a_bc: [4 * 5]u16 = undefined;
        var b_bc: [3 * 4]u16 = undefined;
        for (&a_bc, 0..) |*v, i| v.* = @intCast(0x1200 + i * 257);
        for (&b_bc, 0..) |*v, i| v.* = @intCast(0xA400 + i * 313);
        const a_arr = try mlxLiteral(&case, "a_u16_bc", u16, .uint16, &.{ 1, 4, 5 }, &a_bc, .default_inner_unit);
        const b_arr = try mlxLiteral(&case, "b_u16_bc", u16, .uint16, &.{ 3, 4, 1 }, &b_bc, .default_inner_unit);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_where(&out, cond_bc_arr, a_arr, b_arr, s));
        const got = try elemSlice2EvalAndRead(u16, out, 60);
        for (0..3) |d0| for (0..4) |d1| for (0..5) |d2| {
            const ref = if (cond_bc[d0 * 5 + d2]) a_bc[d1 * 5 + d2] else b_bc[d0 * 4 + d1];
            try std.testing.expectEqual(ref, got[(d0 * 4 + d1) * 5 + d2]);
        };
    }

    // 3. mlx_where u64 (distinct upper and lower 32-bit halves)
    {
        var a_bc: [4 * 5]u64 = undefined;
        var b_bc: [3 * 4]u64 = undefined;
        for (&a_bc, 0..) |*v, i| v.* = (@as(u64, 0x1100_0000 + i * 19) << 32) | @as(u64, 0x2200_0000 + i * 37);
        for (&b_bc, 0..) |*v, i| v.* = (@as(u64, 0xCC00_0000 + i * 29) << 32) | @as(u64, 0xDD00_0000 + i * 41);
        const a_arr = try mlxLiteral(&case, "a_u64_bc", u64, .uint64, &.{ 1, 4, 5 }, &a_bc, .default_inner_unit);
        const b_arr = try mlxLiteral(&case, "b_u64_bc", u64, .uint64, &.{ 3, 4, 1 }, &b_bc, .default_inner_unit);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_where(&out, cond_bc_arr, a_arr, b_arr, s));
        const got = try elemSlice2EvalAndRead(u64, out, 60);
        for (0..3) |d0| for (0..4) |d1| for (0..5) |d2| {
            const ref = if (cond_bc[d0 * 5 + d2]) a_bc[d1 * 5 + d2] else b_bc[d0 * 4 + d1];
            try std.testing.expectEqual(ref, got[(d0 * 4 + d1) * 5 + d2]);
        };
    }
    try case.finish();
}

test "gpu: arange refuses bool and a length above INT_MAX, and takes an infinite step as stock does" {
    const m = quickmlx.mlx;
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
    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1. mlx_arange bf16: non-bf16-exact start/step so RNE differs from truncation on 3/14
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

    // 2. mlx_arange f16: descending non-f16-exact step (10/13 differ from f16-via-bf16, 4/13 round up).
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

    // 3. mlx_arange i32: negative start and descending negative step (kills abs(start_i) mutant).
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

    // 4. mlx_arange u32: > 2^31 start with non-unit step (kills float32-path precision loss and saturating signed cast).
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
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6672_0002 });
    defer case.deinit();
    {
        const val_u8: u8 = 0xA7;
        const val_arr = try mlxLiteral(&case, "fill_u8", u8, .uint8, &.{}, &.{val_u8}, .packed_no_contract);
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
        const val_arr = try mlxLiteral(&case, "fill_u16", u16, .uint16, &.{}, &.{val_u16}, .packed_no_contract);
        const sh = [_]c_int{23};
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&out, &sh, 1, val_arr, .uint16, s));
        const got = try elemSlice2EvalAndRead(u16, out, 23);
        for (got) |v| try std.testing.expectEqual(val_u16, v);
    }
    try case.finish();
}

test "gpu: #667 qs_elem_slice2 pad (u8, u64) strided constant + edge exact" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6672_0003 });
    defer case.deinit();

    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // Padded backing [3, 7] -> slice [0..3, 1..5] -> [3, 4] -> transpose [1, 0] -> [4, 3]
    // (non-contiguous strides [1, 7], non-zero byte_offset). Pad axes [0, 1] with
    // low=[2, 1], high=[1, 3] -> output shape [7, 7].
    const st = [_]c_int{ 0, 1 };
    const sp = [_]c_int{ 3, 5 };
    const sr = [_]c_int{ 1, 1 };
    const perm = [_]c_int{ 1, 0 };
    const axes = [_]c_int{ 0, 1 };
    const lo = [_]c_int{ 2, 1 };
    const hi = [_]c_int{ 1, 3 };

    // 1. u8 pad (constant + edge)
    {
        var back: [3 * 7]u8 = undefined;
        for (&back, 0..) |*v, i| v.* = @intCast(0x20 + i * 7);
        const base = try mlxLiteral(&case, "pad_u8_base", u8, .uint8, &.{ 3, 7 }, &back, .default_inner_unit);
        var sl = m.mlx_array_new();
        defer _ = m.mlx_array_free(sl);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&sl, base, &st, 2, &sp, 2, &sr, 2, s));
        var tr = m.mlx_array_new();
        defer _ = m.mlx_array_free(tr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&tr, sl, &perm, 2, s));

        const pv_u8: u8 = 0xC3;
        const pv_arr = try mlxLiteral(&case, "pad_u8_val", u8, .uint8, &.{}, &.{pv_u8}, .packed_no_contract);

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

    // 2. u64 pad (constant with full 64-bit pad value + edge)
    {
        var back: [3 * 7]u64 = undefined;
        for (&back, 0..) |*v, i| {
            v.* = (@as(u64, 0x9000_0000 + i * 31) << 32) | @as(u64, 0x0500_0000 + i * 47);
        }
        const base = try mlxLiteral(&case, "pad_u64_base", u64, .uint64, &.{ 3, 7 }, &back, .default_inner_unit);
        var sl = m.mlx_array_new();
        defer _ = m.mlx_array_free(sl);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&sl, base, &st, 2, &sp, 2, &sr, 2, s));
        var tr = m.mlx_array_new();
        defer _ = m.mlx_array_free(tr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&tr, sl, &perm, 2, s));

        const pv_u64: u64 = 0xCAFE_BABE_1234_5678;
        const pv_arr = try mlxLiteral(&case, "pad_u64_val", u64, .uint64, &.{}, &.{pv_u64}, .packed_no_contract);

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
    try case.finish();
}

test "gpu: #667 qs_elem_slice2 elem_slice_update (u8, u16, u32, u64) stepped + transposed upd exact" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6672_0004 });
    defer case.deinit();

    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 3D dst [2, 6, 7], stepped slice [0..2:1, 1..6:2, 1..7:2] -> target slice shape [2, 3, 3].
    // step != 1 forces qs_elem_slice_update_{u8,u16,u32,u64} (bypassing ext.ops.sliceUpdate).
    // Update tensor is transposed from [2, 3, 3] with axes [0, 2, 1] so upd_strides are non-contiguous.
    const Helper = struct {
        fn run(case_ptr: *test_operands.Case, comptime T: type, dt: qs.DType, base_seed: u64, upd_seed: u64, stream: m.mlx_stream) !void {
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
            const dst_arr = try mlxLiteral(case_ptr, "dst", T, dt, &.{ 2, 6, 7 }, &dst_h, .default_inner_unit);
            const upd_raw = try mlxLiteral(case_ptr, "upd", T, dt, &.{ 2, 3, 3 }, &upd_h, .default_inner_unit);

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

    try Helper.run(&case, u8, .uint8, 0x10, 0xA0, s);
    try Helper.run(&case, u16, .uint16, 0x1200, 0xB300, s);
    try Helper.run(&case, u32, .uint32, 0x2000_1000, 0xD000_5000, s);
    try Helper.run(&case, u64, .uint64, 0x3000_0001, 0xE000_0009, s);
    try case.finish();
}

test "gpu: #667 #1369 dynamic slice & dynamic slice update (Stock MLX route, all widths, strided, broadcast, 4D)" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6672_0005 });
    defer case.deinit();

    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1. 3D dst [2, 6, 7], upd [2, 2, 3] (transposed from [2, 3, 2] -> non-contiguous upd_strides),
    // axes=[1, 2], across u8/u16/u32/u64 + round-trip via mlx_slice_dynamic.
    const Helper = struct {
        fn run(case_ptr: *test_operands.Case, comptime T: type, dt: qs.DType, base_seed: u64, upd_seed: u64, stream: m.mlx_stream) !void {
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
            const dst_arr = try mlxLiteral(case_ptr, "dst", T, dt, &.{ 2, 6, 7 }, &dst_h, .default_inner_unit);
            const upd_raw = try mlxLiteral(case_ptr, "upd", T, dt, &.{ 2, 3, 2 }, &upd_h, .default_inner_unit);

            const perm = [_]c_int{ 0, 2, 1 };
            var upd_tr = m.mlx_array_new();
            defer _ = m.mlx_array_free(upd_tr);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&upd_tr, upd_raw, &perm, 3, stream));

            const axes = [_]c_int{ 1, 2 };
            const starts_list = [_][2]i32{ .{ 0, 0 }, .{ 2, 3 }, .{ 4, 4 } };
            for (starts_list) |st| {
                const st_arr = try mlxLiteral(case_ptr, "starts", i32, .int32, &.{2}, &st, .default_inner_unit);

                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_dynamic(&out, dst_arr, upd_tr, st_arr, &axes, 2, stream));

                var ref = dst_h;
                var sliced_ref: [2 * 2 * 3]T = undefined;
                for (0..2) |b| for (0..2) |r| for (0..3) |c| {
                    const uval = upd_h[(b * 3 + c) * 2 + r];
                    ref[(b * 6 + (@as(usize, @intCast(st[0])) + r)) * 7 + (@as(usize, @intCast(st[1])) + c)] = uval;
                    sliced_ref[(b * 2 + r) * 3 + c] = uval;
                };
                const got = try elemSlice2EvalAndRead(T, out, dst_h.len);
                try std.testing.expectEqualSlices(T, &ref, got);

                // Round-trip via mlx_slice_dynamic at the exact same dynamic start.
                var sl = m.mlx_array_new();
                defer _ = m.mlx_array_free(sl);
                const sz = [_]c_int{ 2, 2, 3 };
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_dynamic(&sl, out, st_arr, &axes, 2, &sz, 3, stream));
                const got_sl = try elemSlice2EvalAndRead(T, sl, sliced_ref.len);
                try std.testing.expectEqualSlices(T, &sliced_ref, got_sl);
            }
        }
    };

    try Helper.run(&case, u8, .uint8, 0x11, 0xC0, s);
    try Helper.run(&case, u16, .uint16, 0x2100, 0xD400, s);
    try Helper.run(&case, u32, .uint32, 0x3000_0001, 0xE000_0005, s);
    try Helper.run(&case, u64, .uint64, 0x4000_0003, 0xF000_0007, s);

    // 2. All 8 integer index dtypes in compute_dynamic_offset_<dtype> + non-contiguous start + transposed src/out.
    {
        var base_f32: [12]f32 = undefined;
        for (&base_f32, 0..) |*v, i| v.* = @floatFromInt(i);
        const x_arr = try mlxLiteral(&case, "x4x3", f32, .float32, &.{ 4, 3 }, &base_f32, .default_inner_unit);
        const tr2 = [_]c_int{ 1, 0 };
        var xt = m.mlx_array_new();
        defer _ = m.mlx_array_free(xt);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&xt, x_arr, &tr2, 2, s)); // [3, 4], strides (1, 3)

        const axes2 = [_]c_int{ 0, 1 };
        const sz2 = [_]c_int{ 2, 2 };
        const want_sl = [_]f32{ 7, 10, 8, 11 };

        const st_i32_vals = [_]i32{ 1, 99, 2, 88 };
        const st_base = try mlxLiteral(&case, "st_nc", i32, .int32, &.{4}, &st_i32_vals, .default_inner_unit);
        inline for (.{
            m.mlx_dtype.uint8,
            m.mlx_dtype.uint16,
            m.mlx_dtype.uint32,
            m.mlx_dtype.uint64,
            m.mlx_dtype.int8,
            m.mlx_dtype.int16,
            m.mlx_dtype.int32,
            m.mlx_dtype.int64,
        }) |idt| {
            var st_full = m.mlx_array_new();
            defer _ = m.mlx_array_free(st_full);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&st_full, st_base, idt, s));
            var st_nc = m.mlx_array_new();
            defer _ = m.mlx_array_free(st_nc);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&st_nc, st_full, &[_]c_int{0}, 1, &[_]c_int{4}, 1, &[_]c_int{2}, 1, s));

            var sl = m.mlx_array_new();
            defer _ = m.mlx_array_free(sl);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_dynamic(&sl, xt, st_nc, &axes2, 2, &sz2, 2, s));
            const got_sl = try elemSlice2EvalAndRead(f32, sl, 4);
            try std.testing.expectEqualSlices(f32, &want_sl, got_sl);
        }

        // Col-contiguous src in mlx_slice_update_dynamic preserves strides (1, 3) and updates the exact logical cells.
        const u_vals = [_]f32{ 100, 101, 102, 103 };
        const u_arr = try mlxLiteral(&case, "u2x2", f32, .float32, &.{ 2, 2 }, &u_vals, .default_inner_unit);
        const st_i64 = [_]i64{ 1, 2 };
        const st_arr = try mlxLiteral(&case, "st_i64", i64, .int64, &.{2}, &st_i64, .default_inner_unit);
        var yt = m.mlx_array_new();
        defer _ = m.mlx_array_free(yt);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_dynamic(&yt, xt, u_arr, st_arr, &axes2, 2, s));
        var yt_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(yt_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&yt_c, yt, false, s));
        const got_yt = try elemSlice2EvalAndRead(f32, yt_c, 12);
        const want_yt = [_]f32{ 0, 3, 6, 9, 1, 4, 100, 101, 2, 5, 102, 103 };
        try std.testing.expectEqualSlices(f32, &want_yt, got_yt);
    }

    // 3. 4D non-collapsible (ggn2_dynamic_copy) + broadcast scalar src (CopyType::Scalar) + fewer-dim broadcast upd.
    {
        var x4_h: [2 * 3 * 4 * 5]f32 = undefined;
        for (&x4_h, 0..) |*v, i| v.* = @floatFromInt(i);
        const x4 = try mlxLiteral(&case, "x4d", f32, .float32, &.{ 2, 3, 4, 5 }, &x4_h, .default_inner_unit);
        const perm4 = [_]c_int{ 0, 2, 1, 3 };
        var x4t = m.mlx_array_new();
        defer _ = m.mlx_array_free(x4t);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&x4t, x4, &perm4, 4, s)); // [2, 4, 3, 5]

        const st4_i32_h = [_]i32{ 1, 2, 1, 2 };
        const st4_i32 = try mlxLiteral(&case, "st4", i32, .int32, &.{4}, &st4_i32_h, .default_inner_unit);
        var st4 = m.mlx_array_new();
        defer _ = m.mlx_array_free(st4);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&st4, st4_i32, .int8, s));
        const axes4 = [_]c_int{ 0, 1, 2, 3 };
        const sz4 = [_]c_int{ 1, 2, 2, 2 };
        var sl4 = m.mlx_array_new();
        defer _ = m.mlx_array_free(sl4);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_dynamic(&sl4, x4t, st4, &axes4, 4, &sz4, 4, s));
        const got_sl4 = try elemSlice2EvalAndRead(f32, sl4, 8);
        const want_sl4 = [_]f32{ 92, 93, 112, 113, 97, 98, 117, 118 };
        try std.testing.expectEqualSlices(f32, &want_sl4, got_sl4);

        // Broadcast scalar src -> CopyType::Scalar into row-contiguous output, then update row 1 with 0D scalar update.
        const five = [_]f32{5.0};
        const sc5 = try mlxLiteral(&case, "sc5", f32, .float32, &.{}, &five, .default_inner_unit);
        var bsrc = m.mlx_array_new();
        defer _ = m.mlx_array_free(bsrc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_broadcast_to(&bsrc, sc5, &[_]c_int{ 2, 3 }, 2, s));
        const nine = [_]f32{9.0};
        const sc9 = try mlxLiteral(&case, "sc9", f32, .float32, &.{}, &nine, .default_inner_unit);
        const st0d_h = [_]i32{1};
        const st0d = try mlxLiteral(&case, "st0d", i32, .int32, &.{}, &st0d_h, .default_inner_unit);
        var bout = m.mlx_array_new();
        defer _ = m.mlx_array_free(bout);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_dynamic(&bout, bsrc, sc9, st0d, &[_]c_int{-2}, 1, s));
        const got_b = try elemSlice2EvalAndRead(f32, bout, 6);
        try std.testing.expectEqualSlices(f32, &[_]f32{ 5, 5, 5, 9, 9, 9 }, got_b);
    }

    try case.finish();
}

// ============================================================================
// #667 quickgroup-elem tail: final 15 untested kernels across movement (8),
// reduce_tile (2), and unary_binary (5) -> 100% quickgroup-elem GPU coverage
// ============================================================================

fn elemTailRead(comptime T: type, arr: quickmlx.mlx.mlx_array, n: usize) ![]const T {
    const m = quickmlx.mlx;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(arr));
    try std.testing.expectEqual(n, m.mlx_array_size(arr));
    const ptr: ?[*]const T = switch (T) {
        bool => m.mlx_array_data_bool(arr),
        i8 => m.mlx_array_data_int8(arr),
        i16 => m.mlx_array_data_int16(arr),
        i64 => m.mlx_array_data_int64(arr),
        u8 => m.mlx_array_data_uint8(arr),
        u16 => m.mlx_array_data_uint16(arr),
        u32 => m.mlx_array_data_uint32(arr),
        u64 => m.mlx_array_data_uint64(arr),
        f32 => m.mlx_array_data_float32(arr),
        else => @compileError("unsupported elemTailRead type"),
    };
    return (ptr orelse return error.TestUnexpectedResult)[0..n];
}

test "gpu: #667 qs_elem_tail arange (i8, i16, i64, u8, u16, u64) positive/negative/stepped exact" {
    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1. mlx_arange i8 (positive + negative step)
    {
        var a = m.mlx_array_new();
        var b = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(a);
            _ = m.mlx_array_free(b);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&a, -20.0, 25.0, 7.0, .int8, s));
        try std.testing.expectEqualSlices(i8, &.{ -20, -13, -6, 1, 8, 15, 22 }, try elemTailRead(i8, a, 7));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&b, 10.0, -8.0, -5.0, .int8, s));
        try std.testing.expectEqualSlices(i8, &.{ 10, 5, 0, -5 }, try elemTailRead(i8, b, 4));
    }
    // 2. mlx_arange i16
    {
        var a = m.mlx_array_new();
        defer _ = m.mlx_array_free(a);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&a, -1000.0, 1500.0, 500.0, .int16, s));
        try std.testing.expectEqualSlices(i16, &.{ -1000, -500, 0, 500, 1000 }, try elemTailRead(i16, a, 5));
    }
    // 3. mlx_arange i64
    {
        var a = m.mlx_array_new();
        defer _ = m.mlx_array_free(a);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&a, -1_000_000.0, 1_500_000.0, 500_000.0, .int64, s));
        try std.testing.expectEqualSlices(i64, &.{ -1_000_000, -500_000, 0, 500_000, 1_000_000 }, try elemTailRead(i64, a, 5));
    }
    // 4. mlx_arange u8
    {
        var a = m.mlx_array_new();
        defer _ = m.mlx_array_free(a);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&a, 5.0, 200.0, 39.0, .uint8, s));
        try std.testing.expectEqualSlices(u8, &.{ 5, 44, 83, 122, 161 }, try elemTailRead(u8, a, 5));
    }
    // 5. mlx_arange u16
    {
        var a = m.mlx_array_new();
        defer _ = m.mlx_array_free(a);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&a, 1000.0, 41000.0, 10000.0, .uint16, s));
        try std.testing.expectEqualSlices(u16, &.{ 1000, 11000, 21000, 31000 }, try elemTailRead(u16, a, 4));
    }
    // 6. mlx_arange u64
    {
        var a = m.mlx_array_new();
        defer _ = m.mlx_array_free(a);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&a, 100.0, 1100.0, 250.0, .uint64, s));
        try std.testing.expectEqualSlices(u64, &.{ 100, 350, 600, 850 }, try elemTailRead(u64, a, 4));
    }
}

test "gpu: #667 qs_elem_tail movement & tile (where_u32, pad_u32, tile_general_u32) exact" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6673_0001 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });

    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1. mlx_where u32 (3-way broadcast [3,1,5] / [1,4,5] / [3,4,1] -> [3,4,5])
    {
        var cond_h: [15]bool = undefined;
        for (&cond_h, 0..) |*v, i| v.* = ((i * 3 + 1) % 2) == 0;
        var a_h: [20]u32 = undefined;
        for (&a_h, 0..) |*v, i| v.* = 0xA000_0000 +% @as(u32, @intCast(i * 17));
        var b_h: [12]u32 = undefined;
        for (&b_h, 0..) |*v, i| v.* = 0xB000_0000 +% @as(u32, @intCast(i * 23));

        const ca = try mlxLiteral(&case, "cond", bool, .bool_, &.{ 3, 1, 5 }, &cond_h, .default_inner_unit);
        const aa = try mlxLiteral(&case, "a_u32", u32, .uint32, &.{ 1, 4, 5 }, &a_h, .default_inner_unit);
        const ba = try mlxLiteral(&case, "b_u32", u32, .uint32, &.{ 3, 4, 1 }, &b_h, .default_inner_unit);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_where(&out, ca, aa, ba, s));
        const got = try elemTailRead(u32, out, 60);
        for (0..3) |d0| for (0..4) |d1| for (0..5) |d2| {
            const want = if (cond_h[d0 * 5 + d2]) a_h[d1 * 5 + d2] else b_h[d0 * 4 + d1];
            try std.testing.expectEqual(want, got[(d0 * 4 + d1) * 5 + d2]);
        };
    }

    // 2. u32 pad (constant + edge pad on [2, 3] -> [4, 6])
    {
        const src_h = [_]u32{ 11, 22, 33, 44, 55, 66 };
        const pv: u32 = 0xDEAD_BEEF;
        const src = try mlxLiteral(&case, "pad_src", u32, .uint32, &.{ 2, 3 }, &src_h, .default_inner_unit);
        const pad_val = try mlxLiteral(&case, "pad_val", u32, .uint32, &.{}, &.{pv}, .packed_no_contract);
        const axes = [_]c_int{ 0, 1 };
        const lo = [_]c_int{ 1, 2 };
        const hi = [_]c_int{ 1, 1 };

        var out_c = m.mlx_array_new();
        var out_e = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(out_c);
            _ = m.mlx_array_free(out_e);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad(&out_c, src, &axes, 2, &lo, 2, &hi, 2, pad_val, "constant", s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad(&out_e, src, &axes, 2, &lo, 2, &hi, 2, pad_val, "edge", s));
        const got_c = try elemTailRead(u32, out_c, 24);
        const got_e = try elemTailRead(u32, out_e, 24);
        for (0..4) |r| for (0..6) |c| {
            const in_r = r >= 1 and r < 3;
            const in_c = c >= 2 and c < 5;
            const want_c = if (in_r and in_c) src_h[(r - 1) * 3 + (c - 2)] else pv;
            const cr: usize = if (r < 1) 0 else if (r >= 3) 1 else r - 1;
            const cc: usize = if (c < 2) 0 else if (c >= 5) 2 else c - 2;
            const want_e = src_h[cr * 3 + cc];
            try std.testing.expectEqual(want_c, got_c[r * 6 + c]);
            try std.testing.expectEqual(want_e, got_e[r * 6 + c]);
        };
    }

    // 3. u32 general tile ([2, 3] tiled by [2, 3] -> [4, 9]; 3*4=12B non-16B-aligned inner width)
    {
        const src_h = [_]u32{ 101, 202, 303, 404, 505, 606 };
        const reps = [_]c_int{ 2, 3 };
        const src = try mlxLiteral(&case, "tile_src", u32, .uint32, &.{ 2, 3 }, &src_h, .default_inner_unit);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_tile(&out, src, &reps, 2, s));
        const got = try elemTailRead(u32, out, 36);
        for (0..4) |r| for (0..9) |c| {
            try std.testing.expectEqual(src_h[(r % 2) * 3 + (c % 3)], got[r * 9 + c]);
        };
    }
    try case.finish();
}

test "gpu: #667 qs_elem_tail cum_axis_f32 (cumsum + cummax, all 4 reverse/inclusive modes, NaN/+-0 bits) exact" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6673_0002 });
    defer case.deinit();

    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const O: usize = 2;
    const A: usize = 5;
    const I: usize = 3;
    var src_h: [O * A * I]f32 = undefined;
    for (&src_h, 0..) |*v, idx| {
        v.* = @as(f32, @floatFromInt(@as(i32, @intCast((idx * 7 + 2) % 13)) - 6)) * 0.5;
    }
    const neg_zero: f32 = @bitCast(@as(u32, 0x8000_0000));
    const qnan: f32 = @bitCast(@as(u32, 0x7FC0_0000));
    // Lane (0, 0): signed-zero tie [-2, -0, +0, 1.5, 1.5]
    const lane00 = [_]f32{ -2.0, neg_zero, 0.0, 1.5, 1.5 };
    // Lane (0, 1): signed-zero ties [+0, -0, -0, -1, +0]
    const lane01 = [_]f32{ 0.0, neg_zero, neg_zero, -1.0, 0.0 };
    // Lane (1, 0): NaN propagation [1, NaN, 2, 0.5, 3]
    const lane10 = [_]f32{ 1.0, qnan, 2.0, 0.5, 3.0 };
    for (0..A) |k| {
        src_h[(0 * A + k) * I + 0] = lane00[k];
        src_h[(0 * A + k) * I + 1] = lane01[k];
        src_h[(1 * A + k) * I + 0] = lane10[k];
    }

    const src = try mlxLiteral(&case, "cum_src", f32, .float32, &.{ O, A, I }, &src_h, .default_inner_unit);

    // Stock MLX 0.33.0 scan.h CumMax::combine(cur, prev): propagates NaN; on >= tie current wins.
    const mlxCumMax = struct {
        fn combine(cur: f32, prev: f32) f32 {
            if (std.math.isNan(cur) or std.math.isNan(prev)) return qnan;
            return if (cur >= prev) cur else prev;
        }
    }.combine;
    // Legacy metal::fmax(prev, cur) model (pre-#1190) used solely to verify that the NaN and +-0
    // divergence lanes remain covered by the exact assertions below.
    const legacyFmax = struct {
        fn combine(prev: f32, cur: f32) f32 {
            if (std.math.isNan(prev)) return cur;
            if (std.math.isNan(cur)) return prev;
            return if (cur > prev) cur else prev;
        }
    }.combine;

    var nan_exact_hits: usize = 0;
    var zero_exact_hits: usize = 0;
    for ([_]bool{ false, true }) |rev| {
        for ([_]bool{ true, false }) |incl| {
            // cumsum: bit-exact on finite outputs, isNan on NaN outputs (#922).
            {
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_cumsum_axis(&out, src, 1, rev, incl, m.mlx_optional_dtype.none(), s));
                const got = try elemTailRead(f32, out, O * A * I);
                for (0..O) |o| for (0..I) |inn| {
                    var acc: f32 = 0.0;
                    for (0..A) |step| {
                        const k = if (rev) (A - 1 - step) else step;
                        const off = (o * A + k) * I + inn;
                        const want = if (incl) blk: {
                            acc += src_h[off];
                            break :blk acc;
                        } else blk: {
                            const prev = acc;
                            acc += src_h[off];
                            break :blk prev;
                        };
                        if (std.math.isNan(want)) {
                            try std.testing.expect(std.math.isNan(got[off]));
                        } else {
                            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got[off])));
                        }
                    }
                };
            }
            // cummax: bit-exact against stock MLX 0.33.0 CumMax::combine (including NaN and +-0 ties, #1190).
            {
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_cummax_axis(&out, src, 1, rev, incl, s));
                const got = try elemTailRead(f32, out, O * A * I);
                for (0..O) |o| for (0..I) |inn| {
                    var acc_mlx: f32 = -std.math.inf(f32);
                    var acc_legacy: f32 = -std.math.inf(f32);
                    for (0..A) |step| {
                        const k = if (rev) (A - 1 - step) else step;
                        const off = (o * A + k) * I + inn;
                        const want_mlx = if (incl) blk: {
                            acc_mlx = mlxCumMax(src_h[off], acc_mlx);
                            break :blk acc_mlx;
                        } else blk: {
                            const prev = acc_mlx;
                            acc_mlx = mlxCumMax(src_h[off], acc_mlx);
                            break :blk prev;
                        };
                        const obs_legacy = if (incl) blk: {
                            acc_legacy = legacyFmax(acc_legacy, src_h[off]);
                            break :blk acc_legacy;
                        } else blk: {
                            const prev = acc_legacy;
                            acc_legacy = legacyFmax(acc_legacy, src_h[off]);
                            break :blk prev;
                        };
                        if (std.math.isNan(want_mlx)) {
                            try std.testing.expectEqual(@as(u32, @bitCast(qnan)), @as(u32, @bitCast(got[off])));
                            if (!std.math.isNan(obs_legacy)) nan_exact_hits += 1;
                        } else {
                            const want_bits: u32 = @bitCast(want_mlx);
                            const legacy_bits: u32 = @bitCast(obs_legacy);
                            const got_bits: u32 = @bitCast(got[off]);
                            try std.testing.expectEqual(want_bits, got_bits);
                            if (want_bits != legacy_bits) zero_exact_hits += 1;
                        }
                    }
                };
            }
        }
    }
    try std.testing.expect(nan_exact_hits > 0);
    try std.testing.expect(zero_exact_hits > 0);
    try case.finish();
}

test "gpu: #667 qs_elem_tail unary_bool, logical_bool, isfinite_f32, cmp_f32, bin_bf16_bcast_v8 exact" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6673_0003 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });

    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1. qs_unary_bool (mlx_logical_not) & qs_logical_bool (mlx_logical_and, mlx_logical_or with broadcast)
    {
        const a_h = [_]bool{ false, true };
        const b_h = [_]bool{ false, true };
        const aa = try mlxLiteral(&case, "bool_a", bool, .bool_, &.{ 2, 1 }, &a_h, .default_inner_unit);
        const ba = try mlxLiteral(&case, "bool_b", bool, .bool_, &.{ 1, 2 }, &b_h, .default_inner_unit);
        var not_a = m.mlx_array_new();
        var and_ab = m.mlx_array_new();
        var or_ab = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(not_a);
            _ = m.mlx_array_free(and_ab);
            _ = m.mlx_array_free(or_ab);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_logical_not(&not_a, aa, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_logical_and(&and_ab, aa, ba, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_logical_or(&or_ab, aa, ba, s));
        try std.testing.expectEqualSlices(bool, &.{ true, false }, try elemTailRead(bool, not_a, 2));
        try std.testing.expectEqualSlices(bool, &.{ false, false, false, true }, try elemTailRead(bool, and_ab, 4));
        try std.testing.expectEqualSlices(bool, &.{ false, true, true, true }, try elemTailRead(bool, or_ab, 4));
    }

    // 2. f32 isfinite (finite, ±0.0, subnormal, ±inf, ±NaN)
    {
        const x_h = [_]f32{ 0.0, -0.0, 1.5, -1e-40, std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32), -std.math.nan(f32) };
        const xa = try mlxLiteral(&case, "isfin_f32", f32, .float32, &.{@intCast(x_h.len)}, &x_h, .default_inner_unit);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_isfinite(&out, xa, s));
        try std.testing.expectEqualSlices(bool, &.{ true, true, true, true, false, false, false, false }, try elemTailRead(bool, out, x_h.len));
    }

    // 3. qs_cmp_f32 (equal, less, greater with 2D broadcast, ties, -0.0 == +0.0, ±inf, NaN)
    {
        const a_h = [_]f32{ -0.0, 1.5, std.math.inf(f32), std.math.nan(f32) };
        const b_h = [_]f32{ 0.0, 1.5, -std.math.inf(f32), std.math.nan(f32) };
        const aa = try mlxLiteral(&case, "cmp_a", f32, .float32, &.{ 4, 1 }, &a_h, .default_inner_unit);
        const ba = try mlxLiteral(&case, "cmp_b", f32, .float32, &.{ 1, 4 }, &b_h, .default_inner_unit);
        var eq_o = m.mlx_array_new();
        var lt_o = m.mlx_array_new();
        var gt_o = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(eq_o);
            _ = m.mlx_array_free(lt_o);
            _ = m.mlx_array_free(gt_o);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_equal(&eq_o, aa, ba, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_less(&lt_o, aa, ba, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_greater(&gt_o, aa, ba, s));
        const got_eq = try elemTailRead(bool, eq_o, 16);
        const got_lt = try elemTailRead(bool, lt_o, 16);
        const got_gt = try elemTailRead(bool, gt_o, 16);
        for (0..4) |r| for (0..4) |c| {
            const idx = r * 4 + c;
            try std.testing.expectEqual(a_h[r] == b_h[c], got_eq[idx]);
            try std.testing.expectEqual(a_h[r] < b_h[c], got_lt[idx]);
            try std.testing.expectEqual(a_h[r] > b_h[c], got_gt[idx]);
        };
    }

    // 4. qs_bin_bf16_bcast_v8 ([3, 16] x [1, 16] and [3, 16] x [3, 1]: cols=16 multiple of 8, broadcast bypasses contig fast path)
    {
        const R: usize = 3;
        const C: usize = 16;
        var a_h: [R * C]u16 = undefined;
        var brow_h: [C]u16 = undefined;
        var bcol_h: [R]u16 = undefined;
        for (&a_h, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 5 + 1) % 13)) - 6)) * 0.5);
        for (&brow_h, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 3 + 2) % 9)) - 4)) * 0.5 + 1.0);
        bcol_h = .{ qs.f32ToBf16(1.5), qs.f32ToBf16(-2.0), qs.f32ToBf16(0.5) };
        // Plant NaN on lane 0 (checked with isNan per #922) and exact f32->bf16 RNE rounding ties
        // on lanes 1..2: 1.0 + 2^-8 -> even 1.0 (0x3F80), 1.0078125 + 2^-8 -> even 1.015625 (0x3F82).
        a_h[0] = 0x7FC0;
        a_h[1] = 0x3F80; // 1.0
        a_h[2] = 0x3F81; // 1.0 + 2^-7
        brow_h[1] = 0x3B80; // 2^-8 (halfway ULP tie at exponent 0)
        brow_h[2] = 0x3B80; // 2^-8 (halfway ULP tie at exponent 0 -> rounds up to 0x3F82)

        const aa = try mlxLiteral(&case, "v8_a", u16, .bfloat16, &.{ R, C }, &a_h, .packed_no_contract);
        const bra = try mlxLiteral(&case, "v8_brow", u16, .bfloat16, &.{ 1, C }, &brow_h, .packed_no_contract);
        const bca = try mlxLiteral(&case, "v8_bcol", u16, .bfloat16, &.{ R, 1 }, &bcol_h, .packed_no_contract);

        // add ([3,16] + [1,16], b_stride_last=1) and multiply ([3,16] * [3,1], b_stride_last=0)
        // plus subtract, maximum, minimum on [3,16] x [1,16].
        var o_add = m.mlx_array_new();
        var o_sub = m.mlx_array_new();
        var o_mul = m.mlx_array_new();
        var o_max = m.mlx_array_new();
        var o_min = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(o_add);
            _ = m.mlx_array_free(o_sub);
            _ = m.mlx_array_free(o_mul);
            _ = m.mlx_array_free(o_max);
            _ = m.mlx_array_free(o_min);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&o_add, aa, bra, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_subtract(&o_sub, aa, bra, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&o_mul, aa, bca, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_maximum(&o_max, aa, bra, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_minimum(&o_min, aa, bra, s));

        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(o_add));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(o_sub));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(o_mul));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(o_max));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(o_min));
        const p_add = (m.mlx_array_data_bfloat16(o_add) orelse return error.TestUnexpectedResult)[0 .. R * C];
        const p_sub = (m.mlx_array_data_bfloat16(o_sub) orelse return error.TestUnexpectedResult)[0 .. R * C];
        const p_mul = (m.mlx_array_data_bfloat16(o_mul) orelse return error.TestUnexpectedResult)[0 .. R * C];
        const p_max = (m.mlx_array_data_bfloat16(o_max) orelse return error.TestUnexpectedResult)[0 .. R * C];
        const p_min = (m.mlx_array_data_bfloat16(o_min) orelse return error.TestUnexpectedResult)[0 .. R * C];

        for (0..R) |r| for (0..C) |c| {
            const idx = r * C + c;
            const av = qs.bf16ToF32(a_h[idx]);
            const brv = qs.bf16ToF32(brow_h[c]);
            const bcv = qs.bf16ToF32(bcol_h[r]);
            if (std.math.isNan(av)) {
                try std.testing.expect(std.math.isNan(qs.bf16ToF32(p_add[idx])));
                try std.testing.expect(std.math.isNan(qs.bf16ToF32(p_sub[idx])));
                try std.testing.expect(std.math.isNan(qs.bf16ToF32(p_mul[idx])));
                try std.testing.expect(std.math.isNan(qs.bf16ToF32(p_max[idx])));
                try std.testing.expect(std.math.isNan(qs.bf16ToF32(p_min[idx])));
            } else {
                try std.testing.expectEqual(qs.f32ToBf16(av + brv), p_add[idx]);
                try std.testing.expectEqual(qs.f32ToBf16(av - brv), p_sub[idx]);
                try std.testing.expectEqual(qs.f32ToBf16(av * bcv), p_mul[idx]);
                try std.testing.expectEqual(qs.f32ToBf16(@max(av, brv)), p_max[idx]);
                try std.testing.expectEqual(qs.f32ToBf16(@min(av, brv)), p_min[idx]);
            }
        };
    }
    try case.finish();
}

// ============================================================================
// #667 Slice 3b (#653): copy-into-slice / tile coverage (u8, u16, u64,
// strided non-16B-aligned and 16B-aligned contiguous inner dims)
// ============================================================================

fn elemSlice3bExpectShape(arr: quickmlx.mlx.mlx_array, expected: []const c_int) !void {
    const m = quickmlx.mlx;
    try std.testing.expectEqual(expected.len, m.mlx_array_ndim(arr));
    for (expected, 0..) |dim, d| {
        try std.testing.expectEqual(dim, m.mlx_array_dim(arr, @intCast(d)));
    }
}

test "gpu: #667 qs_elem_slice3b copy_into_slice (u8, u64) strided 3-way concat exact" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6673_0004 });
    defer case.deinit();

    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // Concatenate 3 3D arrays along middle axis=1: [2,2,5] + [2,3,5] (non-contig slice+transpose)
    // + [2,4,5] -> [2,9,5]. Non-contiguous input forces qs_copy_into_slice_u8 (bypassing
    // ext.ops.concatAxis); 8-byte dtype always dispatches qs_copy_into_slice_u64.
    const Helper = struct {
        fn run(case_ptr: *test_operands.Case, comptime T: type, dt: qs.DType, seed: u64, stream: m.mlx_stream) !void {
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

            const a0 = try mlxLiteral(case_ptr, "a0", T, dt, &.{ 2, 2, 5 }, &a0_h, .default_inner_unit);
            const a1_base = try mlxLiteral(case_ptr, "a1_base", T, dt, &.{ 2, 7, 5 }, &a1_back, .default_inner_unit);
            const a2 = try mlxLiteral(case_ptr, "a2", T, dt, &.{ 2, 4, 5 }, &a2_h, .default_inner_unit);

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

    try Helper.run(&case, u8, .uint8, 0x05, s);
    try Helper.run(&case, u64, .uint64, 0x7000_0001, s);
    try case.finish();
}

test "gpu: #667 qs_elem_slice3b tile (general u8/u16/u64 + vec16) padded/strided exact" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6673_0005 });
    defer case.deinit();

    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1-3. u8/u16/u64 general tile: non-16B-aligned inner widths (5B, 10B, 24B) + transposed
    //      strided inputs exercise general strided coordinate strides.
    const GenHelper = struct {
        fn run(case_ptr: *test_operands.Case, comptime T: type, dt: qs.DType, comptime C: usize, seed: u64, stream: m.mlx_stream) !void {
            // Backing [2, C+2, 5] -> slice [0..2, 1..C+1, 1..4] -> [2, C, 3] -> transpose [0, 2, 1] -> [2, 3, C]
            const B1 = C + 2;
            var back: [2 * B1 * 5]T = undefined;
            for (&back, 0..) |*v, i| {
                const raw = seed +% @as(u64, @intCast(i * 17 + 5));
                v.* = if (T == u64) (raw << 32) | (raw ^ 0xA5A5_1234) else @truncate(raw);
            }
            const base = try mlxLiteral(case_ptr, "tile_base", T, dt, &.{ 2, @intCast(B1), 5 }, &back, .default_inner_unit);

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

    try GenHelper.run(&case, u8, .uint8, 5, 0x10, s); // inner = 5B
    try GenHelper.run(&case, u16, .uint16, 5, 0x2200, s); // inner = 10B
    try GenHelper.run(&case, u64, .uint64, 3, 0x8000_0001, s); // inner = 24B

    // 4. 16B-aligned tile: contiguous inner dim (16 uint16 = 32B) with padded 16B-aligned
    //    outer stride ([2, 5, 16] sliced to [2, 3, 16] -> outer stride 160B, 16B-aligned non-zero offset).
    //    Exercises both rep[last]==1 (out_inner_v4 == in_inner_v4) and rep[last]==3 (col % in_inner_v4).
    {
        var back: [2 * 5 * 16]u16 = undefined;
        for (&back, 0..) |*v, i| v.* = @intCast(0x3000 + i * 29 + 7);
        const base = try mlxLiteral(&case, "tile_v16_base", u16, .uint16, &.{ 2, 5, 16 }, &back, .packed_no_contract);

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
    try case.finish();
}

test "gpu: ops.elemwiseBf16 v8 tail and scalar parity (#856 PD5)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_0251 });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    // `N_v8 = 37` (`37 % 8 == 5`) hits both the v8 main loop and the `< 8` tail loop
    // (`qs_ops_layout.qk.hpp:91-101`, P251); `N_sc = 5` hits the scalar kernel (`metal_scalar`).
    const d = try case.dims(.{ .N_v8 = 37, .N_sc = 5 });
    inline for (.{
        .{ .tag = "v8", .N = d.N_v8, .route = ops_host.ops.ElemwiseBf16Route.metal_v8 },
        .{ .tag = "sc", .N = d.N_sc, .route = ops_host.ops.ElemwiseBf16Route.metal_scalar },
    }) |sh| {
        const n_u: usize = @intCast(sh.N);
        const a = try case.input("a_" ++ sh.tag, .bfloat16, &.{sh.N}, .{ .layout = LS.fromContract(ops_host.ops.elemwise_bf16_contract, .a, sh.route) });
        const b = try case.input("b_" ++ sh.tag, .bfloat16, &.{sh.N}, .{ .layout = LS.fromContract(ops_host.ops.elemwise_bf16_contract, .b, sh.route) });
        const o_add = try case.output("add_" ++ sh.tag, .bfloat16, &.{sh.N}, .{ .layout = LS.fromContract(ops_host.ops.elemwise_bf16_contract, .out, sh.route) });
        const o_mul = try case.output("mul_" ++ sh.tag, .bfloat16, &.{sh.N}, .{ .layout = LS.fromContract(ops_host.ops.elemwise_bf16_contract, .out, sh.route) });
        const o_silu = try case.output("silu_" ++ sh.tag, .bfloat16, &.{sh.N}, .{ .layout = LS.fromContract(ops_host.ops.elemwise_bf16_contract, .out, sh.route) });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try ops_host.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc, a.tensor, b.tensor, o_add.tensor, .add);
        try ops_host.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc, a.tensor, b.tensor, o_mul.tensor, .mul);
        try ops_host.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc, a.tensor, b.tensor, o_silu.tensor, .silu_mul);
        enc.end();
        _ = try cb.commitAndWait();

        const as = try a.logical(u16);
        const bs = try b.logical(u16);
        const want_add = try std.testing.allocator.alloc(u16, n_u);
        defer std.testing.allocator.free(want_add);
        const want_mul = try std.testing.allocator.alloc(u16, n_u);
        defer std.testing.allocator.free(want_mul);
        const want_silu = try std.testing.allocator.alloc(u16, n_u);
        defer std.testing.allocator.free(want_silu);
        for (0..n_u) |i| {
            const fa = qs.bf16ToF32(as[i]);
            const fb = qs.bf16ToF32(bs[i]);
            want_add[i] = qs.f32ToBf16(fa + fb);
            want_mul[i] = qs.f32ToBf16(fa * fb);
        }
        try @import("qs_test_support").llm_ref.elemwise(u16, as, bs, want_silu, .silu_mul);
        try o_add.expectEqual(u16, want_add);
        try o_mul.expectEqual(u16, want_mul);
        try o_silu.expectUlp(u16, want_silu, 1);
    }
    try case.finish();
}

fn sinCosF32UlpDist(a: f32, b: f32) u32 {
    const ab: u32 = @bitCast(a);
    const bb: u32 = @bitCast(b);
    const sign: u32 = 0x8000_0000;
    const ao: u32 = if ((ab & sign) != 0) ~ab else (ab | sign);
    const bo: u32 = if ((bb & sign) != 0) ~bb else (bb | sign);
    return if (ao >= bo) ao - bo else bo - ao;
}

test "gpu: #556 mlx_sin and mlx_cos accurate for large float and integer arguments" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0556_0001 });
    defer case.deinit();

    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1. float32: small, medium, large (~1e9, 1e20, FLT_MAX), and non-finite inputs.
    //    Plain metal::sin / metal::cos return 0.0 for |x| >= ~1e9 on Apple Silicon;
    //    metal::precise::sin / metal::precise::cos match MSL <= 4 ULP across all finite floats.
    const f32_vals = [_]f32{
        0.0,
        1.0,
        -1.5,
        1.0e5,
        -1.0e6,
        1.0e9,
        -1.0e9,
        1.0e20,
        std.math.floatMax(f32),
        -std.math.floatMax(f32),
        std.math.inf(f32),
        -std.math.inf(f32),
        std.math.nan(f32),
    };
    const f32_arr = try mlxLiteral(&case, "sin_f32", f32, .float32, &.{@intCast(f32_vals.len)}, &f32_vals, .default_inner_unit);

    {
        var out_sin = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_sin);
        var out_cos = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_cos);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sin(&out_sin, f32_arr, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_cos(&out_cos, f32_arr, s));
        const got_sin = try elemSlice1EvalAndRead(f32, out_sin, f32_vals.len);
        const got_cos = try elemSlice1EvalAndRead(f32, out_cos, f32_vals.len);
        for (f32_vals, 0..) |x, i| {
            if (!std.math.isFinite(x)) {
                try std.testing.expect(std.math.isNan(got_sin[i]));
                try std.testing.expect(std.math.isNan(got_cos[i]));
            } else {
                const ref_sin: f32 = @floatCast(@sin(@as(f64, x)));
                const ref_cos: f32 = @floatCast(@cos(@as(f64, x)));
                try std.testing.expect(sinCosF32UlpDist(got_sin[i], ref_sin) <= 4);
                try std.testing.expect(sinCosF32UlpDist(got_cos[i], ref_cos) <= 4);
            }
        }
    }

    // 2. int32 & uint32: full-range integer arguments promote to float32 (original #556 repro).
    const i32_vals = [_]i32{ 0, 1, -7, 1_000_000_000, -1_234_567_890, std.math.maxInt(i32), std.math.minInt(i32) };
    const i32_arr = try mlxLiteral(&case, "sin_i32", i32, .int32, &.{@intCast(i32_vals.len)}, &i32_vals, .default_inner_unit);
    {
        var out_sin = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_sin);
        var out_cos = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_cos);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sin(&out_sin, i32_arr, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_cos(&out_cos, i32_arr, s));
        const got_sin = try elemSlice1EvalAndRead(f32, out_sin, i32_vals.len);
        const got_cos = try elemSlice1EvalAndRead(f32, out_cos, i32_vals.len);
        for (i32_vals, 0..) |iv, i| {
            const xf: f32 = @floatFromInt(iv);
            const ref_sin: f32 = @floatCast(@sin(@as(f64, xf)));
            const ref_cos: f32 = @floatCast(@cos(@as(f64, xf)));
            try std.testing.expect(sinCosF32UlpDist(got_sin[i], ref_sin) <= 4);
            try std.testing.expect(sinCosF32UlpDist(got_cos[i], ref_cos) <= 4);
        }
    }

    const u32_vals = [_]u32{ 0, 100, 1_000_000_000, 3_000_000_000, std.math.maxInt(u32) };
    const u32_arr = try mlxLiteral(&case, "sin_u32", u32, .uint32, &.{@intCast(u32_vals.len)}, &u32_vals, .default_inner_unit);
    {
        var out_sin = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_sin);
        var out_cos = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_cos);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sin(&out_sin, u32_arr, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_cos(&out_cos, u32_arr, s));
        const got_sin = try elemSlice1EvalAndRead(f32, out_sin, u32_vals.len);
        const got_cos = try elemSlice1EvalAndRead(f32, out_cos, u32_vals.len);
        for (u32_vals, 0..) |uv, i| {
            const xf: f32 = @floatFromInt(uv);
            const ref_sin: f32 = @floatCast(@sin(@as(f64, xf)));
            const ref_cos: f32 = @floatCast(@cos(@as(f64, xf)));
            try std.testing.expect(sinCosF32UlpDist(got_sin[i], ref_sin) <= 4);
            try std.testing.expect(sinCosF32UlpDist(got_cos[i], ref_cos) <= 4);
        }
    }

    const i64_vals = [_]i64{ 0, 1, -7, 1_000_000_000, -1_234_567_890, std.math.maxInt(i32) };
    const i64_arr = try mlxLiteral(&case, "sin_i64", i64, .int64, &.{@intCast(i64_vals.len)}, &i64_vals, .default_inner_unit);
    {
        var out_sin = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_sin);
        var out_cos = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_cos);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sin(&out_sin, i64_arr, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_cos(&out_cos, i64_arr, s));
        const got_sin = try elemSlice1EvalAndRead(f32, out_sin, i64_vals.len);
        const got_cos = try elemSlice1EvalAndRead(f32, out_cos, i64_vals.len);
        for (i64_vals, 0..) |iv, i| {
            const xf: f32 = @floatFromInt(iv);
            const ref_sin: f32 = @floatCast(@sin(@as(f64, xf)));
            const ref_cos: f32 = @floatCast(@cos(@as(f64, xf)));
            try std.testing.expect(sinCosF32UlpDist(got_sin[i], ref_sin) <= 4);
            try std.testing.expect(sinCosF32UlpDist(got_cos[i], ref_cos) <= 4);
        }
    }

    // 3. bfloat16 & float16: large representable arguments through qs_unary_bf16 / qs_unary_f16.
    const bf_in_f32 = [_]f32{ 1.0, 1.0e9, -1.0e9, 1.0e20 };
    var bf_bits: [bf_in_f32.len]u16 = undefined;
    for (bf_in_f32, 0..) |v, i| bf_bits[i] = qs.f32ToBf16(v);
    const bf_arr = try mlxLiteral(&case, "sin_bf16", u16, .bfloat16, &.{@intCast(bf_bits.len)}, &bf_bits, .default_inner_unit);
    {
        var out_sin = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_sin);
        var out_cos = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_cos);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sin(&out_sin, bf_arr, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_cos(&out_cos, bf_arr, s));
        const got_sin = try elemSlice1EvalAndRead(u16, out_sin, bf_bits.len);
        const got_cos = try elemSlice1EvalAndRead(u16, out_cos, bf_bits.len);
        for (bf_bits, 0..) |bits, i| {
            const x = qs.bf16ToF32(bits);
            const ref_sin: f32 = qs.bf16ToF32(qs.f32ToBf16(@floatCast(@sin(@as(f64, x)))));
            const ref_cos: f32 = qs.bf16ToF32(qs.f32ToBf16(@floatCast(@cos(@as(f64, x)))));
            // Allow 1 bf16 ULP (<= 0.02f for |y|<=1) so f32 rounding boundaries never flake across GPUs;
            // exact bits vs stock MLX 0.33.0 are verified by unary.fedges.{sin,cos}.bfloat16 in parity-cases.tsv.
            try std.testing.expect(@abs(qs.bf16ToF32(got_sin[i]) - ref_sin) <= 0.02);
            try std.testing.expect(@abs(qs.bf16ToF32(got_cos[i]) - ref_cos) <= 0.02);
        }
    }

    const f16_vals = [_]f16{ @floatCast(1.0), @floatCast(10000.0), @floatCast(65504.0), @floatCast(-65504.0) };
    const f16_arr = try mlxLiteral(&case, "sin_f16", f16, .float16, &.{@intCast(f16_vals.len)}, &f16_vals, .default_inner_unit);
    {
        var out_sin = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_sin);
        var out_cos = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_cos);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sin(&out_sin, f16_arr, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_cos(&out_cos, f16_arr, s));
        const got_sin = try elemSlice1EvalAndRead(f16, out_sin, f16_vals.len);
        const got_cos = try elemSlice1EvalAndRead(f16, out_cos, f16_vals.len);
        for (f16_vals, 0..) |hv, i| {
            const x: f32 = @floatCast(hv);
            const ref_sin: f32 = @floatCast(@as(f16, @floatCast(@as(f32, @floatCast(@sin(@as(f64, x)))))));
            const ref_cos: f32 = @floatCast(@as(f16, @floatCast(@as(f32, @floatCast(@cos(@as(f64, x)))))));
            try std.testing.expect(@abs(@as(f32, @floatCast(got_sin[i])) - ref_sin) <= 0.005);
            try std.testing.expect(@abs(@as(f32, @floatCast(got_cos[i])) - ref_cos) <= 0.005);
        }
    }
    try case.finish();
}

test "gpu: #1328 bf16 zero-fptrunc ops.zig kernels (fill, elemwise, elemwise_bcast, gate_mul) edge bits" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const fp32_mode = try common.probeFp32SubnormalMode(&ctx, qs.op_contract.mintTestTicket());
    const flushBf16IfFtz = struct {
        fn call(bits: u16, mode: common.Fp32SubnormalMode) u16 {
            return if (mode == .ftz and (bits & 0x7f80) == 0) (bits & 0x8000) else bits;
        }
    }.call;
    const LS = test_operands.LayoutSpec;

    const edge16 = [_]u16{
        0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x3f00, 0xbf00, 0x3fc0,
        0xbfc0, 0x42c8, 0xc2c8, 0x7f80, 0xff80, 0x7fc0, 0xffc0, 0x7fc5,
    };

    // 1. qs_fill_bf16 (len=5) and qs_fill_bf16_vec8 (len=16) on payload NaN, -qNaN, -0, +0, subnormal, ordinary.
    const fill_cases = [_]struct { val: f32, want: u16 }{
        .{ .val = @bitCast(@as(u32, 0x3fc0_0000)), .want = 0x3fc0 }, // +1.5
        .{ .val = @bitCast(@as(u32, 0x8000_0000)), .want = 0x8000 }, // -0.0
        .{ .val = @bitCast(@as(u32, 0x0000_0000)), .want = 0x0000 }, // +0.0
        .{ .val = @bitCast(@as(u32, 0x0001_0000)), .want = 0x0001 }, // +min subnormal (preserved identically by scalar & vec8)
        .{ .val = @bitCast(@as(u32, 0x0080_0000)), .want = 0x0080 }, // +min normal (2^-126)
        .{ .val = @bitCast(@as(u32, 0x7fc5_0000)), .want = 0x7fc0 }, // payload NaN -> canonical qNaN
        .{ .val = @bitCast(@as(u32, 0xffc0_0000)), .want = 0x7fc0 }, // -qNaN -> canonical qNaN
    };
    inline for (.{ .{ 5, .scalar }, .{ 16, .vec8 } }) |cfg| {
        const n: i32 = cfg[0];
        const route = cfg[1];
        for (fill_cases, 0..) |fc, ci| {
            var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1328_0001 + ci });
            defer case.deinit();
            const d = try case.dims(.{ .N = n });
            const out = try case.output("out", .bfloat16, &.{d.N}, .{
                .layout = LS.fromContract(ops_host.ops.fill_bf16_contract, .out, route),
            });
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try ops_host.ops.fillBf16(ctx.dev, &ctx.pipelines, &enc, out.tensor, fc.val);
            enc.end();
            _ = try cb.commitAndWait();
            const want = try std.testing.allocator.alloc(u16, @intCast(n));
            defer std.testing.allocator.free(want);
            @memset(want, fc.want);
            try out.expectEqual(u16, want);
            try case.finish();
        }
    }

    // 2. qs_elemwise_bf16 (n=7, routes to metal_scalar), qs_elemwise_bf16_v8 (n=13 tail + n=16),
    //    qs_elemwise_gate_mul_bf16 (n=7), qs_elemwise_gate_mul_bf16_v8 (n=13 tail + n=16): exact
    //    native arithmetic on edge values + bit-exact gate_mul vs main's qs_elemwise_bcast_f32 op 2.
    inline for (.{ .{ 7, .metal_scalar }, .{ 13, .metal_v8 }, .{ 16, .metal_v8 } }) |cfg| {
        const n: usize = cfg[0];
        const route = cfg[1];
        var a_vals: [n]u16 = undefined;
        var b_vals: [n]u16 = undefined;
        var a_f32: [n]f32 = undefined;
        var b_f32: [n]f32 = undefined;
        for (0..n) |i| {
            a_vals[i] = edge16[i % edge16.len];
            b_vals[i] = edge16[(i + 5) % edge16.len];
        }
        // Include a negative value where Stock MLX silu differs from qs_silu_precise_f32.
        a_vals[5] = 0xb301;
        b_vals[5] = 0x3fc0;
        for (0..n) |i| {
            a_f32[i] = qs.bf16ToF32(flushBf16IfFtz(a_vals[i], fp32_mode));
            b_f32[i] = qs.bf16ToF32(flushBf16IfFtz(b_vals[i], fp32_mode));
        }
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1328_0100 + n });
        defer case.deinit();
        const d = try case.dims(.{ .N = @as(i32, @intCast(n)) });
        const ta = try case.input("a", .bfloat16, &.{d.N}, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_bf16_contract, .a, route),
            .set = .{ .literal_u16 = &a_vals },
        });
        const tb = try case.input("b", .bfloat16, &.{d.N}, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_bf16_contract, .b, route),
            .set = .{ .literal_u16 = &b_vals },
        });
        const out_add = try case.output("out_add", .bfloat16, &.{d.N}, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_bf16_contract, .out, route),
        });
        const out_mul = try case.output("out_mul", .bfloat16, &.{d.N}, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_bf16_contract, .out, route),
        });
        const out_silu = try case.output("out_silu", .bfloat16, &.{d.N}, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_bf16_contract, .out, route),
        });
        const tmp_sig = try case.output("tmp_sig", .bfloat16, &.{d.N}, .{
            .layout = LS.fromContract(ops_host.ops.sigmoid_contract, .dst, .metal_mlx_bf16),
        });
        const tmp_silu = try case.output("tmp_silu", .bfloat16, &.{d.N}, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_bf16_contract, .out, route),
        });
        const out_silu_ref = try case.output("out_silu_ref", .bfloat16, &.{d.N}, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_bf16_contract, .out, route),
        });
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try ops_host.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc, ta.tensor, tb.tensor, out_add.tensor, .add);
        try ops_host.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc, ta.tensor, tb.tensor, out_mul.tensor, .mul);
        try ops_host.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc, ta.tensor, tb.tensor, out_silu.tensor, .silu_mul);
        try ops_host.ops.sigmoid(ctx.dev, &ctx.pipelines, &enc, ta.tensor, tmp_sig.tensor, .mlx);
        try ops_host.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc, ta.tensor, tmp_sig.tensor, tmp_silu.tensor, .mul);
        try ops_host.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc, tmp_silu.tensor, tb.tensor, out_silu_ref.tensor, .mul);
        enc.end();
        _ = try cb.commitAndWait();

        const got_add = try out_add.logical(u16);
        const got_mul = try out_mul.logical(u16);
        const got_silu = try out_silu.logical(u16);
        const ref_silu = try out_silu_ref.logical(u16);
        var want_add: [n]u16 = undefined;
        var want_mul: [n]u16 = undefined;
        var want_silu: [n]u16 = undefined;
        for (0..n) |i| {
            const af = a_f32[i];
            const bf = b_f32[i];
            const add_r = af + bf;
            if (std.math.isNan(add_r)) {
                try std.testing.expect((got_add[i] & 0x7fff) > 0x7f80);
                want_add[i] = got_add[i];
            } else {
                want_add[i] = flushBf16IfFtz(qs.f32ToBf16(add_r), fp32_mode);
            }
            const mul_r = af * bf;
            if (std.math.isNan(mul_r)) {
                try std.testing.expect((got_mul[i] & 0x7fff) > 0x7f80);
                want_mul[i] = got_mul[i];
            } else {
                want_mul[i] = flushBf16IfFtz(qs.f32ToBf16(mul_r), fp32_mode);
            }
            if ((ref_silu[i] & 0x7fff) > 0x7f80) {
                try std.testing.expect((got_silu[i] & 0x7fff) > 0x7f80);
                want_silu[i] = got_silu[i];
            } else {
                want_silu[i] = ref_silu[i];
            }
        }
        try out_add.expectEqual(u16, &want_add);
        try out_mul.expectEqual(u16, &want_mul);
        try out_silu.expectEqual(u16, &want_silu);
        try tmp_sig.checkPads();
        tmp_sig.checked = true;
        try tmp_silu.checkPads();
        tmp_silu.checked = true;
        try out_silu_ref.checkPads();
        out_silu_ref.checked = true;
        try case.finish();
    }

    // 3. qs_elemwise_bcast_bf16 & qs_elemwise_bcast_gate_mul_bf16: [4, 16] with [4, 1] and [1, 16].
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1328_0200 });
        defer case.deinit();
        const d = try case.dimsAllow(.{ .R = @as(i32, 4), .C = @as(i32, 16), .U = @as(i32, 1) }, .{ .one = &.{.U} });
        const a_vals = [_]u16{ 0x3f00, 0xb301, 0x8000, 0x7fc5 }; // +0.5, -3.0035e-8, -0.0, payload NaN
        var a_f32: [4]f32 = undefined;
        var b_f32: [16]f32 = undefined;
        for (0..4) |r| a_f32[r] = qs.bf16ToF32(flushBf16IfFtz(a_vals[r], fp32_mode));
        for (0..16) |c| b_f32[c] = qs.bf16ToF32(flushBf16IfFtz(edge16[c], fp32_mode));
        const ta = try case.input("ba", .bfloat16, &.{ d.R, d.U }, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .a, .bcast_bf16),
            .set = .{ .literal_u16 = &a_vals },
        });
        const ta_rc = try case.input("ba_rc", .bfloat16, &.{ d.R, d.U }, .{
            .layout = LS.fromContract(ops_host.ops.sigmoid_contract, .src, .metal_mlx_bf16),
            .set = .{ .literal_u16 = &a_vals },
        });
        const tb = try case.input("bb", .bfloat16, &.{ d.U, d.C }, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .b, .bcast_bf16),
            .set = .{ .literal_u16 = &edge16 },
        });
        const out_add = try case.output("b_add", .bfloat16, &.{ d.R, d.C }, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .out, .bcast_bf16),
        });
        const out_sub = try case.output("b_sub", .bfloat16, &.{ d.R, d.C }, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .out, .bcast_bf16),
        });
        const out_div = try case.output("b_div", .bfloat16, &.{ d.R, d.C }, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .out, .bcast_bf16),
        });
        const out_silu = try case.output("b_silu", .bfloat16, &.{ d.R, d.C }, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .out, .bcast_bf16),
        });
        const tmp_sig = try case.output("b_sig", .bfloat16, &.{ d.R, d.U }, .{
            .layout = LS.fromContract(ops_host.ops.sigmoid_contract, .dst, .metal_mlx_bf16),
        });
        const tmp_silu = try case.output("b_silu_a", .bfloat16, &.{ d.R, d.U }, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .out, .bcast_bf16),
        });
        const out_silu_ref = try case.output("b_silu_ref", .bfloat16, &.{ d.R, d.C }, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .out, .bcast_bf16),
        });
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try ops_host.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, ta.tensor, tb.tensor, out_add.tensor, .add);
        try ops_host.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, ta.tensor, tb.tensor, out_sub.tensor, .sub);
        try ops_host.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, ta.tensor, tb.tensor, out_div.tensor, .div);
        try ops_host.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, ta.tensor, tb.tensor, out_silu.tensor, .silu_mul);
        try ops_host.ops.sigmoid(ctx.dev, &ctx.pipelines, &enc, ta_rc.tensor, tmp_sig.tensor, .mlx);
        try ops_host.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, ta_rc.tensor, tmp_sig.tensor, tmp_silu.tensor, .mul);
        try ops_host.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, tmp_silu.tensor, tb.tensor, out_silu_ref.tensor, .mul);
        enc.end();
        _ = try cb.commitAndWait();

        const got_add = try out_add.logical(u16);
        const got_sub = try out_sub.logical(u16);
        const got_div = try out_div.logical(u16);
        const got_silu = try out_silu.logical(u16);
        const ref_silu = try out_silu_ref.logical(u16);
        var want_add: [4 * 16]u16 = undefined;
        var want_sub: [4 * 16]u16 = undefined;
        var want_div: [4 * 16]u16 = undefined;
        var want_silu: [4 * 16]u16 = undefined;
        for (0..4) |r| {
            const af = a_f32[r];
            for (0..16) |c| {
                const idx = r * 16 + c;
                const bf = b_f32[c];
                const add_r = af + bf;
                if (std.math.isNan(add_r)) {
                    try std.testing.expect((got_add[idx] & 0x7fff) > 0x7f80);
                    want_add[idx] = got_add[idx];
                } else {
                    want_add[idx] = flushBf16IfFtz(qs.f32ToBf16(add_r), fp32_mode);
                }
                const sub_r = af - bf;
                if (std.math.isNan(sub_r)) {
                    try std.testing.expect((got_sub[idx] & 0x7fff) > 0x7f80);
                    want_sub[idx] = got_sub[idx];
                } else {
                    want_sub[idx] = flushBf16IfFtz(qs.f32ToBf16(sub_r), fp32_mode);
                }
                const div_r = af / bf;
                if (std.math.isNan(div_r)) {
                    try std.testing.expect((got_div[idx] & 0x7fff) > 0x7f80);
                    want_div[idx] = got_div[idx];
                } else {
                    want_div[idx] = flushBf16IfFtz(qs.f32ToBf16(div_r), fp32_mode);
                }
                if ((ref_silu[idx] & 0x7fff) > 0x7f80) {
                    try std.testing.expect((got_silu[idx] & 0x7fff) > 0x7f80);
                    want_silu[idx] = got_silu[idx];
                } else {
                    want_silu[idx] = ref_silu[idx];
                }
            }
        }
        try out_add.expectEqual(u16, &want_add);
        try out_sub.expectEqual(u16, &want_sub);
        try out_div.expectEqual(u16, &want_div);
        try out_silu.expectEqual(u16, &want_silu);
        try tmp_sig.checkPads();
        tmp_sig.checked = true;
        try tmp_silu.checkPads();
        tmp_silu.checked = true;
        try out_silu_ref.checkPads();
        out_silu_ref.checked = true;
        try case.finish();
    }

    // 4. Exhaustive bit-exact gate_mul check across ALL 65,536 bf16 bit patterns of `a`
    //    for both contiguous v8 (`qs_elemwise_gate_mul_bf16_v8`) and broadcast
    //    (`qs_elemwise_bcast_gate_mul_bf16`), verifying bit-for-bit equality with Stock MLX's
    //    per-op bf16 chain `mul(mul(a, sigmoid_mlx(a)), b)` (#922 PR 3a).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1328_0300 });
        defer case.deinit();
        const d = try case.dimsAllow(.{ .ALL = @as(i32, 65536), .U = @as(i32, 1) }, .{ .one = &.{.U} });
        const all_a = try std.testing.allocator.alloc(u16, 65536);
        defer std.testing.allocator.free(all_a);
        const all_b = try std.testing.allocator.alloc(u16, 65536);
        defer std.testing.allocator.free(all_b);
        const b_val_u16: u16 = 0x3fc0; // +1.5
        const b_one_u16: [1]u16 = .{b_val_u16};
        for (0..65536) |idx| {
            all_a[idx] = @intCast(idx);
            all_b[idx] = b_val_u16;
        }
        const ta_bf = try case.input("all_a_bf", .bfloat16, &.{d.ALL}, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_bf16_contract, .a, .metal_v8),
            .set = .{ .literal_u16 = all_a },
        });
        const tb_bf_full = try case.input("all_b_bf", .bfloat16, &.{d.ALL}, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_bf16_contract, .b, .metal_v8),
            .set = .{ .literal_u16 = all_b },
        });
        const tb_bf_one = try case.input("one_b_bf", .bfloat16, &.{d.U}, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .b, .bcast_bf16),
            .set = .{ .literal_u16 = &b_one_u16 },
        });
        const out_v8 = try case.output("out_v8", .bfloat16, &.{d.ALL}, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_bf16_contract, .out, .metal_v8),
        });
        const out_bc = try case.output("out_bc", .bfloat16, &.{d.ALL}, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_broadcast_contract, .out, .bcast_bf16),
        });
        const tmp_sig = try case.output("all_sig", .bfloat16, &.{d.ALL}, .{
            .layout = LS.fromContract(ops_host.ops.sigmoid_contract, .dst, .metal_mlx_bf16),
        });
        const tmp_silu = try case.output("all_silu", .bfloat16, &.{d.ALL}, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_bf16_contract, .out, .metal_v8),
        });
        const out_ref = try case.output("out_ref", .bfloat16, &.{d.ALL}, .{
            .layout = LS.fromContract(ops_host.ops.elemwise_bf16_contract, .out, .metal_v8),
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try ops_host.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc, ta_bf.tensor, tb_bf_full.tensor, out_v8.tensor, .silu_mul);
        try ops_host.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, ta_bf.tensor, tb_bf_one.tensor, out_bc.tensor, .silu_mul);
        try ops_host.ops.sigmoid(ctx.dev, &ctx.pipelines, &enc, ta_bf.tensor, tmp_sig.tensor, .mlx);
        try ops_host.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc, ta_bf.tensor, tmp_sig.tensor, tmp_silu.tensor, .mul);
        try ops_host.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc, tmp_silu.tensor, tb_bf_full.tensor, out_ref.tensor, .mul);
        enc.end();
        _ = try cb.commitAndWait();

        const got_v8 = try out_v8.logical(u16);
        const got_bc = try out_bc.logical(u16);
        const ref_bf = try out_ref.logical(u16);
        const want = try std.testing.allocator.alloc(u16, 65536);
        defer std.testing.allocator.free(want);
        for (0..65536) |idx| {
            if ((ref_bf[idx] & 0x7fff) > 0x7f80) {
                try std.testing.expect((got_v8[idx] & 0x7fff) > 0x7f80);
                try std.testing.expect((got_bc[idx] & 0x7fff) > 0x7f80);
                want[idx] = got_v8[idx];
            } else {
                want[idx] = ref_bf[idx];
            }
        }
        try out_v8.expectEqual(u16, want);
        try out_bc.expectEqual(u16, want);
        try tmp_sig.checkPads();
        tmp_sig.checked = true;
        try tmp_silu.checkPads();
        tmp_silu.checked = true;
        try out_ref.checkPads();
        out_ref.checked = true;
        try case.finish();
    }
}

/// Arrays of more than 2^32 bytes for the tests of #1666.
const Large = struct {
    const m = quickmlx.mlx;
    /// Bytes that repeat after 251: a part that is written to or read from a wrong place does not match.
    const PERIOD = 251;

    s: m.mlx_stream,
    made: [16]m.mlx_array = undefined,
    n: usize = 0,

    fn init(gib: u64) !Large {
        const dev = m.mlx_device_new_type(.gpu, 0);
        defer _ = m.mlx_device_free(dev);
        var info = m.mlx_device_info_new();
        defer _ = m.mlx_device_info_free(info);
        var memory: usize = 0;
        try std.testing.expectEqual(0, m.mlx_device_info_get(&info, dev));
        try std.testing.expectEqual(0, m.mlx_device_info_get_size(&memory, info, "memory_size"));
        // Twice the need, because the machine does other work too.
        if (memory < 2 * gib << 30) {
            std.debug.print("skipped: needs {d} GiB, this machine has {d} GiB in all\n", .{ gib, memory >> 30 });
            return error.SkipZigTest;
        }
        return .{ .s = m.mlx_default_gpu_stream_new() };
    }
    fn deinit(self: *Large) void {
        for (self.made[0..self.n]) |a| _ = m.mlx_array_free(a);
        _ = m.mlx_stream_free(self.s);
    }
    fn keep(self: *Large, a: m.mlx_array) m.mlx_array {
        self.made[self.n] = a;
        self.n += 1;
        return a;
    }
    fn pattern(self: *Large, shape: []const c_int) !m.mlx_array {
        var n: usize = 1;
        for (shape) |d| n *= @intCast(d);
        const host = try std.heap.page_allocator.alloc(u8, n);
        defer std.heap.page_allocator.free(host);
        var unit: [PERIOD * 4096]u8 = undefined;
        for (&unit, 0..) |*b, i| b.* = @intCast(i % PERIOD);
        var at: usize = 0;
        while (at < n) : (at += unit.len) {
            const k = @min(unit.len, n - at);
            @memcpy(host[at..][0..k], unit[0..k]);
        }
        return self.keep(test_operands.mlxElements(u8, host, shape, .uint8));
    }
    /// The bytes of a row-contiguous array.
    fn bytes(a: m.mlx_array) ![]const u8 {
        try std.testing.expectEqual(0, m.mlx_array_eval(a));
        return (m.mlx_array_data_uint8(a) orelse return error.NoData)[0..m.mlx_array_nbytes(a)];
    }
    fn expectPattern(got: []const u8) !void {
        var unit: [PERIOD * 4096]u8 = undefined;
        for (&unit, 0..) |*b, i| b.* = @intCast(i % PERIOD);
        var at: usize = 0;
        while (at < got.len) : (at += unit.len) {
            const k = @min(unit.len, got.len - at);
            if (std.mem.eql(u8, unit[0..k], got[at..][0..k])) continue;
            for (unit[0..k], got[at..][0..k], at..) |want, v, i| if (want != v) {
                std.debug.print("element {d} of {d}: {d}, right is {d}\n", .{ i, got.len, v, want });
                return error.WrongElement;
            };
        }
    }
};

test "gpu: #1666 128 shards are joined into more than 2^32 elements" {
    const m = quickmlx.mlx;
    var l = try Large.init(5);
    defer l.deinit();
    const shard = try l.pattern(&.{ 262_400, 128 });
    const shards: [128]m.mlx_array = @splat(shard);
    const vec = m.mlx_vector_array_new_data(&shards, shards.len);
    defer _ = m.mlx_vector_array_free(vec);
    var joined: m.mlx_array = .{};
    try std.testing.expectEqual(0, m.mlx_concatenate_axis(&joined, vec, 0, l.s));
    _ = l.keep(joined);
    const got = try Large.bytes(joined);
    try std.testing.expectEqual(128 * 262_400 * 128, got.len);
    const size = got.len / shards.len;
    for (0..shards.len) |i| {
        errdefer std.debug.print("in shard {d}\n", .{i});
        try Large.expectPattern(got[i * size ..][0..size]);
    }
}

test "gpu: #1666 a table of more than 2^32 elements is sliced, updated, filled and transposed" {
    const m = quickmlx.mlx;
    var l = try Large.init(18);
    defer l.deinit();
    const rows = 33_600_000;
    const last = [_]c_int{ rows - 1, 0 };
    const table = try l.pattern(&.{ rows, 128 });
    const want_last = (try Large.bytes(table))[(rows - 1) * 128 ..];

    var row: m.mlx_array = .{};
    const start = l.keep(test_operands.mlxElements(i32, &.{rows - 1}, &.{1}, .int32));
    try std.testing.expectEqual(0, m.mlx_slice_dynamic(&row, table, start, &[_]c_int{0}, 1, &[_]c_int{ 1, 128 }, 2, l.s));
    _ = l.keep(row);
    try std.testing.expectEqualSlices(u8, want_last, try Large.bytes(row));

    // The table has another handle, so the update copies it first.
    const sevens: [128]u8 = @splat(7);
    const update = l.keep(test_operands.mlxElements(u8, &sevens, &.{ 1, 128 }, .uint8));
    {
        var updated: m.mlx_array = .{};
        defer _ = m.mlx_array_free(updated);
        try std.testing.expectEqual(0, m.mlx_slice_update(&updated, table, update, &last, 2, &[_]c_int{ rows, 128 }, 2, &[_]c_int{ 1, 1 }, 2, l.s));
        const got = try Large.bytes(updated);
        try Large.expectPattern(got[0 .. (rows - 1) * 128]);
        try std.testing.expectEqualSlices(u8, &sevens, got[(rows - 1) * 128 ..]);
    }
    {
        var zeros: m.mlx_array = .{};
        defer _ = m.mlx_array_free(zeros);
        try std.testing.expectEqual(0, m.mlx_zeros(&zeros, &[_]c_int{ rows, 128 }, 2, .uint8, l.s));
        var updated: m.mlx_array = .{};
        defer _ = m.mlx_array_free(updated);
        try std.testing.expectEqual(0, m.mlx_slice_update(&updated, zeros, update, &last, 2, &[_]c_int{ rows, 128 }, 2, &[_]c_int{ 1, 1 }, 2, l.s));
        const got = try Large.bytes(updated);
        try std.testing.expect(std.mem.allEqual(u8, got[0 .. (rows - 1) * 128], 0));
        try std.testing.expectEqualSlices(u8, &sevens, got[(rows - 1) * 128 ..]);
    }
    {
        // Copying the transposed table reads with strides; transposed back it is the table again.
        var turned: m.mlx_array = .{};
        defer _ = m.mlx_array_free(turned);
        try std.testing.expectEqual(0, m.mlx_transpose(&turned, table, l.s));
        var dense: m.mlx_array = .{};
        defer _ = m.mlx_array_free(dense);
        try std.testing.expectEqual(0, m.mlx_contiguous(&dense, turned, false, l.s));
        const got = try Large.bytes(dense);
        for ([_]usize{ 0, 1, 127 }) |c| for ([_]usize{ 0, 1, rows / 2, rows - 2, rows - 1 }) |r| {
            try std.testing.expectEqual((r * 128 + c) % Large.PERIOD, got[c * rows + r]);
        };
    }
}

test "gpu: #1666 copy and fill are right around 2^32 elements" {
    const m = quickmlx.mlx;
    // The last size of the 32-bit kernels, the first one of the 64-bit kernels, 2^32 - 1, 2^32 and 2^32 + 1.
    for ([_][2]c_int{ .{ 8, 536870911 }, .{ 3, 1431655763 }, .{ 65537, 65535 }, .{ 65536, 65536 }, .{ 641, 6700417 } }, [_]usize{ 0, 1, 7, 8, 9 }) |shape, above| {
        errdefer std.debug.print("shape {any}\n", .{shape});
        var l = try Large.init(14);
        defer l.deinit();
        const x = try l.pattern(&shape);
        try std.testing.expectEqual((1 << 32) - 8 + above, m.mlx_array_size(x));
        var cast: m.mlx_array = .{};
        try std.testing.expectEqual(0, m.mlx_astype(&cast, x, .int8, l.s));
        _ = l.keep(cast);
        try Large.expectPattern(try Large.bytes(cast));
        var full: m.mlx_array = .{};
        try std.testing.expectEqual(0, m.mlx_full(&full, &shape, 2, l.keep(test_operands.mlxElements(u8, &.{9}, &.{}, .uint8)), .uint8, l.s));
        _ = l.keep(full);
        try std.testing.expect(std.mem.allEqual(u8, try Large.bytes(full), 9));
    }
}

/// Writes 1 through 4 rows of `cols` index entries. Only the last entry of a row points to column 255.
/// Null when the scatter is refused.
fn scatterLastColumn(l: *Large, cols: c_int) !?[4]i32 {
    const m = quickmlx.mlx;
    const host = try std.heap.page_allocator.alloc(u8, @intCast(cols));
    defer std.heap.page_allocator.free(host);
    for (host, 0..) |*v, i| v.* = @intCast(i % 251);
    host[host.len - 1] = 255;
    const index = [_]m.mlx_array{
        l.keep(test_operands.mlxElements(u8, &.{ 0, 1, 2, 3 }, &.{ 4, 1 }, .uint8)),
        l.keep(test_operands.mlxElements(u8, host, &.{ 1, cols }, .uint8)),
    };
    const vec = m.mlx_vector_array_new_data(&index, index.len);
    defer _ = m.mlx_vector_array_free(vec);
    var zeros: m.mlx_array = .{};
    try std.testing.expectEqual(0, m.mlx_zeros(&zeros, &[_]c_int{ 4, 256 }, 2, .int32, l.s));
    _ = l.keep(zeros);
    var ones: m.mlx_array = .{};
    const one = l.keep(test_operands.mlxElements(i32, &.{1}, &.{}, .int32));
    try std.testing.expectEqual(0, m.mlx_broadcast_to(&ones, one, &[_]c_int{ 4, cols, 1, 1 }, 4, l.s));
    _ = l.keep(ones);

    var res: m.mlx_array = .{};
    defer _ = m.mlx_array_free(res);
    if (m.mlx_scatter(&res, zeros, vec, ones, &[_]c_int{ 0, 1 }, 2, l.s) != 0) return null;
    try std.testing.expectEqual(0, m.mlx_array_eval(res));
    const got = m.mlx_array_data_int32(res) orelse return error.NoData;
    return .{ got[255], got[256 + 255], got[2 * 256 + 255], got[3 * 256 + 255] };
}

test "gpu: #1666 a scatter with more than 2^32 index entries is refused, not half done" {
    const m = quickmlx.mlx;
    var l = try Large.init(4);
    defer l.deinit();
    // The last entry is number 2^32 - 1, the last one the kernel can count.
    try std.testing.expectEqual([4]i32{ 1, 1, 1, 1 }, (try scatterLastColumn(&l, 1 << 30)) orelse return error.Refused);
    var buf: [1024]u8 = undefined;
    if (try scatterLastColumn(&l, (1 << 30) + 16)) |got| {
        std.debug.print("the last column of each row: {any}\n", .{got});
        return error.NotRefused;
    }
    const text = m.takeError(&buf) orelse return error.NoMessage;
    errdefer std.debug.print("{s}\n", .{text});
    try std.testing.expect(std.mem.indexOf(u8, text, "4294967360 elements") != null);
}

/// Transforms `rows` rows of 1024 that hold a 1 and then zeros, so every result is 1.
/// The first wrong element, or null when all are right.
fn hadamardFirstWrong(s: quickmlx.mlx.mlx_stream, rows: c_int) !?usize {
    const m = quickmlx.mlx;
    const n: usize = @as(usize, @intCast(rows)) * 1024;
    var x: m.mlx_array = .{};
    {
        const host = try std.heap.page_allocator.alloc(f16, n);
        defer std.heap.page_allocator.free(host);
        @memset(host, 0);
        var i: usize = 0;
        while (i < n) : (i += 1024) host[i] = 1;
        x = test_operands.mlxElements(f16, host, &.{ rows, 1024 }, .float16);
    }
    defer _ = m.mlx_array_free(x);
    var y: m.mlx_array = .{};
    defer _ = m.mlx_array_free(y);
    if (m.mlx_hadamard_transform(&y, x, .{ .value = 1, .has_value = true }, s) != 0) return error.Refused;
    try std.testing.expectEqual(0, m.mlx_array_eval(y));
    const got = (m.mlx_array_data_uint16(y) orelse return error.NoData)[0..n];
    return std.mem.indexOfNone(u16, got, &.{@as(u16, @bitCast(@as(f16, 1)))});
}

test "gpu: #1666 a hadamard transform of more than 2^31 elements is refused, not half done" {
    const m = quickmlx.mlx;
    var l = try Large.init(13);
    defer l.deinit();
    try std.testing.expectEqual(null, try hadamardFirstWrong(l.s, 1 << 21));
    var buf: [1024]u8 = undefined;
    if (hadamardFirstWrong(l.s, (1 << 21) + 8)) |wrong| {
        std.debug.print("first wrong element: {any}\n", .{wrong});
        return error.NotRefused;
    } else |err| try std.testing.expectEqual(error.Refused, err);
    const text = m.takeError(&buf) orelse return error.NoMessage;
    errdefer std.debug.print("{s}\n", .{text});
    try std.testing.expect(std.mem.indexOf(u8, text, "2147491840 elements") != null);
}

test "gpu: #1681 a four-step fft of more than 2^31 elements is refused before it allocates" {
    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const Case = struct { fft: enum { c2c, r2c, c2r }, shape: [2]c_int, n: c_int, elements: []const u8 };
    for ([_]Case{
        .{ .fft = .c2c, .shape = .{ 2064, 1 << 20 }, .n = 1 << 20, .elements = "2164260864 elements" },
        .{ .fft = .r2c, .shape = .{ 2064, 1 << 20 }, .n = 1 << 20, .elements = "2164260864 elements" },
        .{ .fft = .c2r, .shape = .{ 2064, (1 << 19) + 1 }, .n = 1 << 20, .elements = "2164260864 elements" },
        // 5000 is not a power of two, so each row is padded to 16384.
        .{ .fft = .c2c, .shape = .{ 131088, 5000 }, .n = 5000, .elements = "2147745792 elements" },
    }) |c| {
        errdefer std.debug.print("{t} {any}, n {d}\n", .{ c.fft, c.shape, c.n });
        var made: [3]m.mlx_array = @splat(.{});
        defer for (made) |a| {
            _ = m.mlx_array_free(a);
        };
        // One element in memory, so only the transform itself could need much.
        try std.testing.expectEqual(0, m.mlx_zeros(&made[0], &[_]c_int{ 1, 1 }, 2, if (c.fft == .r2c) .float32 else .complex64, s));
        try std.testing.expectEqual(0, m.mlx_broadcast_to(&made[1], made[0], &c.shape, 2, s));
        const n = [_]c_int{c.n};
        const axis = [_]c_int{1};
        const rc = switch (c.fft) {
            .c2c => m.mlx_fft_fftn(&made[2], made[1], &n, 1, &axis, 1, .backward, s),
            .r2c => m.mlx_fft_rfftn(&made[2], made[1], &n, 1, &axis, 1, .backward, s),
            .c2r => m.mlx_fft_irfftn(&made[2], made[1], &n, 1, &axis, 1, .backward, s),
        };
        try std.testing.expect(rc != 0);
        var buf: [1024]u8 = undefined;
        const text = m.takeError(&buf) orelse return error.NoMessage;
        errdefer std.debug.print("{s}\n", .{text});
        try std.testing.expect(std.mem.indexOf(u8, text, c.elements) != null);
        try std.testing.expect(std.mem.indexOf(u8, text, "2147483648") != null);
    }
}

/// A quantized weight of `n` rows x 4096. Element 0 of row i is 1, 2 or 3, and the others are 0.
const QmmWeight = struct {
    mode: [:0]const u8,
    bits: c_int,
    group_size: c_int,
    codes: [3]u32,

    const all = [_]QmmWeight{
        .{ .mode = "affine", .bits = 8, .group_size = 64, .codes = .{ 1, 2, 3 } },
        .{ .mode = "affine", .bits = 4, .group_size = 64, .codes = .{ 1, 2, 3 } },
        .{ .mode = "mxfp8", .bits = 8, .group_size = 32, .codes = .{ 0x38, 0x40, 0x44 } },
        .{ .mode = "mxfp4", .bits = 4, .group_size = 32, .codes = .{ 2, 4, 5 } },
    };
    /// The rows that take 2^31 bytes.
    fn limitRows(q: QmmWeight) usize {
        return (1 << 31) / (4096 * @as(usize, @intCast(q.bits)) / 8);
    }
    fn make(q: QmmWeight, n: usize) !quickmlx.mlx.mlx_array {
        const words: usize = 4096 / 32 * @as(usize, @intCast(q.bits));
        const host = try std.heap.page_allocator.alloc(u32, n * words);
        defer std.heap.page_allocator.free(host);
        @memset(host, 0);
        for (0..n) |i| host[i * words] = q.codes[i % 3];
        return test_operands.mlxElements(u32, host, &.{ @intCast(n), @intCast(words) }, .uint32);
    }
};

/// `x @ w.T` for a `QmmWeight`, with every row of x one-hot at 0. Looks at the first and the last 128 columns
/// of each row. The first wrong column, or null when they are right.
fn qmmFirstWrong(s: quickmlx.mlx.mlx_stream, q: QmmWeight, w: quickmlx.mlx.mlx_array, n: usize, m_rows: c_int, dt: quickmlx.mlx.mlx_dtype) !?usize {
    const m = quickmlx.mlx;
    const K = 4096;
    const affine = std.mem.eql(u8, q.mode, "affine");
    var made: [6]m.mlx_array = @splat(.{});
    defer for (made) |a| {
        _ = m.mlx_array_free(a);
    };
    const host = try std.testing.allocator.alloc(f32, @as(usize, @intCast(m_rows)) * K);
    defer std.testing.allocator.free(host);
    for (host, 0..) |*v, i| v.* = @floatFromInt(@intFromBool(i % K == 0));
    made[0] = test_operands.mlxElements(f32, host, &.{ m_rows, K }, .float32);
    const groups = [_]c_int{ @intCast(n), @divExact(K, q.group_size) };
    try std.testing.expectEqual(0, m.mlx_astype(&made[1], made[0], dt, s));
    if (affine) {
        try std.testing.expectEqual(0, m.mlx_ones(&made[2], &groups, 2, dt, s));
        try std.testing.expectEqual(0, m.mlx_zeros(&made[3], &groups, 2, dt, s));
    } else {
        // The scale is a power of two with a bias of 127.
        const one = test_operands.mlxElements(u8, &.{127}, &.{}, .uint8);
        defer _ = m.mlx_array_free(one);
        try std.testing.expectEqual(0, m.mlx_full(&made[2], &groups, 2, one, .uint8, s));
    }
    if (m.mlx_quantized_matmul(&made[4], made[1], w, made[2], made[3], true, .some(q.group_size), .some(q.bits), q.mode, s) != 0) return error.Refused;
    try std.testing.expectEqual(0, m.mlx_astype(&made[5], made[4], .float32, s));
    try std.testing.expectEqual(0, m.mlx_array_eval(made[5]));
    const got = m.mlx_array_data_float32(made[5]) orelse return error.NoData;
    for (0..@intCast(m_rows)) |row| for (0..256) |c| {
        const i = if (c < 128) c else n - 256 + c;
        if (got[row * n + i] != @as(f32, @floatFromInt(1 + i % 3))) return i;
    };
    return null;
}

test "gpu: #1666 a transposed quantized weight of more than 2^31 bytes gives the right result or is refused" {
    const m = quickmlx.mlx;
    var l = try Large.init(5);
    defer l.deinit();
    var buf: [1024]u8 = undefined;
    var want_buf: [128]u8 = undefined;
    for (QmmWeight.all, 0..) |q, k| {
        // Exactly 2^31 bytes, and 64 rows more.
        for ([_]usize{ q.limitRows(), q.limitRows() + 64 }) |n| {
            const w = try q.make(n);
            defer _ = m.mlx_array_free(w);
            for ([_]m.mlx_dtype{ .bfloat16, .float16, .float32 }) |dt| for ([_]c_int{ 1, 4, 12, 64, 300 }) |rows| {
                // The first weight in all three types, the others in one.
                if (k > 0 and dt != .bfloat16) continue;
                errdefer std.debug.print("{s} {d} bits, {t}, {d} rows of x, {d} rows of w\n", .{ q.mode, q.bits, dt, rows, n });
                const over = n > q.limitRows();
                if (qmmFirstWrong(l.s, q, w, n, rows, dt)) |wrong| {
                    try std.testing.expectEqual(null, wrong);
                    // Only qmv_nax and qmv_mma have 64-bit offsets, and they take 3 to 16 rows.
                    try std.testing.expect(!over or rows == 4 or rows == 12);
                } else |err| {
                    try std.testing.expectEqual(error.Refused, err);
                    // qmv_nax or qmv_mma takes the 12 rows of a 16-bit type.
                    try std.testing.expect(over and (rows != 12 or dt == .float32));
                    const text = m.takeError(&buf) orelse return error.NoMessage;
                    const bytes = n * 4096 * @as(usize, @intCast(q.bits)) / 8;
                    const want = try std.fmt.bufPrint(&want_buf, "the weight matrix has {d} bytes, but the kernel can index only 2147483648", .{bytes});
                    if (std.mem.indexOf(u8, text, want) == null) {
                        std.debug.print("{s}\n", .{text});
                        return error.WrongMessage;
                    }
                }
            };
        }
    }
}

test "gpu: #1666 a refusal names the size and the limit" {
    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const one = test_operands.mlxElements(f32, &.{1}, &.{}, .float32);
    defer _ = m.mlx_array_free(one);
    var wide: m.mlx_array = .{};
    defer _ = m.mlx_array_free(wide);
    try std.testing.expectEqual(0, m.mlx_broadcast_to(&wide, one, &[_]c_int{ 65536, 65536 }, 2, s));
    var buf: [1024]u8 = undefined;
    var res: m.mlx_array = .{};
    defer _ = m.mlx_array_free(res);
    // The unary kernels are `unread`. The array itself has one element in memory.
    try std.testing.expect(m.mlx_exp(&res, wide, s) != 0);
    const text = m.takeError(&buf) orelse return error.NoMessage;
    errdefer std.debug.print("{s}\n", .{text});
    try std.testing.expect(std.mem.indexOf(u8, text, "4294967296 elements") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "4294967295") != null);
}

test "gpu: #1681 a shape or an fft length that does not fit is refused" {
    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    var made: [8]m.mlx_array = @splat(.{});
    defer for (made) |a| {
        _ = m.mlx_array_free(a);
    };
    const wide = [_]c_int{ 65536, 32768 };
    // One element in memory each, 2^31 in the shape.
    made[0] = test_operands.mlxElements(f32, &.{1}, &.{1}, .float32);
    try std.testing.expectEqual(0, m.mlx_broadcast_to(&made[1], made[0], &wide, 2, s));
    try std.testing.expectEqual(0, m.mlx_astype(&made[2], made[0], .bool_, s));
    try std.testing.expectEqual(0, m.mlx_broadcast_to(&made[3], made[2], &wide, 2, s));
    made[4] = test_operands.mlxElements(u32, &.{0}, &.{1}, .uint32);
    try std.testing.expectEqual(0, m.mlx_astype(&made[5], made[0], .complex64, s));
    const length = [_]c_int{(1 << 29) + 1};
    try std.testing.expectEqual(0, m.mlx_broadcast_to(&made[6], made[5], &length, 1, s));

    const none: [*]const c_int = &.{};
    for ([_][]const u8{
        "[flatten] Shape dimension 2147483648 is outside",
        "[flatten] Shape dimension 2147483648 is outside",
        "[masked_scatter] Shape dimension 2147483648 is outside",
        "[tensordot] Shape dimension 2147483648 is outside",
        "UnsupportedOperation",
    }, 0..) |want, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        const res = &made[7];
        const rc = switch (i) {
            0 => m.mlx_flatten(res, made[1], 0, -1, s),
            1 => m.mlx_take(res, made[1], made[4], s),
            2 => m.mlx_masked_scatter(res, made[1], made[3], made[0], s),
            3 => m.mlx_tensordot(res, made[1], made[0], none, 0, none, 0, s),
            4 => m.mlx_fft_fftn(res, made[6], &length, 1, &[_]c_int{0}, 1, .backward, s),
            else => unreachable,
        };
        try std.testing.expect(rc != 0);
        var buf: [1024]u8 = undefined;
        const text = m.takeError(&buf) orelse return error.NoMessage;
        errdefer std.debug.print("{s}\n", .{text});
        try std.testing.expect(std.mem.indexOf(u8, text, want) != null);
    }
}

test "gpu: #1445 cross-dtype mlx_full and mlx_pad convert scalars in Stock GPU copy kernel" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1445_0001 });
    defer case.deinit();

    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1. Cross-dtype scalar plan selects Stock's GPU scalar copy kernel (`s_copyfloat32bfloat16`).
    const plan_5 = try m.stock_copy.planCopy(.float32, .bfloat16, &.{5}, &.{}, &.{}, 1, 5, .Scalar, false);
    try std.testing.expectEqualStrings("s_copyfloat32bfloat16", plan_5.fnNameZ());

    // 2. float32 -> bfloat16 mlx_full (scalar 0-d, len=5, len=16) and mlx_pad constant mode must
    //    produce the exact same bit pattern as GPU mlx_astype for qNaN, -0.0, +0.0, and 1.5.
    const f32_bits = [_]u32{ 0x3fc0_0000, 0x8000_0000, 0x0000_0000, 0x7fc0_0000 };
    for (f32_bits, 0..) |bits, idx| {
        const fval: f32 = @bitCast(bits);
        var val_name_buf: [24]u8 = undefined;
        const val_name = std.fmt.bufPrint(&val_name_buf, "f32_edge_{d}", .{idx}) catch unreachable;
        const val_arr = try mlxLiteral(&case, val_name, f32, .float32, &.{}, &.{fval}, .packed_no_contract);

        var ref_bf16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(ref_bf16);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&ref_bf16, val_arr, .bfloat16, s));
        const want = (try elemSlice2EvalAndRead(u16, ref_bf16, 1))[0];

        // 0-d eager scalar fill
        var out0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&out0, null, 0, val_arr, .bfloat16, s));
        try std.testing.expectEqual(want, (try elemSlice2EvalAndRead(u16, out0, 1))[0]);

        // 1-d lazy fills (len=5 and len=16, matching bf16_edge.fill.{scalar,vec8}.qnan)
        // plus `mlx_copy` of an unmaterialized cross-dtype lazy fill (`copyBoxContiguous` fast path).
        for ([_]c_int{ 5, 16 }) |n| {
            const sh = [_]c_int{n};
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&out, &sh, 1, val_arr, .bfloat16, s));
            var copied = m.mlx_array_new();
            defer _ = m.mlx_array_free(copied);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&copied, out, s));
            const cgot = try elemSlice2EvalAndRead(u16, copied, @intCast(n));
            for (cgot) |v| try std.testing.expectEqual(want, v);
            const got = try elemSlice2EvalAndRead(u16, out, @intCast(n));
            for (got) |v| try std.testing.expectEqual(want, v);
        }

        // Constant-mode mlx_pad with cross-dtype float32 scalar into bfloat16 tensor
        var base_name_buf: [24]u8 = undefined;
        const base_name = std.fmt.bufPrint(&base_name_buf, "bf16_base_{d}", .{idx}) catch unreachable;
        const base_in = [_]u16{ 0x3f80, 0x4000 };
        const base_arr = try mlxLiteral(&case, base_name, u16, .bfloat16, &.{2}, &base_in, .packed_no_contract);
        var padded = m.mlx_array_new();
        defer _ = m.mlx_array_free(padded);
        const axes = [_]c_int{0};
        const lo = [_]c_int{1};
        const hi = [_]c_int{2};
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad(&padded, base_arr, &axes, 1, &lo, 1, &hi, 1, val_arr, "constant", s));
        const pgot = try elemSlice2EvalAndRead(u16, padded, 5);
        try std.testing.expectEqual(want, pgot[0]);
        try std.testing.expectEqual(base_in[0], pgot[1]);
        try std.testing.expectEqual(base_in[1], pgot[2]);
        try std.testing.expectEqual(want, pgot[3]);
        try std.testing.expectEqual(want, pgot[4]);
    }
    try case.finish();
}

test "gpu: #1369 part2 #9 slice_update_add broadcasts size-1 axes as stride 0 (nd2)" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1369_2009 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .u0 = 1, .u1 = 1, .u2 = 1 }, .{
        .one = &.{ .u0, .u1, .u2 },
        .equal = &.{ .{ .u0, .u1 }, .{ .u0, .u2 }, .{ .u1, .u2 } },
    });

    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // #9: slice_update_add on src [2,1,3,8], update [1,1,1,4], stop {2,1,3,4}.
    // MLX zeroes update strides on size-1 axes -> collapses to nd2 [6,4] (not nd3 [2,3,4]).
    var src_h: [2 * 1 * 3 * 8]f32 = undefined;
    for (&src_h, 0..) |*v, i| v.* = @floatFromInt(i);
    const upd_h = [_]f32{ 10, 20, 30, 40 };
    const src_arr = try mlxLiteral(&case, "s9_src", f32, .float32, &.{ 2, 1, 3, 8 }, &src_h, .default_inner_unit);
    const upd_arr = try mlxLiteral(&case, "s9_upd", f32, .float32, &.{ 1, 1, 1, 4 }, &upd_h, .default_inner_unit);
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_add(
        &out,
        src_arr,
        upd_arr,
        &[_]c_int{ 0, 0, 0, 0 },
        4,
        &[_]c_int{ 2, 1, 3, 4 },
        4,
        &[_]c_int{ 1, 1, 1, 1 },
        4,
        s,
    ));
    try std.testing.expectEqual(@as(u8, 2), m.lastSliceUpdateOpPlanNdimForTest());
    const got = try elemSlice2EvalAndRead(f32, out, src_h.len);
    for (0..2) |n| for (0..3) |r| for (0..8) |c| {
        const idx = (n * 3 + r) * 8 + c;
        const want: f32 = if (c < 4) src_h[idx] + upd_h[c] else src_h[idx];
        try std.testing.expectEqual(want, got[idx]);
    };
    try case.finish();
}

test "gpu: #1369 part2 #10a conv_transpose3d stride-2 writes 8 phases directly" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1369_2010 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .u0 = 1 }, .{ .one = &.{.u0} });

    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    var in_h: [1 * 2 * 2 * 2 * 4]f32 = undefined;
    for (&in_h, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.5;
    var wt_h: [4 * 2 * 2 * 2 * 4]f32 = undefined;
    for (&wt_h, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 3) % 5)) - 2)) * 0.25;
    const in_arr = try mlxLiteral(&case, "c10a_in", f32, .float32, &.{ 1, 2, 2, 2, 4 }, &in_h, .default_inner_unit);
    const wt_arr = try mlxLiteral(&case, "c10a_wt", f32, .float32, &.{ 4, 2, 2, 2, 4 }, &wt_h, .default_inner_unit);
    const before_concat = m.concatRowsDispatchCountForTest();
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_conv_transpose3d(&out, in_arr, wt_arr, 2, 2, 2, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, s));
    try std.testing.expectEqual(before_concat, m.concatRowsDispatchCountForTest());
    const got = try elemSlice2EvalAndRead(f32, out, 1 * 4 * 4 * 4 * 4);
    for (0..2) |id| for (0..2) |ih| for (0..2) |iw| {
        for (0..2) |kd| for (0..2) |kh| for (0..2) |kw| {
            const od = id * 2 + kd;
            const oh = ih * 2 + kh;
            const ow = iw * 2 + kw;
            for (0..4) |oc| {
                var acc: f32 = 0.0;
                for (0..4) |ic| {
                    const xv = in_h[(((id * 2 + ih) * 2 + iw) * 4) + ic];
                    const wv = wt_h[((((oc * 2 + kd) * 2 + kh) * 2 + kw) * 4) + ic];
                    acc += xv * wv;
                }
                const oidx = (((od * 4 + oh) * 4 + ow) * 4) + oc;
                try std.testing.expectEqual(acc, got[oidx]);
            }
        };
    };
    try case.finish();
}

test "gpu: #1369 part2 #10b conv3d pad_and_slice pads directly from strided input/weight" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1369_2011 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .u0 = 1 }, .{ .one = &.{.u0} });

    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    var in_h: [1 * 3 * 3 * 3 * 4]f32 = undefined;
    for (&in_h, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)) * 0.25;
    var wt_h: [4 * 2 * 2 * 2 * 4]f32 = undefined;
    for (&wt_h, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 5) % 7)) - 3)) * 0.25;
    const in_arr = try mlxLiteral(&case, "c10b_in", f32, .float32, &.{ 1, 3, 3, 3, 4 }, &in_h, .default_inner_unit);
    const wt_arr = try mlxLiteral(&case, "c10b_wt", f32, .float32, &.{ 4, 2, 2, 2, 4 }, &wt_h, .default_inner_unit);
    const perm = [_]c_int{ 0, 2, 1, 3, 4 };
    var in_tr = m.mlx_array_new();
    defer _ = m.mlx_array_free(in_tr);
    var wt_tr = m.mlx_array_new();
    defer _ = m.mlx_array_free(wt_tr);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&in_tr, in_arr, &perm, 5, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&wt_tr, wt_arr, &perm, 5, s));
    const before_copy = m.copyContigDispatchCountForTest();
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_conv3d(&out, in_tr, wt_tr, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, s));
    try std.testing.expectEqual(before_copy, m.copyContigDispatchCountForTest());
    var out_c = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_c);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&out_c, out, false, s));
    const got = try elemSlice2EvalAndRead(f32, out_c, 1 * 2 * 2 * 2 * 4);
    for (0..2) |od| for (0..2) |oh| for (0..2) |ow| for (0..4) |oc| {
        var acc: f32 = 0.0;
        for (0..2) |kd| for (0..2) |kh| for (0..2) |kw| for (0..4) |ic| {
            const xv = in_h[((((oh + kh) * 3 + (od + kd)) * 3 + (ow + kw)) * 4) + ic];
            const wv = wt_h[((((oc * 2 + kh) * 2 + kd) * 2 + kw) * 4) + ic];
            acc += xv * wv;
        };
        try std.testing.expectEqual(acc, got[(((od * 2 + oh) * 2 + ow) * 4) + oc]);
    };
    try case.finish();
}

test "gpu: #1369 part2 #14 isfinite/pad-edge/tile/sdpa-d48 dispatch 0 quickgroup-elem PSOs" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1369_2014 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .u0 = 1 }, .{ .one = &.{.u0} });

    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // #14a: mlx_isfinite (f32)
    {
        const elem_before = m.elemPsoDispatchCountForTest();
        const x_h = [_]f32{ 0.0, -0.0, 1.5, -42.0, std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32), 1e-38 };
        const x_arr = try mlxLiteral(&case, "f14_in", f32, .float32, &.{8}, &x_h, .default_inner_unit);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_isfinite(&out, x_arr, s));
        const got = try elemTailRead(bool, out, 8);
        try std.testing.expectEqualSlices(bool, &.{ true, true, true, true, false, false, false, true }, got);
        try std.testing.expectEqual(elem_before, m.elemPsoDispatchCountForTest());
    }

    // #14b: mlx_pad edge mode (2D multi-axis)
    {
        const elem_before = m.elemPsoDispatchCountForTest();
        const x_h = [_]f32{ 1, 2, 3, 4, 5, 6 };
        const x_arr = try mlxLiteral(&case, "p14_in", f32, .float32, &.{ 2, 3 }, &x_h, .default_inner_unit);
        const pv_h = [_]f32{0.0};
        const pv = try mlxLiteral(&case, "p14_pv", f32, .float32, &.{}, &pv_h, .default_inner_unit);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad(&out, x_arr, &[_]c_int{ 0, 1 }, 2, &[_]c_int{ 1, 2 }, 2, &[_]c_int{ 1, 1 }, 2, pv, "edge", s));
        const got = try elemSlice2EvalAndRead(f32, out, 4 * 6);
        const want = [_]f32{
            1, 1, 1, 2, 3, 3,
            1, 1, 1, 2, 3, 3,
            4, 4, 4, 5, 6, 6,
            4, 4, 4, 5, 6, 6,
        };
        try std.testing.expectEqualSlices(f32, &want, got);
        try std.testing.expectEqual(elem_before, m.elemPsoDispatchCountForTest());
    }

    // #14c: mlx_tile (16B-aligned inner + general u8)
    {
        const elem_before = m.elemPsoDispatchCountForTest();
        const x16_h = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
        const x16 = try mlxLiteral(&case, "t14_v16", f32, .float32, &.{ 1, 2, 4 }, &x16_h, .default_inner_unit);
        var out16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out16);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_tile(&out16, x16, &[_]c_int{ 1, 1, 3 }, 3, s));
        const got16 = try elemSlice2EvalAndRead(f32, out16, 24);
        const want16 = [_]f32{
            1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4,
            5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7, 8,
        };
        try std.testing.expectEqualSlices(f32, &want16, got16);

        const xu8_h = [_]u8{ 10, 20, 30, 40, 50, 60 };
        const xu8 = try mlxLiteral(&case, "t14_u8", u8, .uint8, &.{ 2, 3 }, &xu8_h, .default_inner_unit);
        var out8 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out8);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_tile(&out8, xu8, &[_]c_int{ 2, 2 }, 2, s));
        const got8 = try elemSlice2EvalAndRead(u8, out8, 24);
        const want8 = [_]u8{
            10, 20, 30, 10, 20, 30,
            40, 50, 60, 40, 50, 60,
            10, 20, 30, 10, 20, 30,
            40, 50, 60, 40, 50, 60,
        };
        try std.testing.expectEqualSlices(u8, &want8, got8);
        try std.testing.expectEqual(elem_before, m.elemPsoDispatchCountForTest());
    }

    // #14e: bf16 SDPA D=48 with sinks + causal mask (must stay on Stock MLX SDPA, zero elem dispatches).
    {
        const elem_before = m.elemPsoDispatchCountForTest();
        var q_h: [1 * 4 * 2 * 48]u16 = undefined;
        var k_h: [1 * 2 * 16 * 48]u16 = undefined;
        var v_h: [1 * 2 * 16 * 48]u16 = undefined;
        for (&q_h, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.25);
        for (&k_h, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 3) % 7)) - 3)) * 0.25);
        for (&v_h, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 5) % 9)) - 4)) * 0.25);
        const sinks_h = [_]u16{ qs.f32ToBf16(0.5), qs.f32ToBf16(-0.5), qs.f32ToBf16(0.25), qs.f32ToBf16(-0.25) };
        const q_arr = try mlxLiteral(&case, "sdpa14_q", u16, .bfloat16, &.{ 1, 4, 2, 48 }, &q_h, .default_inner_unit);
        const k_arr = try mlxLiteral(&case, "sdpa14_k", u16, .bfloat16, &.{ 1, 2, 16, 48 }, &k_h, .default_inner_unit);
        const v_arr = try mlxLiteral(&case, "sdpa14_v", u16, .bfloat16, &.{ 1, 2, 16, 48 }, &v_h, .default_inner_unit);
        const s_arr = try mlxLiteral(&case, "sdpa14_s", u16, .bfloat16, &.{4}, &sinks_h, .default_inner_unit);
        const none = m.mlx_array_new();
        defer _ = m.mlx_array_free(none);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&out, q_arr, k_arr, v_arr, 0.14433757, "causal", none, s_arr, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try std.testing.expectEqual(@as(usize, 1 * 4 * 2 * 48), m.mlx_array_size(out));
        try std.testing.expectEqual(elem_before, m.elemPsoDispatchCountForTest());
    }

    try case.finish();
}

test "gpu: #667 quickgroup-ops qs_copy_strided_2d_vec16 and qs_kv_append_bf16 bit-exact vs CPU ref" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // 1. qs_copy_strided_2d_vec16: 2D strided views with innermost stride == 1 and row_bytes % 16 == 0
    //    (non-packed outer row stride forces `.vec16_2d` without collapsing or taking non-unit-inner fallback).
    const LS = test_operands.LayoutSpec;
    {
        const cases_bf16 = [_]struct { rows: i32, cols: i32, row_stride: i32 }{
            .{ .rows = 5, .cols = 24, .row_stride = 32 }, // 48B = 3 vec16, 64B row stride
            .{ .rows = 3, .cols = 8, .row_stride = 16 }, // exact 16B = 1 vec16 edge
        };
        for (cases_bf16, 0..) |c, ci| {
            var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0667_2100 + ci });
            defer case.deinit();
            const R: usize = @intCast(c.rows);
            const C: usize = @intCast(c.cols);
            const RS: usize = @intCast(c.row_stride);
            const bak_vals = try std.testing.allocator.alloc(u16, R * RS);
            defer std.testing.allocator.free(bak_vals);
            for (bak_vals, 0..) |*v, i| v.* = @truncate(0x3C00 +% i *% 37);
            const want = try std.testing.allocator.alloc(u16, R * C);
            defer std.testing.allocator.free(want);
            for (0..R) |r| @memcpy(want[r * C ..][0..C], bak_vals[r * RS ..][0..C]);

            const bak = try case.input("src_bak", .bfloat16, &.{ c.rows, c.row_stride }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = bak_vals },
            });
            var src_ten = bak.tensor;
            src_ten.ndim = 2;
            src_ten.shape = .{ c.rows, c.cols, 0, 0, 0, 0, 0, 0 };
            src_ten.strides = .{ c.row_stride, 1, 0, 0, 0, 0, 0, 0 };
            const dst = try case.output("dst", .bfloat16, &.{ c.rows, c.cols }, .{
                .layout = LS.fromContract(ops_host.ops.copy_strided_contract, .dst, .vec16_2d),
            });
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try ops_host.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, src_ten, dst.tensor);
            enc.end();
            _ = try cb.commitAndWait();

            try dst.expectEqual(u16, want);
            try case.finish();
        }

        // f32 [7, 12] with row stride 16 (48B row = 3 vec16, 64B row stride)
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0667_2102 });
        defer case.deinit();
        var bak_fvals: [7 * 16]f32 = undefined;
        for (&bak_fvals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 40)) * 0.125;
        var want_fvals: [7 * 12]f32 = undefined;
        for (0..7) |r| @memcpy(want_fvals[r * 12 ..][0..12], bak_fvals[r * 16 ..][0..12]);
        const bak_f = try case.input("src_f_bak", .float32, &.{ 7, 16 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &bak_fvals },
        });
        var src_f_ten = bak_f.tensor;
        src_f_ten.ndim = 2;
        src_f_ten.shape = .{ 7, 12, 0, 0, 0, 0, 0, 0 };
        src_f_ten.strides = .{ 16, 1, 0, 0, 0, 0, 0, 0 };
        const dst_f = try case.output("dst_f", .float32, &.{ 7, 12 }, .{
            .layout = LS.fromContract(ops_host.ops.copy_strided_contract, .dst, .vec16_2d),
        });
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try ops_host.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, src_f_ten, dst_f.tensor);
        enc.end();
        _ = try cb.commitAndWait();
        try dst_f.expectEqual(f32, &want_fvals);
        try case.finish();
    }

    // 2. qs_kv_append_bf16: [B=2, H=3, S_new=5, D=72] into Cap=16 at step=7, plus tail-D edge D=19 (D%8 != 0).
    //    Verifies exact append AND untouched cache prefix/suffix.
    {
        const kv_cases = [_]struct { b: i32, h: i32, s_new: i32, cap: i32, d: i32, step: u32 }{
            .{ .b = 2, .h = 3, .s_new = 5, .cap = 16, .d = 72, .step = 7 },
            .{ .b = 2, .h = 3, .s_new = 3, .cap = 8, .d = 19, .step = 2 },
        };
        for (kv_cases, 0..) |kc, ci| {
            var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0667_2200 + ci });
            defer case.deinit();
            const B: usize = @intCast(kc.b);
            const H: usize = @intCast(kc.h);
            const SN: usize = @intCast(kc.s_new);
            const CAP: usize = @intCast(kc.cap);
            const D: usize = @intCast(kc.d);

            const src_vals = try std.testing.allocator.alloc(u16, B * H * SN * D);
            defer std.testing.allocator.free(src_vals);
            for (src_vals, 0..) |*v, i| v.* = @truncate(0x3F80 +% i *% 13);

            const cache_init = try std.testing.allocator.alloc(u16, B * H * CAP * D);
            defer std.testing.allocator.free(cache_init);
            for (cache_init, 0..) |*v, i| v.* = @truncate(0x4100 +% (i % 97));

            const want = try std.testing.allocator.dupe(u16, cache_init);
            defer std.testing.allocator.free(want);
            for (0..B) |bi| {
                for (0..H) |hi| {
                    for (0..SN) |si| {
                        const src_off = ((bi * H + hi) * SN + si) * D;
                        const dst_off = ((bi * H + hi) * CAP + kc.step + si) * D;
                        @memcpy(want[dst_off .. dst_off + D], src_vals[src_off .. src_off + D]);
                    }
                }
            }

            const src = try case.input("src", .bfloat16, &.{ kc.b, kc.h, kc.s_new, kc.d }, .{
                .layout = LS.fromContract(ops_host.ops.kv_append_bf16_contract, .src, .metal),
                .set = .{ .literal_u16 = src_vals },
            });
            const dst = try case.inout("dst", .bfloat16, &.{ kc.b, kc.h, kc.cap, kc.d }, .{
                .layout = LS.fromContract(ops_host.ops.kv_append_bf16_contract, .dst, .metal),
                .set = .{ .literal_u16 = cache_init },
            });

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try ops_host.ops.kvAppendBf16(ctx.dev, &ctx.pipelines, &enc, src.tensor, dst.tensor, kc.step);
            enc.end();
            _ = try cb.commitAndWait();

            try dst.expectEqual(u16, want);
            try case.finish();
        }
    }
}

test "gpu: #504 ops.gelu & ops.geluApprox 0-ULP parity (all 12 declared kernels, 65536 bf16 + f16 + f32, v & vn, in-place)" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const m = quickmlx.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x504_6e10 });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    const mlxScalar = struct {
        fn make(ca: *test_operands.Case, v: f32, dt: m.mlx_dtype, stream: m.mlx_stream) !m.mlx_array {
            const c_op = try ca.mlxScalar("sc", .float32, .{ .literal_f32 = &.{v} });
            var out = m.mlx_array_new();
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&out, c_op.mlx_arr.?, dt, stream));
            return out;
        }
    }.make;

    const mlxRefGelu = struct {
        fn exact(ca: *test_operands.Case, x: m.mlx_array, dt: m.mlx_dtype, stream: m.mlx_stream) !m.mlx_array {
            const c_s2 = try mlxScalar(ca, 1.4142135623730951, dt, stream);
            defer _ = m.mlx_array_free(c_s2);
            const c_1 = try mlxScalar(ca, 1.0, dt, stream);
            defer _ = m.mlx_array_free(c_1);
            const c_2 = try mlxScalar(ca, 2.0, dt, stream);
            defer _ = m.mlx_array_free(c_2);
            var t1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(t1);
            var t2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(t2);
            var t3 = m.mlx_array_new();
            defer _ = m.mlx_array_free(t3);
            var t4 = m.mlx_array_new();
            defer _ = m.mlx_array_free(t4);
            var out = m.mlx_array_new();
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_divide(&t1, x, c_s2, stream));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_erf(&t2, t1, stream));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&t3, c_1, t2, stream));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&t4, x, t3, stream));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_divide(&out, t4, c_2, stream));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
            return out;
        }
        fn approx(ca: *test_operands.Case, x: m.mlx_array, dt: m.mlx_dtype, stream: m.mlx_stream) !m.mlx_array {
            const c_m10 = try mlxScalar(ca, -10.0, dt, stream);
            defer _ = m.mlx_array_free(c_m10);
            const c_p10 = try mlxScalar(ca, 10.0, dt, stream);
            defer _ = m.mlx_array_free(c_p10);
            const c_3 = try mlxScalar(ca, 3.0, dt, stream);
            defer _ = m.mlx_array_free(c_3);
            const c_k = try mlxScalar(ca, 0.044715, dt, stream);
            defer _ = m.mlx_array_free(c_k);
            const c_s = try mlxScalar(ca, 0.7978845608028654, dt, stream);
            defer _ = m.mlx_array_free(c_s);
            const c_1 = try mlxScalar(ca, 1.0, dt, stream);
            defer _ = m.mlx_array_free(c_1);
            const c_h = try mlxScalar(ca, 0.5, dt, stream);
            defer _ = m.mlx_array_free(c_h);
            var t_lo = m.mlx_array_new();
            defer _ = m.mlx_array_free(t_lo);
            var t = m.mlx_array_new();
            defer _ = m.mlx_array_free(t);
            var t3 = m.mlx_array_new();
            defer _ = m.mlx_array_free(t3);
            var m1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(m1);
            var a1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(a1);
            var m2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(m2);
            var th = m.mlx_array_new();
            defer _ = m.mlx_array_free(th);
            var u = m.mlx_array_new();
            defer _ = m.mlx_array_free(u);
            var hx = m.mlx_array_new();
            defer _ = m.mlx_array_free(hx);
            var p1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(p1);
            var ht = m.mlx_array_new();
            defer _ = m.mlx_array_free(ht);
            var du = m.mlx_array_new();
            defer _ = m.mlx_array_free(du);
            var p2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(p2);
            var out = m.mlx_array_new();
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_maximum(&t_lo, x, c_m10, stream));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_minimum(&t, t_lo, c_p10, stream));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_power(&t3, t, c_3, stream));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&m1, c_k, t3, stream));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&a1, t, m1, stream));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&m2, c_s, a1, stream));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_tanh(&th, m2, stream));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&u, c_1, th, stream));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&hx, c_h, x, stream));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&p1, hx, u, stream));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&ht, c_h, t, stream));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_subtract(&du, u, u, stream));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&p2, ht, du, stream));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&out, p1, p2, stream));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
            return out;
        }
    };

    // Exhaustive all 65,536 BF16 bit patterns (vn) + narrow 256 (v) + in-place.
    {
        const all_bits = try std.testing.allocator.alloc(u16, 65536);
        defer std.testing.allocator.free(all_bits);
        for (0..65536) |i| all_bits[i] = @intCast(i);

        const src_vn = try case.mlxInput("bf16_all", .bfloat16, &.{65536}, .{
            .layout = LS.fromContract(ops_host.ops.gelu_contract, .src, .gelu_bf16),
            .set = .{ .literal_u16 = all_bits },
        });
        const dst_ex_vn = try case.output("bf16_ex_vn", .bfloat16, &.{65536}, .{
            .layout = LS.fromContract(ops_host.ops.gelu_contract, .dst, .gelu_bf16),
        });
        const dst_ap_vn = try case.output("bf16_ap_vn", .bfloat16, &.{65536}, .{
            .layout = LS.fromContract(ops_host.ops.gelu_contract, .dst, .gelu_approx_bf16),
        });
        const src_v = try case.input("bf16_v", .bfloat16, &.{256}, .{
            .layout = LS.fromContract(ops_host.ops.gelu_contract, .src, .gelu_bf16),
            .set = .{ .literal_u16 = all_bits[0..256] },
        });
        const dst_ex_v = try case.output("bf16_ex_v", .bfloat16, &.{256}, .{
            .layout = LS.fromContract(ops_host.ops.gelu_contract, .dst, .gelu_bf16),
        });
        const io_ap_v = try case.inout("bf16_ap_v_io", .bfloat16, &.{256}, .{
            .layout = LS.fromContract(ops_host.ops.gelu_contract, .src, .gelu_approx_bf16),
            .set = .{ .literal_u16 = all_bits[0..256] },
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try ops_host.ops.gelu(ctx.dev, &ctx.pipelines, &enc, src_vn.tensor, dst_ex_vn.tensor);
        try ops_host.ops.geluApprox(ctx.dev, &ctx.pipelines, &enc, src_vn.tensor, dst_ap_vn.tensor);
        try ops_host.ops.gelu(ctx.dev, &ctx.pipelines, &enc, src_v.tensor, dst_ex_v.tensor);
        try ops_host.ops.geluApprox(ctx.dev, &ctx.pipelines, &enc, io_ap_v.tensor, io_ap_v.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        const ref_ex = try mlxRefGelu.exact(&case, src_vn.mlx_arr.?, .bfloat16, s);
        defer _ = m.mlx_array_free(ref_ex);
        const ref_ap = try mlxRefGelu.approx(&case, src_vn.mlx_arr.?, .bfloat16, s);
        defer _ = m.mlx_array_free(ref_ap);
        const want_ex: [*]const u16 = @ptrCast(m.mlx_array_data_bfloat16(ref_ex).?);
        const want_ap: [*]const u16 = @ptrCast(m.mlx_array_data_bfloat16(ref_ap).?);

        // Positive control: exact GELU and tanh GELU differ on non-NaN patterns.
        var diffs: usize = 0;
        for (0..65536) |i| {
            if (want_ex[i] != want_ap[i]) diffs += 1;
        }
        try std.testing.expect(diffs > 0);

        // Exact 0-ULP bit parity across all 65,536 BF16 patterns (NaNs canonicalized equal) + pad verification.
        const got_ex = try dst_ex_vn.logical(u16);
        const got_ap = try dst_ap_vn.logical(u16);
        const want_ex_canon = try std.testing.allocator.alloc(u16, 65536);
        defer std.testing.allocator.free(want_ex_canon);
        const want_ap_canon = try std.testing.allocator.alloc(u16, 65536);
        defer std.testing.allocator.free(want_ap_canon);
        for (0..65536) |i| {
            if ((want_ex[i] & 0x7fff) > 0x7f80) {
                try std.testing.expect((got_ex[i] & 0x7fff) > 0x7f80);
                want_ex_canon[i] = got_ex[i];
            } else {
                want_ex_canon[i] = want_ex[i];
            }
            if ((want_ap[i] & 0x7fff) > 0x7f80) {
                try std.testing.expect((got_ap[i] & 0x7fff) > 0x7f80);
                want_ap_canon[i] = got_ap[i];
            } else {
                want_ap_canon[i] = want_ap[i];
            }
        }
        try dst_ex_vn.expectEqual(u16, want_ex_canon);
        try dst_ap_vn.expectEqual(u16, want_ap_canon);
        try dst_ex_v.expectEqual(u16, got_ex[0..256]);
        try io_ap_v.expectEqual(u16, got_ap[0..256]);
    }

    // Independent Stock MLX 0.33.0 `mx.compile` (`build_kernel`) reference under `.mlx_safe`
    // (matches Stock MLX's compiled GELU 0-ULP on every dtype; eager `.mlx_stock` differs by 1-2 ULP
    // on f16 `gelu` divide-by-const and f32 `gelu_approx` `pow(t, 3)`, see mlx_compat.zig).
    const stock_compiled_gelu_msl = comptime blk: {
        @setEvalBranchQuota(20_000);
        const mk = struct {
            fn exact(comptime suf: []const u8, comptime t: []const u8) []const u8 {
                return "\n[[host_name(\"ref_mlx_gelu_exact_" ++ suf ++ "\")]]\n" ++
                    "[[kernel]] void ref_mlx_gelu_exact_" ++ suf ++ "(" ++
                    "device const " ++ t ++ "* x [[buffer(0)]], " ++
                    "device " ++ t ++ "* out [[buffer(1)]], " ++
                    "constant const uint& size [[buffer(2)]], " ++
                    "uint3 pos [[thread_position_in_grid]]) {\n" ++
                    "  if (pos.x >= size) return;\n" ++
                    "  " ++ t ++ " vx = x[pos.x];\n" ++
                    "  " ++ t ++ " t1 = Divide()(vx, static_cast<" ++ t ++ ">(1.4142135623730951f));\n" ++
                    "  " ++ t ++ " t2 = Erf()(t1);\n" ++
                    "  " ++ t ++ " t3 = Add()(static_cast<" ++ t ++ ">(1.0f), t2);\n" ++
                    "  " ++ t ++ " t4 = Multiply()(vx, t3);\n" ++
                    "  out[pos.x] = Divide()(t4, static_cast<" ++ t ++ ">(2.0f));\n" ++
                    "}\n";
            }
            fn approx(comptime suf: []const u8, comptime t: []const u8) []const u8 {
                return "\n[[host_name(\"ref_mlx_gelu_approx_" ++ suf ++ "\")]]\n" ++
                    "[[kernel]] void ref_mlx_gelu_approx_" ++ suf ++ "(" ++
                    "device const " ++ t ++ "* x [[buffer(0)]], " ++
                    "device " ++ t ++ "* out [[buffer(1)]], " ++
                    "constant const uint& size [[buffer(2)]], " ++
                    "uint3 pos [[thread_position_in_grid]]) {\n" ++
                    "  if (pos.x >= size) return;\n" ++
                    "  " ++ t ++ " vx = x[pos.x];\n" ++
                    "  " ++ t ++ " t_lo = Maximum()(vx, static_cast<" ++ t ++ ">(-10.0f));\n" ++
                    "  " ++ t ++ " t = Minimum()(t_lo, static_cast<" ++ t ++ ">(10.0f));\n" ++
                    "  " ++ t ++ " t3 = Power()(t, static_cast<" ++ t ++ ">(3.0f));\n" ++
                    "  " ++ t ++ " m1 = Multiply()(static_cast<" ++ t ++ ">(0.044715f), t3);\n" ++
                    "  " ++ t ++ " a1 = Add()(t, m1);\n" ++
                    "  " ++ t ++ " m2 = Multiply()(static_cast<" ++ t ++ ">(0.7978845608028654f), a1);\n" ++
                    "  " ++ t ++ " th = Tanh()(m2);\n" ++
                    "  " ++ t ++ " u = Add()(static_cast<" ++ t ++ ">(1.0f), th);\n" ++
                    "  " ++ t ++ " hx = Multiply()(static_cast<" ++ t ++ ">(0.5f), vx);\n" ++
                    "  " ++ t ++ " p1 = Multiply()(hx, u);\n" ++
                    "  " ++ t ++ " ht = Multiply()(static_cast<" ++ t ++ ">(0.5f), t);\n" ++
                    "  " ++ t ++ " du = Subtract()(u, u);\n" ++
                    "  " ++ t ++ " p2 = Multiply()(ht, du);\n" ++
                    "  out[pos.x] = Add()(p1, p2);\n" ++
                    "}\n";
            }
        };
        break :blk catalog.metal_units.COMPILED_JIT_PREAMBLE_MSL ++
            mk.exact("f16", "float16_t") ++ mk.approx("f16", "float16_t") ++
            mk.exact("f32", "float") ++ mk.approx("f32", "float");
    };
    const RefArg = enum { src, dst };
    const RefRoute = enum { ref };
    const RefDims = struct { n: u32 };
    const refContract = struct {
        fn make(comptime dt: qs.DType, comptime fn_name: [:0]const u8) qs.op_contract.OpContract(RefArg, RefRoute, RefDims, RefDims) {
            const oc = qs.op_contract;
            const h = struct {
                fn dims(_: *const oc.Facts(RefArg), d: RefDims) oc.Error!oc.Need(RefArg, RefDims) {
                    return .{ .dims = d, .elems = .initFill(d.n) };
                }
            };
            return .{
                .args = .init(.{
                    .src = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(dt), .dtype_as = null, .layout = .initFill(.row_contiguous), .extent = .exact, .in_place_with = null },
                    .dst = .{ .role = .buffer_rw, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(dt), .dtype_as = null, .layout = .initFill(.row_contiguous), .extent = .exact, .in_place_with = null },
                }),
                .kernels = .init(.{ .ref = &.{fn_name} }),
                .dims = h.dims,
            };
        }
    }.make;

    // Exercise remaining 8 declared kernels (f16 & f32, both v=128 and vn=65536, exact & approx),
    // 0-ULP bit-exact against Stock MLX 0.33.0 compiled `.mlx_safe` reference (plus eager `.mlx_stock`
    // where eager and compiled share identical bits: f16 gelu_approx and f32 gelu).
    inline for (.{ .{ qs.DType.float16, m.mlx_dtype.float16, u16, "f16" }, .{ qs.DType.float32, m.mlx_dtype.float32, f32, "f32" } }) |spec| {
        const dt = spec[0];
        const mdt = spec[1];
        const Elem = spec[2];
        const suf = spec[3];
        const r_ex: ops_host.ops.GeluRoute = if (dt == .float16) .gelu_f16 else .gelu_f32;
        const r_ap: ops_host.ops.GeluRoute = if (dt == .float16) .gelu_approx_f16 else .gelu_approx_f32;
        const fn_ex: [:0]const u8 = "ref_mlx_gelu_exact_" ++ suf;
        const fn_ap: [:0]const u8 = "ref_mlx_gelu_approx_" ++ suf;
        const pso_ex = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, stock_compiled_gelu_msl, fn_ex, .mlx_safe, &.none);
        const pso_ap = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, stock_compiled_gelu_msl, fn_ap, .mlx_safe, &.none);
        inline for (.{ @as(i32, 128), @as(i32, 65536) }) |n_i32| {
            const n: usize = @intCast(n_i32);
            const n_u32: u32 = @intCast(n_i32);
            const src = try case.mlxInput("src_t", dt, &.{n_i32}, .{
                .layout = LS.fromContract(ops_host.ops.gelu_contract, .src, r_ex),
            });
            const d_ex = try case.output("d_ex", dt, &.{n_i32}, .{
                .layout = LS.fromContract(ops_host.ops.gelu_contract, .dst, r_ex),
            });
            const d_ap = try case.output("d_ap", dt, &.{n_i32}, .{
                .layout = LS.fromContract(ops_host.ops.gelu_contract, .dst, r_ap),
            });
            const r_ex_out = try case.output("r_ex_ref", dt, &.{n_i32}, .{
                .layout = LS.fromContract(ops_host.ops.gelu_contract, .dst, r_ex),
            });
            const r_ap_out = try case.output("r_ap_ref", dt, &.{n_i32}, .{
                .layout = LS.fromContract(ops_host.ops.gelu_contract, .dst, r_ap),
            });
            const v_ex = try qs.op_contract.validate(&comptime refContract(dt, fn_ex), .ref, &.init(.{ .src = src.tensor.facts(), .dst = r_ex_out.tensor.facts() }), .{ .n = n_u32 });
            const v_ap = try qs.op_contract.validate(&comptime refContract(dt, fn_ap), .ref, &.init(.{ .src = src.tensor.facts(), .dst = r_ap_out.tensor.facts() }), .{ .n = n_u32 });

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try ops_host.ops.gelu(ctx.dev, &ctx.pipelines, &enc, src.tensor, d_ex.tensor);
            try ops_host.ops.geluApprox(ctx.dev, &ctx.pipelines, &enc, src.tensor, d_ap.tensor);
            try enc.bindPipeline(v_ex.ticket(), pso_ex);
            try enc.setTensorReadOnly(src.tensor, 0);
            try enc.setTensor(r_ex_out.tensor, 1);
            try enc.setValue(u32, &n_u32, 2);
            try enc.launchThreads(v_ex.ticket(), .{ n_u32, 1, 1 }, .{ @min(n_u32, pso_ex.max_tg_threads), 1, 1 });
            try enc.bindPipeline(v_ap.ticket(), pso_ap);
            try enc.setTensorReadOnly(src.tensor, 0);
            try enc.setTensor(r_ap_out.tensor, 1);
            try enc.setValue(u32, &n_u32, 2);
            try enc.launchThreads(v_ap.ticket(), .{ n_u32, 1, 1 }, .{ @min(n_u32, pso_ap.max_tg_threads), 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            const w_ex = try r_ex_out.logical(Elem);
            const w_ap = try r_ap_out.logical(Elem);
            const g_ex = try d_ex.logical(Elem);
            const g_ap = try d_ap.logical(Elem);
            try d_ex.expectEqual(Elem, w_ex);
            try d_ap.expectEqual(Elem, w_ap);
            try r_ex_out.expectEqual(Elem, g_ex);
            try r_ap_out.expectEqual(Elem, g_ap);

            // Also cross-check 0-ULP against eager `.mlx_stock` where eager and compiled share identical bits.
            if (dt == .float32) {
                const eager_ex = try mlxRefGelu.exact(&case, src.mlx_arr.?, mdt, s);
                defer _ = m.mlx_array_free(eager_ex);
                try d_ex.expectEqual(f32, m.mlx_array_data_float32(eager_ex).?[0..n]);
            } else {
                const eager_ap = try mlxRefGelu.approx(&case, src.mlx_arr.?, mdt, s);
                defer _ = m.mlx_array_free(eager_ap);
                try d_ap.expectEqual(u16, @as([*]const u16, @ptrCast(m.mlx_array_data_float16(eager_ap).?))[0..n]);
            }
        }
    }

    try case.finish();
}
