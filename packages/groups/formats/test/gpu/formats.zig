//! The kernels of quickgroup-formats on Metal against the CPU reference of quickformats.
//! gpu_tests.zig imports this file.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const test_operands = @import("qs_test_support").test_operands;

test "gpu: quickgroup-formats Metal bit-exact parity on served shapes against quickformats CPU reference" {
    const kg_fmt = @import("quickgroup_formats");
    const qf = @import("quickformats");
    const allocator = std.testing.allocator;

    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    // Served LLM weight matrix shape: 4 rows x 2048 cols = 8192 elements (64 FP8-128 blocks,
    // 256 GGUF Q4_0/Q8_0 blocks, 32 GGUF Q4_K super-blocks).
    const rows: usize = 4;
    const cols: usize = 2048;
    const n_served: usize = rows * cols;
    const src_f32 = try allocator.alloc(f32, n_served);
    defer allocator.free(src_f32);
    for (0..n_served) |i| {
        const centered: i32 = @as(i32, @intCast((i * 37 + 11) % 257)) - 128;
        src_f32[i] = @as(f32, @floatFromInt(centered)) * 0.03125;
    }

    // 6. Q8_1 F32 activation quantize (`qs_fmt_quant_q8_1_f32`, 40-byte `{f32 d, f32 s, i8 qs[32]}`)
    //    bit-exact against `quickformats.quantizeRow(.q8_1_f32, ...)` across random + edge blocks
    //    (all-zero, constant, half-integer RNE ties, NaN/Inf sanitization, and #1120 subnormal/amax limits).
    {
        const quant_msl = try kg_fmt.assembleFormatsQuantMsl(allocator);
        defer allocator.free(quant_msl);

        const edge_blocks: usize = 11;
        const total_elems: u32 = n_served + @as(u32, edge_blocks * 32);
        const q_src = try allocator.alloc(f32, total_elems);
        defer allocator.free(q_src);
        @memcpy(q_src[0..n_served], src_f32);

        // Edge block 0: all zeros
        @memset(q_src[n_served .. n_served + 32], 0.0);
        // Edge block 1: constant negative
        @memset(q_src[n_served + 32 .. n_served + 64], -7.25);
        // Edge block 2: exact half-integer RNE ties (amax = 127.0 -> inv = 1.0 exactly)
        {
            const b2 = q_src[n_served + 64 .. n_served + 96];
            @memset(b2, 0.0);
            b2[0] = 127.0;
            b2[1] = 0.5;
            b2[2] = 1.5;
            b2[3] = 2.5;
            b2[4] = 3.5;
            b2[5] = -0.5;
            b2[6] = -1.5;
            b2[7] = -2.5;
            b2[8] = -3.5;
            b2[9] = 126.5;
            b2[10] = -126.5;
        }
        // Edge block 3: NaN / +inf / -inf mixed with finite values
        {
            const b3 = q_src[n_served + 96 .. n_served + 128];
            for (0..32) |i| b3[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 16)) * 0.5;
            b3[0] = std.math.nan(f32);
            b3[1] = std.math.inf(f32);
            b3[2] = -std.math.inf(f32);
        }
        // Edge block 4: all non-finite (must yield zero block)
        @memset(q_src[n_served + 128 .. n_served + 160], std.math.nan(f32));
        // Edge block 5 (#1120 upper limit): amax = FLT_MAX (1/amax would be subnormal on Metal FTZ)
        {
            const b5 = q_src[n_served + 160 .. n_served + 192];
            @memset(b5, 0.0);
            b5[0] = std.math.floatMax(f32);
            b5[1] = -std.math.floatMax(f32);
            b5[2] = std.math.floatMax(f32) * 0.5;
            b5[3] = -1.0;
        }
        // Edge block 6 (#1120 upper 1-ULP limit): amax = 2^126 + 1 ULP (0x7E80_0001)
        {
            const b6 = q_src[n_served + 192 .. n_served + 224];
            @memset(b6, 0.0);
            const above_2p126: f32 = @bitCast(@as(u32, 0x7E80_0001));
            b6[0] = above_2p126;
            b6[1] = -above_2p126;
            b6[2] = @bitCast(@as(u32, 0x7E00_0000)); // 2^125
        }
        // Edge block 7 (#1120 exact 2^126 switchover): amax = 2^126 (0x7E80_0000)
        {
            const b7 = q_src[n_served + 224 .. n_served + 256];
            @memset(b7, 0.0);
            const at_2p126: f32 = @bitCast(@as(u32, 0x7E80_0000));
            b7[0] = at_2p126;
            b7[1] = -at_2p126;
            b7[2] = @bitCast(@as(u32, 0x7D80_0000)); // 2^124
        }
        // Edge block 8 (#1120 lower 1-ULP limit): amax = Q8_1_F32_MIN_NORMAL_AMAX - 1 ULP (0x03FE_0000 = 127 * FLT_MIN,
        // where unrounded amax * inv_127 < 2^-126 triggers before-rounding FTZ on Apple GPU).
        // Must underflow to canonical zero block { d = 0, s = 0, qs = 0 } on all targets.
        {
            const b8 = q_src[n_served + 256 .. n_served + 288];
            @memset(b8, 0.0);
            b8[0] = @bitCast(@as(u32, 0x03FE_0000));
            b8[1] = 4.0e-37;
            b8[2] = 1.0e-37;
        }
        // Edge block 9 (#1120 lower normal boundary + mixed subnormal DAZ lanes):
        // amax = Q8_1_F32_MIN_NORMAL_AMAX (0x03FE_0001) -> d = FLT_MIN (normal before rounding), subnormal lanes sanitize to 0.
        {
            const b9 = q_src[n_served + 288 .. n_served + 320];
            @memset(b9, 0.0);
            const min_norm_amax: f32 = @bitCast(@as(u32, 0x03FE_0001));
            b9[0] = min_norm_amax;
            b9[1] = -min_norm_amax;
            b9[2] = @bitCast(@as(u32, 0x007F_FFFF)); // max positive FP32 subnormal (~1.175e-38)
            b9[3] = -@as(f32, @bitCast(@as(u32, 0x007F_FFFF)));
            b9[4] = @bitCast(@as(u32, 0x0000_0001)); // min positive FP32 subnormal
        }
        // Edge block 10 (#1120 same-sign huge block): all 32 lanes = -FLT_MAX -> finite clamped s.
        @memset(q_src[n_served + 320 .. n_served + 352], -std.math.floatMax(f32));

        const out_bytes = try qf.codecs.row_codec.serializedBytes(.q8_1_f32, total_elems);
        const ref_bytes = try allocator.alloc(u8, out_bytes);
        defer allocator.free(ref_bytes);
        _ = try qf.codecs.row_codec.quantizeRow(.q8_1_f32, q_src, ref_bytes);

        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x666D_0400 });
        defer case.deinit();
        const in_op = try case.input("q_src", .float32, &.{@intCast(total_elems)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = q_src },
        });
        const out_op = try case.output("q_out", .uint8, &.{@intCast(out_bytes)}, .{ .layout = .packed_no_contract });

        const p: kg_fmt.Q8_1F32QuantParams = .{ .num_elems = total_elems };
        const geo = kg_fmt.launchGeometryQ8_1F32(total_elems);
        const pso = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_fmt_quant_q8_1_f32",
            .msl_source = quant_msl,
            .math_mode = .precise,
        });
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setBufferHeld(in_op.gpu_buf.?.raw, in_op.gpu_buf.?.ownerHold().?, in_op.layout.byte_offset, 0);
        try enc.setBufferHeld(out_op.gpu_buf.?.raw, out_op.gpu_buf.?.ownerHold().?, out_op.layout.byte_offset, 1);
        try enc.setValue(kg_fmt.Q8_1F32QuantParams, &p, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ geo.grid_x, 1, 1 }, .{ geo.tg_x, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try out_op.expectEqual(u8, ref_bytes);

        // Explicit spot-checks on GPU output bytes at every #1120 boundary so a shared CPU+GPU
        // regression (e.g. both collapsing FLT_MAX to zero or keeping subnormal d) cannot pass.
        const got_bytes: []align(@alignOf(qf.Q8_1F32Block)) const u8 = @alignCast(
            out_op.rawBytes()[out_op.layout.byte_offset .. out_op.layout.byte_offset + out_bytes],
        );
        const got_blocks = std.mem.bytesAsSlice(qf.Q8_1F32Block, got_bytes);
        const base_blk: usize = n_served / 32;
        // Block 5: amax = FLT_MAX -> non-zero quantized lanes +-127, 64, 0.
        try std.testing.expectEqual(@as(i8, 127), got_blocks[base_blk + 5].qs[0]);
        try std.testing.expectEqual(@as(i8, -127), got_blocks[base_blk + 5].qs[1]);
        try std.testing.expectEqual(@as(i8, 64), got_blocks[base_blk + 5].qs[2]);
        try std.testing.expectEqual(@as(i8, 0), got_blocks[base_blk + 5].qs[3]);
        // Block 6: amax = 2^126 + 1 ULP -> rescaled reciprocal path yields +-127, 63 (2^125 < 0.5 * amax).
        try std.testing.expectEqual(@as(i8, 127), got_blocks[base_blk + 6].qs[0]);
        try std.testing.expectEqual(@as(i8, -127), got_blocks[base_blk + 6].qs[1]);
        try std.testing.expectEqual(@as(i8, 63), got_blocks[base_blk + 6].qs[2]);
        // Block 8: amax = Q8_1_F32_MIN_NORMAL_AMAX - 1 ULP (0x03FE_0000) -> canonical zero block { d = 0, s = 0, qs = 0 }.
        try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(got_blocks[base_blk + 8].d)));
        try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(got_blocks[base_blk + 8].s)));
        for (got_blocks[base_blk + 8].qs) |q| try std.testing.expectEqual(@as(i8, 0), q);
        // Block 9: amax = Q8_1_F32_MIN_NORMAL_AMAX (0x03FE_0001) + subnormal lanes -> d == FLT_MIN, +-127, subnormals == 0.
        try std.testing.expectEqual(@as(u32, 0x0080_0000), @as(u32, @bitCast(got_blocks[base_blk + 9].d)));
        try std.testing.expectEqual(@as(i8, 127), got_blocks[base_blk + 9].qs[0]);
        try std.testing.expectEqual(@as(i8, -127), got_blocks[base_blk + 9].qs[1]);
        try std.testing.expectEqual(@as(i8, 0), got_blocks[base_blk + 9].qs[2]);
        try std.testing.expectEqual(@as(i8, 0), got_blocks[base_blk + 9].qs[3]);
        try std.testing.expectEqual(@as(i8, 0), got_blocks[base_blk + 9].qs[4]);
        // Block 10: 32 lanes of -FLT_MAX -> finite clamped s == -FLT_MAX, all qs == -127.
        try std.testing.expectEqual(-std.math.floatMax(f32), got_blocks[base_blk + 10].s);
        for (got_blocks[base_blk + 10].qs) |q| try std.testing.expectEqual(@as(i8, -127), q);
        try case.finish();
    }
}
