//! quickgroup-nax-int8 Metal 4.0 NAX GPU parity tests (7 Step.linear graphs).
//! gpu_tests.zig imports this file.

const std = @import("std");
const qs = @import("quicksilver");
const qf = @import("quickformats");
const fusion_graphs = @import("quickgroup_fusion").graphs;
const test_operands = @import("qs_test_support").test_operands;
const common = @import("qs_test_support").gpu_common;
const checkOptionalNaxSection = common.checkOptionalNaxSection;
const fusionBufSlot = common.fusionBufSlot;
const fusionParamsSlot = common.fusionParamsSlot;

fn rngU64(rng: *test_operands.Rng) u64 {
    return rng.nextU64();
}

fn rngByte(rng: *test_operands.Rng) u8 {
    return @truncate(rng.nextU64() >> 56);
}

fn rngUniform(rng: *test_operands.Rng, lo: f32, hi: f32) f32 {
    const unit = (rng.nextUnitF32() + 1.0) * 0.5;
    return lo + (hi - lo) * unit;
}

fn allowUnitDims(case: *test_operands.Case, count: usize) !void {
    if (count >= 2) {
        _ = try case.dimsAllow(.{ .ONE_A = 1, .ONE_B = 1 }, .{
            .one = &.{ .ONE_A, .ONE_B },
            .equal = &.{.{ .ONE_A, .ONE_B }},
        });
    } else if (count == 1) {
        _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
    }
}

fn liveSlice(op: *test_operands.Operand, comptime T: type) []T {
    const bytes = op.rawBytes()[op.layout.byte_offset .. op.layout.byte_offset + op.layout.logical_elems * @sizeOf(T)];
    return @alignCast(std.mem.bytesAsSlice(T, bytes));
}

fn markChecked(op: *test_operands.Operand) !void {
    try op.checkPads();
    op.checked = true;
}

fn bf16Ordered(bits: u16) i32 {
    const b: i32 = @intCast(bits);
    return if ((bits & 0x8000) != 0) -(b & 0x7fff) else b;
}

fn bf16UlpDiff(a: u16, b: u16) u32 {
    const da = bf16Ordered(a);
    const db = bf16Ordered(b);
    return @intCast(@abs(da - db));
}

const HINT4_LUT_G16 = [256]i8{
    -36,  -27, -21, -16, -12, -9,  -5,  -2, 2, 5,  9,  12, 16, 21, 27, 36,
    -42,  -32, -25, -19, -14, -10, -6,  -2, 2, 6,  10, 14, 19, 25, 32, 42,
    -48,  -36, -28, -22, -16, -11, -7,  -2, 2, 7,  11, 16, 22, 28, 36, 48,
    -54,  -41, -32, -25, -19, -13, -8,  -3, 3, 8,  13, 19, 25, 32, 41, 54,
    -60,  -45, -35, -28, -21, -14, -9,  -3, 3, 9,  14, 21, 28, 35, 45, 60,
    -66,  -50, -39, -30, -23, -16, -9,  -3, 3, 9,  16, 23, 30, 39, 50, 66,
    -72,  -55, -43, -33, -25, -17, -10, -3, 3, 10, 17, 25, 33, 43, 55, 72,
    -78,  -59, -46, -36, -27, -19, -11, -4, 4, 11, 19, 27, 36, 46, 59, 78,
    -83,  -64, -50, -39, -29, -20, -12, -4, 4, 12, 20, 29, 39, 50, 64, 83,
    -90,  -68, -54, -42, -31, -22, -13, -4, 4, 13, 22, 31, 42, 54, 68, 90,
    -100, -71, -57, -44, -33, -23, -14, -5, 5, 14, 23, 33, 44, 57, 71, 100,
    -94,  -78, -61, -47, -35, -25, -15, -5, 5, 15, 25, 35, 47, 61, 78, 94,
    -110, -76, -64, -50, -37, -26, -15, -5, 5, 15, 26, 37, 50, 64, 76, 110,
    -104, -84, -68, -53, -40, -28, -16, -5, 5, 16, 28, 40, 53, 68, 84, 104,
    -117, -88, -73, -56, -42, -29, -17, -6, 6, 17, 29, 42, 56, 73, 88, 117,
    -127, -91, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 91, 127,
};

fn unpackHint4lG16Host(wp: []const u8, ms: []const u64, N: usize, K: usize, out: []i8) void {
    const NB = K / 256;
    for (0..N) |n| {
        for (0..NB) |blk| {
            const m64 = ms[n * NB + blk];
            for (0..256) |j| {
                const k_abs = blk * 256 + j;
                const byte = wp[n * (K / 2) + (k_abs >> 1)];
                const nib: usize = if ((k_abs & 1) != 0) (byte >> 4) else (byte & 0xF);
                const m4: usize = @intCast((m64 >> @intCast((j >> 4) * 4)) & 0xF);
                out[n * K + k_abs] = HINT4_LUT_G16[(m4 << 4) | nib];
            }
        }
    }
}

test "gpu: nax_int8 swappable in-TGP HINT4L_G16 loader bit-exact vs unpacked INT8 NAX GEMM" {
    const g = @import("quickgroup_nax_int8").graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 HINT4L_G16 GPU parity")) return;

    const pso_ref_gemm = qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_b256f_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_b256f_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_b256f_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX b256f ref compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_hint4l = qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = fusion_gen.nax_int8_gemm_hint4l_g16_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_gemm_hint4l_g16_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_gemm_hint4l_g16_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX HINT4L_G16 compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    try std.testing.expectEqual(@as(u32, 32), pso_hint4l.simd_width);
    try std.testing.expect(pso_hint4l.max_tg_threads >= 128);

    const Shape = struct { m: usize, n: usize, k: usize };
    const shapes = [_]Shape{
        .{ .m = 64, .n = 128, .k = 512 }, // aligned
        .{ .m = 37, .n = 71, .k = 256 }, // unaligned M and N
        .{ .m = 1, .n = 64, .k = 256 }, // narrow M=1
        .{ .m = 64, .n = 64, .k = 1536 }, // multi-chunk K (NB=6 > SG_B=4)
        .{ .m = 129, .n = 71, .k = 256 }, // multi-tile M > 64 (m0 > 0) + unaligned N
        .{ .m = 200, .n = 130, .k = 1280 }, // multi-tile M > 64 (m0 > 0) + multi-chunk K (NB=5)
    };

    const a = std.testing.allocator;
    var rng = test_operands.Rng.init(0x4147_16A0);
    const ref_root = g.graph_nax_gemm_i8_b256f_bf16.single;
    const hint4l_root = g.graph_nax_int8_gemm_hint4l_g16_bf16.single;

    for (shapes, 0..) |sh, si| {
        const M = sh.m;
        const N = sh.n;
        const K = sh.k;
        const NB = K / 256;

        const xq = try a.alloc(i8, M * K);
        defer a.free(xq);
        const wp = try a.alloc(u8, N * (K / 2));
        defer a.free(wp);
        const ms = try a.alloc(u64, N * NB);
        defer a.free(ms);
        const xs = try a.alloc(f32, NB * M);
        defer a.free(xs);
        const ws = try a.alloc(f32, NB * N);
        defer a.free(ws);
        const wu_host = try a.alloc(i8, N * K);
        defer a.free(wu_host);
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
        for (wp) |*v| v.* = rngByte(&rng);
        for (ms) |*v| v.* = rngU64(&rng);
        for (xs) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
        for (ws) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
        unpackHint4lG16Host(wp, ms, N, K, wu_host);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1801_0000 + @as(u64, si) });
        defer case.deinit();
        try allowUnitDims(&case, @as(usize, @intFromBool(M == 1)) + @as(usize, @intFromBool(NB == 1)));
        const op_xq = try case.input("x_q", .int8, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i8 = xq },
        });
        const op_wp = try case.input("w_packed", .uint8, &.{ @intCast(N), @intCast(K / 2) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = wp },
        });
        const op_ms = try case.input("mscales", .uint64, &.{ @intCast(N), @intCast(NB) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u64 = ms },
        });
        const op_xs = try case.input("x_s", .float32, &.{ @intCast(NB), @intCast(M) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs },
        });
        const op_ws = try case.input("w_s", .float32, &.{ @intCast(NB), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = ws },
        });
        const op_wu = try case.input("w_unpacked", .int8, &.{ @intCast(N), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i8 = wu_host },
        });
        const op_y_ref = try case.output("y_ref", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_tgp = try case.output("y_tgp", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_det = try case.output("y_det", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        // Pass 1: unpacked INT8 NAX GEMM reference.
        {
            const p_ref: g.NaxGemmI8B256fBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_ref_gemm);
            try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(ref_root, "x_q"));
            try enc.setTensorReadOnly(op_wu.tensor, fusionBufSlot(ref_root, "w_q"));
            try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(ref_root, "x_s"));
            try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(ref_root, "w_s"));
            try enc.setTensor(op_y_ref.tensor, fusionBufSlot(ref_root, "y_out"));
            try enc.setValue(g.NaxGemmI8B256fBf16Params, &p_ref, fusionParamsSlot(ref_root));
            const ref_tiles = ((M + 63) / 64) * ((N + 127) / 128);
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast(ref_tiles), 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        // Pass 2: 1-pass swappable in-TGP HINT4L_G16 loader (run twice for determinism).
        {
            const p_tgp: g.NaxInt8GemmHint4lG16Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
            const tgp_tiles = ((M + 63) / 64) * ((N + 63) / 64);

            for ([_]qs.Tensor{ op_y_tgp.tensor, op_y_det.tensor }) |dst_y| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_hint4l);
                try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(hint4l_root, "x_q"));
                try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(hint4l_root, "w_packed"));
                try enc.setTensorReadOnly(op_ms.tensor, fusionBufSlot(hint4l_root, "mscales"));
                try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(hint4l_root, "x_s"));
                try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(hint4l_root, "w_s"));
                try enc.setTensor(dst_y, fusionBufSlot(hint4l_root, "y_out"));
                try enc.setValue(g.NaxInt8GemmHint4lG16Bf16Params, &p_tgp, fusionParamsSlot(hint4l_root));
                try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast(tgp_tiles), 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }

        const got_ref = try op_y_ref.logical(u16);
        const got_tgp = try op_y_tgp.logical(u16);
        const got_det = try op_y_det.logical(u16);
        var mismatches: usize = 0;
        for (0..M * N) |idx| {
            if (got_tgp[idx] != got_ref[idx]) mismatches += 1;
            try std.testing.expectEqual(got_tgp[idx], got_det[idx]);
        }
        try std.testing.expectEqual(@as(usize, 0), mismatches);
        try markChecked(op_y_ref);
        try markChecked(op_y_tgp);
        try markChecked(op_y_det);
        try case.finish();
    }

    // Empty-shape safety: M=0, N=0, K=0 must early-return without touching output.
    {
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1801_00FF });
        defer case.deinit();
        try allowUnitDims(&case, 1);
        const op_xq = try case.input("x_q", .int8, &.{256}, .{ .layout = .packed_no_contract });
        const op_wp = try case.input("w_packed", .uint8, &.{128}, .{ .layout = .packed_no_contract });
        const op_ms = try case.input("mscales", .uint64, &.{1}, .{ .layout = .packed_no_contract });
        const op_xs = try case.input("x_s", .float32, &.{1}, .{ .layout = .packed_no_contract });
        const op_ws = try case.input("w_s", .float32, &.{1}, .{ .layout = .packed_no_contract });
        const op_y = try case.output("y_out", .bfloat16, &.{64}, .{ .layout = .packed_no_contract });

        const sentinel: u16 = qs.f32ToBf16(-77.0);
        for ([_]g.NaxInt8GemmHint4lG16Bf16Params{
            .{ .m_dim = 0, .n_dim = 64, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 0, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 64, .k_dim = 0 },
        }) |empty_p| {
            @memset(liveSlice(op_y, u16), sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_hint4l);
            try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(hint4l_root, "x_q"));
            try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(hint4l_root, "w_packed"));
            try enc.setTensorReadOnly(op_ms.tensor, fusionBufSlot(hint4l_root, "mscales"));
            try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(hint4l_root, "x_s"));
            try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(hint4l_root, "w_s"));
            try enc.setTensor(op_y.tensor, fusionBufSlot(hint4l_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmHint4lG16Bf16Params, &empty_p, fusionParamsSlot(hint4l_root));
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            const got_y = try op_y.logical(u16);
            for (got_y) |v| try std.testing.expectEqual(sentinel, v);
        }
        try markChecked(op_y);
        try case.finish();
    }
}

test "gpu: nax_int8 swappable residual-add epilogue on HINT4L_G16 vs f64 reference" {
    const g = @import("quickgroup_nax_int8").graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 HINT4L_G16 residual GPU parity")) return;

    const pso_res = qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = fusion_gen.nax_int8_gemm_hint4l_g16_residual_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_gemm_hint4l_g16_residual_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_gemm_hint4l_g16_residual_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX HINT4L_G16 residual compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    try std.testing.expectEqual(@as(u32, 32), pso_res.simd_width);
    try std.testing.expect(pso_res.max_tg_threads >= 128);

    const Shape = struct { m: usize, n: usize, k: usize };
    const shapes = [_]Shape{
        .{ .m = 64, .n = 128, .k = 256 }, // aligned
        .{ .m = 37, .n = 71, .k = 256 }, // unaligned M and N
        .{ .m = 1, .n = 64, .k = 256 }, // narrow M=1
        .{ .m = 64, .n = 64, .k = 512 }, // multi-chunk K (NB=2)
        .{ .m = 64, .n = 64, .k = 1280 }, // multi-chunk K (NB=5 > SG_B=4)
        .{ .m = 129, .n = 71, .k = 256 }, // multi-tile M > 64 (m0 > 0) + unaligned N
        .{ .m = 200, .n = 130, .k = 512 }, // multi-tile M > 64 (m0 > 0) + multi-chunk K (NB=2)
    };

    const a = std.testing.allocator;
    var rng = test_operands.Rng.init(0x5E51_D0A1);
    const res_root = g.graph_nax_int8_gemm_hint4l_g16_residual_bf16.single;

    for (shapes, 0..) |sh, si| {
        const M = sh.m;
        const N = sh.n;
        const K = sh.k;
        const NB = K / 256;

        const xq = try a.alloc(i8, M * K);
        defer a.free(xq);
        const wp = try a.alloc(u8, N * (K / 2));
        defer a.free(wp);
        const ms = try a.alloc(u64, N * NB);
        defer a.free(ms);
        const xs = try a.alloc(f32, NB * M);
        defer a.free(xs);
        const ws = try a.alloc(f32, NB * N);
        defer a.free(ws);
        const res_h = try a.alloc(u16, M * N);
        defer a.free(res_h);
        const wq = try a.alloc(i8, N * K);
        defer a.free(wq);
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
        for (wp) |*v| v.* = rngByte(&rng);
        for (ms) |*v| v.* = rngU64(&rng);
        for (xs) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
        for (ws) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
        for (res_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -4.0, 4.0));
        unpackHint4lG16Host(wp, ms, N, K, wq);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1804_0000 + @as(u64, si) });
        defer case.deinit();
        try allowUnitDims(&case, @as(usize, @intFromBool(M == 1)) + @as(usize, @intFromBool(NB == 1)));
        const op_xq = try case.input("x_q", .int8, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i8 = xq },
        });
        const op_wp = try case.input("w_packed", .uint8, &.{ @intCast(N), @intCast(K / 2) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = wp },
        });
        const op_ms = try case.input("mscales", .uint64, &.{ @intCast(N), @intCast(NB) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u64 = ms },
        });
        const op_xs = try case.input("x_s", .float32, &.{ @intCast(NB), @intCast(M) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs },
        });
        const op_ws = try case.input("w_s", .float32, &.{ @intCast(NB), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = ws },
        });
        const op_res = try case.input("residual", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = res_h },
        });
        const op_y = try case.output("y_out", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_det = try case.output("y_det", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        const p_res: g.NaxInt8GemmHint4lG16ResidualBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const tgp_tiles = ((M + 63) / 64) * ((N + 63) / 64);

        for ([_]qs.Tensor{ op_y.tensor, op_det.tensor }) |dst_y| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_res);
            try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(res_root, "x_q"));
            try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(res_root, "w_packed"));
            try enc.setTensorReadOnly(op_ms.tensor, fusionBufSlot(res_root, "mscales"));
            try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(res_root, "x_s"));
            try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(res_root, "w_s"));
            try enc.setTensorReadOnly(op_res.tensor, fusionBufSlot(res_root, "residual"));
            try enc.setTensor(dst_y, fusionBufSlot(res_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmHint4lG16ResidualBf16Params, &p_res, fusionParamsSlot(res_root));
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast(tgp_tiles), 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const got = try op_y.logical(u16);
        const det = try op_det.logical(u16);
        var max_ulp: u32 = 0;
        var nonzero_ulp: usize = 0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc_f64: f64 = 0.0;
                for (0..NB) |grp| {
                    var dot_i32: i32 = 0;
                    const x_base = m * K + grp * 256;
                    const w_base = n * K + grp * 256;
                    for (0..256) |j| {
                        dot_i32 += @as(i32, xq[x_base + j]) * @as(i32, wq[w_base + j]);
                    }
                    acc_f64 += @as(f64, xs[grp * M + m]) * @as(f64, ws[grp * N + n]) * @as(f64, @floatFromInt(dot_i32));
                }
                const idx = m * N + n;
                acc_f64 += @as(f64, qs.bf16ToF32(res_h[idx]));
                const ref_bf16 = qs.f32ToBf16(@floatCast(acc_f64));
                try std.testing.expectEqual(got[idx], det[idx]);
                const ulp = bf16UlpDiff(got[idx], ref_bf16);
                if (ulp > max_ulp) max_ulp = ulp;
                if (ulp > 0) nonzero_ulp += 1;
                try std.testing.expect(ulp <= 1);
            }
        }
        try std.testing.expect(max_ulp <= 1);
        try std.testing.expect(nonzero_ulp <= @max(@as(usize, 2), (M * N) / 100));
        try markChecked(op_y);
        try markChecked(op_det);
        try case.finish();
    }
}

test "gpu: nax_int8 swappable bias-add epilogue on direct B256f vs f64 reference" {
    const g = @import("quickgroup_nax_int8").graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 B256f bias GPU parity")) return;

    const pso_bias = qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = fusion_gen.nax_int8_gemm_b256f_bias_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_gemm_b256f_bias_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_gemm_b256f_bias_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX B256f bias compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    try std.testing.expectEqual(@as(u32, 32), pso_bias.simd_width);
    try std.testing.expect(pso_bias.max_tg_threads >= 128);

    const Shape = struct { m: usize, n: usize, k: usize };
    const shapes = [_]Shape{
        .{ .m = 64, .n = 128, .k = 256 }, // aligned
        .{ .m = 37, .n = 71, .k = 256 }, // unaligned M and N
        .{ .m = 1, .n = 64, .k = 256 }, // narrow M=1
        .{ .m = 64, .n = 64, .k = 512 }, // multi-chunk K (NB=2)
        .{ .m = 64, .n = 128, .k = 2560 }, // multi-chunk K (NB=10 > SG_B=8)
        .{ .m = 129, .n = 71, .k = 256 }, // multi-tile M > 64 (m0 > 0) + unaligned N
        .{ .m = 200, .n = 130, .k = 512 }, // multi-tile M > 64 (m0 > 0) + multi-chunk K (NB=2)
    };

    const a = std.testing.allocator;
    var rng = test_operands.Rng.init(0xB1A5_256F);
    const bias_root = g.graph_nax_int8_gemm_b256f_bias_bf16.single;

    for (shapes, 0..) |sh, si| {
        const M = sh.m;
        const N = sh.n;
        const K = sh.k;
        const NB = K / 256;

        const xq = try a.alloc(i8, M * K);
        defer a.free(xq);
        const wq = try a.alloc(i8, N * K);
        defer a.free(wq);
        const xs = try a.alloc(f32, NB * M);
        defer a.free(xs);
        const ws = try a.alloc(f32, NB * N);
        defer a.free(ws);
        const bias_h = try a.alloc(u16, N);
        defer a.free(bias_h);
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
        for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
        for (xs) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
        for (ws) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
        for (bias_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -4.0, 4.0));

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1805_0000 + @as(u64, si) });
        defer case.deinit();
        try allowUnitDims(&case, @as(usize, @intFromBool(M == 1)) + @as(usize, @intFromBool(NB == 1)));
        const op_xq = try case.input("x_q", .int8, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i8 = xq },
        });
        const op_wq = try case.input("w_q", .int8, &.{ @intCast(N), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i8 = wq },
        });
        const op_xs = try case.input("x_s", .float32, &.{ @intCast(NB), @intCast(M) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs },
        });
        const op_ws = try case.input("w_s", .float32, &.{ @intCast(NB), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = ws },
        });
        const op_bias = try case.input("bias", .bfloat16, &.{@intCast(N)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = bias_h },
        });
        const op_y = try case.output("y_out", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_det = try case.output("y_det", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        const p_bias: g.NaxInt8GemmB256fBiasBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const tiles = ((M + 63) / 64) * ((N + 63) / 64);

        for ([_]qs.Tensor{ op_y.tensor, op_det.tensor }) |dst_y| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_bias);
            try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(bias_root, "x_q"));
            try enc.setTensorReadOnly(op_wq.tensor, fusionBufSlot(bias_root, "w_q"));
            try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(bias_root, "x_s"));
            try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(bias_root, "w_s"));
            try enc.setTensorReadOnly(op_bias.tensor, fusionBufSlot(bias_root, "bias"));
            try enc.setTensor(dst_y, fusionBufSlot(bias_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmB256fBiasBf16Params, &p_bias, fusionParamsSlot(bias_root));
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast(tiles), 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const got = try op_y.logical(u16);
        const det = try op_det.logical(u16);
        var max_ulp: u32 = 0;
        var nonzero_ulp: usize = 0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc_f64: f64 = 0.0;
                for (0..NB) |grp| {
                    var dot_i32: i32 = 0;
                    const x_base = m * K + grp * 256;
                    const w_base = n * K + grp * 256;
                    for (0..256) |j| {
                        dot_i32 += @as(i32, xq[x_base + j]) * @as(i32, wq[w_base + j]);
                    }
                    acc_f64 += @as(f64, xs[grp * M + m]) * @as(f64, ws[grp * N + n]) * @as(f64, @floatFromInt(dot_i32));
                }
                acc_f64 += @as(f64, qs.bf16ToF32(bias_h[n]));
                const ref_bf16 = qs.f32ToBf16(@floatCast(acc_f64));
                const idx = m * N + n;
                try std.testing.expectEqual(got[idx], det[idx]);
                const ulp = bf16UlpDiff(got[idx], ref_bf16);
                if (ulp > max_ulp) max_ulp = ulp;
                if (ulp > 0) nonzero_ulp += 1;
                try std.testing.expect(ulp <= 1);
            }
        }
        try std.testing.expect(max_ulp <= 1);
        try std.testing.expect(nonzero_ulp <= @max(@as(usize, 2), (M * N) / 100));
        try markChecked(op_y);
        try markChecked(op_det);
        try case.finish();
    }

    // Empty-shape safety.
    {
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1805_00FF });
        defer case.deinit();
        try allowUnitDims(&case, 1);
        const op_xq = try case.input("x_q", .int8, &.{256}, .{ .layout = .packed_no_contract });
        const op_wq = try case.input("w_q", .int8, &.{256}, .{ .layout = .packed_no_contract });
        const op_xs = try case.input("x_s", .float32, &.{1}, .{ .layout = .packed_no_contract });
        const op_ws = try case.input("w_s", .float32, &.{1}, .{ .layout = .packed_no_contract });
        const op_bias = try case.input("bias", .bfloat16, &.{64}, .{ .layout = .packed_no_contract });
        const op_y = try case.output("y_out", .bfloat16, &.{64}, .{ .layout = .packed_no_contract });

        const sentinel: u16 = qs.f32ToBf16(-77.0);
        for ([_]g.NaxInt8GemmB256fBiasBf16Params{
            .{ .m_dim = 0, .n_dim = 64, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 0, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 64, .k_dim = 0 },
        }) |empty_p| {
            @memset(liveSlice(op_y, u16), sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_bias);
            try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(bias_root, "x_q"));
            try enc.setTensorReadOnly(op_wq.tensor, fusionBufSlot(bias_root, "w_q"));
            try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(bias_root, "x_s"));
            try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(bias_root, "w_s"));
            try enc.setTensorReadOnly(op_bias.tensor, fusionBufSlot(bias_root, "bias"));
            try enc.setTensor(op_y.tensor, fusionBufSlot(bias_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmB256fBiasBf16Params, &empty_p, fusionParamsSlot(bias_root));
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            const got_y = try op_y.logical(u16);
            for (got_y) |v| try std.testing.expectEqual(sentinel, v);
        }
        try markChecked(op_y);
        try case.finish();
    }
}

test "gpu: nax_int8 Wave-31B 0-ULP ping-pong NaxInt8GemvCore HINT4L_G16 M=1 (+ residual) vs f64 reference" {
    const g = @import("quickgroup_nax_int8").graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 Wave-31B NaxInt8GemvCore GPU parity")) return;

    const a = std.testing.allocator;
    var rng = test_operands.Rng.init(0x31B0_DECD);

    const M: usize = 1;
    const N: usize = 71;
    const K: usize = 768; // odd NB=3
    const NB: usize = K / 256;
    const tn: u32 = @intCast((N + 7) / 8);
    const p: g.NaxInt8GemvParams = .{ .m_dim = M, .n_dim = N, .k_dim = K };

    const xh = try a.alloc(u16, M * K);
    defer a.free(xh);
    const wp = try a.alloc(u8, N * (K / 2));
    defer a.free(wp);
    const ms = try a.alloc(u64, N * NB);
    defer a.free(ms);
    const ws = try a.alloc(f32, NB * N);
    defer a.free(ws);
    const res_h = try a.alloc(u16, N);
    defer a.free(res_h);
    for (xh) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -2.0, 2.0));
    for (wp) |*v| v.* = rngByte(&rng);
    for (ms) |*v| {
        var m64: u64 = 0;
        for (0..16) |g16| m64 |= (@as(u64, rngByte(&rng) & 0xF)) << @intCast(g16 * 4);
        v.* = m64;
    }
    for (ws) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
    for (res_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -3.0, 3.0));

    var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1809_0012 });
    defer case.deinit();
    try allowUnitDims(&case, 1);
    const op_x = try case.input("x_rot", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = xh },
    });
    const op_wp = try case.input("w_packed", .uint8, &.{ @intCast(N), @intCast(K / 2) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u8 = wp },
    });
    const op_ms = try case.input("mscales", .uint64, &.{ @intCast(N), @intCast(NB) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u64 = ms },
    });
    const op_ws = try case.input("w_s", .float32, &.{ @intCast(NB), @intCast(N) }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = ws },
    });
    const op_res = try case.input("residual", .bfloat16, &.{@intCast(N)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = res_h },
    });
    const op_y_plain = try case.output("y_plain", .bfloat16, &.{@intCast(N)}, .{ .layout = .packed_no_contract });
    const op_y_res = try case.output("y_res", .bfloat16, &.{@intCast(N)}, .{ .layout = .packed_no_contract });

    const pso_p = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_math_mode,
    });
    const pso_r = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = fusion_gen.nax_int8_gemv_hint4l_g16_m1_residual_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_gemv_hint4l_g16_m1_residual_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_gemv_hint4l_g16_m1_residual_bf16_metal_math_mode,
    });
    const rp = g.graph_nax_int8_gemv_hint4l_g16_m1_bf16.single;
    const rr = g.graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16.single;

    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_p);
        try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(rp, "x_rot"));
        try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(rp, "w_packed"));
        try enc.setTensorReadOnly(op_ms.tensor, fusionBufSlot(rp, "mscales"));
        try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(rp, "w_s"));
        try enc.setTensor(op_y_plain.tensor, fusionBufSlot(rp, "y_out"));
        try enc.setValue(g.NaxInt8GemvParams, &p, fusionParamsSlot(rp));
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ tn, 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_r);
        try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(rr, "x_rot"));
        try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(rr, "w_packed"));
        try enc.setTensorReadOnly(op_ms.tensor, fusionBufSlot(rr, "mscales"));
        try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(rr, "w_s"));
        try enc.setTensorReadOnly(op_res.tensor, fusionBufSlot(rr, "residual"));
        try enc.setTensor(op_y_res.tensor, fusionBufSlot(rr, "y_out"));
        try enc.setValue(g.NaxInt8GemvParams, &p, fusionParamsSlot(rr));
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ tn, 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }

    const got_p = try op_y_plain.logical(u16);
    const got_r = try op_y_res.logical(u16);
    for (0..N) |n| {
        var acc_f64: f64 = 0.0;
        for (0..NB) |blk| {
            const m64 = ms[n * NB + blk];
            var dot: f64 = 0.0;
            for (0..256) |j| {
                const k_abs = blk * 256 + j;
                const byte = wp[n * (K / 2) + (k_abs >> 1)];
                const nib: usize = if ((k_abs & 1) != 0) (byte >> 4) else (byte & 0xF);
                const m4: usize = @intCast((m64 >> @intCast((j >> 4) * 4)) & 0xF);
                dot += @as(f64, qs.bf16ToF32(xh[k_abs])) * @as(f64, @floatFromInt(HINT4_LUT_G16[(m4 << 4) | nib]));
            }
            acc_f64 += dot * @as(f64, ws[blk * N + n]);
        }
        try std.testing.expect(bf16UlpDiff(got_p[n], qs.f32ToBf16(@floatCast(acc_f64))) <= 1);
        try std.testing.expect(bf16UlpDiff(got_r[n], qs.f32ToBf16(@floatCast(acc_f64 + @as(f64, qs.bf16ToF32(res_h[n]))))) <= 1);
    }
    try markChecked(op_y_plain);
    try markChecked(op_y_res);
    try case.finish();
}

test "gpu: HINT4L rows of the quickformats codec give the source product in the served kernel (#1895)" {
    const g = @import("quickgroup_nax_int8").graphs;
    const fusion_gen = @import("qs_fusion_generated");
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "HINT4L codec against the served kernel")) return;

    const a = std.testing.allocator;
    var rng = test_operands.Rng.init(0x1895_0001);
    const N = 24;
    const NB = 2;
    const K = NB * 256;
    var wp: [N * K / 2]u8 = undefined;
    var ms: [N * NB]u64 = undefined;
    var ws: [NB * N]f32 = undefined;
    const x = try a.alloc(f32, K);
    defer a.free(x);
    for (x) |*v| v.* = rngUniform(&rng, -2.0, 2.0);
    var want: [N]f64 = @splat(0);
    var power: [N]f64 = @splat(0);
    const block = qf.QuantFormat.hint4l_g16_h256.blockBytes();
    for (0..N) |n| {
        var row: [K]f32 = undefined;
        for (&row, x) |*w, xv| {
            // Every row has its own part of x, so the products are far from zero.
            w.* = rngUniform(&rng, -1.0, 1.0) + xv * (0.2 + 0.02 * @as(f32, @floatFromInt(n)));
            want[n] += @as(f64, w.*) * xv;
            power[n] += @as(f64, w.*) * w.*;
        }
        var bytes: [NB * 264]u8 = undefined;
        _ = try qf.quantizeRow(.hint4l_g16_h256, &row, &bytes);
        for (0..NB) |b| {
            const blk = bytes[b * block ..][0..block];
            @memcpy(wp[n * K / 2 + b * 128 ..][0..128], blk[0..128]);
            ms[n * NB + b] = std.mem.readInt(u64, blk[128..136], .little);
            ws[b * N + n] = @bitCast(std.mem.readInt(u32, blk[block - 4 ..][0..4], .little));
        }
    }
    // The served input: sign, then FWHT, for each 256 values.
    var x_rot: [K]u16 = undefined;
    for (0..NB) |b| {
        var seg: [256]f32 = undefined;
        for (&seg, 0..) |*s, k| s.* = x[b * 256 + k] * fusion_graphs.splitmix64Sign(b * 256 + k);
        qf.fwht256(&seg);
        for (seg, 0..) |s, k| x_rot[b * 256 + k] = qs.f32ToBf16(s);
    }

    var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1895_0002 });
    defer case.deinit();
    try allowUnitDims(&case, 1);
    const op_x = try case.input("x_rot", .bfloat16, &.{ 1, K }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &x_rot } });
    const op_wp = try case.input("w_packed", .uint8, &.{ N, K / 2 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = &wp } });
    const op_ms = try case.input("mscales", .uint64, &.{ N, NB }, .{ .layout = .packed_no_contract, .set = .{ .literal_u64 = &ms } });
    const op_ws = try case.input("w_s", .float32, &.{ NB, N }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &ws } });
    const op_y = try case.output("y", .bfloat16, &.{N}, .{ .layout = .packed_no_contract });
    const pso = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_math_mode,
    });
    const slots = g.graph_nax_int8_gemv_hint4l_g16_m1_bf16.single;
    const p: g.NaxInt8GemvParams = .{ .m_dim = 1, .n_dim = N, .k_dim = K };
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
    try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(slots, "x_rot"));
    try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(slots, "w_packed"));
    try enc.setTensorReadOnly(op_ms.tensor, fusionBufSlot(slots, "mscales"));
    try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(slots, "w_s"));
    try enc.setTensor(op_y.tensor, fusionBufSlot(slots, "y_out"));
    try enc.setValue(g.NaxInt8GemvParams, &p, fusionParamsSlot(slots));
    try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ (N + 7) / 8, 1, 1 }, .{ 128, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();

    // 4-bit weights are about 7 % off (rms). Four times that, on the scale of |x| |w|/sqrt(K), is the limit.
    var x_power: f64 = 0;
    for (x) |v| x_power += @as(f64, v) * v;
    for (try op_y.logical(u16), want, power, 0..) |bits, w, pw, n| {
        const limit = 4 * 0.07 * @sqrt(x_power * pw / K);
        const got: f64 = qs.bf16ToF32(bits);
        errdefer std.debug.print("row {d}: got {d:.3}, want {d:.3} +- {d:.3}\n", .{ n, got, w, limit });
        try std.testing.expect(@abs(got - w) <= limit);
        try std.testing.expect(@abs(w) > 3 * limit);
    }
    try markChecked(op_y);
    try case.finish();
}

test "gpu: nax_int8 typed runtime dispatch and live Metal PSO occupancy-floor gate (all 7 graphs)" {
    const nax_int8 = @import("quickgroup_nax_int8");
    const disp = nax_int8.dispatch;

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 typed runtime dispatch")) return;

    // 1. Live Metal PSO occupancy-floor gate across ALL 7 supported composable nax_int8 graphs.
    try std.testing.expectEqual(@as(usize, 7), disp.SUPPORTED_COMPOSITIONS.len);
    for (disp.SUPPORTED_COMPOSITIONS) |sel| {
        const compiled = disp.compileAndValidatePipeline(ctx.dev, &ctx.pipelines, sel) catch |err| {
            std.debug.print("[quicksilver] nax_int8 dispatch compile/occupancy error ({s}): {s}\n", .{ sel.kernel_symbol, qs.lastError() });
            return err;
        };
        const static_tg_bytes = compiled.metrics.static_tg_memory_bytes orelse return error.OccupancyFloorFailed;
        try std.testing.expectEqual(@as(u32, 32), compiled.metrics.thread_execution_width);
        try std.testing.expect(compiled.metrics.max_total_threads_per_threadgroup >= sel.occupancy.required_tg_threads);
        try std.testing.expect(static_tg_bytes <= disp.MAX_STATIC_TG_SRAM_BYTES);
        try std.testing.expect(static_tg_bytes > 0);
        if (sel.core_kind == .dense_gemm and sel.uses_tgp_staging) {
            try std.testing.expectEqual(@as(u32, 14336), static_tg_bytes);
        }
    }

    const a = std.testing.allocator;
    var rng = test_operands.Rng.init(0xD15A_2525_4E19);

    // 2. Dense NaxMatmulCore typed dispatch (all 5 dense graphs): parity + determinism vs f64 ref.
    {
        const M: usize = 37;
        const N: usize = 71;
        const K: usize = 512;
        const NB: usize = K / 256;

        const xq = try a.alloc(i8, M * K);
        defer a.free(xq);
        const xs = try a.alloc(f32, NB * M);
        defer a.free(xs);
        const xbf = try a.alloc(u16, M * K);
        defer a.free(xbf);
        const wq = try a.alloc(i8, N * K);
        defer a.free(wq);
        const ws = try a.alloc(f32, NB * N);
        defer a.free(ws);
        const bias_h = try a.alloc(u16, N);
        defer a.free(bias_h);
        const res_h = try a.alloc(u16, M * N);
        defer a.free(res_h);
        const h4p = try a.alloc(u8, N * (K / 2));
        defer a.free(h4p);
        const ms64 = try a.alloc(u64, N * NB);
        defer a.free(ms64);
        const h4_unpacked = try a.alloc(i8, N * K);
        defer a.free(h4_unpacked);

        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
        for (xs) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
        for (xbf) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -2.0, 2.0));
        for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
        for (ws) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
        for (bias_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -3.0, 3.0));
        for (res_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -3.0, 3.0));
        for (h4p) |*v| v.* = rngByte(&rng);
        for (ms64) |*v| {
            var m64: u64 = 0;
            for (0..16) |g16| m64 |= (@as(u64, rngByte(&rng) & 0xF)) << @intCast(g16 * 4);
            v.* = m64;
        }
        unpackHint4lG16Host(h4p, ms64, N, K, h4_unpacked);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x180A_0010 });
        defer case.deinit();
        const op_xq = try case.input("x_q", .int8, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i8 = xq },
        });
        const op_xs = try case.input("x_s", .float32, &.{ @intCast(NB), @intCast(M) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs },
        });
        const op_xbf = try case.input("x_bf16", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = xbf },
        });
        const op_wq = try case.input("w_q", .int8, &.{ @intCast(N), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i8 = wq },
        });
        const op_ws = try case.input("w_s", .float32, &.{ @intCast(NB), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = ws },
        });
        const op_bias = try case.input("bias", .bfloat16, &.{@intCast(N)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = bias_h },
        });
        const op_res = try case.input("res", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = res_h },
        });
        const op_h4p = try case.input("w_h4p", .uint8, &.{ @intCast(N), @intCast(K / 2) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = h4p },
        });
        const op_ms64 = try case.input("ms64", .uint64, &.{ @intCast(N), @intCast(NB) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u64 = ms64 },
        });

        const op_y_b256 = try case.output("y_b256", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_bias = try case.output("y_bias", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_w8a16 = try case.output("y_w8a16", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_h4l = try case.output("y_h4l", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_h4l_res = try case.output("y_h4l_res", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        const act_i8: disp.ActivationSpec = .{ .int8_b256f = .{ .q = op_xq.tensor, .scales = op_xs.tensor } };
        const act_bf: disp.ActivationSpec = .{ .bf16 = .{ .data = op_xbf.tensor } };
        const w_b256: disp.WeightSpec = .{ .b256f = .{ .qweight = op_wq.tensor, .scales = op_ws.tensor } };
        const w_w8a16: disp.WeightSpec = .{ .w8a16_b256f = .{ .qweight = op_wq.tensor, .scales = op_ws.tensor } };
        const w_h4l: disp.WeightSpec = .{ .hint4l_g16_h256 = .{ .packed_nibbles = op_h4p.tensor, .mscales = op_ms64.tensor, .scales = op_ws.tensor } };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, act_i8, w_b256, .none, op_y_b256.tensor);
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, act_i8, w_b256, .{ .bias_add = .{ .bias = op_bias.tensor } }, op_y_bias.tensor);
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, act_bf, w_w8a16, .none, op_y_w8a16.tensor);
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, act_i8, w_h4l, .none, op_y_h4l.tensor);
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, act_i8, w_h4l, .{ .residual_add = .{ .residual = op_res.tensor } }, op_y_h4l_res.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        const g_b256 = try op_y_b256.logical(u16);
        const g_bias = try op_y_bias.logical(u16);
        const g_w8a16 = try op_y_w8a16.logical(u16);
        const g_h4l = try op_y_h4l.logical(u16);
        const g_h4l_res = try op_y_h4l_res.logical(u16);

        for (0..M) |m| {
            for (0..N) |n| {
                var acc_b256: f64 = 0.0;
                var acc_w8a16: f64 = 0.0;
                var acc_h4l: f64 = 0.0;
                for (0..NB) |blk| {
                    var d_i8: i32 = 0;
                    var d_h4l: i32 = 0;
                    var d_bf: f64 = 0.0;
                    for (0..256) |j| {
                        const k_abs = blk * 256 + j;
                        const xi: i32 = xq[m * K + k_abs];
                        d_i8 += xi * @as(i32, wq[n * K + k_abs]);
                        d_h4l += xi * @as(i32, h4_unpacked[n * K + k_abs]);
                        d_bf += @as(f64, qs.bf16ToF32(xbf[m * K + k_abs])) * @as(f64, @floatFromInt(wq[n * K + k_abs]));
                    }
                    const s_x: f64 = xs[blk * M + m];
                    const s_w: f64 = ws[blk * N + n];
                    acc_b256 += @as(f64, @floatFromInt(d_i8)) * s_x * s_w;
                    acc_h4l += @as(f64, @floatFromInt(d_h4l)) * s_x * s_w;
                    acc_w8a16 += d_bf * s_w;
                }
                const idx = m * N + n;
                try std.testing.expect(bf16UlpDiff(g_b256[idx], qs.f32ToBf16(@floatCast(acc_b256))) <= 1);
                try std.testing.expect(bf16UlpDiff(g_bias[idx], qs.f32ToBf16(@floatCast(acc_b256 + @as(f64, qs.bf16ToF32(bias_h[n]))))) <= 1);
                try std.testing.expect(bf16UlpDiff(g_w8a16[idx], qs.f32ToBf16(@floatCast(acc_w8a16))) <= 1);
                try std.testing.expect(bf16UlpDiff(g_h4l[idx], qs.f32ToBf16(@floatCast(acc_h4l))) <= 1);
                try std.testing.expect(bf16UlpDiff(g_h4l_res[idx], qs.f32ToBf16(@floatCast(acc_h4l + @as(f64, qs.bf16ToF32(res_h[idx]))))) <= 1);
            }
        }
        try markChecked(op_y_b256);
        try markChecked(op_y_bias);
        try markChecked(op_y_w8a16);
        try markChecked(op_y_h4l);
        try markChecked(op_y_h4l_res);
        try case.finish();
    }

    // 3. Wave-31B GEMV typed dispatch (HINT4L_G16 M=1 + residual, M=3 tiled over gid.y).
    {
        const M: usize = 3;
        const N: usize = 71;
        const K: usize = 768;
        const NB: usize = K / 256;

        const xh = try a.alloc(u16, M * K);
        defer a.free(xh);
        const h4p = try a.alloc(u8, N * (K / 2));
        defer a.free(h4p);
        const ms64 = try a.alloc(u64, N * NB);
        defer a.free(ms64);
        const ws = try a.alloc(f32, NB * N);
        defer a.free(ws);
        const res_h = try a.alloc(u16, M * N);
        defer a.free(res_h);

        for (xh) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -2.0, 2.0));
        for (h4p) |*v| v.* = rngByte(&rng);
        for (ms64) |*v| {
            var m64: u64 = 0;
            for (0..16) |g16| m64 |= (@as(u64, rngByte(&rng) & 0xF)) << @intCast(g16 * 4);
            v.* = m64;
        }
        for (ws) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
        for (res_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -3.0, 3.0));

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x180A_0030 });
        defer case.deinit();
        const op_x = try case.input("x_m1", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = xh },
        });
        const op_h4p = try case.input("w_h4p", .uint8, &.{ @intCast(N), @intCast(K / 2) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = h4p },
        });
        const op_ms64 = try case.input("ms64", .uint64, &.{ @intCast(N), @intCast(NB) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u64 = ms64 },
        });
        const op_ws = try case.input("w_s", .float32, &.{ @intCast(NB), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = ws },
        });
        const op_res = try case.input("res", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = res_h },
        });
        const op_y_h4l = try case.output("y_h4l", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_h4l_res = try case.output("y_h4l_res", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        const gw_h4l: disp.WeightSpec = .{ .hint4l_g16_h256 = .{ .packed_nibbles = op_h4p.tensor, .mscales = op_ms64.tensor, .scales = op_ws.tensor } };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const rg = try disp.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .m1, .{ .data = op_x.tensor }, gw_h4l, .none, op_y_h4l.tensor);
        _ = try disp.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .m1, .{ .data = op_x.tensor }, gw_h4l, .{ .residual_add = .{ .residual = op_res.tensor } }, op_y_h4l_res.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual([3]u32{ 9, 3, 1 }, rg.plan.grid);

        const g_h4l = try op_y_h4l.logical(u16);
        const g_h4l_res = try op_y_h4l_res.logical(u16);
        for (0..M) |m| {
            for (0..N) |n| {
                var acc_h4l: f64 = 0.0;
                for (0..NB) |blk| {
                    const m64 = ms64[n * NB + blk];
                    var dl: f64 = 0.0;
                    for (0..256) |j| {
                        const k_abs = blk * 256 + j;
                        const xf: f64 = qs.bf16ToF32(xh[m * K + k_abs]);
                        const byte = h4p[n * (K / 2) + (k_abs >> 1)];
                        const nib: usize = if ((k_abs & 1) != 0) (byte >> 4) else (byte & 0xF);
                        const mg16: usize = @intCast((m64 >> @intCast((j >> 4) * 4)) & 0xF);
                        dl += xf * @as(f64, @floatFromInt(HINT4_LUT_G16[(mg16 << 4) | nib]));
                    }
                    acc_h4l += dl * @as(f64, ws[blk * N + n]);
                }
                const idx = m * N + n;
                try std.testing.expect(bf16UlpDiff(g_h4l[idx], qs.f32ToBf16(@floatCast(acc_h4l))) <= 1);
                try std.testing.expect(bf16UlpDiff(g_h4l_res[idx], qs.f32ToBf16(@floatCast(acc_h4l + @as(f64, qs.bf16ToF32(res_h[idx]))))) <= 1);
            }
        }
        try markChecked(op_y_h4l);
        try markChecked(op_y_h4l_res);
        try case.finish();
    }

    // 4. Fail-closed runtime refusal checks on live encoder across dense and GEMV.
    {
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x180A_0040 });
        defer case.deinit();
        try allowUnitDims(&case, 1);
        const op_xq_bad = try case.input("x_q_bad", .int8, &.{ 16, 128 }, .{ .layout = .packed_no_contract });
        const op_xs = try case.input("x_s", .float32, &.{ 1, 16 }, .{ .layout = .packed_no_contract });
        const op_xrot = try case.input("x_rot", .bfloat16, &.{ 16, 256 }, .{ .layout = .packed_no_contract });
        const op_wq = try case.input("w_q", .int8, &.{ 64, 256 }, .{ .layout = .packed_no_contract });
        const op_ws = try case.input("w_s", .float32, &.{ 1, 64 }, .{ .layout = .packed_no_contract });
        const op_bias = try case.input("bias", .bfloat16, &.{64}, .{ .layout = .packed_no_contract });
        const op_y = try case.output("y_out", .bfloat16, &.{ 16, 64 }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(
            error.InvalidDType,
            disp.encode(ctx.dev, &ctx.pipelines, &enc, .{ .bf16 = .{ .data = op_xrot.tensor } }, .{ .b256f = .{ .qweight = op_wq.tensor, .scales = op_ws.tensor } }, .none, op_y.tensor),
        );
        try std.testing.expectError(
            error.InvalidShape,
            disp.encode(ctx.dev, &ctx.pipelines, &enc, .{ .int8_b256f = .{ .q = op_xq_bad.tensor, .scales = op_xs.tensor } }, .{ .b256f = .{ .qweight = op_wq.tensor, .scales = op_ws.tensor } }, .none, op_y.tensor),
        );
        try std.testing.expectError(
            error.UnsupportedComposition,
            disp.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .m1, .{ .data = op_xrot.tensor }, .{ .b256f = .{ .qweight = op_wq.tensor, .scales = op_ws.tensor } }, .{ .bias_add = .{ .bias = op_bias.tensor } }, op_y.tensor),
        );
        enc.end();
        cb.release();
        try markChecked(op_y);
        try case.finish();
    }
}
