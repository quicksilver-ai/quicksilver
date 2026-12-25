//! quickgroup-nax-int8 Metal 4.0 NAX GPU parity tests.
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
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

test "gpu: nax_int8 swappable in-TGP HINT4L_G16 loader bit-exact vs 2-pass unpack + INT8 NAX GEMM" {
    const g = @import("quickgroup_nax_int8").graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 HINT4L_G16 GPU parity")) return;

    const pso_unpack = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.qwen4_moe19_unpack_hint4l_g16_v4_3_metal_fn,
        .msl_source = fusion_gen.qwen4_moe19_unpack_hint4l_g16_v4_3_metal_msl,
        .math_mode = fusion_gen.qwen4_moe19_unpack_hint4l_g16_v4_3_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] HINT4L unpack compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_ref_gemm = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_b256f_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_b256f_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_b256f_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX b256f ref compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_hint4l = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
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
    const unpack_root = @import("quickgroup_fusion").graphs.graph_qwen4_moe19_unpack_hint4l_g16_v4_3.single;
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
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
        for (wp) |*v| v.* = rngByte(&rng);
        for (ms) |*v| v.* = rngU64(&rng);
        for (xs) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
        for (ws) |*v| v.* = rngUniform(&rng, 0.002, 0.04);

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
        const op_wu = try case.output("w_unpacked", .int8, &.{ @intCast(N), @intCast(K) }, .{ .layout = .packed_no_contract });
        const op_y_ref = try case.output("y_ref", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_tgp = try case.output("y_tgp", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_det = try case.output("y_det", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        // Pass 1: 2-pass DRAM reference (HINT4L unpack -> INT8 NAX GEMM).
        {
            const total_chunks16: u32 = @intCast(N * (K / 16));
            const unpack_tgs: u32 = (total_chunks16 + (256 * 32 - 1)) / (256 * 32);
            const p_unpack: @import("quickgroup_fusion").graphs.Qwen4Moe19UnpackHint4lG16V43Params = .{ .total_chunks16 = total_chunks16 };
            const p_ref: g.NaxGemmI8B256fBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_unpack);
            try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(unpack_root, "w_packed"));
            try enc.setTensorReadOnly(op_ms.tensor, fusionBufSlot(unpack_root, "mscales"));
            try enc.setTensor(op_wu.tensor, fusionBufSlot(unpack_root, "q_out"));
            try enc.setValue(@import("quickgroup_fusion").graphs.Qwen4Moe19UnpackHint4lG16V43Params, &p_unpack, fusionParamsSlot(unpack_root));
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ unpack_tgs, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            var cb2 = try ctx.beginCommandBuffer(true);
            var enc2 = try cb2.beginCompute();
            try enc2.bindPipeline(qs.op_contract.mintTestTicket(), pso_ref_gemm);
            try enc2.setTensorReadOnly(op_xq.tensor, fusionBufSlot(ref_root, "x_q"));
            try enc2.setTensorReadOnly(op_wu.tensor, fusionBufSlot(ref_root, "w_q"));
            try enc2.setTensorReadOnly(op_xs.tensor, fusionBufSlot(ref_root, "x_s"));
            try enc2.setTensorReadOnly(op_ws.tensor, fusionBufSlot(ref_root, "w_s"));
            try enc2.setTensor(op_y_ref.tensor, fusionBufSlot(ref_root, "y_out"));
            try enc2.setValue(g.NaxGemmI8B256fBf16Params, &p_ref, fusionParamsSlot(ref_root));
            const ref_tiles = ((M + 63) / 64) * ((N + 127) / 128);
            try enc2.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast(ref_tiles), 1, 1 }, .{ 256, 1, 1 });
            enc2.end();
            _ = try cb2.commitAndWait();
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
        try markChecked(op_wu);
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

test "gpu: nax_int8 swappable in-TGP HINT8_H256 packed loader bit-exact vs unpacked INT8 NAX GEMM" {
    const g = @import("quickgroup_nax_int8").graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 HINT8_H256 GPU parity")) return;

    const pso_ref_gemm = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_b256f_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_b256f_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_b256f_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX b256f ref compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_hint8 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_int8_gemm_hint8_packed_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_gemm_hint8_packed_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_gemm_hint8_packed_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX HINT8_H256 compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    try std.testing.expectEqual(@as(u32, 32), pso_hint8.simd_width);
    try std.testing.expect(pso_hint8.max_tg_threads >= 128);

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
    var rng = test_operands.Rng.init(0x8256_C0DE);
    const ref_root = g.graph_nax_gemm_i8_b256f_bf16.single;
    const hint8_root = g.graph_nax_int8_gemm_hint8_packed_bf16.single;

    for (shapes, 0..) |sh, si| {
        const M = sh.m;
        const N = sh.n;
        const K = sh.k;
        const NB = K / 256;
        const packed_bytes = N * NB * 260;

        const xq = try a.alloc(i8, M * K);
        defer a.free(xq);
        const wq = try a.alloc(i8, N * K);
        defer a.free(wq);
        const xs = try a.alloc(f32, NB * M);
        defer a.free(xs);
        const ws = try a.alloc(f32, NB * N);
        defer a.free(ws);
        const wp = try a.alloc(u8, packed_bytes);
        defer a.free(wp);
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
        for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
        for (xs) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
        for (ws) |*v| v.* = rngUniform(&rng, 0.002, 0.04);

        // Pack into 260-byte HINT8_H256 blocks: [N, K/256] x (256B i8 + 4B LE f32 scale).
        for (0..N) |n| {
            for (0..NB) |blk| {
                const off = (n * NB + blk) * 260;
                const src_q = wq[n * K + blk * 256 .. n * K + (blk + 1) * 256];
                for (0..256) |kk| {
                    wp[off + kk] = @bitCast(src_q[kk]);
                }
                const s_bits: u32 = @bitCast(ws[blk * N + n]);
                std.mem.writeInt(u32, wp[off + 256 ..][0..4], s_bits, .little);
            }
        }

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1802_0000 + @as(u64, si) });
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
        const op_wp = try case.input("w_packed", .int8, &.{@intCast(packed_bytes)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i8 = @ptrCast(wp) },
        });
        const op_y_ref = try case.output("y_ref", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_tgp = try case.output("y_tgp", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_det = try case.output("y_det", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        // Reference: unpacked INT8 NAX GEMM.
        {
            const p_ref: g.NaxGemmI8B256fBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
            const ref_tiles = ((M + 63) / 64) * ((N + 127) / 128);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_ref_gemm);
            try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(ref_root, "x_q"));
            try enc.setTensorReadOnly(op_wq.tensor, fusionBufSlot(ref_root, "w_q"));
            try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(ref_root, "x_s"));
            try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(ref_root, "w_s"));
            try enc.setTensor(op_y_ref.tensor, fusionBufSlot(ref_root, "y_out"));
            try enc.setValue(g.NaxGemmI8B256fBf16Params, &p_ref, fusionParamsSlot(ref_root));
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast(ref_tiles), 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        // Swappable in-TGP HINT8_H256 packed loader (run twice for determinism).
        {
            const p_tgp: g.NaxInt8GemmHint8PackedBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
            const tgp_tiles = ((M + 63) / 64) * ((N + 63) / 64);

            for ([_]qs.Tensor{ op_y_tgp.tensor, op_y_det.tensor }) |dst_y| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_hint8);
                try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(hint8_root, "x_q"));
                try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(hint8_root, "w_packed"));
                try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(hint8_root, "x_s"));
                try enc.setTensor(dst_y, fusionBufSlot(hint8_root, "y_out"));
                try enc.setValue(g.NaxInt8GemmHint8PackedBf16Params, &p_tgp, fusionParamsSlot(hint8_root));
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
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1802_00FF });
        defer case.deinit();
        try allowUnitDims(&case, 1);
        const op_xq = try case.input("x_q", .int8, &.{256}, .{ .layout = .packed_no_contract });
        const op_wp = try case.input("w_packed", .int8, &.{260}, .{ .layout = .packed_no_contract });
        const op_xs = try case.input("x_s", .float32, &.{1}, .{ .layout = .packed_no_contract });
        const op_y = try case.output("y_out", .bfloat16, &.{64}, .{ .layout = .packed_no_contract });

        const sentinel: u16 = qs.f32ToBf16(-77.0);
        for ([_]g.NaxInt8GemmHint8PackedBf16Params{
            .{ .m_dim = 0, .n_dim = 64, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 0, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 64, .k_dim = 0 },
        }) |empty_p| {
            @memset(liveSlice(op_y, u16), sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_hint8);
            try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(hint8_root, "x_q"));
            try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(hint8_root, "w_packed"));
            try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(hint8_root, "x_s"));
            try enc.setTensor(op_y.tensor, fusionBufSlot(hint8_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmHint8PackedBf16Params, &empty_p, fusionParamsSlot(hint8_root));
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

fn bf16Ordered(bits: u16) i32 {
    const b: i32 = @intCast(bits);
    return if ((bits & 0x8000) != 0) -(b & 0x7fff) else b;
}

fn bf16UlpDiff(a: u16, b: u16) u32 {
    const da = bf16Ordered(a);
    const db = bf16Ordered(b);
    return @intCast(@abs(da - db));
}

test "gpu: nax_int8 native INT8 GGUF Q8_0 (FG=32) loader vs f64 reference" {
    const g = @import("quickgroup_nax_int8").graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 GGUF Q8_0 GPU parity")) return;

    const pso_q80 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_int8_gemm_q8_0_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_gemm_q8_0_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_gemm_q8_0_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX Q8_0 compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    try std.testing.expectEqual(@as(u32, 32), pso_q80.simd_width);
    try std.testing.expect(pso_q80.max_tg_threads >= 128);

    const Shape = struct { m: usize, n: usize, k: usize };
    const shapes = [_]Shape{
        .{ .m = 64, .n = 128, .k = 256 }, // aligned (NB=8 > SG_B=4)
        .{ .m = 37, .n = 71, .k = 128 }, // unaligned M and N (NB=4 == SG_B)
        .{ .m = 1, .n = 64, .k = 256 }, // narrow M=1
        .{ .m = 64, .n = 64, .k = 512 }, // multi-chunk K (NB=16)
        .{ .m = 19, .n = 33, .k = 96 }, // odd NB=3 < SG_B=4
        .{ .m = 129, .n = 71, .k = 256 }, // multi-tile M > 64 (m0 > 0) + unaligned N
        .{ .m = 200, .n = 130, .k = 512 }, // multi-tile M > 64 (m0 > 0) + multi-chunk K (NB=16)
    };

    const a = std.testing.allocator;
    var rng = test_operands.Rng.init(0x0080_3412);
    const q80_root = g.graph_nax_int8_gemm_q8_0_bf16.single;

    for (shapes, 0..) |sh, si| {
        const M = sh.m;
        const N = sh.n;
        const K = sh.k;
        const NB = K / 32;
        const packed_bytes = N * NB * 34;

        const xq = try a.alloc(i8, M * K);
        defer a.free(xq);
        const wp = try a.alloc(u8, packed_bytes);
        defer a.free(wp);
        const xs = try a.alloc(f32, M * NB);
        defer a.free(xs);
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
        for (xs) |*v| v.* = rngUniform(&rng, 0.002, 0.04);

        const dw_host = try a.alloc(f16, N * NB);
        defer a.free(dw_host);
        const wq_host = try a.alloc(i8, N * K);
        defer a.free(wq_host);

        for (0..N) |n| {
            for (0..NB) |grp| {
                const d_f16: f16 = @floatCast(rngUniform(&rng, 0.002, 0.04));
                dw_host[n * NB + grp] = d_f16;
                const d_bits: u16 = @bitCast(d_f16);
                const off = (n * NB + grp) * 34;
                std.mem.writeInt(u16, wp[off..][0..2], d_bits, .little);
                for (0..32) |j| {
                    const qv: i8 = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
                    wq_host[n * K + grp * 32 + j] = qv;
                    wp[off + 2 + j] = @bitCast(qv);
                }
            }
        }

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1803_0000 + @as(u64, si) });
        defer case.deinit();
        try allowUnitDims(&case, @as(usize, @intFromBool(M == 1)) + @as(usize, @intFromBool(NB == 1)));
        const op_xq = try case.input("x_q", .int8, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i8 = xq },
        });
        const op_wp = try case.input("w_packed", .int8, &.{@intCast(packed_bytes)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i8 = @ptrCast(wp) },
        });
        const op_xs = try case.input("x_scale", .float32, &.{ @intCast(M), @intCast(NB) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs },
        });
        const op_y = try case.output("y_out", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_det = try case.output("y_det", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        const p_q80: g.NaxInt8GemmQ80Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const tgp_tiles = ((M + 63) / 64) * ((N + 63) / 64);

        for ([_]qs.Tensor{ op_y.tensor, op_det.tensor }) |dst_y| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_q80);
            try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(q80_root, "x_q"));
            try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(q80_root, "w_packed"));
            try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(q80_root, "x_scale"));
            try enc.setTensor(dst_y, fusionBufSlot(q80_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmQ80Bf16Params, &p_q80, fusionParamsSlot(q80_root));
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
                    const x_base = m * K + grp * 32;
                    const w_base = n * K + grp * 32;
                    for (0..32) |j| {
                        dot_i32 += @as(i32, xq[x_base + j]) * @as(i32, wq_host[w_base + j]);
                    }
                    const x_s_f64: f64 = @floatCast(xs[m * NB + grp]);
                    const w_s_f64: f64 = @floatCast(dw_host[n * NB + grp]);
                    acc_f64 += x_s_f64 * w_s_f64 * @as(f64, @floatFromInt(dot_i32));
                }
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

    // Empty-shape safety: M=0, N=0, K=0 must early-return without touching output.
    {
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1803_00FF });
        defer case.deinit();
        try allowUnitDims(&case, 1);
        const op_xq = try case.input("x_q", .int8, &.{32}, .{ .layout = .packed_no_contract });
        const op_wp = try case.input("w_packed", .int8, &.{34}, .{ .layout = .packed_no_contract });
        const op_xs = try case.input("x_scale", .float32, &.{1}, .{ .layout = .packed_no_contract });
        const op_y = try case.output("y_out", .bfloat16, &.{64}, .{ .layout = .packed_no_contract });

        const sentinel: u16 = qs.f32ToBf16(-77.0);
        for ([_]g.NaxInt8GemmQ80Bf16Params{
            .{ .m_dim = 0, .n_dim = 64, .k_dim = 128 },
            .{ .m_dim = 64, .n_dim = 0, .k_dim = 128 },
            .{ .m_dim = 64, .n_dim = 64, .k_dim = 0 },
        }) |empty_p| {
            @memset(liveSlice(op_y, u16), sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_q80);
            try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(q80_root, "x_q"));
            try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(q80_root, "w_packed"));
            try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(q80_root, "x_scale"));
            try enc.setTensor(op_y.tensor, fusionBufSlot(q80_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmQ80Bf16Params, &empty_p, fusionParamsSlot(q80_root));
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

    const pso_unpack = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.qwen4_moe19_unpack_hint4l_g16_v4_3_metal_fn,
        .msl_source = fusion_gen.qwen4_moe19_unpack_hint4l_g16_v4_3_metal_msl,
        .math_mode = fusion_gen.qwen4_moe19_unpack_hint4l_g16_v4_3_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] HINT4L unpack compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_res = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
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
    const unpack_root = @import("quickgroup_fusion").graphs.graph_qwen4_moe19_unpack_hint4l_g16_v4_3.single;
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
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
        for (wp) |*v| v.* = rngByte(&rng);
        for (ms) |*v| v.* = rngU64(&rng);
        for (xs) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
        for (ws) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
        for (res_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -4.0, 4.0));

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
        const op_wu = try case.output("w_unpacked", .int8, &.{ @intCast(N), @intCast(K) }, .{ .layout = .packed_no_contract });
        const op_y = try case.output("y_out", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_det = try case.output("y_det", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        // Unpack HINT4L_G16 weights once for CPU f64 reference calculation.
        {
            const total_chunks16: u32 = @intCast(N * (K / 16));
            const unpack_tgs: u32 = (total_chunks16 + (256 * 32 - 1)) / (256 * 32);
            const p_unpack: @import("quickgroup_fusion").graphs.Qwen4Moe19UnpackHint4lG16V43Params = .{ .total_chunks16 = total_chunks16 };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_unpack);
            try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(unpack_root, "w_packed"));
            try enc.setTensorReadOnly(op_ms.tensor, fusionBufSlot(unpack_root, "mscales"));
            try enc.setTensor(op_wu.tensor, fusionBufSlot(unpack_root, "q_out"));
            try enc.setValue(@import("quickgroup_fusion").graphs.Qwen4Moe19UnpackHint4lG16V43Params, &p_unpack, fusionParamsSlot(unpack_root));
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ unpack_tgs, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        // Run fused HINT4L_G16 + ResidualAdd epilogue twice for determinism.
        {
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
        }

        const wq = try op_wu.logical(i8);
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
        try markChecked(op_wu);
        try markChecked(op_y);
        try markChecked(op_det);
        try case.finish();
    }

    // Empty-shape safety: M=0, N=0, K=0 must early-return without touching output.
    {
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1804_00FF });
        defer case.deinit();
        try allowUnitDims(&case, 1);
        const op_xq = try case.input("x_q", .int8, &.{256}, .{ .layout = .packed_no_contract });
        const op_wp = try case.input("w_packed", .uint8, &.{128}, .{ .layout = .packed_no_contract });
        const op_ms = try case.input("mscales", .uint64, &.{1}, .{ .layout = .packed_no_contract });
        const op_xs = try case.input("x_s", .float32, &.{1}, .{ .layout = .packed_no_contract });
        const op_ws = try case.input("w_s", .float32, &.{1}, .{ .layout = .packed_no_contract });
        const op_res = try case.input("residual", .bfloat16, &.{64}, .{ .layout = .packed_no_contract });
        const op_y = try case.output("y_out", .bfloat16, &.{64}, .{ .layout = .packed_no_contract });

        const sentinel: u16 = qs.f32ToBf16(-77.0);
        for ([_]g.NaxInt8GemmHint4lG16ResidualBf16Params{
            .{ .m_dim = 0, .n_dim = 64, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 0, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 64, .k_dim = 0 },
        }) |empty_p| {
            @memset(liveSlice(op_y, u16), sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_res);
            try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(res_root, "x_q"));
            try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(res_root, "w_packed"));
            try enc.setTensorReadOnly(op_ms.tensor, fusionBufSlot(res_root, "mscales"));
            try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(res_root, "x_s"));
            try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(res_root, "w_s"));
            try enc.setTensorReadOnly(op_res.tensor, fusionBufSlot(res_root, "residual"));
            try enc.setTensor(op_y.tensor, fusionBufSlot(res_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmHint4lG16ResidualBf16Params, &empty_p, fusionParamsSlot(res_root));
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

test "gpu: nax_int8 swappable bias-add epilogue on direct B256f vs f64 reference" {
    const g = @import("quickgroup_nax_int8").graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 B256f bias GPU parity")) return;

    const pso_bias = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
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

    // Empty-shape safety: M=0, N=0, K=0 must early-return without touching output.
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

const HINT4_LUT_G32 = [256]i8{
    -56,  -42, -33, -26, -19, -13, -8,  -3, 3, 8,  13, 19, 26, 33, 42, 56,
    -61,  -46, -36, -28, -21, -15, -9,  -3, 3, 9,  15, 21, 28, 36, 46, 61,
    -65,  -49, -39, -30, -23, -16, -9,  -3, 3, 9,  16, 23, 30, 39, 49, 65,
    -70,  -53, -42, -32, -24, -17, -10, -3, 3, 10, 17, 24, 32, 42, 53, 70,
    -74,  -57, -44, -34, -26, -18, -11, -4, 4, 11, 18, 26, 34, 44, 57, 74,
    -80,  -60, -47, -37, -27, -19, -11, -4, 4, 11, 19, 27, 37, 47, 60, 80,
    -82,  -64, -50, -39, -29, -20, -12, -4, 4, 12, 20, 29, 39, 50, 64, 82,
    -89,  -67, -53, -41, -31, -21, -13, -4, 4, 13, 21, 31, 41, 53, 67, 89,
    -92,  -71, -56, -43, -32, -23, -13, -4, 4, 13, 23, 32, 43, 56, 71, 92,
    -98,  -75, -58, -45, -34, -24, -14, -5, 5, 14, 24, 34, 45, 58, 75, 98,
    -103, -78, -61, -47, -36, -25, -15, -5, 5, 15, 25, 36, 47, 61, 78, 103,
    -108, -82, -64, -50, -37, -26, -15, -5, 5, 15, 26, 37, 50, 64, 82, 108,
    -111, -88, -67, -52, -39, -27, -16, -5, 5, 16, 27, 39, 52, 67, 88, 111,
    -127, -83, -68, -54, -41, -28, -17, -6, 6, 17, 28, 41, 54, 68, 83, 127,
    -116, -92, -72, -56, -42, -29, -17, -6, 6, 17, 29, 42, 56, 72, 92, 116,
    -127, -97, -73, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 73, 97, 127,
};

const MXFP4_E2M1_X2_I8 = [16]i8{
    0, 1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

fn mxfp4E8m0HalfF64(e8m0: u8) f64 {
    // Matches `qs_fmt_mxfp4_e8m0_to_sw_x4`: `e8m0 == 0` flushes to 0.0 under Metal FP32 DAZ/FTZ (Ruling (b) / P1).
    if (e8m0 == 0) return 0.0;
    return std.math.ldexp(@as(f64, 0.5), @as(i32, e8m0) - 127);
}

test "gpu: nax_int8 swappable in-TGP HINT4M_G32 loader vs f64 reference" {
    const g = @import("quickgroup_nax_int8").graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 HINT4M_G32 GPU parity")) return;

    const pso = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_int8_gemm_hint4m_g32_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_gemm_hint4m_g32_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_gemm_hint4m_g32_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX HINT4M_G32 compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    try std.testing.expectEqual(@as(u32, 32), pso.simd_width);
    try std.testing.expect(pso.max_tg_threads >= 128);

    const Shape = struct { m: usize, n: usize, k: usize };
    const shapes = [_]Shape{
        .{ .m = 64, .n = 64, .k = 256 },
        .{ .m = 37, .n = 71, .k = 256 },
        .{ .m = 1, .n = 64, .k = 256 },
        .{ .m = 64, .n = 64, .k = 1536 }, // NB=6 > SG_B=4
        .{ .m = 129, .n = 71, .k = 256 }, // non-tile-aligned M > 64 + unaligned N
        .{ .m = 200, .n = 130, .k = 1280 }, // multi-tile M > 64 + NB=5
    };

    const a = std.testing.allocator;
    var rng = test_operands.Rng.init(0x414D_3200);
    const root = g.graph_nax_int8_gemm_hint4m_g32_bf16.single;

    for (shapes, 0..) |sh, si| {
        const M = sh.m;
        const N = sh.n;
        const K = sh.k;
        const NB = K / 256;

        const xq = try a.alloc(i8, M * K);
        defer a.free(xq);
        const wp = try a.alloc(u8, N * (K / 2));
        defer a.free(wp);
        const ms = try a.alloc(u32, N * NB);
        defer a.free(ms);
        const xs = try a.alloc(f32, NB * M);
        defer a.free(xs);
        const ws = try a.alloc(f32, NB * N);
        defer a.free(ws);
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
        for (wp) |*v| v.* = rngByte(&rng);
        for (ms) |*v| {
            var m32: u32 = 0;
            for (0..8) |g32| {
                const nib: u32 = rngByte(&rng) & 0xF;
                m32 |= nib << @intCast(g32 * 4);
            }
            v.* = m32;
        }
        for (xs) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
        for (ws) |*v| v.* = rngUniform(&rng, 0.002, 0.04);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1806_0000 + @as(u64, si) });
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
        const op_ms = try case.input("mscales", .uint32, &.{ @intCast(N), @intCast(NB) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = ms },
        });
        const op_xs = try case.input("x_s", .float32, &.{ @intCast(NB), @intCast(M) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs },
        });
        const op_ws = try case.input("w_s", .float32, &.{ @intCast(NB), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = ws },
        });
        const op_y = try case.output("y_out", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_det = try case.output("y_det", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        const p: g.NaxInt8GemmHint4mG32Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const tiles = ((M + 63) / 64) * ((N + 63) / 64);

        for ([_]qs.Tensor{ op_y.tensor, op_det.tensor }) |dst_y| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
            try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(root, "x_q"));
            try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(root, "w_packed"));
            try enc.setTensorReadOnly(op_ms.tensor, fusionBufSlot(root, "mscales"));
            try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(root, "x_s"));
            try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(root, "w_s"));
            try enc.setTensor(dst_y, fusionBufSlot(root, "y_out"));
            try enc.setValue(g.NaxInt8GemmHint4mG32Bf16Params, &p, fusionParamsSlot(root));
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
                for (0..NB) |blk| {
                    const m32 = ms[n * NB + blk];
                    var dot_i32: i32 = 0;
                    for (0..256) |j| {
                        const k_abs = blk * 256 + j;
                        const byte = wp[n * (K / 2) + (k_abs >> 1)];
                        const nib: usize = if ((k_abs & 1) != 0) (byte >> 4) else (byte & 0xF);
                        const m4: usize = (m32 >> @intCast((j >> 5) * 4)) & 0xF;
                        const wv: i32 = HINT4_LUT_G32[(m4 << 4) | nib];
                        dot_i32 += @as(i32, xq[m * K + k_abs]) * wv;
                    }
                    acc_f64 += @as(f64, xs[blk * M + m]) * @as(f64, ws[blk * N + n]) * @as(f64, @floatFromInt(dot_i32));
                }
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
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1806_00FF });
        defer case.deinit();
        try allowUnitDims(&case, 1);
        const op_xq = try case.input("x_q", .int8, &.{256}, .{ .layout = .packed_no_contract });
        const op_wp = try case.input("w_packed", .uint8, &.{128}, .{ .layout = .packed_no_contract });
        const op_ms = try case.input("mscales", .uint32, &.{1}, .{ .layout = .packed_no_contract });
        const op_xs = try case.input("x_s", .float32, &.{1}, .{ .layout = .packed_no_contract });
        const op_ws = try case.input("w_s", .float32, &.{1}, .{ .layout = .packed_no_contract });
        const op_y = try case.output("y_out", .bfloat16, &.{64}, .{ .layout = .packed_no_contract });

        const sentinel: u16 = qs.f32ToBf16(-41.0);
        for ([_]g.NaxInt8GemmHint4mG32Bf16Params{
            .{ .m_dim = 0, .n_dim = 64, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 0, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 64, .k_dim = 0 },
        }) |empty_p| {
            @memset(liveSlice(op_y, u16), sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
            try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(root, "x_q"));
            try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(root, "w_packed"));
            try enc.setTensorReadOnly(op_ms.tensor, fusionBufSlot(root, "mscales"));
            try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(root, "x_s"));
            try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(root, "w_s"));
            try enc.setTensor(op_y.tensor, fusionBufSlot(root, "y_out"));
            try enc.setValue(g.NaxInt8GemmHint4mG32Bf16Params, &empty_p, fusionParamsSlot(root));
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

test "gpu: nax_int8 vectorized 17B OCP MXFP4->INT8 loader (incl. e8m0=0,1 FTZ & tail u64) vs f64 reference" {
    const g = @import("quickgroup_nax_int8").graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 MXFP4->INT8 GPU parity")) return;

    const pso = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_int8_gemm_mxfp4_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_gemm_mxfp4_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_gemm_mxfp4_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX MXFP4->INT8 compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    try std.testing.expectEqual(@as(u32, 32), pso.simd_width);
    try std.testing.expect(pso.max_tg_threads >= 128);

    const Shape = struct { m: usize, n: usize, k: usize, ftz_test: bool };
    const shapes = [_]Shape{
        .{ .m = 64, .n = 64, .k = 128, .ftz_test = false },
        .{ .m = 37, .n = 71, .k = 64, .ftz_test = false }, // unaligned M/N + odd total_bytes tail
        .{ .m = 1, .n = 64, .k = 64, .ftz_test = false },
        .{ .m = 64, .n = 64, .k = 160, .ftz_test = false }, // NB=5 > SG_B=4 (odd NB tail)
        .{ .m = 129, .n = 71, .k = 64, .ftz_test = false }, // non-tile-aligned M > 64
        .{ .m = 200, .n = 130, .k = 256, .ftz_test = false }, // multi-tile M > 64 + NB=8
        .{ .m = 16, .n = 33, .k = 64, .ftz_test = true }, // explicit e8m0=0 and e8m0=1 FTZ-safe check
    };

    const a = std.testing.allocator;
    var rng = test_operands.Rng.init(0xAF40_17B0);
    const root = g.graph_nax_int8_gemm_mxfp4_bf16.single;

    for (shapes, 0..) |sh, si| {
        const M = sh.m;
        const N = sh.n;
        const K = sh.k;
        const NB = K / 32;
        const packed_bytes = N * NB * 17;

        const xq = try a.alloc(i8, M * K);
        defer a.free(xq);
        const wp = try a.alloc(u8, packed_bytes);
        defer a.free(wp);
        const xs = try a.alloc(f32, M * NB);
        defer a.free(xs);
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
        for (xs) |*v| v.* = if (sh.ftz_test) @as(f32, @floatCast(std.math.ldexp(@as(f64, 1.0), 100))) else rngUniform(&rng, 0.002, 0.04);

        for (0..N) |n| {
            for (0..NB) |grp| {
                const off = (n * NB + grp) * 17;
                for (0..16) |bi| wp[off + bi] = rngByte(&rng);
                wp[off + 16] = if (sh.ftz_test)
                    @as(u8, @intCast((n + grp) & 1)) // e8m0 in {0, 1}
                else
                    @as(u8, 123 + (rngByte(&rng) % 7));
            }
        }

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1807_0000 + @as(u64, si) });
        defer case.deinit();
        try allowUnitDims(&case, @as(usize, @intFromBool(M == 1)) + @as(usize, @intFromBool(NB == 1)));
        const op_xq = try case.input("x_q", .int8, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i8 = xq },
        });
        const op_wp = try case.input("w_packed", .uint8, &.{@intCast(packed_bytes)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = wp },
        });
        const op_xs = try case.input("x_scale", .float32, &.{ @intCast(M), @intCast(NB) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs },
        });
        const op_y = try case.output("y_out", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_det = try case.output("y_det", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        const p: g.NaxInt8GemmMxfp4Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const tiles = ((M + 63) / 64) * ((N + 63) / 64);

        for ([_]qs.Tensor{ op_y.tensor, op_det.tensor }) |dst_y| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
            try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(root, "x_q"));
            try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(root, "w_packed"));
            try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(root, "x_scale"));
            try enc.setTensor(dst_y, fusionBufSlot(root, "y_out"));
            try enc.setValue(g.NaxInt8GemmMxfp4Bf16Params, &p, fusionParamsSlot(root));
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast(tiles), 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const got = try op_y.logical(u16);
        const det = try op_det.logical(u16);
        var max_ulp: u32 = 0;
        var nonzero_ulp: usize = 0;
        var nonzero_ftz_vals: usize = 0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc_f64: f64 = 0.0;
                for (0..NB) |grp| {
                    const off = (n * NB + grp) * 17;
                    var dot_i32: i32 = 0;
                    for (0..32) |j| {
                        const byte = wp[off + (j >> 1)];
                        const nib: usize = if ((j & 1) != 0) (byte >> 4) else (byte & 0xF);
                        dot_i32 += @as(i32, xq[m * K + grp * 32 + j]) * @as(i32, MXFP4_E2M1_X2_I8[nib]);
                    }
                    acc_f64 += @as(f64, xs[m * NB + grp]) * mxfp4E8m0HalfF64(wp[off + 16]) * @as(f64, @floatFromInt(dot_i32));
                }
                const ref_bf16 = qs.f32ToBf16(@floatCast(acc_f64));
                const idx = m * N + n;
                try std.testing.expectEqual(got[idx], det[idx]);
                if (sh.ftz_test and qs.bf16ToF32(got[idx]) != 0.0) nonzero_ftz_vals += 1;
                const ulp = bf16UlpDiff(got[idx], ref_bf16);
                if (ulp > max_ulp) max_ulp = ulp;
                if (ulp > 0) nonzero_ulp += 1;
                try std.testing.expect(ulp <= 1);
            }
        }
        try std.testing.expect(max_ulp <= 1);
        try std.testing.expect(nonzero_ulp <= @max(@as(usize, 2), (M * N) / 100));
        if (sh.ftz_test) try std.testing.expect(nonzero_ftz_vals > (M * N) / 2);
        try markChecked(op_y);
        try markChecked(op_det);
        try case.finish();
    }

    // Explicit e8m0=255 (NaN propagation), e8m0=254 (PD5 admission refusal & raw +inf),
    // and e8m0=253 (max admitted finite scale) checks.
    {
        const disp = @import("quickgroup_nax_int8").dispatch;
        const M: usize = 8;
        const N: usize = 16;
        const K: usize = 64;
        const NB: usize = K / 32;
        const packed_bytes = N * NB * 17;

        const xq = try a.alloc(i8, M * K);
        defer a.free(xq);
        const wp = try a.alloc(u8, packed_bytes);
        defer a.free(wp);
        const xs = try a.alloc(f32, M * NB);
        defer a.free(xs);
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, 10.0, 100.0))));
        // Small activation scale keeps sx = x_scale * 0.25f normal (>= 2^-126) and e8m0=253 product finite in BF16.
        for (xs) |*v| v.* = @as(f32, @floatCast(std.math.ldexp(@as(f64, 1.0), -120)));

        for (0..N) |n| {
            for (0..NB) |grp| {
                const off = (n * NB + grp) * 17;
                for (0..16) |bi| wp[off + bi] = 0x55; // nibble 5 -> +6 (nonzero)
                // Col % 3: 0 -> e8m0=253 (admitted finite), 1 -> e8m0=255 (qNaN), 2 -> e8m0=254 (refused at admission; raw +inf).
                wp[off + 16] = switch (n % 3) {
                    0 => 253,
                    1 => 255,
                    else => 254,
                };
            }
        }

        // PD5 weight admission refuses the buffer because it contains e8m0=254.
        try std.testing.expectError(error.UnsupportedMxfp4Scale254, disp.admitMxfp4Blocks(wp));

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1807_00F0 });
        defer case.deinit();
        try allowUnitDims(&case, @as(usize, @intFromBool(M == 1)) + @as(usize, @intFromBool(NB == 1)));
        const op_xq = try case.input("x_q", .int8, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i8 = xq },
        });
        const op_wp = try case.input("w_packed", .uint8, &.{@intCast(packed_bytes)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = wp },
        });
        const op_xs = try case.input("x_scale", .float32, &.{ @intCast(M), @intCast(NB) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs },
        });
        const op_y = try case.output("y_out", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const p: g.NaxInt8GemmMxfp4Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(root, "x_q"));
        try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(root, "w_packed"));
        try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(root, "x_scale"));
        try enc.setTensor(op_y.tensor, fusionBufSlot(root, "y_out"));
        try enc.setValue(g.NaxInt8GemmMxfp4Bf16Params, &p, fusionParamsSlot(root));
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const got = try op_y.logical(u16);
        for (0..M) |m| {
            for (0..N) |n| {
                const idx = m * N + n;
                switch (n % 3) {
                    1 => try std.testing.expect(std.math.isNan(qs.bf16ToF32(got[idx]))),
                    2 => try std.testing.expect(std.math.isInf(qs.bf16ToF32(got[idx]))),
                    else => {
                        var acc_f64: f64 = 0.0;
                        for (0..NB) |grp| {
                            var dot_i32: i32 = 0;
                            for (0..32) |j| {
                                dot_i32 += @as(i32, xq[m * K + grp * 32 + j]) * 6;
                            }
                            acc_f64 += @as(f64, xs[m * NB + grp]) * mxfp4E8m0HalfF64(253) * @as(f64, @floatFromInt(dot_i32));
                        }
                        try std.testing.expect(!std.math.isNan(qs.bf16ToF32(got[idx])));
                        try std.testing.expect(bf16UlpDiff(got[idx], qs.f32ToBf16(@floatCast(acc_f64))) <= 1);
                    },
                }
            }
        }
        try markChecked(op_y);
        try case.finish();
    }

    // Empty-shape safety.
    {
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1807_00FF });
        defer case.deinit();
        try allowUnitDims(&case, 1);
        const op_xq = try case.input("x_q", .int8, &.{32}, .{ .layout = .packed_no_contract });
        const op_wp = try case.input("w_packed", .uint8, &.{17}, .{ .layout = .packed_no_contract });
        const op_xs = try case.input("x_scale", .float32, &.{1}, .{ .layout = .packed_no_contract });
        const op_y = try case.output("y_out", .bfloat16, &.{64}, .{ .layout = .packed_no_contract });

        const sentinel: u16 = qs.f32ToBf16(-55.0);
        for ([_]g.NaxInt8GemmMxfp4Bf16Params{
            .{ .m_dim = 0, .n_dim = 64, .k_dim = 32 },
            .{ .m_dim = 64, .n_dim = 0, .k_dim = 32 },
            .{ .m_dim = 64, .n_dim = 64, .k_dim = 0 },
        }) |empty_p| {
            @memset(liveSlice(op_y, u16), sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
            try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(root, "x_q"));
            try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(root, "w_packed"));
            try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(root, "x_scale"));
            try enc.setTensor(op_y.tensor, fusionBufSlot(root, "y_out"));
            try enc.setValue(g.NaxInt8GemmMxfp4Bf16Params, &empty_p, fusionParamsSlot(root));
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

test "gpu: nax_int8 NaxInt8MoeCore grouped-GEMM and weighted scatter-add (all 8 MoE graphs) vs f64 reference" {
    const g = @import("quickgroup_nax_int8").graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 NaxInt8MoeCore GPU parity")) return;

    const num_experts: usize = 4;
    const num_tokens: usize = 48;
    // Expert row counts: e0=0 (empty), e1=7 (< BM=32), e2=71 (> 64, 3 M-tiles non-aligned), e3=32 (exact tile)
    const exp_offsets_vals = [_]u32{ 0, 0, 7, 78, 110 };
    const total_assignments: usize = 110;
    const max_m_tiles: u32 = (71 + 31) / 32; // 3
    const N: usize = 71; // unaligned N (> BN=64)

    const a = std.testing.allocator;
    var rng = test_operands.Rng.init(0xA0E8_1780);

    const tok_idx = try a.alloc(u32, total_assignments);
    defer a.free(tok_idx);
    const scat_idx = try a.alloc(u32, total_assignments);
    defer a.free(scat_idx);
    const route_w = try a.alloc(f32, total_assignments);
    defer a.free(route_w);
    const scat_zeros = try a.alloc(f32, num_tokens * N);
    defer a.free(scat_zeros);
    @memset(scat_zeros, 0.0);

    for (0..total_assignments) |row| {
        tok_idx[row] = @intCast((row * 7 + 3) % num_tokens);
        // Deliberately collide scatter destinations across experts.
        scat_idx[row] = @intCast((row * 5 + 1) % num_tokens);
        route_w[row] = rngUniform(&rng, 0.1, 0.9);
    }

    var shared_case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1808_0000 });
    defer shared_case.deinit();
    const op_exp_off = try shared_case.input("expert_offsets", .uint32, &.{@intCast(num_experts + 1)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u32 = &exp_offsets_vals },
    });
    const op_tok_idx = try shared_case.input("token_indices", .uint32, &.{@intCast(total_assignments)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u32 = tok_idx },
    });
    const op_scat_idx = try shared_case.input("scatter_indices", .uint32, &.{@intCast(total_assignments)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u32 = scat_idx },
    });
    const op_route_w = try shared_case.input("route_weights", .float32, &.{@intCast(total_assignments)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = route_w },
    });

    // ── FG=256 MoE graphs (6): i8_b256f (+scatter), hint4l_g16 (+scatter), hint4m_g32, hint8_packed ──
    {
        const K: usize = 512;
        const NB: usize = K / 256;

        const xq = try a.alloc(i8, num_tokens * K);
        defer a.free(xq);
        const xs = try a.alloc(f32, NB * num_tokens);
        defer a.free(xs);
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
        for (xs) |*v| v.* = rngUniform(&rng, 0.002, 0.04);

        var x_case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1808_0010 });
        defer x_case.deinit();
        const op_xq = try x_case.input("x_q", .int8, &.{ @intCast(num_tokens), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i8 = xq },
        });
        const op_xs = try x_case.input("x_s", .float32, &.{ @intCast(NB), @intCast(num_tokens) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs },
        });

        const p_moe: g.NaxInt8MoeParams = .{
            .num_experts = num_experts,
            .num_tokens = num_tokens,
            .total_assignments = total_assignments,
            .n_dim = N,
            .k_dim = K,
        };
        const grid = .{ @as(u32, @intCast((N + 63) / 64)), max_m_tiles, @as(u32, num_experts) };
        const tg = .{ @as(u32, 128), @as(u32, 1), @as(u32, 1) };

        // 1 & 2: Int8 B256f grouped BF16 + weighted atomic scatter f32
        {
            const wq = try a.alloc(i8, num_experts * N * K);
            defer a.free(wq);
            const ws = try a.alloc(f32, num_experts * NB * N);
            defer a.free(ws);
            for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
            for (ws) |*v| v.* = rngUniform(&rng, 0.002, 0.04);

            var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1808_0011 });
            defer case.deinit();
            const op_wq = try case.input("w_q", .int8, &.{ @intCast(num_experts * N), @intCast(K) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_i8 = wq },
            });
            const op_ws = try case.input("w_s", .float32, &.{ @intCast(num_experts * NB), @intCast(N) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = ws },
            });
            const op_y_grp = try case.output("y_grp", .bfloat16, &.{ @intCast(total_assignments), @intCast(N) }, .{ .layout = .packed_no_contract });
            const op_y_det = try case.output("y_det", .bfloat16, &.{ @intCast(total_assignments), @intCast(N) }, .{ .layout = .packed_no_contract });
            const op_y_scat = try case.inout("y_scat", .float32, &.{ @intCast(num_tokens), @intCast(N) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = scat_zeros },
            });

            const pso_grp = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                .fn_name_z = fusion_gen.nax_int8_moe_i8_b256f_bf16_metal_fn,
                .msl_source = fusion_gen.nax_int8_moe_i8_b256f_bf16_metal_msl,
                .math_mode = fusion_gen.nax_int8_moe_i8_b256f_bf16_metal_math_mode,
            });
            const pso_scat = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                .fn_name_z = fusion_gen.nax_int8_moe_i8_b256f_scatter_f32_metal_fn,
                .msl_source = fusion_gen.nax_int8_moe_i8_b256f_scatter_f32_metal_msl,
                .math_mode = fusion_gen.nax_int8_moe_i8_b256f_scatter_f32_metal_math_mode,
            });
            const r_grp = g.graph_nax_int8_moe_i8_b256f_bf16.single;
            const r_scat = g.graph_nax_int8_moe_i8_b256f_scatter_f32.single;

            for ([_]qs.Tensor{ op_y_grp.tensor, op_y_det.tensor }) |dst| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_grp);
                try enc.setTensorReadOnly(op_exp_off.tensor, fusionBufSlot(r_grp, "expert_offsets"));
                try enc.setTensorReadOnly(op_tok_idx.tensor, fusionBufSlot(r_grp, "token_indices"));
                try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(r_grp, "x_q"));
                try enc.setTensorReadOnly(op_wq.tensor, fusionBufSlot(r_grp, "w_q"));
                try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(r_grp, "x_s"));
                try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(r_grp, "w_s"));
                try enc.setTensor(dst, fusionBufSlot(r_grp, "y_out"));
                try enc.setValue(g.NaxInt8MoeParams, &p_moe, fusionParamsSlot(r_grp));
                try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), grid, tg);
                enc.end();
                _ = try cb.commitAndWait();
            }

            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_scat);
                try enc.setTensorReadOnly(op_exp_off.tensor, fusionBufSlot(r_scat, "expert_offsets"));
                try enc.setTensorReadOnly(op_tok_idx.tensor, fusionBufSlot(r_scat, "token_indices"));
                try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(r_scat, "x_q"));
                try enc.setTensorReadOnly(op_wq.tensor, fusionBufSlot(r_scat, "w_q"));
                try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(r_scat, "x_s"));
                try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(r_scat, "w_s"));
                try enc.setTensorReadOnly(op_scat_idx.tensor, fusionBufSlot(r_scat, "scatter_indices"));
                try enc.setTensorReadOnly(op_route_w.tensor, fusionBufSlot(r_scat, "route_weights"));
                try enc.setTensor(op_y_scat.tensor, fusionBufSlot(r_scat, "y_out"));
                try enc.setValue(g.NaxInt8MoeParams, &p_moe, fusionParamsSlot(r_scat));
                try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), grid, tg);
                enc.end();
                _ = try cb.commitAndWait();
            }

            const ref_scat = try a.alloc(f64, num_tokens * N);
            defer a.free(ref_scat);
            @memset(ref_scat, 0.0);

            const got = try op_y_grp.logical(u16);
            const det = try op_y_det.logical(u16);
            const y_scat_f32 = try op_y_scat.logical(f32);
            for (0..num_experts) |e| {
                for (exp_offsets_vals[e]..exp_offsets_vals[e + 1]) |row| {
                    const tok = tok_idx[row];
                    const dst_tok = scat_idx[row];
                    const rw: f64 = route_w[row];
                    for (0..N) |n| {
                        var acc_f64: f64 = 0.0;
                        for (0..NB) |blk| {
                            var dot_i32: i32 = 0;
                            for (0..256) |j| {
                                const k_abs = blk * 256 + j;
                                dot_i32 += @as(i32, xq[tok * K + k_abs]) * @as(i32, wq[(e * N + n) * K + k_abs]);
                            }
                            acc_f64 += @as(f64, xs[blk * num_tokens + tok]) * @as(f64, ws[e * NB * N + blk * N + n]) * @as(f64, @floatFromInt(dot_i32));
                        }
                        const idx = row * N + n;
                        try std.testing.expectEqual(got[idx], det[idx]);
                        try std.testing.expect(bf16UlpDiff(got[idx], qs.f32ToBf16(@floatCast(acc_f64))) <= 1);
                        ref_scat[dst_tok * N + n] += acc_f64 * rw;
                    }
                }
            }
            for (0..num_tokens * N) |i| {
                const diff = @abs(@as(f64, y_scat_f32[i]) - ref_scat[i]);
                const tol = @max(@as(f64, 1e-4), @abs(ref_scat[i]) * 1e-4);
                try std.testing.expect(diff <= tol);
            }
            try markChecked(op_y_grp);
            try markChecked(op_y_det);
            try markChecked(op_y_scat);
            try case.finish();
        }

        // 3 & 4: HINT4L_G16 grouped BF16 + weighted atomic scatter f32
        {
            const wp = try a.alloc(u8, num_experts * N * (K / 2));
            defer a.free(wp);
            const ms = try a.alloc(u64, num_experts * N * NB);
            defer a.free(ms);
            const ws = try a.alloc(f32, num_experts * NB * N);
            defer a.free(ws);
            for (wp) |*v| v.* = rngByte(&rng);
            for (ms) |*v| {
                var m64: u64 = 0;
                for (0..16) |g16| m64 |= (@as(u64, rngByte(&rng) & 0xF)) << @intCast(g16 * 4);
                v.* = m64;
            }
            for (ws) |*v| v.* = rngUniform(&rng, 0.002, 0.04);

            var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1808_0012 });
            defer case.deinit();
            const op_wp = try case.input("w_packed", .uint8, &.{ @intCast(num_experts * N), @intCast(K / 2) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u8 = wp },
            });
            const op_ms = try case.input("mscales", .uint64, &.{ @intCast(num_experts * N), @intCast(NB) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u64 = ms },
            });
            const op_ws = try case.input("w_s", .float32, &.{ @intCast(num_experts * NB), @intCast(N) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = ws },
            });
            const op_y_grp = try case.output("y_grp", .bfloat16, &.{ @intCast(total_assignments), @intCast(N) }, .{ .layout = .packed_no_contract });
            const op_y_scat = try case.inout("y_scat", .float32, &.{ @intCast(num_tokens), @intCast(N) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = scat_zeros },
            });

            const pso_grp = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                .fn_name_z = fusion_gen.nax_int8_moe_hint4l_g16_bf16_metal_fn,
                .msl_source = fusion_gen.nax_int8_moe_hint4l_g16_bf16_metal_msl,
                .math_mode = fusion_gen.nax_int8_moe_hint4l_g16_bf16_metal_math_mode,
            });
            const pso_scat = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                .fn_name_z = fusion_gen.nax_int8_moe_hint4l_g16_scatter_f32_metal_fn,
                .msl_source = fusion_gen.nax_int8_moe_hint4l_g16_scatter_f32_metal_msl,
                .math_mode = fusion_gen.nax_int8_moe_hint4l_g16_scatter_f32_metal_math_mode,
            });
            const r_grp = g.graph_nax_int8_moe_hint4l_g16_bf16.single;
            const r_scat = g.graph_nax_int8_moe_hint4l_g16_scatter_f32.single;

            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_grp);
                try enc.setTensorReadOnly(op_exp_off.tensor, fusionBufSlot(r_grp, "expert_offsets"));
                try enc.setTensorReadOnly(op_tok_idx.tensor, fusionBufSlot(r_grp, "token_indices"));
                try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(r_grp, "x_q"));
                try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(r_grp, "w_packed"));
                try enc.setTensorReadOnly(op_ms.tensor, fusionBufSlot(r_grp, "mscales"));
                try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(r_grp, "x_s"));
                try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(r_grp, "w_s"));
                try enc.setTensor(op_y_grp.tensor, fusionBufSlot(r_grp, "y_out"));
                try enc.setValue(g.NaxInt8MoeParams, &p_moe, fusionParamsSlot(r_grp));
                try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), grid, tg);
                enc.end();
                _ = try cb.commitAndWait();
            }

            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_scat);
                try enc.setTensorReadOnly(op_exp_off.tensor, fusionBufSlot(r_scat, "expert_offsets"));
                try enc.setTensorReadOnly(op_tok_idx.tensor, fusionBufSlot(r_scat, "token_indices"));
                try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(r_scat, "x_q"));
                try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(r_scat, "w_packed"));
                try enc.setTensorReadOnly(op_ms.tensor, fusionBufSlot(r_scat, "mscales"));
                try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(r_scat, "x_s"));
                try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(r_scat, "w_s"));
                try enc.setTensorReadOnly(op_scat_idx.tensor, fusionBufSlot(r_scat, "scatter_indices"));
                try enc.setTensorReadOnly(op_route_w.tensor, fusionBufSlot(r_scat, "route_weights"));
                try enc.setTensor(op_y_scat.tensor, fusionBufSlot(r_scat, "y_out"));
                try enc.setValue(g.NaxInt8MoeParams, &p_moe, fusionParamsSlot(r_scat));
                try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), grid, tg);
                enc.end();
                _ = try cb.commitAndWait();
            }

            const ref_scat = try a.alloc(f64, num_tokens * N);
            defer a.free(ref_scat);
            @memset(ref_scat, 0.0);
            const got = try op_y_grp.logical(u16);
            const y_scat_f32 = try op_y_scat.logical(f32);
            for (0..num_experts) |e| {
                for (exp_offsets_vals[e]..exp_offsets_vals[e + 1]) |row| {
                    const tok = tok_idx[row];
                    const dst_tok = scat_idx[row];
                    const rw: f64 = route_w[row];
                    for (0..N) |n| {
                        const gn = e * N + n;
                        var acc_f64: f64 = 0.0;
                        for (0..NB) |blk| {
                            const m64 = ms[gn * NB + blk];
                            var dot_i32: i32 = 0;
                            for (0..256) |j| {
                                const k_abs = blk * 256 + j;
                                const byte = wp[gn * (K / 2) + (k_abs >> 1)];
                                const nib: usize = if ((k_abs & 1) != 0) (byte >> 4) else (byte & 0xF);
                                const m4: usize = @intCast((m64 >> @intCast((j >> 4) * 4)) & 0xF);
                                dot_i32 += @as(i32, xq[tok * K + k_abs]) * @as(i32, HINT4_LUT_G16[(m4 << 4) | nib]);
                            }
                            acc_f64 += @as(f64, xs[blk * num_tokens + tok]) * @as(f64, ws[e * NB * N + blk * N + n]) * @as(f64, @floatFromInt(dot_i32));
                        }
                        try std.testing.expect(bf16UlpDiff(got[row * N + n], qs.f32ToBf16(@floatCast(acc_f64))) <= 1);
                        ref_scat[dst_tok * N + n] += acc_f64 * rw;
                    }
                }
            }
            for (0..num_tokens * N) |i| {
                const diff = @abs(@as(f64, y_scat_f32[i]) - ref_scat[i]);
                try std.testing.expect(diff <= @max(@as(f64, 1e-4), @abs(ref_scat[i]) * 1e-4));
            }
            try markChecked(op_y_grp);
            try markChecked(op_y_scat);
            try case.finish();
        }

        // 5: HINT4M_G32 grouped BF16
        {
            const wp = try a.alloc(u8, num_experts * N * (K / 2));
            defer a.free(wp);
            const ms = try a.alloc(u32, num_experts * N * NB);
            defer a.free(ms);
            const ws = try a.alloc(f32, num_experts * NB * N);
            defer a.free(ws);
            for (wp) |*v| v.* = rngByte(&rng);
            for (ms) |*v| {
                var m32: u32 = 0;
                for (0..8) |g32| m32 |= (@as(u32, rngByte(&rng) & 0xF)) << @intCast(g32 * 4);
                v.* = m32;
            }
            for (ws) |*v| v.* = rngUniform(&rng, 0.002, 0.04);

            var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1808_0013 });
            defer case.deinit();
            const op_wp = try case.input("w_packed", .uint8, &.{ @intCast(num_experts * N), @intCast(K / 2) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u8 = wp },
            });
            const op_ms = try case.input("mscales", .uint32, &.{ @intCast(num_experts * N), @intCast(NB) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u32 = ms },
            });
            const op_ws = try case.input("w_s", .float32, &.{ @intCast(num_experts * NB), @intCast(N) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = ws },
            });
            const op_y_grp = try case.output("y_grp", .bfloat16, &.{ @intCast(total_assignments), @intCast(N) }, .{ .layout = .packed_no_contract });

            const pso_grp = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                .fn_name_z = fusion_gen.nax_int8_moe_hint4m_g32_bf16_metal_fn,
                .msl_source = fusion_gen.nax_int8_moe_hint4m_g32_bf16_metal_msl,
                .math_mode = fusion_gen.nax_int8_moe_hint4m_g32_bf16_metal_math_mode,
            });
            const r_grp = g.graph_nax_int8_moe_hint4m_g32_bf16.single;

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_grp);
            try enc.setTensorReadOnly(op_exp_off.tensor, fusionBufSlot(r_grp, "expert_offsets"));
            try enc.setTensorReadOnly(op_tok_idx.tensor, fusionBufSlot(r_grp, "token_indices"));
            try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(r_grp, "x_q"));
            try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(r_grp, "w_packed"));
            try enc.setTensorReadOnly(op_ms.tensor, fusionBufSlot(r_grp, "mscales"));
            try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(r_grp, "x_s"));
            try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(r_grp, "w_s"));
            try enc.setTensor(op_y_grp.tensor, fusionBufSlot(r_grp, "y_out"));
            try enc.setValue(g.NaxInt8MoeParams, &p_moe, fusionParamsSlot(r_grp));
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), grid, tg);
            enc.end();
            _ = try cb.commitAndWait();

            const got = try op_y_grp.logical(u16);
            for (0..num_experts) |e| {
                for (exp_offsets_vals[e]..exp_offsets_vals[e + 1]) |row| {
                    const tok = tok_idx[row];
                    for (0..N) |n| {
                        const gn = e * N + n;
                        var acc_f64: f64 = 0.0;
                        for (0..NB) |blk| {
                            const m32 = ms[gn * NB + blk];
                            var dot_i32: i32 = 0;
                            for (0..256) |j| {
                                const k_abs = blk * 256 + j;
                                const byte = wp[gn * (K / 2) + (k_abs >> 1)];
                                const nib: usize = if ((k_abs & 1) != 0) (byte >> 4) else (byte & 0xF);
                                const m4: usize = (m32 >> @intCast((j >> 5) * 4)) & 0xF;
                                dot_i32 += @as(i32, xq[tok * K + k_abs]) * @as(i32, HINT4_LUT_G32[(m4 << 4) | nib]);
                            }
                            acc_f64 += @as(f64, xs[blk * num_tokens + tok]) * @as(f64, ws[e * NB * N + blk * N + n]) * @as(f64, @floatFromInt(dot_i32));
                        }
                        try std.testing.expect(bf16UlpDiff(got[row * N + n], qs.f32ToBf16(@floatCast(acc_f64))) <= 1);
                    }
                }
            }
            try markChecked(op_y_grp);
            try case.finish();
        }

        // 6: HINT8_H256 packed (260B/block) grouped BF16
        {
            const packed_bytes = num_experts * N * NB * 260;
            const wp = try a.alloc(u8, packed_bytes);
            defer a.free(wp);
            for (0..num_experts * N * NB) |bidx| {
                const off = bidx * 260;
                for (0..256) |j| {
                    const qv: i8 = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
                    wp[off + j] = @bitCast(qv);
                }
                const wsv: f32 = rngUniform(&rng, 0.002, 0.04);
                std.mem.writeInt(u32, wp[off + 256 ..][0..4], @bitCast(wsv), .little);
            }

            var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1808_0014 });
            defer case.deinit();
            const op_wp = try case.input("w_packed", .uint8, &.{@intCast(packed_bytes)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u8 = wp },
            });
            const op_y_grp = try case.output("y_grp", .bfloat16, &.{ @intCast(total_assignments), @intCast(N) }, .{ .layout = .packed_no_contract });

            const pso_grp = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                .fn_name_z = fusion_gen.nax_int8_moe_hint8_packed_bf16_metal_fn,
                .msl_source = fusion_gen.nax_int8_moe_hint8_packed_bf16_metal_msl,
                .math_mode = fusion_gen.nax_int8_moe_hint8_packed_bf16_metal_math_mode,
            });
            const r_grp = g.graph_nax_int8_moe_hint8_packed_bf16.single;

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_grp);
            try enc.setTensorReadOnly(op_exp_off.tensor, fusionBufSlot(r_grp, "expert_offsets"));
            try enc.setTensorReadOnly(op_tok_idx.tensor, fusionBufSlot(r_grp, "token_indices"));
            try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(r_grp, "x_q"));
            try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(r_grp, "w_packed"));
            try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(r_grp, "x_s"));
            try enc.setTensor(op_y_grp.tensor, fusionBufSlot(r_grp, "y_out"));
            try enc.setValue(g.NaxInt8MoeParams, &p_moe, fusionParamsSlot(r_grp));
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), grid, tg);
            enc.end();
            _ = try cb.commitAndWait();

            const got = try op_y_grp.logical(u16);
            for (0..num_experts) |e| {
                for (exp_offsets_vals[e]..exp_offsets_vals[e + 1]) |row| {
                    const tok = tok_idx[row];
                    for (0..N) |n| {
                        const gn = e * N + n;
                        var acc_f64: f64 = 0.0;
                        for (0..NB) |blk| {
                            const off = (gn * NB + blk) * 260;
                            var dot_i32: i32 = 0;
                            for (0..256) |j| {
                                const wv: i8 = @bitCast(wp[off + j]);
                                dot_i32 += @as(i32, xq[tok * K + blk * 256 + j]) * @as(i32, wv);
                            }
                            const wsv: f32 = @bitCast(std.mem.readInt(u32, wp[off + 256 ..][0..4], .little));
                            acc_f64 += @as(f64, xs[blk * num_tokens + tok]) * @as(f64, wsv) * @as(f64, @floatFromInt(dot_i32));
                        }
                        try std.testing.expect(bf16UlpDiff(got[row * N + n], qs.f32ToBf16(@floatCast(acc_f64))) <= 1);
                    }
                }
            }
            try markChecked(op_y_grp);
            try case.finish();
        }
        try x_case.finish();
    }

    // ── FG=32 MoE graphs (2): MXFP4->INT8 grouped BF16 + weighted scatter f32 (NB=5 > SG_B=4) ──
    {
        const K: usize = 160;
        const NB: usize = K / 32; // 5 (tests SG_B=4 main chunk + 1-block tail)
        const packed_bytes = num_experts * N * NB * 17;

        const xq = try a.alloc(i8, num_tokens * K);
        defer a.free(xq);
        const xs = try a.alloc(f32, num_tokens * NB);
        defer a.free(xs);
        const wp = try a.alloc(u8, packed_bytes);
        defer a.free(wp);
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
        for (xs) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
        for (0..num_experts * N * NB) |bidx| {
            const off = bidx * 17;
            for (0..16) |bi| wp[off + bi] = rngByte(&rng);
            wp[off + 16] = @as(u8, 123 + (rngByte(&rng) % 7));
        }

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1808_0020 });
        defer case.deinit();
        const op_xq = try case.input("x_q", .int8, &.{ @intCast(num_tokens), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i8 = xq },
        });
        const op_xs = try case.input("x_scale", .float32, &.{ @intCast(num_tokens), @intCast(NB) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs },
        });
        const op_wp = try case.input("w_packed", .uint8, &.{@intCast(packed_bytes)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = wp },
        });
        const op_y_grp = try case.output("y_grp", .bfloat16, &.{ @intCast(total_assignments), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_scat = try case.inout("y_scat", .float32, &.{ @intCast(num_tokens), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = scat_zeros },
        });

        const p_moe: g.NaxInt8MoeParams = .{
            .num_experts = num_experts,
            .num_tokens = num_tokens,
            .total_assignments = total_assignments,
            .n_dim = N,
            .k_dim = K,
        };
        const grid = .{ @as(u32, @intCast((N + 63) / 64)), max_m_tiles, @as(u32, num_experts) };
        const tg = .{ @as(u32, 128), @as(u32, 1), @as(u32, 1) };

        const pso_grp = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.nax_int8_moe_mxfp4_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_moe_mxfp4_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_moe_mxfp4_bf16_metal_math_mode,
        });
        const pso_scat = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.nax_int8_moe_mxfp4_scatter_f32_metal_fn,
            .msl_source = fusion_gen.nax_int8_moe_mxfp4_scatter_f32_metal_msl,
            .math_mode = fusion_gen.nax_int8_moe_mxfp4_scatter_f32_metal_math_mode,
        });
        const r_grp = g.graph_nax_int8_moe_mxfp4_bf16.single;
        const r_scat = g.graph_nax_int8_moe_mxfp4_scatter_f32.single;

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_grp);
            try enc.setTensorReadOnly(op_exp_off.tensor, fusionBufSlot(r_grp, "expert_offsets"));
            try enc.setTensorReadOnly(op_tok_idx.tensor, fusionBufSlot(r_grp, "token_indices"));
            try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(r_grp, "x_q"));
            try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(r_grp, "w_packed"));
            try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(r_grp, "x_scale"));
            try enc.setTensor(op_y_grp.tensor, fusionBufSlot(r_grp, "y_out"));
            try enc.setValue(g.NaxInt8MoeParams, &p_moe, fusionParamsSlot(r_grp));
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), grid, tg);
            enc.end();
            _ = try cb.commitAndWait();
        }

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_scat);
            try enc.setTensorReadOnly(op_exp_off.tensor, fusionBufSlot(r_scat, "expert_offsets"));
            try enc.setTensorReadOnly(op_tok_idx.tensor, fusionBufSlot(r_scat, "token_indices"));
            try enc.setTensorReadOnly(op_xq.tensor, fusionBufSlot(r_scat, "x_q"));
            try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(r_scat, "w_packed"));
            try enc.setTensorReadOnly(op_xs.tensor, fusionBufSlot(r_scat, "x_scale"));
            try enc.setTensorReadOnly(op_scat_idx.tensor, fusionBufSlot(r_scat, "scatter_indices"));
            try enc.setTensorReadOnly(op_route_w.tensor, fusionBufSlot(r_scat, "route_weights"));
            try enc.setTensor(op_y_scat.tensor, fusionBufSlot(r_scat, "y_out"));
            try enc.setValue(g.NaxInt8MoeParams, &p_moe, fusionParamsSlot(r_scat));
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), grid, tg);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const ref_scat = try a.alloc(f64, num_tokens * N);
        defer a.free(ref_scat);
        @memset(ref_scat, 0.0);
        const got = try op_y_grp.logical(u16);
        const y_scat_f32 = try op_y_scat.logical(f32);
        for (0..num_experts) |e| {
            for (exp_offsets_vals[e]..exp_offsets_vals[e + 1]) |row| {
                const tok = tok_idx[row];
                const dst_tok = scat_idx[row];
                const rw: f64 = route_w[row];
                for (0..N) |n| {
                    const gn = e * N + n;
                    var acc_f64: f64 = 0.0;
                    for (0..NB) |grp| {
                        const off = (gn * NB + grp) * 17;
                        var dot_i32: i32 = 0;
                        for (0..32) |j| {
                            const byte = wp[off + (j >> 1)];
                            const nib: usize = if ((j & 1) != 0) (byte >> 4) else (byte & 0xF);
                            dot_i32 += @as(i32, xq[tok * K + grp * 32 + j]) * @as(i32, MXFP4_E2M1_X2_I8[nib]);
                        }
                        acc_f64 += @as(f64, xs[tok * NB + grp]) * mxfp4E8m0HalfF64(wp[off + 16]) * @as(f64, @floatFromInt(dot_i32));
                    }
                    try std.testing.expect(bf16UlpDiff(got[row * N + n], qs.f32ToBf16(@floatCast(acc_f64))) <= 1);
                    ref_scat[dst_tok * N + n] += acc_f64 * rw;
                }
            }
        }
        for (0..num_tokens * N) |i| {
            const diff = @abs(@as(f64, y_scat_f32[i]) - ref_scat[i]);
            try std.testing.expect(diff <= @max(@as(f64, 1e-4), @abs(ref_scat[i]) * 1e-4));
        }
        try markChecked(op_y_grp);
        try markChecked(op_y_scat);
        try case.finish();
    }
    try shared_case.finish();
}

test "gpu: nax_int8 Wave-31B 0-ULP ping-pong NaxInt8GemvCore (all 7 decode GEMV graphs) vs f64 reference" {
    const g = @import("quickgroup_nax_int8").graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 Wave-31B NaxInt8GemvCore GPU parity")) return;

    const a = std.testing.allocator;
    var rng = test_operands.Rng.init(0x31B0_DECD);

    // ── 1 & 2: Int8 B256f GEMV M=1 and M=4 (aligned + unaligned N, odd & even NB, partial batch M=3) ──
    {
        const pso_m1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.nax_int8_gemv_i8_b256f_m1_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_i8_b256f_m1_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_i8_b256f_m1_bf16_metal_math_mode,
        });
        const pso_m4 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.nax_int8_gemv_i8_b256f_m4_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_i8_b256f_m4_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_i8_b256f_m4_bf16_metal_math_mode,
        });
        try std.testing.expect(pso_m1.max_tg_threads >= 128);
        try std.testing.expect(pso_m4.max_tg_threads >= 128);

        const Case = struct { m: usize, n: usize, k: usize, use_m4: bool };
        const cases = [_]Case{
            .{ .m = 1, .n = 64, .k = 256, .use_m4 = false },
            .{ .m = 1, .n = 71, .k = 768, .use_m4 = false }, // unaligned N + odd NB=3
            .{ .m = 1, .n = 130, .k = 1024, .use_m4 = false },
            .{ .m = 3, .n = 71, .k = 768, .use_m4 = false }, // M > gemv_bm=1 tiled over gid.y
            .{ .m = 3, .n = 71, .k = 768, .use_m4 = true }, // partial batch M=3 < BM=4
            .{ .m = 4, .n = 71, .k = 768, .use_m4 = true }, // full batch M=4
            .{ .m = 5, .n = 71, .k = 768, .use_m4 = true }, // M > gemv_bm=4 (partial 2nd M-tile)
            .{ .m = 7, .n = 71, .k = 768, .use_m4 = true }, // M > gemv_bm=4 (3 rows in 2nd M-tile)
        };
        inline for (cases, 0..) |cs, ci| {
            const M = cs.m;
            const N = cs.n;
            const K = cs.k;
            const NB = K / 256;

            const xh = try a.alloc(u16, M * K);
            defer a.free(xh);
            const wq = try a.alloc(i8, N * K);
            defer a.free(wq);
            const ws = try a.alloc(f32, NB * N);
            defer a.free(ws);
            const stale_init = try a.alloc(u16, M * N);
            defer a.free(stale_init);
            for (xh) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -2.0, 2.0));
            for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
            for (ws) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
            @memset(stale_init, qs.f32ToBf16(-99.0));

            var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1809_0000 + @as(u64, ci) });
            defer case.deinit();
            try allowUnitDims(&case, @as(usize, @intFromBool(M == 1)) + @as(usize, @intFromBool(NB == 1)));
            const op_x = try case.input("x_rot", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = xh },
            });
            const op_w = try case.input("w_q", .int8, &.{ @intCast(N), @intCast(K) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_i8 = wq },
            });
            const op_ws = try case.input("w_s", .float32, &.{ @intCast(NB), @intCast(N) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = ws },
            });
            const op_y = try case.inout("y_out", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = stale_init },
            });
            const op_det = try case.inout("y_det", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = stale_init },
            });

            const p: g.NaxInt8GemvParams = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
            const r = comptime if (cs.use_m4) g.graph_nax_int8_gemv_i8_b256f_m4_bf16.single else g.graph_nax_int8_gemv_i8_b256f_m1_bf16.single;
            const pso = if (cs.use_m4) pso_m4 else pso_m1;
            const bm: usize = if (cs.use_m4) 4 else 1;
            const tn: u32 = @intCast((N + 7) / 8);
            const tm: u32 = @intCast((M + bm - 1) / bm);

            for ([_]qs.Tensor{ op_y.tensor, op_det.tensor }) |dst| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
                try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(r, "x_rot"));
                try enc.setTensorReadOnly(op_w.tensor, fusionBufSlot(r, "w_q"));
                try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(r, "w_s"));
                try enc.setTensor(dst, fusionBufSlot(r, "y_out"));
                try enc.setValue(g.NaxInt8GemvParams, &p, fusionParamsSlot(r));
                try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ tn, tm, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }

            const got = try op_y.logical(u16);
            const det = try op_det.logical(u16);
            for (0..M) |m| {
                for (0..N) |n| {
                    var acc_f64: f64 = 0.0;
                    for (0..NB) |blk| {
                        var dot: f64 = 0.0;
                        for (0..256) |j| {
                            const k_abs = blk * 256 + j;
                            dot += @as(f64, qs.bf16ToF32(xh[m * K + k_abs])) * @as(f64, @floatFromInt(wq[n * K + k_abs]));
                        }
                        acc_f64 += dot * @as(f64, ws[blk * N + n]);
                    }
                    const idx = m * N + n;
                    try std.testing.expectEqual(got[idx], det[idx]);
                    try std.testing.expect(bf16UlpDiff(got[idx], qs.f32ToBf16(@floatCast(acc_f64))) <= 1);
                }
            }
            try markChecked(op_y);
            try markChecked(op_det);
            try case.finish();
        }
    }

    // ── 3..6: FG=256 quantized GEMV M=1 (HINT8 packed, HINT4L G16, HINT4L G16 + Residual, HINT4M G32) ──
    {
        const M: usize = 1;
        const N: usize = 71;
        const K: usize = 768; // odd NB=3
        const NB: usize = K / 256;
        const tn: u32 = @intCast((N + 7) / 8);
        const p: g.NaxInt8GemvParams = .{ .m_dim = M, .n_dim = N, .k_dim = K };

        const xh = try a.alloc(u16, M * K);
        defer a.free(xh);
        for (xh) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -2.0, 2.0));

        var x_case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1809_0010 });
        defer x_case.deinit();
        try allowUnitDims(&x_case, @as(usize, @intFromBool(M == 1)));
        const op_x = try x_case.input("x_rot", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = xh },
        });

        // 3: HINT8 packed M=1
        {
            const packed_bytes = N * NB * 260;
            const wp = try a.alloc(u8, packed_bytes);
            defer a.free(wp);
            for (0..N * NB) |bidx| {
                const off = bidx * 260;
                for (0..256) |j| wp[off + j] = @bitCast(@as(i8, @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))))));
                std.mem.writeInt(u32, wp[off + 256 ..][0..4], @bitCast(rngUniform(&rng, 0.002, 0.04)), .little);
            }
            var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1809_0011 });
            defer case.deinit();
            try allowUnitDims(&case, @as(usize, @intFromBool(M == 1)));
            const op_wp = try case.input("w_packed", .uint8, &.{@intCast(packed_bytes)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u8 = wp },
            });
            const op_y = try case.output("y_out", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

            const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                .fn_name_z = fusion_gen.nax_int8_gemv_hint8_packed_m1_bf16_metal_fn,
                .msl_source = fusion_gen.nax_int8_gemv_hint8_packed_m1_bf16_metal_msl,
                .math_mode = fusion_gen.nax_int8_gemv_hint8_packed_m1_bf16_metal_math_mode,
            });
            const r = g.graph_nax_int8_gemv_hint8_packed_m1_bf16.single;
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(r, "x_rot"));
            try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(r, "w_packed"));
            try enc.setTensor(op_y.tensor, fusionBufSlot(r, "y_out"));
            try enc.setValue(g.NaxInt8GemvParams, &p, fusionParamsSlot(r));
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ tn, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            const got = try op_y.logical(u16);
            for (0..N) |n| {
                var acc_f64: f64 = 0.0;
                for (0..NB) |blk| {
                    const off = (n * NB + blk) * 260;
                    var dot: f64 = 0.0;
                    for (0..256) |j| {
                        const wv: i8 = @bitCast(wp[off + j]);
                        dot += @as(f64, qs.bf16ToF32(xh[blk * 256 + j])) * @as(f64, @floatFromInt(wv));
                    }
                    const wsv: f32 = @bitCast(std.mem.readInt(u32, wp[off + 256 ..][0..4], .little));
                    acc_f64 += dot * @as(f64, wsv);
                }
                try std.testing.expect(bf16UlpDiff(got[n], qs.f32ToBf16(@floatCast(acc_f64))) <= 1);
            }
            try markChecked(op_y);
            try case.finish();
        }

        // 4 & 5: HINT4L_G16 M=1 + HINT4L_G16 M=1 Residual
        {
            const wp = try a.alloc(u8, N * (K / 2));
            defer a.free(wp);
            const ms = try a.alloc(u64, N * NB);
            defer a.free(ms);
            const ws = try a.alloc(f32, NB * N);
            defer a.free(ws);
            const res_h = try a.alloc(u16, N);
            defer a.free(res_h);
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

            const pso_p = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                .fn_name_z = fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_fn,
                .msl_source = fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_msl,
                .math_mode = fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_math_mode,
            });
            const pso_r = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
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

        // 6: HINT4M_G32 M=1
        {
            const wp = try a.alloc(u8, N * (K / 2));
            defer a.free(wp);
            const ms = try a.alloc(u32, N * NB);
            defer a.free(ms);
            const ws = try a.alloc(f32, NB * N);
            defer a.free(ws);
            for (wp) |*v| v.* = rngByte(&rng);
            for (ms) |*v| {
                var m32: u32 = 0;
                for (0..8) |g32| m32 |= (@as(u32, rngByte(&rng) & 0xF)) << @intCast(g32 * 4);
                v.* = m32;
            }
            for (ws) |*v| v.* = rngUniform(&rng, 0.002, 0.04);

            var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1809_0013 });
            defer case.deinit();
            const op_wp = try case.input("w_packed", .uint8, &.{ @intCast(N), @intCast(K / 2) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u8 = wp },
            });
            const op_ms = try case.input("mscales", .uint32, &.{ @intCast(N), @intCast(NB) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u32 = ms },
            });
            const op_ws = try case.input("w_s", .float32, &.{ @intCast(NB), @intCast(N) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = ws },
            });
            const op_y = try case.output("y_out", .bfloat16, &.{@intCast(N)}, .{ .layout = .packed_no_contract });

            const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                .fn_name_z = fusion_gen.nax_int8_gemv_hint4m_g32_m1_bf16_metal_fn,
                .msl_source = fusion_gen.nax_int8_gemv_hint4m_g32_m1_bf16_metal_msl,
                .math_mode = fusion_gen.nax_int8_gemv_hint4m_g32_m1_bf16_metal_math_mode,
            });
            const r = g.graph_nax_int8_gemv_hint4m_g32_m1_bf16.single;

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(r, "x_rot"));
            try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(r, "w_packed"));
            try enc.setTensorReadOnly(op_ms.tensor, fusionBufSlot(r, "mscales"));
            try enc.setTensorReadOnly(op_ws.tensor, fusionBufSlot(r, "w_s"));
            try enc.setTensor(op_y.tensor, fusionBufSlot(r, "y_out"));
            try enc.setValue(g.NaxInt8GemvParams, &p, fusionParamsSlot(r));
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ tn, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            const got = try op_y.logical(u16);
            for (0..N) |n| {
                var acc_f64: f64 = 0.0;
                for (0..NB) |blk| {
                    const m32 = ms[n * NB + blk];
                    var dot: f64 = 0.0;
                    for (0..256) |j| {
                        const k_abs = blk * 256 + j;
                        const byte = wp[n * (K / 2) + (k_abs >> 1)];
                        const nib: usize = if ((k_abs & 1) != 0) (byte >> 4) else (byte & 0xF);
                        const m4: usize = (m32 >> @intCast((j >> 5) * 4)) & 0xF;
                        dot += @as(f64, qs.bf16ToF32(xh[k_abs])) * @as(f64, @floatFromInt(HINT4_LUT_G32[(m4 << 4) | nib]));
                    }
                    acc_f64 += dot * @as(f64, ws[blk * N + n]);
                }
                try std.testing.expect(bf16UlpDiff(got[n], qs.f32ToBf16(@floatCast(acc_f64))) <= 1);
            }
            try markChecked(op_y);
            try case.finish();
        }
        try x_case.finish();
    }

    // ── 7: FG=32 MXFP4->INT8 Wave-31B GEMV M=1 (BN=64, unaligned N=71/130, odd NB=5, e8m0=0,1 FTZ) ──
    {
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.nax_int8_gemv_mxfp4_m1_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_mxfp4_m1_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_mxfp4_m1_bf16_metal_math_mode,
        });
        const r = g.graph_nax_int8_gemv_mxfp4_m1_bf16.single;

        const Case = struct { n: usize, k: usize, ftz_test: bool };
        const cases = [_]Case{
            .{ .n = 71, .k = 160, .ftz_test = false }, // unaligned N + odd NB=5 + unaligned tail u64
            .{ .n = 130, .k = 256, .ftz_test = false },
            .{ .n = 33, .k = 64, .ftz_test = true }, // e8m0=0,1 FTZ check
        };

        for (cases, 0..) |cs, ci| {
            const N = cs.n;
            const K = cs.k;
            const NB = K / 32;
            const packed_bytes = N * NB * 17;

            const xh = try a.alloc(u16, K);
            defer a.free(xh);
            const wp = try a.alloc(u8, packed_bytes);
            defer a.free(wp);
            for (xh) |*v| v.* = qs.f32ToBf16(if (cs.ftz_test) @as(f32, @floatCast(std.math.ldexp(@as(f64, 1.0), 100))) else rngUniform(&rng, -2.0, 2.0));
            for (0..N * NB) |bidx| {
                const off = bidx * 17;
                for (0..16) |bi| wp[off + bi] = rngByte(&rng);
                wp[off + 16] = if (cs.ftz_test) @as(u8, @intCast(bidx & 1)) else @as(u8, 123 + (rngByte(&rng) % 7));
            }

            var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1809_0020 + @as(u64, ci) });
            defer case.deinit();
            const op_x = try case.input("x_rot", .bfloat16, &.{@intCast(K)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = xh },
            });
            const op_wp = try case.input("w_packed", .uint8, &.{@intCast(packed_bytes)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u8 = wp },
            });
            const op_y = try case.output("y_out", .bfloat16, &.{@intCast(N)}, .{ .layout = .packed_no_contract });
            const op_det = try case.output("y_det", .bfloat16, &.{@intCast(N)}, .{ .layout = .packed_no_contract });

            const p: g.NaxInt8GemvParams = .{ .m_dim = 1, .n_dim = @intCast(N), .k_dim = @intCast(K) };
            const tn: u32 = @intCast((N + 63) / 64);

            for ([_]qs.Tensor{ op_y.tensor, op_det.tensor }) |dst| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
                try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(r, "x_rot"));
                try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(r, "w_packed"));
                try enc.setTensor(dst, fusionBufSlot(r, "y_out"));
                try enc.setValue(g.NaxInt8GemvParams, &p, fusionParamsSlot(r));
                try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ tn, 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }

            const got = try op_y.logical(u16);
            const det = try op_det.logical(u16);
            var nonzero_ftz: usize = 0;
            for (0..N) |n| {
                var acc_f64: f64 = 0.0;
                for (0..NB) |grp| {
                    const off = (n * NB + grp) * 17;
                    var dot: f64 = 0.0;
                    for (0..32) |j| {
                        const byte = wp[off + (j >> 1)];
                        const nib: usize = if ((j & 1) != 0) (byte >> 4) else (byte & 0xF);
                        dot += @as(f64, qs.bf16ToF32(xh[grp * 32 + j])) * @as(f64, @floatFromInt(MXFP4_E2M1_X2_I8[nib]));
                    }
                    acc_f64 += dot * mxfp4E8m0HalfF64(wp[off + 16]);
                }
                try std.testing.expectEqual(got[n], det[n]);
                if (cs.ftz_test and qs.bf16ToF32(got[n]) != 0.0) nonzero_ftz += 1;
                try std.testing.expect(bf16UlpDiff(got[n], qs.f32ToBf16(@floatCast(acc_f64))) <= 1);
            }
            if (cs.ftz_test) try std.testing.expect(nonzero_ftz > N / 2);
            try markChecked(op_y);
            try markChecked(op_det);
            try case.finish();
        }

        // Empty-shape safety.
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x1809_00FF });
        defer case.deinit();
        const op_x = try case.input("x_rot", .bfloat16, &.{32}, .{ .layout = .packed_no_contract });
        const op_wp = try case.input("w_packed", .uint8, &.{17}, .{ .layout = .packed_no_contract });
        const op_y = try case.output("y_out", .bfloat16, &.{64}, .{ .layout = .packed_no_contract });
        const sentinel: u16 = qs.f32ToBf16(-33.0);
        for ([_]g.NaxInt8GemvParams{
            .{ .m_dim = 0, .n_dim = 64, .k_dim = 32 },
            .{ .m_dim = 1, .n_dim = 0, .k_dim = 32 },
            .{ .m_dim = 1, .n_dim = 64, .k_dim = 0 },
        }) |empty_p| {
            @memset(liveSlice(op_y, u16), sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
            try enc.setTensorReadOnly(op_x.tensor, fusionBufSlot(r, "x_rot"));
            try enc.setTensorReadOnly(op_wp.tensor, fusionBufSlot(r, "w_packed"));
            try enc.setTensor(op_y.tensor, fusionBufSlot(r, "y_out"));
            try enc.setValue(g.NaxInt8GemvParams, &empty_p, fusionParamsSlot(r));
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

test "gpu: nax_int8 typed runtime dispatch and live Metal PSO occupancy-floor gate (all 29 graphs)" {
    const nax_int8 = @import("quickgroup_nax_int8");
    const disp = nax_int8.dispatch;

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 typed runtime dispatch")) return;

    // 1. Live Metal PSO occupancy-floor gate across ALL 29 supported composable nax_int8 graphs.
    try std.testing.expectEqual(@as(usize, 29), disp.SUPPORTED_COMPOSITIONS.len);
    for (disp.SUPPORTED_COMPOSITIONS) |sel| {
        const compiled = disp.compileAndValidatePipeline(ctx.dev, &ctx.pipelines, sel) catch |err| {
            std.debug.print("[quicksilver] nax_int8 dispatch compile/occupancy error ({s}): {s}\n", .{ sel.kernel_symbol, qs.lastError() });
            return err;
        };
        const static_tg_bytes = compiled.metrics.static_tg_memory_bytes orelse return error.OccupancyFloorFailed;
        std.debug.print(
            "[nax_int8_dispatch] pso={s} max_tg={d} req_tg={d} simd={d} static_tg_bytes={d}\n",
            .{
                sel.kernel_symbol,
                compiled.metrics.max_total_threads_per_threadgroup,
                sel.occupancy.required_tg_threads,
                compiled.metrics.thread_execution_width,
                static_tg_bytes,
            },
        );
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

    // 2. Dense NaxMatmulCore typed dispatch (all 10 dense graphs): parity + determinism vs f64 ref.
    {
        // 2a. FG=256 dense formats: b256f (+ bias), b256f_row, w8a16_b256f, hint4l_g16 (+ residual), hint4m_g32, hint8_h256
        const M: usize = 37;
        const N: usize = 71;
        const K: usize = 512;
        const NB: usize = K / 256;
        const h8_bytes = N * NB * 260;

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
        const wrs = try a.alloc(f32, N);
        defer a.free(wrs);
        const bias_h = try a.alloc(u16, N);
        defer a.free(bias_h);
        const res_h = try a.alloc(u16, M * N);
        defer a.free(res_h);
        const h4p = try a.alloc(u8, N * (K / 2));
        defer a.free(h4p);
        const ms64 = try a.alloc(u64, N * NB);
        defer a.free(ms64);
        const ms32 = try a.alloc(u32, N * NB);
        defer a.free(ms32);
        const h8p = try a.alloc(u8, h8_bytes);
        defer a.free(h8p);

        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
        for (xs) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
        for (xbf) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -2.0, 2.0));
        for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
        for (ws) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
        for (wrs) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
        for (bias_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -3.0, 3.0));
        for (res_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -3.0, 3.0));
        for (h4p) |*v| v.* = rngByte(&rng);
        for (ms64) |*v| {
            var m64: u64 = 0;
            for (0..16) |g16| m64 |= (@as(u64, rngByte(&rng) & 0xF)) << @intCast(g16 * 4);
            v.* = m64;
        }
        for (ms32) |*v| {
            var m32: u32 = 0;
            for (0..8) |g32| m32 |= (@as(u32, rngByte(&rng) & 0xF)) << @intCast(g32 * 4);
            v.* = m32;
        }
        for (0..N) |n| {
            for (0..NB) |blk| {
                const off = (n * NB + blk) * 260;
                for (0..256) |j| h8p[off + j] = @bitCast(wq[n * K + blk * 256 + j]);
                std.mem.writeInt(u32, h8p[off + 256 ..][0..4], @bitCast(ws[blk * N + n]), .little);
            }
        }

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x180A_0010 });
        defer case.deinit();
        try allowUnitDims(&case, @as(usize, @intFromBool(M == 1)) + @as(usize, @intFromBool(NB == 1)));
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
        const op_wrs = try case.input("w_rs", .float32, &.{@intCast(N)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = wrs },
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
        const op_ms32 = try case.input("ms32", .uint32, &.{ @intCast(N), @intCast(NB) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = ms32 },
        });
        const op_h8 = try case.input("w_h8", .uint8, &.{@intCast(h8_bytes)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = h8p },
        });
        const op_y_b256 = try case.output("y_b256", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_bias = try case.output("y_bias", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_row = try case.output("y_row", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_w8a16 = try case.output("y_w8a16", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_h4l = try case.output("y_h4l", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_h4l_res = try case.output("y_h4l_res", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_h4m = try case.output("y_h4m", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_h8 = try case.output("y_h8", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_h8_det = try case.output("y_h8_det", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        const act_i8: disp.ActivationSpec = .{ .int8_b256f = .{ .q = op_xq.tensor, .scales = op_xs.tensor } };
        const act_bf: disp.ActivationSpec = .{ .bf16 = .{ .data = op_xbf.tensor } };
        const w_b256: disp.WeightSpec = .{ .b256f = .{ .qweight = op_wq.tensor, .scales = op_ws.tensor } };
        const w_row: disp.WeightSpec = .{ .b256f_row = .{ .qweight = op_wq.tensor, .row_scales = op_wrs.tensor } };
        const w_w8a16: disp.WeightSpec = .{ .w8a16_b256f = .{ .qweight = op_wq.tensor, .scales = op_ws.tensor } };
        const w_h4l: disp.WeightSpec = .{ .hint4l_g16_h256 = .{ .packed_nibbles = op_h4p.tensor, .mscales = op_ms64.tensor, .scales = op_ws.tensor } };
        const w_h4m: disp.WeightSpec = .{ .hint4m_g32_h256 = .{ .packed_nibbles = op_h4p.tensor, .mscales = op_ms32.tensor, .scales = op_ws.tensor } };
        const w_h8: disp.WeightSpec = .{ .hint8_h256 = .{ .blocks = op_h8.tensor } };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, act_i8, w_b256, .none, op_y_b256.tensor);
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, act_i8, w_b256, .{ .bias_add = .{ .bias = op_bias.tensor } }, op_y_bias.tensor);
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, act_i8, w_row, .none, op_y_row.tensor);
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, act_bf, w_w8a16, .none, op_y_w8a16.tensor);
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, act_i8, w_h4l, .none, op_y_h4l.tensor);
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, act_i8, w_h4l, .{ .residual_add = .{ .residual = op_res.tensor } }, op_y_h4l_res.tensor);
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, act_i8, w_h4m, .none, op_y_h4m.tensor);
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, act_i8, w_h8, .none, op_y_h8.tensor);
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, act_i8, w_h8, .none, op_y_h8_det.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        const g_b256 = try op_y_b256.logical(u16);
        const g_bias = try op_y_bias.logical(u16);
        const g_row = try op_y_row.logical(u16);
        const g_w8a16 = try op_y_w8a16.logical(u16);
        const g_h4l = try op_y_h4l.logical(u16);
        const g_h4l_res = try op_y_h4l_res.logical(u16);
        const g_h4m = try op_y_h4m.logical(u16);
        const g_h8 = try op_y_h8.logical(u16);
        const g_h8_det = try op_y_h8_det.logical(u16);

        for (0..M) |m| {
            for (0..N) |n| {
                const idx = m * N + n;
                try std.testing.expectEqual(g_h8[idx], g_h8_det[idx]);
                try std.testing.expectEqual(g_b256[idx], g_h8[idx]);

                var acc_b256: f64 = 0.0;
                var acc_row: f64 = 0.0;
                var acc_w8a16: f64 = 0.0;
                var acc_h4l: f64 = 0.0;
                var acc_h4m: f64 = 0.0;
                for (0..NB) |blk| {
                    var d_i8: i32 = 0;
                    var d_w8a16: f64 = 0.0;
                    var d_h4l: i32 = 0;
                    var d_h4m: i32 = 0;
                    const m64 = ms64[n * NB + blk];
                    const m32 = ms32[n * NB + blk];
                    for (0..256) |j| {
                        const k_abs = blk * 256 + j;
                        const xv: i32 = xq[m * K + k_abs];
                        d_i8 += xv * @as(i32, wq[n * K + k_abs]);
                        d_w8a16 += @as(f64, qs.bf16ToF32(xbf[m * K + k_abs])) * @as(f64, @floatFromInt(wq[n * K + k_abs]));
                        const byte = h4p[n * (K / 2) + (k_abs >> 1)];
                        const nib: usize = if ((k_abs & 1) != 0) (byte >> 4) else (byte & 0xF);
                        const mg16: usize = @intCast((m64 >> @intCast((j >> 4) * 4)) & 0xF);
                        const mg32: usize = (m32 >> @intCast((j >> 5) * 4)) & 0xF;
                        d_h4l += xv * @as(i32, HINT4_LUT_G16[(mg16 << 4) | nib]);
                        d_h4m += xv * @as(i32, HINT4_LUT_G32[(mg32 << 4) | nib]);
                    }
                    const sxf: f64 = xs[blk * M + m];
                    const swf: f64 = ws[blk * N + n];
                    acc_b256 += sxf * swf * @as(f64, @floatFromInt(d_i8));
                    acc_row += sxf * @as(f64, @floatFromInt(d_i8));
                    acc_w8a16 += d_w8a16 * swf;
                    acc_h4l += sxf * swf * @as(f64, @floatFromInt(d_h4l));
                    acc_h4m += sxf * swf * @as(f64, @floatFromInt(d_h4m));
                }
                acc_row *= @as(f64, wrs[n]);

                try std.testing.expect(bf16UlpDiff(g_b256[idx], qs.f32ToBf16(@floatCast(acc_b256))) <= 1);
                try std.testing.expect(bf16UlpDiff(g_bias[idx], qs.f32ToBf16(@floatCast(acc_b256 + @as(f64, qs.bf16ToF32(bias_h[n]))))) <= 1);
                try std.testing.expect(bf16UlpDiff(g_row[idx], qs.f32ToBf16(@floatCast(acc_row))) <= 1);
                try std.testing.expect(bf16UlpDiff(g_w8a16[idx], qs.f32ToBf16(@floatCast(acc_w8a16))) <= 1);
                try std.testing.expect(bf16UlpDiff(g_h4l[idx], qs.f32ToBf16(@floatCast(acc_h4l))) <= 1);
                try std.testing.expect(bf16UlpDiff(g_h4l_res[idx], qs.f32ToBf16(@floatCast(acc_h4l + @as(f64, qs.bf16ToF32(res_h[idx]))))) <= 1);
                try std.testing.expect(bf16UlpDiff(g_h4m[idx], qs.f32ToBf16(@floatCast(acc_h4m))) <= 1);
            }
        }
        try markChecked(op_y_b256);
        try markChecked(op_y_bias);
        try markChecked(op_y_row);
        try markChecked(op_y_w8a16);
        try markChecked(op_y_h4l);
        try markChecked(op_y_h4l_res);
        try markChecked(op_y_h4m);
        try markChecked(op_y_h8);
        try markChecked(op_y_h8_det);
        try case.finish();

        // 2b. FG=32 dense formats: GGUF Q8_0 and vectorized 17B MXFP4 -> INT8 (odd NB=5)
        const M32: usize = 19;
        const N32: usize = 33;
        const K32: usize = 160;
        const NB32: usize = K32 / 32;
        const q80_bytes = N32 * NB32 * 34;
        const mx_bytes = N32 * NB32 * 17;

        const xq32 = try a.alloc(i8, M32 * K32);
        defer a.free(xq32);
        const xs32 = try a.alloc(f32, M32 * NB32);
        defer a.free(xs32);
        const wp_q80 = try a.alloc(u8, q80_bytes);
        defer a.free(wp_q80);
        const wp_mx = try a.alloc(u8, mx_bytes);
        defer a.free(wp_mx);
        for (xq32) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
        for (xs32) |*v| v.* = rngUniform(&rng, 0.002, 0.04);

        const dw_q80 = try a.alloc(f16, N32 * NB32);
        defer a.free(dw_q80);
        const wq_q80 = try a.alloc(i8, N32 * K32);
        defer a.free(wq_q80);
        for (0..N32) |n| {
            for (0..NB32) |grp| {
                const d_f16: f16 = @floatCast(rngUniform(&rng, 0.002, 0.04));
                dw_q80[n * NB32 + grp] = d_f16;
                const qoff = (n * NB32 + grp) * 34;
                std.mem.writeInt(u16, wp_q80[qoff..][0..2], @bitCast(d_f16), .little);
                for (0..32) |j| {
                    const qv: i8 = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
                    wq_q80[n * K32 + grp * 32 + j] = qv;
                    wp_q80[qoff + 2 + j] = @bitCast(qv);
                }
                const moff = (n * NB32 + grp) * 17;
                for (0..16) |bi| wp_mx[moff + bi] = rngByte(&rng);
                wp_mx[moff + 16] = @as(u8, 123 + (rngByte(&rng) % 7));
            }
        }

        var case32 = try test_operands.Case.init(&ctx, a, .{ .seed = 0x180A_0011 });
        defer case32.deinit();
        const op_xq32 = try case32.input("x_q32", .int8, &.{ @intCast(M32), @intCast(K32) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i8 = xq32 },
        });
        const op_xs32 = try case32.input("x_s32", .float32, &.{ @intCast(M32), @intCast(NB32) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs32 },
        });
        const op_w_q80 = try case32.input("w_q80", .uint8, &.{@intCast(q80_bytes)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = wp_q80 },
        });
        const op_w_mx = try case32.input("w_mx", .uint8, &.{@intCast(mx_bytes)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = wp_mx },
        });
        const op_y_q80 = try case32.output("y_q80", .bfloat16, &.{ @intCast(M32), @intCast(N32) }, .{ .layout = .packed_no_contract });
        const op_y_mx = try case32.output("y_mx", .bfloat16, &.{ @intCast(M32), @intCast(N32) }, .{ .layout = .packed_no_contract });

        const act_g32: disp.ActivationSpec = .{ .int8_g32 = .{
            .q = op_xq32.tensor,
            .scales = op_xs32.tensor,
        } };
        var cb32 = try ctx.beginCommandBuffer(true);
        var enc32 = try cb32.beginCompute();
        const r_q80 = try disp.encode(ctx.dev, &ctx.pipelines, &enc32, act_g32, .{ .gguf_q8_0 = .{ .blocks = op_w_q80.tensor } }, .none, op_y_q80.tensor);
        const w_mx_admitted: disp.WeightSpec = .{ .mxfp4_g32 = try disp.admitMxfp4G32(op_w_mx.tensor) };
        const r_mx = try disp.encode(ctx.dev, &ctx.pipelines, &enc32, act_g32, w_mx_admitted, .none, op_y_mx.tensor);
        enc32.end();
        _ = try cb32.commitAndWait();

        try std.testing.expectEqual(@as(?u32, 14336), r_q80.metrics.static_tg_memory_bytes);
        try std.testing.expectEqual(@as(?u32, 14336), r_mx.metrics.static_tg_memory_bytes);

        const g_q80 = try op_y_q80.logical(u16);
        const g_mx = try op_y_mx.logical(u16);
        for (0..M32) |m| {
            for (0..N32) |n| {
                var acc_q80: f64 = 0.0;
                var acc_mx: f64 = 0.0;
                for (0..NB32) |grp| {
                    var dot_q80: i32 = 0;
                    var dot_mx: i32 = 0;
                    const moff = (n * NB32 + grp) * 17;
                    for (0..32) |j| {
                        const xv: i32 = xq32[m * K32 + grp * 32 + j];
                        dot_q80 += xv * @as(i32, wq_q80[n * K32 + grp * 32 + j]);
                        const byte = wp_mx[moff + (j >> 1)];
                        const nib: usize = if ((j & 1) != 0) (byte >> 4) else (byte & 0xF);
                        dot_mx += xv * @as(i32, MXFP4_E2M1_X2_I8[nib]);
                    }
                    const sxf: f64 = xs32[m * NB32 + grp];
                    acc_q80 += sxf * @as(f64, dw_q80[n * NB32 + grp]) * @as(f64, @floatFromInt(dot_q80));
                    acc_mx += sxf * mxfp4E8m0HalfF64(wp_mx[moff + 16]) * @as(f64, @floatFromInt(dot_mx));
                }
                try std.testing.expect(bf16UlpDiff(g_q80[m * N32 + n], qs.f32ToBf16(@floatCast(acc_q80))) <= 1);
                try std.testing.expect(bf16UlpDiff(g_mx[m * N32 + n], qs.f32ToBf16(@floatCast(acc_mx))) <= 1);
            }
        }
        try markChecked(op_y_q80);
        try markChecked(op_y_mx);
        try case32.finish();
    }

    // 3. MoE NaxInt8MoeCore typed dispatch (all 8 MoE graphs): grouped BF16 + weighted scatter F32.
    {
        const E: usize = 4;
        const T: usize = 32;
        const exp_offsets_vals = [_]u32{ 0, 0, 5, 42, 74 }; // e0=0, e1=5, e2=37 (> BM=32), e3=32
        const A: usize = 74;
        const N: usize = 71;

        const ti = try a.alloc(u32, A);
        defer a.free(ti);
        const si = try a.alloc(u32, A);
        defer a.free(si);
        const rw = try a.alloc(f32, A);
        defer a.free(rw);
        const sc_zeros = try a.alloc(f32, T * N);
        defer a.free(sc_zeros);
        @memset(sc_zeros, 0.0);
        for (0..A) |row| {
            ti[row] = @intCast((row * 7 + 1) % T);
            si[row] = @intCast((row * 5 + 3) % T);
            rw[row] = rngUniform(&rng, 0.1, 0.9);
        }

        var r_case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x180A_0020 });
        defer r_case.deinit();
        const op_eo = try r_case.input("expert_offsets", .uint32, &.{@intCast(E + 1)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = &exp_offsets_vals },
        });
        const op_ti = try r_case.input("token_indices", .uint32, &.{@intCast(A)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = ti },
        });
        const op_si = try r_case.input("scatter_indices", .uint32, &.{@intCast(A)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = si },
        });
        const op_rw = try r_case.input("route_weights", .float32, &.{@intCast(A)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = rw },
        });
        const routing: disp.MoeRoutingSpec = .{
            .expert_offsets = op_eo.tensor,
            .token_indices = op_ti.tensor,
        };

        // 3a. FG=256 MoE (6 graphs)
        {
            const K: usize = 256;
            const NB: usize = 1;
            const h8_bytes = E * N * NB * 260;

            const xq = try a.alloc(i8, T * K);
            defer a.free(xq);
            const xs = try a.alloc(f32, NB * T);
            defer a.free(xs);
            const wq = try a.alloc(i8, E * N * K);
            defer a.free(wq);
            const ws = try a.alloc(f32, E * NB * N);
            defer a.free(ws);
            const h4p = try a.alloc(u8, E * N * (K / 2));
            defer a.free(h4p);
            const ms64 = try a.alloc(u64, E * N * NB);
            defer a.free(ms64);
            const ms32 = try a.alloc(u32, E * N * NB);
            defer a.free(ms32);
            const h8p = try a.alloc(u8, h8_bytes);
            defer a.free(h8p);

            for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
            for (xs) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
            for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
            for (ws) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
            for (h4p) |*v| v.* = rngByte(&rng);
            for (ms64) |*v| {
                var m64: u64 = 0;
                for (0..16) |g16| m64 |= (@as(u64, rngByte(&rng) & 0xF)) << @intCast(g16 * 4);
                v.* = m64;
            }
            for (ms32) |*v| {
                var m32: u32 = 0;
                for (0..8) |g32| m32 |= (@as(u32, rngByte(&rng) & 0xF)) << @intCast(g32 * 4);
                v.* = m32;
            }
            for (0..E * N) |gn| {
                const off = gn * 260;
                for (0..256) |j| h8p[off + j] = @bitCast(wq[gn * K + j]);
                std.mem.writeInt(u32, h8p[off + 256 ..][0..4], @bitCast(ws[gn]), .little);
            }

            var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x180A_0021 });
            defer case.deinit();
            try allowUnitDims(&case, @as(usize, @intFromBool(NB == 1)));
            const op_xq = try case.input("x_q", .int8, &.{ @intCast(T), @intCast(K) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_i8 = xq },
            });
            const op_xs = try case.input("x_s", .float32, &.{ @intCast(NB), @intCast(T) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = xs },
            });
            const op_wq = try case.input("w_q", .int8, &.{ @intCast(E), @intCast(N), @intCast(K) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_i8 = wq },
            });
            const op_ws = try case.input("w_s", .float32, &.{ @intCast(E), @intCast(NB), @intCast(N) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = ws },
            });
            const op_h4p = try case.input("w_h4p", .uint8, &.{ @intCast(E), @intCast(N), @intCast(K / 2) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u8 = h4p },
            });
            const op_ms64 = try case.input("ms64", .uint64, &.{ @intCast(E), @intCast(N), @intCast(NB) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u64 = ms64 },
            });
            const op_ms32 = try case.input("ms32", .uint32, &.{ @intCast(E), @intCast(N), @intCast(NB) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u32 = ms32 },
            });
            const op_h8 = try case.input("w_h8", .uint8, &.{ @intCast(E), @intCast(N), @intCast(NB * 260) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u8 = h8p },
            });
            const op_y_b256 = try case.output("y_b256", .bfloat16, &.{ @intCast(A), @intCast(N) }, .{ .layout = .packed_no_contract });
            const op_y_b256_sc = try case.inout("y_b256_sc", .float32, &.{ @intCast(T), @intCast(N) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = sc_zeros },
            });
            const op_y_h4l = try case.output("y_h4l", .bfloat16, &.{ @intCast(A), @intCast(N) }, .{ .layout = .packed_no_contract });
            const op_y_h4l_sc = try case.inout("y_h4l_sc", .float32, &.{ @intCast(T), @intCast(N) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = sc_zeros },
            });
            const op_y_h4m = try case.output("y_h4m", .bfloat16, &.{ @intCast(A), @intCast(N) }, .{ .layout = .packed_no_contract });
            const op_y_h8 = try case.output("y_h8", .bfloat16, &.{ @intCast(A), @intCast(N) }, .{ .layout = .packed_no_contract });

            const act_moe256: disp.ActivationSpec = .{ .int8_b256f = .{ .q = op_xq.tensor, .scales = op_xs.tensor } };
            const mw_b256: disp.WeightSpec = .{ .b256f = .{ .qweight = op_wq.tensor, .scales = op_ws.tensor } };
            const mw_h4l: disp.WeightSpec = .{ .hint4l_g16_h256 = .{ .packed_nibbles = op_h4p.tensor, .mscales = op_ms64.tensor, .scales = op_ws.tensor } };
            const mw_h4m: disp.WeightSpec = .{ .hint4m_g32_h256 = .{ .packed_nibbles = op_h4p.tensor, .mscales = op_ms32.tensor, .scales = op_ws.tensor } };
            const mw_h8: disp.WeightSpec = .{ .hint8_h256 = .{ .blocks = op_h8.tensor } };

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            const r_mb = try disp.encodeMoe(ctx.dev, &ctx.pipelines, &enc, routing, act_moe256, mw_b256, .{ .grouped_bf16 = op_y_b256.tensor });
            _ = try disp.encodeMoe(ctx.dev, &ctx.pipelines, &enc, routing, act_moe256, mw_b256, .{ .weighted_scatter_f32 = .{ .scatter_indices = op_si.tensor, .route_weights = op_rw.tensor, .y_out = op_y_b256_sc.tensor } });
            _ = try disp.encodeMoe(ctx.dev, &ctx.pipelines, &enc, routing, act_moe256, mw_h4l, .{ .grouped_bf16 = op_y_h4l.tensor });
            _ = try disp.encodeMoe(ctx.dev, &ctx.pipelines, &enc, routing, act_moe256, mw_h4l, .{ .weighted_scatter_f32 = .{ .scatter_indices = op_si.tensor, .route_weights = op_rw.tensor, .y_out = op_y_h4l_sc.tensor } });
            _ = try disp.encodeMoe(ctx.dev, &ctx.pipelines, &enc, routing, act_moe256, mw_h4m, .{ .grouped_bf16 = op_y_h4m.tensor });
            _ = try disp.encodeMoe(ctx.dev, &ctx.pipelines, &enc, routing, act_moe256, mw_h8, .{ .grouped_bf16 = op_y_h8.tensor });
            enc.end();
            _ = try cb.commitAndWait();

            // Grid Y is derived directly as ceil(total_assignments=74 / BM=32) == 3 (zero untrusted hints).
            try std.testing.expectEqual([3]u32{ 2, 3, 4 }, r_mb.plan.grid);

            // 100%-skewed routing: all A=74 assignments routed to a single expert e2 (3 M-tiles).
            {
                const skewed_offsets = [_]u32{ 0, 0, 0, 74, 74 };
                const skew_sentinel = try a.alloc(u16, A * N);
                defer a.free(skew_sentinel);
                @memset(skew_sentinel, qs.f32ToBf16(-88.0));

                var skew_case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x180A_0022 });
                defer skew_case.deinit();
                const op_eo_skew = try skew_case.input("eo_skew", .uint32, &.{@intCast(E + 1)}, .{
                    .layout = .packed_no_contract,
                    .set = .{ .literal_u32 = &skewed_offsets },
                });
                const op_y_skew = try skew_case.inout("y_skew", .bfloat16, &.{ @intCast(A), @intCast(N) }, .{
                    .layout = .packed_no_contract,
                    .set = .{ .literal_u16 = skew_sentinel },
                });

                const skew_routing: disp.MoeRoutingSpec = .{
                    .expert_offsets = op_eo_skew.tensor,
                    .token_indices = routing.token_indices,
                };
                var cb_skew = try ctx.beginCommandBuffer(true);
                var enc_skew = try cb_skew.beginCompute();
                const r_skew = try disp.encodeMoe(ctx.dev, &ctx.pipelines, &enc_skew, skew_routing, act_moe256, mw_b256, .{ .grouped_bf16 = op_y_skew.tensor });
                enc_skew.end();
                _ = try cb_skew.commitAndWait();
                try std.testing.expectEqual([3]u32{ 2, 3, 4 }, r_skew.plan.grid);

                const g_skew = try op_y_skew.logical(u16);
                for (0..A) |row| {
                    const tok = ti[row];
                    for (0..N) |n| {
                        const gn = 2 * N + n;
                        var db: i32 = 0;
                        for (0..256) |j| db += @as(i32, xq[tok * K + j]) * @as(i32, wq[gn * K + j]);
                        const v = @as(f64, xs[tok]) * @as(f64, ws[gn]) * @as(f64, @floatFromInt(db));
                        try std.testing.expect(bf16UlpDiff(g_skew[row * N + n], qs.f32ToBf16(@floatCast(v))) <= 1);
                    }
                }
                try markChecked(op_y_skew);
                try skew_case.finish();
            }

            const ref_b_sc = try a.alloc(f64, T * N);
            defer a.free(ref_b_sc);
            @memset(ref_b_sc, 0.0);
            const ref_h_sc = try a.alloc(f64, T * N);
            defer a.free(ref_h_sc);
            @memset(ref_h_sc, 0.0);

            const g_mb = try op_y_b256.logical(u16);
            const g_mh4l = try op_y_h4l.logical(u16);
            const g_mh4m = try op_y_h4m.logical(u16);
            const g_mh8 = try op_y_h8.logical(u16);
            for (0..E) |e| {
                for (exp_offsets_vals[e]..exp_offsets_vals[e + 1]) |row| {
                    const tok = ti[row];
                    const dst_tok = si[row];
                    const rwv: f64 = rw[row];
                    for (0..N) |n| {
                        const gn = e * N + n;
                        var db: i32 = 0;
                        var dh4l: i32 = 0;
                        var dh4m: i32 = 0;
                        const m64 = ms64[gn];
                        const m32 = ms32[gn];
                        for (0..256) |j| {
                            const xv: i32 = xq[tok * K + j];
                            db += xv * @as(i32, wq[gn * K + j]);
                            const byte = h4p[gn * (K / 2) + (j >> 1)];
                            const nib: usize = if ((j & 1) != 0) (byte >> 4) else (byte & 0xF);
                            const mg16: usize = @intCast((m64 >> @intCast((j >> 4) * 4)) & 0xF);
                            const mg32: usize = (m32 >> @intCast((j >> 5) * 4)) & 0xF;
                            dh4l += xv * @as(i32, HINT4_LUT_G16[(mg16 << 4) | nib]);
                            dh4m += xv * @as(i32, HINT4_LUT_G32[(mg32 << 4) | nib]);
                        }
                        const s = @as(f64, xs[tok]) * @as(f64, ws[gn]);
                        const vb = s * @as(f64, @floatFromInt(db));
                        const vh4l = s * @as(f64, @floatFromInt(dh4l));
                        const vh4m = s * @as(f64, @floatFromInt(dh4m));
                        const idx = row * N + n;
                        try std.testing.expect(bf16UlpDiff(g_mb[idx], qs.f32ToBf16(@floatCast(vb))) <= 1);
                        try std.testing.expectEqual(g_mb[idx], g_mh8[idx]);
                        try std.testing.expect(bf16UlpDiff(g_mh4l[idx], qs.f32ToBf16(@floatCast(vh4l))) <= 1);
                        try std.testing.expect(bf16UlpDiff(g_mh4m[idx], qs.f32ToBf16(@floatCast(vh4m))) <= 1);
                        ref_b_sc[dst_tok * N + n] += vb * rwv;
                        ref_h_sc[dst_tok * N + n] += vh4l * rwv;
                    }
                }
            }
            const g_mb_sc = try op_y_b256_sc.logical(f32);
            const g_mh_sc = try op_y_h4l_sc.logical(f32);
            for (0..T * N) |i| {
                try std.testing.expect(@abs(@as(f64, g_mb_sc[i]) - ref_b_sc[i]) <= @max(@as(f64, 1e-4), @abs(ref_b_sc[i]) * 1e-4));
                try std.testing.expect(@abs(@as(f64, g_mh_sc[i]) - ref_h_sc[i]) <= @max(@as(f64, 1e-4), @abs(ref_h_sc[i]) * 1e-4));
            }
            try markChecked(op_y_b256);
            try markChecked(op_y_b256_sc);
            try markChecked(op_y_h4l);
            try markChecked(op_y_h4l_sc);
            try markChecked(op_y_h4m);
            try markChecked(op_y_h8);
            try case.finish();
        }

        // 3b. FG=32 MoE MXFP4 (2 graphs: grouped BF16 + weighted scatter F32)
        {
            const Km: usize = 160;
            const NBm: usize = Km / 32;
            const m_bytes = E * N * NBm * 17;

            const mx_xq = try a.alloc(i8, T * Km);
            defer a.free(mx_xq);
            const mx_xs = try a.alloc(f32, T * NBm);
            defer a.free(mx_xs);
            const mx_wp = try a.alloc(u8, m_bytes);
            defer a.free(mx_wp);
            for (mx_xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
            for (mx_xs) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
            for (0..E * N * NBm) |bidx| {
                const off = bidx * 17;
                for (0..16) |bi| mx_wp[off + bi] = rngByte(&rng);
                mx_wp[off + 16] = @as(u8, 123 + (rngByte(&rng) % 7));
            }

            var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x180A_0023 });
            defer case.deinit();
            const op_mx_q = try case.input("mx_q", .int8, &.{ @intCast(T), @intCast(Km) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_i8 = mx_xq },
            });
            const op_mx_s = try case.input("mx_s", .float32, &.{ @intCast(T), @intCast(NBm) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = mx_xs },
            });
            const op_mx_w = try case.input("mx_w", .uint8, &.{ @intCast(E), @intCast(N), @intCast(NBm * 17) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u8 = mx_wp },
            });
            const op_y_mx_grp = try case.output("y_mx_grp", .bfloat16, &.{ @intCast(A), @intCast(N) }, .{ .layout = .packed_no_contract });
            const op_y_mx_sc = try case.inout("y_mx_sc", .float32, &.{ @intCast(T), @intCast(N) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = sc_zeros },
            });

            const act_moemx: disp.ActivationSpec = .{ .int8_g32 = .{ .q = op_mx_q.tensor, .scales = op_mx_s.tensor } };
            const mw_mx: disp.WeightSpec = .{ .mxfp4_g32 = try disp.admitMxfp4G32(op_mx_w.tensor) };
            var cbm = try ctx.beginCommandBuffer(true);
            var encm = try cbm.beginCompute();
            _ = try disp.encodeMoe(ctx.dev, &ctx.pipelines, &encm, routing, act_moemx, mw_mx, .{ .grouped_bf16 = op_y_mx_grp.tensor });
            _ = try disp.encodeMoe(ctx.dev, &ctx.pipelines, &encm, routing, act_moemx, mw_mx, .{ .weighted_scatter_f32 = .{ .scatter_indices = op_si.tensor, .route_weights = op_rw.tensor, .y_out = op_y_mx_sc.tensor } });
            encm.end();
            _ = try cbm.commitAndWait();

            const ref_mx_sc = try a.alloc(f64, T * N);
            defer a.free(ref_mx_sc);
            @memset(ref_mx_sc, 0.0);
            const g_mmx = try op_y_mx_grp.logical(u16);
            for (0..E) |e| {
                for (exp_offsets_vals[e]..exp_offsets_vals[e + 1]) |row| {
                    const tok = ti[row];
                    const dst_tok = si[row];
                    const rwv: f64 = rw[row];
                    for (0..N) |n| {
                        const gn = e * N + n;
                        var acc_f64: f64 = 0.0;
                        for (0..NBm) |grp| {
                            const off = (gn * NBm + grp) * 17;
                            var dot_i32: i32 = 0;
                            for (0..32) |j| {
                                const byte = mx_wp[off + (j >> 1)];
                                const nib: usize = if ((j & 1) != 0) (byte >> 4) else (byte & 0xF);
                                dot_i32 += @as(i32, mx_xq[tok * Km + grp * 32 + j]) * @as(i32, MXFP4_E2M1_X2_I8[nib]);
                            }
                            acc_f64 += @as(f64, mx_xs[tok * NBm + grp]) * mxfp4E8m0HalfF64(mx_wp[off + 16]) * @as(f64, @floatFromInt(dot_i32));
                        }
                        try std.testing.expect(bf16UlpDiff(g_mmx[row * N + n], qs.f32ToBf16(@floatCast(acc_f64))) <= 1);
                        ref_mx_sc[dst_tok * N + n] += acc_f64 * rwv;
                    }
                }
            }
            const g_mmx_sc = try op_y_mx_sc.logical(f32);
            for (0..T * N) |i| {
                try std.testing.expect(@abs(@as(f64, g_mmx_sc[i]) - ref_mx_sc[i]) <= @max(@as(f64, 1e-4), @abs(ref_mx_sc[i]) * 1e-4));
            }
            try markChecked(op_y_mx_grp);
            try markChecked(op_y_mx_sc);
            try case.finish();
        }
        try r_case.finish();
    }

    // 4. Wave-31B NaxInt8GemvCore typed dispatch (all 7 GEMV graphs, incl. M>1 and M>4 gid.y tiling).
    {
        const N: usize = 71;
        const K: usize = 768; // odd NB=3
        const NB: usize = K / 256;
        const M_m1: usize = 3; // > 1 -> tiled over gid.y=3
        const M_m4: usize = 7; // > 4 -> tiled over gid.y=2 (partial 2nd M-tile)
        const h8_bytes = N * NB * 260;

        const xh = try a.alloc(u16, M_m4 * K);
        defer a.free(xh);
        const wq = try a.alloc(i8, N * K);
        defer a.free(wq);
        const ws = try a.alloc(f32, NB * N);
        defer a.free(ws);
        const h4p = try a.alloc(u8, N * (K / 2));
        defer a.free(h4p);
        const ms64 = try a.alloc(u64, N * NB);
        defer a.free(ms64);
        const ms32 = try a.alloc(u32, N * NB);
        defer a.free(ms32);
        const h8p = try a.alloc(u8, h8_bytes);
        defer a.free(h8p);
        const res_h = try a.alloc(u16, M_m1 * N);
        defer a.free(res_h);

        for (xh) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -2.0, 2.0));
        for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
        for (ws) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
        for (h4p) |*v| v.* = rngByte(&rng);
        for (ms64) |*v| {
            var m64: u64 = 0;
            for (0..16) |g16| m64 |= (@as(u64, rngByte(&rng) & 0xF)) << @intCast(g16 * 4);
            v.* = m64;
        }
        for (ms32) |*v| {
            var m32: u32 = 0;
            for (0..8) |g32| m32 |= (@as(u32, rngByte(&rng) & 0xF)) << @intCast(g32 * 4);
            v.* = m32;
        }
        for (0..N) |n| {
            for (0..NB) |blk| {
                const off = (n * NB + blk) * 260;
                for (0..256) |j| h8p[off + j] = @bitCast(wq[n * K + blk * 256 + j]);
                std.mem.writeInt(u32, h8p[off + 256 ..][0..4], @bitCast(ws[blk * N + n]), .little);
            }
        }
        for (res_h) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -3.0, 3.0));

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x180A_0030 });
        defer case.deinit();
        try allowUnitDims(&case, @as(usize, @intFromBool(M_m1 == 1)) + @as(usize, @intFromBool(NB == 1)));
        const op_x_m1 = try case.input("x_m1", .bfloat16, &.{ @intCast(M_m1), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = xh[0 .. M_m1 * K] },
        });
        const op_x_m4 = try case.input("x_m4", .bfloat16, &.{ @intCast(M_m4), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = xh },
        });
        const op_wq = try case.input("w_q", .int8, &.{ @intCast(N), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i8 = wq },
        });
        const op_ws = try case.input("w_s", .float32, &.{ @intCast(NB), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = ws },
        });
        const op_h4p = try case.input("w_h4p", .uint8, &.{ @intCast(N), @intCast(K / 2) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = h4p },
        });
        const op_ms64 = try case.input("ms64", .uint64, &.{ @intCast(N), @intCast(NB) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u64 = ms64 },
        });
        const op_ms32 = try case.input("ms32", .uint32, &.{ @intCast(N), @intCast(NB) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = ms32 },
        });
        const op_h8 = try case.input("w_h8", .uint8, &.{@intCast(h8_bytes)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = h8p },
        });
        const op_res = try case.input("res", .bfloat16, &.{ @intCast(M_m1), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = res_h },
        });
        const op_y_m1 = try case.output("y_m1", .bfloat16, &.{ @intCast(M_m1), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_m4 = try case.output("y_m4", .bfloat16, &.{ @intCast(M_m4), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_h8 = try case.output("y_h8", .bfloat16, &.{ @intCast(M_m1), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_h4l = try case.output("y_h4l", .bfloat16, &.{ @intCast(M_m1), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_h4l_res = try case.output("y_h4l_res", .bfloat16, &.{ @intCast(M_m1), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_h4m = try case.output("y_h4m", .bfloat16, &.{ @intCast(M_m1), @intCast(N) }, .{ .layout = .packed_no_contract });

        const gw_b256: disp.WeightSpec = .{ .b256f = .{ .qweight = op_wq.tensor, .scales = op_ws.tensor } };
        const gw_h8: disp.WeightSpec = .{ .hint8_h256 = .{ .blocks = op_h8.tensor } };
        const gw_h4l: disp.WeightSpec = .{ .hint4l_g16_h256 = .{ .packed_nibbles = op_h4p.tensor, .mscales = op_ms64.tensor, .scales = op_ws.tensor } };
        const gw_h4m: disp.WeightSpec = .{ .hint4m_g32_h256 = .{ .packed_nibbles = op_h4p.tensor, .mscales = op_ms32.tensor, .scales = op_ws.tensor } };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const rg_m1 = try disp.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .m1, .{ .data = op_x_m1.tensor }, gw_b256, .none, op_y_m1.tensor);
        const rg_m4 = try disp.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .m4, .{ .data = op_x_m4.tensor }, gw_b256, .none, op_y_m4.tensor);
        _ = try disp.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .m1, .{ .data = op_x_m1.tensor }, gw_h8, .none, op_y_h8.tensor);
        _ = try disp.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .m1, .{ .data = op_x_m1.tensor }, gw_h4l, .none, op_y_h4l.tensor);
        _ = try disp.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .m1, .{ .data = op_x_m1.tensor }, gw_h4l, .{ .residual_add = .{ .residual = op_res.tensor } }, op_y_h4l_res.tensor);
        _ = try disp.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .m1, .{ .data = op_x_m1.tensor }, gw_h4m, .none, op_y_h4m.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual([3]u32{ 9, 3, 1 }, rg_m1.plan.grid);
        try std.testing.expectEqual([3]u32{ 9, 2, 1 }, rg_m4.plan.grid);

        const g_m1 = try op_y_m1.logical(u16);
        const g_m4 = try op_y_m4.logical(u16);
        const g_h8 = try op_y_h8.logical(u16);
        const g_h4l = try op_y_h4l.logical(u16);
        const g_h4l_res = try op_y_h4l_res.logical(u16);
        const g_h4m = try op_y_h4m.logical(u16);

        for (0..M_m4) |m| {
            for (0..N) |n| {
                var acc_b256: f64 = 0.0;
                for (0..NB) |blk| {
                    var dot: f64 = 0.0;
                    for (0..256) |j| {
                        const k_abs = blk * 256 + j;
                        dot += @as(f64, qs.bf16ToF32(xh[m * K + k_abs])) * @as(f64, @floatFromInt(wq[n * K + k_abs]));
                    }
                    acc_b256 += dot * @as(f64, ws[blk * N + n]);
                }
                try std.testing.expect(bf16UlpDiff(g_m4[m * N + n], qs.f32ToBf16(@floatCast(acc_b256))) <= 1);
                if (m < M_m1) {
                    const idx = m * N + n;
                    try std.testing.expectEqual(g_m1[idx], g_h8[idx]);
                    try std.testing.expect(bf16UlpDiff(g_m1[idx], qs.f32ToBf16(@floatCast(acc_b256))) <= 1);

                    var acc_h4l: f64 = 0.0;
                    var acc_h4m: f64 = 0.0;
                    for (0..NB) |blk| {
                        const m64 = ms64[n * NB + blk];
                        const m32 = ms32[n * NB + blk];
                        var dl: f64 = 0.0;
                        var dm: f64 = 0.0;
                        for (0..256) |j| {
                            const k_abs = blk * 256 + j;
                            const xf: f64 = qs.bf16ToF32(xh[m * K + k_abs]);
                            const byte = h4p[n * (K / 2) + (k_abs >> 1)];
                            const nib: usize = if ((k_abs & 1) != 0) (byte >> 4) else (byte & 0xF);
                            const mg16: usize = @intCast((m64 >> @intCast((j >> 4) * 4)) & 0xF);
                            const mg32: usize = (m32 >> @intCast((j >> 5) * 4)) & 0xF;
                            dl += xf * @as(f64, @floatFromInt(HINT4_LUT_G16[(mg16 << 4) | nib]));
                            dm += xf * @as(f64, @floatFromInt(HINT4_LUT_G32[(mg32 << 4) | nib]));
                        }
                        acc_h4l += dl * @as(f64, ws[blk * N + n]);
                        acc_h4m += dm * @as(f64, ws[blk * N + n]);
                    }
                    try std.testing.expect(bf16UlpDiff(g_h4l[idx], qs.f32ToBf16(@floatCast(acc_h4l))) <= 1);
                    try std.testing.expect(bf16UlpDiff(g_h4l_res[idx], qs.f32ToBf16(@floatCast(acc_h4l + @as(f64, qs.bf16ToF32(res_h[idx]))))) <= 1);
                    try std.testing.expect(bf16UlpDiff(g_h4m[idx], qs.f32ToBf16(@floatCast(acc_h4m))) <= 1);
                }
            }
        }
        try markChecked(op_y_m1);
        try markChecked(op_y_m4);
        try markChecked(op_y_h8);
        try markChecked(op_y_h4l);
        try markChecked(op_y_h4l_res);
        try markChecked(op_y_h4m);
        try case.finish();

        // 4b. GEMV MXFP4->INT8 (M=2 tiled over gid.y, N=71, K=160 odd NB=5)
        const Mm: usize = 2;
        const Km: usize = 160;
        const NBm: usize = Km / 32;
        const m_bytes = N * NBm * 17;
        const xhm = try a.alloc(u16, Mm * Km);
        defer a.free(xhm);
        const wpm = try a.alloc(u8, m_bytes);
        defer a.free(wpm);
        for (xhm) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -2.0, 2.0));
        for (0..N * NBm) |bidx| {
            const off = bidx * 17;
            for (0..16) |bi| wpm[off + bi] = rngByte(&rng);
            wpm[off + 16] = @as(u8, 123 + (rngByte(&rng) % 7));
        }

        var case_mx = try test_operands.Case.init(&ctx, a, .{ .seed = 0x180A_0031 });
        defer case_mx.deinit();
        const op_x_mx = try case_mx.input("x_mx", .bfloat16, &.{ @intCast(Mm), @intCast(Km) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = xhm },
        });
        const op_w_mx = try case_mx.input("w_mx", .uint8, &.{@intCast(m_bytes)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = wpm },
        });
        const op_y_mx = try case_mx.output("y_mx", .bfloat16, &.{ @intCast(Mm), @intCast(N) }, .{ .layout = .packed_no_contract });

        const w_mx_gemv: disp.WeightSpec = .{ .mxfp4_g32 = try disp.admitMxfp4G32(op_w_mx.tensor) };
        var cbm = try ctx.beginCommandBuffer(true);
        var encm = try cbm.beginCompute();
        const rg_mx = try disp.encodeGemv(
            ctx.dev,
            &ctx.pipelines,
            &encm,
            .m1,
            .{ .data = op_x_mx.tensor },
            w_mx_gemv,
            .none,
            op_y_mx.tensor,
        );
        encm.end();
        _ = try cbm.commitAndWait();
        try std.testing.expectEqual([3]u32{ 2, 2, 1 }, rg_mx.plan.grid);

        const g_gmx = try op_y_mx.logical(u16);
        for (0..Mm) |m| {
            for (0..N) |n| {
                var acc_f64: f64 = 0.0;
                for (0..NBm) |grp| {
                    const off = (n * NBm + grp) * 17;
                    var dot: f64 = 0.0;
                    for (0..32) |j| {
                        const byte = wpm[off + (j >> 1)];
                        const nib: usize = if ((j & 1) != 0) (byte >> 4) else (byte & 0xF);
                        dot += @as(f64, qs.bf16ToF32(xhm[m * Km + grp * 32 + j])) * @as(f64, @floatFromInt(MXFP4_E2M1_X2_I8[nib]));
                    }
                    acc_f64 += dot * mxfp4E8m0HalfF64(wpm[off + 16]);
                }
                try std.testing.expect(bf16UlpDiff(g_gmx[m * N + n], qs.f32ToBf16(@floatCast(acc_f64))) <= 1);
            }
        }
        try markChecked(op_y_mx);
        try case_mx.finish();
    }

    // 5. Fail-closed runtime refusal checks on live encoder across dense, MoE, and GEMV.
    {
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x180A_0040 });
        defer case.deinit();
        try allowUnitDims(&case, 1);
        const op_xq = try case.input("x_q", .int8, &.{ 16, 256 }, .{ .layout = .packed_no_contract });
        const op_xq_bad = try case.input("x_q_bad", .int8, &.{ 16, 128 }, .{ .layout = .packed_no_contract });
        const op_xs = try case.input("x_s", .float32, &.{ 1, 16 }, .{ .layout = .packed_no_contract });
        const op_xrot = try case.input("x_rot", .bfloat16, &.{ 16, 256 }, .{ .layout = .packed_no_contract });
        const op_wq = try case.input("w_q", .int8, &.{ 64, 256 }, .{ .layout = .packed_no_contract });
        const op_ws = try case.input("w_s", .float32, &.{ 1, 64 }, .{ .layout = .packed_no_contract });
        const op_wq80 = try case.input("w_q80", .uint8, &.{64 * 34}, .{ .layout = .packed_no_contract });
        const op_bias = try case.input("bias", .bfloat16, &.{64}, .{ .layout = .packed_no_contract });
        const op_y = try case.output("y_out", .bfloat16, &.{ 16, 64 }, .{ .layout = .packed_no_contract });
        const op_eo = try case.input("eo", .uint32, &.{2}, .{ .layout = .packed_no_contract });
        const op_ti = try case.input("ti", .uint32, &.{16}, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(
            error.UnsupportedComposition,
            disp.encode(ctx.dev, &ctx.pipelines, &enc, .{ .int8_g32 = .{ .q = op_xq.tensor, .scales = op_xs.tensor } }, .{ .gguf_q8_0 = .{ .blocks = op_wq80.tensor } }, .{ .bias_add = .{ .bias = op_bias.tensor } }, op_y.tensor),
        );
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
            disp.encodeMoe(ctx.dev, &ctx.pipelines, &enc, .{ .expert_offsets = op_eo.tensor, .token_indices = op_ti.tensor }, .{ .int8_g32 = .{ .q = op_xq.tensor, .scales = op_xs.tensor } }, .{ .gguf_q8_0 = .{ .blocks = op_wq80.tensor } }, .{ .grouped_bf16 = op_y.tensor }),
        );
        try std.testing.expectError(
            error.UnsupportedComposition,
            disp.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .m4, .{ .data = op_xrot.tensor }, .{ .b256f = .{ .qweight = op_wq.tensor, .scales = op_ws.tensor } }, .{ .bias_add = .{ .bias = op_bias.tensor } }, op_y.tensor),
        );
        enc.end();
        cb.release();
        try markChecked(op_y);
        try case.finish();
    }
}

fn splitMxfp4FromInterleavedInt8(interleaved: []const u8, nibbles_out: []u8, scales_out: []u8) void {
    const num_blocks = scales_out.len;
    std.debug.assert(interleaved.len == num_blocks * 17);
    std.debug.assert(nibbles_out.len == num_blocks * 16);
    for (0..num_blocks) |b| {
        @memcpy(nibbles_out[b * 16 .. (b + 1) * 16], interleaved[b * 17 .. b * 17 + 16]);
        scales_out[b] = interleaved[b * 17 + 16];
    }
}

test "gpu: nax_int8 zero-copy split mxfp4 (u8 & u32 nibbles) 0-ULP bit-exact parity vs interleaved across dense, GEMV, and skewed MoE" {
    const nax_int8 = @import("quickgroup_nax_int8");
    const disp = nax_int8.dispatch;

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 split MXFP4 0-ULP parity")) return;

    // 1. Live Metal PSO occupancy-floor gate for all 4 new nax_int8 split-MXFP4 PSOs.
    const split_ids = [_]disp.GraphId{
        .gemm_mxfp4_split_bf16,
        .moe_mxfp4_split_bf16,
        .moe_mxfp4_split_scatter_f32,
        .gemv_mxfp4_split_m1_bf16,
    };
    for (split_ids) |gid| {
        const sel = disp.SUPPORTED_COMPOSITIONS[@backingInt(gid)];
        const compiled = try disp.compileAndValidatePipeline(ctx.dev, &ctx.pipelines, sel);
        const static_tg_bytes = compiled.metrics.static_tg_memory_bytes orelse return error.OccupancyFloorFailed;
        try std.testing.expectEqual(@as(u32, 32), compiled.metrics.thread_execution_width);
        try std.testing.expect(compiled.metrics.max_total_threads_per_threadgroup >= sel.occupancy.required_tg_threads);
        try std.testing.expect(static_tg_bytes > 0 and static_tg_bytes <= disp.MAX_STATIC_TG_SRAM_BYTES);
        if (sel.core_kind == .dense_gemm) {
            try std.testing.expectEqual(@as(u32, 14336), static_tg_bytes);
        }
    }

    const a = std.testing.allocator;
    var rng = test_operands.Rng.init(0x18F4_5F17_9C21);

    // 2. Dense NaxMatmulCore (FG=32): normal shapes + NB=5 > SG_B=4 + explicit e8m0 = {0, 1, 127, 254, 255}.
    const DenseCase = struct { m: usize, n: usize, k: usize, edge_e8m0: bool };
    const dense_cases = [_]DenseCase{
        .{ .m = 64, .n = 64, .k = 128, .edge_e8m0 = false },
        .{ .m = 37, .n = 71, .k = 160, .edge_e8m0 = false }, // unaligned M/N + odd NB=5 > SG_B=4
        .{ .m = 129, .n = 71, .k = 64, .edge_e8m0 = false },
        .{ .m = 16, .n = 35, .k = 64, .edge_e8m0 = true },
    };

    for (dense_cases, 0..) |tc, ci| {
        const M = tc.m;
        const N = tc.n;
        const K = tc.k;
        const nb = K / 32;

        const xq = try a.alloc(i8, M * K);
        defer a.free(xq);
        const xs = try a.alloc(f32, M * nb);
        defer a.free(xs);
        const blk = try a.alloc(u8, N * nb * 17);
        defer a.free(blk);
        const nib = try a.alloc(u8, N * (K / 2));
        defer a.free(nib);
        const nib_u32 = try a.alloc(u32, N * (K / 8));
        defer a.free(nib_u32);
        const scl = try a.alloc(u8, N * nb);
        defer a.free(scl);

        if (tc.edge_e8m0) {
            for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, 10.0, 100.0))));
            for (0..M) |mi| {
                const sv: f32 = switch (mi & 3) {
                    0 => @floatCast(std.math.ldexp(@as(f64, 1.0), 100)), // e8m0=0,1 nonzero FTZ-safe
                    1 => 0.01, // e8m0=127 normal
                    2 => @floatCast(std.math.ldexp(@as(f64, 1.0), -120)), // e8m0=254 finite BF16
                    else => 0.02,
                };
                for (0..nb) |g| xs[mi * nb + g] = sv;
            }
            const edge_e8 = [_]u8{ 0, 1, 127, 253, 255 };
            for (0..N) |ni| {
                const e8 = edge_e8[ni % edge_e8.len];
                for (0..nb) |g| {
                    const off = (ni * nb + g) * 17;
                    for (0..16) |bi| blk[off + bi] = if (e8 == 253 or e8 == 255) 0x55 else rngByte(&rng);
                    blk[off + 16] = e8;
                }
            }
        } else {
            for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
            for (xs) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
            for (0..N * nb) |bi| {
                const off = bi * 17;
                for (0..16) |j| blk[off + j] = rngByte(&rng);
                blk[off + 16] = @as(u8, 123 + (rngByte(&rng) % 7));
            }
        }
        splitMxfp4FromInterleavedInt8(blk, nib, scl);
        for (0..nib_u32.len) |wi| {
            nib_u32[wi] = std.mem.readInt(u32, nib[wi * 4 ..][0..4], .little);
        }

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x180B_0000 + @as(u64, ci) });
        defer case.deinit();
        try allowUnitDims(&case, @as(usize, @intFromBool(M == 1)) + @as(usize, @intFromBool(nb == 1)));
        const op_xq = try case.input("x_q", .int8, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i8 = xq },
        });
        const op_xs = try case.input("x_s", .float32, &.{ @intCast(M), @intCast(nb) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs },
        });
        const op_w_blk = try case.input("w_blk", .uint8, &.{ @intCast(N), @intCast(nb * 17) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = blk },
        });
        const op_w_nib_u8 = try case.input("w_nib_u8", .uint8, &.{ @intCast(N), @intCast(K / 2) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = nib },
        });
        const op_w_nib_u32 = try case.input("w_nib_u32", .uint32, &.{ @intCast(N), @intCast(K / 8) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = nib_u32 },
        });
        const op_w_scl = try case.input("w_scl", .uint8, &.{ @intCast(N), @intCast(nb) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = scl },
        });
        const op_y_ref = try case.output("y_ref", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_u8 = try case.output("y_u8", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_u32 = try case.output("y_u32", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        const act: disp.ActivationSpec = .{ .int8_g32 = .{ .q = op_xq.tensor, .scales = op_xs.tensor } };
        const scans_before = disp.mxfp4AdmissionScanCount();
        const w_blk: disp.WeightSpec = .{ .mxfp4_g32 = try disp.admitMxfp4G32(op_w_blk.tensor) };
        const w_u8: disp.WeightSpec = .{ .mxfp4_split_int8 = try disp.admitMxfp4Split(op_w_nib_u8.tensor, op_w_scl.tensor) };
        const w_u32: disp.WeightSpec = .{ .mxfp4_split_int8 = try disp.admitMxfp4Split(op_w_nib_u32.tensor, op_w_scl.tensor) };
        const scans_after_admit = disp.mxfp4AdmissionScanCount();
        try std.testing.expectEqual(scans_before + 3, scans_after_admit);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        // Encode the same admitted weights twice to prove PD5 admission scans once per weight,
        // never per dispatch (`encode` performs 0 host scale scans on first and second encode).
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, act, w_blk, .none, op_y_ref.tensor);
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, act, w_blk, .none, op_y_ref.tensor);
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, act, w_u8, .none, op_y_u8.tensor);
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, act, w_u8, .none, op_y_u8.tensor);
        _ = try disp.encode(ctx.dev, &ctx.pipelines, &enc, act, w_u32, .none, op_y_u32.tensor);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqual(scans_after_admit, disp.mxfp4AdmissionScanCount());

        const g_ref = try op_y_ref.logical(u16);
        const g_u8 = try op_y_u8.logical(u16);
        const g_u32 = try op_y_u32.logical(u16);
        try std.testing.expectEqualSlices(u16, g_ref, g_u8);
        try std.testing.expectEqualSlices(u16, g_ref, g_u32);
        if (tc.edge_e8m0) {
            // Confirm e8m0=0 flushes to 0.0 (Metal DAZ/FTZ matching MLX P1), e8m0=1 is nonzero on row 0,
            // e8m0=253 is finite nonzero on row 2, and e8m0=255 is NaN on col 4.
            try std.testing.expectEqual(@as(f32, 0.0), qs.bf16ToF32(g_u8[0 * N + 0]));
            try std.testing.expect(qs.bf16ToF32(g_u8[0 * N + 1]) != 0.0 and !std.math.isNan(qs.bf16ToF32(g_u8[0 * N + 1])));
            try std.testing.expect(qs.bf16ToF32(g_u8[2 * N + 3]) != 0.0 and !std.math.isNan(qs.bf16ToF32(g_u8[2 * N + 3])));
            try std.testing.expect(std.math.isNan(qs.bf16ToF32(g_u8[1 * N + 4])));
            // Confirm PD5 refuses e8m0=254 and unreadable host bytes at weight admission on both dense formats.
            blk[16] = 254;
            scl[0] = 254;
            const bad_blk_op = try case.input("bad_blk", .uint8, &.{ @intCast(N), @intCast(nb * 17) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u8 = blk },
            });
            const bad_scl_op = try case.input("bad_scl", .uint8, &.{ @intCast(N), @intCast(nb) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u8 = scl },
            });
            var unread_blk_t = op_w_blk.tensor;
            unread_blk_t.tensor_loc.buffer.host_ptr = null;
            var unread_scl_t = op_w_scl.tensor;
            unread_scl_t.tensor_loc.buffer.host_ptr = null;
            try std.testing.expectError(error.UnsupportedMxfp4Scale254, disp.admitMxfp4G32(bad_blk_op.tensor));
            try std.testing.expectError(error.UnsupportedMxfp4Scale254, disp.admitMxfp4Split(op_w_nib_u8.tensor, bad_scl_op.tensor));
            try std.testing.expectError(error.UnreadableMxfp4Weight, disp.admitMxfp4G32(unread_blk_t));
            try std.testing.expectError(error.UnreadableMxfp4Weight, disp.admitMxfp4Split(op_w_nib_u8.tensor, unread_scl_t));
        }
        try markChecked(op_y_ref);
        try markChecked(op_y_u8);
        try markChecked(op_y_u32);
        try case.finish();
    }

    // 3. Wave-31B Decode GEMV (M = 1, 3, 5) including e8m0 = {0, 1, 127, 254, 255}.
    const GemvCase = struct { m: usize, n: usize, k: usize, edge_e8m0: bool };
    const gemv_cases = [_]GemvCase{
        .{ .m = 1, .n = 71, .k = 160, .edge_e8m0 = false },
        .{ .m = 3, .n = 130, .k = 96, .edge_e8m0 = false },
        .{ .m = 5, .n = 71, .k = 160, .edge_e8m0 = false },
        .{ .m = 5, .n = 35, .k = 64, .edge_e8m0 = true },
    };

    for (gemv_cases, 0..) |tc, ci| {
        const M = tc.m;
        const N = tc.n;
        const K = tc.k;
        const nb = K / 32;

        const xh = try a.alloc(u16, M * K);
        defer a.free(xh);
        const blk = try a.alloc(u8, N * nb * 17);
        defer a.free(blk);
        const nib = try a.alloc(u8, N * (K / 2));
        defer a.free(nib);
        const nib_u32 = try a.alloc(u32, N * (K / 8));
        defer a.free(nib_u32);
        const scl = try a.alloc(u8, N * nb);
        defer a.free(scl);

        if (tc.edge_e8m0) {
            for (0..M) |mi| {
                const mag: f32 = switch (mi % 3) {
                    0 => @floatCast(std.math.ldexp(@as(f64, 1.0), 115)), // brings e8m0=0/1 into normal BF16
                    1 => 1.0,
                    else => @floatCast(std.math.ldexp(@as(f64, 1.0), -115)), // keeps e8m0=254 finite in BF16
                };
                for (0..K) |ki| xh[mi * K + ki] = qs.f32ToBf16(rngUniform(&rng, 0.25, 1.0) * mag);
            }
            const edge_e8 = [_]u8{ 0, 1, 127, 253, 255 };
            for (0..N) |ni| {
                const e8 = edge_e8[ni % edge_e8.len];
                for (0..nb) |g| {
                    const off = (ni * nb + g) * 17;
                    for (0..16) |bi| blk[off + bi] = if (e8 == 253 or e8 == 255) 0x55 else rngByte(&rng);
                    blk[off + 16] = e8;
                }
            }
        } else {
            for (xh) |*v| v.* = qs.f32ToBf16(rngUniform(&rng, -2.0, 2.0));
            for (0..N * nb) |bi| {
                const off = bi * 17;
                for (0..16) |j| blk[off + j] = rngByte(&rng);
                blk[off + 16] = @as(u8, 123 + (rngByte(&rng) % 7));
            }
        }
        splitMxfp4FromInterleavedInt8(blk, nib, scl);
        for (0..nib_u32.len) |wi| {
            nib_u32[wi] = std.mem.readInt(u32, nib[wi * 4 ..][0..4], .little);
        }

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x180B_0010 + @as(u64, ci) });
        defer case.deinit();
        try allowUnitDims(&case, @as(usize, @intFromBool(M == 1)) + @as(usize, @intFromBool(nb == 1)));
        const op_x = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = xh },
        });
        const op_w_blk = try case.input("w_blk", .uint8, &.{ @intCast(N), @intCast(nb * 17) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = blk },
        });
        const op_w_nib_u8 = try case.input("w_nib_u8", .uint8, &.{ @intCast(N), @intCast(K / 2) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = nib },
        });
        const op_w_nib_u32 = try case.input("w_nib_u32", .uint32, &.{ @intCast(N), @intCast(K / 8) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = nib_u32 },
        });
        const op_w_scl = try case.input("w_scl", .uint8, &.{ @intCast(N), @intCast(nb) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = scl },
        });
        const op_y_ref = try case.output("y_ref", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_u8 = try case.output("y_u8", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const op_y_u32 = try case.output("y_u32", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        const gact: disp.Bf16Activation = .{ .data = op_x.tensor };
        const gemv_scans_before = disp.mxfp4AdmissionScanCount();
        const w_blk: disp.WeightSpec = .{ .mxfp4_g32 = try disp.admitMxfp4G32(op_w_blk.tensor) };
        const w_u8: disp.WeightSpec = .{ .mxfp4_split_int8 = try disp.admitMxfp4Split(op_w_nib_u8.tensor, op_w_scl.tensor) };
        const w_u32: disp.WeightSpec = .{ .mxfp4_split_int8 = try disp.admitMxfp4Split(op_w_nib_u32.tensor, op_w_scl.tensor) };
        const gemv_scans_after = disp.mxfp4AdmissionScanCount();
        try std.testing.expectEqual(gemv_scans_before + 3, gemv_scans_after);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try disp.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .m1, gact, w_blk, .none, op_y_ref.tensor);
        _ = try disp.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .m1, gact, w_blk, .none, op_y_ref.tensor);
        _ = try disp.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .m1, gact, w_u8, .none, op_y_u8.tensor);
        _ = try disp.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .m1, gact, w_u32, .none, op_y_u32.tensor);
        _ = try disp.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .m1, gact, w_u32, .none, op_y_u32.tensor);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqual(gemv_scans_after, disp.mxfp4AdmissionScanCount());

        const g_ref = try op_y_ref.logical(u16);
        const g_u8 = try op_y_u8.logical(u16);
        const g_u32 = try op_y_u32.logical(u16);
        try std.testing.expectEqualSlices(u16, g_ref, g_u8);
        try std.testing.expectEqualSlices(u16, g_ref, g_u32);
        if (tc.edge_e8m0) {
            try std.testing.expectEqual(@as(f32, 0.0), qs.bf16ToF32(g_u32[0 * N + 0]));
            try std.testing.expect(qs.bf16ToF32(g_u32[0 * N + 1]) != 0.0 and !std.math.isNan(qs.bf16ToF32(g_u32[0 * N + 1])));
            try std.testing.expect(qs.bf16ToF32(g_u32[2 * N + 3]) != 0.0 and !std.math.isNan(qs.bf16ToF32(g_u32[2 * N + 3])));
            try std.testing.expect(std.math.isNan(qs.bf16ToF32(g_u32[1 * N + 4])));
            // Confirm PD5 refuses e8m0=254 at weight admission on both GEMV formats.
            blk[16] = 254;
            scl[0] = 254;
            const bad_blk_op = try case.input("bad_blk_gemv", .uint8, &.{ @intCast(N), @intCast(nb * 17) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u8 = blk },
            });
            const bad_scl_op = try case.input("bad_scl_gemv", .uint8, &.{ @intCast(N), @intCast(nb) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u8 = scl },
            });
            try std.testing.expectError(error.UnsupportedMxfp4Scale254, disp.admitMxfp4G32(bad_blk_op.tensor));
            try std.testing.expectError(error.UnsupportedMxfp4Scale254, disp.admitMxfp4Split(op_w_nib_u32.tensor, bad_scl_op.tensor));
        }
        try markChecked(op_y_ref);
        try markChecked(op_y_u8);
        try markChecked(op_y_u32);
        try case.finish();
    }

    // 4. Skewed MoE NaxInt8MoeCore (DeepSeek-V4.1 hot path): grouped BF16 + weighted scatter F32 (incl. e8m0 = {0, 1, 127, 254, 255}).
    {
        const E: usize = 4;
        const expert_counts = [4]u32{ 0, 1, 35, 12 };
        const A: usize = 48;
        const T: usize = 48; // unique token per assignment -> deterministic 0-ULP scatter-add parity too!
        const N: usize = 135;
        const K: usize = 160; // odd NB=5 > SG_B=4
        const nb: usize = K / 32;

        const eo = try a.alloc(u32, E + 1);
        defer a.free(eo);
        const ti = try a.alloc(u32, A);
        defer a.free(ti);
        const rw = try a.alloc(f32, A);
        defer a.free(rw);
        const xq = try a.alloc(i8, T * K);
        defer a.free(xq);
        const xs = try a.alloc(f32, T * nb);
        defer a.free(xs);
        const blk = try a.alloc(u8, E * N * nb * 17);
        defer a.free(blk);
        const nib = try a.alloc(u8, E * N * (K / 2));
        defer a.free(nib);
        const nib_u32 = try a.alloc(u32, E * N * (K / 8));
        defer a.free(nib_u32);
        const scl = try a.alloc(u8, E * N * nb);
        defer a.free(scl);

        eo[0] = 0;
        for (0..E) |e| eo[e + 1] = eo[e] + expert_counts[e];
        for (0..A) |r| {
            ti[r] = @intCast(r);
            rw[r] = rngUniform(&rng, 0.2, 0.8);
        }
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(rngUniform(&rng, -127.0, 127.0))));
        for (xs) |*v| v.* = rngUniform(&rng, 0.002, 0.04);
        for (0..E * N) |row_i| {
            const col_i = row_i % N;
            for (0..nb) |g| {
                const off = (row_i * nb + g) * 17;
                for (0..16) |j| blk[off + j] = rngByte(&rng);
                blk[off + 16] = switch (col_i) {
                    0 => 0,
                    1 => 1,
                    2 => 127,
                    3 => 253,
                    4 => 255,
                    else => @as(u8, 123 + (rngByte(&rng) % 7)),
                };
            }
        }
        splitMxfp4FromInterleavedInt8(blk, nib, scl);
        for (0..nib_u32.len) |wi| {
            nib_u32[wi] = std.mem.readInt(u32, nib[wi * 4 ..][0..4], .little);
        }

        const grp_sentinel = try a.alloc(u16, A * N);
        defer a.free(grp_sentinel);
        @memset(grp_sentinel, qs.f32ToBf16(-55.0));
        const sc_zeros = try a.alloc(f32, T * N);
        defer a.free(sc_zeros);
        @memset(sc_zeros, 0.0);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x180B_0020 });
        defer case.deinit();
        const op_eo = try case.input("expert_offsets", .uint32, &.{@intCast(E + 1)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = eo },
        });
        const op_ti = try case.input("token_indices", .uint32, &.{@intCast(A)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = ti },
        });
        const op_rw = try case.input("route_weights", .float32, &.{@intCast(A)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = rw },
        });
        const op_xq = try case.input("x_q", .int8, &.{ @intCast(T), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i8 = xq },
        });
        const op_xs = try case.input("x_s", .float32, &.{ @intCast(T), @intCast(nb) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs },
        });
        const op_w_blk = try case.input("w_blk", .uint8, &.{ @intCast(E), @intCast(N), @intCast(nb * 17) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = blk },
        });
        const op_w_nib_u8 = try case.input("w_nib_u8", .uint8, &.{ @intCast(E), @intCast(N), @intCast(K / 2) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = nib },
        });
        const op_w_nib_u32 = try case.input("w_nib_u32", .uint32, &.{ @intCast(E), @intCast(N), @intCast(K / 8) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = nib_u32 },
        });
        const op_w_scl = try case.input("w_scl", .uint8, &.{ @intCast(E), @intCast(N), @intCast(nb) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = scl },
        });
        const op_y_grp_ref = try case.inout("y_grp_ref", .bfloat16, &.{ @intCast(A), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = grp_sentinel },
        });
        const op_y_grp_u8 = try case.inout("y_grp_u8", .bfloat16, &.{ @intCast(A), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = grp_sentinel },
        });
        const op_y_grp_u32 = try case.inout("y_grp_u32", .bfloat16, &.{ @intCast(A), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = grp_sentinel },
        });
        const op_y_sc_ref = try case.inout("y_sc_ref", .float32, &.{ @intCast(T), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = sc_zeros },
        });
        const op_y_sc_u32 = try case.inout("y_sc_u32", .float32, &.{ @intCast(T), @intCast(N) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = sc_zeros },
        });

        const routing: disp.MoeRoutingSpec = .{ .expert_offsets = op_eo.tensor, .token_indices = op_ti.tensor };
        const act: disp.ActivationSpec = .{ .int8_g32 = .{ .q = op_xq.tensor, .scales = op_xs.tensor } };
        const moe_scans_before = disp.mxfp4AdmissionScanCount();
        const w_blk: disp.WeightSpec = .{ .mxfp4_g32 = try disp.admitMxfp4G32(op_w_blk.tensor) };
        const w_u8: disp.WeightSpec = .{ .mxfp4_split_int8 = try disp.admitMxfp4Split(op_w_nib_u8.tensor, op_w_scl.tensor) };
        const w_u32: disp.WeightSpec = .{ .mxfp4_split_int8 = try disp.admitMxfp4Split(op_w_nib_u32.tensor, op_w_scl.tensor) };
        const moe_scans_after = disp.mxfp4AdmissionScanCount();
        try std.testing.expectEqual(moe_scans_before + 3, moe_scans_after);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try disp.encodeMoe(ctx.dev, &ctx.pipelines, &enc, routing, act, w_blk, .{ .grouped_bf16 = op_y_grp_ref.tensor });
        _ = try disp.encodeMoe(ctx.dev, &ctx.pipelines, &enc, routing, act, w_u8, .{ .grouped_bf16 = op_y_grp_u8.tensor });
        _ = try disp.encodeMoe(ctx.dev, &ctx.pipelines, &enc, routing, act, w_u32, .{ .grouped_bf16 = op_y_grp_u32.tensor });
        _ = try disp.encodeMoe(ctx.dev, &ctx.pipelines, &enc, routing, act, w_blk, .{ .weighted_scatter_f32 = .{ .scatter_indices = op_ti.tensor, .route_weights = op_rw.tensor, .y_out = op_y_sc_ref.tensor } });
        _ = try disp.encodeMoe(ctx.dev, &ctx.pipelines, &enc, routing, act, w_u32, .{ .weighted_scatter_f32 = .{ .scatter_indices = op_ti.tensor, .route_weights = op_rw.tensor, .y_out = op_y_sc_u32.tensor } });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqual(moe_scans_after, disp.mxfp4AdmissionScanCount());

        const grp_ref = try op_y_grp_ref.logical(u16);
        const grp_u8 = try op_y_grp_u8.logical(u16);
        const grp_u32 = try op_y_grp_u32.logical(u16);
        try std.testing.expectEqualSlices(u16, grp_ref, grp_u8);
        try std.testing.expectEqualSlices(u16, grp_ref, grp_u32);
        // Column 4 (e8m0=255) must propagate NaN on every active row.
        for (0..A) |r| {
            try std.testing.expect(std.math.isNan(qs.bf16ToF32(grp_u32[r * N + 4])));
        }
        const sc_ref = try op_y_sc_ref.logical(f32);
        const sc_u32 = try op_y_sc_u32.logical(f32);
        const sc_ref_bits = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(sc_ref));
        const sc_u32_bits = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(sc_u32));
        try std.testing.expectEqualSlices(u32, sc_ref_bits, sc_u32_bits);
        // Confirm PD5 refuses e8m0=254 at weight admission on both MoE formats.
        blk[16] = 254;
        scl[0] = 254;
        const bad_blk_op = try case.input("bad_blk_moe", .uint8, &.{ @intCast(E), @intCast(N), @intCast(nb * 17) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = blk },
        });
        const bad_scl_op = try case.input("bad_scl_moe", .uint8, &.{ @intCast(E), @intCast(N), @intCast(nb) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = scl },
        });
        try std.testing.expectError(error.UnsupportedMxfp4Scale254, disp.admitMxfp4G32(bad_blk_op.tensor));
        try std.testing.expectError(error.UnsupportedMxfp4Scale254, disp.admitMxfp4Split(op_w_nib_u32.tensor, bad_scl_op.tensor));
        try markChecked(op_y_grp_ref);
        try markChecked(op_y_grp_u8);
        try markChecked(op_y_grp_u32);
        try markChecked(op_y_sc_ref);
        try markChecked(op_y_sc_u32);
        try case.finish();
    }
    std.debug.print("[nax_int8_mxfp4_split] 0-ULP bit-exact parity + occupancy gate passed across dense, GEMV, and skewed MoE\n", .{});
}

fn fwht256Ref(v: *[256]f32) void {
    var step: usize = 1;
    while (step < 256) : (step <<= 1) {
        var i: usize = 0;
        while (i < 256) : (i += step * 2) {
            for (0..step) |j| {
                const a = v[i + j];
                const b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    const inv: f32 = @bitCast(@as(u32, 0x3D800000));
    for (v) |*x| x.* *= inv;
}

fn rneClampI8(x: f32) i8 {
    const lower = @floor(x);
    const frac = x - lower;
    const base_i: i32 = @intFromFloat(lower);
    const rne_i: i32 = if (frac > 0.5 or (frac == 0.5 and (@mod(base_i, 2) != 0))) base_i + 1 else base_i;
    return @intCast(std.math.clamp(rne_i, -127, 127));
}

fn cpuB256fElemBf16(
    xq: []const i8,
    wq: []const i8,
    xs_bm: []const f32,
    ws_bm: []const f32,
    M: usize,
    N: usize,
    K: usize,
    m: usize,
    n: usize,
) u16 {
    const FG: usize = 256;
    const NB = K / FG;
    var acc: f32 = 0.0;
    for (0..NB) |blk| {
        var dot: i32 = 0;
        const k0 = blk * FG;
        for (0..FG) |kk| {
            dot += @as(i32, xq[m * K + k0 + kk]) * @as(i32, wq[n * K + k0 + kk]);
        }
        acc = @mulAdd(f32, @as(f32, @floatFromInt(dot)), xs_bm[blk * M + m] * ws_bm[blk * N + n], acc);
    }
    return qs.f32ToBf16(acc);
}

fn cpuBrElemBf16(
    xq: []const i8,
    wq: []const i8,
    xs_bm: []const f32,
    ws_row: []const f32,
    M: usize,
    K: usize,
    m: usize,
    n: usize,
) u16 {
    const FG: usize = 256;
    const NB = K / FG;
    var acc: f32 = 0.0;
    for (0..NB) |blk| {
        var dot: i32 = 0;
        const k0 = blk * FG;
        for (0..FG) |kk| {
            dot += @as(i32, xq[m * K + k0 + kk]) * @as(i32, wq[n * K + k0 + kk]);
        }
        acc = @mulAdd(f32, @as(f32, @floatFromInt(dot)), xs_bm[blk * M + m], acc);
    }
    return qs.f32ToBf16(acc * ws_row[n]);
}

test "gpu: nax_int8 Qwen4 narrow M16 BN32/BN64 (mixed & xsbm) 0-ULP bit-exact parity vs CPU reference" {
    const g = @import("quickgroup_nax_int8").graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 Qwen4 narrow M16 GPU parity")) return;

    const pso_bn32 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_narrow_m16_bn32_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_narrow_m16_bn32_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_narrow_m16_bn32_bf16_metal_math_mode,
    });
    const pso_bn32_xsbm = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_narrow_m16_bn32_xsbm_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_narrow_m16_bn32_xsbm_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_narrow_m16_bn32_xsbm_bf16_metal_math_mode,
    });
    const pso_bn64 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_narrow_m16_bn64_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_narrow_m16_bn64_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_narrow_m16_bn64_bf16_metal_math_mode,
    });
    const pso_bn64_xsbm = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_narrow_m16_bn64_xsbm_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_narrow_m16_bn64_xsbm_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_narrow_m16_bn64_xsbm_bf16_metal_math_mode,
    });

    for ([_]qs.Pipeline{ pso_bn32, pso_bn32_xsbm, pso_bn64, pso_bn64_xsbm }) |pso| {
        try std.testing.expectEqual(@as(u32, 32), pso.simd_width);
        try std.testing.expect(pso.max_tg_threads >= 128);
        try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso.math_mode);
    }

    // 1. BN=32 pair (M=23 crosses 2 BM=16 tiles with 7 tail rows; N=96 = 3 BN=32 tiles; K=512 = 2 blocks)
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6670_1001 });
        defer case.deinit();

        const d = try case.dims(.{ .M = 23, .N = 96, .K = 512, .NB = 2 });
        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);
        const NB: usize = @intCast(d.NB);

        const x_q = try case.input("x_q", .int8, &.{ d.M, d.K }, .{ .layout = .packed_no_contract });
        const w_q = try case.input("w_q", .int8, &.{ d.N, d.K }, .{ .layout = .packed_no_contract });

        var s_rng = test_operands.Rng.init(0x6670_1002);
        const xs_bm_host = try std.testing.allocator.alloc(f32, NB * M);
        defer std.testing.allocator.free(xs_bm_host);
        const xs_rm_host = try std.testing.allocator.alloc(f32, M * NB);
        defer std.testing.allocator.free(xs_rm_host);
        for (0..NB) |blk| {
            for (0..M) |m| {
                const sv = rngUniform(&s_rng, 0.002, 0.04);
                xs_bm_host[blk * M + m] = sv;
                xs_rm_host[m * NB + blk] = sv;
            }
        }
        const ws_bm_host = try std.testing.allocator.alloc(f32, NB * N);
        defer std.testing.allocator.free(ws_bm_host);
        for (ws_bm_host) |*v| v.* = rngUniform(&s_rng, 0.002, 0.04);

        const x_s_rm = try case.input("x_s_rm", .float32, &.{ d.M, d.NB }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs_rm_host },
        });
        const x_s_bm = try case.input("x_s_bm", .float32, &.{ d.NB, d.M }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs_bm_host },
        });
        const w_s = try case.input("w_s", .float32, &.{ d.NB, d.N }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = ws_bm_host },
        });
        const y_mixed = try case.output("y_mixed", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
        const y_xsbm = try case.output("y_xsbm", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });

        const p_mixed: g.NaxGemmI8NarrowM16Bn32Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const p_xsbm: g.NaxGemmI8NarrowM16Bn32XsbmBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const ntgs: u32 = @intCast(((M + 15) / 16) * (N / 32));

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();

        try enc.bindPipeline(tt, pso_bn32);
        try enc.setTensorReadOnly(x_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_bf16.single, "x_q"));
        try enc.setTensorReadOnly(w_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_bf16.single, "w_q"));
        try enc.setTensorReadOnly(x_s_rm.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_bf16.single, "x_s"));
        try enc.setTensorReadOnly(w_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_bf16.single, "w_s"));
        try enc.setTensor(y_mixed.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8NarrowM16Bn32Bf16Params, &p_mixed, fusionParamsSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_bf16.single));
        try enc.launchThreadgroups(tt, .{ ntgs, 1, 1 }, .{ 128, 1, 1 });

        try enc.bindPipeline(tt, pso_bn32_xsbm);
        try enc.setTensorReadOnly(x_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16.single, "x_q"));
        try enc.setTensorReadOnly(w_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16.single, "w_q"));
        try enc.setTensorReadOnly(x_s_bm.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16.single, "x_s"));
        try enc.setTensorReadOnly(w_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16.single, "w_s"));
        try enc.setTensor(y_xsbm.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8NarrowM16Bn32XsbmBf16Params, &p_xsbm, fusionParamsSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16.single));
        try enc.launchThreadgroups(tt, .{ ntgs, 1, 1 }, .{ 128, 1, 1 });

        enc.end();
        _ = try cb.commitAndWait();

        const xq = try x_q.logical(i8);
        const wq = try w_q.logical(i8);
        const want = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(want);
        for (0..M) |m| {
            for (0..N) |n| {
                want[m * N + n] = cpuB256fElemBf16(xq, wq, xs_bm_host, ws_bm_host, M, N, K, m, n);
            }
        }
        try y_mixed.expectEqual(u16, want);
        try y_xsbm.expectSameAs(u16, y_mixed);
        try y_xsbm.expectEqual(u16, want);
        try case.finish();
    }

    // 2. BN=64 pair (M=23 crosses 2 BM=16 tiles with 7 tail rows; N=192 = 3 BN=64 tiles; K=512 = 2 blocks)
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6670_1003 });
        defer case.deinit();

        const d = try case.dims(.{ .M = 23, .N = 192, .K = 512, .NB = 2 });
        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);
        const NB: usize = @intCast(d.NB);

        const x_q = try case.input("x_q", .int8, &.{ d.M, d.K }, .{ .layout = .packed_no_contract });
        const w_q = try case.input("w_q", .int8, &.{ d.N, d.K }, .{ .layout = .packed_no_contract });

        var s_rng = test_operands.Rng.init(0x6670_1004);
        const xs_bm_host = try std.testing.allocator.alloc(f32, NB * M);
        defer std.testing.allocator.free(xs_bm_host);
        const xs_rm_host = try std.testing.allocator.alloc(f32, M * NB);
        defer std.testing.allocator.free(xs_rm_host);
        for (0..NB) |blk| {
            for (0..M) |m| {
                const sv = rngUniform(&s_rng, 0.002, 0.04);
                xs_bm_host[blk * M + m] = sv;
                xs_rm_host[m * NB + blk] = sv;
            }
        }
        const ws_bm_host = try std.testing.allocator.alloc(f32, NB * N);
        defer std.testing.allocator.free(ws_bm_host);
        for (ws_bm_host) |*v| v.* = rngUniform(&s_rng, 0.002, 0.04);

        const x_s_rm = try case.input("x_s_rm", .float32, &.{ d.M, d.NB }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs_rm_host },
        });
        const x_s_bm = try case.input("x_s_bm", .float32, &.{ d.NB, d.M }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs_bm_host },
        });
        const w_s = try case.input("w_s", .float32, &.{ d.NB, d.N }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = ws_bm_host },
        });
        const y_mixed = try case.output("y_mixed", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
        const y_xsbm = try case.output("y_xsbm", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });

        const p_mixed: g.NaxGemmI8NarrowM16Bn64Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const p_xsbm: g.NaxGemmI8NarrowM16Bn64XsbmBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const ntgs: u32 = @intCast(((M + 15) / 16) * (N / 64));

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();

        try enc.bindPipeline(tt, pso_bn64);
        try enc.setTensorReadOnly(x_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_bf16.single, "x_q"));
        try enc.setTensorReadOnly(w_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_bf16.single, "w_q"));
        try enc.setTensorReadOnly(x_s_rm.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_bf16.single, "x_s"));
        try enc.setTensorReadOnly(w_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_bf16.single, "w_s"));
        try enc.setTensor(y_mixed.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8NarrowM16Bn64Bf16Params, &p_mixed, fusionParamsSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_bf16.single));
        try enc.launchThreadgroups(tt, .{ ntgs, 1, 1 }, .{ 128, 1, 1 });

        try enc.bindPipeline(tt, pso_bn64_xsbm);
        try enc.setTensorReadOnly(x_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16.single, "x_q"));
        try enc.setTensorReadOnly(w_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16.single, "w_q"));
        try enc.setTensorReadOnly(x_s_bm.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16.single, "x_s"));
        try enc.setTensorReadOnly(w_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16.single, "w_s"));
        try enc.setTensor(y_xsbm.tensor, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8NarrowM16Bn64XsbmBf16Params, &p_xsbm, fusionParamsSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16.single));
        try enc.launchThreadgroups(tt, .{ ntgs, 1, 1 }, .{ 128, 1, 1 });

        enc.end();
        _ = try cb.commitAndWait();

        const xq = try x_q.logical(i8);
        const wq = try w_q.logical(i8);
        const want = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(want);
        for (0..M) |m| {
            for (0..N) |n| {
                want[m * N + n] = cpuB256fElemBf16(xq, wq, xs_bm_host, ws_bm_host, M, N, K, m, n);
            }
        }
        try y_mixed.expectEqual(u16, want);
        try y_xsbm.expectSameAs(u16, y_mixed);
        try y_xsbm.expectEqual(u16, want);
        try case.finish();
    }
}

test "gpu: nax_int8 Qwen4 comptime-specialized LIN-04 and MOE-11 graphs 0-ULP bit-exact parity" {
    const g = @import("quickgroup_nax_int8").graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 Qwen4 specialized LIN-04/MOE-11 GPU parity")) return;

    const pso_128x64_spec = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_b256f_128x64_n9856_k2048_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_b256f_128x64_n9856_k2048_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_b256f_128x64_n9856_k2048_bf16_metal_math_mode,
    });
    const pso_128x64_gen = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_b256f_128x64_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_b256f_128x64_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_b256f_128x64_bf16_metal_math_mode,
    });
    const pso_64x128_spec = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_b256f_64x128_n12288_k2048_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_b256f_64x128_n12288_k2048_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_b256f_64x128_n12288_k2048_bf16_metal_math_mode,
    });
    const pso_64x128_gen = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_b256f_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_b256f_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_b256f_bf16_metal_math_mode,
    });
    const pso_br_spec = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_br_n2048_k4096_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_br_n2048_k4096_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_br_n2048_k4096_bf16_metal_math_mode,
    });
    const pso_br_gen = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_br_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_br_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_br_bf16_metal_math_mode,
    });
    const pso_moe11_spec = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_swiglu_fwht_quant_i1024_k2048_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_swiglu_fwht_quant_i1024_k2048_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_swiglu_fwht_quant_i1024_k2048_metal_math_mode,
    });
    const pso_moe11_gen = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_swiglu_fwht_quant_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_swiglu_fwht_quant_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_swiglu_fwht_quant_metal_math_mode,
    });

    for ([_]qs.Pipeline{ pso_128x64_spec, pso_64x128_spec, pso_br_spec, pso_moe11_spec }) |pso| {
        try std.testing.expectEqual(@as(u32, 32), pso.simd_width);
        try std.testing.expect(pso.max_tg_threads >= 256);
        try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso.math_mode);
    }

    // 1. LIN-04 128x64 comptime N=9856, K=2048 (M=133 crosses 2 BM=128 tiles with 5 tail rows)
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6670_2001 });
        defer case.deinit();

        const d = try case.dims(.{ .M = 133, .N = 9856, .K = 2048, .NB = 8 });
        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);
        const NB: usize = @intCast(d.NB);

        const x_q = try case.input("x_q", .int8, &.{ d.M, d.K }, .{ .layout = .packed_no_contract });
        const w_q = try case.input("w_q", .int8, &.{ d.N, d.K }, .{ .layout = .packed_no_contract });
        var s_rng = test_operands.Rng.init(0x6670_2002);
        const xs_host = try std.testing.allocator.alloc(f32, NB * M);
        defer std.testing.allocator.free(xs_host);
        for (xs_host) |*v| v.* = rngUniform(&s_rng, 0.002, 0.04);
        const ws_host = try std.testing.allocator.alloc(f32, NB * N);
        defer std.testing.allocator.free(ws_host);
        for (ws_host) |*v| v.* = rngUniform(&s_rng, 0.002, 0.04);

        const x_s = try case.input("x_s", .float32, &.{ d.NB, d.M }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs_host },
        });
        const w_s = try case.input("w_s", .float32, &.{ d.NB, d.N }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = ws_host },
        });
        const y_spec = try case.output("y_spec", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
        const y_gen = try case.output("y_gen", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });

        const p_spec: g.NaxGemmI8B256f128x64N9856K2048Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const p_gen: g.NaxGemmI8B256f128x64Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const tiles: u32 = @intCast(((M + 127) / 128) * ((N + 63) / 64));

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_128x64_spec);
        try enc.setTensorReadOnly(x_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_n9856_k2048_bf16.single, "x_q"));
        try enc.setTensorReadOnly(w_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_n9856_k2048_bf16.single, "w_q"));
        try enc.setTensorReadOnly(x_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_n9856_k2048_bf16.single, "x_s"));
        try enc.setTensorReadOnly(w_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_n9856_k2048_bf16.single, "w_s"));
        try enc.setTensor(y_spec.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_n9856_k2048_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8B256f128x64N9856K2048Bf16Params, &p_spec, fusionParamsSlot(g.graph_nax_gemm_i8_b256f_128x64_n9856_k2048_bf16.single));
        try enc.launchThreadgroups(tt, .{ tiles, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_128x64_gen);
        try enc.setTensorReadOnly(x_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "x_q"));
        try enc.setTensorReadOnly(w_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "w_q"));
        try enc.setTensorReadOnly(x_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "x_s"));
        try enc.setTensorReadOnly(w_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "w_s"));
        try enc.setTensor(y_gen.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8B256f128x64Bf16Params, &p_gen, fusionParamsSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single));
        try enc.launchThreadgroups(tt, .{ tiles, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try y_spec.expectSameAs(u16, y_gen);
        const xq = try x_q.logical(i8);
        const wq = try w_q.logical(i8);
        const got = try y_spec.logical(u16);
        for ([_]usize{ 0, 63, 127, 128, 132 }) |m| {
            for ([_]usize{ 0, 1, 63, 64, 4927, 4928, N - 64, N - 1 }) |n| {
                const want = cpuB256fElemBf16(xq, wq, xs_host, ws_host, M, N, K, m, n);
                try std.testing.expectEqual(want, got[m * N + n]);
            }
        }
        try markChecked(y_spec);
        try markChecked(y_gen);
        try case.finish();
    }

    // 2. LIN-04 64x128 comptime N=12288, K=2048 (M=69 crosses 2 BM=64 tiles with 5 tail rows)
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6670_2003 });
        defer case.deinit();

        const d = try case.dims(.{ .M = 69, .N = 12288, .K = 2048, .NB = 8 });
        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);
        const NB: usize = @intCast(d.NB);

        const x_q = try case.input("x_q", .int8, &.{ d.M, d.K }, .{ .layout = .packed_no_contract });
        const w_q = try case.input("w_q", .int8, &.{ d.N, d.K }, .{ .layout = .packed_no_contract });
        var s_rng = test_operands.Rng.init(0x6670_2004);
        const xs_host = try std.testing.allocator.alloc(f32, NB * M);
        defer std.testing.allocator.free(xs_host);
        for (xs_host) |*v| v.* = rngUniform(&s_rng, 0.002, 0.04);
        const ws_host = try std.testing.allocator.alloc(f32, NB * N);
        defer std.testing.allocator.free(ws_host);
        for (ws_host) |*v| v.* = rngUniform(&s_rng, 0.002, 0.04);

        const x_s = try case.input("x_s", .float32, &.{ d.NB, d.M }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs_host },
        });
        const w_s = try case.input("w_s", .float32, &.{ d.NB, d.N }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = ws_host },
        });
        const y_spec = try case.output("y_spec", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
        const y_gen = try case.output("y_gen", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });

        const p_spec: g.NaxGemmI8B256f64x128N12288K2048Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const p_gen: g.NaxGemmI8B256fBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const tiles: u32 = @intCast(((M + 63) / 64) * ((N + 127) / 128));

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_64x128_spec);
        try enc.setTensorReadOnly(x_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_64x128_n12288_k2048_bf16.single, "x_q"));
        try enc.setTensorReadOnly(w_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_64x128_n12288_k2048_bf16.single, "w_q"));
        try enc.setTensorReadOnly(x_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_64x128_n12288_k2048_bf16.single, "x_s"));
        try enc.setTensorReadOnly(w_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_64x128_n12288_k2048_bf16.single, "w_s"));
        try enc.setTensor(y_spec.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_64x128_n12288_k2048_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8B256f64x128N12288K2048Bf16Params, &p_spec, fusionParamsSlot(g.graph_nax_gemm_i8_b256f_64x128_n12288_k2048_bf16.single));
        try enc.launchThreadgroups(tt, .{ tiles, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_64x128_gen);
        try enc.setTensorReadOnly(x_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "x_q"));
        try enc.setTensorReadOnly(w_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "w_q"));
        try enc.setTensorReadOnly(x_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "x_s"));
        try enc.setTensorReadOnly(w_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "w_s"));
        try enc.setTensor(y_gen.tensor, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8B256fBf16Params, &p_gen, fusionParamsSlot(g.graph_nax_gemm_i8_b256f_bf16.single));
        try enc.launchThreadgroups(tt, .{ tiles, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try y_spec.expectSameAs(u16, y_gen);
        const xq = try x_q.logical(i8);
        const wq = try w_q.logical(i8);
        const got = try y_spec.logical(u16);
        for ([_]usize{ 0, 31, 63, 64, 68 }) |m| {
            for ([_]usize{ 0, 1, 127, 128, 6143, 6144, N - 128, N - 1 }) |n| {
                const want = cpuB256fElemBf16(xq, wq, xs_host, ws_host, M, N, K, m, n);
                try std.testing.expectEqual(want, got[m * N + n]);
            }
        }
        try markChecked(y_spec);
        try markChecked(y_gen);
        try case.finish();
    }

    // 3. LIN-04 B/R 64x128 comptime N=2048, K=4096 (M=69 crosses 2 BM=64 tiles with 5 tail rows)
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6670_2005 });
        defer case.deinit();

        const d = try case.dims(.{ .M = 69, .N = 2048, .K = 4096, .NB = 16 });
        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);
        const NB: usize = @intCast(d.NB);

        const x_q = try case.input("x_q", .int8, &.{ d.M, d.K }, .{ .layout = .packed_no_contract });
        const w_q = try case.input("w_q", .int8, &.{ d.N, d.K }, .{ .layout = .packed_no_contract });
        var s_rng = test_operands.Rng.init(0x6670_2006);
        const xs_host = try std.testing.allocator.alloc(f32, NB * M);
        defer std.testing.allocator.free(xs_host);
        for (xs_host) |*v| v.* = rngUniform(&s_rng, 0.002, 0.04);
        const wsr_host = try std.testing.allocator.alloc(f32, N);
        defer std.testing.allocator.free(wsr_host);
        for (wsr_host) |*v| v.* = rngUniform(&s_rng, 0.002, 0.04);

        const x_s = try case.input("x_s", .float32, &.{ d.NB, d.M }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs_host },
        });
        const w_sr = try case.input("w_sr", .float32, &.{d.N}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = wsr_host },
        });
        const y_spec = try case.output("y_spec", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
        const y_gen = try case.output("y_gen", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });

        const p_spec: g.NaxGemmI8BrN2048K4096Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const p_gen: g.NaxGemmI8BrBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const tiles: u32 = @intCast(((M + 63) / 64) * ((N + 127) / 128));

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_br_spec);
        try enc.setTensorReadOnly(x_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_br_n2048_k4096_bf16.single, "x_q"));
        try enc.setTensorReadOnly(w_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_br_n2048_k4096_bf16.single, "w_q"));
        try enc.setTensorReadOnly(x_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_br_n2048_k4096_bf16.single, "x_s"));
        try enc.setTensorReadOnly(w_sr.tensor, fusionBufSlot(g.graph_nax_gemm_i8_br_n2048_k4096_bf16.single, "w_s"));
        try enc.setTensor(y_spec.tensor, fusionBufSlot(g.graph_nax_gemm_i8_br_n2048_k4096_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8BrN2048K4096Bf16Params, &p_spec, fusionParamsSlot(g.graph_nax_gemm_i8_br_n2048_k4096_bf16.single));
        try enc.launchThreadgroups(tt, .{ tiles, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_br_gen);
        try enc.setTensorReadOnly(x_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "x_q"));
        try enc.setTensorReadOnly(w_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "w_q"));
        try enc.setTensorReadOnly(x_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "x_s"));
        try enc.setTensorReadOnly(w_sr.tensor, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "w_s"));
        try enc.setTensor(y_gen.tensor, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8BrBf16Params, &p_gen, fusionParamsSlot(g.graph_nax_gemm_i8_br_bf16.single));
        try enc.launchThreadgroups(tt, .{ tiles, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try y_spec.expectSameAs(u16, y_gen);
        const xq = try x_q.logical(i8);
        const wq = try w_q.logical(i8);
        const got = try y_spec.logical(u16);
        for ([_]usize{ 0, 31, 63, 64, 68 }) |m| {
            for ([_]usize{ 0, 1, 127, 128, 1023, 1024, N - 128, N - 1 }) |n| {
                const want = cpuBrElemBf16(xq, wq, xs_host, wsr_host, M, K, m, n);
                try std.testing.expectEqual(want, got[m * N + n]);
            }
        }
        try markChecked(y_spec);
        try markChecked(y_gen);
        try case.finish();
    }

    // 4. MOE-11 comptime INTER=1024, K=2048 (M=37 crosses 2 BM=32 tiles with 5 tail rows)
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6670_2007 });
        defer case.deinit();

        const d = try case.dims(.{ .M = 37, .INTER = 1024, .K = 2048, .KG = 8, .NB_I = 4 });
        const M: usize = @intCast(d.M);
        const INTER: usize = @intCast(d.INTER);
        const K: usize = @intCast(d.K);
        const KG: usize = @intCast(d.KG);
        const NB_I: usize = @intCast(d.NB_I);
        const FG: usize = 256;
        const floor_s: f32 = 1e-12;

        const x_q = try case.input("x_q", .int8, &.{ d.M, d.K }, .{ .layout = .packed_no_contract });
        const w_gu = try case.input("w_gu", .int8, &.{ @intCast(2 * INTER), d.K }, .{ .layout = .packed_no_contract });
        var s_rng = test_operands.Rng.init(0x6670_2008);
        const xs_host = try std.testing.allocator.alloc(f32, KG * M);
        defer std.testing.allocator.free(xs_host);
        for (xs_host) |*v| v.* = rngUniform(&s_rng, 0.002, 0.02);
        const wsgu_host = try std.testing.allocator.alloc(f32, KG * 2 * INTER);
        defer std.testing.allocator.free(wsgu_host);
        for (wsgu_host) |*v| v.* = rngUniform(&s_rng, 0.002, 0.02);

        const x_s = try case.input("x_s", .float32, &.{ d.KG, d.M }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = xs_host },
        });
        const ws_gu = try case.input("ws_gu", .float32, &.{ d.KG, @intCast(2 * INTER) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = wsgu_host },
        });
        const act_s_spec = try case.output("act_s_spec", .float32, &.{ d.NB_I, d.M }, .{ .layout = .packed_no_contract });
        const act_q_spec = try case.output("act_q_spec", .int8, &.{ d.M, d.INTER }, .{ .layout = .packed_no_contract });
        const act_s_gen = try case.output("act_s_gen", .float32, &.{ d.NB_I, d.M }, .{ .layout = .packed_no_contract });
        const act_q_gen = try case.output("act_q_gen", .int8, &.{ d.M, d.INTER }, .{ .layout = .packed_no_contract });

        const p_spec: g.NaxGemmI8SwigluFwhtQuantI1024K2048Params = .{
            .m_dim = @intCast(M),
            .n_dim = @intCast(INTER),
            .k_dim = @intCast(K),
            .floor_s = floor_s,
        };
        const p_gen: g.NaxGemmI8SwigluFwhtQuantParams = .{
            .m_dim = @intCast(M),
            .n_dim = @intCast(INTER),
            .k_dim = @intCast(K),
            .floor_s = floor_s,
        };
        const grid_x: u32 = @intCast(((M + 31) / 32) * NB_I);

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();

        try enc.bindPipeline(tt, pso_moe11_spec);
        try enc.setTensorReadOnly(x_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048.single, "x_q"));
        try enc.setTensorReadOnly(w_gu.tensor, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048.single, "w_gu"));
        try enc.setTensorReadOnly(x_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048.single, "x_s"));
        try enc.setTensorReadOnly(ws_gu.tensor, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048.single, "ws_gu"));
        try enc.setTensor(act_s_spec.tensor, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048.single, "act_s"));
        try enc.setTensor(act_q_spec.tensor, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048.single, "act_q"));
        try enc.setValue(g.NaxGemmI8SwigluFwhtQuantI1024K2048Params, &p_spec, fusionParamsSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048.single));
        try enc.launchThreadgroups(tt, .{ grid_x, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_moe11_gen);
        try enc.setTensorReadOnly(x_q.tensor, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "x_q"));
        try enc.setTensorReadOnly(w_gu.tensor, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "w_gu"));
        try enc.setTensorReadOnly(x_s.tensor, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "x_s"));
        try enc.setTensorReadOnly(ws_gu.tensor, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "ws_gu"));
        try enc.setTensor(act_s_gen.tensor, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "act_s"));
        try enc.setTensor(act_q_gen.tensor, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "act_q"));
        try enc.setValue(g.NaxGemmI8SwigluFwhtQuantParams, &p_gen, fusionParamsSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single));
        try enc.launchThreadgroups(tt, .{ grid_x, 1, 1 }, .{ 256, 1, 1 });

        enc.end();
        _ = try cb.commitAndWait();

        try act_s_spec.expectSameAs(f32, act_s_gen);
        try act_q_spec.expectSameAs(i8, act_q_gen);

        const xq = try x_q.logical(i8);
        const wgu = try w_gu.logical(i8);
        const got_s = try act_s_spec.logical(f32);
        const got_q = try act_q_spec.logical(i8);
        for ([_]usize{ 0, 15, 31, 32, 36 }) |m| {
            for (0..NB_I) |bi| {
                const n_base = bi * 256;
                var vec: [256]f32 = undefined;
                for (0..256) |c_idx| {
                    const col = n_base + c_idx;
                    var ag: f32 = 0.0;
                    var au: f32 = 0.0;
                    for (0..KG) |blk| {
                        var dg: i32 = 0;
                        var du: i32 = 0;
                        const k0 = blk * FG;
                        for (0..FG) |kk| {
                            const xv: i32 = xq[m * K + k0 + kk];
                            dg += xv * @as(i32, wgu[col * K + k0 + kk]);
                            du += xv * @as(i32, wgu[(INTER + col) * K + k0 + kk]);
                        }
                        const s_x = xs_host[blk * M + m];
                        const s_wg = wsgu_host[blk * (2 * INTER) + col];
                        const s_wu = wsgu_host[blk * (2 * INTER) + INTER + col];
                        ag = @mulAdd(f32, @as(f32, @floatFromInt(dg)), s_x * s_wg, ag);
                        au = @mulAdd(f32, @as(f32, @floatFromInt(du)), s_x * s_wu, au);
                    }
                    const sw = (ag / (1.0 + @exp(-ag))) * au;
                    vec[c_idx] = sw * @import("quickgroup_fusion").graphs.splitmix64Sign(@intCast(col));
                }
                fwht256Ref(&vec);
                var amax: f32 = 0.0;
                for (vec) |v| amax = @max(amax, @abs(v));
                const ref_sv = @max(amax / 127.0, floor_s);
                const got_sv = got_s[bi * M + m];
                const got_bits: u32 = @bitCast(got_sv);
                const ref_bits: u32 = @bitCast(ref_sv);
                const ulp_diff = if (got_bits >= ref_bits) got_bits - ref_bits else ref_bits - got_bits;
                try std.testing.expect(ulp_diff <= 2);
                const inv_sv = 1.0 / ref_sv;
                for (0..256) |c_idx| {
                    const want_qv: i32 = rneClampI8(vec[c_idx] * inv_sv);
                    const got_qv: i32 = got_q[m * INTER + n_base + c_idx];
                    try std.testing.expect(@abs(got_qv - want_qv) <= 1);
                }
            }
        }
        try markChecked(act_s_spec);
        try markChecked(act_q_spec);
        try markChecked(act_s_gen);
        try markChecked(act_q_gen);
        try case.finish();
    }
}
