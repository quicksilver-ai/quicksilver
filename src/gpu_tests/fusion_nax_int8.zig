//! quickgroup-nax-int8 Metal 4.0 NAX GPU parity tests.
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const common = @import("common.zig");
const checkOptionalNaxSection = common.checkOptionalNaxSection;
const randUniform = common.randUniform;
const fusionBufSlot = common.fusionBufSlot;
const fusionParamsSlot = common.fusionParamsSlot;

test "gpu: nax_int8 swappable in-TGP HINT4L_G16 loader bit-exact vs 2-pass unpack + INT8 NAX GEMM" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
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

    var st: u64 = 0x4147_16A0;
    const unpack_root = g.graph_qwen4_moe19_unpack_hint4l_g16_v4_3.single;
    const ref_root = g.graph_nax_gemm_i8_b256f_bf16.single;
    const hint4l_root = g.graph_nax_int8_gemm_hint4l_g16_bf16.single;

    for (shapes) |sh| {
        const M = sh.m;
        const N = sh.n;
        const K = sh.k;
        const NB = K / 256;

        var bx_q = try qs.Buffer.alloc(ctx.dev, M * K);
        defer bx_q.deinit();
        var bw_packed = try qs.Buffer.alloc(ctx.dev, N * (K / 2));
        defer bw_packed.deinit();
        var bmscales = try qs.Buffer.alloc(ctx.dev, N * NB * 8);
        defer bmscales.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, NB * M * 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, NB * N * 4);
        defer bw_s.deinit();
        var bw_unpacked = try qs.Buffer.alloc(ctx.dev, N * K);
        defer bw_unpacked.deinit();
        var by_ref = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_ref.deinit();
        var by_tgp = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_tgp.deinit();
        var by_det = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_det.deinit();

        const xq = bx_q.sliceAs(i8, M * K).?;
        const wp = bw_packed.sliceAs(u8, N * (K / 2)).?;
        const ms = bmscales.sliceAs(u64, N * NB).?;
        const xs = bx_s.sliceAs(f32, NB * M).?;
        const ws = bw_s.sliceAs(f32, NB * N).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (wp) |*v| {
            st = st *% 6364136223846793005 +% 1442695040888963407;
            v.* = @truncate(st >> 56);
        }
        for (ms) |*v| {
            st = st *% 6364136223846793005 +% 1442695040888963407;
            v.* = st;
        }
        for (xs) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);

        const tx_q = try bx_q.asTensor(&.{ @intCast(M), @intCast(K) }, .int8);
        const tw_packed = try bw_packed.asTensor(&.{ @intCast(N), @intCast(K / 2) }, .uint8);
        const tmscales = try bmscales.asTensor(&.{ @intCast(N), @intCast(NB) }, .uint64);
        const tx_s = try bx_s.asTensor(&.{ @intCast(NB), @intCast(M) }, .float32);
        const tw_s = try bw_s.asTensor(&.{ @intCast(NB), @intCast(N) }, .float32);
        const tw_unpacked = try bw_unpacked.asTensor(&.{ @intCast(N), @intCast(K) }, .int8);
        const ty_ref = try by_ref.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_tgp = try by_tgp.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_det = try by_det.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        // Pass 1: 2-pass DRAM reference (HINT4L unpack -> INT8 NAX GEMM).
        {
            const total_chunks16: u32 = @intCast(N * (K / 16));
            const unpack_tgs: u32 = (total_chunks16 + (256 * 32 - 1)) / (256 * 32);
            const p_unpack: g.Qwen4Moe19UnpackHint4lG16V43Params = .{ .total_chunks16 = total_chunks16 };
            const p_ref: g.NaxGemmI8B256fBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_unpack);
            try enc.setTensorReadOnly(tw_packed, fusionBufSlot(unpack_root, "w_packed"));
            try enc.setTensorReadOnly(tmscales, fusionBufSlot(unpack_root, "mscales"));
            try enc.setTensor(tw_unpacked, fusionBufSlot(unpack_root, "q_out"));
            try enc.setValue(g.Qwen4Moe19UnpackHint4lG16V43Params, &p_unpack, fusionParamsSlot(unpack_root));
            try enc.dispatchThreadgroups(.{ unpack_tgs, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            var cb2 = try ctx.beginCommandBuffer(true);
            var enc2 = try cb2.beginCompute();
            enc2.setPipeline(pso_ref_gemm);
            try enc2.setTensorReadOnly(tx_q, fusionBufSlot(ref_root, "x_q"));
            try enc2.setTensorReadOnly(tw_unpacked, fusionBufSlot(ref_root, "w_q"));
            try enc2.setTensorReadOnly(tx_s, fusionBufSlot(ref_root, "x_s"));
            try enc2.setTensorReadOnly(tw_s, fusionBufSlot(ref_root, "w_s"));
            try enc2.setTensor(ty_ref, fusionBufSlot(ref_root, "y_out"));
            try enc2.setValue(g.NaxGemmI8B256fBf16Params, &p_ref, fusionParamsSlot(ref_root));
            const ref_tiles = ((M + 63) / 64) * ((N + 127) / 128);
            try enc2.dispatchThreadgroups(.{ @intCast(ref_tiles), 1, 1 }, .{ 256, 1, 1 });
            enc2.end();
            _ = try cb2.commitAndWait();
        }

        // Pass 2: 1-pass swappable in-TGP HINT4L_G16 loader (run twice for determinism).
        {
            const p_tgp: g.NaxInt8GemmHint4lG16Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
            const tgp_tiles = ((M + 63) / 64) * ((N + 63) / 64);

            for ([_]qs.Tensor{ ty_tgp, ty_det }) |dst_y| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(pso_hint4l);
                try enc.setTensorReadOnly(tx_q, fusionBufSlot(hint4l_root, "x_q"));
                try enc.setTensorReadOnly(tw_packed, fusionBufSlot(hint4l_root, "w_packed"));
                try enc.setTensorReadOnly(tmscales, fusionBufSlot(hint4l_root, "mscales"));
                try enc.setTensorReadOnly(tx_s, fusionBufSlot(hint4l_root, "x_s"));
                try enc.setTensorReadOnly(tw_s, fusionBufSlot(hint4l_root, "w_s"));
                try enc.setTensor(dst_y, fusionBufSlot(hint4l_root, "y_out"));
                try enc.setValue(g.NaxInt8GemmHint4lG16Bf16Params, &p_tgp, fusionParamsSlot(hint4l_root));
                try enc.dispatchThreadgroups(.{ @intCast(tgp_tiles), 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }

        const got_ref = by_ref.sliceAs(u16, M * N).?;
        const got_tgp = by_tgp.sliceAs(u16, M * N).?;
        const got_det = by_det.sliceAs(u16, M * N).?;
        var mismatches: usize = 0;
        for (0..M * N) |idx| {
            if (got_tgp[idx] != got_ref[idx]) mismatches += 1;
            try std.testing.expectEqual(got_tgp[idx], got_det[idx]);
        }
        try std.testing.expectEqual(@as(usize, 0), mismatches);
    }

    // Empty-shape safety: M=0, N=0, K=0 must early-return without touching output.
    {
        var bx_q = try qs.Buffer.alloc(ctx.dev, 256);
        defer bx_q.deinit();
        var bw_packed = try qs.Buffer.alloc(ctx.dev, 128);
        defer bw_packed.deinit();
        var bmscales = try qs.Buffer.alloc(ctx.dev, 8);
        defer bmscales.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, 4);
        defer bw_s.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer by_out.deinit();

        const y_h = by_out.sliceAs(u16, 64).?;
        const sentinel: u16 = qs.f32ToBf16(-77.0);
        for ([_]g.NaxInt8GemmHint4lG16Bf16Params{
            .{ .m_dim = 0, .n_dim = 64, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 0, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 64, .k_dim = 0 },
        }) |empty_p| {
            @memset(y_h, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_hint4l);
            try enc.setBufferHeld(bx_q.raw, bx_q.ownerHold().?, 0, fusionBufSlot(hint4l_root, "x_q"));
            try enc.setBufferHeld(bw_packed.raw, bw_packed.ownerHold().?, 0, fusionBufSlot(hint4l_root, "w_packed"));
            try enc.setBufferHeld(bmscales.raw, bmscales.ownerHold().?, 0, fusionBufSlot(hint4l_root, "mscales"));
            try enc.setBufferHeld(bx_s.raw, bx_s.ownerHold().?, 0, fusionBufSlot(hint4l_root, "x_s"));
            try enc.setBufferHeld(bw_s.raw, bw_s.ownerHold().?, 0, fusionBufSlot(hint4l_root, "w_s"));
            try enc.setBufferHeld(by_out.raw, by_out.ownerHold().?, 0, fusionBufSlot(hint4l_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmHint4lG16Bf16Params, &empty_p, fusionParamsSlot(hint4l_root));
            try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            for (y_h) |v| try std.testing.expectEqual(sentinel, v);
        }
    }
}

test "gpu: nax_int8 swappable in-TGP HINT8_H256 packed loader bit-exact vs unpacked INT8 NAX GEMM" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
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

    var st: u64 = 0x8256_C0DE;
    const ref_root = g.graph_nax_gemm_i8_b256f_bf16.single;
    const hint8_root = g.graph_nax_int8_gemm_hint8_packed_bf16.single;

    for (shapes) |sh| {
        const M = sh.m;
        const N = sh.n;
        const K = sh.k;
        const NB = K / 256;
        const packed_bytes = N * NB * 260;

        var bx_q = try qs.Buffer.alloc(ctx.dev, M * K);
        defer bx_q.deinit();
        var bw_q = try qs.Buffer.alloc(ctx.dev, N * K);
        defer bw_q.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, NB * M * 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, NB * N * 4);
        defer bw_s.deinit();
        var bw_packed = try qs.Buffer.alloc(ctx.dev, packed_bytes);
        defer bw_packed.deinit();
        var by_ref = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_ref.deinit();
        var by_tgp = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_tgp.deinit();
        var by_det = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_det.deinit();

        const xq = bx_q.sliceAs(i8, M * K).?;
        const wq = bw_q.sliceAs(i8, N * K).?;
        const xs = bx_s.sliceAs(f32, NB * M).?;
        const ws = bw_s.sliceAs(f32, NB * N).?;
        const wp = bw_packed.sliceAs(u8, packed_bytes).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (xs) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);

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

        const tx_q = try bx_q.asTensor(&.{ @intCast(M), @intCast(K) }, .int8);
        const tw_q = try bw_q.asTensor(&.{ @intCast(N), @intCast(K) }, .int8);
        const tx_s = try bx_s.asTensor(&.{ @intCast(NB), @intCast(M) }, .float32);
        const tw_s = try bw_s.asTensor(&.{ @intCast(NB), @intCast(N) }, .float32);
        const tw_packed = try bw_packed.asTensor(&.{@intCast(packed_bytes)}, .int8);
        const ty_ref = try by_ref.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_tgp = try by_tgp.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_det = try by_det.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        // Reference: unpacked INT8 NAX GEMM.
        {
            const p_ref: g.NaxGemmI8B256fBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
            const ref_tiles = ((M + 63) / 64) * ((N + 127) / 128);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_ref_gemm);
            try enc.setTensorReadOnly(tx_q, fusionBufSlot(ref_root, "x_q"));
            try enc.setTensorReadOnly(tw_q, fusionBufSlot(ref_root, "w_q"));
            try enc.setTensorReadOnly(tx_s, fusionBufSlot(ref_root, "x_s"));
            try enc.setTensorReadOnly(tw_s, fusionBufSlot(ref_root, "w_s"));
            try enc.setTensor(ty_ref, fusionBufSlot(ref_root, "y_out"));
            try enc.setValue(g.NaxGemmI8B256fBf16Params, &p_ref, fusionParamsSlot(ref_root));
            try enc.dispatchThreadgroups(.{ @intCast(ref_tiles), 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        // Swappable in-TGP HINT8_H256 packed loader (run twice for determinism).
        {
            const p_tgp: g.NaxInt8GemmHint8PackedBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
            const tgp_tiles = ((M + 63) / 64) * ((N + 63) / 64);

            for ([_]qs.Tensor{ ty_tgp, ty_det }) |dst_y| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(pso_hint8);
                try enc.setTensorReadOnly(tx_q, fusionBufSlot(hint8_root, "x_q"));
                try enc.setTensorReadOnly(tw_packed, fusionBufSlot(hint8_root, "w_packed"));
                try enc.setTensorReadOnly(tx_s, fusionBufSlot(hint8_root, "x_s"));
                try enc.setTensor(dst_y, fusionBufSlot(hint8_root, "y_out"));
                try enc.setValue(g.NaxInt8GemmHint8PackedBf16Params, &p_tgp, fusionParamsSlot(hint8_root));
                try enc.dispatchThreadgroups(.{ @intCast(tgp_tiles), 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }

        const got_ref = by_ref.sliceAs(u16, M * N).?;
        const got_tgp = by_tgp.sliceAs(u16, M * N).?;
        const got_det = by_det.sliceAs(u16, M * N).?;
        var mismatches: usize = 0;
        for (0..M * N) |idx| {
            if (got_tgp[idx] != got_ref[idx]) mismatches += 1;
            try std.testing.expectEqual(got_tgp[idx], got_det[idx]);
        }
        try std.testing.expectEqual(@as(usize, 0), mismatches);
    }

    // Empty-shape safety: M=0, N=0, K=0 must early-return without touching output.
    {
        var bx_q = try qs.Buffer.alloc(ctx.dev, 256);
        defer bx_q.deinit();
        var bw_packed = try qs.Buffer.alloc(ctx.dev, 260);
        defer bw_packed.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, 4);
        defer bx_s.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer by_out.deinit();

        const y_h = by_out.sliceAs(u16, 64).?;
        const sentinel: u16 = qs.f32ToBf16(-77.0);
        for ([_]g.NaxInt8GemmHint8PackedBf16Params{
            .{ .m_dim = 0, .n_dim = 64, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 0, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 64, .k_dim = 0 },
        }) |empty_p| {
            @memset(y_h, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_hint8);
            try enc.setBufferHeld(bx_q.raw, bx_q.ownerHold().?, 0, fusionBufSlot(hint8_root, "x_q"));
            try enc.setBufferHeld(bw_packed.raw, bw_packed.ownerHold().?, 0, fusionBufSlot(hint8_root, "w_packed"));
            try enc.setBufferHeld(bx_s.raw, bx_s.ownerHold().?, 0, fusionBufSlot(hint8_root, "x_s"));
            try enc.setBufferHeld(by_out.raw, by_out.ownerHold().?, 0, fusionBufSlot(hint8_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmHint8PackedBf16Params, &empty_p, fusionParamsSlot(hint8_root));
            try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            for (y_h) |v| try std.testing.expectEqual(sentinel, v);
        }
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
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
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

    var st: u64 = 0x0080_3412;
    const q80_root = g.graph_nax_int8_gemm_q8_0_bf16.single;

    for (shapes) |sh| {
        const M = sh.m;
        const N = sh.n;
        const K = sh.k;
        const NB = K / 32;
        const packed_bytes = N * NB * 34;

        var bx_q = try qs.Buffer.alloc(ctx.dev, M * K);
        defer bx_q.deinit();
        var bw_packed = try qs.Buffer.alloc(ctx.dev, packed_bytes);
        defer bw_packed.deinit();
        var bx_scale = try qs.Buffer.alloc(ctx.dev, M * NB * 4);
        defer bx_scale.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_out.deinit();
        var by_det = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_det.deinit();

        const xq = bx_q.sliceAs(i8, M * K).?;
        const wp = bw_packed.sliceAs(u8, packed_bytes).?;
        const xs = bx_scale.sliceAs(f32, M * NB).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (xs) |*v| v.* = randUniform(&st, 0.002, 0.04);

        const dw_host = try std.testing.allocator.alloc(f16, N * NB);
        defer std.testing.allocator.free(dw_host);
        const wq_host = try std.testing.allocator.alloc(i8, N * K);
        defer std.testing.allocator.free(wq_host);

        for (0..N) |n| {
            for (0..NB) |grp| {
                const d_f16: f16 = @floatCast(randUniform(&st, 0.002, 0.04));
                dw_host[n * NB + grp] = d_f16;
                const d_bits: u16 = @bitCast(d_f16);
                const off = (n * NB + grp) * 34;
                std.mem.writeInt(u16, wp[off..][0..2], d_bits, .little);
                for (0..32) |j| {
                    const qv: i8 = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
                    wq_host[n * K + grp * 32 + j] = qv;
                    wp[off + 2 + j] = @bitCast(qv);
                }
            }
        }

        const tx_q = try bx_q.asTensor(&.{ @intCast(M), @intCast(K) }, .int8);
        const tw_packed = try bw_packed.asTensor(&.{@intCast(packed_bytes)}, .int8);
        const tx_scale = try bx_scale.asTensor(&.{ @intCast(M), @intCast(NB) }, .float32);
        const ty_out = try by_out.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_det = try by_det.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        const p_q80: g.NaxInt8GemmQ80Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const tgp_tiles = ((M + 63) / 64) * ((N + 63) / 64);

        for ([_]qs.Tensor{ ty_out, ty_det }) |dst_y| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_q80);
            try enc.setTensorReadOnly(tx_q, fusionBufSlot(q80_root, "x_q"));
            try enc.setTensorReadOnly(tw_packed, fusionBufSlot(q80_root, "w_packed"));
            try enc.setTensorReadOnly(tx_scale, fusionBufSlot(q80_root, "x_scale"));
            try enc.setTensor(dst_y, fusionBufSlot(q80_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmQ80Bf16Params, &p_q80, fusionParamsSlot(q80_root));
            try enc.dispatchThreadgroups(.{ @intCast(tgp_tiles), 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const got = by_out.sliceAs(u16, M * N).?;
        const det = by_det.sliceAs(u16, M * N).?;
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
    }

    // Empty-shape safety: M=0, N=0, K=0 must early-return without touching output.
    {
        var bx_q = try qs.Buffer.alloc(ctx.dev, 32);
        defer bx_q.deinit();
        var bw_packed = try qs.Buffer.alloc(ctx.dev, 34);
        defer bw_packed.deinit();
        var bx_scale = try qs.Buffer.alloc(ctx.dev, 4);
        defer bx_scale.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer by_out.deinit();

        const y_h = by_out.sliceAs(u16, 64).?;
        const sentinel: u16 = qs.f32ToBf16(-77.0);
        for ([_]g.NaxInt8GemmQ80Bf16Params{
            .{ .m_dim = 0, .n_dim = 64, .k_dim = 128 },
            .{ .m_dim = 64, .n_dim = 0, .k_dim = 128 },
            .{ .m_dim = 64, .n_dim = 64, .k_dim = 0 },
        }) |empty_p| {
            @memset(y_h, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_q80);
            try enc.setBufferHeld(bx_q.raw, bx_q.ownerHold().?, 0, fusionBufSlot(q80_root, "x_q"));
            try enc.setBufferHeld(bw_packed.raw, bw_packed.ownerHold().?, 0, fusionBufSlot(q80_root, "w_packed"));
            try enc.setBufferHeld(bx_scale.raw, bx_scale.ownerHold().?, 0, fusionBufSlot(q80_root, "x_scale"));
            try enc.setBufferHeld(by_out.raw, by_out.ownerHold().?, 0, fusionBufSlot(q80_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmQ80Bf16Params, &empty_p, fusionParamsSlot(q80_root));
            try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            for (y_h) |v| try std.testing.expectEqual(sentinel, v);
        }
    }
}

test "gpu: nax_int8 swappable residual-add epilogue on HINT4L_G16 vs f64 reference" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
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

    var st: u64 = 0x5E51_D0A1;
    const unpack_root = g.graph_qwen4_moe19_unpack_hint4l_g16_v4_3.single;
    const res_root = g.graph_nax_int8_gemm_hint4l_g16_residual_bf16.single;

    for (shapes) |sh| {
        const M = sh.m;
        const N = sh.n;
        const K = sh.k;
        const NB = K / 256;

        var bx_q = try qs.Buffer.alloc(ctx.dev, M * K);
        defer bx_q.deinit();
        var bw_packed = try qs.Buffer.alloc(ctx.dev, N * (K / 2));
        defer bw_packed.deinit();
        var bmscales = try qs.Buffer.alloc(ctx.dev, N * NB * 8);
        defer bmscales.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, NB * M * 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, NB * N * 4);
        defer bw_s.deinit();
        var bres = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer bres.deinit();
        var bw_unpacked = try qs.Buffer.alloc(ctx.dev, N * K);
        defer bw_unpacked.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_out.deinit();
        var by_det = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_det.deinit();

        const xq = bx_q.sliceAs(i8, M * K).?;
        const wp = bw_packed.sliceAs(u8, N * (K / 2)).?;
        const ms = bmscales.sliceAs(u64, N * NB).?;
        const xs = bx_s.sliceAs(f32, NB * M).?;
        const ws = bw_s.sliceAs(f32, NB * N).?;
        const res_h = bres.sliceAs(u16, M * N).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (wp) |*v| {
            st = st *% 6364136223846793005 +% 1442695040888963407;
            v.* = @truncate(st >> 56);
        }
        for (ms) |*v| {
            st = st *% 6364136223846793005 +% 1442695040888963407;
            v.* = st;
        }
        for (xs) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (res_h) |*v| v.* = qs.f32ToBf16(randUniform(&st, -4.0, 4.0));

        const tx_q = try bx_q.asTensor(&.{ @intCast(M), @intCast(K) }, .int8);
        const tw_packed = try bw_packed.asTensor(&.{ @intCast(N), @intCast(K / 2) }, .uint8);
        const tmscales = try bmscales.asTensor(&.{ @intCast(N), @intCast(NB) }, .uint64);
        const tx_s = try bx_s.asTensor(&.{ @intCast(NB), @intCast(M) }, .float32);
        const tw_s = try bw_s.asTensor(&.{ @intCast(NB), @intCast(N) }, .float32);
        const tres = try bres.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const tw_unpacked = try bw_unpacked.asTensor(&.{ @intCast(N), @intCast(K) }, .int8);
        const ty_out = try by_out.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_det = try by_det.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        // Unpack HINT4L_G16 weights once for CPU f64 reference calculation.
        {
            const total_chunks16: u32 = @intCast(N * (K / 16));
            const unpack_tgs: u32 = (total_chunks16 + (256 * 32 - 1)) / (256 * 32);
            const p_unpack: g.Qwen4Moe19UnpackHint4lG16V43Params = .{ .total_chunks16 = total_chunks16 };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_unpack);
            try enc.setTensorReadOnly(tw_packed, fusionBufSlot(unpack_root, "w_packed"));
            try enc.setTensorReadOnly(tmscales, fusionBufSlot(unpack_root, "mscales"));
            try enc.setTensor(tw_unpacked, fusionBufSlot(unpack_root, "q_out"));
            try enc.setValue(g.Qwen4Moe19UnpackHint4lG16V43Params, &p_unpack, fusionParamsSlot(unpack_root));
            try enc.dispatchThreadgroups(.{ unpack_tgs, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        // Run fused HINT4L_G16 + ResidualAdd epilogue twice for determinism.
        {
            const p_res: g.NaxInt8GemmHint4lG16ResidualBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
            const tgp_tiles = ((M + 63) / 64) * ((N + 63) / 64);

            for ([_]qs.Tensor{ ty_out, ty_det }) |dst_y| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(pso_res);
                try enc.setTensorReadOnly(tx_q, fusionBufSlot(res_root, "x_q"));
                try enc.setTensorReadOnly(tw_packed, fusionBufSlot(res_root, "w_packed"));
                try enc.setTensorReadOnly(tmscales, fusionBufSlot(res_root, "mscales"));
                try enc.setTensorReadOnly(tx_s, fusionBufSlot(res_root, "x_s"));
                try enc.setTensorReadOnly(tw_s, fusionBufSlot(res_root, "w_s"));
                try enc.setTensorReadOnly(tres, fusionBufSlot(res_root, "residual"));
                try enc.setTensor(dst_y, fusionBufSlot(res_root, "y_out"));
                try enc.setValue(g.NaxInt8GemmHint4lG16ResidualBf16Params, &p_res, fusionParamsSlot(res_root));
                try enc.dispatchThreadgroups(.{ @intCast(tgp_tiles), 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }

        const wq = bw_unpacked.sliceAs(i8, N * K).?;
        const got = by_out.sliceAs(u16, M * N).?;
        const det = by_det.sliceAs(u16, M * N).?;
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
    }

    // Empty-shape safety: M=0, N=0, K=0 must early-return without touching output.
    {
        var bx_q = try qs.Buffer.alloc(ctx.dev, 256);
        defer bx_q.deinit();
        var bw_packed = try qs.Buffer.alloc(ctx.dev, 128);
        defer bw_packed.deinit();
        var bmscales = try qs.Buffer.alloc(ctx.dev, 8);
        defer bmscales.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, 4);
        defer bw_s.deinit();
        var bres = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer bres.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer by_out.deinit();

        const y_h = by_out.sliceAs(u16, 64).?;
        const sentinel: u16 = qs.f32ToBf16(-77.0);
        for ([_]g.NaxInt8GemmHint4lG16ResidualBf16Params{
            .{ .m_dim = 0, .n_dim = 64, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 0, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 64, .k_dim = 0 },
        }) |empty_p| {
            @memset(y_h, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_res);
            try enc.setBufferHeld(bx_q.raw, bx_q.ownerHold().?, 0, fusionBufSlot(res_root, "x_q"));
            try enc.setBufferHeld(bw_packed.raw, bw_packed.ownerHold().?, 0, fusionBufSlot(res_root, "w_packed"));
            try enc.setBufferHeld(bmscales.raw, bmscales.ownerHold().?, 0, fusionBufSlot(res_root, "mscales"));
            try enc.setBufferHeld(bx_s.raw, bx_s.ownerHold().?, 0, fusionBufSlot(res_root, "x_s"));
            try enc.setBufferHeld(bw_s.raw, bw_s.ownerHold().?, 0, fusionBufSlot(res_root, "w_s"));
            try enc.setBufferHeld(bres.raw, bres.ownerHold().?, 0, fusionBufSlot(res_root, "residual"));
            try enc.setBufferHeld(by_out.raw, by_out.ownerHold().?, 0, fusionBufSlot(res_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmHint4lG16ResidualBf16Params, &empty_p, fusionParamsSlot(res_root));
            try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            for (y_h) |v| try std.testing.expectEqual(sentinel, v);
        }
    }
}

test "gpu: nax_int8 swappable bias-add epilogue on direct B256f vs f64 reference" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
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
    try std.testing.expect(pso_bias.max_tg_threads >= 256);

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

    var st: u64 = 0xB1A5_256F;
    const bias_root = g.graph_nax_int8_gemm_b256f_bias_bf16.single;

    for (shapes) |sh| {
        const M = sh.m;
        const N = sh.n;
        const K = sh.k;
        const NB = K / 256;

        var bx_q = try qs.Buffer.alloc(ctx.dev, M * K);
        defer bx_q.deinit();
        var bw_q = try qs.Buffer.alloc(ctx.dev, N * K);
        defer bw_q.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, NB * M * 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, NB * N * 4);
        defer bw_s.deinit();
        var bbias = try qs.Buffer.alloc(ctx.dev, N * 2);
        defer bbias.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_out.deinit();
        var by_det = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_det.deinit();

        const xq = bx_q.sliceAs(i8, M * K).?;
        const wq = bw_q.sliceAs(i8, N * K).?;
        const xs = bx_s.sliceAs(f32, NB * M).?;
        const ws = bw_s.sliceAs(f32, NB * N).?;
        const bias_h = bbias.sliceAs(u16, N).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (xs) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (bias_h) |*v| v.* = qs.f32ToBf16(randUniform(&st, -4.0, 4.0));

        const tx_q = try bx_q.asTensor(&.{ @intCast(M), @intCast(K) }, .int8);
        const tw_q = try bw_q.asTensor(&.{ @intCast(N), @intCast(K) }, .int8);
        const tx_s = try bx_s.asTensor(&.{ @intCast(NB), @intCast(M) }, .float32);
        const tw_s = try bw_s.asTensor(&.{ @intCast(NB), @intCast(N) }, .float32);
        const tbias = try bbias.asTensor(&.{@intCast(N)}, .bfloat16);
        const ty_out = try by_out.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_det = try by_det.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        const p_bias: g.NaxInt8GemmB256fBiasBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const tiles = ((M + 63) / 64) * ((N + 127) / 128);

        for ([_]qs.Tensor{ ty_out, ty_det }) |dst_y| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_bias);
            try enc.setTensorReadOnly(tx_q, fusionBufSlot(bias_root, "x_q"));
            try enc.setTensorReadOnly(tw_q, fusionBufSlot(bias_root, "w_q"));
            try enc.setTensorReadOnly(tx_s, fusionBufSlot(bias_root, "x_s"));
            try enc.setTensorReadOnly(tw_s, fusionBufSlot(bias_root, "w_s"));
            try enc.setTensorReadOnly(tbias, fusionBufSlot(bias_root, "bias"));
            try enc.setTensor(dst_y, fusionBufSlot(bias_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmB256fBiasBf16Params, &p_bias, fusionParamsSlot(bias_root));
            try enc.dispatchThreadgroups(.{ @intCast(tiles), 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const got = by_out.sliceAs(u16, M * N).?;
        const det = by_det.sliceAs(u16, M * N).?;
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
    }

    // Empty-shape safety: M=0, N=0, K=0 must early-return without touching output.
    {
        var bx_q = try qs.Buffer.alloc(ctx.dev, 256);
        defer bx_q.deinit();
        var bw_q = try qs.Buffer.alloc(ctx.dev, 256);
        defer bw_q.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, 4);
        defer bw_s.deinit();
        var bbias = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer bbias.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer by_out.deinit();

        const y_h = by_out.sliceAs(u16, 64).?;
        const sentinel: u16 = qs.f32ToBf16(-77.0);
        for ([_]g.NaxInt8GemmB256fBiasBf16Params{
            .{ .m_dim = 0, .n_dim = 64, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 0, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 64, .k_dim = 0 },
        }) |empty_p| {
            @memset(y_h, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_bias);
            try enc.setBufferHeld(bx_q.raw, bx_q.ownerHold().?, 0, fusionBufSlot(bias_root, "x_q"));
            try enc.setBufferHeld(bw_q.raw, bw_q.ownerHold().?, 0, fusionBufSlot(bias_root, "w_q"));
            try enc.setBufferHeld(bx_s.raw, bx_s.ownerHold().?, 0, fusionBufSlot(bias_root, "x_s"));
            try enc.setBufferHeld(bw_s.raw, bw_s.ownerHold().?, 0, fusionBufSlot(bias_root, "w_s"));
            try enc.setBufferHeld(bbias.raw, bbias.ownerHold().?, 0, fusionBufSlot(bias_root, "bias"));
            try enc.setBufferHeld(by_out.raw, by_out.ownerHold().?, 0, fusionBufSlot(bias_root, "y_out"));
            try enc.setValue(g.NaxInt8GemmB256fBiasBf16Params, &empty_p, fusionParamsSlot(bias_root));
            try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            for (y_h) |v| try std.testing.expectEqual(sentinel, v);
        }
    }
}
