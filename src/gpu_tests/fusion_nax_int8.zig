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
        const tiles = ((M + 63) / 64) * ((N + 63) / 64);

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
            try enc.dispatchThreadgroups(.{ @intCast(tiles), 1, 1 }, .{ 128, 1, 1 });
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
            try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            for (y_h) |v| try std.testing.expectEqual(sentinel, v);
        }
    }
}

const HINT4_LUT_G16 = [256]i8{
    -36,  -27, -21, -16, -12, -9,  -5,  -2,  2,  5,  9,  12, 16, 21, 27, 36,
    -42,  -32, -25, -19, -14, -10, -6,  -2,  2,  6,  10, 14, 19, 25, 32, 42,
    -48,  -36, -28, -22, -16, -11, -7,  -2,  2,  7,  11, 16, 22, 28, 36, 48,
    -54,  -41, -32, -25, -19, -13, -8,  -3,  3,  8,  13, 19, 25, 32, 41, 54,
    -60,  -45, -35, -28, -21, -14, -9,  -3,  3,  9,  14, 21, 28, 35, 45, 60,
    -66,  -50, -39, -30, -23, -16, -9,  -3,  3,  9,  16, 23, 30, 39, 50, 66,
    -72,  -55, -43, -33, -25, -17, -10, -3,  3,  10, 17, 25, 33, 43, 55, 72,
    -78,  -59, -46, -36, -27, -19, -11, -4,  4,  11, 19, 27, 36, 46, 59, 78,
    -83,  -64, -50, -39, -29, -20, -12, -4,  4,  12, 20, 29, 39, 50, 64, 83,
    -90,  -68, -54, -42, -31, -22, -13, -4,  4,  13, 22, 31, 42, 54, 68, 90,
    -100, -71, -57, -44, -33, -23, -14, -5,  5,  14, 23, 33, 44, 57, 71, 100,
    -94,  -78, -61, -47, -35, -25, -15, -5,  5,  15, 25, 35, 47, 61, 78, 94,
    -110, -76, -64, -50, -37, -26, -15, -5,  5,  15, 26, 37, 50, 64, 76, 110,
    -104, -84, -68, -53, -40, -28, -16, -5,  5,  16, 28, 40, 53, 68, 84, 104,
    -117, -88, -73, -56, -42, -29, -17, -6,  6,  17, 29, 42, 56, 73, 88, 117,
    -127, -91, -75, -58, -44, -31, -18, -6,  6,  18, 31, 44, 58, 75, 91, 127,
};

const HINT4_LUT_G32 = [256]i8{
    -56,  -42, -33, -26, -19, -13, -8,  -3,  3,  8,  13, 19, 26, 33, 42, 56,
    -61,  -46, -36, -28, -21, -15, -9,  -3,  3,  9,  15, 21, 28, 36, 46, 61,
    -65,  -49, -39, -30, -23, -16, -9,  -3,  3,  9,  16, 23, 30, 39, 49, 65,
    -70,  -53, -42, -32, -24, -17, -10, -3,  3,  10, 17, 24, 32, 42, 53, 70,
    -74,  -57, -44, -34, -26, -18, -11, -4,  4,  11, 18, 26, 34, 44, 57, 74,
    -80,  -60, -47, -37, -27, -19, -11, -4,  4,  11, 19, 27, 37, 47, 60, 80,
    -82,  -64, -50, -39, -29, -20, -12, -4,  4,  12, 20, 29, 39, 50, 64, 82,
    -89,  -67, -53, -41, -31, -21, -13, -4,  4,  13, 21, 31, 41, 53, 67, 89,
    -92,  -71, -56, -43, -32, -23, -13, -4,  4,  13, 23, 32, 43, 56, 71, 92,
    -98,  -75, -58, -45, -34, -24, -14, -5,  5,  14, 24, 34, 45, 58, 75, 98,
    -103, -78, -61, -47, -36, -25, -15, -5,  5,  15, 25, 36, 47, 61, 78, 103,
    -108, -82, -64, -50, -37, -26, -15, -5,  5,  15, 26, 37, 50, 64, 82, 108,
    -111, -88, -67, -52, -39, -27, -16, -5,  5,  16, 27, 39, 52, 67, 88, 111,
    -127, -83, -68, -54, -41, -28, -17, -6,  6,  17, 28, 41, 54, 68, 83, 127,
    -116, -92, -72, -56, -42, -29, -17, -6,  6,  17, 29, 42, 56, 72, 92, 116,
    -127, -97, -73, -58, -44, -31, -18, -6,  6,  18, 31, 44, 58, 73, 97, 127,
};

const MXFP4_E2M1_X2_I8 = [16]i8{
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

fn mxfp4E8m0HalfF64(e8m0: u8) f64 {
    return std.math.ldexp(@as(f64, 0.5), @as(i32, e8m0) - 127);
}

fn nextRandByte(st: *u64) u8 {
    st.* = st.* *% 6364136223846793005 +% 1442695040888963407;
    return @truncate(st.* >> 56);
}

test "gpu: nax_int8 swappable in-TGP HINT4M_G32 loader vs f64 reference" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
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

    var st: u64 = 0x414D_3200;
    const root = g.graph_nax_int8_gemm_hint4m_g32_bf16.single;

    for (shapes) |sh| {
        const M = sh.m;
        const N = sh.n;
        const K = sh.k;
        const NB = K / 256;

        var bx_q = try qs.Buffer.alloc(ctx.dev, M * K);
        defer bx_q.deinit();
        var bw_packed = try qs.Buffer.alloc(ctx.dev, N * (K / 2));
        defer bw_packed.deinit();
        var bmscales = try qs.Buffer.alloc(ctx.dev, N * NB * 4);
        defer bmscales.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, NB * M * 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, NB * N * 4);
        defer bw_s.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_out.deinit();
        var by_det = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_det.deinit();

        const xq = bx_q.sliceAs(i8, M * K).?;
        const wp = bw_packed.sliceAs(u8, N * (K / 2)).?;
        const ms = bmscales.sliceAs(u32, N * NB).?;
        const xs = bx_s.sliceAs(f32, NB * M).?;
        const ws = bw_s.sliceAs(f32, NB * N).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (wp) |*v| v.* = nextRandByte(&st);
        for (ms) |*v| {
            var m32: u32 = 0;
            for (0..8) |g32| {
                const nib: u32 = nextRandByte(&st) & 0xF;
                m32 |= nib << @intCast(g32 * 4);
            }
            v.* = m32;
        }
        for (xs) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);

        const tx_q = try bx_q.asTensor(&.{ @intCast(M), @intCast(K) }, .int8);
        const tw_p = try bw_packed.asTensor(&.{ @intCast(N), @intCast(K / 2) }, .uint8);
        const tms = try bmscales.asTensor(&.{ @intCast(N), @intCast(NB) }, .uint32);
        const tx_s = try bx_s.asTensor(&.{ @intCast(NB), @intCast(M) }, .float32);
        const tw_s = try bw_s.asTensor(&.{ @intCast(NB), @intCast(N) }, .float32);
        const ty_out = try by_out.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_det = try by_det.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        const p: g.NaxInt8GemmHint4mG32Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const tiles = ((M + 63) / 64) * ((N + 63) / 64);

        for ([_]qs.Tensor{ ty_out, ty_det }) |dst_y| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(tx_q, fusionBufSlot(root, "x_q"));
            try enc.setTensorReadOnly(tw_p, fusionBufSlot(root, "w_packed"));
            try enc.setTensorReadOnly(tms, fusionBufSlot(root, "mscales"));
            try enc.setTensorReadOnly(tx_s, fusionBufSlot(root, "x_s"));
            try enc.setTensorReadOnly(tw_s, fusionBufSlot(root, "w_s"));
            try enc.setTensor(dst_y, fusionBufSlot(root, "y_out"));
            try enc.setValue(g.NaxInt8GemmHint4mG32Bf16Params, &p, fusionParamsSlot(root));
            try enc.dispatchThreadgroups(.{ @intCast(tiles), 1, 1 }, .{ 128, 1, 1 });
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
    }

    // Empty-shape safety.
    {
        var bx_q = try qs.Buffer.alloc(ctx.dev, 256);
        defer bx_q.deinit();
        var bw_p = try qs.Buffer.alloc(ctx.dev, 128);
        defer bw_p.deinit();
        var bms = try qs.Buffer.alloc(ctx.dev, 4);
        defer bms.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, 4);
        defer bw_s.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer by_out.deinit();

        const y_h = by_out.sliceAs(u16, 64).?;
        const sentinel: u16 = qs.f32ToBf16(-41.0);
        for ([_]g.NaxInt8GemmHint4mG32Bf16Params{
            .{ .m_dim = 0, .n_dim = 64, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 0, .k_dim = 256 },
            .{ .m_dim = 64, .n_dim = 64, .k_dim = 0 },
        }) |empty_p| {
            @memset(y_h, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso);
            try enc.setBufferHeld(bx_q.raw, bx_q.ownerHold().?, 0, fusionBufSlot(root, "x_q"));
            try enc.setBufferHeld(bw_p.raw, bw_p.ownerHold().?, 0, fusionBufSlot(root, "w_packed"));
            try enc.setBufferHeld(bms.raw, bms.ownerHold().?, 0, fusionBufSlot(root, "mscales"));
            try enc.setBufferHeld(bx_s.raw, bx_s.ownerHold().?, 0, fusionBufSlot(root, "x_s"));
            try enc.setBufferHeld(bw_s.raw, bw_s.ownerHold().?, 0, fusionBufSlot(root, "w_s"));
            try enc.setBufferHeld(by_out.raw, by_out.ownerHold().?, 0, fusionBufSlot(root, "y_out"));
            try enc.setValue(g.NaxInt8GemmHint4mG32Bf16Params, &empty_p, fusionParamsSlot(root));
            try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            for (y_h) |v| try std.testing.expectEqual(sentinel, v);
        }
    }
}

test "gpu: nax_int8 vectorized 17B OCP MXFP4->INT8 loader (incl. e8m0=0,1 FTZ & tail u64) vs f64 reference" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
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

    var st: u64 = 0xAF40_17B0;
    const root = g.graph_nax_int8_gemm_mxfp4_bf16.single;

    for (shapes) |sh| {
        const M = sh.m;
        const N = sh.n;
        const K = sh.k;
        const NB = K / 32;
        const packed_bytes = N * NB * 17;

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
        for (xs) |*v| v.* = if (sh.ftz_test) @as(f32, @floatCast(std.math.ldexp(@as(f64, 1.0), 100))) else randUniform(&st, 0.002, 0.04);

        for (0..N) |n| {
            for (0..NB) |grp| {
                const off = (n * NB + grp) * 17;
                for (0..16) |bi| wp[off + bi] = nextRandByte(&st);
                wp[off + 16] = if (sh.ftz_test)
                    @as(u8, @intCast((n + grp) & 1)) // e8m0 in {0, 1}
                else
                    @as(u8, 123 + (nextRandByte(&st) % 7));
            }
        }

        const tx_q = try bx_q.asTensor(&.{ @intCast(M), @intCast(K) }, .int8);
        const tw_p = try bw_packed.asTensor(&.{@intCast(packed_bytes)}, .uint8);
        const tx_scale = try bx_scale.asTensor(&.{ @intCast(M), @intCast(NB) }, .float32);
        const ty_out = try by_out.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_det = try by_det.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        const p: g.NaxInt8GemmMxfp4Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const tiles = ((M + 63) / 64) * ((N + 63) / 64);

        for ([_]qs.Tensor{ ty_out, ty_det }) |dst_y| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(tx_q, fusionBufSlot(root, "x_q"));
            try enc.setTensorReadOnly(tw_p, fusionBufSlot(root, "w_packed"));
            try enc.setTensorReadOnly(tx_scale, fusionBufSlot(root, "x_scale"));
            try enc.setTensor(dst_y, fusionBufSlot(root, "y_out"));
            try enc.setValue(g.NaxInt8GemmMxfp4Bf16Params, &p, fusionParamsSlot(root));
            try enc.dispatchThreadgroups(.{ @intCast(tiles), 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const got = by_out.sliceAs(u16, M * N).?;
        const det = by_det.sliceAs(u16, M * N).?;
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
    }

    // Explicit e8m0=255 (NaN propagation) and e8m0=254 (FLT_MAX finite BF16 parity) checks.
    {
        const M: usize = 8;
        const N: usize = 16;
        const K: usize = 64;
        const NB: usize = K / 32;
        const packed_bytes = N * NB * 17;

        var bx_q = try qs.Buffer.alloc(ctx.dev, M * K);
        defer bx_q.deinit();
        var bw_packed = try qs.Buffer.alloc(ctx.dev, packed_bytes);
        defer bw_packed.deinit();
        var bx_scale = try qs.Buffer.alloc(ctx.dev, M * NB * 4);
        defer bx_scale.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_out.deinit();

        const xq = bx_q.sliceAs(i8, M * K).?;
        const wp = bw_packed.sliceAs(u8, packed_bytes).?;
        const xs = bx_scale.sliceAs(f32, M * NB).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, 10.0, 100.0))));
        // Small activation scale keeps sx = x_scale * 0.25f normal (>= 2^-126) and e8m0=254 product finite in BF16.
        for (xs) |*v| v.* = @as(f32, @floatCast(std.math.ldexp(@as(f64, 1.0), -120)));

        for (0..N) |n| {
            for (0..NB) |grp| {
                const off = (n * NB + grp) * 17;
                for (0..16) |bi| wp[off + bi] = 0x55; // nibble 5 -> +6 (nonzero)
                // Even columns: e8m0=254 (FLT_MAX -> finite); odd columns: e8m0=255 (qNaN).
                wp[off + 16] = if ((n & 1) == 1) 255 else 254;
            }
        }

        const tx_q = try bx_q.asTensor(&.{ @intCast(M), @intCast(K) }, .int8);
        const tw_p = try bw_packed.asTensor(&.{@intCast(packed_bytes)}, .uint8);
        const tx_scale = try bx_scale.asTensor(&.{ @intCast(M), @intCast(NB) }, .float32);
        const ty_out = try by_out.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const p: g.NaxInt8GemmMxfp4Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setTensorReadOnly(tx_q, fusionBufSlot(root, "x_q"));
        try enc.setTensorReadOnly(tw_p, fusionBufSlot(root, "w_packed"));
        try enc.setTensorReadOnly(tx_scale, fusionBufSlot(root, "x_scale"));
        try enc.setTensor(ty_out, fusionBufSlot(root, "y_out"));
        try enc.setValue(g.NaxInt8GemmMxfp4Bf16Params, &p, fusionParamsSlot(root));
        try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const got = by_out.sliceAs(u16, M * N).?;
        for (0..M) |m| {
            for (0..N) |n| {
                const idx = m * N + n;
                if ((n & 1) == 1) {
                    try std.testing.expect(std.math.isNan(qs.bf16ToF32(got[idx])));
                } else {
                    var acc_f64: f64 = 0.0;
                    for (0..NB) |grp| {
                        var dot_i32: i32 = 0;
                        for (0..32) |j| {
                            dot_i32 += @as(i32, xq[m * K + grp * 32 + j]) * 6;
                        }
                        acc_f64 += @as(f64, xs[m * NB + grp]) * mxfp4E8m0HalfF64(254) * @as(f64, @floatFromInt(dot_i32));
                    }
                    try std.testing.expect(!std.math.isNan(qs.bf16ToF32(got[idx])));
                    try std.testing.expect(bf16UlpDiff(got[idx], qs.f32ToBf16(@floatCast(acc_f64))) <= 1);
                }
            }
        }
    }

    // Empty-shape safety.
    {
        var bx_q = try qs.Buffer.alloc(ctx.dev, 32);
        defer bx_q.deinit();
        var bw_p = try qs.Buffer.alloc(ctx.dev, 17);
        defer bw_p.deinit();
        var bx_scale = try qs.Buffer.alloc(ctx.dev, 4);
        defer bx_scale.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer by_out.deinit();

        const y_h = by_out.sliceAs(u16, 64).?;
        const sentinel: u16 = qs.f32ToBf16(-55.0);
        for ([_]g.NaxInt8GemmMxfp4Bf16Params{
            .{ .m_dim = 0, .n_dim = 64, .k_dim = 32 },
            .{ .m_dim = 64, .n_dim = 0, .k_dim = 32 },
            .{ .m_dim = 64, .n_dim = 64, .k_dim = 0 },
        }) |empty_p| {
            @memset(y_h, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso);
            try enc.setBufferHeld(bx_q.raw, bx_q.ownerHold().?, 0, fusionBufSlot(root, "x_q"));
            try enc.setBufferHeld(bw_p.raw, bw_p.ownerHold().?, 0, fusionBufSlot(root, "w_packed"));
            try enc.setBufferHeld(bx_scale.raw, bx_scale.ownerHold().?, 0, fusionBufSlot(root, "x_scale"));
            try enc.setBufferHeld(by_out.raw, by_out.ownerHold().?, 0, fusionBufSlot(root, "y_out"));
            try enc.setValue(g.NaxInt8GemmMxfp4Bf16Params, &empty_p, fusionParamsSlot(root));
            try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            for (y_h) |v| try std.testing.expectEqual(sentinel, v);
        }
    }
}

test "gpu: nax_int8 NaxInt8MoeCore grouped-GEMM and weighted scatter-add (all 8 MoE graphs) vs f64 reference" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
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

    var st: u64 = 0xA0E8_1780;

    var bexp_off = try qs.Buffer.alloc(ctx.dev, (num_experts + 1) * 4);
    defer bexp_off.deinit();
    @memcpy(bexp_off.sliceAs(u32, num_experts + 1).?, &exp_offsets_vals);

    var btok_idx = try qs.Buffer.alloc(ctx.dev, total_assignments * 4);
    defer btok_idx.deinit();
    const tok_idx = btok_idx.sliceAs(u32, total_assignments).?;
    var bscat_idx = try qs.Buffer.alloc(ctx.dev, total_assignments * 4);
    defer bscat_idx.deinit();
    const scat_idx = bscat_idx.sliceAs(u32, total_assignments).?;
    var broute_w = try qs.Buffer.alloc(ctx.dev, total_assignments * 4);
    defer broute_w.deinit();
    const route_w = broute_w.sliceAs(f32, total_assignments).?;

    for (0..total_assignments) |row| {
        tok_idx[row] = @intCast((row * 7 + 3) % num_tokens);
        // Deliberately collide scatter destinations across experts.
        scat_idx[row] = @intCast((row * 5 + 1) % num_tokens);
        route_w[row] = randUniform(&st, 0.1, 0.9);
    }

    // ── FG=256 MoE graphs (6): i8_b256f (+scatter), hint4l_g16 (+scatter), hint4m_g32, hint8_packed ──
    {
        const K: usize = 512;
        const NB: usize = K / 256;

        var bx_q = try qs.Buffer.alloc(ctx.dev, num_tokens * K);
        defer bx_q.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, NB * num_tokens * 4);
        defer bx_s.deinit();
        const xq = bx_q.sliceAs(i8, num_tokens * K).?;
        const xs = bx_s.sliceAs(f32, NB * num_tokens).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (xs) |*v| v.* = randUniform(&st, 0.002, 0.04);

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
            var bw_q = try qs.Buffer.alloc(ctx.dev, num_experts * N * K);
            defer bw_q.deinit();
            var bw_s = try qs.Buffer.alloc(ctx.dev, num_experts * NB * N * 4);
            defer bw_s.deinit();
            var by_grp = try qs.Buffer.alloc(ctx.dev, total_assignments * N * 2);
            defer by_grp.deinit();
            var by_det = try qs.Buffer.alloc(ctx.dev, total_assignments * N * 2);
            defer by_det.deinit();
            var by_scat = try qs.Buffer.alloc(ctx.dev, num_tokens * N * 4);
            defer by_scat.deinit();

            const wq = bw_q.sliceAs(i8, num_experts * N * K).?;
            const ws = bw_s.sliceAs(f32, num_experts * NB * N).?;
            for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
            for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);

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

            for ([_]*qs.Buffer{ &by_grp, &by_det }) |dst| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(pso_grp);
                try enc.setBufferHeld(bexp_off.raw, bexp_off.ownerHold().?, 0, fusionBufSlot(r_grp, "expert_offsets"));
                try enc.setBufferHeld(btok_idx.raw, btok_idx.ownerHold().?, 0, fusionBufSlot(r_grp, "token_indices"));
                try enc.setBufferHeld(bx_q.raw, bx_q.ownerHold().?, 0, fusionBufSlot(r_grp, "x_q"));
                try enc.setBufferHeld(bw_q.raw, bw_q.ownerHold().?, 0, fusionBufSlot(r_grp, "w_q"));
                try enc.setBufferHeld(bx_s.raw, bx_s.ownerHold().?, 0, fusionBufSlot(r_grp, "x_s"));
                try enc.setBufferHeld(bw_s.raw, bw_s.ownerHold().?, 0, fusionBufSlot(r_grp, "w_s"));
                try enc.setBufferHeld(dst.raw, dst.ownerHold().?, 0, fusionBufSlot(r_grp, "y_out"));
                try enc.setValue(g.NaxInt8MoeParams, &p_moe, fusionParamsSlot(r_grp));
                try enc.dispatchThreadgroups(grid, tg);
                enc.end();
                _ = try cb.commitAndWait();
            }

            const y_scat_f32 = by_scat.sliceAs(f32, num_tokens * N).?;
            @memset(y_scat_f32, 0.0);
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(pso_scat);
                try enc.setBufferHeld(bexp_off.raw, bexp_off.ownerHold().?, 0, fusionBufSlot(r_scat, "expert_offsets"));
                try enc.setBufferHeld(btok_idx.raw, btok_idx.ownerHold().?, 0, fusionBufSlot(r_scat, "token_indices"));
                try enc.setBufferHeld(bx_q.raw, bx_q.ownerHold().?, 0, fusionBufSlot(r_scat, "x_q"));
                try enc.setBufferHeld(bw_q.raw, bw_q.ownerHold().?, 0, fusionBufSlot(r_scat, "w_q"));
                try enc.setBufferHeld(bx_s.raw, bx_s.ownerHold().?, 0, fusionBufSlot(r_scat, "x_s"));
                try enc.setBufferHeld(bw_s.raw, bw_s.ownerHold().?, 0, fusionBufSlot(r_scat, "w_s"));
                try enc.setBufferHeld(bscat_idx.raw, bscat_idx.ownerHold().?, 0, fusionBufSlot(r_scat, "scatter_indices"));
                try enc.setBufferHeld(broute_w.raw, broute_w.ownerHold().?, 0, fusionBufSlot(r_scat, "route_weights"));
                try enc.setBufferHeld(by_scat.raw, by_scat.ownerHold().?, 0, fusionBufSlot(r_scat, "y_out"));
                try enc.setValue(g.NaxInt8MoeParams, &p_moe, fusionParamsSlot(r_scat));
                try enc.dispatchThreadgroups(grid, tg);
                enc.end();
                _ = try cb.commitAndWait();
            }

            const ref_scat = try std.testing.allocator.alloc(f64, num_tokens * N);
            defer std.testing.allocator.free(ref_scat);
            @memset(ref_scat, 0.0);

            const got = by_grp.sliceAs(u16, total_assignments * N).?;
            const det = by_det.sliceAs(u16, total_assignments * N).?;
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
        }

        // 3 & 4: HINT4L_G16 grouped BF16 + weighted atomic scatter f32
        {
            var bw_p = try qs.Buffer.alloc(ctx.dev, num_experts * N * (K / 2));
            defer bw_p.deinit();
            var bms = try qs.Buffer.alloc(ctx.dev, num_experts * N * NB * 8);
            defer bms.deinit();
            var bw_s = try qs.Buffer.alloc(ctx.dev, num_experts * NB * N * 4);
            defer bw_s.deinit();
            var by_grp = try qs.Buffer.alloc(ctx.dev, total_assignments * N * 2);
            defer by_grp.deinit();
            var by_scat = try qs.Buffer.alloc(ctx.dev, num_tokens * N * 4);
            defer by_scat.deinit();

            const wp = bw_p.sliceAs(u8, num_experts * N * (K / 2)).?;
            const ms = bms.sliceAs(u64, num_experts * N * NB).?;
            const ws = bw_s.sliceAs(f32, num_experts * NB * N).?;
            for (wp) |*v| v.* = nextRandByte(&st);
            for (ms) |*v| {
                var m64: u64 = 0;
                for (0..16) |g16| m64 |= (@as(u64, nextRandByte(&st) & 0xF)) << @intCast(g16 * 4);
                v.* = m64;
            }
            for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);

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
                enc.setPipeline(pso_grp);
                try enc.setBufferHeld(bexp_off.raw, bexp_off.ownerHold().?, 0, fusionBufSlot(r_grp, "expert_offsets"));
                try enc.setBufferHeld(btok_idx.raw, btok_idx.ownerHold().?, 0, fusionBufSlot(r_grp, "token_indices"));
                try enc.setBufferHeld(bx_q.raw, bx_q.ownerHold().?, 0, fusionBufSlot(r_grp, "x_q"));
                try enc.setBufferHeld(bw_p.raw, bw_p.ownerHold().?, 0, fusionBufSlot(r_grp, "w_packed"));
                try enc.setBufferHeld(bms.raw, bms.ownerHold().?, 0, fusionBufSlot(r_grp, "mscales"));
                try enc.setBufferHeld(bx_s.raw, bx_s.ownerHold().?, 0, fusionBufSlot(r_grp, "x_s"));
                try enc.setBufferHeld(bw_s.raw, bw_s.ownerHold().?, 0, fusionBufSlot(r_grp, "w_s"));
                try enc.setBufferHeld(by_grp.raw, by_grp.ownerHold().?, 0, fusionBufSlot(r_grp, "y_out"));
                try enc.setValue(g.NaxInt8MoeParams, &p_moe, fusionParamsSlot(r_grp));
                try enc.dispatchThreadgroups(grid, tg);
                enc.end();
                _ = try cb.commitAndWait();
            }

            const y_scat_f32 = by_scat.sliceAs(f32, num_tokens * N).?;
            @memset(y_scat_f32, 0.0);
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(pso_scat);
                try enc.setBufferHeld(bexp_off.raw, bexp_off.ownerHold().?, 0, fusionBufSlot(r_scat, "expert_offsets"));
                try enc.setBufferHeld(btok_idx.raw, btok_idx.ownerHold().?, 0, fusionBufSlot(r_scat, "token_indices"));
                try enc.setBufferHeld(bx_q.raw, bx_q.ownerHold().?, 0, fusionBufSlot(r_scat, "x_q"));
                try enc.setBufferHeld(bw_p.raw, bw_p.ownerHold().?, 0, fusionBufSlot(r_scat, "w_packed"));
                try enc.setBufferHeld(bms.raw, bms.ownerHold().?, 0, fusionBufSlot(r_scat, "mscales"));
                try enc.setBufferHeld(bx_s.raw, bx_s.ownerHold().?, 0, fusionBufSlot(r_scat, "x_s"));
                try enc.setBufferHeld(bw_s.raw, bw_s.ownerHold().?, 0, fusionBufSlot(r_scat, "w_s"));
                try enc.setBufferHeld(bscat_idx.raw, bscat_idx.ownerHold().?, 0, fusionBufSlot(r_scat, "scatter_indices"));
                try enc.setBufferHeld(broute_w.raw, broute_w.ownerHold().?, 0, fusionBufSlot(r_scat, "route_weights"));
                try enc.setBufferHeld(by_scat.raw, by_scat.ownerHold().?, 0, fusionBufSlot(r_scat, "y_out"));
                try enc.setValue(g.NaxInt8MoeParams, &p_moe, fusionParamsSlot(r_scat));
                try enc.dispatchThreadgroups(grid, tg);
                enc.end();
                _ = try cb.commitAndWait();
            }

            const ref_scat = try std.testing.allocator.alloc(f64, num_tokens * N);
            defer std.testing.allocator.free(ref_scat);
            @memset(ref_scat, 0.0);
            const got = by_grp.sliceAs(u16, total_assignments * N).?;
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
        }

        // 5: HINT4M_G32 grouped BF16
        {
            var bw_p = try qs.Buffer.alloc(ctx.dev, num_experts * N * (K / 2));
            defer bw_p.deinit();
            var bms = try qs.Buffer.alloc(ctx.dev, num_experts * N * NB * 4);
            defer bms.deinit();
            var bw_s = try qs.Buffer.alloc(ctx.dev, num_experts * NB * N * 4);
            defer bw_s.deinit();
            var by_grp = try qs.Buffer.alloc(ctx.dev, total_assignments * N * 2);
            defer by_grp.deinit();

            const wp = bw_p.sliceAs(u8, num_experts * N * (K / 2)).?;
            const ms = bms.sliceAs(u32, num_experts * N * NB).?;
            const ws = bw_s.sliceAs(f32, num_experts * NB * N).?;
            for (wp) |*v| v.* = nextRandByte(&st);
            for (ms) |*v| {
                var m32: u32 = 0;
                for (0..8) |g32| m32 |= (@as(u32, nextRandByte(&st) & 0xF)) << @intCast(g32 * 4);
                v.* = m32;
            }
            for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);

            const pso_grp = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                .fn_name_z = fusion_gen.nax_int8_moe_hint4m_g32_bf16_metal_fn,
                .msl_source = fusion_gen.nax_int8_moe_hint4m_g32_bf16_metal_msl,
                .math_mode = fusion_gen.nax_int8_moe_hint4m_g32_bf16_metal_math_mode,
            });
            const r_grp = g.graph_nax_int8_moe_hint4m_g32_bf16.single;

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_grp);
            try enc.setBufferHeld(bexp_off.raw, bexp_off.ownerHold().?, 0, fusionBufSlot(r_grp, "expert_offsets"));
            try enc.setBufferHeld(btok_idx.raw, btok_idx.ownerHold().?, 0, fusionBufSlot(r_grp, "token_indices"));
            try enc.setBufferHeld(bx_q.raw, bx_q.ownerHold().?, 0, fusionBufSlot(r_grp, "x_q"));
            try enc.setBufferHeld(bw_p.raw, bw_p.ownerHold().?, 0, fusionBufSlot(r_grp, "w_packed"));
            try enc.setBufferHeld(bms.raw, bms.ownerHold().?, 0, fusionBufSlot(r_grp, "mscales"));
            try enc.setBufferHeld(bx_s.raw, bx_s.ownerHold().?, 0, fusionBufSlot(r_grp, "x_s"));
            try enc.setBufferHeld(bw_s.raw, bw_s.ownerHold().?, 0, fusionBufSlot(r_grp, "w_s"));
            try enc.setBufferHeld(by_grp.raw, by_grp.ownerHold().?, 0, fusionBufSlot(r_grp, "y_out"));
            try enc.setValue(g.NaxInt8MoeParams, &p_moe, fusionParamsSlot(r_grp));
            try enc.dispatchThreadgroups(grid, tg);
            enc.end();
            _ = try cb.commitAndWait();

            const got = by_grp.sliceAs(u16, total_assignments * N).?;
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
        }

        // 6: HINT8_H256 packed (260B/block) grouped BF16
        {
            const packed_bytes = num_experts * N * NB * 260;
            var bw_p = try qs.Buffer.alloc(ctx.dev, packed_bytes);
            defer bw_p.deinit();
            var by_grp = try qs.Buffer.alloc(ctx.dev, total_assignments * N * 2);
            defer by_grp.deinit();

            const wp = bw_p.sliceAs(u8, packed_bytes).?;
            for (0..num_experts * N * NB) |bidx| {
                const off = bidx * 260;
                for (0..256) |j| {
                    const qv: i8 = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
                    wp[off + j] = @bitCast(qv);
                }
                const wsv: f32 = randUniform(&st, 0.002, 0.04);
                std.mem.writeInt(u32, wp[off + 256 ..][0..4], @bitCast(wsv), .little);
            }

            const pso_grp = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                .fn_name_z = fusion_gen.nax_int8_moe_hint8_packed_bf16_metal_fn,
                .msl_source = fusion_gen.nax_int8_moe_hint8_packed_bf16_metal_msl,
                .math_mode = fusion_gen.nax_int8_moe_hint8_packed_bf16_metal_math_mode,
            });
            const r_grp = g.graph_nax_int8_moe_hint8_packed_bf16.single;

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_grp);
            try enc.setBufferHeld(bexp_off.raw, bexp_off.ownerHold().?, 0, fusionBufSlot(r_grp, "expert_offsets"));
            try enc.setBufferHeld(btok_idx.raw, btok_idx.ownerHold().?, 0, fusionBufSlot(r_grp, "token_indices"));
            try enc.setBufferHeld(bx_q.raw, bx_q.ownerHold().?, 0, fusionBufSlot(r_grp, "x_q"));
            try enc.setBufferHeld(bw_p.raw, bw_p.ownerHold().?, 0, fusionBufSlot(r_grp, "w_packed"));
            try enc.setBufferHeld(bx_s.raw, bx_s.ownerHold().?, 0, fusionBufSlot(r_grp, "x_s"));
            try enc.setBufferHeld(by_grp.raw, by_grp.ownerHold().?, 0, fusionBufSlot(r_grp, "y_out"));
            try enc.setValue(g.NaxInt8MoeParams, &p_moe, fusionParamsSlot(r_grp));
            try enc.dispatchThreadgroups(grid, tg);
            enc.end();
            _ = try cb.commitAndWait();

            const got = by_grp.sliceAs(u16, total_assignments * N).?;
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
        }
    }

    // ── FG=32 MoE graphs (2): MXFP4->INT8 grouped BF16 + weighted scatter f32 (NB=5 > SG_B=4) ──
    {
        const K: usize = 160;
        const NB: usize = K / 32; // 5 (tests SG_B=4 main chunk + 1-block tail)
        const packed_bytes = num_experts * N * NB * 17;

        var bx_q = try qs.Buffer.alloc(ctx.dev, num_tokens * K);
        defer bx_q.deinit();
        var bx_scale = try qs.Buffer.alloc(ctx.dev, num_tokens * NB * 4);
        defer bx_scale.deinit();
        var bw_p = try qs.Buffer.alloc(ctx.dev, packed_bytes);
        defer bw_p.deinit();
        var by_grp = try qs.Buffer.alloc(ctx.dev, total_assignments * N * 2);
        defer by_grp.deinit();
        var by_scat = try qs.Buffer.alloc(ctx.dev, num_tokens * N * 4);
        defer by_scat.deinit();

        const xq = bx_q.sliceAs(i8, num_tokens * K).?;
        const xs = bx_scale.sliceAs(f32, num_tokens * NB).?;
        const wp = bw_p.sliceAs(u8, packed_bytes).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (xs) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (0..num_experts * N * NB) |bidx| {
            const off = bidx * 17;
            for (0..16) |bi| wp[off + bi] = nextRandByte(&st);
            wp[off + 16] = @as(u8, 123 + (nextRandByte(&st) % 7));
        }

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
            enc.setPipeline(pso_grp);
            try enc.setBufferHeld(bexp_off.raw, bexp_off.ownerHold().?, 0, fusionBufSlot(r_grp, "expert_offsets"));
            try enc.setBufferHeld(btok_idx.raw, btok_idx.ownerHold().?, 0, fusionBufSlot(r_grp, "token_indices"));
            try enc.setBufferHeld(bx_q.raw, bx_q.ownerHold().?, 0, fusionBufSlot(r_grp, "x_q"));
            try enc.setBufferHeld(bw_p.raw, bw_p.ownerHold().?, 0, fusionBufSlot(r_grp, "w_packed"));
            try enc.setBufferHeld(bx_scale.raw, bx_scale.ownerHold().?, 0, fusionBufSlot(r_grp, "x_scale"));
            try enc.setBufferHeld(by_grp.raw, by_grp.ownerHold().?, 0, fusionBufSlot(r_grp, "y_out"));
            try enc.setValue(g.NaxInt8MoeParams, &p_moe, fusionParamsSlot(r_grp));
            try enc.dispatchThreadgroups(grid, tg);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const y_scat_f32 = by_scat.sliceAs(f32, num_tokens * N).?;
        @memset(y_scat_f32, 0.0);
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso_scat);
            try enc.setBufferHeld(bexp_off.raw, bexp_off.ownerHold().?, 0, fusionBufSlot(r_scat, "expert_offsets"));
            try enc.setBufferHeld(btok_idx.raw, btok_idx.ownerHold().?, 0, fusionBufSlot(r_scat, "token_indices"));
            try enc.setBufferHeld(bx_q.raw, bx_q.ownerHold().?, 0, fusionBufSlot(r_scat, "x_q"));
            try enc.setBufferHeld(bw_p.raw, bw_p.ownerHold().?, 0, fusionBufSlot(r_scat, "w_packed"));
            try enc.setBufferHeld(bx_scale.raw, bx_scale.ownerHold().?, 0, fusionBufSlot(r_scat, "x_scale"));
            try enc.setBufferHeld(bscat_idx.raw, bscat_idx.ownerHold().?, 0, fusionBufSlot(r_scat, "scatter_indices"));
            try enc.setBufferHeld(broute_w.raw, broute_w.ownerHold().?, 0, fusionBufSlot(r_scat, "route_weights"));
            try enc.setBufferHeld(by_scat.raw, by_scat.ownerHold().?, 0, fusionBufSlot(r_scat, "y_out"));
            try enc.setValue(g.NaxInt8MoeParams, &p_moe, fusionParamsSlot(r_scat));
            try enc.dispatchThreadgroups(grid, tg);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const ref_scat = try std.testing.allocator.alloc(f64, num_tokens * N);
        defer std.testing.allocator.free(ref_scat);
        @memset(ref_scat, 0.0);
        const got = by_grp.sliceAs(u16, total_assignments * N).?;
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
    }
}

test "gpu: nax_int8 Wave-31B 0-ULP ping-pong NaxInt8GemvCore (all 7 decode GEMV graphs) vs f64 reference" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "nax_int8 Wave-31B NaxInt8GemvCore GPU parity")) return;

    var st: u64 = 0x31B0_DECD;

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
        inline for (cases) |cs| {
            const M = cs.m;
            const N = cs.n;
            const K = cs.k;
            const NB = K / 256;

            var bx = try qs.Buffer.alloc(ctx.dev, M * K * 2);
            defer bx.deinit();
            var bw = try qs.Buffer.alloc(ctx.dev, N * K);
            defer bw.deinit();
            var bws = try qs.Buffer.alloc(ctx.dev, NB * N * 4);
            defer bws.deinit();
            var by = try qs.Buffer.alloc(ctx.dev, M * N * 2);
            defer by.deinit();
            var by_det = try qs.Buffer.alloc(ctx.dev, M * N * 2);
            defer by_det.deinit();

            const xh = bx.sliceAs(u16, M * K).?;
            const wq = bw.sliceAs(i8, N * K).?;
            const ws = bws.sliceAs(f32, NB * N).?;
            for (xh) |*v| v.* = qs.f32ToBf16(randUniform(&st, -2.0, 2.0));
            for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
            for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);

            const p: g.NaxInt8GemvParams = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
            const r = comptime if (cs.use_m4) g.graph_nax_int8_gemv_i8_b256f_m4_bf16.single else g.graph_nax_int8_gemv_i8_b256f_m1_bf16.single;
            const pso = if (cs.use_m4) pso_m4 else pso_m1;
            const bm: usize = if (cs.use_m4) 4 else 1;
            const tn: u32 = @intCast((N + 7) / 8);
            const tm: u32 = @intCast((M + bm - 1) / bm);

            const stale_sentinel: u16 = qs.f32ToBf16(-99.0);
            for ([_]*qs.Buffer{ &by, &by_det }) |dst| {
                @memset(dst.sliceAs(u16, M * N).?, stale_sentinel);
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(pso);
                try enc.setBufferHeld(bx.raw, bx.ownerHold().?, 0, fusionBufSlot(r, "x_rot"));
                try enc.setBufferHeld(bw.raw, bw.ownerHold().?, 0, fusionBufSlot(r, "w_q"));
                try enc.setBufferHeld(bws.raw, bws.ownerHold().?, 0, fusionBufSlot(r, "w_s"));
                try enc.setBufferHeld(dst.raw, dst.ownerHold().?, 0, fusionBufSlot(r, "y_out"));
                try enc.setValue(g.NaxInt8GemvParams, &p, fusionParamsSlot(r));
                try enc.dispatchThreadgroups(.{ tn, tm, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }

            const got = by.sliceAs(u16, M * N).?;
            const det = by_det.sliceAs(u16, M * N).?;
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

        var bx = try qs.Buffer.alloc(ctx.dev, M * K * 2);
        defer bx.deinit();
        const xh = bx.sliceAs(u16, M * K).?;
        for (xh) |*v| v.* = qs.f32ToBf16(randUniform(&st, -2.0, 2.0));

        // 3: HINT8 packed M=1
        {
            const packed_bytes = N * NB * 260;
            var bw_p = try qs.Buffer.alloc(ctx.dev, packed_bytes);
            defer bw_p.deinit();
            var by = try qs.Buffer.alloc(ctx.dev, M * N * 2);
            defer by.deinit();
            const wp = bw_p.sliceAs(u8, packed_bytes).?;
            for (0..N * NB) |bidx| {
                const off = bidx * 260;
                for (0..256) |j| wp[off + j] = @bitCast(@as(i8, @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))))));
                std.mem.writeInt(u32, wp[off + 256 ..][0..4], @bitCast(randUniform(&st, 0.002, 0.04)), .little);
            }
            const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                .fn_name_z = fusion_gen.nax_int8_gemv_hint8_packed_m1_bf16_metal_fn,
                .msl_source = fusion_gen.nax_int8_gemv_hint8_packed_m1_bf16_metal_msl,
                .math_mode = fusion_gen.nax_int8_gemv_hint8_packed_m1_bf16_metal_math_mode,
            });
            const r = g.graph_nax_int8_gemv_hint8_packed_m1_bf16.single;
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso);
            try enc.setBufferHeld(bx.raw, bx.ownerHold().?, 0, fusionBufSlot(r, "x_rot"));
            try enc.setBufferHeld(bw_p.raw, bw_p.ownerHold().?, 0, fusionBufSlot(r, "w_packed"));
            try enc.setBufferHeld(by.raw, by.ownerHold().?, 0, fusionBufSlot(r, "y_out"));
            try enc.setValue(g.NaxInt8GemvParams, &p, fusionParamsSlot(r));
            try enc.dispatchThreadgroups(.{ tn, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            const got = by.sliceAs(u16, N).?;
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
        }

        // 4 & 5: HINT4L_G16 M=1 + HINT4L_G16 M=1 Residual
        {
            var bw_p = try qs.Buffer.alloc(ctx.dev, N * (K / 2));
            defer bw_p.deinit();
            var bms = try qs.Buffer.alloc(ctx.dev, N * NB * 8);
            defer bms.deinit();
            var bws = try qs.Buffer.alloc(ctx.dev, NB * N * 4);
            defer bws.deinit();
            var bres = try qs.Buffer.alloc(ctx.dev, N * 2);
            defer bres.deinit();
            var by_plain = try qs.Buffer.alloc(ctx.dev, N * 2);
            defer by_plain.deinit();
            var by_res = try qs.Buffer.alloc(ctx.dev, N * 2);
            defer by_res.deinit();

            const wp = bw_p.sliceAs(u8, N * (K / 2)).?;
            const ms = bms.sliceAs(u64, N * NB).?;
            const ws = bws.sliceAs(f32, NB * N).?;
            const res_h = bres.sliceAs(u16, N).?;
            for (wp) |*v| v.* = nextRandByte(&st);
            for (ms) |*v| {
                var m64: u64 = 0;
                for (0..16) |g16| m64 |= (@as(u64, nextRandByte(&st) & 0xF)) << @intCast(g16 * 4);
                v.* = m64;
            }
            for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);
            for (res_h) |*v| v.* = qs.f32ToBf16(randUniform(&st, -3.0, 3.0));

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
                enc.setPipeline(pso_p);
                try enc.setBufferHeld(bx.raw, bx.ownerHold().?, 0, fusionBufSlot(rp, "x_rot"));
                try enc.setBufferHeld(bw_p.raw, bw_p.ownerHold().?, 0, fusionBufSlot(rp, "w_packed"));
                try enc.setBufferHeld(bms.raw, bms.ownerHold().?, 0, fusionBufSlot(rp, "mscales"));
                try enc.setBufferHeld(bws.raw, bws.ownerHold().?, 0, fusionBufSlot(rp, "w_s"));
                try enc.setBufferHeld(by_plain.raw, by_plain.ownerHold().?, 0, fusionBufSlot(rp, "y_out"));
                try enc.setValue(g.NaxInt8GemvParams, &p, fusionParamsSlot(rp));
                try enc.dispatchThreadgroups(.{ tn, 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(pso_r);
                try enc.setBufferHeld(bx.raw, bx.ownerHold().?, 0, fusionBufSlot(rr, "x_rot"));
                try enc.setBufferHeld(bw_p.raw, bw_p.ownerHold().?, 0, fusionBufSlot(rr, "w_packed"));
                try enc.setBufferHeld(bms.raw, bms.ownerHold().?, 0, fusionBufSlot(rr, "mscales"));
                try enc.setBufferHeld(bws.raw, bws.ownerHold().?, 0, fusionBufSlot(rr, "w_s"));
                try enc.setBufferHeld(bres.raw, bres.ownerHold().?, 0, fusionBufSlot(rr, "residual"));
                try enc.setBufferHeld(by_res.raw, by_res.ownerHold().?, 0, fusionBufSlot(rr, "y_out"));
                try enc.setValue(g.NaxInt8GemvParams, &p, fusionParamsSlot(rr));
                try enc.dispatchThreadgroups(.{ tn, 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }

            const got_p = by_plain.sliceAs(u16, N).?;
            const got_r = by_res.sliceAs(u16, N).?;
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
        }

        // 6: HINT4M_G32 M=1
        {
            var bw_p = try qs.Buffer.alloc(ctx.dev, N * (K / 2));
            defer bw_p.deinit();
            var bms = try qs.Buffer.alloc(ctx.dev, N * NB * 4);
            defer bms.deinit();
            var bws = try qs.Buffer.alloc(ctx.dev, NB * N * 4);
            defer bws.deinit();
            var by = try qs.Buffer.alloc(ctx.dev, N * 2);
            defer by.deinit();

            const wp = bw_p.sliceAs(u8, N * (K / 2)).?;
            const ms = bms.sliceAs(u32, N * NB).?;
            const ws = bws.sliceAs(f32, NB * N).?;
            for (wp) |*v| v.* = nextRandByte(&st);
            for (ms) |*v| {
                var m32: u32 = 0;
                for (0..8) |g32| m32 |= (@as(u32, nextRandByte(&st) & 0xF)) << @intCast(g32 * 4);
                v.* = m32;
            }
            for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);

            const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                .fn_name_z = fusion_gen.nax_int8_gemv_hint4m_g32_m1_bf16_metal_fn,
                .msl_source = fusion_gen.nax_int8_gemv_hint4m_g32_m1_bf16_metal_msl,
                .math_mode = fusion_gen.nax_int8_gemv_hint4m_g32_m1_bf16_metal_math_mode,
            });
            const r = g.graph_nax_int8_gemv_hint4m_g32_m1_bf16.single;

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso);
            try enc.setBufferHeld(bx.raw, bx.ownerHold().?, 0, fusionBufSlot(r, "x_rot"));
            try enc.setBufferHeld(bw_p.raw, bw_p.ownerHold().?, 0, fusionBufSlot(r, "w_packed"));
            try enc.setBufferHeld(bms.raw, bms.ownerHold().?, 0, fusionBufSlot(r, "mscales"));
            try enc.setBufferHeld(bws.raw, bws.ownerHold().?, 0, fusionBufSlot(r, "w_s"));
            try enc.setBufferHeld(by.raw, by.ownerHold().?, 0, fusionBufSlot(r, "y_out"));
            try enc.setValue(g.NaxInt8GemvParams, &p, fusionParamsSlot(r));
            try enc.dispatchThreadgroups(.{ tn, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            const got = by.sliceAs(u16, N).?;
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
        }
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

        for (cases) |cs| {
            const N = cs.n;
            const K = cs.k;
            const NB = K / 32;
            const packed_bytes = N * NB * 17;

            var bx = try qs.Buffer.alloc(ctx.dev, K * 2);
            defer bx.deinit();
            var bw_p = try qs.Buffer.alloc(ctx.dev, packed_bytes);
            defer bw_p.deinit();
            var by = try qs.Buffer.alloc(ctx.dev, N * 2);
            defer by.deinit();
            var by_det = try qs.Buffer.alloc(ctx.dev, N * 2);
            defer by_det.deinit();

            const xh = bx.sliceAs(u16, K).?;
            const wp = bw_p.sliceAs(u8, packed_bytes).?;
            for (xh) |*v| v.* = qs.f32ToBf16(if (cs.ftz_test) @as(f32, @floatCast(std.math.ldexp(@as(f64, 1.0), 100))) else randUniform(&st, -2.0, 2.0));
            for (0..N * NB) |bidx| {
                const off = bidx * 17;
                for (0..16) |bi| wp[off + bi] = nextRandByte(&st);
                wp[off + 16] = if (cs.ftz_test) @as(u8, @intCast(bidx & 1)) else @as(u8, 123 + (nextRandByte(&st) % 7));
            }

            const p: g.NaxInt8GemvParams = .{ .m_dim = 1, .n_dim = @intCast(N), .k_dim = @intCast(K) };
            const tn: u32 = @intCast((N + 63) / 64);

            for ([_]*qs.Buffer{ &by, &by_det }) |dst| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(pso);
                try enc.setBufferHeld(bx.raw, bx.ownerHold().?, 0, fusionBufSlot(r, "x_rot"));
                try enc.setBufferHeld(bw_p.raw, bw_p.ownerHold().?, 0, fusionBufSlot(r, "w_packed"));
                try enc.setBufferHeld(dst.raw, dst.ownerHold().?, 0, fusionBufSlot(r, "y_out"));
                try enc.setValue(g.NaxInt8GemvParams, &p, fusionParamsSlot(r));
                try enc.dispatchThreadgroups(.{ tn, 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }

            const got = by.sliceAs(u16, N).?;
            const det = by_det.sliceAs(u16, N).?;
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
        }

        // Empty-shape safety.
        var bx = try qs.Buffer.alloc(ctx.dev, 64);
        defer bx.deinit();
        var bw_p = try qs.Buffer.alloc(ctx.dev, 17);
        defer bw_p.deinit();
        var by = try qs.Buffer.alloc(ctx.dev, 64 * 2);
        defer by.deinit();
        const y_h = by.sliceAs(u16, 64).?;
        const sentinel: u16 = qs.f32ToBf16(-33.0);
        for ([_]g.NaxInt8GemvParams{
            .{ .m_dim = 0, .n_dim = 64, .k_dim = 32 },
            .{ .m_dim = 1, .n_dim = 0, .k_dim = 32 },
            .{ .m_dim = 1, .n_dim = 64, .k_dim = 0 },
        }) |empty_p| {
            @memset(y_h, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso);
            try enc.setBufferHeld(bx.raw, bx.ownerHold().?, 0, fusionBufSlot(r, "x_rot"));
            try enc.setBufferHeld(bw_p.raw, bw_p.ownerHold().?, 0, fusionBufSlot(r, "w_packed"));
            try enc.setBufferHeld(by.raw, by.ownerHold().?, 0, fusionBufSlot(r, "y_out"));
            try enc.setValue(g.NaxInt8GemvParams, &empty_p, fusionParamsSlot(r));
            try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            for (y_h) |v| try std.testing.expectEqual(sentinel, v);
        }
    }
}
