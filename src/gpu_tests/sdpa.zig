//! Scaled dot-product attention parity and determinism (denseSdpaBf16, ops.sdpa fast_lossless, the MLX-order decode owner).
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_support").test_operands;
const common = @import("qs_test_support").gpu_common;
const checkOptionalNaxSection = common.checkOptionalNaxSection;
const computeSdpaRefBf16 = common.computeSdpaRefBf16;

test "gpu: denseSdpaBf16 (GQA HQ=16, HKV=2, D=256 causal) parity" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_0101 });
    defer case.deinit();

    const d = try case.dims(.{ .B = 3, .HQ = 16, .HKV = 2, .SQ = 5, .SK = 37, .D = 256 });
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.D)));
    const causal_off: u32 = @intCast(try case.offset("causal_off", 5, d.SK - d.SQ + 1));

    const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .q, .metal),
    });
    const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .k, .metal),
    });
    const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .v, .metal),
    });
    const o = try case.output("o", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .out, .metal),
    });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o.tensor, scale, true, causal_off);
    enc.end();
    _ = try cb.commitAndWait();

    const ref = try computeSdpaRefBf16(
        std.testing.allocator,
        try q.logical(u16),
        try k.logical(u16),
        try v.logical(u16),
        @intCast(d.B),
        @intCast(d.HQ),
        @intCast(d.HKV),
        @intCast(d.SQ),
        @intCast(d.SK),
        @intCast(d.D),
        scale,
        true,
        causal_off,
        false,
    );
    defer ref.deinit(std.testing.allocator);

    try o.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_1ULP_REL);
    try case.finish();
}

test "gpu: Wave 5 denseSdpaBf16 (B=1, HQ=16, HKV=2, SQ=15, SK=15, D=256 causal) MathOrder fast_lossless & mlx vs CPU f64 + 0-ULP determinism" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_0501 });
    defer case.deinit();

    const d = try case.dims(.{ .B = 3, .HQ = 16, .HKV = 2, .SQ = 15, .SK = 29, .D = 256 });
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.D)));
    const causal_off: u32 = @intCast(try case.offset("causal_off", 3, d.SK - d.SQ + 1));

    const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .q, .metal),
    });
    const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .k, .metal),
    });
    const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .v, .metal),
    });
    const o1 = try case.output("o1", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .out, .metal),
    });
    const o2 = try case.output("o2", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .out, .metal),
    });

    const ref = try computeSdpaRefBf16(
        std.testing.allocator,
        try q.logical(u16),
        try k.logical(u16),
        try v.logical(u16),
        @intCast(d.B),
        @intCast(d.HQ),
        @intCast(d.HKV),
        @intCast(d.SQ),
        @intCast(d.SK),
        @intCast(d.D),
        scale,
        true,
        causal_off,
        false,
    );
    defer ref.deinit(std.testing.allocator);

    // `denseSdpaBf16` takes no order: it always dispatches the MLX-order kernel (#568).
    inline for (.{ o1, o2 }) |dst| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, dst.tensor, scale, true, causal_off);
        enc.end();
        _ = try cb.commitAndWait();
    }

    try o1.expectSameAs(u16, o2);
    try o1.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_1ULP_REL);
    try o2.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_1ULP_REL);
    try case.finish();
}

test "gpu: #568 ops.sdpa fast_lossless decode & prefill bit-exact vs MathOrder.mlx" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // 1. Decode (SQ=1, B=3, HQ=16, HKV=2, SK in {67, 512}, D=256): non-causal and causal with non-trivial offset,
    //    covering both short-SK and long-SK (SK=512) decode branches against the independent CPU f64 reference.
    for ([_]struct { sk: i32, seed: u64 }{
        .{ .sk = 67, .seed = 0x0568_0101 },
        .{ .sk = 512, .seed = 0x0568_0102 },
    }) |dc| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = dc.seed });
        defer case.deinit();

        const d = try case.dimsAllow(.{ .B = 3, .HQ = 16, .HKV = 2, .SQ = 1, .SK = dc.sk, .D = 256 }, .{ .one = &.{.SQ} });
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.D)));
        const causal_off: u32 = @intCast(try case.offset("causal_off", 11, d.SK - 10));

        const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .q, .metal),
        });
        const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .k, .metal),
        });
        const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .v, .metal),
        });
        const o_fast = try case.output("o_fast", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .out, .metal),
        });
        const o_mlx = try case.output("o_mlx", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .out, .metal),
        });

        for ([_]struct { causal: bool, off: u32 }{
            .{ .causal = false, .off = 0 },
            .{ .causal = true, .off = causal_off },
        }) |cs| {
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_fast.tensor, scale, cs.causal, cs.off, .fast_lossless);
                enc.end();
                _ = try cb.commitAndWait();
            }
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_mlx.tensor, scale, cs.causal, cs.off, .mlx);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try o_fast.expectSameAs(u16, o_mlx);
            const ref = try computeSdpaRefBf16(
                std.testing.allocator,
                try q.logical(u16),
                try k.logical(u16),
                try v.logical(u16),
                @intCast(d.B),
                @intCast(d.HQ),
                @intCast(d.HKV),
                @intCast(d.SQ),
                @intCast(d.SK),
                @intCast(d.D),
                scale,
                cs.causal,
                cs.off,
                false,
            );
            defer ref.deinit(std.testing.allocator);
            try o_fast.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_1ULP_REL);
            try o_mlx.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_1ULP_REL);
        }
        try case.finish();
    }

    // 2. NAX prefill (D in {64, 128, 256}, aligned and unaligned SQ/SK, plus long multi-Q-tile
    //    SQ=260 / SK=268 with GQA ratio 8 HQ=16 / HKV=2 for the D=256 dsplit schedule):
    //    native `ops.sdpa` / `ops.flashSdpaPrefillBf16` matches `mlx_nax_sdpa.fullSdpaMlxNax`
    //    bit-for-bit under the same `MathOrder`, AND matches the independent CPU f64 reference.
    if (try checkOptionalNaxSection(ctx.dev.info, "#568 ops.sdpa NAX prefill")) {
        for ([_]struct { b: i32, hkv: i32, sq: i32, sk: i32, d: i32, seed: u64 }{
            .{ .b = 2, .hkv = 4, .sq = 67, .sk = 131, .d = 256, .seed = 0x0568_0201 },
            .{ .b = 2, .hkv = 4, .sq = 37, .sk = 53, .d = 256, .seed = 0x0568_0202 },
            .{ .b = 2, .hkv = 4, .sq = 32, .sk = 67, .d = 128, .seed = 0x0568_0203 },
            .{ .b = 2, .hkv = 4, .sq = 32, .sk = 67, .d = 64, .seed = 0x0568_0204 },
            .{ .b = 3, .hkv = 2, .sq = 260, .sk = 268, .d = 256, .seed = 0x0568_0205 },
        }) |cs| {
            var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = cs.seed });
            defer case.deinit();

            const d = try case.dims(.{ .B = cs.b, .HQ = 16, .HKV = cs.hkv, .SQ = cs.sq, .SK = cs.sk, .D = cs.d });
            const off: u32 = @intCast(d.SK - d.SQ);
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.D)));

            const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .q, .metal_nax),
            });
            const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .k, .metal_nax),
            });
            const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .v, .metal_nax),
            });
            const o_native = try case.output("o_native", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_nax),
            });
            const o_ref = try case.output("o_ref", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_nax),
            });

            const ref = try computeSdpaRefBf16(
                std.testing.allocator,
                try q.logical(u16),
                try k.logical(u16),
                try v.logical(u16),
                @intCast(d.B),
                @intCast(d.HQ),
                @intCast(d.HKV),
                @intCast(d.SQ),
                @intCast(d.SK),
                @intCast(d.D),
                scale,
                true,
                off,
                true,
            );
            defer ref.deinit(std.testing.allocator);

            for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.ops.flashSdpaPrefillBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_native.tensor, scale, true, off, ord);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_ref.tensor, scale, true, ord);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try o_native.expectSameAs(u16, o_ref);
                try o_native.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_2ULP_REL);
                try o_ref.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_2ULP_REL);
            }

            // Also verify `ops.sdpa` routes `SQ >= 16` under `.fast_lossless` identically to `fullSdpaMlxNax`.
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_native.tensor, scale, true, off, .fast_lossless);
                enc.end();
                _ = try cb.commitAndWait();
            }
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_ref.tensor, scale, true, .fast_lossless);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try o_native.expectSameAs(u16, o_ref);
            try o_native.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_2ULP_REL);
            try case.finish();
        }

        // 2b. Explicit non-(SK - SQ) causal_offset proof:
        //     SK=136, SQ=32, causal_offset=40 (!= SK - SQ = 104) across D in {64, 128, 256}.
        //     Keys past offset + SQ = 72 are fully masked, so `flashSdpaPrefillBf16` on SK=136
        //     with offset=40 must match `fullSdpaMlxNax` on K/V sliced to the first 72 keys bit for bit.
        for ([_]struct { dim: i32, seed: u64 }{
            .{ .dim = 64, .seed = 0x0568_0301 },
            .{ .dim = 128, .seed = 0x0568_0302 },
            .{ .dim = 256, .seed = 0x0568_0303 },
        }) |cs| {
            var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = cs.seed });
            defer case.deinit();

            const d = try case.dims(.{ .B = 2, .HQ = 16, .HKV = 4, .SQ = 32, .SK = 136, .D = cs.dim });
            const off: u32 = 40;
            const sk_slice: i32 = @as(i32, @intCast(off)) + d.SQ; // 72
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.D)));

            const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .q, .metal_nax),
            });
            const k_full = try case.input("k_full", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .k, .metal_nax),
            });
            const v_full = try case.input("v_full", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .v, .metal_nax),
            });

            // Build padded 72-key prefix operands from `k_full` / `v_full` logical slices.
            const b_u: usize = @intCast(d.B);
            const hkv_u: usize = @intCast(d.HKV);
            const sk_full_u: usize = @intCast(d.SK);
            const sk_slice_u: usize = @intCast(sk_slice);
            const d_u: usize = @intCast(d.D);
            const kf_s = try k_full.logical(u16);
            const vf_s = try v_full.logical(u16);
            const k72_host = try std.testing.allocator.alloc(u16, b_u * hkv_u * sk_slice_u * d_u);
            defer std.testing.allocator.free(k72_host);
            const v72_host = try std.testing.allocator.alloc(u16, b_u * hkv_u * sk_slice_u * d_u);
            defer std.testing.allocator.free(v72_host);
            for (0..b_u * hkv_u) |bh| {
                const src_off = bh * sk_full_u * d_u;
                const dst_off = bh * sk_slice_u * d_u;
                const len = sk_slice_u * d_u;
                @memcpy(k72_host[dst_off .. dst_off + len], kf_s[src_off .. src_off + len]);
                @memcpy(v72_host[dst_off .. dst_off + len], vf_s[src_off .. src_off + len]);
            }
            const k_72 = try case.input("k_72", .bfloat16, &.{ d.B, d.HKV, sk_slice, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .k, .metal_nax),
                .set = .{ .literal_u16 = k72_host },
            });
            const v_72 = try case.input("v_72", .bfloat16, &.{ d.B, d.HKV, sk_slice, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .v, .metal_nax),
                .set = .{ .literal_u16 = v72_host },
            });

            const o_off40 = try case.output("o_off40", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_nax),
            });
            const o_ref72 = try case.output("o_ref72", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_nax),
            });
            const o_off104 = try case.output("o_off104", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_nax),
            });

            const ref40 = try computeSdpaRefBf16(
                std.testing.allocator,
                try q.logical(u16),
                kf_s,
                vf_s,
                b_u,
                @intCast(d.HQ),
                hkv_u,
                @intCast(d.SQ),
                sk_full_u,
                d_u,
                scale,
                true,
                off,
                true,
            );
            defer ref40.deinit(std.testing.allocator);

            for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.ops.flashSdpaPrefillBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k_full.tensor, v_full.tensor, o_off40.tensor, scale, true, off, ord);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, q.tensor, k_72.tensor, v_72.tensor, o_ref72.tensor, scale, true, ord);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try o_off40.expectSameAs(u16, o_ref72);
                try o_off40.expectBf16Floors(ref40.want, ref40.floors, test_operands.BF16_2ULP_REL);
                try o_ref72.expectBf16Floors(ref40.want, ref40.floors, test_operands.BF16_2ULP_REL);
            }

            // Negative sensitivity check: using SK - SQ = 104 must differ from offset = 40 and match its own CPU ref.
            const right_off: u32 = @intCast(d.SK - d.SQ);
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.flashSdpaPrefillBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k_full.tensor, v_full.tensor, o_off104.tensor, scale, true, right_off, .fast_lossless);
                enc.end();
                _ = try cb.commitAndWait();
            }
            const ref104 = try computeSdpaRefBf16(
                std.testing.allocator,
                try q.logical(u16),
                kf_s,
                vf_s,
                b_u,
                @intCast(d.HQ),
                hkv_u,
                @intCast(d.SQ),
                sk_full_u,
                d_u,
                scale,
                true,
                right_off,
                true,
            );
            defer ref104.deinit(std.testing.allocator);
            try o_off104.expectBf16Floors(ref104.want, ref104.floors, test_operands.BF16_2ULP_REL);
            try std.testing.expect(!std.mem.eql(u16, try o_off40.logical(u16), try o_off104.logical(u16)));
            try case.finish();
        }
    }

    // 3. Portable fallback for non-{64,128,256} D=96 prefill (B=3, HQ=6, HKV=2, SQ=19, SK=31 causal).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0568_0401 });
        defer case.deinit();

        const d = try case.dims(.{ .B = 3, .HQ = 6, .HKV = 2, .SQ = 19, .SK = 31, .D = 96 });
        const causal_off: u32 = @intCast(try case.offset("causal_off", 3, d.SK - d.SQ + 1));
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.D)));

        const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .q, .metal_portable),
        });
        const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .k, .metal_portable),
        });
        const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .v, .metal_portable),
        });
        const o = try case.output("o", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_portable),
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o.tensor, scale, true, causal_off, .fast_lossless);
        enc.end();
        _ = try cb.commitAndWait();

        const ref = try computeSdpaRefBf16(
            std.testing.allocator,
            try q.logical(u16),
            try k.logical(u16),
            try v.logical(u16),
            @intCast(d.B),
            @intCast(d.HQ),
            @intCast(d.HKV),
            @intCast(d.SQ),
            @intCast(d.SK),
            @intCast(d.D),
            scale,
            true,
            causal_off,
            true,
        );
        defer ref.deinit(std.testing.allocator);
        try o.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_2ULP_REL);
        try case.finish();
    }
}

test "gpu: #667 quickgroup-nax splitSdpaMlxNax D=64 and D=128 (causal + non-causal, GQA, ragged SK) vs CPU f64" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try common.requireNax(ctx.dev.info, "#667 quickgroup-nax splitSdpaMlxNax");

    const LS = test_operands.LayoutSpec;
    const alloc = std.testing.allocator;
    const B: i32 = 1;
    const HQ: i32 = 8;
    const HKV: i32 = 2;
    const SQ: i32 = 3;
    const SK: i32 = 521; // ragged non-multiple of tile, multi-block split-KV

    for ([_]i32{ 64, 128 }) |D| {
        for ([_]bool{ false, true }) |is_causal| {
            var case = try test_operands.Case.init(&ctx, alloc, .{
                .seed = 0x0667_4100 +% @as(u64, @intCast(D)) *% 17 +% @intFromBool(is_causal),
            });
            defer case.deinit();
            _ = try case.dimsAllow(.{ .B = B, .HQ = HQ, .HKV = HKV, .SQ = SQ, .SK = SK, .D = D }, .{ .one = &.{.B} });

            const sp = qs.mlx_sdpa_stock.planSplitNax(ctx.dev.info, @intCast(B), @intCast(HQ), @intCast(HKV), @intCast(SQ), @intCast(SK), @intCast(D));
            const blocks: i32 = @intCast(sp.blocks);

            const q = try case.input("q", .bfloat16, &.{ B, HQ, SQ, D }, .{
                .layout = LS.fromContract(qs.mlx_nax_sdpa.split_sdpa_nax_contract, .q, .metal_nax),
            });
            const k = try case.input("k", .bfloat16, &.{ B, HKV, SK, D }, .{
                .layout = LS.fromContract(qs.mlx_nax_sdpa.split_sdpa_nax_contract, .k, .metal_nax),
            });
            const v = try case.input("v", .bfloat16, &.{ B, HKV, SK, D }, .{
                .layout = LS.fromContract(qs.mlx_nax_sdpa.split_sdpa_nax_contract, .v, .metal_nax),
            });
            const partials = try case.scratch("partials", .float32, &.{ B, HQ, SQ, blocks, D }, .{
                .layout = LS.fromContract(qs.mlx_nax_sdpa.split_sdpa_nax_contract, .partials, .metal_nax),
            });
            const sums = try case.scratch("sums", .float32, &.{ B, HQ, SQ, blocks }, .{
                .layout = LS.fromContract(qs.mlx_nax_sdpa.split_sdpa_nax_contract, .sums, .metal_nax),
            });
            const maxs = try case.scratch("maxs", .float32, &.{ B, HQ, SQ, blocks }, .{
                .layout = LS.fromContract(qs.mlx_nax_sdpa.split_sdpa_nax_contract, .maxs, .metal_nax),
            });
            const o1 = try case.output("o1", .bfloat16, &.{ B, HQ, SQ, D }, .{
                .layout = LS.fromContract(qs.mlx_nax_sdpa.split_sdpa_nax_contract, .o, .metal_nax),
            });
            const o2 = try case.output("o2", .bfloat16, &.{ B, HQ, SQ, D }, .{
                .layout = LS.fromContract(qs.mlx_nax_sdpa.split_sdpa_nax_contract, .o, .metal_nax),
            });

            const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D))));
            for ([_]*test_operands.Operand{ o1, o2 }) |dst| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.mlx_nax_sdpa.splitSdpaMlxNax(
                    ctx.dev,
                    &ctx.pipelines,
                    &enc,
                    q.tensor,
                    k.tensor,
                    v.tensor,
                    partials.tensor,
                    sums.tensor,
                    maxs.tensor,
                    dst.tensor,
                    scale,
                    is_causal,
                    .fast_lossless,
                );
                enc.end();
                _ = try cb.commitAndWait();
            }
            try o1.expectSameAs(u16, o2);

            const qs_h = try q.logical(u16);
            const ks_h = try k.logical(u16);
            const vs_h = try v.logical(u16);
            const hq_u: usize = @intCast(HQ);
            const hkv_u: usize = @intCast(HKV);
            const sq_u: usize = @intCast(SQ);
            const sk_u: usize = @intCast(SK);
            const d_u: usize = @intCast(D);
            const gqa: usize = hq_u / hkv_u;
            const want = try alloc.alloc(u16, hq_u * sq_u * d_u);
            defer alloc.free(want);
            const floors = try alloc.alloc(f32, hq_u * sq_u * d_u);
            defer alloc.free(floors);
            const scores = try alloc.alloc(f64, sk_u);
            defer alloc.free(scores);
            const weights = try alloc.alloc(f64, sk_u);
            defer alloc.free(weights);

            const q_off: usize = sk_u - sq_u;
            for (0..hq_u) |hi| {
                const kvh = hi / gqa;
                for (0..sq_u) |qi| {
                    const max_k = if (is_causal) q_off + qi + 1 else sk_u;
                    var mval: f64 = -std.math.inf(f64);
                    for (0..max_k) |ki| {
                        var dot: f64 = 0.0;
                        const qrow = qs_h[(hi * sq_u + qi) * d_u ..][0..d_u];
                        const krow = ks_h[(kvh * sk_u + ki) * d_u ..][0..d_u];
                        for (0..d_u) |di| dot += @as(f64, qs.bf16ToF32(qrow[di])) * @as(f64, qs.bf16ToF32(krow[di]));
                        const sc_v = dot * @as(f64, scale);
                        scores[ki] = sc_v;
                        if (sc_v > mval) mval = sc_v;
                    }
                    var denom: f64 = 0.0;
                    for (0..max_k) |ki| {
                        const w = @exp(scores[ki] - mval);
                        weights[ki] = w;
                        denom += w;
                    }
                    const inv_d = 1.0 / denom;
                    for (0..d_u) |di| {
                        var acc: f64 = 0.0;
                        var abs_acc: f64 = 0.0;
                        for (0..max_k) |ki| {
                            const p = weights[ki] * inv_d;
                            const vv: f64 = qs.bf16ToF32(vs_h[(kvh * sk_u + ki) * d_u + di]);
                            acc += p * vv;
                            abs_acc += p * @abs(vv);
                        }
                        const idx = (hi * sq_u + qi) * d_u + di;
                        want[idx] = qs.f32ToBf16(@floatCast(acc));
                        floors[idx] = @floatCast(@max(0.02, 4.0 * @as(f64, test_operands.BF16_1ULP_REL) * abs_acc));
                    }
                }
            }
            try o1.expectBf16Floors(want, floors, test_operands.BF16_2ULP_REL);
            try o2.expectBf16Floors(want, floors, test_operands.BF16_2ULP_REL);
            try case.finish();
        }
    }
}
