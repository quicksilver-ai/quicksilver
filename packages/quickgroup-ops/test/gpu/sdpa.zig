//! Scaled dot-product attention parity and determinism (denseSdpaBf16, ops.sdpa fast_lossless, the MLX-order decode owner).
//! gpu_tests.zig imports this file.

const std = @import("std");
const qs = @import("quicksilver");
const ops_host = @import("quickgroup_ops_host");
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
        .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.dense_sdpa_bf16_contract, .q, .metal),
    });
    const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.dense_sdpa_bf16_contract, .k, .metal),
    });
    const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.dense_sdpa_bf16_contract, .v, .metal),
    });
    const o = try case.output("o", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.dense_sdpa_bf16_contract, .out, .metal),
    });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try ops_host.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o.tensor, scale, true, causal_off);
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
        .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.dense_sdpa_bf16_contract, .q, .metal),
    });
    const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.dense_sdpa_bf16_contract, .k, .metal),
    });
    const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.dense_sdpa_bf16_contract, .v, .metal),
    });
    const o1 = try case.output("o1", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.dense_sdpa_bf16_contract, .out, .metal),
    });
    const o2 = try case.output("o2", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.dense_sdpa_bf16_contract, .out, .metal),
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
        try ops_host.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, dst.tensor, scale, true, causal_off);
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
            .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.dense_sdpa_bf16_contract, .q, .metal),
        });
        const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.dense_sdpa_bf16_contract, .k, .metal),
        });
        const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.dense_sdpa_bf16_contract, .v, .metal),
        });
        const o_fast = try case.output("o_fast", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.dense_sdpa_bf16_contract, .out, .metal),
        });
        const o_mlx = try case.output("o_mlx", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.dense_sdpa_bf16_contract, .out, .metal),
        });

        for ([_]struct { causal: bool, off: u32 }{
            .{ .causal = false, .off = 0 },
            .{ .causal = true, .off = causal_off },
        }) |cs| {
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try ops_host.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_fast.tensor, scale, cs.causal, cs.off, .fast_lossless);
                enc.end();
                _ = try cb.commitAndWait();
            }
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try ops_host.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_mlx.tensor, scale, cs.causal, cs.off, .mlx);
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
                .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.flash_sdpa_prefill_bf16_contract, .q, .metal_nax),
            });
            const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.flash_sdpa_prefill_bf16_contract, .k, .metal_nax),
            });
            const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.flash_sdpa_prefill_bf16_contract, .v, .metal_nax),
            });
            const o_native = try case.output("o_native", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_nax),
            });
            const o_ref = try case.output("o_ref", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_nax),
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
                    try ops_host.ops.flashSdpaPrefillBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_native.tensor, scale, true, off, ord);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try ops_host.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_ref.tensor, scale, true, ord);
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
                try ops_host.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_native.tensor, scale, true, off, .fast_lossless);
                enc.end();
                _ = try cb.commitAndWait();
            }
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try ops_host.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_ref.tensor, scale, true, .fast_lossless);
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
                .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.flash_sdpa_prefill_bf16_contract, .q, .metal_nax),
            });
            const k_full = try case.input("k_full", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.flash_sdpa_prefill_bf16_contract, .k, .metal_nax),
            });
            const v_full = try case.input("v_full", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.flash_sdpa_prefill_bf16_contract, .v, .metal_nax),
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
                .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.flash_sdpa_prefill_bf16_contract, .k, .metal_nax),
                .set = .{ .literal_u16 = k72_host },
            });
            const v_72 = try case.input("v_72", .bfloat16, &.{ d.B, d.HKV, sk_slice, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.flash_sdpa_prefill_bf16_contract, .v, .metal_nax),
                .set = .{ .literal_u16 = v72_host },
            });

            const o_off40 = try case.output("o_off40", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_nax),
            });
            const o_ref72 = try case.output("o_ref72", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_nax),
            });
            const o_off104 = try case.output("o_off104", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_nax),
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
                    try ops_host.ops.flashSdpaPrefillBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k_full.tensor, v_full.tensor, o_off40.tensor, scale, true, off, ord);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try ops_host.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, q.tensor, k_72.tensor, v_72.tensor, o_ref72.tensor, scale, true, ord);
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
                try ops_host.ops.flashSdpaPrefillBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k_full.tensor, v_full.tensor, o_off104.tensor, scale, true, right_off, .fast_lossless);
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
            .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.flash_sdpa_prefill_bf16_contract, .q, .metal_portable),
        });
        const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.flash_sdpa_prefill_bf16_contract, .k, .metal_portable),
        });
        const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.flash_sdpa_prefill_bf16_contract, .v, .metal_portable),
        });
        const o = try case.output("o", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(ops_host.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_portable),
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try ops_host.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o.tensor, scale, true, causal_off, .fast_lossless);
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

test "gpu: #504 mlx_sdpa_stock full_nax_pad96 (D=72 & D=80, H=16, L=576 & L=512, bf16 & f16, contiguous + transposed O) parity" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!(try checkOptionalNaxSection(ctx.dev.info, "#504 mlx_sdpa_stock full_nax_pad96"))) return;

    const stock = ops_host.mlx_sdpa_stock;

    // 1. Qwen4 ViT exact geometry: B=1, H=HKV=16, L=576 (24x24), D=72, bf16, non-causal.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x504_7201 });
        defer case.deinit();

        const d = try case.dimsAllow(.{ .B = 1, .H = 16, .L = 576, .D = 72 }, .{ .one = &.{.B} });
        const B: u32 = @intCast(d.B);
        const H: u32 = @intCast(d.H);
        const L: u32 = @intCast(d.L);
        const D: u32 = @intCast(d.D);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

        const picked = stock.plan(ctx.dev.info, .{
            .B = B,
            .H = H,
            .kvH = H,
            .qL = L,
            .kL = L,
            .D = D,
            .V_D = D,
            .dtype = .bfloat16,
        }, .{ .is_causal = false });
        try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_nax_pad96, std.meta.activeTag(picked));

        const q = try case.input("q", .bfloat16, &.{ B, H, L, D }, .{ .layout = .packed_no_contract });
        const k = try case.input("k", .bfloat16, &.{ B, H, L, D }, .{ .layout = .packed_no_contract });
        const v = try case.input("v", .bfloat16, &.{ B, H, L, D }, .{ .layout = .packed_no_contract });
        // Head-inner transposed copies `[1, L, H, D]` viewed as `[1, H, L, D]` with strides `{H*L*D, D, H*D, 1}`.
        const q_src = try q.logical(u16);
        const k_src = try k.logical(u16);
        const v_src = try v.logical(u16);
        const qt_buf = try std.testing.allocator.alloc(u16, H * L * D);
        defer std.testing.allocator.free(qt_buf);
        const kt_buf = try std.testing.allocator.alloc(u16, H * L * D);
        defer std.testing.allocator.free(kt_buf);
        const vt_buf = try std.testing.allocator.alloc(u16, H * L * D);
        defer std.testing.allocator.free(vt_buf);
        for (0..H) |hi| {
            for (0..L) |li| {
                const c_off = (hi * L + li) * D;
                const t_off = (li * H + hi) * D;
                @memcpy(qt_buf[t_off .. t_off + D], q_src[c_off .. c_off + D]);
                @memcpy(kt_buf[t_off .. t_off + D], k_src[c_off .. c_off + D]);
                @memcpy(vt_buf[t_off .. t_off + D], v_src[c_off .. c_off + D]);
            }
        }
        const q_tr = try case.input("q_tr", .bfloat16, &.{ B, L, H, D }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = qt_buf } });
        const k_tr = try case.input("k_tr", .bfloat16, &.{ B, L, H, D }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = kt_buf } });
        const v_tr = try case.input("v_tr", .bfloat16, &.{ B, L, H, D }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = vt_buf } });

        const o_pad96 = try case.output("o_pad96", .bfloat16, &.{ B, H, L, D }, .{ .layout = .packed_no_contract });
        const o_trans = try case.output("o_trans", .bfloat16, &.{ B, L, H, D }, .{ .layout = .packed_no_contract });
        const o_tr_qkv = try case.output("o_tr_qkv", .bfloat16, &.{ B, H, L, D }, .{ .layout = .packed_no_contract });
        const o_steel = try case.output("o_steel", .bfloat16, &.{ B, H, L, D }, .{ .layout = .packed_no_contract });

        const specs = try stock.scratchForPad96(.bfloat16, B, H, H, L, L);
        const qp = try case.scratch("qp", specs[0].dtype, specs[0].shape(), .{ .layout = .packed_no_contract });
        const kp = try case.scratch("kp", specs[1].dtype, specs[1].shape(), .{ .layout = .packed_no_contract });
        const vp = try case.scratch("vp", specs[2].dtype, specs[2].shape(), .{ .layout = .packed_no_contract });
        const op_s = try case.scratch("op", specs[3].dtype, specs[3].shape(), .{ .layout = .packed_no_contract });
        const sc = [4]?qs.Tensor{ qp.tensor, kp.tensor, vp.tensor, op_s.tensor };

        var q_tr_view = q_tr.tensor;
        var k_tr_view = k_tr.tensor;
        var v_tr_view = v_tr.tensor;
        var o_trans_view = o_trans.tensor;
        for ([_]*qs.Tensor{ &q_tr_view, &k_tr_view, &v_tr_view, &o_trans_view }) |t| {
            t.shape[0] = B;
            t.shape[1] = H;
            t.shape[2] = L;
            t.shape[3] = D;
            t.strides[0] = @as(i64, H) * L * D;
            t.strides[1] = D;
            t.strides[2] = @as(i64, H) * D;
            t.strides[3] = 1;
        }

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try stock.dispatchFused(ctx.dev, &ctx.pipelines, &enc, picked, q.tensor, k.tensor, v.tensor, o_pad96.tensor, scale, .{
            .pad96_scratch = sc,
        });
        enc.memoryBarrierBuffers();
        try stock.dispatchFused(ctx.dev, &ctx.pipelines, &enc, picked, q.tensor, k.tensor, v.tensor, o_trans_view, scale, .{
            .pad96_scratch = sc,
        });
        enc.memoryBarrierBuffers();
        try stock.dispatchFused(ctx.dev, &ctx.pipelines, &enc, picked, q_tr_view, k_tr_view, v_tr_view, o_tr_qkv.tensor, scale, .{
            .pad96_scratch = sc,
        });
        enc.memoryBarrierBuffers();
        const fs = stock.planFullSteel(ctx.dev.info, .bfloat16, D, D) orelse return error.TestUnexpectedResult;
        try stock.dispatchFused(ctx.dev, &ctx.pipelines, &enc, .{ .full_steel = fs }, q.tensor, k.tensor, v.tensor, o_steel.tensor, scale, .{});
        enc.end();
        _ = try cb.commitAndWait();

        const ref = try computeSdpaRefBf16(
            std.testing.allocator,
            try q.logical(u16),
            try k.logical(u16),
            try v.logical(u16),
            B,
            H,
            H,
            L,
            L,
            D,
            scale,
            false,
            0,
            false,
        );
        defer ref.deinit(std.testing.allocator);

        try o_pad96.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_2ULP_REL);
        try o_steel.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_2ULP_REL);

        // Transposed O and transposed Q/K/V must match contiguous O bit-for-bit.
        const got_c = try o_pad96.logical(u16);
        try o_tr_qkv.expectEqual(u16, got_c);
        const want_t = try std.testing.allocator.alloc(u16, H * L * D);
        defer std.testing.allocator.free(want_t);
        for (0..H) |hi| {
            for (0..L) |li| {
                const c_off = (hi * L + li) * D;
                const t_off = (li * H + hi) * D;
                @memcpy(want_t[t_off .. t_off + D], got_c[c_off .. c_off + D]);
            }
        }
        try o_trans.expectEqual(u16, want_t);
        try case.finish();
    }

    // 2. D=80, f16, GQA H=8/HKV=4, L=512: verify `.full_nax_pad96` and `.full_steel` against f64 reference and each other.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x504_8002 });
        defer case.deinit();

        const d = try case.dimsAllow(.{ .B = 1, .H = 8, .HKV = 4, .L = 512, .D = 80 }, .{ .one = &.{.B} });
        const B: u32 = @intCast(d.B);
        const H: u32 = @intCast(d.H);
        const HKV: u32 = @intCast(d.HKV);
        const L: u32 = @intCast(d.L);
        const D: u32 = @intCast(d.D);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

        const picked = stock.plan(ctx.dev.info, .{
            .B = B,
            .H = H,
            .kvH = HKV,
            .qL = L,
            .kL = L,
            .D = D,
            .V_D = D,
            .dtype = .float16,
        }, .{ .is_causal = false });
        try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_nax_pad96, std.meta.activeTag(picked));

        const q = try case.input("q80", .float16, &.{ B, H, L, D }, .{ .layout = .packed_no_contract });
        const k = try case.input("k80", .float16, &.{ B, HKV, L, D }, .{ .layout = .packed_no_contract });
        const v = try case.input("v80", .float16, &.{ B, HKV, L, D }, .{ .layout = .packed_no_contract });
        const o_pad96 = try case.output("o80_pad96", .float16, &.{ B, H, L, D }, .{ .layout = .packed_no_contract });
        const o_steel = try case.output("o80_steel", .float16, &.{ B, H, L, D }, .{ .layout = .packed_no_contract });

        const specs = try stock.scratchForPad96(.float16, B, H, HKV, L, L);
        const qp = try case.scratch("qp80", specs[0].dtype, specs[0].shape(), .{ .layout = .packed_no_contract });
        const kp = try case.scratch("kp80", specs[1].dtype, specs[1].shape(), .{ .layout = .packed_no_contract });
        const vp = try case.scratch("vp80", specs[2].dtype, specs[2].shape(), .{ .layout = .packed_no_contract });
        const op_s = try case.scratch("op80", specs[3].dtype, specs[3].shape(), .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try stock.dispatchFused(ctx.dev, &ctx.pipelines, &enc, picked, q.tensor, k.tensor, v.tensor, o_pad96.tensor, scale, .{
            .pad96_scratch = .{ qp.tensor, kp.tensor, vp.tensor, op_s.tensor },
        });
        enc.memoryBarrierBuffers();
        const fs = stock.planFullSteel(ctx.dev.info, .float16, D, D) orelse return error.TestUnexpectedResult;
        try stock.dispatchFused(ctx.dev, &ctx.pipelines, &enc, .{ .full_steel = fs }, q.tensor, k.tensor, v.tensor, o_steel.tensor, scale, .{});
        enc.end();
        _ = try cb.commitAndWait();

        const q_s = try q.logical(u16);
        const k_s = try k.logical(u16);
        const v_s = try v.logical(u16);
        const total: usize = @as(usize, H) * L * D;
        const want_f16 = try std.testing.allocator.alloc(u16, total);
        defer std.testing.allocator.free(want_f16);
        const floors = try std.testing.allocator.alloc(f32, total);
        defer std.testing.allocator.free(floors);
        const scores = try std.testing.allocator.alloc(f64, L);
        defer std.testing.allocator.free(scores);
        const gqa = H / HKV;
        const scale_f64: f64 = scale;
        for (0..H) |hi| {
            const hkv = hi / gqa;
            for (0..L) |sq| {
                var m_max: f64 = -std.math.inf(f64);
                var dot_sum_max: f64 = 0.0;
                const q_base = (hi * L + sq) * D;
                for (0..L) |sk| {
                    var dot: f64 = 0.0;
                    var dot_abs: f64 = 0.0;
                    const k_base = (hkv * L + sk) * D;
                    for (0..D) |di| {
                        const qv: f64 = @as(f16, @bitCast(q_s[q_base + di]));
                        const kv: f64 = @as(f16, @bitCast(k_s[k_base + di]));
                        dot += qv * kv;
                        dot_abs += @abs(qv * kv);
                    }
                    if (dot_abs > dot_sum_max) dot_sum_max = dot_abs;
                    scores[sk] = dot * scale_f64;
                    if (scores[sk] > m_max) m_max = scores[sk];
                }
                var l_sum: f64 = 0.0;
                for (0..L) |sk| {
                    scores[sk] = @exp(scores[sk] - m_max);
                    l_sum += scores[sk];
                }
                for (0..D) |di| {
                    var acc: f64 = 0.0;
                    var sum_abs_v: f64 = 0.0;
                    var max_abs_v: f64 = 0.0;
                    for (0..L) |sk| {
                        const vv: f64 = @as(f16, @bitCast(v_s[(hkv * L + sk) * D + di]));
                        acc += (scores[sk] / l_sum) * vv;
                        const av = @abs(vv);
                        sum_abs_v += av;
                        if (av > max_abs_v) max_abs_v = av;
                    }
                    want_f16[q_base + di] = @bitCast(@as(f16, @floatCast(acc)));
                    const base_floor = test_operands.attentionWeightsFloor(L, D, scale, dot_sum_max, sum_abs_v, 0.0, max_abs_v, false);
                    floors[q_base + di] = base_floor + @as(f32, @floatCast((1.0 / 1024.0) * max_abs_v));
                }
            }
        }
        try o_pad96.expectF16Floors(want_f16, floors, test_operands.F16_2ULP_REL);
        try o_steel.expectF16Floors(want_f16, floors, test_operands.F16_2ULP_REL);

        const got = try o_pad96.logical(u16);
        const want = try o_steel.logical(u16);
        for (got, want) |g, w| {
            const gf: f32 = @floatCast(@as(f16, @bitCast(g)));
            const wf: f32 = @floatCast(@as(f16, @bitCast(w)));
            try std.testing.expect(@abs(gf - wf) <= 1e-2);
        }
        try case.finish();
    }
}
