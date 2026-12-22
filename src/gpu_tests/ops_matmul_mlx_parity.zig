//! #667 quickgroup-ops MLX-order BF16 matmul/GEMV/dot_product tests
//! covering all 15 remaining uncovered kernels in `qs_ops_matmul_mlx.qk.hpp`.
//! Built directly on `qs_test_operands` with contract-derived layouts, sentinel pads,
//! deterministic prime-period non-dyadic SplitMix64 inputs, and 0-ULP bit-exact
//! Stock MLX 0.33.0 SHA-256 + head/tail verification.

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_operands");

fn sm64(x_in: u64) u64 {
    var x = x_in +% 0x9E3779B97F4A7C15;
    x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
    x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

fn fillNonDyadicBf16(allocator: std.mem.Allocator, seed: u64, n: usize) ![]u16 {
    var lut: [257]u16 = undefined;
    for (0..257) |i| {
        const bits24: u32 = @intCast(sm64(seed +% @as(u64, @intCast(i))) >> 40);
        const t: f32 = @as(f32, @floatFromInt(bits24)) * @as(f32, 0x1p-23) - 1.0;
        lut[i] = qs.f32ToBf16(t / @as(f32, 1.3));
    }
    const out = try allocator.alloc(u16, n);
    var pos: usize = 0;
    while (pos < n) {
        const take = @min(257, n - pos);
        @memcpy(out[pos .. pos + take], lut[0..take]);
        pos += take;
    }
    return out;
}

fn expectExactBf16Sha256(
    op: *test_operands.Operand,
    want_sha_hex: *const [64]u8,
    want_head: []const u16,
    want_tail: []const u16,
) !void {
    const got = try op.logical(u16);
    try std.testing.expect(got.len >= want_head.len and got.len >= want_tail.len);
    try std.testing.expectEqualSlices(u16, want_head, got[0..want_head.len]);
    try std.testing.expectEqualSlices(u16, want_tail, got[got.len - want_tail.len ..]);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(got), &digest, .{});
    const got_hex = std.fmt.bytesToHex(digest, .lower);
    try std.testing.expectEqualStrings(want_sha_hex, &got_hex);
    // Verify sentinel guard pads and mark operand checked for `case.finish()`.
    try op.expectEqual(u16, got);
}

const sha_dot_product = "2ffe6fae5ad1c9220a48a953631d889e338109d478abb981863a26b748a223c0";
const head_dot_product = [_]u16{0xc167};
const tail_dot_product = [_]u16{0xc167};
const sha_wide_nv2_kl32 = "5e213e1e006d7c3785ab451b431f337c492205e0b46ad2e00f14a451be0592ea";
const head_wide_nv2_kl32 = [_]u16{ 0x4005, 0xbece, 0xbf62, 0x3fd8, 0x3fce, 0xbf43, 0x3f8a, 0x3f38 };
const tail_wide_nv2_kl32 = [_]u16{ 0x401a, 0xc03d, 0x4026, 0x3fc7, 0xc007, 0x3fc5, 0xbf48, 0xbf9f };
const sha_wide_nv3_kl16 = "75a6d41159c4581347c75b966549de5b05110483de27a71c0289146e422050d4";
const head_wide_nv3_kl16 = [_]u16{ 0x4009, 0xbe49, 0xbf30, 0x3fdb, 0x3fcf, 0xbf19, 0x3f9d, 0x3f51 };
const tail_wide_nv3_kl16 = [_]u16{ 0x3c4b, 0xbf9e, 0xbf45, 0x3e87, 0x3d80, 0xbf4f, 0xbef7, 0x3f6b };
const sha_wide_nv5_kl16 = "dbfd517179afef14d860032f75f441dd60770d796ef9140c5fb448a78b5ad6f0";
const head_wide_nv5_kl16 = [_]u16{ 0x4025, 0xbf2c, 0xbf54, 0x3fea, 0x3fc4, 0xbf91, 0x3f97, 0x3f85 };
const tail_wide_nv5_kl16 = [_]u16{ 0x3f2c, 0x3f33, 0xbecc, 0x3f5b, 0xbdb8, 0xc036, 0xbf74, 0x4002 };
const sha_gemv_bm1_bn1_tm1 = "b1246da17a9cc34b766eba617b4e43da22a90768102fbb7ffb2717ebcbb4db92";
const head_gemv_bm1_bn1_tm1 = [_]u16{ 0xbfbc, 0xbf76, 0xbd5d };
const tail_gemv_bm1_bn1_tm1 = [_]u16{ 0xbfbc, 0xbf76, 0xbd5d };
const sha_gemv_bm1_bn1_tm4 = "4c17ab330baf2675c59123547074596b0349bd7a0063e14045ca82c5d6d21b42";
const head_gemv_bm1_bn1_tm4 = [_]u16{ 0xbf99, 0xbfd1, 0x3e06, 0xbfe6, 0x4003, 0x3f44, 0xbe78, 0xbf84 };
const tail_gemv_bm1_bn1_tm4 = [_]u16{ 0x4003, 0x3f44, 0xbe78, 0xbf84, 0xbfb8, 0x3d8f, 0xbdff, 0xbf95 };
const sha_gemv_bm1_bn8_tm1 = "d25b5f31647004246ea917c3c04a44ef3b08604b3edd02bf938fe211e8e0847d";
const head_gemv_bm1_bn8_tm1 = [_]u16{ 0xc038, 0xbf24, 0x4020 };
const tail_gemv_bm1_bn8_tm1 = [_]u16{ 0xc038, 0xbf24, 0x4020 };
const sha_gemv_bm1_bn8_tm4 = "a66c2163fb3d0e3488e5206affd973ed9f4a4e30f0d43ef72a18d17572a7f8e5";
const head_gemv_bm1_bn8_tm4 = [_]u16{ 0xc06b, 0xc06f, 0xbf40, 0xbf88, 0xc027, 0x4032, 0xbe42, 0xbe2a };
const tail_gemv_bm1_bn8_tm4 = [_]u16{ 0xc06b, 0xc06f, 0xbf40, 0xbf88, 0xc027, 0x4032, 0xbe42, 0xbe2a };
const sha_gemv_bm8_bn1_tm4 = "24870ed8b380365b599ffe3c9a5a1abd66e5ea54f2bb9bf876be25d24c4a8727";
const head_gemv_bm8_bn1_tm4 = [_]u16{ 0xbfd0, 0x3ef1, 0x404d, 0x4014, 0xbd83, 0xbf4e, 0xbfe1, 0xbf33 };
const tail_gemv_bm8_bn1_tm4 = [_]u16{ 0xc09c, 0x3eda, 0xbf9e, 0xbf1f, 0x3f87, 0x3ef6, 0x4011, 0xc036 };
const sha_gemvt_bm1_bn2_tn1 = "e340905d1a4892eb17b18ec508cc46e371a564a031c66ff6ee02206a4c1cc8a5";
const head_gemvt_bm1_bn2_tn1 = [_]u16{ 0xc037, 0x3f4b, 0x3f82 };
const tail_gemvt_bm1_bn2_tn1 = [_]u16{ 0xc037, 0x3f4b, 0x3f82 };
const sha_gemvt_bm1_bn4_tn4 = "1563d8009607a8265277d456211bb14d1cb5acee707c48324d6be70d57fcde7e";
const head_gemvt_bm1_bn4_tn4 = [_]u16{ 0xbf9f, 0x3f73, 0xbc42, 0x404c, 0xbf6c, 0xc042, 0x3ee1, 0xbf0c };
const tail_gemvt_bm1_bn4_tn4 = [_]u16{ 0x3fa9, 0x3fd8, 0xbf9f, 0x3f73, 0xbc42, 0x404c, 0xbf6c, 0xc042 };
const sha_gemvt_bm4_bn2_tn4 = "65a9a03d3dfb703ad6eab641f9413bb93ee23a42ea9ec940cb37bb565fbd0667";
const head_gemvt_bm4_bn2_tn4 = [_]u16{ 0xc116, 0x407d, 0xc020, 0xbf95, 0x3e08, 0xc07b, 0xc103, 0x3f1e };
const tail_gemvt_bm4_bn2_tn4 = [_]u16{ 0xc00d, 0x4015, 0x4000, 0xbea5, 0xc024, 0xbff3, 0xbf1d, 0x40ae };
const sha_gemvt_bm1_bn8_tn4 = "9c6cefa81c1df6badcdb96066afbb8281016516242fad07813067a53a4b2979b";
const head_gemvt_bm1_bn8_tn4 = [_]u16{ 0xc1d9, 0x432a, 0xc2ab, 0x40a1, 0xc32b, 0xc13b, 0x41ee, 0xc28b };
const tail_gemvt_bm1_bn8_tn4 = [_]u16{ 0x42ed, 0x4308, 0xc0f1, 0xc2b1, 0xc2ad, 0xc25e, 0x42e7, 0x429c };
const sha_gemvt_bm1_bn16_sm8 = "cc1fc2e0e32f6406b2f1a70790a424585c28253f11ee8713a23e3bd56c076661";
const head_gemvt_bm1_bn16_sm8 = [_]u16{ 0x3edb, 0xbd8e, 0xbf1f, 0x3fb4, 0xbf0f, 0x3fc6, 0x3d18, 0x4022 };
const tail_gemvt_bm1_bn16_sm8 = [_]u16{ 0x3eb0, 0xbe8c, 0x3fff, 0x3da3, 0x3f75, 0x3f3e, 0x3ff0, 0x3e86 };
const sha_gemvt_bm1_bn16_sm4 = "22748c5166699d759ddf0040a94974a64493dc3d14ac67a57850b35969c259f6";
const head_gemvt_bm1_bn16_sm4 = [_]u16{ 0xc2cb, 0x424b, 0x4296, 0xc2d0, 0x42b7, 0x4357, 0x419d, 0x4342 };
const tail_gemvt_bm1_bn16_sm4 = [_]u16{ 0x429d, 0x41e1, 0x429e, 0xc27d, 0x4067, 0x4303, 0xc0b8, 0x4269 };

test "gpu: #667 qs_ops_matmul_mlx15 dot_product (K=1031) bit-exact vs Stock MLX 0.33.0" {
    defer qs.types.setMathOrder(null);
    qs.types.setMathOrder(.mlx);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0667_1101 });
    defer case.deinit();

    const d = try case.dimsAllow(.{ .M = 1, .N = 1, .K = 1031 }, .{ .one = &.{ .M, .N }, .equal = &.{.{ .M, .N }} });
    const a_h = try fillNonDyadicBf16(std.testing.allocator, 0xD07001, @intCast(d.K));
    defer std.testing.allocator.free(a_h);
    const b_h = try fillNonDyadicBf16(std.testing.allocator, 0xD07002, @intCast(d.K));
    defer std.testing.allocator.free(b_h);

    const a = try case.input("a", .bfloat16, &.{ d.M, d.K }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.bf16_dot_product_mlx_contract, .a, .metal),
        .set = .{ .literal_u16 = a_h },
    });
    const b = try case.input("b", .bfloat16, &.{ d.K, d.N }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.bf16_dot_product_mlx_contract, .b, .metal),
        .set = .{ .literal_u16 = b_h },
    });
    const out = try case.output("out", .bfloat16, &.{ d.M, d.N }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.bf16_dot_product_mlx_contract, .out, .metal),
    });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.bf16DotProductMlx(ctx.dev, &ctx.pipelines, &enc, a.tensor, b.tensor, out.tensor, @intCast(d.K));
    enc.end();
    _ = try cb.commitAndWait();

    try expectExactBf16Sha256(out, sha_dot_product, &head_dot_product, &tail_dot_product);
    try case.finish();
}

test "gpu: #667 qs_ops_matmul_mlx15 gemv_wide (nv2_kl32, nv3_kl16, nv5_kl16) bit-exact vs Stock MLX 0.33.0" {
    defer qs.types.setMathOrder(null);
    qs.types.setMathOrder(.mlx);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const cases = [_]struct {
        M: i32,
        N: i32,
        K: i32,
        sa: u64,
        sb: u64,
        sha: *const [64]u8,
        head: []const u16,
        tail: []const u16,
    }{
        .{ .M = 2, .N = 12, .K = 68, .sa = 0xA101, .sb = 0xB101, .sha = sha_wide_nv2_kl32, .head = &head_wide_nv2_kl32, .tail = &tail_wide_nv2_kl32 },
        .{ .M = 6, .N = 72, .K = 68, .sa = 0xA102, .sb = 0xB102, .sha = sha_wide_nv3_kl16, .head = &head_wide_nv3_kl16, .tail = &tail_wide_nv3_kl16 },
        .{ .M = 10, .N = 72, .K = 68, .sa = 0xA103, .sb = 0xB103, .sha = sha_wide_nv5_kl16, .head = &head_wide_nv5_kl16, .tail = &tail_wide_nv5_kl16 },
    };

    for (cases, 0..) |tc, ci| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0667_1200 + ci });
        defer case.deinit();

        const d = try case.dims(.{ .M = tc.M, .N = tc.N, .K = tc.K });
        const a_h = try fillNonDyadicBf16(std.testing.allocator, tc.sa, @intCast(d.M * d.K));
        defer std.testing.allocator.free(a_h);
        const b_h = try fillNonDyadicBf16(std.testing.allocator, tc.sb, @intCast(d.N * d.K));
        defer std.testing.allocator.free(b_h);

        const a = try case.input("a", .bfloat16, &.{ d.M, d.K }, .{
            .layout = .default_inner_unit,
            .set = .{ .literal_u16 = a_h },
            .stride_align = 4,
        });
        const b = try case.input("b", .bfloat16, &.{ d.N, d.K }, .{
            .layout = .default_inner_unit,
            .set = .{ .literal_u16 = b_h },
            .stride_align = 4,
        });
        const out = try case.output("out", .bfloat16, &.{ d.M, d.N }, .{
            .layout = test_operands.LayoutSpec.packed_no_contract,
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemvWideBatchedMlx(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            a.tensor,
            b.tensor,
            out.tensor,
            1,
            @intCast(d.M),
            @intCast(d.N),
            @intCast(d.K),
            @intCast(a.tensor.strides[0]),
            @intCast(b.tensor.strides[0]),
            0,
            0,
            0,
        );
        enc.end();
        _ = try cb.commitAndWait();

        try expectExactBf16Sha256(out, tc.sha, tc.head, tc.tail);
        try case.finish();
    }
}

test "gpu: #667 qs_ops_matmul_mlx15 gemv no-trans (5 uncovered variants) bit-exact vs Stock MLX 0.33.0" {
    defer qs.types.setMathOrder(null);
    qs.types.setMathOrder(.mlx);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const cases = [_]struct {
        N: i32,
        K: i32,
        sa: u64,
        sb: u64,
        sha: *const [64]u8,
        head: []const u16,
        tail: []const u16,
    }{
        .{ .N = 3, .K = 48, .sa = 0xA201, .sb = 0xB201, .sha = sha_gemv_bm1_bn1_tm1, .head = &head_gemv_bm1_bn1_tm1, .tail = &tail_gemv_bm1_bn1_tm1 },
        .{ .N = 12, .K = 48, .sa = 0xA202, .sb = 0xB202, .sha = sha_gemv_bm1_bn1_tm4, .head = &head_gemv_bm1_bn1_tm4, .tail = &tail_gemv_bm1_bn1_tm4 },
        .{ .N = 3, .K = 96, .sa = 0xA203, .sb = 0xB203, .sha = sha_gemv_bm1_bn8_tm1, .head = &head_gemv_bm1_bn8_tm1, .tail = &tail_gemv_bm1_bn8_tm1 },
        .{ .N = 8, .K = 128, .sa = 0xA204, .sb = 0xB204, .sha = sha_gemv_bm1_bn8_tm4, .head = &head_gemv_bm1_bn8_tm4, .tail = &tail_gemv_bm1_bn8_tm4 },
        .{ .N = 4096, .K = 68, .sa = 0xA205, .sb = 0xB205, .sha = sha_gemv_bm8_bn1_tm4, .head = &head_gemv_bm8_bn1_tm4, .tail = &tail_gemv_bm8_bn1_tm4 },
    };

    for (cases, 0..) |tc, ci| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0667_1300 + ci });
        defer case.deinit();

        const d = try case.dims(.{ .N = tc.N, .K = tc.K });
        const vec_h = try fillNonDyadicBf16(std.testing.allocator, tc.sa, @intCast(d.K));
        defer std.testing.allocator.free(vec_h);
        const mat_h = try fillNonDyadicBf16(std.testing.allocator, tc.sb, @intCast(@as(usize, @intCast(d.N)) * @as(usize, @intCast(d.K))));
        defer std.testing.allocator.free(mat_h);

        const mat = try case.input("mat", .bfloat16, &.{ d.N, d.K }, .{
            .layout = .default_inner_unit,
            .set = .{ .literal_u16 = mat_h },
        });
        const vec = try case.input("vec", .bfloat16, &.{d.K}, .{
            .layout = .default_inner_unit,
            .set = .{ .literal_u16 = vec_h },
        });
        const out = try case.output("out", .bfloat16, &.{d.N}, .{
            .layout = .default_inner_unit,
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemvMlx(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            mat.tensor,
            vec.tensor,
            out.tensor,
            1,
            @intCast(d.K),
            @intCast(d.N),
            @intCast(mat.tensor.strides[0]),
            0,
            0,
            0,
            false,
        );
        enc.end();
        _ = try cb.commitAndWait();

        try expectExactBf16Sha256(out, tc.sha, tc.head, tc.tail);
        try case.finish();
    }
}

test "gpu: #667 qs_ops_matmul_mlx15 gemv_t trans (6 uncovered variants) bit-exact vs Stock MLX 0.33.0" {
    defer qs.types.setMathOrder(null);
    qs.types.setMathOrder(.mlx);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const cases = [_]struct {
        N: i32,
        K: i32,
        sa: u64,
        sb: u64,
        sha: *const [64]u8,
        head: []const u16,
        tail: []const u16,
    }{
        .{ .N = 3, .K = 68, .sa = 0xA301, .sb = 0xB301, .sha = sha_gemvt_bm1_bn2_tn1, .head = &head_gemvt_bm1_bn2_tn1, .tail = &tail_gemvt_bm1_bn2_tn1 },
        .{ .N = 520, .K = 68, .sa = 0xA302, .sb = 0xB302, .sha = sha_gemvt_bm1_bn4_tn4, .head = &head_gemvt_bm1_bn4_tn4, .tail = &tail_gemvt_bm1_bn4_tn4 },
        .{ .N = 64, .K = 260, .sa = 0xA303, .sb = 0xB303, .sha = sha_gemvt_bm4_bn2_tn4, .head = &head_gemvt_bm4_bn2_tn4, .tail = &tail_gemvt_bm4_bn2_tn4 },
        .{ .N = 2048, .K = 8192, .sa = 0xA304, .sb = 0xB304, .sha = sha_gemvt_bm1_bn8_tn4, .head = &head_gemvt_bm1_bn8_tn4, .tail = &tail_gemvt_bm1_bn8_tn4 },
        .{ .N = 2048, .K = 68, .sa = 0xA305, .sb = 0xB305, .sha = sha_gemvt_bm1_bn16_sm8, .head = &head_gemvt_bm1_bn16_sm8, .tail = &tail_gemvt_bm1_bn16_sm8 },
        .{ .N = 4096, .K = 8192, .sa = 0xA306, .sb = 0xB306, .sha = sha_gemvt_bm1_bn16_sm4, .head = &head_gemvt_bm1_bn16_sm4, .tail = &tail_gemvt_bm1_bn16_sm4 },
    };

    for (cases, 0..) |tc, ci| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0667_1400 + ci });
        defer case.deinit();

        const d = try case.dims(.{ .N = tc.N, .K = tc.K });
        const vec_h = try fillNonDyadicBf16(std.testing.allocator, tc.sa, @intCast(d.K));
        defer std.testing.allocator.free(vec_h);
        const mat_h = try fillNonDyadicBf16(std.testing.allocator, tc.sb, @intCast(@as(usize, @intCast(d.K)) * @as(usize, @intCast(d.N))));
        defer std.testing.allocator.free(mat_h);

        const mat = try case.input("mat", .bfloat16, &.{ d.K, d.N }, .{
            .layout = .default_inner_unit,
            .set = .{ .literal_u16 = mat_h },
        });
        const vec = try case.input("vec", .bfloat16, &.{d.K}, .{
            .layout = .default_inner_unit,
            .set = .{ .literal_u16 = vec_h },
        });
        const out = try case.output("out", .bfloat16, &.{d.N}, .{
            .layout = .default_inner_unit,
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemvMlx(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            mat.tensor,
            vec.tensor,
            out.tensor,
            1,
            @intCast(d.K),
            @intCast(d.N),
            @intCast(mat.tensor.strides[0]),
            0,
            0,
            0,
            true,
        );
        enc.end();
        _ = try cb.commitAndWait();

        try expectExactBf16Sha256(out, tc.sha, tc.head, tc.tail);
        try case.finish();
    }
}
