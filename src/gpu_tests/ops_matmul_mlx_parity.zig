//! #667 quickgroup-ops MLX-order BF16 matmul/GEMV/dot_product tests
//! covering all 15 uncovered GPU-test kernels in `qs_ops_matmul_mlx.qk.hpp`.
//! Built directly on `qs_test_operands` with contract-derived layouts, sentinel pads,
//! deterministic wide-dynamic-range cancellation inputs (+/-2^13 spikes -> +/-2^26
//! products mixed with non-dyadic ~[-2.65, +2.65] terms so f32 reduction order
//! directly affects bf16 output), and 0-ULP bit-exact Stock MLX 0.33.0 SHA-256 +
//! head/tail verification.

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_operands");

const spike_pos_bf16: u16 = 0x4600; // +8192.0 (+2^13)
const spike_neg_bf16: u16 = 0xc600; // -8192.0 (-2^13)

fn sm64(x_in: u64) u64 {
    var x = x_in +% 0x9E3779B97F4A7C15;
    x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
    x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

fn fillBaseBf16(allocator: std.mem.Allocator, seed: u64, n: usize) ![]u16 {
    var lut: [257]u16 = undefined;
    for (0..257) |i| {
        const bits24: u32 = @intCast(sm64(seed +% @as(u64, @intCast(i))) >> 40);
        const t: f32 = @as(f32, @floatFromInt(bits24)) * @as(f32, 0x1p-23) - 1.0;
        lut[i] = qs.f32ToBf16((t * @as(f32, 3.0)) / @as(f32, 1.13));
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

fn fillCancelA(allocator: std.mem.Allocator, seed: u64, rows: usize, k_len: usize) ![]u16 {
    const out = try fillBaseBf16(allocator, seed, rows * k_len);
    for (0..rows) |r| {
        const base = r * k_len;
        out[base + 0] = spike_pos_bf16;
        out[base + 5] = spike_neg_bf16;
        if (k_len >= 140) {
            out[base + 8] = spike_pos_bf16;
            out[base + 72] = spike_neg_bf16;
        }
    }
    return out;
}

fn fillCancelMatNT(allocator: std.mem.Allocator, seed: u64, rows: usize, k_len: usize) ![]u16 {
    const out = try fillBaseBf16(allocator, seed, rows * k_len);
    for (0..rows) |r| {
        const base = r * k_len;
        const sv: u16 = if ((r & 1) == 0) spike_pos_bf16 else spike_neg_bf16;
        out[base + 0] = sv;
        out[base + 5] = sv;
        if (k_len >= 140) {
            out[base + 8] = sv;
            out[base + 72] = sv;
        }
    }
    return out;
}

fn fillCancelMatNN(allocator: std.mem.Allocator, seed: u64, k_len: usize, cols: usize) ![]u16 {
    const out = try fillBaseBf16(allocator, seed, k_len * cols);
    const spike_ks = [_]usize{ 0, 5, 8, 72 };
    const count: usize = if (k_len >= 140) 4 else 2;
    for (spike_ks[0..count]) |k| {
        const base = k * cols;
        for (0..cols) |c| {
            out[base + c] = if ((c & 1) == 0) spike_pos_bf16 else spike_neg_bf16;
        }
    }
    return out;
}

fn expectExactBf16Sha256(
    case: *test_operands.Case,
    op: *test_operands.Operand,
    want_sha_hex: *const [64]u8,
    want_head: []const u16,
    want_tail: []const u16,
) !void {
    const got = try op.logical(u16);
    // Verify sentinel guard pads and close the case before hash/slice checks
    // so failure paths do not report a spurious finish-token leak.
    try op.expectEqual(u16, got);
    try case.finish();
    try std.testing.expect(got.len >= want_head.len and got.len >= want_tail.len);
    try std.testing.expectEqualSlices(u16, want_head, got[0..want_head.len]);
    try std.testing.expectEqualSlices(u16, want_tail, got[got.len - want_tail.len ..]);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(got), &digest, .{});
    const got_hex = std.fmt.bytesToHex(digest, .lower);
    try std.testing.expectEqualStrings(want_sha_hex, &got_hex);
}

const sha_dot_product = "84ad88c7cb1a484bc0fc49f0dbe5161cfea114c7e53e774048855e4192f1f340";
const head_dot_product = [_]u16{0xc337};
const tail_dot_product = [_]u16{0xc337};
const sha_wide_nv2_kl32 = "a71de3bed2c0fac0df6f856c4f4209392f83fa2386631799f179a9a443b81b53";
const head_wide_nv2_kl32 = [_]u16{ 0x4230, 0xc100, 0x4100, 0xc080, 0x4180, 0xc210, 0xc100, 0xc1e0 };
const tail_wide_nv2_kl32 = [_]u16{ 0xc200, 0xc180, 0x0000, 0xc270, 0x4180, 0x41c0, 0xc180, 0x4210 };
const sha_wide_nv3_kl16 = "5a5de00bac144efb2be491a8592941ebadc97d36da33bb78c335b37fd1380a25";
const head_wide_nv3_kl16 = [_]u16{ 0x4260, 0xc100, 0x4080, 0xc140, 0x0000, 0xc230, 0x0000, 0xc200 };
const tail_wide_nv3_kl16 = [_]u16{ 0x4180, 0xc200, 0x4180, 0x4180, 0x0000, 0x41a0, 0xc100, 0x4180 };
const sha_wide_nv5_kl16 = "4a2a9c73215bf68f666a7ecb4fe3dced1e54f24a085607618ac8d4f90a5d7d72";
const head_wide_nv5_kl16 = [_]u16{ 0x4220, 0x0000, 0x4100, 0xc100, 0x4100, 0xc230, 0xc100, 0xc210 };
const tail_wide_nv5_kl16 = [_]u16{ 0x0000, 0xc100, 0x4140, 0xc270, 0x4100, 0xc100, 0x4100, 0x41a0 };
const sha_gemv_bm1_bn1_tm1 = "dbac9008972131e1775cffcf96a1bd22a10ecee65e47f813deea2c1be44c6bc0";
const head_gemv_bm1_bn1_tm1 = [_]u16{ 0xc180, 0xc1a0, 0x4080 };
const tail_gemv_bm1_bn1_tm1 = [_]u16{ 0xc180, 0xc1a0, 0x4080 };
const sha_gemv_bm1_bn1_tm4 = "58169495c90a939b8c8cba72f63cdf4ac0824237d98c6182b7579cb283f7582c";
const head_gemv_bm1_bn1_tm4 = [_]u16{ 0xc180, 0xc1c0, 0x4080, 0xc1a0, 0x41e0, 0x4140, 0x4100, 0xc100 };
const tail_gemv_bm1_bn1_tm4 = [_]u16{ 0x41e0, 0x4140, 0x4100, 0xc100, 0xc1e0, 0x0000, 0xc080, 0xc080 };
const sha_gemv_bm1_bn8_tm1 = "dcc3d1ef596c44025a075e8decd189e07f7e0a4014681fb17b9c6fd532de533d";
const head_gemv_bm1_bn8_tm1 = [_]u16{ 0xc3ab, 0xc206, 0xc355 };
const tail_gemv_bm1_bn8_tm1 = [_]u16{ 0xc3ab, 0xc206, 0xc355 };
const sha_gemv_bm1_bn8_tm4 = "ab08ef934ea80ebf6cd899e038cdd8c40571940e7155d03552c4936427a84845";
const head_gemv_bm1_bn8_tm4 = [_]u16{ 0xc3a6, 0xc1bc, 0xc35c, 0xc22f, 0xc30c, 0x43f4, 0x4231, 0x430b };
const tail_gemv_bm1_bn8_tm4 = [_]u16{ 0xc2ca, 0xc1be, 0xc2d7, 0xc1be, 0x435b, 0x4329, 0xc348, 0x42fa };
const sha_gemv_bm8_bn1_tm4 = "010e44d214794f5178efecb7aed169e2a921fcb81d621d7dbcda995fc5deeaf5";
const head_gemv_bm8_bn1_tm4 = [_]u16{ 0xc280, 0xc080, 0x4288, 0xc080, 0x4100, 0xc1a0, 0xc1e0, 0x41c0 };
const tail_gemv_bm8_bn1_tm4 = [_]u16{ 0xc180, 0x41c0, 0x0000, 0xc240, 0x4080, 0xc2c0, 0x4080, 0x4180 };
const sha_gemvt_bm1_bn2_tn1 = "bf2ac6d865f60650fa3d3607171d6d6f353ee85bd78877d0ebf26d321a0e2fd8";
const head_gemvt_bm1_bn2_tn1 = [_]u16{ 0xc1c0, 0xc100, 0x41e0 };
const tail_gemvt_bm1_bn2_tn1 = [_]u16{ 0xc1c0, 0xc100, 0x41e0 };
const sha_gemvt_bm1_bn4_tn4 = "bc630a9dd290773e6e1b961fea223fe6efbdc2015b672e54fc4e2c4d45be91b8";
const head_gemvt_bm1_bn4_tn4 = [_]u16{ 0xc080, 0x4180, 0x4080, 0x4230, 0xc180, 0xc1e0, 0x4100, 0x0000 };
const tail_gemvt_bm1_bn4_tn4 = [_]u16{ 0x4180, 0x41c0, 0xc080, 0x4180, 0x4080, 0x4230, 0xc180, 0xc1e0 };
const sha_gemvt_bm4_bn2_tn4 = "bffbdd0ae89b5cd271264a7b2744ae05d24ea77133caa5dab1b7dd8241e062c8";
const head_gemvt_bm4_bn2_tn4 = [_]u16{ 0xc2c9, 0x4272, 0xc201, 0xc15b, 0xc158, 0xc219, 0xc2db, 0x404b };
const tail_gemvt_bm4_bn2_tn4 = [_]u16{ 0xc208, 0x4133, 0x4208, 0x40c4, 0xc23f, 0xbedf, 0xc114, 0x424f };
const sha_gemvt_bm1_bn8_tn4 = "e21b59185573e1f0293aa37e01beb732d7967181c0d9c92d66b3f2a2fc6f619c";
const head_gemvt_bm1_bn8_tn4 = [_]u16{ 0xc3de, 0x44fa, 0xc48e, 0x4340, 0xc4e4, 0xc38c, 0x4380, 0xc424 };
const tail_gemvt_bm1_bn8_tn4 = [_]u16{ 0x44aa, 0x44c2, 0xc2b0, 0xc493, 0xc47a, 0xc417, 0x44ae, 0x4461 };
const sha_gemvt_bm1_bn16_sm8 = "a40b3cf11418dc6cd517d577a68cd28edb44c50912bf3914bb56b23f1f96176a";
const head_gemvt_bm1_bn16_sm8 = [_]u16{ 0x4180, 0x4100, 0xc100, 0x41a0, 0x4100, 0x0000, 0xc100, 0x41c0 };
const tail_gemvt_bm1_bn16_sm8 = [_]u16{ 0x4140, 0xc100, 0xc100, 0x0000, 0x4080, 0x4140, 0x4140, 0x4080 };
const sha_gemvt_bm1_bn16_sm4 = "aadd8ed3b3c3ff9d6ec3bcb289eb65a34869655ca38acc65a5941a2e5e11a503";
const head_gemvt_bm1_bn16_sm4 = [_]u16{ 0xc4a4, 0x43b0, 0x4461, 0xc4e1, 0x4459, 0x4510, 0x43be, 0x44f4 };
const tail_gemvt_bm1_bn16_sm4 = [_]u16{ 0x4496, 0x4360, 0x4449, 0xc354, 0xc2e0, 0x44a2, 0xc140, 0x442e };

fn runWideCase(
    case_seed: u64,
    m: i32,
    n: i32,
    k: i32,
    sa: u64,
    sb: u64,
    sha: *const [64]u8,
    head: []const u16,
    tail: []const u16,
) !void {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = case_seed });
    defer case.deinit();

    const d = try case.dims(.{ .M = m, .N = n, .K = k });
    const a_h = try fillCancelA(std.testing.allocator, sa, @intCast(d.M), @intCast(d.K));
    defer std.testing.allocator.free(a_h);
    const b_h = try fillCancelMatNT(std.testing.allocator, sb, @intCast(d.N), @intCast(d.K));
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
    try qs.ops.gemvWideBatchedMlx(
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

    try expectExactBf16Sha256(&case, out, sha, head, tail);
}

fn runGemvNoTransCase(
    case_seed: u64,
    n: i32,
    k: i32,
    sa: u64,
    sb: u64,
    sha: *const [64]u8,
    head: []const u16,
    tail: []const u16,
) !void {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const vec_h = try fillCancelA(std.testing.allocator, sa, 1, @intCast(k));
    defer std.testing.allocator.free(vec_h);
    const mat_h = try fillCancelMatNT(std.testing.allocator, sb, @intCast(n), @intCast(k));
    defer std.testing.allocator.free(mat_h);

    // Run both aligned (`stride_align = 4`, `(mat_ld & 3) == 0` -> `ushort4` fast path)
    // and unaligned padded (`(mat_ld & 3) != 0` -> scalar fallback) against the same digest.
    for ([_]bool{ true, false }) |want_aligned| {
        var attempt: u64 = 0;
        while (attempt < 16) : (attempt += 1) {
            const seed = case_seed + (if (want_aligned) @as(u64, 0) else @as(u64, 0x10000)) + attempt * 0x100;
            var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = seed });
            defer case.deinit();

            const d = try case.dims(.{ .N = n, .K = k });
            const mat = try case.input("mat", .bfloat16, &.{ d.N, d.K }, .{
                .layout = .default_inner_unit,
                .set = .{ .literal_u16 = mat_h },
                .stride_align = if (want_aligned) 4 else 1,
            });
            if (!want_aligned and (mat.tensor.strides[0] & 3) == 0) {
                try case.finish();
                continue;
            }
            if (want_aligned) {
                try std.testing.expectEqual(@as(i64, 0), mat.tensor.strides[0] & 3);
            } else {
                try std.testing.expect((mat.tensor.strides[0] & 3) != 0);
            }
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

            try expectExactBf16Sha256(&case, out, sha, head, tail);
            break;
        } else return error.FailedToFindUnalignedPad;
    }
}

fn runGemvTransCase(
    case_seed: u64,
    n: i32,
    k: i32,
    sa: u64,
    sb: u64,
    sha: *const [64]u8,
    head: []const u16,
    tail: []const u16,
) !void {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const vec_h = try fillCancelA(std.testing.allocator, sa, 1, @intCast(k));
    defer std.testing.allocator.free(vec_h);
    const mat_h = try fillCancelMatNN(std.testing.allocator, sb, @intCast(k), @intCast(n));
    defer std.testing.allocator.free(mat_h);

    // Run both aligned (`stride_align = 4`, `(mat_ld & 3) == 0` -> `ushort4` fast path)
    // and unaligned padded (`(mat_ld & 3) != 0` -> scalar fallback) against the same digest.
    for ([_]bool{ true, false }) |want_aligned| {
        var attempt: u64 = 0;
        while (attempt < 16) : (attempt += 1) {
            const seed = case_seed + (if (want_aligned) @as(u64, 0) else @as(u64, 0x10000)) + attempt * 0x100;
            var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = seed });
            defer case.deinit();

            const d = try case.dims(.{ .N = n, .K = k });
            const mat = try case.input("mat", .bfloat16, &.{ d.K, d.N }, .{
                .layout = .default_inner_unit,
                .set = .{ .literal_u16 = mat_h },
                .stride_align = if (want_aligned) 4 else 1,
            });
            if (!want_aligned and (mat.tensor.strides[0] & 3) == 0) {
                try case.finish();
                continue;
            }
            if (want_aligned) {
                try std.testing.expectEqual(@as(i64, 0), mat.tensor.strides[0] & 3);
            } else {
                try std.testing.expect((mat.tensor.strides[0] & 3) != 0);
            }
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

            try expectExactBf16Sha256(&case, out, sha, head, tail);
            break;
        } else return error.FailedToFindUnalignedPad;
    }
}

test "gpu: #667 qs_ops_matmul_mlx15 dot_product (K=1031) bit-exact vs Stock MLX 0.33.0" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0667_1101 });
    defer case.deinit();

    const d = try case.dimsAllow(.{ .M = 1, .N = 1, .K = 1031 }, .{ .one = &.{ .M, .N }, .equal = &.{.{ .M, .N }} });
    const a_h = try fillCancelA(std.testing.allocator, 0xD07001, 1, @intCast(d.K));
    defer std.testing.allocator.free(a_h);
    const b_h = try fillCancelMatNN(std.testing.allocator, 0xD07002, @intCast(d.K), 1);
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

    try expectExactBf16Sha256(&case, out, sha_dot_product, &head_dot_product, &tail_dot_product);
}

test "gpu: #667 qs_ops_matmul_mlx15 wide_nv2_kl32 bit-exact vs Stock MLX 0.33.0" {
    try runWideCase(0x0667_1200, 2, 12, 140, 0xA101, 0xB101, sha_wide_nv2_kl32, &head_wide_nv2_kl32, &tail_wide_nv2_kl32);
}

test "gpu: #667 qs_ops_matmul_mlx15 wide_nv3_kl16 bit-exact vs Stock MLX 0.33.0" {
    try runWideCase(0x0667_1201, 6, 72, 140, 0xA102, 0xB102, sha_wide_nv3_kl16, &head_wide_nv3_kl16, &tail_wide_nv3_kl16);
}

test "gpu: #667 qs_ops_matmul_mlx15 wide_nv5_kl16 bit-exact vs Stock MLX 0.33.0" {
    try runWideCase(0x0667_1202, 10, 72, 140, 0xA103, 0xB103, sha_wide_nv5_kl16, &head_wide_nv5_kl16, &tail_wide_nv5_kl16);
}

test "gpu: #667 qs_ops_matmul_mlx15 gemv_bm1_bn1_tm1 bit-exact vs Stock MLX 0.33.0" {
    try runGemvNoTransCase(0x0667_1300, 3, 48, 0xA201, 0xB201, sha_gemv_bm1_bn1_tm1, &head_gemv_bm1_bn1_tm1, &tail_gemv_bm1_bn1_tm1);
}

test "gpu: #667 qs_ops_matmul_mlx15 gemv_bm1_bn1_tm4 bit-exact vs Stock MLX 0.33.0" {
    try runGemvNoTransCase(0x0667_1301, 12, 48, 0xA202, 0xB202, sha_gemv_bm1_bn1_tm4, &head_gemv_bm1_bn1_tm4, &tail_gemv_bm1_bn1_tm4);
}

test "gpu: #667 qs_ops_matmul_mlx15 gemv_bm1_bn8_tm1 bit-exact vs Stock MLX 0.33.0" {
    try runGemvNoTransCase(0x0667_1302, 3, 1040, 0xA203, 0xB203, sha_gemv_bm1_bn8_tm1, &head_gemv_bm1_bn8_tm1, &tail_gemv_bm1_bn8_tm1);
}

test "gpu: #667 qs_ops_matmul_mlx15 gemv_bm1_bn8_tm4 bit-exact vs Stock MLX 0.33.0" {
    try runGemvNoTransCase(0x0667_1303, 40, 1040, 0xA204, 0xB204, sha_gemv_bm1_bn8_tm4, &head_gemv_bm1_bn8_tm4, &tail_gemv_bm1_bn8_tm4);
}

test "gpu: #667 qs_ops_matmul_mlx15 gemv_bm8_bn1_tm4 bit-exact vs Stock MLX 0.33.0" {
    try runGemvNoTransCase(0x0667_1304, 4096, 140, 0xA205, 0xB205, sha_gemv_bm8_bn1_tm4, &head_gemv_bm8_bn1_tm4, &tail_gemv_bm8_bn1_tm4);
}

test "gpu: #667 qs_ops_matmul_mlx15 gemvt_bm1_bn2_tn1 bit-exact vs Stock MLX 0.33.0" {
    try runGemvTransCase(0x0667_1400, 3, 68, 0xA301, 0xB301, sha_gemvt_bm1_bn2_tn1, &head_gemvt_bm1_bn2_tn1, &tail_gemvt_bm1_bn2_tn1);
}

test "gpu: #667 qs_ops_matmul_mlx15 gemvt_bm1_bn4_tn4 bit-exact vs Stock MLX 0.33.0" {
    try runGemvTransCase(0x0667_1401, 520, 68, 0xA302, 0xB302, sha_gemvt_bm1_bn4_tn4, &head_gemvt_bm1_bn4_tn4, &tail_gemvt_bm1_bn4_tn4);
}

test "gpu: #667 qs_ops_matmul_mlx15 gemvt_bm4_bn2_tn4 bit-exact vs Stock MLX 0.33.0" {
    try runGemvTransCase(0x0667_1402, 64, 260, 0xA303, 0xB303, sha_gemvt_bm4_bn2_tn4, &head_gemvt_bm4_bn2_tn4, &tail_gemvt_bm4_bn2_tn4);
}

test "gpu: #667 qs_ops_matmul_mlx15 gemvt_bm1_bn8_tn4 bit-exact vs Stock MLX 0.33.0" {
    try runGemvTransCase(0x0667_1403, 2048, 8192, 0xA304, 0xB304, sha_gemvt_bm1_bn8_tn4, &head_gemvt_bm1_bn8_tn4, &tail_gemvt_bm1_bn8_tn4);
}

test "gpu: #667 qs_ops_matmul_mlx15 gemvt_bm1_bn16_sm8 bit-exact vs Stock MLX 0.33.0" {
    try runGemvTransCase(0x0667_1404, 2048, 68, 0xA305, 0xB305, sha_gemvt_bm1_bn16_sm8, &head_gemvt_bm1_bn16_sm8, &tail_gemvt_bm1_bn16_sm8);
}

test "gpu: #667 qs_ops_matmul_mlx15 gemvt_bm1_bn16_sm4 bit-exact vs Stock MLX 0.33.0" {
    try runGemvTransCase(0x0667_1405, 4096, 8192, 0xA306, 0xB306, sha_gemvt_bm1_bn16_sm4, &head_gemvt_bm1_bn16_sm4, &tail_gemvt_bm1_bn16_sm4);
}

test "gpu: #667 quickgroup-ops gemvt_bm1_bn2_tn4 and f32 gemv_wide (nv2..4 kl16/32) vs Stock MLX & CPU f64" {
    const m = qs.mlx;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1. qs_bf16_mlx_gemv_t_bm1_bn2_sm8_sn4_tm4_tn4: N < 512, N >= 4, K < 256 (!few_simdgroups),
    //    tested on edge non-multiple-of-4 N=37, K=140 (aligned + unaligned strides) bit-exact vs Stock MLX.
    {
        const n: i32 = 37;
        const k: i32 = 140;
        const mat_h = try fillCancelMatNN(std.testing.allocator, 0xA307, @intCast(k), @intCast(n));
        defer std.testing.allocator.free(mat_h);
        const vec_h = try fillCancelA(std.testing.allocator, 0xB307, 1, @intCast(k));
        defer std.testing.allocator.free(vec_h);

        // Compute Stock MLX reference via mlx_matmul([1, K] @ [K, N]) in bfloat16.
        const vec_f32 = try std.testing.allocator.alloc(f32, @intCast(k));
        defer std.testing.allocator.free(vec_f32);
        const mat_f32 = try std.testing.allocator.alloc(f32, @intCast(k * n));
        defer std.testing.allocator.free(mat_f32);
        for (vec_h, 0..) |b, i| vec_f32[i] = qs.bf16ToF32(b);
        for (mat_h, 0..) |b, i| mat_f32[i] = qs.bf16ToF32(b);
        const vx_f = test_operands.mlxValues(vec_f32, &[_]c_int{ 1, k }, .float32);
        defer _ = m.mlx_array_free(vx_f);
        const mx_f = test_operands.mlxValues(mat_f32, &[_]c_int{ k, n }, .float32);
        defer _ = m.mlx_array_free(mx_f);
        var vx_bf = m.mlx_array_new();
        var mx_bf = m.mlx_array_new();
        var ref_bf = m.mlx_array_new();
        defer _ = m.mlx_array_free(vx_bf);
        defer _ = m.mlx_array_free(mx_bf);
        defer _ = m.mlx_array_free(ref_bf);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&vx_bf, vx_f, .bfloat16, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&mx_bf, mx_f, .bfloat16, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&ref_bf, vx_bf, mx_bf, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ref_bf));
        const stock_u16: [*]const u16 = @ptrCast(m.mlx_array_data_bfloat16(ref_bf).?);
        const stock_slice = stock_u16[0..@intCast(n)];

        for ([_]bool{ true, false }) |want_aligned| {
            var attempt: u64 = 0;
            while (attempt < 16) : (attempt += 1) {
                var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{
                    .seed = 0x0667_1410 + (if (want_aligned) @as(u64, 0) else @as(u64, 0x1000)) + attempt * 17,
                });
                defer case.deinit();
                const d = try case.dims(.{ .N = n, .K = k });
                const mat = try case.input("mat", .bfloat16, &.{ d.K, d.N }, .{
                    .layout = .default_inner_unit,
                    .set = .{ .literal_u16 = mat_h },
                    .stride_align = if (want_aligned) 4 else 1,
                });
                if (!want_aligned and (mat.tensor.strides[0] & 3) == 0) {
                    try case.finish();
                    continue;
                }
                const vec = try case.input("vec", .bfloat16, &.{d.K}, .{
                    .layout = .default_inner_unit,
                    .set = .{ .literal_u16 = vec_h },
                });
                const out = try case.output("out", .bfloat16, &.{d.N}, .{ .layout = .default_inner_unit });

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

                try out.expectEqual(u16, stock_slice);
                try case.finish();
                break;
            } else return error.FailedToFindUnalignedPad;
        }
    }

    // 2. All 5 qs_f32_mlx_gemv_wide_nv{2_kl32,3_kl32,4_kl32,3_kl16,4_kl16}_f32 kernels:
    //    M in {2, 3, 4, 6, 8} with N=69 (>64, non-multiple of 4), K=76 (non-pow2, %4==0), B=2,
    //    plus edge N=5, K=4. Checked vs CPU f64 reference (atol/rtol 2e-5) + repeat determinism.
    const wide_cases = [_]struct { batch: i32, m_dim: i32, n_dim: i32, k_dim: i32 }{
        .{ .batch = 2, .m_dim = 2, .n_dim = 69, .k_dim = 76 }, // nv2_kl32
        .{ .batch = 2, .m_dim = 3, .n_dim = 69, .k_dim = 76 }, // nv3_kl32
        .{ .batch = 2, .m_dim = 4, .n_dim = 69, .k_dim = 76 }, // nv4_kl32
        .{ .batch = 2, .m_dim = 6, .n_dim = 69, .k_dim = 76 }, // nv3_kl16 (passes=2, N>64)
        .{ .batch = 2, .m_dim = 8, .n_dim = 69, .k_dim = 76 }, // nv4_kl16 (passes=2, N>64)
        .{ .batch = 2, .m_dim = 2, .n_dim = 5, .k_dim = 4 }, // minimal edge
    };
    for (wide_cases, 0..) |wc, ci| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0667_1500 + ci });
        defer case.deinit();
        const B: usize = @intCast(wc.batch);
        const M: usize = @intCast(wc.m_dim);
        const N: usize = @intCast(wc.n_dim);
        const K: usize = @intCast(wc.k_dim);

        const a_h = try std.testing.allocator.alloc(f32, B * M * K);
        defer std.testing.allocator.free(a_h);
        const b_h = try std.testing.allocator.alloc(f32, B * N * K);
        defer std.testing.allocator.free(b_h);
        for (a_h, 0..) |*v, i| {
            const bits24: u32 = @intCast(sm64(0xF32A00 +% @as(u64, ci) *% 997 +% @as(u64, i)) >> 40);
            v.* = @as(f32, @floatFromInt(bits24)) * @as(f32, 0x1p-23) - 1.0;
        }
        for (b_h, 0..) |*v, i| {
            const bits24: u32 = @intCast(sm64(0xF32B00 +% @as(u64, ci) *% 997 +% @as(u64, i)) >> 40);
            v.* = @as(f32, @floatFromInt(bits24)) * @as(f32, 0x1p-23) - 1.0;
        }

        const LS = test_operands.LayoutSpec;
        const a_t = try case.input("a", .float32, &.{ wc.batch, wc.m_dim, wc.k_dim }, .{
            .layout = LS.packed_no_contract,
            .set = .{ .literal_f32 = a_h },
        });
        const b_t = try case.input("b", .float32, &.{ wc.batch, wc.n_dim, wc.k_dim }, .{
            .layout = LS.packed_no_contract,
            .set = .{ .literal_f32 = b_h },
        });
        const out1 = try case.output("out1", .float32, &.{ wc.batch, wc.m_dim, wc.n_dim }, .{
            .layout = LS.packed_no_contract,
        });
        const out2 = try case.output("out2", .float32, &.{ wc.batch, wc.m_dim, wc.n_dim }, .{
            .layout = LS.packed_no_contract,
        });

        for ([_]*test_operands.Operand{ out1, out2 }) |dst| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ops.gemvWideBatchedMlx(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                a_t.tensor,
                b_t.tensor,
                dst.tensor,
                @intCast(wc.batch),
                @intCast(wc.m_dim),
                @intCast(wc.n_dim),
                @intCast(wc.k_dim),
                @intCast(a_t.tensor.strides[1]),
                @intCast(b_t.tensor.strides[1]),
                a_t.tensor.strides[0],
                b_t.tensor.strides[0],
                dst.tensor.strides[0],
            );
            enc.end();
            _ = try cb.commitAndWait();
        }
        try out1.expectSameAs(u32, out2);

        // Verify against CPU f64 reference (f32 dot product over K <= 76: tol <= 2e-5).
        const want_f32 = try std.testing.allocator.alloc(f32, B * M * N);
        defer std.testing.allocator.free(want_f32);
        for (0..B) |bi| {
            for (0..M) |mi| {
                for (0..N) |ni| {
                    var acc: f64 = 0.0;
                    for (0..K) |ki| {
                        acc += @as(f64, a_h[(bi * M + mi) * K + ki]) * @as(f64, b_h[(bi * N + ni) * K + ki]);
                    }
                    want_f32[(bi * M + mi) * N + ni] = @floatCast(acc);
                }
            }
        }
        try out1.expectNear(f32, want_f32, 2e-5, 0.0);
        try out2.expectNear(f32, want_f32, 2e-5, 0.0);
        try case.finish();
    }
}
