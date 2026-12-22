// SPDX-License-Identifier: Apache-2.0
//! Red-first CPU edge tests for device/CPU codec parity (#922, PR R).
//!
//! Each `expectKnownRed` pins BOTH the stock MLX 0.33.0 target (`want_mlx`) and the
//! exact buggy value produced on main today (`observed_red`). It fails both if the bug
//! changes shape and the moment it is fixed (`UnexpectedPassFlipToExpectEqual`), at
//! which point the fix PR promotes it to `std.testing.expectEqual(want_mlx, got)`.

const std = @import("std");
const qf = @import("quickformats");

fn expectKnownRed(comptime T: type, want_mlx: T, observed_red: T, got: T) !void {
    if (got == want_mlx) return error.UnexpectedPassFlipToExpectEqual;
    try std.testing.expectEqual(observed_red, got);
}

test "#922 PR R D01/D02 CPU control: decodeFp8E4M3 0x7F and 0xFF return positive canonical qNaN matching MLX 0.33.0" {
    const pos_qnan: u32 = 0x7FC0_0000;
    try std.testing.expectEqual(pos_qnan, @as(u32, @bitCast(qf.codecs.float_fp8.decodeFp8E4M3(0x7F))));
    try std.testing.expectEqual(pos_qnan, @as(u32, @bitCast(qf.codecs.float_fp8.decodeFp8E4M3(0xFF))));
}

test "#922 PR R D03 CPU red-first: encodeFp8E4M3 subnormal tie RNE (0.5/512, 2.5/512, 4.5/512) and -NaN sign" {
    // Stock MLX 0.33.0 to_fp8 (fp8.h:5-29):
    // subnormal ties-to-even: 0.5/512 -> 0x00, 1.5/512 -> 0x02, 2.5/512 -> 0x02, 3.5/512 -> 0x04, 4.5/512 -> 0x04;
    // sign/specials: -0.0 -> 0x80, +NaN -> 0x7F, -NaN -> 0xFF, +inf -> 0x7E.
    try std.testing.expectEqual(@as(u8, 0x00), qf.codecs.float_fp8.encodeFp8E4M3(0.5 / 512.0));
    try std.testing.expectEqual(@as(u8, 0x02), qf.codecs.float_fp8.encodeFp8E4M3(2.5 / 512.0));
    try std.testing.expectEqual(@as(u8, 0x04), qf.codecs.float_fp8.encodeFp8E4M3(4.5 / 512.0));
    const neg_nan: f32 = @bitCast(@as(u32, 0xFFC0_0000));
    try expectKnownRed(u8, 0xFF, 0x7F, qf.codecs.float_fp8.encodeFp8E4M3(neg_nan));
    // Controls that already match Stock MLX 0.33.0:
    try std.testing.expectEqual(@as(u8, 0x02), qf.codecs.float_fp8.encodeFp8E4M3(1.5 / 512.0));
    try std.testing.expectEqual(@as(u8, 0x04), qf.codecs.float_fp8.encodeFp8E4M3(3.5 / 512.0));
    const neg_zero: f32 = @bitCast(@as(u32, 0x8000_0000));
    try std.testing.expectEqual(@as(u8, 0x80), qf.codecs.float_fp8.encodeFp8E4M3(neg_zero));
    const pos_nan: f32 = @bitCast(@as(u32, 0x7FC0_0000));
    try std.testing.expectEqual(@as(u8, 0x7F), qf.codecs.float_fp8.encodeFp8E4M3(pos_nan));
    try std.testing.expectEqual(@as(u8, 0x7E), qf.codecs.float_fp8.encodeFp8E4M3(std.math.inf(f32)));
}

test "#922 PR R D16 CPU red-first: encodeE2M1 tie-to-even (2.5), -0.0 sign, and +-NaN -> 0x7" {
    // Stock MLX 0.33.0 E2M1 encode (fp4.h:7-34): 2.5 -> 0x4 (RNE), -0.0 -> 0x8, +-NaN -> 0x7.
    try std.testing.expectEqual(@as(u4, 0x4), qf.codecs.ocp_mx.encodeE2M1(2.5));
    const neg_zero: f32 = @bitCast(@as(u32, 0x8000_0000));
    try expectKnownRed(u4, 0x8, 0x0, qf.codecs.ocp_mx.encodeE2M1(neg_zero));
    const pos_nan: f32 = @bitCast(@as(u32, 0x7FC0_0000));
    const neg_nan: f32 = @bitCast(@as(u32, 0xFFC0_0000));
    try expectKnownRed(u4, 0x7, 0x0, qf.codecs.ocp_mx.encodeE2M1(pos_nan));
    try expectKnownRed(u4, 0x7, 0x0, qf.codecs.ocp_mx.encodeE2M1(neg_nan));
}

test "#922 PR R D14 CPU red-first: chooseE8M0 round-up above 2^10, zero -> 0, inf/NaN -> 0xFF" {
    // Stock MLX 0.33.0 mx_scale_round_up (fp8.h:50-94):
    // nextafter(1024)*6 -> 138 (today 137), 0 -> 0 (today 127), +inf -> 255 (today 127), NaN -> 255 (today 127).
    const next_above_1024: f32 = @bitCast(@as(u32, @bitCast(@as(f32, 1024.0))) + 1);
    try expectKnownRed(u8, 138, 137, qf.codecs.common.chooseE8M0(6.0 * next_above_1024, 6.0));
    try expectKnownRed(u8, 0, 127, qf.codecs.common.chooseE8M0(0.0, 6.0));
    try expectKnownRed(u8, 255, 127, qf.codecs.common.chooseE8M0(std.math.inf(f32), 6.0));
    try expectKnownRed(u8, 255, 127, qf.codecs.common.chooseE8M0(std.math.nan(f32), 6.0));
}

test "#922 PR R P1 CPU control: ocp_mx.dequantizeMxfp4 preserves exact format value (needs ftzF32 twin for Metal parity)" {
    // Ruling (b): ocp_mx owns the exact OCP format value (2^-127 * v) and does not flush;
    // device parity wraps ocp_mx decode with a sign-preserving ftzF32 step.
    const nibs = [_]u8{ 1, 2, 3, 7, 9, 10, 11, 15 };
    var packed_bytes: [16]u8 = undefined;
    for (0..16) |i| {
        packed_bytes[i] = nibs[(i * 2) % 8] | (nibs[(i * 2 + 1) % 8] << 4);
    }

    var dst0: [32]f32 = undefined;
    qf.codecs.ocp_mx.dequantizeMxfp4(.{ .packed_bytes = packed_bytes, .e8m0 = 0 }, &dst0);
    // Exact format value for +6.0 * 2^-127 is 0x0140_0000 (normal), while Metal DAZ flushes scale 2^-127 -> +0.0.
    try std.testing.expectEqual(@as(u32, 0x0140_0000), @as(u32, @bitCast(dst0[3])));
    // Exact format value for -0.5 * 2^-127 is -2^-128 (0x8020_0000), negative subnormal.
    try std.testing.expectEqual(@as(u32, 0x8020_0000), @as(u32, @bitCast(dst0[4])));

    var dst1: [32]f32 = undefined;
    qf.codecs.ocp_mx.dequantizeMxfp4(.{ .packed_bytes = packed_bytes, .e8m0 = 1 }, &dst1);
    // Exact format value for -0.5 * 2^-126 is -2^-127 (0x8040_0000, negative subnormal); Metal FTZ flushes to -0.0 (0x8000_0000).
    try std.testing.expectEqual(@as(u32, 0x8040_0000), @as(u32, @bitCast(dst1[4])));
    // +1.0 * 2^-126 is normal (0x0080_0000), kept by both format and Metal.
    try std.testing.expectEqual(@as(u32, 0x0080_0000), @as(u32, @bitCast(dst1[1])));

    // Verify `ftzF32` / `ftzMulF32` twin step matches stock MLX 0.33.0 P1 bits for e8m0 = 0, 1, 2.
    const c = qf.codecs.common;
    try std.testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(c.ftzF32(@bitCast(@as(u32, 0x0000_0001))))));
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(c.ftzF32(@bitCast(@as(u32, 0x8000_0001))))));
    try std.testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(c.ftzF32(@bitCast(@as(u32, 0x007F_FFFF))))));
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(c.ftzF32(@bitCast(@as(u32, 0x807F_FFFF))))));
    try std.testing.expectEqual(@as(u32, 0x0080_0000), @as(u32, @bitCast(c.ftzF32(@bitCast(@as(u32, 0x0080_0000))))));
    try std.testing.expectEqual(@as(u32, 0x7FC0_0000), @as(u32, @bitCast(c.ftzF32(@bitCast(@as(u32, 0x7FC0_0000))))));
    try std.testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(c.ftzMulF32(c.decodeE8M0(0), 6.0))));
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(c.ftzMulF32(c.decodeE8M0(0), -6.0))));
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(c.ftzMulF32(c.decodeE8M0(1), -0.5))));
    try std.testing.expectEqual(@as(u32, 0x0080_0000), @as(u32, @bitCast(c.ftzMulF32(c.decodeE8M0(1), 1.0))));
    try std.testing.expectEqual(@as(u32, 0x8080_0000), @as(u32, @bitCast(c.ftzMulF32(c.decodeE8M0(2), -0.5))));
}
