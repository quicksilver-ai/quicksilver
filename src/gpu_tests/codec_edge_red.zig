// SPDX-License-Identifier: Apache-2.0
//! Red-first GPU edge tests for device codec, key, and activation parity (#922, PR R).
//!
//! Each `expectKnownRed*` check pins BOTH the stock MLX 0.33.0 target (`want_mlx`) and
//! the exact buggy bits produced on main today (`observed_red`). It fails both if the
//! bug changes shape and the moment it is fixed (`UnexpectedPassFlipToExpectEqual`),
//! at which point the fix PR promotes it to `std.testing.expectEqual(want_mlx, got)`.

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_operands");
const common = @import("common.zig");
const requireNax = common.requireNax;
const handleMissingDevice = common.handleMissingDevice;
const fusionBufSlot = common.fusionBufSlot;
const fusionParamsSlot = common.fusionParamsSlot;

fn expectKnownRed(comptime T: type, want_mlx: T, observed_red: T, got: T) !void {
    if (got == want_mlx) return error.UnexpectedPassFlipToExpectEqual;
    try std.testing.expectEqual(observed_red, got);
}

fn expectKnownRedSlice(comptime T: type, want_mlx: []const T, observed_red: []const T, got: []const T) !void {
    if (std.mem.eql(T, want_mlx, got)) return error.UnexpectedPassFlipToExpectEqual;
    try std.testing.expectEqualSlices(T, observed_red, got);
}

test "gpu: #922 PR 1a D02: mlx_from_fp8(0x7F, 0xFF) returns stock MLX 0.33.0 +qNaN" {
    var dev = qs.Device.initBackend(.metal) catch |err| return handleMissingDevice(err);
    defer dev.deinit();
    const native_bf16 = dev.info.supportsNax();

    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x9220_00D0 });
    defer case.deinit();

    const codes = [_]u8{ 0x7F, 0xFF };
    const in_op = try case.mlxInput("codes", .uint8, &.{2}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u8 = &codes },
    });
    const in_arr = in_op.mlx_arr.?;

    // Stock MLX 0.33.0 from_fp8 returns positive canonical qNaN for BOTH 0x7F and 0xFF
    // across float32 (0x7fc00000), bfloat16 (0x7fc0 on native BF16 hardware), and float16 (0x7e00).
    {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_from_fp8(&out, in_arr, .float32, s));
        const p = m.mlx_array_data_float32(out).?;
        try std.testing.expectEqual(@as(u32, 0x7FC0_0000), @as(u32, @bitCast(p[0])));
        try std.testing.expectEqual(@as(u32, 0x7FC0_0000), @as(u32, @bitCast(p[1])));
    }
    {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_from_fp8(&out, in_arr, .bfloat16, s));
        const p = m.mlx_array_data_bfloat16(out).?;
        if (native_bf16) {
            try std.testing.expectEqual(@as(u16, 0x7FC0), p[0]);
            try std.testing.expectEqual(@as(u16, 0x7FC0), p[1]);
        } else {
            // Paravirtual GPUs without native BF16 software-emulate bfloat(NaN) as 0x7FFF;
            // exact +qNaN bit identity is verified on float32 above and on Lane B NAX hardware.
            try std.testing.expect(std.math.isNan(qs.bf16ToF32(p[0])));
            try std.testing.expect(std.math.isNan(qs.bf16ToF32(p[1])));
        }
    }
    {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_from_fp8(&out, in_arr, .float16, s));
        const p = m.mlx_array_data_float16(out).?;
        try std.testing.expectEqual(@as(u16, 0x7E00), @as(u16, @bitCast(p[0])));
        try std.testing.expectEqual(@as(u16, 0x7E00), @as(u16, @bitCast(p[1])));
    }
    try case.finish();
}

test "gpu: #922 PR R P1/D14/D16 red-first: mlx_qqmm MXFP4 e8m0=0,1,2 FTZ and chooseE8M0 round-up" {
    // Paravirtual GPUs flush e8m0=1 (2^-126) differently from M5 native Apple Silicon hardware
    // (0x0080 -> 0x0000). Owning issue: #922 (PR 1b). Listed in
    // scripts/abi/parity-host-dependent.tsv (kind=gpu_test).
    {
        var dev = qs.Device.initBackend(.metal) catch |err| return handleMissingDevice(err);
        defer dev.deinit();
        try common.requireRecordedHostFamily(
            dev.info,
            "gpu_tests.codec_edge_red.test.gpu: #922 PR R P1/D14/D16 red-first: mlx_qqmm MXFP4 e8m0=0,1,2 FTZ and chooseE8M0 round-up",
        );
    }

    // Stock MLX 0.33.0 qqmm(mxfp4) flushes e8m0=0 (all codes) and e8m0=1 (code +-0.5) to 0x0000,
    // keeps e8m0=1 (+-1.0, +-1.5, +-6.0) and e8m0=2 (all codes), and chooses e8m0=138 at
    // amax = 6 * nextafter(1024, +inf) (whereas elem qs_qq_groups chooses e8m0=137).
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x9220_00D1 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });

    const nibs = [_]u32{ 1, 2, 3, 7, 9, 10, 11, 15 };
    var wm: [8 * 4]u32 = @splat(0);
    for (0..8) |r| wm[r * 4 + 0] = nibs[r];
    var x_bf: [2 * 32]u16 = @splat(0);
    x_bf[0] = qs.f32ToBf16(1.0);
    x_bf[32] = qs.f32ToBf16(1.0);

    const ax_op = try case.mlxInput("ax", .bfloat16, &.{ 2, 32 }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = &x_bf },
    });
    const aw_op = try case.mlxInput("aw", .uint32, &.{ 8, 4 }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u32 = &wm },
    });
    const ax = ax_op.mlx_arr.?;
    const aw = aw_op.mlx_arr.?;
    const empty = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty);

    const opt_g: m.mlx_optional_int = .{ .value = 32, .has_value = true };
    const opt_b: m.mlx_optional_int = .{ .value = 4, .has_value = true };

    const cases = [_]struct {
        e8m0: u8,
        want_bf16: [8]u16,
    }{
        .{ .e8m0 = 0, .want_bf16 = .{ 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000 } },
        .{ .e8m0 = 1, .want_bf16 = .{ 0x0000, 0x0080, 0x00C0, 0x01C0, 0x0000, 0x8080, 0x80C0, 0x81C0 } },
        .{ .e8m0 = 2, .want_bf16 = .{ 0x0080, 0x0100, 0x0140, 0x0240, 0x8080, 0x8100, 0x8140, 0x8240 } },
    };
    for (cases) |tc| {
        const sc = [_]u8{ tc.e8m0, tc.e8m0, tc.e8m0, tc.e8m0, tc.e8m0, tc.e8m0, tc.e8m0, tc.e8m0 };
        const as_op = try case.mlxInput("as", .uint8, &.{ 8, 1 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = &sc },
        });
        const as = as_op.mlx_arr.?;

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_qqmm(&out, ax, aw, as, opt_g, opt_b, "mxfp4", empty, empty, s));
        const pb = m.mlx_array_data_bfloat16(out).?;
        for (0..8) |i| {
            try std.testing.expectEqual(tc.want_bf16[i], pb[i]);
        }
    }

    // D14 device red-first: elem qs_qq_groups chooseE8M0 at 6 * nextafter(1024, +inf) picks e8m0=137
    // (scale=1024 -> 1536/1024=1.5 -> 1536.0), whereas stock MLX picks e8m0=138 (scale=2048 -> 2048.0).
    {
        var x_f32: [2 * 32]f32 = @splat(0.0);
        x_f32[0] = 6.0;
        x_f32[1] = @bitCast(@as(u32, 0xFFC0_0000)); // -qNaN in f32
        const next_above_1024: f32 = @bitCast(@as(u32, @bitCast(@as(f32, 1024.0))) + 1);
        x_f32[32] = 6.0 * next_above_1024;
        x_f32[33] = 1536.0;

        var w_k1: [2 * 4]u32 = @splat(0);
        w_k1[0] = 2 << 4; // k=1 nibble = 2 (+1.0)
        w_k1[4] = 2 << 4;
        const sc127 = [_]u8{ 127, 127 };
        const axn_op = try case.mlxInput("axn", .float32, &.{ 2, 32 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &x_f32 },
        });
        const awn_op = try case.mlxInput("awn", .uint32, &.{ 2, 4 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = &w_k1 },
        });
        const asn_op = try case.mlxInput("asn", .uint8, &.{ 2, 1 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = &sc127 },
        });
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_qqmm(&out, axn_op.mlx_arr.?, awn_op.mlx_arr.?, asn_op.mlx_arr.?, opt_g, opt_b, "mxfp4", empty, empty, s));
        const pf = m.mlx_array_data_float32(out).?;
        // Row 0: (-NaN * (1/scale)) -> qs_fmt_f32_to_e2m1(NaN) == 0x7 -> +6.0 matching MLX.
        try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, 6.0))), @as(u32, @bitCast(pf[0])));
        // Row 1 (D14): promoted green in PR 1a — elem qs_qq_groups uses qs_fmt_choose_e8m0 -> 2048.0 matching MLX.
        try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, 2048.0))), @as(u32, @bitCast(pf[2])));
    }
    try case.finish();
}

test "gpu: #922 PR R K02/K03/K06/K05 red-first: argsort +-0/subnormals and argmax NaN order" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    var mctx = try qs.Context.init(std.testing.allocator);
    defer mctx.deinit();
    var mcase = try test_operands.Case.init(&mctx, std.testing.allocator, .{ .seed = 0x9220_0002 });
    defer mcase.deinit();

    // K02/K03: stock MLX 0.33.0 argsort([+0.0, -0.0]) = [0, 1]; current qs_float_to_sort_key gives [1, 0].
    {
        const z = [_]f32{ 0.0, @bitCast(@as(u32, 0x8000_0000)) };
        const a_op = try mcase.mlxInput("z", .float32, &.{2}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &z },
        });
        var idx = m.mlx_array_new();
        defer _ = m.mlx_array_free(idx);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argsort_axis(&idx, a_op.mlx_arr.?, 0, s));
        const p = m.mlx_array_data_uint32(idx).?;
        try expectKnownRedSlice(u32, &.{ 0, 1 }, &.{ 1, 0 }, p[0..2]);
    }
    // K02/K03 subnormals: stock MLX 0.33.0 argsort([+sub, -sub, +0, -0]) = [0, 1, 2, 3];
    // current qs_float_to_sort_key sorts -sub < -0 < +0 < +sub = [1, 3, 2, 0].
    {
        const sub = [_]f32{
            @bitCast(@as(u32, 0x0000_0001)),
            @bitCast(@as(u32, 0x8000_0001)),
            @bitCast(@as(u32, 0x0000_0000)),
            @bitCast(@as(u32, 0x8000_0000)),
        };
        const a_op = try mcase.mlxInput("sub", .float32, &.{4}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &sub },
        });
        var idx = m.mlx_array_new();
        defer _ = m.mlx_array_free(idx);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argsort_axis(&idx, a_op.mlx_arr.?, 0, s));
        const p = m.mlx_array_data_uint32(idx).?;
        try expectKnownRedSlice(u32, &.{ 0, 1, 2, 3 }, &.{ 1, 3, 2, 0 }, p[0..4]);
    }

    // K06: stock MLX 0.33.0 argmax picks first NaN ([1, NaN, 2] -> 1; [NaN, 1, 2] -> 0; [1, 2, NaN] -> 2).
    // Current qs_argmax_axis_f32 ignores non-leading NaNs ([1, NaN, 2] -> 2, [1, 2, NaN] -> 1).
    const qnan: f32 = @bitCast(@as(u32, 0x7FC0_0000));
    const am_cases = [_]struct { vals: [3]f32, want_mlx: u32, observed_red: ?u32 }{
        .{ .vals = .{ 1.0, qnan, 2.0 }, .want_mlx = 1, .observed_red = 2 },
        .{ .vals = .{ qnan, 1.0, 2.0 }, .want_mlx = 0, .observed_red = null },
        .{ .vals = .{ 1.0, 2.0, qnan }, .want_mlx = 2, .observed_red = 1 },
    };
    for (am_cases) |tc| {
        const a_op = try mcase.mlxInput("am", .float32, &.{3}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &tc.vals },
        });
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argmax_axis(&out, a_op.mlx_arr.?, 0, false, s));
        const p = m.mlx_array_data_uint32(out).?;
        if (tc.observed_red) |obs| {
            try expectKnownRed(u32, tc.want_mlx, obs, p[0]);
        } else {
            try std.testing.expectEqual(tc.want_mlx, p[0]);
        }
    }
    try mcase.finish();

    // K05 (PD7): qs.ext.llm.greedyArgmax on [1, NaN, 2] currently returns 2; MLX order picks 1 (first NaN).
    {
        var ctx = try qs.Context.init(std.testing.allocator);
        defer ctx.deinit();
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x9220_0005 });
        defer case.deinit();
        const d = try case.dims(.{ .B = 2, .V = 3 });
        const logits_lit = [_]f32{ 1.0, qnan, 2.0, qnan, 1.0, 2.0 };
        const logits_op = try case.input("logits", .float32, &.{ d.B, d.V }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &logits_lit },
        });
        const ids_op = try case.output("ids", .int32, &.{d.B}, .{ .layout = .packed_no_contract });
        const vals_op = try case.output("vals", .float32, &.{d.B}, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.greedyArgmax(ctx.dev, &ctx.pipelines, &enc, logits_op.tensor, ids_op.tensor, vals_op.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        const got_ids = try ids_op.logical(i32);
        try expectKnownRed(i32, 1, 2, got_ids[0]);
        try ids_op.expectEqual(i32, &.{ 2, 0 });
        try vals_op.expectEqual(f32, &.{ 2.0, qnan });
        try case.finish();
    }
}

test "gpu: #922 PR R A04/A01/A02/A11 red-first: sigmoid f16/strided-f32, SwiGLU, and GeGLU vs stock MLX 0.33.0" {
    // Paravirtual GPUs exhibit 2-ULP hardware transcendental drift on metal::exp(-14.0)
    // (0x355F3626 vs M5 native 0x355F3628). Owning issue: #922 (PR 3). Listed in
    // scripts/abi/parity-host-dependent.tsv (kind=gpu_test).
    {
        var dev = qs.Device.initBackend(.metal) catch |err| return handleMissingDevice(err);
        defer dev.deinit();
        try common.requireRecordedHostFamily(
            dev.info,
            "gpu_tests.codec_edge_red.test.gpu: #922 PR R A04/A01/A02/A11 red-first: sigmoid f16/strided-f32, SwiGLU, and GeGLU vs stock MLX 0.33.0",
        );
    }

    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    var mctx = try qs.Context.init(std.testing.allocator);
    defer mctx.deinit();
    var mcase = try test_operands.Case.init(&mctx, std.testing.allocator, .{ .seed = 0x9220_00A4 });
    defer mcase.deinit();

    // A04 part 1: mlx_sigmoid on the 5 exact f16 kill inputs from Step 0 P5.
    {
        const in_f16 = [_]u16{ 0x9600, 0x9B00, 0xA0C0, 0xA1C0, 0xB13F };
        const want_mlx = [_]u16{ 0x37FF, 0x37FD, 0x37F7, 0x37F4, 0x3759 };
        const obs_red = [_]u16{ 0x37FE, 0x37FC, 0x37F6, 0x37F5, 0x3758 };
        const a_op = try mcase.mlxInput("sig_f16", .float16, &.{5}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &in_f16 },
        });
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sigmoid(&out, a_op.mlx_arr.?, s));
        const p = m.mlx_array_data_float16(out).?;
        for (0..5) |i| {
            try expectKnownRed(u16, want_mlx[i], obs_red[i], @as(u16, @bitCast(p[i])));
        }
    }

    // A04 part 2: strided f32 mlx_sigmoid(-14.0) routes to elem op 17 qs_safe_sigmoid (0x355F3628 vs MLX 0x355F362B).
    {
        const mat = [_]f32{ -14.0, -13.72, -13.44, -13.23 };
        const a_op = try mcase.mlxInput("sig_f32", .float32, &.{ 2, 2 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &mat },
        });
        var tr = m.mlx_array_new();
        defer _ = m.mlx_array_free(tr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&tr, a_op.mlx_arr.?, s));
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sigmoid(&out, tr, s));
        const p = m.mlx_array_data_float32(out).?;
        // A04 part 2: strided f32 mlx_sigmoid(-14.0) routes to elem op 17 qs_safe_sigmoid (0x355f3628 vs MLX 0x355f362b).
        try expectKnownRed(u32, 0x355F_362B, 0x355F_3628, @as(u32, @bitCast(p[0])));
    }
    try mcase.finish();

    // A01 (llm.fusedSwiglu), A02 (ops.elemwiseBroadcast .silu_mul), A11 (llm.fusedGeglu):
    {
        var ctx = try qs.Context.init(std.testing.allocator);
        defer ctx.deinit();
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x9220_00A1 });
        defer case.deinit();

        const d = try case.dims(.{ .B = 2, .INTER = 4 });
        const g_f32 = [_]f32{ -100.0, -85.0, -10.5, 10.5, -88.7, -20.5, 20.5, -80.0 };
        const u_f32 = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };

        // A02: ops.elemwiseBroadcast(.silu_mul) f32 at g=-100 (MLX -0.0) and g=-85 (MLX 0x855bd723).
        const a_f32_op = try case.input("silu_a", .float32, &.{ d.B, d.INTER }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &g_f32 },
        });
        const b_f32_op = try case.input("silu_b", .float32, &.{ d.B, d.INTER }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &u_f32 },
        });
        const silu_f32_out = try case.output("silu_f32_out", .float32, &.{ d.B, d.INTER }, .{ .layout = .packed_no_contract });

        // A01 & A11: fusedSwiglu and fusedGeglu (bf16 [B, 2*INTER] -> [B, INTER]).
        const gu_bf16 = [_]u16{
            qs.f32ToBf16(-100.0), qs.f32ToBf16(-85.0), 0x3F01,             0x3F02,
            qs.f32ToBf16(1.0),    qs.f32ToBf16(1.0),   qs.f32ToBf16(1.0),  qs.f32ToBf16(1.0),
            qs.f32ToBf16(-88.7),  0x3F07,              qs.f32ToBf16(20.5), qs.f32ToBf16(-80.0),
            qs.f32ToBf16(1.0),    qs.f32ToBf16(1.0),   qs.f32ToBf16(1.0),  qs.f32ToBf16(1.0),
        };
        const gu_op = try case.input("gu_bf16", .bfloat16, &.{ d.B, @intCast(2 * d.INTER) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &gu_bf16 },
        });
        const swi_out = try case.output("swiglu_bf16", .bfloat16, &.{ d.B, d.INTER }, .{ .layout = .packed_no_contract });
        const geg_out = try case.output("geglu_bf16", .bfloat16, &.{ d.B, d.INTER }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_f32_op.tensor, b_f32_op.tensor, silu_f32_out.tensor, .silu_mul);
        try qs.ext.llm.fusedSwiglu(ctx.dev, &ctx.pipelines, &enc, gu_op.tensor, swi_out.tensor);
        try qs.ext.llm.fusedGeglu(ctx.dev, &ctx.pipelines, &enc, gu_op.tensor, geg_out.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        const got_a02 = try silu_f32_out.logical(f32);
        // A02: g=-100 -> MLX -0.0 (0x80000000), today +0.0 (0x00000000); g=-85 -> MLX 0x855bd723, today +0.0.
        try expectKnownRed(u32, 0x8000_0000, 0x0000_0000, @as(u32, @bitCast(got_a02[0])));
        try expectKnownRed(u32, 0x855B_D723, 0x0000_0000, @as(u32, @bitCast(got_a02[1])));
        try silu_f32_out.checkPads();
        silu_f32_out.checked = true;

        const got_a01 = try swi_out.logical(u16);
        // A01: bf16 g=-100 -> MLX -0.0 (0x8000), today +0.0 (0x0000); bf16 g=-85 -> MLX 0x855c (normal), today +0.0.
        try expectKnownRed(u16, 0x8000, 0x0000, got_a01[0]);
        try expectKnownRed(u16, 0x855C, 0x0000, got_a01[1]);
        try swi_out.checkPads();
        swi_out.checked = true;

        const got_a11 = try geg_out.logical(u16);
        // A11: normal-range bf16 inputs where stock MLX 0.33.0 gelu_approx (per-op bf16 rounding,
        // activations.py:191-194) diverges from llm fused_geglu (fp32 single-round):
        // 0x3F01 -> MLX 0x3EB2 (llm 0x3EB3), 0x3F02 -> MLX 0x3EB5 (llm 0x3EB4), 0x3F07 -> MLX 0x3EBE (llm 0x3EBD).
        try expectKnownRed(u16, 0x3EB2, 0x3EB3, got_a11[2]);
        try expectKnownRed(u16, 0x3EB5, 0x3EB4, got_a11[3]);
        try expectKnownRed(u16, 0x3EBE, 0x3EBD, got_a11[5]);
        try geg_out.checkPads();
        geg_out.checked = true;

        try case.finish();
    }
}

test "gpu: #922 PR 1a D12: nax_int8 MXFP4 e8m0=254 refused at weight admission (PD5) and raw kernel yields +inf" {
    const kg_nax_int8 = @import("quickgroup_nax_int8");
    const disp = kg_nax_int8.dispatch;
    const g = kg_nax_int8.graphs;
    const fusion_gen = @import("qs_fusion_generated");

    const M: usize = 8;
    const N: usize = 16;
    const K: usize = 64;
    const NB: usize = 2;
    const packed_bytes = N * NB * 17;

    var wp_host: [16 * 2 * 17]u8 = @splat(0);
    for (0..N) |ni| {
        for (0..NB) |grp| {
            const off = (ni * NB + grp) * 17;
            wp_host[off + 0] = 0x07; // nibble 0 = +6.0
            wp_host[off + 16] = 254; // e8m0 = 254 -> 6.0 * 2^127 = +inf on MLX and CPU twin
        }
    }

    // 1. Non-NAX host/admission gate (runs on both Lane A and Lane B):
    //    both 17B interleaved blocks and zero-copy split scales refuse e8m0 == 254.
    try std.testing.expectError(error.UnsupportedMxfp4Scale254, disp.admitMxfp4Blocks(&wp_host));
    const bad_scales = [_]u8{ 0, 1, 127, 254, 255 };
    try std.testing.expectError(error.UnsupportedMxfp4Scale254, disp.admitMxfp4Scales(&bad_scales));

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!try common.checkOptionalNaxSection(ctx.dev.info, "#922 PR 1a D12 nax_int8 MXFP4 e8m0=254 GPU check")) return;

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x9220_00D2 });
    defer case.deinit();

    const d = try case.dims(.{ .M = M, .N = N, .K = K, .NB = NB });
    const x_q = try case.input("x_q", .int8, &.{ d.M, d.K }, .{ .layout = .packed_no_contract });
    for (0..M * K) |i| x_q.rawBytes()[x_q.logicalByteOffset(i)] = 0;
    // Set one nonzero activation in each K-block (k=0 and k=32) so neither block hits 0 * +inf = NaN.
    for (0..M) |mi| {
        x_q.rawBytes()[x_q.logicalByteOffset(mi * K + 0)] = 1;
        x_q.rawBytes()[x_q.logicalByteOffset(mi * K + 32)] = 1;
    }
    const w_p = try case.input("w_packed", .uint8, &.{@intCast(packed_bytes)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u8 = &wp_host },
    });
    const y_out = try case.output("y_out", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });

    var xs_small: [8 * 2]f32 = @splat(@as(f32, @floatCast(std.math.ldexp(@as(f64, 1.0), -120))));
    const x_s_small = try case.input("x_scale_small", .float32, &.{ d.M, d.NB }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = &xs_small },
    });

    // 2. Typed runtime dispatch (`disp.encode`) refuses e8m0 == 254 before launching the kernel.
    {
        var cb_refuse = try ctx.beginCommandBuffer(true);
        var enc_refuse = try cb_refuse.beginCompute();
        try std.testing.expectError(
            error.UnsupportedMxfp4Scale254,
            disp.encode(
                ctx.dev,
                &ctx.pipelines,
                &enc_refuse,
                .{ .int8_g32 = .{ .q = x_q.tensor, .scales = x_s_small.tensor } },
                .{ .mxfp4_g32 = .{ .blocks = w_p.tensor } },
                .none,
                y_out.tensor,
            ),
        );
        enc_refuse.end();
        _ = try cb_refuse.commitAndWait();
    }

    // 3. Even if the raw kernel is invoked directly, `qs_fmt_mxfp4_e8m0_to_sw_x4(254)` returns +inf
    //    instead of finite FLT_MAX (never finite 0x4440).
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_int8_gemm_mxfp4_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_gemm_mxfp4_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_gemm_mxfp4_bf16_metal_math_mode,
    });
    const root = g.graph_nax_int8_gemm_mxfp4_bf16.single;
    const p: g.NaxInt8GemmMxfp4Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x_q.tensor, fusionBufSlot(root, "x_q"));
    try enc.setTensorReadOnly(w_p.tensor, fusionBufSlot(root, "w_packed"));
    try enc.setTensorReadOnly(x_s_small.tensor, fusionBufSlot(root, "x_scale"));
    try enc.setTensor(y_out.tensor, fusionBufSlot(root, "y_out"));
    try enc.setValue(g.NaxInt8GemmMxfp4Bf16Params, &p, fusionParamsSlot(root));
    try enc.dispatchThreadgroups(.{ @intCast((N + 63) / 64), @intCast((M + 31) / 32), 1 }, .{ 128, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();

    const got = try y_out.logical(u16);
    try std.testing.expectEqual(@as(u16, 0x7F80), got[0]);
    try y_out.checkPads();
    y_out.checked = true;
    try case.finish();
}
