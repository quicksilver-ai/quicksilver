// SPDX-License-Identifier: Apache-2.0
//! GPU verification tests for MXFP8 / MXFP4 / NVFP4 NAX kernels (`quickgroup-nax`),
//! `qsRowQmv`, `qsGemmNtWiden`, `qsAllocUninit`, and `qsArrayAllocUninitialized`.

const std = @import("std");
const qs = @import("quicksilver");
const qf = @import("quickformats");
const test_operands = @import("qs_test_operands");
const common = @import("common.zig");
const f32ToBf16 = qs.f32ToBf16;
const bf16ToF32 = qs.bf16ToF32;

test "gpu: mxfp8/mxfp4/nvfp4 quantize, dequantize, QMV, NAX QMM (transpose=true and false) parity" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_9101 });
    defer case.deinit();

    const d = try case.dims(.{ .K = 128, .N = 64, .M_qmv = 4, .M_nax = 32 });
    const K: usize = @intCast(d.K);
    const N: usize = @intCast(d.N);
    const M_qmv: usize = @intCast(d.M_qmv);
    const M_nax: usize = @intCast(d.M_nax);

    var w_host: [64 * 128]u16 = undefined;
    for (0..N) |ni| {
        for (0..K) |ki| {
            const v: f32 = @sin(@as(f32, @floatFromInt(ni * 13 + ki * 7)) * 0.03) * 0.5;
            w_host[ni * K + ki] = f32ToBf16(v);
        }
    }
    var x_qmv_host: [4 * 128]u16 = undefined;
    for (&x_qmv_host, 0..) |*dst, i| {
        dst.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i * 11 + 3)) * 0.02) * 0.5);
    }
    var x_nax_host: [32 * 128]u16 = undefined;
    for (&x_nax_host, 0..) |*dst, i| {
        dst.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i * 5 + 1)) * 0.015) * 0.5);
    }
    var x_nt_host: [4 * 64]u16 = undefined;
    for (&x_nt_host, 0..) |*dst, i| {
        dst.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i * 7 + 2)) * 0.025) * 0.5);
    }

    const w_bf_op = try case.mlxInput("w_bf", .bfloat16, &.{ d.N, d.K }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = &w_host },
    });
    const x_qmv_op = try case.mlxInput("x_qmv", .bfloat16, &.{ d.M_qmv, d.K }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = &x_qmv_host },
    });
    const x_nax_op = try case.mlxInput("x_nax", .bfloat16, &.{ d.M_nax, d.K }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = &x_nax_host },
    });
    const x_nt_op = try case.mlxInput("x_nt", .bfloat16, &.{ d.M_qmv, d.N }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = &x_nt_host },
    });
    const w_bf = w_bf_op.mlx_arr.?;
    const x_qmv = x_qmv_op.mlx_arr.?;
    const x_nax = x_nax_op.mlx_arr.?;
    const x_nt = x_nt_op.mlx_arr.?;

    const Case = struct { mode: [*:0]const u8, gsz: c_int, bits: c_int, tol: f32 };
    const cases = [_]Case{
        .{ .mode = "mxfp8", .gsz = 32, .bits = 8, .tol = 0.05 },
        .{ .mode = "mxfp4", .gsz = 32, .bits = 4, .tol = 0.08 },
        .{ .mode = "nvfp4", .gsz = 16, .bits = 4, .tol = 0.08 },
    };

    for (cases) |tc| {
        var qvec = m.mlx_vector_array_new();
        defer if (qvec.ctx != null) {
            _ = m.mlx_vector_array_free(qvec);
        };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(
            &qvec,
            w_bf,
            m.mlx_optional_int.some(tc.gsz),
            m.mlx_optional_int.some(tc.bits),
            tc.mode,
            .{ .ctx = null },
            gs,
        ));
        try std.testing.expectEqual(@as(usize, 2), m.mlx_vector_array_size(qvec));

        var wq = m.mlx_array_new();
        defer _ = m.mlx_array_free(wq);
        var sc = m.mlx_array_new();
        defer _ = m.mlx_array_free(sc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq, qvec, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc, qvec, 1));

        // Dequantize reference.
        var w_deq = m.mlx_array_new();
        defer _ = m.mlx_array_free(w_deq);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_dequantize(
            &w_deq,
            wq,
            sc,
            .{ .ctx = null },
            m.mlx_optional_int.some(tc.gsz),
            m.mlx_optional_int.some(tc.bits),
            tc.mode,
            .{ .ctx = null },
            m.mlx_optional_dtype.some(.bfloat16),
            gs,
        ));
        var w_deq_t = m.mlx_array_new();
        defer _ = m.mlx_array_free(w_deq_t);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&w_deq_t, w_deq, -1, -2, gs));

        // 1. M=4 multi-row QMV (transpose=true) vs reference matmul.
        var y_qmv = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_qmv);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(
            &y_qmv,
            x_qmv,
            wq,
            sc,
            .{ .ctx = null },
            true,
            m.mlx_optional_int.some(tc.gsz),
            m.mlx_optional_int.some(tc.bits),
            tc.mode,
            gs,
        ));
        var y_qmv_ref = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_qmv_ref);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&y_qmv_ref, x_qmv, w_deq_t, gs));

        // 2. M=32 NAX QMM (transpose=true) vs reference matmul.
        var y_nax = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_nax);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(
            &y_nax,
            x_nax,
            wq,
            sc,
            .{ .ctx = null },
            true,
            m.mlx_optional_int.some(tc.gsz),
            m.mlx_optional_int.some(tc.bits),
            tc.mode,
            gs,
        ));
        var y_nax_ref = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_nax_ref);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&y_nax_ref, x_nax, w_deq_t, gs));

        // 3. Non-transposed QMM (transpose=false): [M_qmv, N] @ dequant([N, K]) -> [M_qmv, K].
        var y_nt = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_nt);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(
            &y_nt,
            x_nt,
            wq,
            sc,
            .{ .ctx = null },
            false,
            m.mlx_optional_int.some(tc.gsz),
            m.mlx_optional_int.some(tc.bits),
            tc.mode,
            gs,
        ));
        var y_nt_ref = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_nt_ref);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&y_nt_ref, x_nt, w_deq, gs));

        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));

        const got_qmv = m.mlx_array_data_bfloat16(y_qmv).?;
        const ref_qmv = m.mlx_array_data_bfloat16(y_qmv_ref).?;
        for (0..M_qmv * N) |i| {
            try std.testing.expectApproxEqAbs(bf16ToF32(ref_qmv[i]), bf16ToF32(got_qmv[i]), tc.tol);
        }

        const got_nax = m.mlx_array_data_bfloat16(y_nax).?;
        const ref_nax = m.mlx_array_data_bfloat16(y_nax_ref).?;
        for (0..M_nax * N) |i| {
            try std.testing.expectApproxEqAbs(bf16ToF32(ref_nax[i]), bf16ToF32(got_nax[i]), tc.tol);
        }

        const got_nt = m.mlx_array_data_bfloat16(y_nt).?;
        const ref_nt = m.mlx_array_data_bfloat16(y_nt_ref).?;
        for (0..M_qmv * K) |i| {
            try std.testing.expectEqual(ref_nt[i], got_nt[i]);
        }
    }
    try case.finish();
}

test "gpu: mxfp4 gather_qmm, qsRowQmv, qsGemmNtWiden, and uninit alloc parity" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_9102 });
    defer case.deinit();

    const d = try case.dimsAllow(.{ .E = 4, .N = 32, .K = 64, .B = 2, .S = 1 }, .{ .one = &.{.S} });
    const N: usize = @intCast(d.N);
    const K: usize = @intCast(d.K);

    var w_host: [4 * 32 * 64]u16 = undefined;
    for (&w_host, 0..) |*dst, i| {
        dst.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i * 17 + 5)) * 0.02) * 0.4);
    }
    const w_bf_op = try case.mlxInput("w_bf", .bfloat16, &.{ d.E, d.N, d.K }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = &w_host },
    });
    const w_bf = w_bf_op.mlx_arr.?;

    var qvec = m.mlx_vector_array_new();
    defer if (qvec.ctx != null) {
        _ = m.mlx_vector_array_free(qvec);
    };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(
        &qvec,
        w_bf,
        m.mlx_optional_int.some(32),
        m.mlx_optional_int.some(4),
        "mxfp4",
        .{ .ctx = null },
        gs,
    ));
    var wq = m.mlx_array_new();
    defer _ = m.mlx_array_free(wq);
    var sc = m.mlx_array_new();
    defer _ = m.mlx_array_free(sc);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq, qvec, 0));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc, qvec, 1));

    var x_host: [2 * 64]u16 = undefined;
    for (&x_host, 0..) |*dst, i| {
        dst.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i * 9 + 1)) * 0.03) * 0.5);
    }
    const x_arr_op = try case.mlxInput("x_arr", .bfloat16, &.{ d.B, d.S, d.K }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = &x_host },
    });
    const x_arr = x_arr_op.mlx_arr.?;
    const rhs_vals = [_]u32{ 2, 1 };
    const rhs_idx_op = try case.mlxInput("rhs_idx", .uint32, &.{d.B}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u32 = &rhs_vals },
    });
    const rhs_idx = rhs_idx_op.mlx_arr.?;

    var y_gather = m.mlx_array_new();
    defer _ = m.mlx_array_free(y_gather);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_gather_qmm(
        &y_gather,
        x_arr,
        wq,
        sc,
        .{ .ctx = null },
        .{ .ctx = null },
        rhs_idx,
        true,
        m.mlx_optional_int.some(32),
        m.mlx_optional_int.some(4),
        "mxfp4",
        .{ .ctx = null },
        false,
        gs,
    ));

    var w_deq = m.mlx_array_new();
    defer _ = m.mlx_array_free(w_deq);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_dequantize(
        &w_deq,
        wq,
        sc,
        .{ .ctx = null },
        m.mlx_optional_int.some(32),
        m.mlx_optional_int.some(4),
        "mxfp4",
        .{ .ctx = null },
        m.mlx_optional_dtype.some(.bfloat16),
        gs,
    ));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));

    const got_g = m.mlx_array_data_bfloat16(y_gather).?;
    const wd_p = m.mlx_array_data_bfloat16(w_deq).?;
    for (0..2) |bi| {
        const exp_id: usize = rhs_vals[bi];
        for (0..N) |ni| {
            var acc: f32 = 0;
            for (0..K) |ki| {
                acc += bf16ToF32(x_host[bi * K + ki]) * bf16ToF32(wd_p[(exp_id * N + ni) * K + ki]);
            }
            try std.testing.expectApproxEqAbs(acc, bf16ToF32(got_g[bi * N + ni]), 0.08);
        }
    }

    // `qsGemmNtWiden`: [2, K] @ [N, K]^T -> [2, N] f32.
    const a_arr_op = try case.mlxInput("a_arr", .bfloat16, &.{ d.B, d.K }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = &x_host },
    });
    const a_arr = a_arr_op.mlx_arr.?;
    const b_arr_op = try case.mlxInput("b_arr", .bfloat16, &.{ d.N, d.K }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = w_host[0 .. N * K] },
    });
    const b_arr = b_arr_op.mlx_arr.?;

    var y_widen = m.mlx_array_new();
    defer _ = m.mlx_array_free(y_widen);
    try std.testing.expectEqual(@as(c_int, 0), m.qsGemmNtWiden(&y_widen, a_arr, b_arr, 0, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const yw_p = m.mlx_array_data_float32(y_widen).?;
    for (0..2) |mi| {
        for (0..N) |ni| {
            var acc: f32 = 0;
            for (0..K) |ki| {
                acc += bf16ToF32(x_host[mi * K + ki]) * bf16ToF32(w_host[ni * K + ki]);
            }
            try std.testing.expectApproxEqAbs(acc, yw_p[mi * N + ni], 0.02);
        }
    }

    // `qsRowQmv` on MXFP8.
    var q8vec = m.mlx_vector_array_new();
    defer if (q8vec.ctx != null) {
        _ = m.mlx_vector_array_free(q8vec);
    };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(
        &q8vec,
        b_arr,
        m.mlx_optional_int.some(32),
        m.mlx_optional_int.some(8),
        "mxfp8",
        .{ .ctx = null },
        gs,
    ));
    var w8 = m.mlx_array_new();
    defer _ = m.mlx_array_free(w8);
    var s8 = m.mlx_array_new();
    defer _ = m.mlx_array_free(s8);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&w8, q8vec, 0));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&s8, q8vec, 1));
    var y_rqmv = m.mlx_array_new();
    defer _ = m.mlx_array_free(y_rqmv);
    try std.testing.expectEqual(@as(c_int, 0), m.qsRowQmv(&y_rqmv, a_arr, w8, s8, .{ .ctx = null }, 32, 8, "mxfp8", gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const yr_p = m.mlx_array_data_bfloat16(y_rqmv).?;
    for (0..2) |mi| {
        for (0..N) |ni| {
            try std.testing.expectApproxEqAbs(yw_p[mi * N + ni], bf16ToF32(yr_p[mi * N + ni]), 0.10);
        }
    }

    // `qsAllocUninit` & `qsArrayAllocUninitialized`.
    const u_sh = [_]c_int{ 4, 16 };
    var uninit_a = m.mlx_array_new();
    defer _ = m.mlx_array_free(uninit_a);
    try std.testing.expectEqual(@as(c_int, 0), m.qsAllocUninit(&uninit_a, &u_sh, 2, .float32));
    try std.testing.expectEqual(@as(usize, 64), m.mlx_array_size(uninit_a));

    const uninit_b = m.qsArrayAllocUninitialized(&u_sh, 2, .float32);
    defer _ = m.mlx_array_free(uninit_b);
    try std.testing.expect(uninit_b.ctx != null);
    const uninit_b_ptr: [*]f32 = @constCast(m.mlx_array_data_float32(uninit_b).?);
    uninit_b_ptr[0] = 7.5;
    try std.testing.expectEqual(@as(f32, 7.5), m.mlx_array_data_float32(uninit_b).?[0]);
    try case.finish();
}


fn dequantMxfpRow(mode: qs.mlx_mxfp.Mode, w_row_u32: []const u32, s_row: []const u8, gscale: f32, dst: []f32) void {
    @setRuntimeSafety(false);
    const K = dst.len;
    const gs: usize = mode.groupSize();
    const ng = K / gs;
    switch (mode) {
        .mxfp8 => {
            for (0..ng) |g| {
                const sc = qf.codecs.common.decodeE8M0(s_row[g]);
                const base = g * 32;
                for (0..8) |wi| {
                    const word = w_row_u32[g * 8 + wi];
                    inline for (0..4) |bi| {
                        const byte: u8 = @truncate(word >> @as(u5, @intCast(bi * 8)));
                        dst[base + wi * 4 + bi] = qf.codecs.float_fp8.decodeFp8E4M3(byte) * sc;
                    }
                }
            }
        },
        .mxfp4 => {
            for (0..ng) |g| {
                const sc = qf.codecs.common.decodeE8M0(s_row[g]);
                const base = g * 32;
                for (0..4) |wi| {
                    const word = w_row_u32[g * 4 + wi];
                    inline for (0..8) |ni| {
                        const nib: usize = @intCast((word >> @as(u5, @intCast(ni * 4))) & 0xF);
                        dst[base + wi * 8 + ni] = qf.codecs.ocp_mx.E2M1_LUT[nib] * sc;
                    }
                }
            }
        },
        .nvfp4 => {
            for (0..ng) |g| {
                const sc = qf.codecs.float_fp8.decodeFp8E4M3(s_row[g]) * gscale;
                const base = g * 16;
                for (0..2) |wi| {
                    const word = w_row_u32[g * 2 + wi];
                    inline for (0..8) |ni| {
                        const nib: usize = @intCast((word >> @as(u5, @intCast(ni * 4))) & 0xF);
                        dst[base + wi * 8 + ni] = qf.codecs.ocp_mx.E2M1_LUT[nib] * sc;
                    }
                }
            }
        },
    }
}

fn fillValidMxfpWeights(mode: qs.mlx_mxfp.Mode, w_out: []u32, s_out: []u8, seed: u64) void {
    var rng = test_operands.Rng.init(seed);
    switch (mode) {
        .mxfp8 => {
            for (w_out) |*w| {
                var word: u32 = 0;
                for (0..4) |bi| {
                    // Finite non-NaN E4M3FN byte in moderate exponent range.
                    const sign: u8 = @intCast((rng.nextU64() & 1) << 7);
                    const exp: u8 = @intCast((3 + (rng.nextU64() % 6)) << 3);
                    const man: u8 = @intCast(rng.nextU64() & 7);
                    word |= @as(u32, sign | exp | man) << @intCast(bi * 8);
                }
                w.* = word;
            }
            for (s_out) |*s| s.* = @intCast(123 + (rng.nextU64() % 6));
        },
        .mxfp4 => {
            for (w_out) |*w| w.* = @truncate(rng.nextU64());
            for (s_out) |*s| s.* = @intCast(123 + (rng.nextU64() % 6));
        },
        .nvfp4 => {
            for (w_out) |*w| w.* = @truncate(rng.nextU64());
            // Positive finite E4M3FN scale bytes in [0.25, 2.0].
            const valid_s = [_]u8{ 0x28, 0x30, 0x34, 0x38, 0x3C, 0x40 };
            for (s_out) |*s| s.* = valid_s[rng.nextU64() % valid_s.len];
        },
    }
}

fn hostRefMxfpMatmul(
    alloc: std.mem.Allocator,
    mode: qs.mlx_mxfp.Mode,
    x_bf16: []const u16,
    w_u32: []const u32,
    scales: []const u8,
    gscale: f32,
    out: []u16,
    floors: []f32,
    B: usize,
    M: usize,
    N: usize,
    K: usize,
) !void {
    @setRuntimeSafety(false);
    const Vec8 = @Vector(8, f32);
    const pack_div: usize = 32 / mode.bits();
    const kw = K / pack_div;
    const ng = K / mode.groupSize();
    const floor_coeff: f64 = 2.0 * @as(f64, test_operands.fp32Gamma(K)) + @as(f64, test_operands.BF16_1ULP_REL);

    const x_f = try alloc.alloc(f32, B * M * K);
    defer alloc.free(x_f);
    for (x_bf16, 0..) |v, i| x_f[i] = bf16ToF32(v);

    const w_row = try alloc.alloc(f32, K);
    defer alloc.free(w_row);
    for (0..B) |b| {
        for (0..N) |n| {
            const bn = b * N + n;
            dequantMxfpRow(mode, w_u32[bn * kw ..][0..kw], scales[bn * ng ..][0..ng], gscale, w_row);
            for (0..M) |m| {
                const xr = x_f[(b * M + m) * K ..][0..K];
                var v_acc: Vec8 = @splat(0.0);
                var v_abs: Vec8 = @splat(0.0);
                var k: usize = 0;
                while (k < K) : (k += 8) {
                    const xv: Vec8 = xr[k..][0..8].*;
                    const wv: Vec8 = w_row[k..][0..8].*;
                    v_acc = @mulAdd(Vec8, xv, wv, v_acc);
                    v_abs += @abs(xv * wv);
                }
                out[(b * M + m) * N + n] = f32ToBf16(@reduce(.Add, v_acc));
                floors[(b * M + m) * N + n] = @floatCast(floor_coeff * @as(f64, @reduce(.Add, v_abs)));
            }
        }
    }
}

test "gpu: #667 quickgroup-nax qs_mxfp all 31 remaining QMV/QMM/gather/affine/widen kernels vs CPU f64" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    try common.requireNax(ctx.dev.info, "#667 quickgroup-nax qs_mxfp");
    const mxfp = qs.mlx_mxfp;

    // 1. All QMV & multi-row QMV kernels:
    //    mxfp4 M=1..8 (8 kernels), mxfp8 M=1..10 (10 kernels), nvfp4 M=3 with & without global_scale (1 kernel).
    const QmvCase = struct { mode: mxfp.Mode, B: u32, M: u32, N: u32, K: u32, use_gs: bool, seed: u64 };
    var qmv_cases: [20]QmvCase = undefined;
    var qi: usize = 0;
    for (1..9) |m_val| {
        const b_val: u32 = if (m_val == 2) 3 else 2;
        qmv_cases[qi] = .{ .mode = .mxfp4, .B = b_val, .M = @intCast(m_val), .N = 37, .K = 64, .use_gs = false, .seed = 0x0667_7000 + qi };
        qi += 1;
    }
    for (1..11) |m_val| {
        const b_val: u32 = if (m_val == 2) 3 else 2;
        qmv_cases[qi] = .{ .mode = .mxfp8, .B = b_val, .M = @intCast(m_val), .N = 37, .K = 64, .use_gs = false, .seed = 0x0667_7000 + qi };
        qi += 1;
    }
    qmv_cases[qi] = .{ .mode = .nvfp4, .B = 2, .M = 3, .N = 37, .K = 64, .use_gs = false, .seed = 0x0667_7020 };
    qi += 1;
    qmv_cases[qi] = .{ .mode = .nvfp4, .B = 2, .M = 3, .N = 37, .K = 64, .use_gs = true, .seed = 0x0667_7021 };
    qi += 1;

    for (qmv_cases[0..qi]) |qc| {
        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = qc.seed });
        defer case.deinit();
        const BMNK = struct { B: i32, M: i32, N: i32, K: i32 };
        const bmnk: BMNK = .{ .B = @intCast(qc.B), .M = @intCast(qc.M), .N = @intCast(qc.N), .K = @intCast(qc.K) };
        const d = if (qc.M == 1)
            try case.dimsAllow(bmnk, .{ .one = &.{.M} })
        else
            try case.dims(bmnk);

        const B: usize = qc.B;
        const M: usize = qc.M;
        const N: usize = qc.N;
        const K: usize = qc.K;
        const kw: usize = K / (32 / qc.mode.bits());
        const ng: usize = K / qc.mode.groupSize();

        const w_h = try alloc.alloc(u32, B * N * kw);
        defer alloc.free(w_h);
        const s_h = try alloc.alloc(u8, B * N * ng);
        defer alloc.free(s_h);
        fillValidMxfpWeights(qc.mode, w_h, s_h, qc.seed ^ 0xA5A5);

        const x_op = try case.input("x", .bfloat16, &.{ d.B, d.M, d.K }, .{ .layout = .packed_no_contract });
        const w_op = try case.input("w", .uint32, &.{ d.B, d.N, @intCast(kw) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = w_h },
        });
        const s_op = try case.input("s", .uint8, &.{ d.B, d.N, @intCast(ng) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = s_h },
        });
        const gs_vals = [_]f32{ 1344.0, 1344.0, 1344.0, 1344.0 }; // 1344 / (448*6) = 0.5 exact
        const gs_op_opt = if (qc.use_gs) try case.input("gs", .float32, &.{4}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &gs_vals },
        }) else null;
        const y1 = try case.output("y1", .bfloat16, &.{ d.B, d.M, d.N }, .{ .layout = .packed_no_contract });
        const y2 = try case.output("y2", .bfloat16, &.{ d.B, d.M, d.N }, .{ .layout = .packed_no_contract });

        for ([_]*test_operands.Operand{ y1, y2 }) |dst| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try mxfp.qmv(ctx.dev, &ctx.pipelines, &enc, qc.mode, x_op.tensor, w_op.tensor, s_op.tensor, if (gs_op_opt) |g| g.tensor else null, dst.tensor, qc.B, qc.M, qc.N, qc.K, .fast_lossless);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try y1.expectSameAs(u16, y2);

        const gsc: f32 = if (qc.use_gs) (gs_vals[0] / (448.0 * 6.0)) else 1.0;
        const want = try alloc.alloc(u16, B * M * N);
        defer alloc.free(want);
        const fl = try alloc.alloc(f32, B * M * N);
        defer alloc.free(fl);
        try hostRefMxfpMatmul(alloc, qc.mode, try x_op.logical(u16), w_h, s_h, gsc, want, fl, B, M, N, K);
        try y1.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
        try y2.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
        try case.finish();
    }

    // 2. All 5 NAX QMM kernels:
    //    qs_mxfp4_qmm_nax, qs_nvfp4_qmm_nax, qs_mxfp8_qmm_nax, qs_mxfp8_qmm_nax_64x128, qs_mxfp8_qmm_nax_128x64_bk64_8sg.
    const QmmNaxCase = struct { mode: mxfp.Mode, M: u32, N: u32, K: u32, use_gs: bool, seed: u64 };
    const nax_cases = [_]QmmNaxCase{
        .{ .mode = .mxfp4, .M = 67, .N = 69, .K = 128, .use_gs = false, .seed = 0x0667_7101 },
        .{ .mode = .nvfp4, .M = 67, .N = 69, .K = 128, .use_gs = true, .seed = 0x0667_7102 },
        .{ .mode = .mxfp8, .M = 35, .N = 69, .K = 128, .use_gs = false, .seed = 0x0667_7103 },
        // t64x128 = ceilDiv(67,64)*ceilDiv(10240,128) = 2*80 = 160 >= 160, M < 128 -> qs_mxfp8_qmm_nax_64x128
        .{ .mode = .mxfp8, .M = 67, .N = 10240, .K = 64, .use_gs = false, .seed = 0x0667_7104 },
        // t128x64 = ceilDiv(131,128)*ceilDiv(7680,64) = 2*120 = 240 >= 240, K%64==0 -> qs_mxfp8_qmm_nax_128x64_bk64_8sg
        .{ .mode = .mxfp8, .M = 131, .N = 7680, .K = 64, .use_gs = false, .seed = 0x0667_7105 },
    };
    for (nax_cases) |nc| {
        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = nc.seed });
        defer case.deinit();
        const d = try case.dims(.{ .M = @as(i32, @intCast(nc.M)), .N = @as(i32, @intCast(nc.N)), .K = @as(i32, @intCast(nc.K)) });
        const M: usize = nc.M;
        const N: usize = nc.N;
        const K: usize = nc.K;
        const kw: usize = K / (32 / nc.mode.bits());
        const ng: usize = K / nc.mode.groupSize();

        const w_h = try alloc.alloc(u32, N * kw);
        defer alloc.free(w_h);
        const s_h = try alloc.alloc(u8, N * ng);
        defer alloc.free(s_h);
        fillValidMxfpWeights(nc.mode, w_h, s_h, nc.seed ^ 0x5A5A);

        const x_op = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{ .layout = .packed_no_contract });
        const w_op = try case.input("w", .uint32, &.{ d.N, @intCast(kw) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = w_h },
        });
        const s_op = try case.input("s", .uint8, &.{ d.N, @intCast(ng) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = s_h },
        });
        const gs_vals = [_]f32{ 1344.0, 1344.0, 1344.0, 1344.0 };
        const gs_op_opt = if (nc.use_gs) try case.input("gs", .float32, &.{4}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &gs_vals },
        }) else null;
        const y1 = try case.output("y1", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
        const y2 = try case.output("y2", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });

        for ([_]*test_operands.Operand{ y1, y2 }) |dst| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try mxfp.qmmNax(ctx.dev, &ctx.pipelines, &enc, nc.mode, x_op.tensor, w_op.tensor, s_op.tensor, if (gs_op_opt) |g| g.tensor else null, dst.tensor, 1, nc.M, nc.N, nc.K, .fast_lossless);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try y1.expectSameAs(u16, y2);

        const gsc: f32 = if (nc.use_gs) (gs_vals[0] / (448.0 * 6.0)) else 1.0;
        const want = try alloc.alloc(u16, M * N);
        defer alloc.free(want);
        const fl = try alloc.alloc(f32, M * N);
        defer alloc.free(fl);
        try hostRefMxfpMatmul(alloc, nc.mode, try x_op.logical(u16), w_h, s_h, gsc, want, fl, 1, M, N, K);
        try y1.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
        try y2.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
        try case.finish();
    }

    // 3. All 3 gather_qmm kernels: qs_gather_qmm_{mxfp4,mxfp8,nvfp4}.
    for ([_]mxfp.Mode{ .mxfp4, .mxfp8, .nvfp4 }, 0..) |mode, mi| {
        const seed: u64 = 0x0667_7200 + mi;
        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = seed });
        defer case.deinit();
        const d = try case.dims(.{ .E = 4, .MB = 3, .R = 2, .N = 37, .K = 64, .LB = 5 });
        const E: usize = @intCast(d.E);
        const MB: usize = @intCast(d.MB);
        const R: usize = @intCast(d.R);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);
        const LB: usize = @intCast(d.LB);
        const kw: usize = K / (32 / mode.bits());
        const ng: usize = K / mode.groupSize();

        const w_h = try alloc.alloc(u32, E * N * kw);
        defer alloc.free(w_h);
        const s_h = try alloc.alloc(u8, E * N * ng);
        defer alloc.free(s_h);
        fillValidMxfpWeights(mode, w_h, s_h, seed ^ 0x33CC);

        const lhs_vals = [_]u32{ 3, 0, 4 };
        const rhs_vals = [_]u32{ 2, 0, 3 };
        const gs_vals = [_]f32{ 1344.0, 2688.0, 672.0, 1344.0 };

        const x_op = try case.input("x", .bfloat16, &.{ d.LB, d.R, d.K }, .{ .layout = .packed_no_contract });
        const w_op = try case.input("w", .uint32, &.{ d.E, d.N, @intCast(kw) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = w_h } });
        const s_op = try case.input("s", .uint8, &.{ d.E, d.N, @intCast(ng) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = s_h } });
        const li_op = try case.input("li", .uint32, &.{d.MB}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &lhs_vals } });
        const ri_op = try case.input("ri", .uint32, &.{d.MB}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &rhs_vals } });
        const gs_op_opt = if (mode == .nvfp4) try case.input("gs", .float32, &.{d.E}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gs_vals } }) else null;
        const y1 = try case.output("y1", .bfloat16, &.{ d.MB, d.R, d.N }, .{ .layout = .packed_no_contract });
        const y2 = try case.output("y2", .bfloat16, &.{ d.MB, d.R, d.N }, .{ .layout = .packed_no_contract });

        const gparams: mxfp.QsMxfpGatherQmmParams = .{
            .M_batch = @intCast(MB),
            .R = @intCast(R),
            .N = @intCast(N),
            .K = @intCast(K),
            .E = @intCast(E),
            .lhs_batches = @intCast(LB),
            .has_lhs_idx = 1,
            .has_rhs_idx = 1,
            .lhs_is_u32 = 1,
            .rhs_is_u32 = 1,
            .io_dtype = .bf16,
            .has_global_scale = if (mode == .nvfp4) 1 else 0,
        };
        for ([_]*test_operands.Operand{ y1, y2 }) |dst| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try mxfp.gatherQmm(ctx.dev, &ctx.pipelines, &enc, mode, x_op.tensor, w_op.tensor, s_op.tensor, li_op.tensor, ri_op.tensor, if (gs_op_opt) |g| g.tensor else null, dst.tensor, gparams, .fast_lossless);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try y1.expectSameAs(u16, y2);

        const xs = try x_op.logical(u16);
        const want = try alloc.alloc(u16, MB * R * N);
        defer alloc.free(want);
        const fl = try alloc.alloc(f32, MB * R * N);
        defer alloc.free(fl);
        const w_row = try alloc.alloc(f32, K);
        defer alloc.free(w_row);
        const floor_coeff: f64 = 2.0 * @as(f64, test_operands.fp32Gamma(K)) + @as(f64, test_operands.BF16_1ULP_REL);
        for (0..MB) |bi| {
            const lb = lhs_vals[bi];
            const e = rhs_vals[bi];
            const gsc: f32 = if (mode == .nvfp4) (gs_vals[e] / (448.0 * 6.0)) else 1.0;
            for (0..N) |n| {
                const en = e * N + n;
                dequantMxfpRow(mode, w_h[en * kw ..][0..kw], s_h[en * ng ..][0..ng], gsc, w_row);
                for (0..R) |r| {
                    var acc: f64 = 0.0;
                    var abs_sum: f64 = 0.0;
                    for (0..K) |k| {
                        const term = @as(f64, bf16ToF32(xs[(lb * R + r) * K + k])) * @as(f64, w_row[k]);
                        acc += term;
                        abs_sum += @abs(term);
                    }
                    want[(bi * R + r) * N + n] = f32ToBf16(@floatCast(acc));
                    fl[(bi * R + r) * N + n] = @floatCast(floor_coeff * abs_sum);
                }
            }
        }
        try y1.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
        try y2.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
        try case.finish();
    }

    // 4. qs_affine_qmv_row_inv (bits=8 affine QMV, B=2, M=3, N=37, K=64, gs=32).
    {
        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x0667_7301 });
        defer case.deinit();
        const d = try case.dims(.{ .B = 2, .M = 3, .N = 37, .K = 64, .GS = 32 });
        const B: usize = @intCast(d.B);
        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);
        const GS: usize = @intCast(d.GS);
        const KW: usize = K / 4;
        const NG: usize = K / GS;

        const sc_h = try alloc.alloc(u16, B * N * NG);
        defer alloc.free(sc_h);
        for (sc_h, 0..) |*v, i| v.* = f32ToBf16(0.005 + 0.002 * @as(f32, @floatFromInt(i % 5)));

        const x_op = try case.input("x", .bfloat16, &.{ d.B, d.M, d.K }, .{ .layout = .packed_no_contract });
        const w_op = try case.input("w", .uint32, &.{ d.B, d.N, @intCast(KW) }, .{ .layout = .packed_no_contract });
        const s_op = try case.input("s", .bfloat16, &.{ d.B, d.N, @intCast(NG) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = sc_h } });
        const b_op = try case.input("b", .bfloat16, &.{ d.B, d.N, @intCast(NG) }, .{ .layout = .packed_no_contract });
        const y1 = try case.output("y1", .bfloat16, &.{ d.B, d.M, d.N }, .{ .layout = .packed_no_contract });
        const y2 = try case.output("y2", .bfloat16, &.{ d.B, d.M, d.N }, .{ .layout = .packed_no_contract });

        for ([_]*test_operands.Operand{ y1, y2 }) |dst| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try mxfp.affineQmvRowInv(ctx.dev, &ctx.pipelines, &enc, x_op.tensor, w_op.tensor, s_op.tensor, b_op.tensor, dst.tensor, @intCast(B), @intCast(M), @intCast(N), @intCast(K), @intCast(GS), .mlx);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try y1.expectSameAs(u16, y2);

        const xs = try x_op.logical(u16);
        const ws = try w_op.logical(u32);
        const ss = try s_op.logical(u16);
        const bs = try b_op.logical(u16);
        const want = try alloc.alloc(u16, B * M * N);
        defer alloc.free(want);
        const fl = try alloc.alloc(f32, B * M * N);
        defer alloc.free(fl);
        const floor_coeff: f64 = 2.0 * @as(f64, test_operands.fp32Gamma(K)) + @as(f64, test_operands.BF16_1ULP_REL);
        for (0..B) |b| {
            for (0..N) |n| {
                const bn = b * N + n;
                for (0..M) |m| {
                    var acc: f64 = 0.0;
                    var abs_sum: f64 = 0.0;
                    for (0..K) |k| {
                        const g = k / GS;
                        const q: u32 = (ws[bn * KW + (k >> 2)] >> @intCast((k & 3) * 8)) & 0xFF;
                        const wv: f64 = @as(f64, @floatFromInt(q)) * @as(f64, bf16ToF32(ss[bn * NG + g])) + @as(f64, bf16ToF32(bs[bn * NG + g]));
                        const term = @as(f64, bf16ToF32(xs[(b * M + m) * K + k])) * wv;
                        acc += term;
                        abs_sum += @abs(term);
                    }
                    want[(b * M + m) * N + n] = f32ToBf16(@floatCast(acc));
                    fl[(b * M + m) * N + n] = @floatCast(floor_coeff * abs_sum);
                }
            }
        }
        try y1.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
        try y2.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
        try case.finish();
    }

    // 5. All 4 remaining gemm_nt_widen kernels: f16, f32, mixed (bf16 x f16), and fallback (bf16 x f32).
    const WidenCase = struct { a_dt: qs.DType, b_dt: qs.DType, kblk: u32, fallback: bool, seed: u64 };
    const widen_cases = [_]WidenCase{
        .{ .a_dt = .float16, .b_dt = .float16, .kblk = 32, .fallback = false, .seed = 0x0667_7401 },
        .{ .a_dt = .float32, .b_dt = .float32, .kblk = 0, .fallback = false, .seed = 0x0667_7402 },
        .{ .a_dt = .bfloat16, .b_dt = .float16, .kblk = 32, .fallback = false, .seed = 0x0667_7403 },
        .{ .a_dt = .bfloat16, .b_dt = .float32, .kblk = 32, .fallback = true, .seed = 0x0667_7404 },
    };
    for (widen_cases) |wc| {
        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = wc.seed });
        defer case.deinit();
        const d = try case.dims(.{ .M = 67, .N = 69, .K = 72 });
        const M: usize = @intCast(d.M);
        const N: usize = @intCast(d.N);
        const K: usize = @intCast(d.K);

        const a_op = try case.input("a", wc.a_dt, &.{ d.M, d.K }, .{ .layout = .packed_no_contract });
        const b_op = try case.input("b", wc.b_dt, &.{ d.N, d.K }, .{ .layout = .packed_no_contract });
        const y1 = try case.output("y1", .float32, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
        const y2 = try case.output("y2", .float32, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });

        for ([_]*test_operands.Operand{ y1, y2 }) |dst| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            if (wc.fallback) {
                try mxfp.gemmNtWidenFallbackForTest(ctx.dev, &ctx.pipelines, &enc, a_op.tensor, b_op.tensor, dst.tensor, @intCast(M), @intCast(N), @intCast(K), wc.kblk, .fast_lossless);
            } else {
                try mxfp.gemmNtWiden(ctx.dev, &ctx.pipelines, &enc, a_op.tensor, b_op.tensor, dst.tensor, @intCast(M), @intCast(N), @intCast(K), wc.kblk, .fast_lossless);
            }
            enc.end();
            _ = try cb.commitAndWait();
        }
        try y1.expectSameAs(f32, y2);

        const a_f = try alloc.alloc(f32, M * K);
        defer alloc.free(a_f);
        switch (wc.a_dt) {
            .float32 => @memcpy(a_f, try a_op.logical(f32)),
            .bfloat16 => for (try a_op.logical(u16), 0..) |v, i| {
                a_f[i] = bf16ToF32(v);
            },
            .float16 => for (try a_op.logical(u16), 0..) |v, i| {
                const h: f16 = @bitCast(v);
                a_f[i] = @floatCast(h);
            },
            else => unreachable,
        }
        const b_f = try alloc.alloc(f32, N * K);
        defer alloc.free(b_f);
        switch (wc.b_dt) {
            .float32 => @memcpy(b_f, try b_op.logical(f32)),
            .bfloat16 => for (try b_op.logical(u16), 0..) |v, i| {
                b_f[i] = bf16ToF32(v);
            },
            .float16 => for (try b_op.logical(u16), 0..) |v, i| {
                const h: f16 = @bitCast(v);
                b_f[i] = @floatCast(h);
            },
            else => unreachable,
        }
        const want = try alloc.alloc(f32, M * N);
        defer alloc.free(want);
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..K) |k| acc += @as(f64, a_f[m * K + k]) * @as(f64, b_f[n * K + k]);
                want[m * N + n] = @floatCast(acc);
            }
        }
        const tol: f32 = 1e-4;
        try y1.expectNear(f32, want, tol, 1e-4);
        try y2.expectNear(f32, want, tol, 1e-4);
        try case.finish();
    }
}

fn runMxfp8QmmNaxE8m0Case(
    ctx: *qs.Context,
    alloc: std.mem.Allocator,
    dev_info: qs.backend.DeviceInfo,
    nax_mode: common.RequireNaxMode,
) !void {
    if (!try common.checkOptionalNaxSectionWithMode(dev_info.supportsNax(), nax_mode, "#922 qs_mxfp8_qmm_nax e8m0=0")) return;
    const mxfp = qs.mlx_mxfp;

    const M: u32 = 16;
    const N: u32 = 256;
    const K: u32 = 64;
    const kw: u32 = K / 4; // 16 u32 words per row (64 FP8 bytes, 2 groups of 32)
    const ng: u32 = K / 32; // 2 MXFP8 groups per row (no unit dim)

    // X[m, 0] = 1.0 (bf16 0x3F80), X[m, 1..63] = +0.0 (0x0000): isolates weight column k=0.
    const x_h = try alloc.alloc(u16, M * K);
    defer alloc.free(x_h);
    @memset(x_h, 0x0000);
    for (0..M) |m| x_h[m * K] = 0x3F80;

    // W[n, 0] = FP8 E4M3 code `n` (0..255), W[n, 1..63] = 0x00 (+0.0).
    const w_h = try alloc.alloc(u32, N * kw);
    defer alloc.free(w_h);
    @memset(w_h, 0);
    for (0..N) |n| w_h[n * kw] = @intCast(n);

    // Test s_code = 0 (FTZ boundary: sc256 bug bypassed DAZ on 2^-127) plus the fold boundaries
    // 1 (first fast-fold), 246 (last fast-fold), 247 (first fallback), 254 (max finite), 255 (NaN).
    const scale_codes = [_]u8{ 0, 1, 246, 247, 254, 255 };
    const s_h = try alloc.alloc(u8, N * ng);
    defer alloc.free(s_h);

    for (scale_codes, 0..) |sc, si| {
        @memset(s_h, sc);
        var case = try test_operands.Case.init(ctx, alloc, .{ .seed = 0x0922_0080 + si });
        defer case.deinit();

        const x_op = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_h },
        });
        const w_op = try case.input("w", .uint32, &.{ @intCast(N), @intCast(kw) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = w_h },
        });
        const s_op = try case.input("s", .uint8, &.{ @intCast(N), @intCast(ng) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = s_h },
        });
        const deq_op = try case.output("deq", .bfloat16, &.{ @intCast(N), @intCast(K) }, .{ .layout = .packed_no_contract });
        const qmv_op = try case.output("qmv", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const nax_op = try case.output("nax", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        // Reference 1: verbatim Stock MLX 0.33.0 `mxfp8_dequantize_bfloat16_t_gs_32_b_8_hgs_0`.
        try mxfp.dequant(ctx.dev, &ctx.pipelines, &enc, .mxfp8, w_op.tensor, s_op.tensor, null, deq_op.tensor, N, K, .mlx);
        // Reference 2: `qs_mxfp8_qmv` (uses single-owner `qs_fmt_e8m0_to_f32`).
        try mxfp.qmv(ctx.dev, &ctx.pipelines, &enc, .mxfp8, x_op.tensor, w_op.tensor, s_op.tensor, null, qmv_op.tensor, 1, M, N, K, .mlx);
        // Under test: `qs_mxfp8_qmm_nax` (`qs_fmt_fp8_e4m3x16_e8m0_to_sm`).
        try mxfp.qmmNax(ctx.dev, &ctx.pipelines, &enc, .mxfp8, x_op.tensor, w_op.tensor, s_op.tensor, null, nax_op.tensor, 1, M, N, K, .mlx);
        enc.end();
        _ = try cb.commitAndWait();

        const deq = try deq_op.logical(u16);
        const want_dot = try alloc.alloc(u16, M * N);
        defer alloc.free(want_dot);

        for (0..N) |n| {
            // Canonicalize -0.0 (0x8000) to +0.0 (0x0000) because dot accumulation adds 63*(0*0)=+0.0.
            const raw_deq = deq[n * K];
            const dot_bits: u16 = if (raw_deq == 0x8000) 0x0000 else raw_deq;
            if (sc == 0) {
                const want_s0: u16 = if (n == 0x7F or n == 0xFF) 0x7FC0 else 0x0000;
                try std.testing.expectEqual(want_s0, dot_bits);
            }
            for (0..M) |m| want_dot[m * N + n] = dot_bits;
        }
        try deq_op.checkPads();
        deq_op.checked = true;
        try qmv_op.expectEqual(u16, want_dot);
        try nax_op.expectEqual(u16, want_dot);
        try case.finish();
    }
}

test "gpu: #922 qs_mxfp8_qmm_nax all 256 FP8 codes at e8m0=0 and scale-fold boundaries match Stock MLX" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();

    // Verify the no-NAX path directly even on NAX-capable hardware: `.optional` returns cleanly
    // with zero allocations/leaks (avoiding Paravirtual's emulated `bfloat(NaN) == 0x7FFF`),
    // while `.required` fails closed with `error.NaxRequired`.
    var non_nax_info = ctx.dev.info;
    non_nax_info.matrix_accel = .none;
    try std.testing.expectError(error.NaxRequired, runMxfp8QmmNaxE8m0Case(&ctx, alloc, non_nax_info, .required));
    try runMxfp8QmmNaxE8m0Case(&ctx, alloc, non_nax_info, .optional);

    try runMxfp8QmmNaxE8m0Case(&ctx, alloc, ctx.dev.info, try common.requireNaxFromEnv());
}

test "gpu: nvfp4 global_scale epilogue (large, tiny, normal) across qmmNax, qmv, gatherQmm" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    const mxfp = qs.mlx_mxfp;
    const has_nax = try common.checkOptionalNaxSection(ctx.dev.info, "nvfp4 global_scale epilogue");

    // 1. Large global_scale (FLT_MAX):
    //    (a) M=65, N=65, K=32: w=+6.0, scale=448.0 (0x7E), x=2^-20.
    //        Early scale fold overflows smB to bf16 +inf (6*448*gsc = FLT_MAX > bf16 max);
    //        post-MMA f32 scaling gives finite ~1.0384594e34 (bf16 0x7800) on both full 64x64 and tail tiles.
    {
        const M: u32 = 65;
        const N: u32 = 65;
        const K: u32 = 32;
        const kw: u32 = K / 8;
        const ng: u32 = K / 16;

        const x_h = try alloc.alloc(u16, M * K);
        defer alloc.free(x_h);
        @memset(x_h, f32ToBf16(std.math.ldexp(@as(f32, 1.0), -20)));
        const w_h = try alloc.alloc(u32, N * kw);
        defer alloc.free(w_h);
        @memset(w_h, 0x7777_7777); // all +6.0 (E2M1 code 0x7)
        const s_h = try alloc.alloc(u8, N * ng);
        defer alloc.free(s_h);
        @memset(s_h, 0x7E); // E4M3 max finite = 448.0
        const gs_vals: [4]f32 = @splat(std.math.floatMax(f32));

        const gsc: f32 = gs_vals[0] / (448.0 * 6.0);
        const acc_unscaled: f32 = @as(f32, @floatFromInt(K)) * bf16ToF32(x_h[0]) * 6.0 * 448.0;
        const want_bits: u16 = f32ToBf16(acc_unscaled * gsc);
        try std.testing.expect(std.math.isFinite(bf16ToF32(want_bits)) and bf16ToF32(want_bits) > 1.0e33);
        const want = try alloc.alloc(u16, M * N);
        defer alloc.free(want);
        @memset(want, want_bits);

        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x1519_0001 });
        defer case.deinit();
        const x_op = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = x_h } });
        const w_op = try case.input("w", .uint32, &.{ @intCast(N), @intCast(kw) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = w_h } });
        const s_op = try case.input("s", .uint8, &.{ @intCast(N), @intCast(ng) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = s_h } });
        const gs_op = try case.input("gs", .float32, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gs_vals } });
        const qmv_op = try case.output("qmv", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const nax_op = if (has_nax)
            try case.output("nax", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract })
        else
            null;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try mxfp.qmv(ctx.dev, &ctx.pipelines, &enc, .nvfp4, x_op.tensor, w_op.tensor, s_op.tensor, gs_op.tensor, qmv_op.tensor, 1, M, N, K, .mlx);
        if (nax_op) |op| {
            try mxfp.qmmNax(ctx.dev, &ctx.pipelines, &enc, .nvfp4, x_op.tensor, w_op.tensor, s_op.tensor, gs_op.tensor, op.tensor, 1, M, N, K, .mlx);
        }
        enc.end();
        _ = try cb.commitAndWait();

        try qmv_op.expectEqual(u16, want);
        if (nax_op) |op| try op.expectEqual(u16, want);
        try case.finish();
    }

    //    (b) Large global_scale (FLT_MAX) with cancelling groups across qmv, gatherQmm, and qmmNax:
    //        K=64 (4 groups of 16), scale=448.0 (0x7E):
    //        g0: x=+1.0, w=+6.0 (+43008); g1: x=+1.0, w=-6.0 (-43008); g2: x=2^-10, w=+6.0 (+42 exact); g3: 0.
    //        Early `* gsc` overflows g0 to +inf and g1 to -inf -> NaN; post-MMA `* gsc` cancels g0+g1 cleanly.
    {
        const M: u32 = 65;
        const N: u32 = 65;
        const K: u32 = 64;
        const kw: u32 = K / 8;
        const ng: u32 = K / 16;

        const x_h = try alloc.alloc(u16, M * K);
        defer alloc.free(x_h);
        @memset(x_h, 0x0000);
        const x_g2 = f32ToBf16(std.math.ldexp(@as(f32, 1.0), -10));
        for (0..M) |m| {
            for (0..32) |k| x_h[m * K + k] = 0x3F80; // +1.0 for g0 and g1
            for (32..48) |k| x_h[m * K + k] = x_g2; // 2^-20 for g2
        }
        const w_h = try alloc.alloc(u32, N * kw);
        defer alloc.free(w_h);
        @memset(w_h, 0);
        for (0..N) |n| {
            w_h[n * kw + 0] = 0x7777_7777; // g0: +6.0
            w_h[n * kw + 1] = 0x7777_7777;
            w_h[n * kw + 2] = 0xFFFF_FFFF; // g1: -6.0
            w_h[n * kw + 3] = 0xFFFF_FFFF;
            w_h[n * kw + 4] = 0x7777_7777; // g2: +6.0
            w_h[n * kw + 5] = 0x7777_7777;
        }
        const s_h = try alloc.alloc(u8, N * ng);
        defer alloc.free(s_h);
        @memset(s_h, 0x7E);
        const gs_vals: [4]f32 = @splat(std.math.floatMax(f32));

        const gsc: f32 = gs_vals[0] / (448.0 * 6.0);
        const acc_unscaled: f32 = 16.0 * bf16ToF32(x_g2) * 6.0 * 448.0;
        const want_bits: u16 = f32ToBf16(acc_unscaled * gsc);
        try std.testing.expect(std.math.isFinite(bf16ToF32(want_bits)) and bf16ToF32(want_bits) > 1.0e33);
        const want = try alloc.alloc(u16, M * N);
        defer alloc.free(want);
        @memset(want, want_bits);

        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x1519_0002 });
        defer case.deinit();
        const x_op = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = x_h } });
        const w_op = try case.input("w", .uint32, &.{ @intCast(N), @intCast(kw) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = w_h } });
        const s_op = try case.input("s", .uint8, &.{ @intCast(N), @intCast(ng) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = s_h } });
        const gs_op = try case.input("gs", .float32, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gs_vals } });
        const qmv_op = try case.output("qmv", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const nax_op = if (has_nax)
            try case.output("nax", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract })
        else
            null;

        // Also test qs_gather_qmm_nvfp4 with E=2, M_batch=2, R=2, N=16, K=64 on the same cancelling groups.
        const gx_op = try case.input("gx", .bfloat16, &.{ 2, 2, @intCast(K) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = x_h[0 .. 4 * K] } });
        const gw_op = try case.input("gw", .uint32, &.{ 2, 16, @intCast(kw) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = w_h[0 .. 32 * kw] } });
        const gs_s_op = try case.input("gs_s", .uint8, &.{ 2, 16, @intCast(ng) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = s_h[0 .. 32 * ng] } });
        const g_out = try case.output("g_out", .bfloat16, &.{ 2, 2, 16 }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try mxfp.qmv(ctx.dev, &ctx.pipelines, &enc, .nvfp4, x_op.tensor, w_op.tensor, s_op.tensor, gs_op.tensor, qmv_op.tensor, 1, M, N, K, .mlx);
        if (nax_op) |op| {
            try mxfp.qmmNax(ctx.dev, &ctx.pipelines, &enc, .nvfp4, x_op.tensor, w_op.tensor, s_op.tensor, gs_op.tensor, op.tensor, 1, M, N, K, .mlx);
        }
        try mxfp.gatherQmm(ctx.dev, &ctx.pipelines, &enc, .nvfp4, gx_op.tensor, gw_op.tensor, gs_s_op.tensor, null, null, gs_op.tensor, g_out.tensor, .{
            .M_batch = 2,
            .R = 2,
            .N = 16,
            .K = K,
            .E = 2,
            .lhs_batches = 2,
            .io_dtype = .bf16,
            .has_lhs_idx = 0,
            .has_rhs_idx = 0,
            .lhs_is_u32 = 1,
            .rhs_is_u32 = 1,
            .has_global_scale = 1,
        }, .mlx);
        enc.end();
        _ = try cb.commitAndWait();

        try qmv_op.expectEqual(u16, want);
        if (nax_op) |op| try op.expectEqual(u16, want);
        try g_out.expectEqual(u16, want[0 .. 4 * 16]);
        try case.finish();
    }

    // 2. Tiny global_scale (2^-110):
    //    scale=0x08 (2^-6, smallest normal E4M3), w=+0.5 (0x1), x=2^60.
    //    Early fold computes sc = 2^-6 * (2^-110 / 2688) ≈ 4.48e-39 < 2^-126 -> FTZ underflow to 0;
    //    post-MMA f32 scaling computes acc = 2^58, then acc * gsc ≈ 8.26e-20 (exact normal bf16).
    {
        const M: u32 = 65;
        const N: u32 = 65;
        const K: u32 = 32;
        const kw: u32 = K / 8;
        const ng: u32 = K / 16;

        const x_h = try alloc.alloc(u16, M * K);
        defer alloc.free(x_h);
        @memset(x_h, f32ToBf16(std.math.ldexp(@as(f32, 1.0), 60)));
        const w_h = try alloc.alloc(u32, N * kw);
        defer alloc.free(w_h);
        @memset(w_h, 0x1111_1111); // all +0.5 (E2M1 code 0x1)
        const s_h = try alloc.alloc(u8, N * ng);
        defer alloc.free(s_h);
        @memset(s_h, 0x08); // E4M3 2^-6 = 0.015625
        const gs_tiny: f32 = std.math.ldexp(@as(f32, 1.0), -110);
        const gs_tiny_e1: f32 = std.math.ldexp(@as(f32, 1.0), -108);
        const gs_vals: [4]f32 = @splat(gs_tiny);
        const gs_gather = [_]f32{ gs_tiny, gs_tiny_e1 };

        const acc_unscaled: f32 = @as(f32, @floatFromInt(K)) * bf16ToF32(x_h[0]) * 0.5 * 0.015625;
        const want_bits0: u16 = f32ToBf16(acc_unscaled * (gs_tiny / (448.0 * 6.0)));
        const want_bits1: u16 = f32ToBf16(acc_unscaled * (gs_tiny_e1 / (448.0 * 6.0)));
        try std.testing.expect(want_bits0 != 0 and want_bits1 != 0 and want_bits0 != want_bits1);

        const want = try alloc.alloc(u16, M * N);
        defer alloc.free(want);
        @memset(want, want_bits0);

        const want_g = try alloc.alloc(u16, 2 * 2 * 16);
        defer alloc.free(want_g);
        @memset(want_g[0..32], want_bits0);
        @memset(want_g[32..64], want_bits1);

        const gw_h = try alloc.alloc(u32, 2 * 16 * kw);
        defer alloc.free(gw_h);
        @memset(gw_h, 0x1111_1111);
        const gsc_s_h = try alloc.alloc(u8, 2 * 16 * ng);
        defer alloc.free(gsc_s_h);
        @memset(gsc_s_h, 0x08);
        const rhs_idx = [_]u32{ 0, 1 };

        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x1519_0003 });
        defer case.deinit();
        const x_op = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = x_h } });
        const w_op = try case.input("w", .uint32, &.{ @intCast(N), @intCast(kw) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = w_h } });
        const s_op = try case.input("s", .uint8, &.{ @intCast(N), @intCast(ng) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = s_h } });
        const gs_op = try case.input("gs", .float32, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gs_vals } });
        const qmv_op = try case.output("qmv", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const nax_op = if (has_nax)
            try case.output("nax", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract })
        else
            null;

        const gx_op = try case.input("gx", .bfloat16, &.{ 2, 2, @intCast(K) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = x_h[0 .. 4 * K] } });
        const gw_op = try case.input("gw", .uint32, &.{ 2, 16, @intCast(kw) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = gw_h } });
        const gs_s_op = try case.input("gs_s", .uint8, &.{ 2, 16, @intCast(ng) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = gsc_s_h } });
        const ri_op = try case.input("ri", .uint32, &.{2}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &rhs_idx } });
        const ggs_op = try case.input("ggs", .float32, &.{2}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gs_gather } });
        const g_out = try case.output("g_out", .bfloat16, &.{ 2, 2, 16 }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try mxfp.qmv(ctx.dev, &ctx.pipelines, &enc, .nvfp4, x_op.tensor, w_op.tensor, s_op.tensor, gs_op.tensor, qmv_op.tensor, 1, M, N, K, .mlx);
        if (nax_op) |op| {
            try mxfp.qmmNax(ctx.dev, &ctx.pipelines, &enc, .nvfp4, x_op.tensor, w_op.tensor, s_op.tensor, gs_op.tensor, op.tensor, 1, M, N, K, .mlx);
        }
        try mxfp.gatherQmm(ctx.dev, &ctx.pipelines, &enc, .nvfp4, gx_op.tensor, gw_op.tensor, gs_s_op.tensor, null, ri_op.tensor, ggs_op.tensor, g_out.tensor, .{
            .M_batch = 2,
            .R = 2,
            .N = 16,
            .K = K,
            .E = 2,
            .lhs_batches = 2,
            .io_dtype = .bf16,
            .has_lhs_idx = 0,
            .has_rhs_idx = 1,
            .lhs_is_u32 = 1,
            .rhs_is_u32 = 1,
            .has_global_scale = 1,
        }, .mlx);
        enc.end();
        _ = try cb.commitAndWait();

        try qmv_op.expectEqual(u16, want);
        if (nax_op) |op| try op.expectEqual(u16, want);
        try g_out.expectEqual(u16, want_g);
        try case.finish();
    }

    // 3. Normal global_scale (10.5f) with mixed weights/scales across both 64x64 and tail tiles.
    {
        const M: u32 = 65;
        const N: u32 = 65;
        const K: u32 = 64;
        const kw: u32 = K / 8;
        const ng: u32 = K / 16;

        const w_h = try alloc.alloc(u32, N * kw);
        defer alloc.free(w_h);
        const s_h = try alloc.alloc(u8, N * ng);
        defer alloc.free(s_h);
        fillValidMxfpWeights(.nvfp4, w_h, s_h, 0x1519_0004);
        const gs_vals: [4]f32 = @splat(10.5);

        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x1519_0004 });
        defer case.deinit();
        const x_op = try case.input("x", .bfloat16, &.{ @intCast(M), @intCast(K) }, .{ .layout = .packed_no_contract });
        const w_op = try case.input("w", .uint32, &.{ @intCast(N), @intCast(kw) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = w_h } });
        const s_op = try case.input("s", .uint8, &.{ @intCast(N), @intCast(ng) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = s_h } });
        const gs_op = try case.input("gs", .float32, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gs_vals } });
        const qmv_op = try case.output("qmv", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract });
        const nax_op = if (has_nax)
            try case.output("nax", .bfloat16, &.{ @intCast(M), @intCast(N) }, .{ .layout = .packed_no_contract })
        else
            null;

        const x_h = try x_op.logical(u16);
        const e2m1_lut = [16]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };
        const ref = try alloc.alloc(f32, M * N);
        defer alloc.free(ref);
        const gsc: f32 = gs_vals[0] / (448.0 * 6.0);
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..ng) |g| {
                    const sc = qf.codecs.float_fp8.decodeFp8E4M3(s_h[n * ng + g]);
                    for (0..16) |j| {
                        const k = g * 16 + j;
                        const word = w_h[n * kw + (k >> 3)];
                        const nib: usize = @intCast((word >> @intCast((k & 7) * 4)) & 0xF);
                        const w_bf = bf16ToF32(f32ToBf16(e2m1_lut[nib] * sc));
                        acc += @as(f64, bf16ToF32(x_h[m * K + k])) * @as(f64, w_bf);
                    }
                }
                ref[m * N + n] = @as(f32, @floatCast(acc)) * gsc;
            }
        }

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try mxfp.qmv(ctx.dev, &ctx.pipelines, &enc, .nvfp4, x_op.tensor, w_op.tensor, s_op.tensor, gs_op.tensor, qmv_op.tensor, 1, M, N, K, .mlx);
        if (nax_op) |op| {
            try mxfp.qmmNax(ctx.dev, &ctx.pipelines, &enc, .nvfp4, x_op.tensor, w_op.tensor, s_op.tensor, gs_op.tensor, op.tensor, 1, M, N, K, .mlx);
        }
        enc.end();
        _ = try cb.commitAndWait();

        const qmv_out = try qmv_op.logical(u16);
        for (0..M * N) |i| {
            const got = bf16ToF32(qmv_out[i]);
            const exp = ref[i];
            const tol = @max(@as(f32, 1e-4), @abs(exp) * 2e-2);
            try std.testing.expect(@abs(got - exp) <= tol);
        }
        try qmv_op.checkPads();
        qmv_op.checked = true;
        if (nax_op) |op| {
            const nax_out = try op.logical(u16);
            for (0..M * N) |i| {
                const got = bf16ToF32(nax_out[i]);
                const exp = ref[i];
                const tol = @max(@as(f32, 1e-4), @abs(exp) * 2e-2);
                try std.testing.expect(@abs(got - exp) <= tol);
            }
            try op.checkPads();
            op.checked = true;
        }
        try case.finish();
    }
}
