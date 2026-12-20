// SPDX-License-Identifier: Apache-2.0
//! GPU verification tests for MXFP8 / MXFP4 / NVFP4 NAX kernels (`quickgroup-nax`),
//! `qsRowQmv`, `qsGemmNtWiden`, `qsAllocUninit`, and `qsArrayAllocUninitialized`.

const std = @import("std");
const qs = @import("quicksilver");
const f32ToBf16 = qs.f32ToBf16;
const bf16ToF32 = qs.bf16ToF32;

test "gpu: mxfp8/mxfp4/nvfp4 quantize, dequantize, QMV, NAX QMM (transpose=true and false) parity" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    const K: usize = 128;
    const N: usize = 64;
    const M_qmv: usize = 4;
    const M_nax: usize = 32;

    var w_host: [N * K]u16 = undefined;
    for (0..N) |ni| {
        for (0..K) |ki| {
            const v: f32 = @sin(@as(f32, @floatFromInt(ni * 13 + ki * 7)) * 0.03) * 0.5;
            w_host[ni * K + ki] = f32ToBf16(v);
        }
    }
    var x_qmv_host: [M_qmv * K]u16 = undefined;
    for (&x_qmv_host, 0..) |*dst, i| {
        dst.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i * 11 + 3)) * 0.02) * 0.5);
    }
    var x_nax_host: [M_nax * K]u16 = undefined;
    for (&x_nax_host, 0..) |*dst, i| {
        dst.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i * 5 + 1)) * 0.015) * 0.5);
    }
    var x_nt_host: [M_qmv * N]u16 = undefined;
    for (&x_nt_host, 0..) |*dst, i| {
        dst.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i * 7 + 2)) * 0.025) * 0.5);
    }

    const w_sh = [_]c_int{ @intCast(N), @intCast(K) };
    const w_bf = m.mlx_array_new_data(&w_host, &w_sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(w_bf);
    const x_qmv_sh = [_]c_int{ @intCast(M_qmv), @intCast(K) };
    const x_qmv = m.mlx_array_new_data(&x_qmv_host, &x_qmv_sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(x_qmv);
    const x_nax_sh = [_]c_int{ @intCast(M_nax), @intCast(K) };
    const x_nax = m.mlx_array_new_data(&x_nax_host, &x_nax_sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(x_nax);
    const x_nt_sh = [_]c_int{ @intCast(M_qmv), @intCast(N) };
    const x_nt = m.mlx_array_new_data(&x_nt_host, &x_nt_sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(x_nt);

    const Case = struct { mode: [*:0]const u8, gsz: c_int, bits: c_int, tol: f32 };
    const cases = [_]Case{
        .{ .mode = "mxfp8", .gsz = 32, .bits = 8, .tol = 0.05 },
        .{ .mode = "mxfp4", .gsz = 32, .bits = 4, .tol = 0.08 },
        .{ .mode = "nvfp4", .gsz = 16, .bits = 4, .tol = 0.08 },
    };

    for (cases) |tc| {
        var qvec = m.mlx_vector_array_new();
        defer if (qvec.ctx != null) { _ = m.mlx_vector_array_free(qvec); };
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
}

test "gpu: mxfp4 gather_qmm, qsRowQmv, qsGemmNtWiden, and uninit alloc parity" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    const E: usize = 4;
    const N: usize = 32;
    const K: usize = 64;

    var w_host: [E * N * K]u16 = undefined;
    for (&w_host, 0..) |*dst, i| {
        dst.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i * 17 + 5)) * 0.02) * 0.4);
    }
    const w_sh = [_]c_int{ @intCast(E), @intCast(N), @intCast(K) };
    const w_bf = m.mlx_array_new_data(&w_host, &w_sh, 3, .bfloat16);
    defer _ = m.mlx_array_free(w_bf);

    var qvec = m.mlx_vector_array_new();
    defer if (qvec.ctx != null) { _ = m.mlx_vector_array_free(qvec); };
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

    var x_host: [2 * K]u16 = undefined;
    for (&x_host, 0..) |*dst, i| {
        dst.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i * 9 + 1)) * 0.03) * 0.5);
    }
    const x_sh = [_]c_int{ 2, 1, @intCast(K) };
    const x_arr = m.mlx_array_new_data(&x_host, &x_sh, 3, .bfloat16);
    defer _ = m.mlx_array_free(x_arr);
    const rhs_vals = [_]u32{ 2, 1 };
    const rhs_sh = [_]c_int{2};
    const rhs_idx = m.mlx_array_new_data(&rhs_vals, &rhs_sh, 1, .uint32);
    defer _ = m.mlx_array_free(rhs_idx);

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
    const a_sh = [_]c_int{ 2, @intCast(K) };
    const a_arr = m.mlx_array_new_data(&x_host, &a_sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(a_arr);
    const b_sh = [_]c_int{ @intCast(N), @intCast(K) };
    const b_arr = m.mlx_array_new_data(&w_host, &b_sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(b_arr);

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
    defer if (q8vec.ctx != null) { _ = m.mlx_vector_array_free(q8vec); };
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
}
