// SPDX-License-Identifier: Apache-2.0
//! GPU verification tests for DS41 Zero-MLX MXFP8 / MXFP4 / NVFP4 NAX kernels,
//! `qsRowQmv`, `qsGemmNtWiden`, `qsWideReserve`, `qsSliceUpdateDonate`, `qsArrayFromHostMmap`,
//! `qsArrayAllocUninitialized`, `qsAllocUninit`, and `mlx_save_safetensors`.

const std = @import("std");
const qs = @import("quicksilver");

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const round_bias: u32 = 0x7FFF + ((bits >> 16) & 1);
    return @truncate((bits +% round_bias) >> 16);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

test "gpu: mxfp8/mxfp4/nvfp4 quantize, dequantize, QMV, and NAX QMM parity" {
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

    const w_sh = [_]c_int{ @intCast(N), @intCast(K) };
    const w_bf = m.mlx_array_new_data(&w_host, &w_sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(w_bf);
    const x_qmv_sh = [_]c_int{ @intCast(M_qmv), @intCast(K) };
    const x_qmv = m.mlx_array_new_data(&x_qmv_host, &x_qmv_sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(x_qmv);
    const x_nax_sh = [_]c_int{ @intCast(M_nax), @intCast(K) };
    const x_nax = m.mlx_array_new_data(&x_nax_host, &x_nax_sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(x_nax);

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

        // 1. M=4 multi-row QMV vs reference matmul.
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

        // 2. M=32 NAX QMM vs reference matmul.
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
    }
}

test "gpu: mxfp4 gather_qmm, qsRowQmv, and qsGemmNtWiden parity" {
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

    // x: [2, 1, K], rhs_indices: [2] selecting experts {2, 1}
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

    // Reference via dequantize + qsGemmNtWiden on expert 2 (row 0) and expert 1 (row 1).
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

    // Test `qsGemmNtWiden`: [2, K] @ [N, K]^T -> [2, N] f32.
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

    // Test `qsRowQmv` on MXFP8.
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
}

test "gpu: qsWideReserve, qsSliceUpdateDonate, qsArrayFromHostMmap, and mlx_save_safetensors" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    // 1. Wide reserve: arm 2x 2 MiB slabs, survive mlx_clear_cache, observe hits, disarm.
    const sizes = [_]usize{ 2 * 1024 * 1024, 2 * 1024 * 1024 };
    try std.testing.expectEqual(@as(c_int, 0), m.qsWideReserve(1024 * 1024, &sizes, sizes.len));
    defer _ = m.qsWideReserve(0, null, 0);

    _ = m.mlx_clear_cache();
    var stats: [7]usize = @splat(0);
    m.qsWideReserveStats(&stats, stats.len);
    try std.testing.expectEqual(@as(usize, 1024 * 1024), stats[0]); // floor
    try std.testing.expectEqual(@as(usize, 2), stats[1]); // buffers
    try std.testing.expect(stats[2] >= 4 * 1024 * 1024); // bytes
    try std.testing.expectEqual(stats[2], stats[3]); // all idle

    const big_sh = [_]c_int{ 512 * 1024 }; // 2 MiB f32
    var act_before: usize = 0;
    _ = m.mlx_get_active_memory(&act_before);
    var u_arr = m.mlx_array_new();
    try std.testing.expectEqual(@as(c_int, 0), m.qsAllocUninit(&u_arr, &big_sh, 1, .float32));
    // Wide-reserve checkout must NOT double-count `g_active_bytes`.
    var act_during: usize = 0;
    _ = m.mlx_get_active_memory(&act_during);
    try std.testing.expectEqual(act_before, act_during);
    m.qsWideReserveStats(&stats, stats.len);
    try std.testing.expectEqual(@as(usize, 1), stats[4]); // hits == 1
    _ = m.mlx_array_free(u_arr);
    m.qsWideReserveStats(&stats, stats.len);
    try std.testing.expectEqual(stats[2], stats[3]); // returned to wide_idle

    // 2. qsSliceUpdateDonate: sole-owner donates in place; aliased clone falls back to COW.
    const N: usize = 2048;
    const sh = [_]c_int{@intCast(N)};
    const init_vals: [N]f32 = @splat(1.0);
    const dst = m.mlx_array_new_data(&init_vals, &sh, 1, .float32);
    defer _ = m.mlx_array_free(dst);
    const patch_vals = [_]f32{ 9.0, 9.0, 9.0, 9.0 };
    const patch_sh = [_]c_int{4};
    const patch = m.mlx_array_new_data(&patch_vals, &patch_sh, 1, .float32);
    defer _ = m.mlx_array_free(patch);
    const st0 = [_]c_int{0};
    const sp4 = [_]c_int{4};
    const str1 = [_]c_int{1};

    // Sole-owner donate: updates dst in place (same MTLBuffer!).
    const orig_ptr = m.arrayTensorForTest(dst).?.mtl_buf.?;
    var donated = m.mlx_array_new();
    defer _ = m.mlx_array_free(donated);
    try std.testing.expectEqual(@as(c_int, 0), m.qsSliceUpdateDonate(&donated, dst, patch, &st0, 1, &sp4, 1, &str1, 1, gs));
    try std.testing.expectEqual(orig_ptr, m.arrayTensorForTest(donated).?.mtl_buf.?);

    // Aliased (both `dst` and `donated` hold refs): COW copy preserves `donated` untouched!
    const patch2_vals = [_]f32{ 77.0, 77.0, 77.0, 77.0 };
    const patch2 = m.mlx_array_new_data(&patch2_vals, &patch_sh, 1, .float32);
    defer _ = m.mlx_array_free(patch2);
    var cow_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(cow_out);
    try std.testing.expectEqual(@as(c_int, 0), m.qsSliceUpdateDonate(&cow_out, dst, patch2, &st0, 1, &sp4, 1, &str1, 1, gs));
    try std.testing.expect(orig_ptr != m.arrayTensorForTest(cow_out).?.mtl_buf.?);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    try std.testing.expectApproxEqAbs(@as(f32, 9.0), m.mlx_array_data_float32(donated).?[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 77.0), m.mlx_array_data_float32(cow_out).?[0], 1e-5);

    // Self-aliasing donate (src == update) must fall back to COW (different MTLBuffer).
    {
        const self_arr = m.mlx_array_new_data(&init_vals, &sh, 1, .float32);
        defer _ = m.mlx_array_free(self_arr);
        const spN = [_]c_int{@intCast(N)};
        const self_ptr = m.arrayTensorForTest(self_arr).?.mtl_buf.?;
        var self_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(self_out);
        try std.testing.expectEqual(@as(c_int, 0), m.qsSliceUpdateDonate(&self_out, self_arr, self_arr, &st0, 1, &spN, 1, &str1, 1, gs));
        try std.testing.expect(self_ptr != m.arrayTensorForTest(self_out).?.mtl_buf.?);
    }

    // 3. qsArrayFromHostMmap + mlx_stack_axis(axis=0) + qsArrayAllocUninitialized + mlx_save_safetensors.
    const row0 = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const row1 = [_]f32{ 5.0, 6.0, 7.0, 8.0 };
    const rsh = [_]c_int{4};
    const hm0 = m.qsArrayFromHostMmap(@ptrCast(@constCast(&row0)), &rsh, 1, .float32, null, null);
    defer _ = m.mlx_array_free(hm0);
    const hm1 = m.qsArrayFromHostMmap(@ptrCast(@constCast(&row1)), &rsh, 1, .float32, null, null);
    defer _ = m.mlx_array_free(hm1);
    const stack_in = m.mlx_vector_array_new_data(&[_]m.mlx_array{ hm0, hm1 }, 2);
    defer _ = m.mlx_vector_array_free(stack_in);
    var stacked = m.mlx_array_new();
    defer _ = m.mlx_array_free(stacked);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_stack_axis(&stacked, stack_in, 0, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const st_p = m.mlx_array_data_float32(stacked).?;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), st_p[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), st_p[7], 1e-5);

    const uninit_h = m.qsArrayAllocUninitialized(&rsh, 1, .float32);
    defer _ = m.mlx_array_free(uninit_h);
    try std.testing.expect(uninit_h.ctx != null);
    const uninit_w: [*]f32 = @ptrCast(@alignCast(@constCast(m.mlx_array_data_float32(uninit_h).?)));
    uninit_w[0] = 123.5;
    try std.testing.expectApproxEqAbs(@as(f32, 123.5), m.mlx_array_data_float32(uninit_h).?[0], 1e-5);

    const pmap = m.mlx_map_string_to_array_new();
    defer _ = m.mlx_map_string_to_array_free(pmap);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(pmap, "stacked", stacked));
    const mmap = m.mlx_map_string_to_string_new();
    defer _ = m.mlx_map_string_to_string_free(mmap);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_string_insert(mmap, "format", "qs_test"));
    var got_meta: [*:0]const u8 = undefined;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_string_get(&got_meta, mmap, "format"));
    try std.testing.expectEqualStrings("qs_test", std.mem.span(got_meta));

    const tmp_path: [*:0]const u8 = "/tmp/qs_mxfp_test_save.safetensors";
    defer _ = std.c.unlink(tmp_path);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_save_safetensors(tmp_path, pmap, mmap));
    var sf = try qs.SafetensorsFile.open(std.testing.allocator, std.mem.span(tmp_path));
    defer sf.deinit(null);
    const bytes = sf.getBytes("stacked") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, 8 * @sizeOf(f32)), bytes.len);
}
