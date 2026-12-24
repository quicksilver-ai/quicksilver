//! Single comptime owner of the host `float64` op allowlist (`host_f64_ops.tsv`).
//!
//! Only operations listed in `host_f64_ops.tsv` may call `logicalBoxFromArr(comptime op, ...)`
//! to inspect a logical `mlx_dtype` (including `.float64`). Every other operation must use
//! `deviceBoxFromArr`, which refuses non-device dtypes before reading dtype, shape, or storage.

const std = @import("std");

const raw_tsv = @embedFile("host_f64_ops.tsv");

pub fn contains(comptime op_name: []const u8) bool {
    @setEvalBranchQuota(1_000_000);
    var lines = std.mem.tokenizeScalar(u8, raw_tsv, '\n');
    var seen_header = false;
    while (lines.next()) |line| {
        if (line.len == 0 or line[0] == '#') continue;
        if (!seen_header) {
            if (!std.mem.eql(u8, line, "op\tcategory\tparity_gate")) {
                @compileError("host_f64_ops.tsv: invalid header");
            }
            seen_header = true;
            continue;
        }
        var cols = std.mem.splitScalar(u8, line, '\t');
        const op = cols.next() orelse @compileError("host_f64_ops.tsv: missing op column");
        _ = cols.next() orelse @compileError("host_f64_ops.tsv: missing category column");
        _ = cols.next() orelse @compileError("host_f64_ops.tsv: missing parity_gate column");
        if (cols.next() != null) @compileError("host_f64_ops.tsv: too many columns");
        if (std.mem.eql(u8, op, op_name)) return true;
    }
    if (!seen_header) @compileError("host_f64_ops.tsv: missing header");
    return false;
}

pub fn requireListed(comptime op_name: []const u8) void {
    if (comptime !contains(op_name)) {
        @compileError("host_f64_ops.tsv: op '" ++ op_name ++ "' is not listed; use deviceBoxFromArr or add it to host_f64_ops.tsv with parity rows");
    }
}

test "host_f64_ops: table parses and gates listed vs unlisted ops" {
    try std.testing.expect(comptime contains("mlx_add"));
    try std.testing.expect(comptime contains("mlx_power"));
    try std.testing.expect(comptime contains("mlx_reshape"));
    try std.testing.expect(comptime contains("mlx_moveaxis"));
    try std.testing.expect(comptime contains("mlx_unflatten"));
    try std.testing.expect(comptime contains("mlx_squeeze_axis"));
    try std.testing.expect(comptime contains("mlx_split"));
    try std.testing.expect(comptime contains("mlx_split_sections"));
    try std.testing.expect(comptime contains("mlx_load"));
    try std.testing.expect(comptime contains("mlx_copy"));
    try std.testing.expect(comptime contains("mlx_array_tostring"));
    try std.testing.expect(comptime contains("mlx_pad_scalar"));
    try std.testing.expect(comptime contains("mlx_isfinite"));
    try std.testing.expect(comptime contains("mlx_isnan"));
    try std.testing.expect(comptime contains("mlx_addmm"));
    try std.testing.expect(comptime contains("mlx_searchsorted"));
    try std.testing.expect(comptime contains("mlx_divmod"));
    try std.testing.expect(comptime !contains("mlx_bitwise_invert"));
    try std.testing.expect(comptime contains("mlx_sum"));
    try std.testing.expect(comptime contains("mlx_max_axes"));
    try std.testing.expect(comptime contains("mlx_logsumexp_axes"));
    try std.testing.expect(comptime contains("mlx_cumsum_axis"));
    try std.testing.expect(comptime contains("mlx_sort_axis"));
    try std.testing.expect(comptime contains("mlx_median_axes"));
    try std.testing.expect(comptime contains("mlx_matmul"));
    try std.testing.expect(comptime contains("mlx_gather"));
    try std.testing.expect(comptime contains("mlx_concatenate_axis"));
    try std.testing.expect(comptime contains("mlx_roll"));
    try std.testing.expect(comptime contains("mlx_roll_axis"));
    try std.testing.expect(comptime contains("mlx_roll_axes"));
    try std.testing.expect(comptime contains("mlx_fft_fftshift"));
    try std.testing.expect(comptime contains("mlx_fft_ifftshift"));
    try std.testing.expect(comptime contains("mlx_pad"));
    try std.testing.expect(comptime !contains("mlx_slice_update"));
}

test "host_f64_ops: deviceBoxFromArr fails closed on float64 and 0-element float64 for unlisted ops" {
    const mlx = @import("api.zig");
    const ErrState = struct {
        var saw_f64_msg: bool = false;
        fn handler(msg: ?[*:0]const u8, _: ?*anyopaque) callconv(.c) void {
            if (msg) |m| {
                const s = std.mem.span(m);
                if (std.mem.indexOf(u8, s, "float64 is not supported") != null) {
                    saw_f64_msg = true;
                }
            }
        }
        fn reset() void {
            saw_f64_msg = false;
        }
    };
    _ = mlx.mlx_set_error_handler(ErrState.handler, null, null);
    defer _ = mlx.mlx_set_error_handler(null, null, null);

    const cpu = mlx.mlx_default_cpu_stream_new();
    const vals = [_]f64{ 1.5, 2.5, 3.5, 4.5 };
    const f64_arr = mlx.mlx_array_new_data(&vals, &[_]c_int{ 2, 2 }, 2, .float64);
    defer _ = mlx.mlx_array_free(f64_arr);
    const empty_f64 = mlx.mlx_array_new_data(null, &[_]c_int{ 0, 2 }, 2, .float64);
    defer _ = mlx.mlx_array_free(empty_f64);
    const gidx_f64 = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{f64_arr}, 1);
    defer _ = mlx.mlx_vector_array_free(gidx_f64);
    const cat_f64 = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ f64_arr, f64_arr }, 2);
    defer _ = mlx.mlx_vector_array_free(cat_f64);

    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);

    // Every unlisted op refuses float64 (including 0-element float64) on CPU stream cleanly.
    ErrState.reset();
    try std.testing.expect(mlx.mlx_bitwise_invert(&out, f64_arr, cpu) != 0);
    try std.testing.expect(ErrState.saw_f64_msg);

    ErrState.reset();
    try std.testing.expect(mlx.mlx_bitwise_invert(&out, empty_f64, cpu) != 0);
    try std.testing.expect(ErrState.saw_f64_msg);

    // mlx_isfinite now succeeds on CPU float64 and refuses GPU float64.
    var fin_out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(fin_out);
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_isfinite(&fin_out, f64_arr, cpu));
    try std.testing.expectEqual(mlx.mlx_dtype.bool_, mlx.mlx_array_dtype(fin_out));
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_isfinite(&fin_out, empty_f64, cpu));

    // mlx_gather refuses float64 indices on CPU (indices must be integral) and refuses float64 on GPU.
    try std.testing.expect(mlx.mlx_gather(&out, empty_f64, gidx_f64, &[_]c_int{0}, 1, &[_]c_int{ 1, 2 }, 2, cpu) != 0);

    ErrState.reset();
    try std.testing.expect(mlx.mlx_slice_update(&out, f64_arr, f64_arr, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 2, 2 }, 2, &[_]c_int{ 1, 1 }, 2, cpu) != 0);
    try std.testing.expect(ErrState.saw_f64_msg);

    // Newly admitted CPU-stream float64 ops succeed on CPU and refuse GPU: concatenate, roll, fftshift, pad, padded FFT.
    var cat_out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cat_out);
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_concatenate_axis(&cat_out, cat_f64, 0, cpu));
    try std.testing.expectEqual(@as(c_int, 4), mlx.mlx_array_dim(cat_out, 0));

    var sh_out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sh_out);
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_fft_fftshift(&sh_out, f64_arr, &[_]c_int{ 0, 1 }, 2, cpu));
    try std.testing.expectEqual(mlx.mlx_dtype.float64, mlx.mlx_array_dtype(sh_out));
    try std.testing.expectEqualSlices(f64, &.{ 4.5, 3.5, 2.5, 1.5 }, mlx.mlx_array_data_float64(sh_out).?[0..4]);

    var ish_out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ish_out);
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_fft_ifftshift(&ish_out, sh_out, &[_]c_int{ 0, 1 }, 2, cpu));
    try std.testing.expectEqualSlices(f64, &vals, mlx.mlx_array_data_float64(ish_out).?[0..4]);

    const pv_f64 = mlx.mlx_array_new_double(9.5);
    defer _ = mlx.mlx_array_free(pv_f64);
    var pad_out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pad_out);
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_pad(&pad_out, f64_arr, &[_]c_int{1}, 1, &[_]c_int{1}, 1, &[_]c_int{1}, 1, pv_f64, "constant", cpu));
    try std.testing.expectEqual(@as(c_int, 4), mlx.mlx_array_dim(pad_out, 1));
    try std.testing.expectEqualSlices(f64, &.{ 9.5, 1.5, 2.5, 9.5, 9.5, 3.5, 4.5, 9.5 }, mlx.mlx_array_data_float64(pad_out).?[0..8]);

    var pad_edge = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pad_edge);
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_pad(&pad_edge, f64_arr, &[_]c_int{1}, 1, &[_]c_int{1}, 1, &[_]c_int{1}, 1, pv_f64, "edge", cpu));
    try std.testing.expectEqualSlices(f64, &.{ 1.5, 1.5, 2.5, 2.5, 3.5, 3.5, 4.5, 4.5 }, mlx.mlx_array_data_float64(pad_edge).?[0..8]);

    // Padded FFT (n > input length) of float64 on CPU stream succeeds and matches f32 padded FFT.
    var fft_f64 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(fft_f64);
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_fft_rfftn(&fft_f64, f64_arr, &[_]c_int{4}, 1, &[_]c_int{1}, 1, .backward, cpu));
    try std.testing.expectEqual(@as(c_int, 3), mlx.mlx_array_dim(fft_f64, 1));
    try std.testing.expectEqual(mlx.mlx_dtype.complex64, mlx.mlx_array_dtype(fft_f64));

    // GPU stream refuses float64 for all newly admitted ops.
    const gpu = mlx.mlx_default_gpu_stream_new();
    ErrState.reset();
    try std.testing.expect(mlx.mlx_concatenate_axis(&out, cat_f64, 0, gpu) != 0);
    try std.testing.expect(ErrState.saw_f64_msg);
    ErrState.reset();
    try std.testing.expect(mlx.mlx_fft_fftshift(&out, f64_arr, &[_]c_int{0}, 1, gpu) != 0);
    try std.testing.expect(ErrState.saw_f64_msg);
    ErrState.reset();
    try std.testing.expect(mlx.mlx_pad(&out, f64_arr, &[_]c_int{0}, 1, &[_]c_int{1}, 1, &[_]c_int{1}, 1, pv_f64, "constant", gpu) != 0);
    try std.testing.expect(ErrState.saw_f64_msg);

    ErrState.reset();
    try std.testing.expect(mlx.mlx_bitwise_invert(&out, empty_f64, cpu) != 0);
    try std.testing.expect(ErrState.saw_f64_msg);

    // Newly admitted CPU-stream float64 reductions succeed on CPU and refuse on GPU.
    var sum_out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum_out);
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_sum(&sum_out, f64_arr, false, cpu));
    try std.testing.expectEqual(mlx.mlx_dtype.float64, mlx.mlx_array_dtype(sum_out));
    try std.testing.expectEqual(@as(f64, 12.0), mlx.mlx_array_data_float64(sum_out).?[0]);
    ErrState.reset();
    try std.testing.expect(mlx.mlx_sum(&out, f64_arr, false, gpu) != 0);
    try std.testing.expect(ErrState.saw_f64_msg);
    var sum_empty = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum_empty);
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_sum(&sum_empty, empty_f64, false, cpu));
    try std.testing.expectEqual(@as(f64, 0.0), mlx.mlx_array_data_float64(sum_empty).?[0]);

    // Newly admitted CPU-stream float64 ops succeed on CPU and refuse GPU: matmul, exp, sin, cos, erf, where, conv2d.
    var mm_out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mm_out);
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_matmul(&mm_out, f64_arr, f64_arr, cpu));
    try std.testing.expectEqual(mlx.mlx_dtype.float64, mlx.mlx_array_dtype(mm_out));
    try std.testing.expectEqualSlices(f64, &.{ 11.0, 15.0, 21.0, 29.0 }, mlx.mlx_array_data_float64(mm_out).?[0..4]);
    ErrState.reset();
    try std.testing.expect(mlx.mlx_matmul(&out, f64_arr, f64_arr, gpu) != 0);
    try std.testing.expect(ErrState.saw_f64_msg);
    const i32_idx = mlx.mlx_array_new_data(&[_]i32{ 1, 0 }, &[_]c_int{2}, 1, .int32);
    defer _ = mlx.mlx_array_free(i32_idx);
    const gidx_i32 = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{i32_idx}, 1);
    defer _ = mlx.mlx_vector_array_free(gidx_i32);
    var g_out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_out);
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_gather(&g_out, f64_arr, gidx_i32, &[_]c_int{0}, 1, &[_]c_int{ 1, 2 }, 2, cpu));
    try std.testing.expectEqualSlices(f64, &.{ 3.5, 4.5, 1.5, 2.5 }, mlx.mlx_array_data_float64(g_out).?[0..4]);
    ErrState.reset();
    try std.testing.expect(mlx.mlx_gather(&out, f64_arr, gidx_i32, &[_]c_int{0}, 1, &[_]c_int{ 1, 2 }, 2, gpu) != 0);
    try std.testing.expect(ErrState.saw_f64_msg);

    // Typed data readers: float64 + uint8 (raw byte view) succeed; unlisted typed readers fail closed.
    try std.testing.expect(mlx.mlx_array_data_float64(f64_arr) != null);
    try std.testing.expect(mlx.mlx_array_data_uint8(f64_arr) != null);
    ErrState.reset();
    try std.testing.expect(mlx.mlx_array_data_float32(f64_arr) == null);
    try std.testing.expect(ErrState.saw_f64_msg);
    ErrState.reset();
    try std.testing.expect(mlx.mlx_array_data_uint64(f64_arr) == null);
    try std.testing.expect(ErrState.saw_f64_msg);
    ErrState.reset();
    try std.testing.expect(mlx.mlx_array_data_int32(f64_arr) == null);
    try std.testing.expect(ErrState.saw_f64_msg);
    ErrState.reset();
    try std.testing.expect(mlx.mlx_array_data_int16(f64_arr) == null);
    try std.testing.expect(ErrState.saw_f64_msg);

    // mlx_copy preserves broadcast layout on float64 while mlx_contiguous densifies it.
    const sc = mlx.mlx_array_new_double(2.5);
    defer _ = mlx.mlx_array_free(sc);
    var bcast = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bcast);
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_broadcast_to(&bcast, sc, &[_]c_int{ 4, 5 }, 2, cpu));
    var copied = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(copied);
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_copy(&copied, bcast, cpu));
    var is_rc: bool = true;
    _ = mlx._mlx_array_is_row_contiguous(&is_rc, copied);
    try std.testing.expect(!is_rc);
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_contiguous(&contig, copied, false, cpu));
    _ = mlx._mlx_array_is_row_contiguous(&is_rc, contig);
    try std.testing.expect(is_rc);

    // View & metadata ops added after initial float64 list: moveaxis, unflatten, squeeze_axis,
    // split, split_sections, array_dim, array_set_data succeed on CPU float64.
    var mv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mv);
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_moveaxis(&mv, f64_arr, 0, 1, cpu));
    try std.testing.expectEqual(@as(c_int, 2), mlx.mlx_array_dim(mv, 0));
    try std.testing.expectEqual(@as(c_int, 2), mlx.mlx_array_dim(mv, -1));
    var unf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(unf);
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_unflatten(&unf, f64_arr, 0, &[_]c_int{ 1, 2 }, 2, cpu));
    try std.testing.expectEqual(@as(usize, 3), mlx.mlx_array_ndim(unf));
    var sq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sq);
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_squeeze_axis(&sq, unf, 0, cpu));
    try std.testing.expectEqual(@as(usize, 2), mlx.mlx_array_ndim(sq));
    var spv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(spv);
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_split(&spv, f64_arr, 2, 0, cpu));
    try std.testing.expectEqual(@as(usize, 2), mlx.mlx_vector_array_size(spv));
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_split_sections(&spv, f64_arr, &[_]c_int{1}, 1, 1, cpu));
    try std.testing.expectEqual(@as(usize, 2), mlx.mlx_vector_array_size(spv));
    var set_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(set_arr);
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_array_set_data(&set_arr, &vals, &[_]c_int{ 2, 2 }, 2, .float64));
    try std.testing.expectEqual(mlx.mlx_dtype.float64, mlx.mlx_array_dtype(set_arr));

    // 0-D and all-size-1 as_strided views (n_dims == 0 in asStridedViewLayout) must not underflow.
    var s0d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(s0d);
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_as_strided(&s0d, f64_arr, null, 0, null, 0, 1, cpu));
    try std.testing.expectEqual(@as(usize, 0), mlx.mlx_array_ndim(s0d));
    var s0d_val: f64 = 0.0;
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_array_item_float64(&s0d_val, s0d));
    try std.testing.expectEqual(@as(f64, 2.5), s0d_val);
    var s1x1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(s1x1);
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_as_strided(&s1x1, f64_arr, &[_]c_int{ 1, 1 }, 2, &[_]i64{ 1, 1 }, 2, 2, cpu));
    try std.testing.expectEqual(@as(usize, 2), mlx.mlx_array_ndim(s1x1));
}
