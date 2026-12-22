//! Single comptime owner of the host `float64` op allowlist (`host_f64_ops.tsv`).
//!
//! Only operations listed in `host_f64_ops.tsv` may call `logicalBoxFromArr(comptime op, ...)`
//! to inspect a logical `mlx_dtype` (including `.float64`). Every other operation must use
//! `deviceBoxFromArr`, which refuses non-device dtypes before reading dtype, shape, or storage.

const std = @import("std");

const raw_tsv = @embedFile("host_f64_ops.tsv");

pub fn contains(comptime op_name: []const u8) bool {
    @setEvalBranchQuota(200_000);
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
    try std.testing.expect(comptime contains("mlx_copy"));
    try std.testing.expect(comptime contains("mlx_array_tostring"));
    try std.testing.expect(comptime contains("mlx_pad_scalar"));
    try std.testing.expect(comptime !contains("mlx_isfinite"));
    try std.testing.expect(comptime !contains("mlx_isnan"));
    try std.testing.expect(comptime !contains("mlx_bitwise_invert"));
    try std.testing.expect(comptime !contains("mlx_sum"));
    try std.testing.expect(comptime !contains("mlx_matmul"));
    try std.testing.expect(comptime !contains("mlx_gather"));
    try std.testing.expect(comptime !contains("mlx_concatenate_axis"));
    try std.testing.expect(comptime !contains("mlx_slice_update"));
}

test "host_f64_ops: deviceBoxFromArr fails closed on float64 and 0-element float64 for unlisted ops" {
    const mlx = @import("mlx.zig");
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
    try std.testing.expect(mlx.mlx_isfinite(&out, f64_arr, cpu) != 0);
    try std.testing.expect(ErrState.saw_f64_msg);

    ErrState.reset();
    try std.testing.expect(mlx.mlx_isfinite(&out, empty_f64, cpu) != 0);
    try std.testing.expect(ErrState.saw_f64_msg);

    ErrState.reset();
    try std.testing.expect(mlx.mlx_isnan(&out, f64_arr, cpu) != 0);
    try std.testing.expect(ErrState.saw_f64_msg);

    ErrState.reset();
    try std.testing.expect(mlx.mlx_isnan(&out, empty_f64, cpu) != 0);
    try std.testing.expect(ErrState.saw_f64_msg);

    ErrState.reset();
    try std.testing.expect(mlx.mlx_bitwise_invert(&out, f64_arr, cpu) != 0);
    try std.testing.expect(ErrState.saw_f64_msg);

    ErrState.reset();
    try std.testing.expect(mlx.mlx_gather(&out, empty_f64, gidx_f64, &[_]c_int{0}, 1, &[_]c_int{ 1, 2 }, 2, cpu) != 0);
    try std.testing.expect(ErrState.saw_f64_msg);

    ErrState.reset();
    try std.testing.expect(mlx.mlx_concatenate_axis(&out, cat_f64, 0, cpu) != 0);
    try std.testing.expect(ErrState.saw_f64_msg);

    ErrState.reset();
    try std.testing.expect(mlx.mlx_slice_update(&out, f64_arr, f64_arr, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 2, 2 }, 2, &[_]c_int{ 1, 1 }, 2, cpu) != 0);
    try std.testing.expect(ErrState.saw_f64_msg);

    ErrState.reset();
    try std.testing.expect(mlx.mlx_sum(&out, f64_arr, false, cpu) != 0);
    try std.testing.expect(ErrState.saw_f64_msg);

    ErrState.reset();
    try std.testing.expect(mlx.mlx_sum(&out, empty_f64, false, cpu) != 0);
    try std.testing.expect(ErrState.saw_f64_msg);

    ErrState.reset();
    try std.testing.expect(mlx.mlx_matmul(&out, f64_arr, f64_arr, cpu) != 0);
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
}
