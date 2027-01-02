// SPDX-License-Identifier: Apache-2.0
//! `mlx_compile` records a function and runs its plan (#1351): every operation, MLX's groups, shapeless calls and refusals.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const m = @import("quickmlx").mlx;
const test_operands = @import("qs_test_support").test_operands;
const WeightFiles = @import("qs_test_support").weight_files.WeightFiles;

const Array = m.mlx_array;
const Vector = m.mlx_vector_array;
const Fn = *const fn (*Vector, Vector, ?*anyopaque) callconv(.c) c_int;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

fn ok(rc: c_int) !void {
    if (rc != 0) return error.MlxCallFailed;
}

fn gpu() m.mlx_stream {
    return m.mlx_default_gpu_stream_new();
}

/// Arrays that a test makes, freed together.
const Pool = struct {
    all: [256]Array = @splat(.{}),
    n: usize = 0,
    fn keep(self: *Pool, a: Array) Array {
        self.all[self.n] = a;
        self.n += 1;
        return a;
    }
    fn deinit(self: *Pool) void {
        for (self.all[0..self.n]) |a| _ = m.mlx_array_free(a);
    }
    fn of(self: *Pool, comptime T: type, values: []const T, shape: []const c_int, dt: m.mlx_dtype) Array {
        return self.keep(test_operands.mlxElements(T, values, shape, dt));
    }
    /// `f32` values as `dt`.
    fn as(self: *Pool, values: []const f32, shape: []const c_int, dt: m.mlx_dtype) !Array {
        const x = self.of(f32, values, shape, .float32);
        if (dt == .float32) return x;
        var y: Array = .{};
        try ok(m.mlx_astype(&y, x, dt, gpu()));
        return self.keep(y);
    }
    /// The results of a call with these arguments.
    fn apply(self: *Pool, f: m.mlx_closure, in: []const Array, out: []Array) !usize {
        const args = m.mlx_vector_array_new_data(in.ptr, in.len);
        defer _ = m.mlx_vector_array_free(args);
        var res = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(res);
        try ok(m.mlx_closure_apply(&res, f, args));
        const n = m.mlx_vector_array_size(res);
        for (out[0..n], 0..) |*o, i| {
            var a: Array = .{};
            try ok(m.mlx_vector_array_get(&a, res, i));
            o.* = self.keep(a);
        }
        return n;
    }
};

const Compiled = struct {
    plain: m.mlx_closure,
    compiled: m.mlx_closure,
    fn init(f: Fn, payload: ?*anyopaque, shapeless: bool) !Compiled {
        const plain = m.mlx_closure_new_func_payload(f, payload, null);
        var c: m.mlx_closure = .{};
        try ok(m.mlx_compile(&c, plain, shapeless));
        return .{ .plain = plain, .compiled = c };
    }
    fn deinit(self: Compiled) void {
        _ = m.mlx_closure_free(self.compiled);
        _ = m.mlx_closure_free(self.plain);
    }
};

/// The bytes in row-major order.
fn bytesOf(p: *Pool, a: Array) ![]const u8 {
    const cpu_only = m.mlx_array_dtype(a) == .float64 or m.mlx_array_dtype(a) == .complex64;
    var dense: Array = .{};
    try ok(m.mlx_contiguous(&dense, a, false, if (cpu_only) m.mlx_default_cpu_stream_new() else gpu()));
    _ = p.keep(dense);
    try ok(m.mlx_array_eval(dense));
    const n = m.mlx_array_nbytes(dense);
    if (n == 0) return &.{};
    return (m.mlx_array_data_uint8(dense) orelse return error.NoData)[0..n];
}

fn sameArray(p: *Pool, want: Array, got: Array) !void {
    try expectEqual(m.mlx_array_dtype(want), m.mlx_array_dtype(got));
    const nd = m.mlx_array_ndim(want);
    try std.testing.expectEqualSlices(c_int, m.mlx_array_shape(want)[0..nd], m.mlx_array_shape(got)[0..m.mlx_array_ndim(got)]);
    try std.testing.expectEqualSlices(u8, try bytesOf(p, want), try bytesOf(p, got));
}

// ── Every operation ──────────────────────────────────────────────────────────

/// One exported function as the whole body of a compiled function. `tail` are the arguments that are no arrays.
fn Body(comptime name: []const u8, comptime n_in: usize, comptime tail: anytype, comptime on_cpu: bool) type {
    const f = m.compile_trace.declared(m, name);
    const Args = std.meta.ArgsTuple(@TypeOf(f));
    return struct {
        fn call(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
            var args: Args = undefined;
            var given: [6]Array = @splat(.{});
            var outs: [3]Array = @splat(.{});
            var vec: Vector = .{};
            defer for (given ++ outs) |a| {
                _ = m.mlx_array_free(a);
            };
            defer if (vec.ctx != null) {
                _ = m.mlx_vector_array_free(vec);
            };
            for (0..n_in) |i| if (m.mlx_vector_array_get(&given[i], in, i) != 0) return -1;
            var rest: Vector = .{};
            defer if (rest.ctx != null) {
                _ = m.mlx_vector_array_free(rest);
            };
            comptime var next_in = 0;
            comptime var next_out = 0;
            comptime var next_tail = 0;
            comptime var gives_vector = false;
            comptime var takes_vector = false;
            inline for (@typeInfo(Args).@"struct".field_types) |T| takes_vector = takes_vector or T == Vector;
            inline for (@typeInfo(Args).@"struct".field_types, 0..) |T, i| switch (T) {
                *Array => {
                    args[i] = &outs[next_out];
                    next_out += 1;
                },
                *Vector => {
                    args[i] = &vec;
                    gives_vector = true;
                },
                Array => {
                    args[i] = if (next_in < n_in) given[next_in] else .{};
                    next_in += 1;
                },
                Vector => {
                    // All arrays that single parameters do not take.
                    const singles = comptime blk: {
                        var n: usize = 0;
                        for (@typeInfo(Args).@"struct".field_types) |P| n += @intFromBool(P == Array);
                        break :blk n;
                    };
                    const n = n_in - singles;
                    rest = m.mlx_vector_array_new_data(given[next_in..].ptr, n);
                    next_in += n;
                    args[i] = rest;
                },
                m.mlx_stream => args[i] = if (on_cpu) m.mlx_default_cpu_stream_new() else gpu(),
                else => {
                    args[i] = tail[next_tail];
                    next_tail += 1;
                },
            };
            const rc = @call(.auto, f, args);
            if (rc != 0) return rc;
            if (gives_vector) return m.mlx_vector_array_set(res, vec);
            const made = m.mlx_vector_array_new_data(&outs, next_out);
            defer _ = m.mlx_vector_array_free(made);
            return m.mlx_vector_array_set(res, made);
        }
    };
}

/// Inputs by letter.
const Inputs = struct {
    pool: Pool = .{},
    fn get(self: *Inputs, letter: u8) !Array {
        const p = &self.pool;
        var v: [96]f32 = undefined;
        for (&v, 0..) |*x, i| x.* = (@as(f32, @floatFromInt((i * 37 + 11) % 97)) - 48) / 24;
        var w: [96]f32 = undefined;
        for (&w, 0..) |*x, i| x.* = (@as(f32, @floatFromInt((i * 29 + 5) % 89)) + 1) / 95;
        return switch (letter) {
            'f' => p.as(v[0..24], &.{ 4, 6 }, .float32),
            'g' => p.as(v[24..48], &.{ 4, 6 }, .float32),
            't' => blk: { // not row contiguous
                var x: Array = .{};
                try ok(m.mlx_transpose(&x, try p.as(v[0..24], &.{ 6, 4 }, .float32), gpu()));
                break :blk p.keep(x);
            },
            'p' => p.as(w[0..24], &.{ 4, 6 }, .float32),
            'h' => p.as(v[0..24], &.{ 4, 6 }, .float16),
            'u' => p.as(v[0..24], &.{ 4, 6 }, .bfloat16),
            'n' => p.as(&.{ 3, 1, -2, 7, 0, 5, -4, 9, 2, 8, 6, -1, 4, 4, -9, 1, 0, 2, 3, 5, 7, -7, 1, 2 }, &.{ 4, 6 }, .int32),
            'j' => p.as(&.{ 1, 3, 2, 5, 1, 2, 4, 3, 2, 1, 6, 1, 4, 4, 2, 1, 3, 2, 3, 5, 1, 2, 1, 2 }, &.{ 4, 6 }, .int32),
            'b' => p.as(&.{ 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0 }, &.{ 4, 6 }, .bool_),
            'i' => p.as(&.{ 2, 0, 3 }, &.{3}, .int32),
            'I' => p.as(&.{ 1, 3, 0, 2, 2, 1, 3, 3, 0, 1, 2, 0 }, &.{ 2, 6 }, .int32),
            'l' => p.as(&.{ 1, 2 }, &.{2}, .int32),
            'v' => p.as(v[0..6], &.{6}, .float32),
            'w' => p.as(v[6..12], &.{6}, .float32),
            'o' => p.as(&.{ -1, -0.5, 0, 0.25, 1, 3 }, &.{6}, .float32),
            'z' => p.as(&.{0.75}, &.{}, .float32),
            'y' => p.as(v[0..12], &.{ 4, 3 }, .float32),
            'Y' => p.as(v[12..24], &.{ 4, 3 }, .float32),
            'q' => p.as(&.{ 4, 1, 0.5, 1, 5, 0.25, 0.5, 0.25, 6 }, &.{ 3, 3 }, .float32),
            'Q' => p.as(&.{ 1, 2, 3 }, &.{ 3, 1 }, .float32),
            'm' => p.as(v[0..24], &.{ 6, 4 }, .float32),
            '3' => p.as(v[0..48], &.{ 2, 4, 6 }, .float32),
            'M' => p.as(v[0..48], &.{ 2, 6, 4 }, .float32),
            'G' => p.as(&.{ 1, 0 }, &.{2}, .int32),
            'x' => p.as(&.{2}, &.{ 1, 1 }, .int32),
            'C' => p.as(v[0..96], &.{ 1, 4, 4, 6 }, .float32),
            'K' => p.as(v[0..48], &.{ 2, 2, 2, 6 }, .float32),
            'k' => p.of(u32, &.{ 7, 99 }, &.{2}, .uint32),
            'c' => p.of(f32, v[0..48], &.{ 4, 6 }, .complex64),
            'P' => p.as(&.{ 0.1, 0.4, 0.2, 0.9, 0.5, 0.6 }, &.{6}, .float32),
            'A' => p.as(v[0..64], &.{ 2, 32 }, .float32),
            'W' => p.of(u32, &.{ 0x76543210, 0xfedcba98, 0x13579bdf, 0x02468ace, 0x0f1e2d3c, 0x4b5a6978, 0x8796a5b4, 0xc3d2e1f0 }, &.{ 2, 4 }, .uint32), // 4-bit weights
            'S' => p.as(&.{ 0.5, 0.25 }, &.{ 2, 1 }, .float32),
            'E' => p.of(u8, &.{ 127, 126 }, &.{ 2, 1 }, .uint8), // scales of the MX formats
            'B' => p.of(u8, &.{ 0x38, 0xb8, 0x40, 0x3c, 0x00, 0x7e, 0x01, 0x80 }, &.{ 2, 4 }, .uint8),
            'V' => p.as(v[0..64], &.{ 1, 4, 4, 4, 1 }, .float32),
            'U' => p.as(v[0..16], &.{ 2, 2, 2, 2, 1 }, .float32),
            'D' => p.as(v[0..64], &.{ 2, 4, 2, 4 }, .float32), // queries and keys of a gated delta net
            'F' => p.as(v[0..96], &.{ 2, 4, 4, 3 }, .float32), // and its values
            'H' => p.as(w[0..32], &.{ 2, 4, 4 }, .float32), // and its gates
            else => unreachable,
        };
    }
};

fn d(comptime v: []const c_int) [*]const c_int {
    return v.ptr;
}

const no_dtype: m.mlx_optional_dtype = .{};
const no_float: m.mlx_optional_float = .{};
const no_int: m.mlx_optional_int = .{};
const G64: m.mlx_optional_int = .{ .value = 64, .has_value = true };

/// A compiled call of the function gives what the function gives, on the first call and from the plan.
fn check(comptime name: []const u8, comptime in: []const u8, comptime tail: anytype, comptime on_cpu: bool) !void {
    errdefer std.debug.print("{s}({s})\n", .{ name, in });
    // MLX's kernel for several operations uses faster functions than its kernel for one, so only separate ones compare.
    m.compile_kernel.setWhenMissingForTest(.separate);
    defer m.compile_kernel.setWhenMissingForTest(null);
    var inputs: Inputs = .{};
    defer inputs.pool.deinit();
    var args: [in.len]Array = undefined;
    for (&args, in) |*a, letter| a.* = try inputs.get(letter);
    const c = try Compiled.init(&Body(name, in.len, tail, on_cpu).call, null, false);
    defer c.deinit();
    var want: [8]Array = undefined;
    var got: [8]Array = undefined;
    var text: [1024]u8 = undefined;
    m.installErrorHandler();
    _ = m.takeError(&text); // an earlier test may have left one
    const n = inputs.pool.apply(c.plain, &args, &want) catch |err| {
        // What a direct call refuses, a compiled one refuses with the same text.
        try expectEqual(error.MlxCallFailed, err);
        const refused = m.takeError(&text) orelse "";
        return expectRefusal(c, &args, refused);
    };
    for (0..2) |_| {
        try expectEqual(n, try inputs.pool.apply(c.compiled, &args, &got));
        for (want[0..n], got[0..n]) |x, y| try sameArray(&inputs.pool, x, y);
    }
}

fn forEach(comptime f: anytype, comptime names: []const []const u8, comptime ins: []const []const u8, comptime tail: anytype) !void {
    inline for (names) |n| inline for (ins) |in| try f(n, in, tail, false);
}

const cases1 = .{
    .{ "mlx_bitwise_invert", "n", .{} },
    .{ "mlx_bitwise_invert", "b", .{} },
    .{ "mlx_round", "f", .{0} },
    .{ "mlx_round", "f", .{2} },
    .{ "mlx_where", "bfg", .{} },
    .{ "mlx_where", "bzu", .{} },
    .{ "mlx_clip", "fzg", .{} },
    .{ "mlx_nan_to_num", "f", .{ 0, no_float, no_float } },
    .{ "mlx_isclose", "fg", .{ 1e-5, 1e-8, true } },
    .{ "mlx_allclose", "ff", .{ 1e-5, 1e-8, false } },
    .{ "mlx_array_equal", "ff", .{true} },
    .{ "mlx_array_equal", "fv", .{false} },
    .{ "mlx_astype", "f", .{.bfloat16} },
    .{ "mlx_astype", "f", .{.float32} },
    .{ "mlx_divmod", "nj", .{} },
    .{ "mlx_view", "f", .{.int32} },
    .{ "mlx_to_fp8", "f", .{} },
};

const cases2 = .{
    .{ "mlx_softmax", "f", .{false} },
    .{ "mlx_softmax", "u", .{true} },
    .{ "mlx_softmax_axis", "f", .{ 0, false } },
    .{ "mlx_softmax_axis", "u", .{ -1, true } },
    .{ "mlx_softmax_axes", "3", .{ d(&.{ 0, 1 }), 2, false } },
    .{ "mlx_number_of_elements", "f", .{ d(&.{1}), 1, true, .float32 } },
};

const cases3 = .{
    .{ "mlx_reshape", "f", .{ d(&.{ 3, -1 }), 2 } },
    .{ "mlx_reshape", "f", .{ d(&.{ 4, 6 }), 2 } },
    .{ "mlx_flatten", "3", .{ 0, 1 } },
    .{ "mlx_unflatten", "f", .{ 1, d(&.{ 2, 3 }), 2 } },
    .{ "mlx_expand_dims", "f", .{1} },
    .{ "mlx_expand_dims_axes", "f", .{ d(&.{ 0, 3 }), 2 } },
    .{ "mlx_squeeze_axis", "Q", .{1} },
    .{ "mlx_squeeze_axes", "Q", .{ d(&.{-1}), 1 } },
    .{ "mlx_moveaxis", "3", .{ 0, 2 } },
    .{ "mlx_moveaxis", "3", .{ 1, 1 } },
    .{ "mlx_swapaxes", "3", .{ 0, 2 } },
    .{ "mlx_transpose_axes", "3", .{ d(&.{ 2, 0, 1 }), 3 } },
    .{ "mlx_broadcast_to", "v", .{ d(&.{ 3, 6 }), 2 } },
    .{ "mlx_broadcast_arrays", "fvz", .{} },
    .{ "mlx_meshgrid", "vP", .{ false, "xy" } },
    .{ "mlx_meshgrid", "vP", .{ true, "ij" } },
    .{ "mlx_atleast_1d", "z", .{} },
    .{ "mlx_atleast_2d", "v", .{} },
    .{ "mlx_atleast_3d", "v", .{} },
    .{ "mlx_as_strided", "f", .{ d(&.{ 3, 4 }), 2, &[_]i64{ 6, 1 }, 2, 1 } },
    .{ "mlx_contiguous", "t", .{false} },
    .{ "mlx_repeat_axis", "f", .{ 3, 1 } },
    .{ "mlx_repeat_axis", "f", .{ 0, 1 } },
    .{ "mlx_repeat", "f", .{2} },
    .{ "mlx_tile", "f", .{ d(&.{ 2, 1, 3 }), 3 } },
    .{ "mlx_take_axis", "fi", .{0} },
    .{ "mlx_take_axis", "3i", .{1} },
    .{ "mlx_take", "fi", .{} },
    .{ "mlx_take_along_axis", "fI", .{0} },
    .{ "mlx_put_along_axis", "fIz", .{0} },
    .{ "mlx_scatter_add_axis", "fIz", .{0} },
    .{ "mlx_gather", "fi", .{ d(&.{0}), 1, d(&.{ 1, 6 }), 2 } },
    .{ "mlx_masked_scatter", "fbw", .{} },
    .{ "mlx_diagonal", "f", .{ 1, 0, 1 } },
    .{ "mlx_diagonal", "3", .{ 0, 2, 0 } },
    .{ "mlx_diag", "v", .{1} },
    .{ "mlx_diag", "f", .{0} },
    .{ "mlx_trace", "f", .{} },
    .{ "mlx_trace_axes", "f", .{ 0, 0, 1, .float32 } },
    .{ "mlx_tril", "f", .{0} },
    .{ "mlx_triu", "f", .{1} },
    .{ "mlx_tri", "", .{ 4, 5, 1, .float32 } },
    .{ "mlx_eye", "", .{ 3, 4, 1, .float32 } },
    .{ "mlx_identity", "", .{ 3, .float32 } },
    .{ "mlx_diff", "f", .{ 2, -1 } },
    .{ "mlx_flip", "f", .{} },
    .{ "mlx_flip_axis", "f", .{1} },
    .{ "mlx_flip_axes", "f", .{ d(&.{0}), 1 } },
    .{ "mlx_roll", "f", .{ d(&.{2}), 1 } },
    .{ "mlx_roll_axis", "f", .{ d(&.{2}), 1, 1 } },
    .{ "mlx_roll_axes", "f", .{ d(&.{ 1, 2 }), 2, d(&.{ 0, 1 }), 2 } },
    .{ "mlx_slice", "f", .{ d(&.{ 1, 0 }), 2, d(&.{ 4, 6 }), 2, d(&.{ 1, 2 }), 2 } },
    .{ "mlx_slice_dynamic", "fl", .{ d(&.{ 0, 1 }), 2, d(&.{ 2, 3 }), 2 } },
    .{ "mlx_slice_update_dynamic", "fzl", .{ d(&.{ 0, 1 }), 2 } },
    .{ "mlx_slice_update", "fz", .{ d(&.{ 1, 0 }), 2, d(&.{ 3, 6 }), 2, d(&.{ 1, 2 }), 2 } },
    .{ "mlx_slice_update", "fn", .{ d(&.{ 0, 0 }), 2, d(&.{ 4, 6 }), 2, d(&.{ 1, 1 }), 2 } },
    .{ "mlx_slice_update_add", "fg", .{ d(&.{ 0, 0 }), 2, d(&.{ 4, 6 }), 2, d(&.{ 1, 1 }), 2 } },
    .{ "mlx_slice_update_add", "fz", .{ d(&.{ 0, 0 }), 2, d(&.{ 2, 6 }), 2, d(&.{ 1, 1 }), 2 } },
    .{ "mlx_slice_update_max", "fz", .{ d(&.{ 0, 0 }), 2, d(&.{ 2, 6 }), 2, d(&.{ 1, 1 }), 2 } },
    .{ "mlx_slice_update_min", "fz", .{ d(&.{ 0, 0 }), 2, d(&.{ 2, 6 }), 2, d(&.{ 1, 1 }), 2 } },
    .{ "mlx_slice_update_prod", "fz", .{ d(&.{ 0, 0 }), 2, d(&.{ 2, 6 }), 2, d(&.{ 1, 1 }), 2 } },
    .{ "mlx_concatenate", "fnu", .{} },
    .{ "mlx_concatenate_axis", "fgu", .{1} },
    .{ "mlx_concatenate_axis", "f", .{0} },
    .{ "mlx_stack", "fg", .{} },
    .{ "mlx_stack_axis", "fn", .{-1} },
    .{ "mlx_split", "f", .{ 3, 1 } },
    .{ "mlx_split_sections", "f", .{ d(&.{ 1, 4 }), 2, 1 } },
    .{ "mlx_unstack", "f", .{} },
    .{ "mlx_unstack_axis", "f", .{1} },
    .{ "mlx_sort_axis", "f", .{1} },
    .{ "mlx_argsort_axis", "n", .{0} },
    .{ "mlx_partition", "f", .{3} },
    .{ "mlx_partition_axis", "f", .{ 2, 1 } },
    .{ "mlx_argpartition", "f", .{3} },
    .{ "mlx_argpartition_axis", "f", .{ 2, 1 } },
    .{ "mlx_topk", "f", .{3} },
    .{ "mlx_topk_axis", "f", .{ 2, 1 } },
    .{ "mlx_pad", "fz", .{ d(&.{ 0, 1 }), 2, d(&.{ 1, 0 }), 2, d(&.{ 0, 2 }), 2, "constant" } },
    .{ "mlx_pad", "fz", .{ d(&.{ 0, 1 }), 2, d(&.{ 1, 0 }), 2, d(&.{ 0, 2 }), 2, "edge" } },
    .{ "mlx_pad_symmetric", "fz", .{ 1, "constant" } },
    .{ "mlx_searchsorted", "of", .{"left"} },
    .{ "mlx_searchsorted", "on", .{"right"} },
};

const cases4 = .{
    .{ "mlx_matmul", "fm", .{} },
    .{ "mlx_matmul", "um", .{} },
    .{ "mlx_matmul", "3v", .{} },
    .{ "mlx_gather_mm", "3MGG", .{false} },
    .{ "mlx_block_masked_mm", "fmxxx", .{32} },
    .{ "mlx_addmm", "zfm", .{ 2, 0.5 } },
    .{ "mlx_outer", "vw", .{} },
    .{ "mlx_inner", "fg", .{} },
    .{ "mlx_inner", "zf", .{} },
    .{ "mlx_vecdot", "fg", .{-1} },
    .{ "mlx_kron", "vf", .{} },
    .{ "mlx_tensordot", "fg", .{ d(&.{0}), 1, d(&.{0}), 1 } },
    .{ "mlx_tensordot_axis", "fm", .{1} },
    .{ "mlx_einsum", "fm", .{"ij,jk->ik"} },
    .{ "mlx_conv1d", "3K"[0..1] ++ "3", .{ 1, 0, 1, 1 } },
    .{ "mlx_conv2d", "CK", .{ 1, 1, 0, 0, 1, 1, 1 } },
    .{ "mlx_conv_general", "CK", .{ d(&.{ 1, 1 }), 2, d(&.{ 1, 0 }), 2, d(&.{ 0, 1 }), 2, d(&.{ 1, 1 }), 2, d(&.{ 1, 1 }), 2, 1, false } },
    .{ "mlx_fast_rms_norm", "fv", .{1e-5} },
    .{ "mlx_fast_rms_norm", "u", .{1e-5} },
    .{ "mlx_fast_layer_norm", "fvw", .{1e-5} },
    .{ "mlx_fast_layer_norm", "u", .{1e-5} },
    .{ "mlx_linspace", "", .{ 0.1, 2.3, 7, .float32 } },
    .{ "mlx_linspace", "", .{ 0.1, 2.3, 1, .float32 } },
    .{ "mlx_linspace", "", .{ 0.1, 2.3, 1, .bfloat16 } },
    .{ "mlx_linspace_endpoint", "", .{ -1.0, 2.0, 5, false, .bfloat16 } },
    .{ "mlx_arange", "", .{ 0, 7, 2, .float32 } },
    .{ "mlx_hamming", "", .{9} },
    .{ "mlx_hanning", "", .{9} },
    .{ "mlx_bartlett", "", .{9} },
    .{ "mlx_blackman", "", .{9} },
    .{ "mlx_hamming", "", .{1} },
    .{ "mlx_full", "z", .{ d(&.{ 2, 3 }), 2, .bfloat16 } },
    .{ "mlx_full_like", "fz", .{.float32} },
    .{ "mlx_zeros", "", .{ d(&.{ 2, 3 }), 2, .int32 } },
    .{ "mlx_random_bits", "k", .{ d(&.{ 4, 5 }), 2, 4 } },
    .{ "mlx_random_uniform", "zok", .{ d(&.{ 4, 6 }), 2, .float32 } },
    .{ "mlx_random_uniform", "zok", .{ d(&.{ 4, 6 }), 2, .bfloat16 } },
    .{ "mlx_random_normal", "k", .{ d(&.{ 4, 6 }), 2, .float32, 0.5, 2 } },
    .{ "mlx_random_normal", "k", .{ d(&.{ 4, 6 }), 2, .bfloat16, 0, 1 } },
    .{ "mlx_random_normal_broadcast", "fpk", .{ d(&.{ 4, 6 }), 2, .float32 } },
    .{ "mlx_random_normal", "k", .{ d(&.{ 4, 6 }), 2, .complex64, 0.5, 2 } },
    .{ "mlx_random_normal_broadcast", "cck", .{ d(&.{ 4, 6 }), 2, .complex64 } },
    .{ "mlx_random_truncated_normal", "zok", .{ d(&.{ 4, 6 }), 2, .float32 } },
    .{ "mlx_random_bernoulli", "pk", .{ d(&.{ 4, 6 }), 2 } },
    .{ "mlx_random_randint", "njk", .{ d(&.{ 4, 6 }), 2, .int32 } },
    .{ "mlx_random_gumbel", "k", .{ d(&.{ 4, 6 }), 2, .float32 } },
    .{ "mlx_random_laplace", "k", .{ d(&.{ 4, 6 }), 2, .float32, 0.5, 2 } },
    .{ "mlx_random_categorical", "fk", .{-1} },
    .{ "mlx_random_categorical_shape", "vk", .{ 0, d(&.{5}), 1 } },
    .{ "mlx_random_categorical_num_samples", "fk", .{ -1, 5 } },
    .{ "mlx_random_permutation", "fk", .{0} },
    .{ "mlx_random_permutation_arange", "k", .{7} },
    .{ "mlx_random_split", "k", .{} },
    .{ "mlx_random_split_num", "k", .{3} },
    .{ "mlx_linalg_norm_l2", "f", .{ d(&.{1}), 1, true } },
    .{ "mlx_linalg_norm_l2", "f", .{ null, 0, true } },
    .{ "mlx_linalg_norm", "f", .{ 3.0, d(&.{1}), 1, false } },
    .{ "mlx_linalg_norm", "f", .{ 0.0, d(&.{0}), 1, false } },
    .{ "mlx_linalg_norm", "f", .{ std.math.inf(f64), d(&.{0}), 1, false } },
    .{ "mlx_linalg_norm", "f", .{ 1.0, d(&.{ 0, 1 }), 2, false } },
    .{ "mlx_linalg_norm", "f", .{ -std.math.inf(f64), d(&.{ 0, 1 }), 2, true } },
    .{ "mlx_linalg_norm_matrix", "f", .{ "fro", d(&.{ 0, 1 }), 2, false } },
    .{ "mlx_linalg_cross", "yY", .{-1} },
    .{ "mlx_hadamard_transform", "m", .{no_float} },
};

const cases5 = .{
    .{ "mlx_linalg_cholesky", "q", .{false} },
    .{ "mlx_linalg_inv", "q", .{} },
    .{ "mlx_linalg_tri_inv", "q", .{true} },
    .{ "mlx_linalg_cholesky_inv", "q", .{false} },
    .{ "mlx_linalg_solve", "qQ", .{} },
    .{ "mlx_linalg_solve_triangular", "qQ", .{true} },
    .{ "mlx_linalg_qr", "m", .{} },
    .{ "mlx_linalg_svd", "f", .{true} },
    .{ "mlx_linalg_svd", "m", .{false} },
    .{ "mlx_linalg_lu", "q", .{} },
    .{ "mlx_linalg_lu_factor", "q", .{} },
    .{ "mlx_linalg_eigh", "q", .{"L"} },
    .{ "mlx_linalg_eigvalsh", "q", .{"L"} },
    .{ "mlx_linalg_eig", "q", .{} },
    .{ "mlx_linalg_eigvals", "q", .{} },
    .{ "mlx_linalg_pinv", "f", .{} },
    .{ "mlx_linalg_det", "q", .{} },
    .{ "mlx_linalg_slogdet", "q", .{} },
    .{ "mlx_linalg_norm", "f", .{ 2.0, d(&.{ 0, 1 }), 2, false } },
    .{ "mlx_linalg_norm_matrix", "f", .{ "nuc", d(&.{ 0, 1 }), 2, true } },
};

/// Calls `f(name, inputs, tail, on_cpu)` for the operations of each area: `check`, or `checkUnread` below.
fn elementwise(comptime f: anytype) !void {
    try forEach(f, &.{ "mlx_exp", "mlx_tanh", "mlx_cos", "mlx_sin", "mlx_erf", "mlx_expm1", "mlx_arctan", "mlx_sinh", "mlx_cosh", "mlx_arcsinh", "mlx_sigmoid" }, &.{ "f", "u", "t", "n" }, .{});
    try forEach(f, &.{ "mlx_log", "mlx_log2", "mlx_log10", "mlx_log1p", "mlx_sqrt", "mlx_rsqrt", "mlx_arcsin", "mlx_arccos", "mlx_erfinv", "mlx_arctanh", "mlx_reciprocal", "mlx_degrees", "mlx_radians", "mlx_tan" }, &.{ "p", "j" }, .{});
    try forEach(f, &.{"mlx_arccosh"}, &.{"j"}, .{});
    try forEach(f, &.{ "mlx_abs", "mlx_sign", "mlx_negative", "mlx_square", "mlx_floor", "mlx_ceil", "mlx_trunc", "mlx_stop_gradient", "mlx_copy", "mlx_positive", "mlx_logical_not", "mlx_isnan", "mlx_isinf", "mlx_isposinf", "mlx_isneginf", "mlx_isfinite", "mlx_conjugate", "mlx_real", "mlx_imag" }, &.{ "f", "h", "n" }, .{});
    try forEach(f, &.{ "mlx_add", "mlx_subtract", "mlx_multiply", "mlx_divide", "mlx_maximum", "mlx_minimum", "mlx_logaddexp", "mlx_equal", "mlx_not_equal", "mlx_greater", "mlx_greater_equal", "mlx_less", "mlx_less_equal", "mlx_logical_and", "mlx_logical_or", "mlx_logical_xor", "mlx_arctan2" }, &.{ "fg", "fu", "un", "tz", "fv", "nj" }, .{});
    try forEach(f, &.{ "mlx_floor_divide", "mlx_remainder", "mlx_power" }, &.{ "pj", "jj", "pz" }, .{});
    try forEach(f, &.{ "mlx_exp", "mlx_log", "mlx_tanh", "mlx_sqrt", "mlx_abs", "mlx_real", "mlx_imag", "mlx_conjugate", "mlx_negative", "mlx_square", "mlx_isnan", "mlx_isinf", "mlx_isfinite" }, &.{"c"}, .{});
    try forEach(f, &.{ "mlx_add", "mlx_subtract", "mlx_multiply", "mlx_divide", "mlx_equal" }, &.{ "cc", "cf", "cz" }, .{});
    try forEach(f, &.{ "mlx_bitwise_and", "mlx_bitwise_or", "mlx_bitwise_xor", "mlx_left_shift", "mlx_right_shift" }, &.{ "jj", "bb" }, .{});
    inline for (cases1) |c| try f(c[0], c[1], c[2], false);
}

fn reductions(comptime f: anytype) !void {
    const names = [_][]const u8{ "mlx_sum", "mlx_prod", "mlx_max", "mlx_min", "mlx_all", "mlx_any", "mlx_mean", "mlx_logsumexp", "mlx_median", "mlx_count_nonzero" };
    inline for (names) |n| {
        try forEach(f, &.{n}, &.{ "f", "u" }, .{false});
        try forEach(f, &.{n ++ "_axis"}, &.{ "f", "t", "Q" }, .{ -1, true });
        try forEach(f, &.{n ++ "_axes"}, &.{ "3", "b" }, .{ d(&.{ 0, 1 }), 2, false });
    }
    try forEach(f, &.{ "mlx_argmax", "mlx_argmin" }, &.{ "f", "u" }, .{false});
    try forEach(f, &.{ "mlx_argmax_axis", "mlx_argmin_axis" }, &.{ "f", "t", "Q" }, .{ -1, true });
    try forEach(f, &.{ "mlx_var", "mlx_std" }, &.{ "f", "u", "n" }, .{ false, 1 });
    try forEach(f, &.{ "mlx_var_axis", "mlx_std_axis" }, &.{ "f", "t" }, .{ 0, true, 0 });
    try forEach(f, &.{ "mlx_var_axes", "mlx_std_axes" }, &.{"3"}, .{ d(&.{ 0, 2 }), 2, false, 0 });
    try forEach(f, &.{ "mlx_cumsum_axis", "mlx_cumprod_axis" }, &.{ "f", "t" }, .{ 1, false, true, no_dtype });
    try forEach(f, &.{ "mlx_cumsum", "mlx_cumprod" }, &.{"f"}, .{ true, false, no_dtype });
    try forEach(f, &.{ "mlx_cummax", "mlx_cummin", "mlx_logcumsumexp" }, &.{"f"}, .{ false, true });
    try forEach(f, &.{ "mlx_cummax_axis", "mlx_cummin_axis", "mlx_logcumsumexp_axis" }, &.{"n"}, .{ 0, false, true });
    inline for (cases2) |c| try f(c[0], c[1], c[2], false);
}

fn shapesAndIndices(comptime f: anytype) !void {
    try forEach(f, &.{ "mlx_transpose", "mlx_zeros_like", "mlx_ones_like", "mlx_matrix_transpose", "mlx_sort", "mlx_argsort", "mlx_squeeze" }, &.{ "f", "n", "t" }, .{});
    inline for (cases3) |c| try f(c[0], c[1], c[2], false);
}

fn products(comptime f: anytype) !void {
    inline for (cases4) |c| try f(c[0], c[1], c[2], false);
}

fn linalgOnCpu(comptime f: anytype) !void {
    inline for (cases5) |c| try f(c[0], c[1], c[2], true);
}

test "gpu: #1351 compiled elementwise operations match direct calls" {
    try elementwise(check);
}

test "gpu: #1351 compiled reductions match direct calls" {
    try reductions(check);
}

test "gpu: #1351 compiled shape and index operations match direct calls" {
    try shapesAndIndices(check);
}

test "gpu: #1351 compiled products, series, random numbers and norms match direct calls" {
    try products(check);
}

test "gpu: #1351 compiled linalg calls, whose shapes come from a rule, match direct calls" {
    try linalgOnCpu(check);
}

// ── The same operations on weights that nobody has read (#2465) ──────────────

/// Operations that `checkUnread` does not call, with the reason.
const not_called_unread = [_][]const u8{
    "mlx_depends", // gives its inputs themselves
    "mlx_fft_fftn", "mlx_fft_ifftn", "mlx_fft_rfftn", "mlx_fft_irfftn", // complex64, which is read at the load and has no pending form
    "mlx_fast_metal_kernel_apply", // needs a kernel: unread_weights.zig
    "mlx_fast_cuda_kernel_apply", // always refuses
};

const G32: m.mlx_optional_int = .{ .value = 32, .has_value = true };
const B4: m.mlx_optional_int = .{ .value = 4, .has_value = true };
const ROPE_BASE: m.mlx_optional_float = .{ .value = 10000, .has_value = true };

/// Operations that are not in the lists above, or not with what loaders give them.
const unread_cases = .{
    .{ "mlx_zeros_like_dtype", "f", .{.int32} },
    .{ "mlx_ones_like_dtype", "f", .{.int32} },
    .{ "mlx_astype", "h", .{.float32} },
    .{ "mlx_astype", "t", .{.bfloat16} },
    .{ "mlx_view", "B", .{.uint32} },
    .{ "mlx_from_fp8", "B", .{.float32} },
    .{ "mlx_from_fp8", "B", .{.bfloat16} },
    .{ "mlx_quantize", "A", .{ G32, B4, "affine" } },
    .{ "mlx_quantize", "A", .{ no_int, no_int, "mxfp4" } },
    .{ "mlx_dequantize", "WSS", .{ G32, B4, "affine", no_dtype } },
    .{ "mlx_dequantize", "WE", .{ no_int, no_int, "mxfp4", no_dtype } },
    .{ "mlx_quantized_matmul", "AWSS", .{ true, G32, B4, "affine" } },
    .{ "mlx_quantized_matmul_global_scale", "AWSS", .{ true, G32, B4, "affine" } },
    .{ "mlx_qqmm", "AWE", .{ G32, B4, "mxfp4" } },
    .{ "mlx_fast_rope", "C", .{ 6, false, ROPE_BASE, 1.0, 0 } },
    .{ "mlx_fast_scaled_dot_product_attention", "CCC", .{ 0.5, "", false } },
    .{ "mlx_fast_scaled_dot_product_attention_window", "CCC", .{ 0.5, -1, "", false } },
    .{ "mlx_fast_cross_entropy", "Al", .{} },
    .{ "mlx_fast_gated_delta_update", "DDFHH", .{} },
    .{ "mlx_fast_gated_delta_update_states", "DDFHH", .{ false, 0, false } },
    .{ "mlx_conv3d", "VU", .{ 1, 1, 1, 0, 0, 0, 1, 1, 1, 1 } },
    .{ "mlx_conv_transpose1d", "33", .{ 1, 0, 1, 0, 1 } },
    .{ "mlx_conv_transpose2d", "CK", .{ 1, 1, 0, 0, 1, 1, 0, 0, 1 } },
    .{ "mlx_conv_transpose3d", "VU", .{ 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1 } },
    .{ "mlx_fft_fftshift", "f", .{ d(&.{0}), 1 } },
    .{ "mlx_fft_ifftshift", "f", .{ d(&.{1}), 1 } },
    .{ "mlx_unique", "n", .{ 24, false, false, false } },
};

/// What `checkUnread` keeps between its calls. It goes on after a fault, so that one run lists all.
const Unread = struct {
    files: WeightFiles,
    saved: [128]bool = @splat(false),
    /// Operations that gave a result at least once.
    seen: std.StringHashMapUnmanaged(void) = .empty,
    n_calls: usize = 0,
    n_bad: usize = 0,

    var now: *Unread = undefined;

    fn bad(self: *Unread, comptime name: []const u8, comptime in: []const u8, comptime what: []const u8, args: anytype) void {
        self.n_bad += 1;
        std.debug.print("{s}({s}): " ++ what ++ "\n", .{ name, in } ++ args);
    }

    /// The inputs of these letters, each from a file of its own. The caller's pool frees them.
    fn load(self: *Unread, p: *Pool, comptime in: []const u8, out: *[in.len]Array) !void {
        for (in, out) |letter, *o| {
            // Only 't' is no dense array: the transpose of 'm'.
            const from = if (letter == 't') 'm' else letter;
            // By number: 'y' and 'Y' are one file on a Mac.
            var buf: [8]u8 = undefined;
            const name = try std.fmt.bufPrint(&buf, "{d}", .{from});
            if (!self.saved[from]) {
                var inputs: Inputs = .{};
                defer inputs.pool.deinit();
                try self.files.save(name, &.{try inputs.get(from)});
                self.saved[from] = true;
            }
            var loaded: [1]Array = undefined;
            try self.files.load(name, &loaded);
            o.* = p.keep(loaded[0]);
            if (letter == 't') {
                var x: Array = .{};
                try ok(m.mlx_transpose(&x, o.*, gpu()));
                o.* = p.keep(x);
            }
        }
    }

    const Given = struct {
        n: ?usize = null,
        arrays: [8]Array = undefined,
        text: [1024]u8 = undefined,
        text_len: usize = 0,

        /// Why the call was refused, if `n` is null.
        fn refusal(self: *const Given) []const u8 {
            return self.text[0..self.text_len];
        }
    };

    fn call(p: *Pool, comptime name: []const u8, comptime tail: anytype, in: []const Array, comptime n_in: usize) !Given {
        const args = m.mlx_vector_array_new_data(in.ptr, in.len);
        defer _ = m.mlx_vector_array_free(args);
        var res = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(res);
        var out: Given = .{};
        m.installErrorHandler();
        _ = m.takeError(&out.text); // an earlier call may have left one
        if (Body(name, n_in, tail, false).call(&res, args, null) != 0) {
            out.text_len = if (m.takeError(&out.text)) |t| t.len else 0;
            return out;
        }
        out.n = m.mlx_vector_array_size(res);
        for (out.arrays[0..out.n.?], 0..) |*o, i| {
            var a: Array = .{};
            try ok(m.mlx_vector_array_get(&a, res, i));
            o.* = p.keep(a);
        }
        return out;
    }
};

fn activeMemory() usize {
    var n: usize = 0;
    _ = m.mlx_get_active_memory(&n);
    return n;
}

/// The operation reads and allocates nothing, and its result has the bits of the same call on weights that were read first.
fn checkUnread(comptime name: []const u8, comptime in: []const u8, comptime tail: anytype, comptime on_cpu: bool) !void {
    const u = Unread.now;
    if (on_cpu or in.len == 0 or comptime (m.waiting.neverWaits(name) or std.mem.indexOfScalar(u8, in, 'c') != null)) {
        // Linear algebra runs on the CPU stream alone, and calls there read at once.
        if (on_cpu) try u.seen.put(std.testing.allocator, name, {});
        return;
    }
    u.n_calls += 1;
    errdefer std.debug.print("{s}({s})\n", .{ name, in });

    var p: Pool = .{};
    defer p.deinit();
    var read: [in.len]Array = undefined;
    try u.load(&p, in, &read);
    for (read) |a| try ok(m.mlx_array_eval(a));
    const want = try Unread.call(&p, name, tail, &read, in.len);
    if (want.n != null) try u.seen.put(std.testing.allocator, name, {});

    var unread: [in.len]Array = undefined;
    try u.load(&p, in, &unread);
    const early = m.waiting.ran_early.load(.monotonic);
    const before = activeMemory();
    for (0..2) |round| {
        var results: Pool = .{};
        defer results.deinit();
        const got = try Unread.call(&results, name, tail, &unread, in.len);
        if (!std.meta.eql(want.n, got.n)) return u.bad(name, in, "gives {?d} results and not {?d}: {s}", .{ got.n, want.n, got.refusal() });
        const n = want.n orelse {
            if (!std.mem.eql(u8, want.refusal(), got.refusal())) u.bad(name, in, "refuses with '{s}' and not with '{s}'", .{ got.refusal(), want.refusal() });
            return;
        };
        if (m.waiting.ran_early.load(.monotonic) != early) return u.bad(name, in, "tried to read while only shapes were asked for", .{});
        for (unread) |a| if (!m.isPendingFileLoadForTest(a)) return u.bad(name, in, "has read a weight", .{});
        const after = activeMemory();
        if (after != before) return u.bad(name, in, "has allocated {d} bytes", .{after -% before});
        if (round == 0) continue; // dropped, and nothing was read
        for (want.arrays[0..n], got.arrays[0..n]) |x, y| {
            sameArray(&results, x, y) catch |err| return u.bad(name, in, "gives another result: {s}", .{@errorName(err)});
        }
    }
}

fn takesArrays(comptime name: []const u8) bool {
    if (!std.mem.startsWith(u8, name, "mlx_") or std.mem.startsWith(u8, name, "mlx_io_") or std.mem.startsWith(u8, name, "mlx_map_")) return false;
    const info = @typeInfo(@TypeOf(m.compile_trace.declared(m, name)));
    if (info != .@"fn" or info.@"fn".return_type != c_int) return false;
    if (!m.compile_trace.isRecorded(name, @TypeOf(m.compile_trace.declared(m, name)))) return false;
    for (info.@"fn".param_types) |P| if (P.? == Array or P.? == Vector) return true;
    return false;
}

test "gpu: #2465 every operation on unread weights waits, and gives the bits of weights that were read first" {
    defer m.shutdown();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var u: Unread = .{ .files = .{ .folder = &tmp.sub_path } };
    defer u.seen.deinit(std.testing.allocator);
    Unread.now = &u;
    try elementwise(checkUnread);
    try reductions(checkUnread);
    try shapesAndIndices(checkUnread);
    try products(checkUnread);
    try linalgOnCpu(checkUnread);
    inline for (unread_cases) |c| try checkUnread(c[0], c[1], c[2], false);

    @setEvalBranchQuota(2_000_000);
    for (not_called_unread) |n| try u.seen.put(std.testing.allocator, n, {});
    inline for (@typeInfo(m).@"struct".decl_names) |n| {
        if (comptime !takesArrays(n) or m.waiting.neverWaits(n)) continue;
        if (!u.seen.contains(n)) u.bad(n, "", "no case of this test gives a result", .{});
    }
    std.debug.print("#2465: {d} calls on unread weights, {d} faults\n", .{ u.n_calls, u.n_bad });
    try expectEqual(@as(usize, 0), u.n_bad);
}

// ── MLX's groups and kernels ─────────────────────────────────────────────────

/// Small functions over the arguments, in the notation of a formula.
const Calc = struct {
    made: [1000]Array = @splat(.{}),
    n: usize = 0,
    failed: bool = false,
    fn deinit(self: *Calc) void {
        for (self.made[0..self.n]) |a| _ = m.mlx_array_free(a);
    }
    fn out(self: *Calc) *Array {
        self.n += 1;
        return &self.made[self.n - 1];
    }
    fn arg(self: *Calc, in: Vector, i: usize) Array {
        const o = self.out();
        self.failed = self.failed or m.mlx_vector_array_get(o, in, i) != 0;
        return o.*;
    }
    fn num(self: *Calc, v: f32) Array {
        const o = self.out();
        o.* = test_operands.mlxElements(f32, &.{v}, &.{}, .float32);
        return o.*;
    }
    /// A bf16 constant, as Python makes it for a bf16 array.
    fn half(self: *Calc, v: f32) Array {
        const bits = qs.f32ToBf16(v);
        const o = self.out();
        o.* = test_operands.mlxElements(u16, &.{bits}, &.{}, .bfloat16);
        return o.*;
    }
    fn do(self: *Calc, comptime name: []const u8, args: anytype) Array {
        const f = m.compile_trace.declared(m, name);
        const o = self.out();
        var full: std.meta.ArgsTuple(@TypeOf(f)) = undefined;
        full[0] = o;
        inline for (args, 1..) |a, i| full[i] = a;
        full[args.len + 1] = gpu();
        self.failed = self.failed or @call(.auto, f, full) != 0;
        return o.*;
    }
    fn add(self: *Calc, a: Array, b: Array) Array {
        return self.do("mlx_add", .{ a, b });
    }
    fn mul(self: *Calc, a: Array, b: Array) Array {
        return self.do("mlx_multiply", .{ a, b });
    }
    fn give(self: *Calc, res: *Vector, results: []const Array) c_int {
        defer self.deinit();
        if (self.failed) return -1;
        const v = m.mlx_vector_array_new_data(results.ptr, results.len);
        defer _ = m.mlx_vector_array_free(v);
        return m.mlx_vector_array_set(res, v);
    }
};

fn stats() m.compile_fuse.StatsSnapshot {
    return m.compile_fuse.statsSnapshot();
}

/// Runs `f` with MLX's kernels and with separate ones. The operations in `f` have the same bits in both.
fn checkKernels(f: Fn, args: []const Array, shapeless: bool, kernels: u64) !void {
    var pool: Pool = .{};
    defer pool.deinit();
    const c = try Compiled.init(f, null, shapeless);
    defer c.deinit();
    var want: [8]Array = undefined;
    var got: [8]Array = undefined;
    const n = try pool.apply(c.plain, args, &want);
    m.compile_kernel.setWhenMissingForTest(.wait);
    defer m.compile_kernel.setWhenMissingForTest(null);
    for (0..2) |_| {
        const before = stats();
        try expectEqual(n, try pool.apply(c.compiled, args, &got));
        try expectEqual(kernels, stats().generated_total - before.generated_total);
        try expectEqual(before.unfused_total, stats().unfused_total);
        for (want[0..n], got[0..n]) |x, y| try sameArray(&pool, x, y);
    }
}

fn twoResults(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const a = c.arg(in, 0);
    const b = c.arg(in, 1);
    const sum = c.add(a, b);
    const y = c.do("mlx_maximum", .{ c.do("mlx_abs", .{sum}), c.num(0.25) });
    return c.give(res, &.{ y, c.do("mlx_negative", .{c.do("mlx_subtract", .{ sum, a })}) });
}

fn complexResult(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const y = c.mul(c.add(c.arg(in, 0), c.num(2)), c.arg(in, 1));
    return c.give(res, &.{ c.do("mlx_negative", .{y}), c.do("mlx_real", .{y}) });
}

test "gpu: #1351 the kernel of a group reads every layout as MLX does" {
    var pool: Pool = .{};
    defer pool.deinit();
    var v: [2 * 3 * 2 * 3 * 2 * 3 * 2]f32 = undefined;
    for (&v, 0..) |*x, i| x.* = (@as(f32, @floatFromInt((i * 53 + 7) % 211)) - 100) / 16;
    const s = gpu();
    const dims = [_]c_int{ 2, 3, 2, 3, 2, 3, 2 };
    for (1..dims.len + 1) |nd| {
        var total: usize = 1;
        for (dims[0..nd]) |x| total *= @intCast(x);
        const a = pool.of(f32, v[0..total], dims[0..nd], .float32);
        // The axes in another order give strides that no two dimensions share.
        var from: [7]c_int = undefined;
        var order: [7]c_int = undefined;
        for (0..nd) |i| {
            const j = if (i % 2 == 0 and i + 1 < nd) i + 1 else if (i % 2 == 1) i - 1 else i;
            order[i] = @intCast(j);
            from[j] = dims[i];
        }
        var b: Array = .{};
        try ok(m.mlx_transpose_axes(&b, pool.of(f32, v[0..total], from[0..nd], .float32), &order, nd, s));
        _ = pool.keep(b);
        var reversed: Array = .{};
        try ok(m.mlx_flip(&reversed, a, s));
        _ = pool.keep(reversed);
        const one = pool.of(f32, v[3..5], dims[nd - 1 .. nd][0..1], .float32);
        try checkKernels(twoResults, &.{ a, a }, false, 1);
        try checkKernels(twoResults, &.{ a, b }, false, 1);
        try checkKernels(twoResults, &.{ b, b }, false, 1);
        try checkKernels(twoResults, &.{ a, reversed }, false, 1);
        if (dims[nd - 1] == 2) try checkKernels(twoResults, &.{ a, one }, true, 1);
    }
    const z = pool.of(f32, v[0..48], &.{ 4, 6 }, .complex64);
    try checkKernels(complexResult, &.{ z, z }, false, 1);
    // From 65,536 elements a thread handles several.
    const many = try std.testing.allocator.alloc(f32, 70_001);
    defer std.testing.allocator.free(many);
    for (many, 0..) |*x, i| x.* = @floatFromInt(i % 1009);
    inline for (.{ m.mlx_dtype.float32, .bfloat16, .int32, .uint8 }) |dt| {
        const big = try pool.as(many, &.{70_001}, dt);
        try checkKernels(twoResults, &.{ big, big }, false, 1);
    }
    const scalar = pool.of(f32, v[0..1], &.{}, .float32);
    // Without a broadcast of the constant MLX's rules give two groups.
    try checkKernels(twoResults, &.{ scalar, scalar }, false, 2);
    const none = pool.of(f32, v[0..0], &.{ 0, 3 }, .float32);
    const c = try Compiled.init(twoResults, null, false);
    defer c.deinit();
    var got: [2]Array = undefined;
    try expectEqual(2, try pool.apply(c.compiled, &.{ none, none }, &got));
    for (got) |x| try expectEqual(0, m.mlx_array_size(x));
}

test "gpu: #1681 a compiled function reads a view past element 2^32" {
    var memory: u64 = 0;
    var len: usize = @sizeOf(u64);
    try expectEqual(0, std.c.sysctlbyname("hw.memsize", &memory, &len, null, 0));
    if (memory < 16 << 30) {
        std.debug.print("skipped: needs 10 GiB of free memory, this machine has {d} GiB in all\n", .{memory >> 30});
        return error.SkipZigTest;
    }
    var pool: Pool = .{};
    defer pool.deinit();
    const row: usize = 1 << 30;
    const base = blk: {
        const host = try std.heap.page_allocator.alloc(u8, 5 * row);
        defer std.heap.page_allocator.free(host);
        for (0..5) |i| host[i * row] = @intCast(10 + i);
        break :blk pool.of(u8, host, &.{ 5, @intCast(row) }, .uint8);
    };
    var column: Array = .{};
    try ok(m.mlx_slice(&column, base, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 5, 1 }, 2, &[_]c_int{ 1, 1 }, 2, gpu()));
    _ = pool.keep(column);
    // Row 4 starts at element 2^32, which a 32-bit index turns into element 0.
    try std.testing.expectEqualSlices(u8, &.{ 10, 11, 12, 13, 14 }, try bytesOf(&pool, column));
    try checkKernels(twoResults, &.{ column, column }, false, 1);
}

/// `f` over 2^27 + 64 rows of two elements. At 32 threads a row that is more than 2^32 threads on one axis.
fn checkManyRows(f: *const fn (*Array, Array) c_int) !void {
    var pool: Pool = .{};
    defer pool.deinit();
    const rows: usize = (1 << 27) + 64;
    const one: u32 = @as(u16, @bitCast(@as(f16, 1)));
    var few: [7]u32 = undefined;
    for (&few, 1..) |*x, i| x.* = one | @as(u32, @as(u16, @bitCast(@as(f16, @floatFromInt(i + 1))))) << 16;
    // Whole blocks of the 7 rows are copied and compared: 2^27 rows one by one take long in Debug.
    var block: [7 * 4096]u32 = undefined;
    const x = blk: {
        const host = try std.heap.page_allocator.alloc(u32, rows);
        defer std.heap.page_allocator.free(host);
        for (&block, 0..) |*b, i| b.* = few[i % 7];
        var at: usize = 0;
        while (at < rows) : (at += block.len) {
            const n = @min(block.len, rows - at);
            @memcpy(host[at..][0..n], block[0..n]);
        }
        break :blk pool.of(u32, host, &.{ @intCast(rows), 2 }, .float16);
    };
    var want: Array = .{};
    try expectEqual(0, f(&want, pool.of(u32, &few, &.{ 7, 2 }, .float16)));
    _ = pool.keep(want);
    var got: Array = .{};
    try expectEqual(0, f(&got, x));
    _ = pool.keep(got);
    const w = std.mem.bytesAsSlice(u32, try bytesOf(&pool, want));
    const g = std.mem.bytesAsSlice(u32, try bytesOf(&pool, got));
    try expectEqual(rows, g.len);
    for (&block, 0..) |*b, i| b.* = w[i % 7];
    var at: usize = 0;
    while (at < rows) : (at += block.len) {
        const n = @min(block.len, rows - at);
        if (std.mem.eql(u8, std.mem.sliceAsBytes(block[0..n]), std.mem.sliceAsBytes(g[at..][0..n]))) continue;
        for (block[0..n], g[at..][0..n], at..) |b, v, i| if (b != v) {
            std.debug.print("row {d} of {d} is wrong\n", .{ i, rows });
            return error.WrongRow;
        };
    }
}

test "gpu: #1681 rms_norm with more than 2^32 threads on one axis" {
    try checkManyRows(struct {
        fn f(res: *Array, x: Array) c_int {
            return m.mlx_fast_rms_norm(res, x, .{}, 1e-5, gpu());
        }
    }.f);
}

test "gpu: #1681 layer_norm with more than 2^32 threads on one axis" {
    try checkManyRows(struct {
        fn f(res: *Array, x: Array) c_int {
            return m.mlx_fast_layer_norm(res, x, .{}, .{}, 1e-5, gpu());
        }
    }.f);
}

test "gpu: #1681 softmax with more than 2^32 threads on one axis" {
    try checkManyRows(struct {
        fn f(res: *Array, x: Array) c_int {
            return m.mlx_softmax_axis(res, x, 1, false, gpu());
        }
    }.f);
}

fn onlyHere(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const x = c.arg(in, 0);
    return c.give(res, &.{c.mul(c.add(c.mul(x, c.num(1351)), c.num(1512)), x)});
}

/// `exp(tanh(x) * 0.37) / (x + 1.7)`: one kernel for it rounds differently from a kernel for each operation.
fn rounds(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const x = c.arg(in, 0);
    const e = c.do("mlx_exp", .{c.mul(c.do("mlx_tanh", .{x}), c.num(0.37))});
    return c.give(res, &.{c.do("mlx_divide", .{ e, c.add(x, c.num(1.7)) })});
}

test "gpu: #1351 the first call of a compiled function gives the bits of a later call" {
    var pool: Pool = .{};
    defer pool.deinit();
    var v: [4096]f32 = undefined;
    for (&v, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i)) / 777;
    const x = pool.of(f32, &v, &.{4096}, .float32);
    const f = try Compiled.init(rounds, null, false);
    defer f.deinit();
    const before = stats().generated_total;
    var first: [1]Array = undefined;
    _ = try pool.apply(f.compiled, &.{x}, &first);
    try expectEqual(before + 1, stats().generated_total);
    try expectEqual(0, m.mlx_array_eval(first[0]));
    _ = std.c.nanosleep(&.{ .sec = 2, .nsec = 0 }, null);
    var later: [1]Array = undefined;
    _ = try pool.apply(f.compiled, &.{x}, &later);
    try sameArray(&pool, first[0], later[0]);
}

test "gpu: #1351 a kernel is built once for all functions and shapes with the same text" {
    var pool: Pool = .{};
    defer pool.deinit();
    var v: [64]f32 = undefined;
    for (&v, 0..) |*x, i| x.* = @floatFromInt(i);
    var fs: [8]Compiled = undefined;
    for (&fs) |*f| f.* = try Compiled.init(onlyHere, null, false);
    defer for (fs) |f| f.deinit();
    var got: [1]Array = undefined;
    const builds = &m.compile_kernel.builds_total;
    const before = builds.load(.monotonic);
    const kernels = stats().generated_total;
    // The first call waits for the kernel, and the other functions and shapes find it.
    for (fs, 1..) |f, n| _ = try pool.apply(f.compiled, &.{pool.of(f32, v[0 .. 4 * n], &.{ 4, @intCast(n) }, .float32)}, &got);
    try expectEqual(kernels + fs.len, stats().generated_total);
    try expectEqual(before + 1, builds.load(.monotonic));
    const y = pool.of(f32, v[0..52], &.{ 4, 13 }, .float32);
    _ = try pool.apply(fs[5].compiled, &.{y}, &got);
    var want: [1]Array = undefined;
    _ = try pool.apply(fs[5].plain, &.{y}, &want);
    try sameArray(&pool, want[0], got[0]);
}

// Inkling 2 Mini's compiled functions (#1512). Their inputs are bf16 or f32 as in the model.

/// The operations in the name of MLX's kernel, in its order: AsType, Broadcast, Multiply, AsType, Broadcast, Divide, Tanh,
/// Multiply, Sigmoid, Multiply, Multiply, AsType, and the product back in bf16.
fn cappedGate(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const scale = c.do("mlx_astype", .{ c.arg(in, 1), .bfloat16 });
    const x = c.do("mlx_astype", .{ c.mul(c.arg(in, 0), scale), .float32 });
    const cap = c.arg(in, 2);
    const soft = c.mul(c.do("mlx_tanh", .{c.do("mlx_divide", .{ x, cap })}), cap);
    const gated = c.mul(soft, c.do("mlx_sigmoid", .{x}));
    const up = c.do("mlx_astype", .{ c.mul(c.arg(in, 3), scale), .float32 });
    return c.give(res, &.{c.do("mlx_astype", .{ c.mul(gated, up), .bfloat16 })});
}
fn gatedCast(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const a = c.do("mlx_astype", .{ c.arg(in, 0), .float32 });
    const b = c.do("mlx_sigmoid", .{c.do("mlx_astype", .{ c.arg(in, 1), .float32 })});
    return c.give(res, &.{c.do("mlx_astype", .{ c.mul(a, b), .bfloat16 })});
}
fn scaleTwice(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    return c.give(res, &.{c.mul(c.arg(in, 0), c.mul(c.arg(in, 1), c.arg(in, 2)))});
}
fn scaleOnce(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    return c.give(res, &.{c.mul(c.arg(in, 0), c.arg(in, 1))});
}

test "gpu: #1512 the compiled functions of Inkling 2 Mini are one kernel each" {
    var p: Pool = .{};
    defer p.deinit();
    var v: [120]f32 = undefined;
    for (&v, 0..) |*x, i| x.* = (@as(f32, @floatFromInt((i * 53 + 7) % 119)) - 60) / 7;
    const gate = try p.as(v[0..48], &.{ 2, 3, 8 }, .bfloat16);
    const x = try p.as(v[48..96], &.{ 2, 3, 8 }, .bfloat16);
    const row = try p.as(v[96..102], &.{ 2, 3, 1 }, .float32);
    const f = try p.as(v[0..48], &.{ 2, 3, 8 }, .float32);
    const one = try p.as(v[7..8], &.{1}, .float32);
    for ([_]bool{ false, true }) |shapeless| {
        // MLX counts the broadcasts of a shapeless function in the depth of a group, and splits this one.
        try checkKernels(cappedGate, &.{ gate, row, one, x }, shapeless, if (shapeless) 2 else 1);
        try checkKernels(gatedCast, &.{ gate, x }, shapeless, 1);
        try checkKernels(scaleTwice, &.{ f, row, one }, shapeless, 1);
        try checkKernels(scaleOnce, &.{ f, row }, shapeless, 1);
    }
}

// ── Blocks, values out of the middle, and shapeless calls ────────────────────

/// `n` times `nn.gelu_approx`. With `middle` also what goes into the last one.
fn GeluBlocks(comptime n: usize, comptime middle: bool) type {
    return struct {
        fn call(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
            var c: Calc = .{};
            var x = c.arg(in, 0);
            var last = x;
            for (0..n) |_| {
                last = x;
                const t = c.do("mlx_clip", .{ x, c.half(-10), c.half(10) });
                const cube = c.do("mlx_power", .{ t, c.half(3) });
                const u = c.add(c.half(1), c.do("mlx_tanh", .{c.mul(c.half(0.7978846), c.add(t, c.mul(c.half(0.044715), cube)))}));
                const stop = c.do("mlx_stop_gradient", .{u});
                x = c.add(c.mul(c.mul(c.half(0.5), x), stop), c.mul(c.mul(c.half(0.5), t), c.do("mlx_subtract", .{ u, stop })));
            }
            return c.give(res, if (middle) &.{ x, last } else &.{x});
        }
    };
}

/// How many kernels a function takes when each group has one, and that a second call is the same.
fn kernelsOf(p: *Pool, f: Fn, args: []const Array, out: []Array) !struct { generated: u64, prebuilt: u64, separate: u64 } {
    const c = try Compiled.init(f, null, false);
    defer c.deinit();
    m.compile_kernel.setWhenMissingForTest(.wait);
    defer m.compile_kernel.setWhenMissingForTest(null);
    const before = stats();
    const n = try p.apply(c.compiled, args, out);
    const after = stats();
    var again: [8]Array = undefined;
    try expectEqual(n, try p.apply(c.compiled, args, &again));
    for (out[0..n], again[0..n]) |x, y| try sameArray(p, x, y);
    return .{
        .generated = after.generated_total - before.generated_total,
        .prebuilt = after.fused_total - before.fused_total,
        .separate = after.unfused_total - before.unfused_total,
    };
}

test "gpu: #1351 compiled functions of 1, 3, 8 and 32 blocks, with a value out of the middle" {
    var p: Pool = .{};
    defer p.deinit();
    var v: [64]f32 = undefined;
    for (&v, 0..) |*x, i| x.* = (@as(f32, @floatFromInt(i)) - 30) / 9;
    const x = try p.as(&v, &.{ 4, 16 }, .bfloat16);
    inline for (.{ 1, 3, 8, 32 }) |n| {
        var alone: [8]Array = undefined;
        const c = try Compiled.init(&GeluBlocks(n, true).call, null, false);
        defer c.deinit();
        _ = try p.apply(c.plain, &.{x}, &alone);
        var got: [8]Array = undefined;
        inline for (.{ false, true }) |middle| {
            const k = try kernelsOf(&p, &GeluBlocks(n, middle).call, &.{x}, &got);
            try expectEqual(0, k.separate);
            // MLX's depth limit of 11 bounds what a kernel holds.
            try expect(k.generated + k.prebuilt >= 1 and k.generated + k.prebuilt <= 2 * n);
            // bf16 results are the same in fused and in separate kernels for these functions.
            try sameArray(&p, alone[0], got[0]);
            if (middle) try sameArray(&p, alone[1], got[1]);
        }
    }
}

fn addOneTimesTwo(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const x = c.arg(in, 0);
    return c.give(res, &.{c.mul(c.add(x, c.num(1)), c.num(2))});
}

test "gpu: #1562 compiled negative-stride contiguous view allocates row-contiguous output" {
    var p: Pool = .{};
    defer p.deinit();

    // base [4, 2, 4] -> transpose(0, 2, 1) -> [4, 4, 2] strides [8, 1, 4] (contiguous)
    // -> slice([2,0,0], [1,4,2], [-1,1,1]) -> [1, 4, 2] strides [-8, 1, 4]
    // flags.contiguous == true AND negative_strides == true.
    var v32: [32]f32 = undefined;
    for (&v32, 0..) |*x, i| x.* = @floatFromInt(i + 1);
    const base3 = p.of(f32, &v32, &.{ 4, 2, 4 }, .float32);
    const perm3 = [_]c_int{ 0, 2, 1 };
    var tr3: Array = .{};
    try ok(m.mlx_transpose_axes(&tr3, base3, &perm3, 3, gpu()));
    _ = p.keep(tr3);
    const st3 = [_]c_int{ 2, 0, 0 };
    const sp3 = [_]c_int{ 1, 4, 2 };
    const sr3 = [_]c_int{ -1, 1, 1 };
    var neg_tr: Array = .{};
    try ok(m.mlx_slice(&neg_tr, tr3, &st3, 3, &sp3, 3, &sr3, 3, gpu()));
    _ = p.keep(neg_tr);

    // Row-contiguous negative-stride view: [4, 4] -> slice([2,0], [1,4], [-1,1]) -> [1, 4] strides [-4, 1].
    const base2 = p.of(f32, v32[0..16], &.{ 4, 4 }, .float32);
    const st2 = [_]c_int{ 2, 0 };
    const sp2 = [_]c_int{ 1, 4 };
    const sr2 = [_]c_int{ -1, 1 };
    var neg_row: Array = .{};
    try ok(m.mlx_slice(&neg_row, base2, &st2, 2, &sp2, 2, &sr2, 2, gpu()));
    _ = p.keep(neg_row);

    inline for ([_]m.compile_kernel.WhenMissing{ .wait, .separate }) |mode| {
        m.compile_kernel.setWhenMissingForTest(mode);
        defer m.compile_kernel.setWhenMissingForTest(null);

        const f = try Compiled.init(addOneTimesTwo, null, false);
        defer f.deinit();

        var want3: [1]Array = undefined;
        var got3: [1]Array = undefined;
        _ = try p.apply(f.plain, &.{neg_tr}, &want3);
        const before = stats().generated_total;
        _ = try p.apply(f.compiled, &.{neg_tr}, &got3);
        if (mode == .wait) try expect(stats().generated_total > before);
        try sameArray(&p, want3[0], got3[0]);
        const s3 = m.mlx_array_strides(got3[0]);
        try std.testing.expectEqualSlices(usize, &.{ 8, 2, 1 }, s3[0..3]);

        const f2 = try Compiled.init(addOneTimesTwo, null, false);
        defer f2.deinit();
        var want2: [1]Array = undefined;
        var got2: [1]Array = undefined;
        _ = try p.apply(f2.plain, &.{neg_row}, &want2);
        _ = try p.apply(f2.compiled, &.{neg_row}, &got2);
        try sameArray(&p, want2[0], got2[0]);
        const s2 = m.mlx_array_strides(got2[0]);
        try std.testing.expectEqualSlices(usize, &.{ 4, 1 }, s2[0..2]);
    }
}

test "gpu: #1562 compiled 8D transposed, 7D flipped, and contiguous-then-strided on one closure" {
    m.compile_kernel.setWhenMissingForTest(.wait);
    defer m.compile_kernel.setWhenMissingForTest(null);

    const alloc = std.testing.allocator;
    var p: Pool = .{};
    defer p.deinit();

    // 1. Non-contiguous 8D transposed view (ndim=8 after collapse, large=false -> Variant.index() == 17).
    //    Pad the last axis to 3, permute all 8 axes so no neighbors collapse, and slice axis 0 to 2 so flags.contiguous == false.
    var v8p: [384]f32 = undefined;
    for (&v8p, 0..) |*x, i| x.* = @floatFromInt(i + 1);
    const base8p = p.of(f32, &v8p, &.{ 2, 2, 2, 2, 2, 2, 2, 3 }, .float32);
    const perm8 = [_]c_int{ 7, 5, 3, 1, 6, 4, 2, 0 };
    var tr8p: Array = .{};
    try ok(m.mlx_transpose_axes(&tr8p, base8p, &perm8, 8, gpu()));
    _ = p.keep(tr8p);
    const st8 = [_]c_int{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const sp8 = [_]c_int{ 2, 2, 2, 2, 2, 2, 2, 2 };
    const sr8 = [_]c_int{ 1, 1, 1, 1, 1, 1, 1, 1 };
    var tr8: Array = .{};
    try ok(m.mlx_slice(&tr8, tr8p, &st8, 8, &sp8, 8, &sr8, 8, gpu()));
    _ = p.keep(tr8);
    {
        const f = try Compiled.init(addOneTimesTwo, null, false);
        defer f.deinit();
        var want: [1]Array = undefined;
        var got: [1]Array = undefined;
        _ = try p.apply(f.plain, &.{tr8}, &want);
        const before = stats().generated_total;
        _ = try p.apply(f.compiled, &.{tr8}, &got);
        try expect(stats().generated_total > before);
        try sameArray(&p, want[0], got[0]);
    }

    // 2. 7D flipped view on alternating axes {0, 2, 4, 6} (all 7 axes stay uncollapsed, negative_strides=true -> Variant.index() == 16).
    const base7 = p.of(f32, v8p[0..128], &.{ 2, 2, 2, 2, 2, 2, 2 }, .float32);
    const flip_axes = [_]c_int{ 0, 2, 4, 6 };
    var flip7: Array = .{};
    try ok(m.mlx_flip_axes(&flip7, base7, &flip_axes, flip_axes.len, gpu()));
    _ = p.keep(flip7);
    {
        const f = try Compiled.init(addOneTimesTwo, null, false);
        defer f.deinit();
        var want: [1]Array = undefined;
        var got: [1]Array = undefined;
        _ = try p.apply(f.plain, &.{flip7}, &want);
        const before = stats().generated_total;
        _ = try p.apply(f.compiled, &.{flip7}, &got);
        try expect(stats().generated_total > before);
        try sameArray(&p, want[0], got[0]);
    }

    // 3a. Contiguous first (populates slot 0), then 7D flipped strided on the same closure (slot 16 -> wraps to slot 0 in ReleaseFast).
    {
        const f = try Compiled.init(addOneTimesTwo, null, false);
        defer f.deinit();
        var want_c: [1]Array = undefined;
        var got_c: [1]Array = undefined;
        _ = try p.apply(f.plain, &.{base7}, &want_c);
        _ = try p.apply(f.compiled, &.{base7}, &got_c);
        try sameArray(&p, want_c[0], got_c[0]);

        var want_s: [1]Array = undefined;
        var got_s: [1]Array = undefined;
        _ = try p.apply(f.plain, &.{flip7}, &want_s);
        const before = stats().generated_total;
        _ = try p.apply(f.compiled, &.{flip7}, &got_s);
        try expect(stats().generated_total > before);
        try sameArray(&p, want_s[0], got_s[0]);
    }

    // 3b. Wide contiguous first (>= 65536 elems, populates slot 1), then non-contiguous 8D transposed on the same closure (slot 17 -> wraps to slot 1 in ReleaseFast).
    {
        const n_wide: usize = 65536;
        const v_wide = try alloc.alloc(f32, n_wide);
        defer alloc.free(v_wide);
        for (v_wide, 0..) |*x, i| x.* = @floatFromInt((i % 251) + 1);
        const base8_wide = p.of(f32, v_wide, &.{ 4, 4, 4, 4, 4, 4, 4, 4 }, .float32);

        const n_wide_p: usize = 4 * 4 * 4 * 4 * 4 * 4 * 4 * 5;
        const v_wide_p = try alloc.alloc(f32, n_wide_p);
        defer alloc.free(v_wide_p);
        for (v_wide_p, 0..) |*x, i| x.* = @floatFromInt((i % 251) + 1);
        const base8_wide_p = p.of(f32, v_wide_p, &.{ 4, 4, 4, 4, 4, 4, 4, 5 }, .float32);
        var tr8_wide_p: Array = .{};
        try ok(m.mlx_transpose_axes(&tr8_wide_p, base8_wide_p, &perm8, 8, gpu()));
        _ = p.keep(tr8_wide_p);
        const sp8w = [_]c_int{ 4, 4, 4, 4, 4, 4, 4, 4 };
        var tr8_wide: Array = .{};
        try ok(m.mlx_slice(&tr8_wide, tr8_wide_p, &st8, 8, &sp8w, 8, &sr8, 8, gpu()));
        _ = p.keep(tr8_wide);

        const f = try Compiled.init(addOneTimesTwo, null, false);
        defer f.deinit();
        var want_c: [1]Array = undefined;
        var got_c: [1]Array = undefined;
        _ = try p.apply(f.plain, &.{base8_wide}, &want_c);
        _ = try p.apply(f.compiled, &.{base8_wide}, &got_c);
        try sameArray(&p, want_c[0], got_c[0]);

        var want_s: [1]Array = undefined;
        var got_s: [1]Array = undefined;
        _ = try p.apply(f.plain, &.{tr8_wide}, &want_s);
        const before = stats().generated_total;
        _ = try p.apply(f.compiled, &.{tr8_wide}, &got_s);
        try expect(stats().generated_total > before);
        try sameArray(&p, want_s[0], got_s[0]);
    }
}

var g_calls: usize = 0;

/// A shapeless compiled function gives what the function gives for each input, and is traced once.
fn checkShapeless(f: Fn, inputs: []const Array) !void {
    var p: Pool = .{};
    defer p.deinit();
    const c = try Compiled.init(f, null, true);
    defer c.deinit();
    var want: [4]Array = undefined;
    var got: [4]Array = undefined;
    g_calls = 0;
    for (inputs) |x| _ = try p.apply(c.compiled, &.{x}, &got);
    try expectEqual(1, g_calls);
    for (inputs) |x| {
        const n = try p.apply(c.plain, &.{x}, &want);
        g_calls = 0;
        try expectEqual(n, try p.apply(c.compiled, &.{x}, &got));
        try expectEqual(0, g_calls);
        for (want[0..n], got[0..n]) |a, b| try sameArray(&p, a, b);
    }
}

const no_shape_rule = .{ .{ "mlx_roll", .{ d(&.{1}), 1 }, "Split" }, .{ "mlx_flip", .{}, "Slice" }, .{ "mlx_topk_axis", .{ 1, -1 }, "Slice" } };

fn One(comptime name: []const u8, comptime tail: anytype) type {
    return struct {
        fn call(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
            g_calls += 1;
            var c: Calc = .{};
            return c.give(res, &.{c.do(name, .{c.arg(in, 0)} ++ tail)});
        }
    };
}

test "gpu: #1351 shapeless compiled calls use MLX's shape rules" {
    m.compile_kernel.setWhenMissingForTest(.separate);
    defer m.compile_kernel.setWhenMissingForTest(null);
    var p: Pool = .{};
    defer p.deinit();
    var v: [64]f32 = undefined;
    for (&v, 0..) |*x, i| x.* = (@as(f32, @floatFromInt((i * 37 + 11) % 61)) - 30) / 8;
    const two = [_]Array{ p.of(f32, v[0..8], &.{ 2, 4 }, .float32), p.of(f32, v[0..16], &.{ 2, 8 }, .float32), p.of(f32, v[0..15], &.{ 5, 3 }, .float32), p.of(f32, v[0..4], &.{ 1, 4 }, .float32) };
    inline for (.{ "mlx_mean_axis", "mlx_sum_axis", "mlx_max_axis", "mlx_logsumexp_axis", "mlx_all_axis", "mlx_argmax_axis" }) |n| {
        try checkShapeless(&One(n, .{ -1, false }).call, &two);
        try checkShapeless(&One(n, .{ 0, true }).call, &two);
    }
    inline for (.{ "mlx_var_axis", "mlx_std_axis" }) |n| try checkShapeless(&One(n, .{ -1, false, 0 }).call, &two);
    try checkShapeless(&One("mlx_mean", .{false}).call, &two);
    try checkShapeless(&One("mlx_flatten", .{ 0, -1 }).call, &two);
    inline for (.{ "mlx_cumsum", "mlx_cumprod" }) |n| try checkShapeless(&One(n, .{ false, true, no_dtype }).call, &two);
    inline for (.{ "mlx_cummax", "mlx_cummin", "mlx_logcumsumexp" }) |n| try checkShapeless(&One(n, .{ true, false }).call, &two);
    try checkShapeless(&One("mlx_softmax_axis", .{ -1, false }).call, &two);
    try checkShapeless(&One("mlx_sort_axis", .{-1}).call, &two);
    try checkShapeless(&One("mlx_transpose", .{}).call, &two);
    try checkShapeless(&One("mlx_reshape", .{ d(&.{ -1, 1 }), 2 }).call, &two);

    // A reshape to the shape that the array has at trace time is no operation for MLX, for any later shape.
    const c = try Compiled.init(&One("mlx_reshape", .{ d(&.{ 2, 3 }), 2 }).call, null, true);
    defer c.deinit();
    var got: [1]Array = undefined;
    _ = try p.apply(c.compiled, &.{p.of(f32, v[0..6], &.{ 2, 3 }, .float32)}, &got);
    _ = try p.apply(c.compiled, &.{p.of(f32, v[0..6], &.{ 3, 2 }, .float32)}, &got);
    try std.testing.expectEqualSlices(c_int, &.{ 3, 2 }, m.mlx_array_shape(got[0])[0..2]);

    // MLX has no shape rule for these, and refuses even the first call.
    inline for (no_shape_rule) |x| {
        const r = try Compiled.init(&One(x[0], x[1]).call, null, true);
        defer r.deinit();
        try expectRefusal(r, &.{two[0]}, "[Primitive::output_shapes] " ++ x[2] ++ " cannot infer output shapes.");
    }
}

/// What MLX 0.33.0 builds from a primitive without a shape rule, by function, and the first such primitive. In a shapeless
/// function it refuses these and nothing else.
const refused_shapeless = std.StaticStringMap([]const u8).initComptime(.{
    .{ "mlx_view", "View" },                            .{ "mlx_as_strided", "AsStrided" },                      .{ "mlx_eye", "Scatter" },
    .{ "mlx_identity", "Scatter" },                     .{ "mlx_diff", "Slice" },                                .{ "mlx_flip", "Slice" },
    .{ "mlx_flip_axis", "Slice" },                      .{ "mlx_flip_axes", "Slice" },                           .{ "mlx_slice", "Slice" },
    .{ "mlx_topk", "Slice" },                           .{ "mlx_topk_axis", "Slice" },                           .{ "mlx_roll", "Split" },
    .{ "mlx_roll_axis", "Split" },                      .{ "mlx_roll_axes", "Split" },                           .{ "mlx_split", "Split" },
    .{ "mlx_split_sections", "Split" },                 .{ "mlx_unstack", "Split" },                             .{ "mlx_unstack_axis", "Split" },
    .{ "mlx_linalg_cross", "Split" },                   .{ "mlx_block_masked_mm", "BlockMaskedMM" },             .{ "mlx_random_bits", "RandomBits" },
    .{ "mlx_random_uniform", "RandomBits" },            .{ "mlx_random_normal", "RandomBits" },                  .{ "mlx_random_normal_broadcast", "RandomBits" },
    .{ "mlx_random_truncated_normal", "RandomBits" },   .{ "mlx_random_bernoulli", "RandomBits" },               .{ "mlx_random_randint", "RandomBits" },
    .{ "mlx_random_gumbel", "RandomBits" },             .{ "mlx_random_laplace", "RandomBits" },                 .{ "mlx_random_categorical", "RandomBits" },
    .{ "mlx_random_categorical_shape", "RandomBits" },  .{ "mlx_random_categorical_num_samples", "RandomBits" }, .{ "mlx_random_permutation", "RandomBits" },
    .{ "mlx_random_permutation_arange", "RandomBits" }, .{ "mlx_random_split", "RandomBits" },                   .{ "mlx_random_split_num", "RandomBits" },
});

/// A shapeless compiled call gives what the function gives, or the refusal of primitive `refused`.
fn checkShapelessCase(comptime name: []const u8, comptime in: []const u8, comptime tail: anytype, refused: ?[]const u8) !void {
    errdefer std.debug.print("shapeless {s}({s})\n", .{ name, in });
    var inputs: Inputs = .{};
    defer inputs.pool.deinit();
    var args: [in.len]Array = undefined;
    for (&args, in) |*a, letter| a.* = try inputs.get(letter);
    const c = try Compiled.init(&Body(name, in.len, tail, false).call, null, true);
    defer c.deinit();
    if (refused) |primitive| {
        var text: [96]u8 = undefined;
        return expectRefusal(c, &args, try std.fmt.bufPrint(&text, "[Primitive::output_shapes] {s} cannot infer output shapes.", .{primitive}));
    }
    var want: [8]Array = undefined;
    var got: [8]Array = undefined;
    const n = try inputs.pool.apply(c.plain, &args, &want);
    for (0..2) |_| {
        try expectEqual(n, try inputs.pool.apply(c.compiled, &args, &got));
        for (want[0..n], got[0..n]) |x, y| try sameArray(&inputs.pool, x, y);
    }
}

const no_ints = d(&.{ 0, 0 });
/// MLX builds nothing for these, or only primitives with a shape rule.
const accepted_shapeless = .{
    .{ "mlx_broadcast_arrays", "zf", .{} },
    .{ "mlx_broadcast_arrays", "fz", .{} },
    .{ "mlx_broadcast_arrays", "fv", .{} },
    .{ "mlx_broadcast_arrays", "ff", .{} },
    .{ "mlx_broadcast_arrays", "f", .{} },
    .{ "mlx_slice", "f", .{ no_ints, 2, d(&.{ 4, 6 }), 2, d(&.{ 1, 1 }), 2 } },
    .{ "mlx_view", "f", .{.float32} },
    .{ "mlx_topk_axis", "f", .{ 6, 1 } },
    .{ "mlx_flip_axes", "f", .{ no_ints, 0 } },
    .{ "mlx_flip", "z", .{} },
    .{ "mlx_roll_axes", "f", .{ no_ints, 0, no_ints, 0 } },
    .{ "mlx_split", "f", .{ 1, 1 } },
    .{ "mlx_split_sections", "f", .{ no_ints, 0, 1 } },
    .{ "mlx_unstack_axis", "Q", .{1} },
    .{ "mlx_diag", "f", .{1} },
    .{ "mlx_diff", "f", .{ 0, 1 } },
    .{ "mlx_pad", "fz", .{ no_ints, 0, no_ints, 0, no_ints, 0, "edge" } },
    .{ "mlx_pad", "fz", .{ d(&.{ 0, 1 }), 2, no_ints, 2, no_ints, 2, "reflect" } },
    .{ "mlx_pad", "fz", .{ d(&.{ 0, 1 }), 2, no_ints, 2, no_ints, 2, "symmetric" } },
    .{ "mlx_pad_symmetric", "fz", .{ 0, "edge" } },
};

test "gpu: #1351 every operation in a shapeless function gives its result or MLX's refusal" {
    m.compile_kernel.setWhenMissingForTest(.separate);
    defer m.compile_kernel.setWhenMissingForTest(null);
    @setEvalBranchQuota(100_000);
    var failed: usize = 0;
    inline for (.{ cases1, cases2, cases3, cases4 }) |cases| inline for (cases) |x| {
        const pads = comptime std.mem.startsWith(u8, x[0], "mlx_pad");
        const refused: ?[]const u8 = if (comptime std.mem.eql(u8, x[0], "mlx_diag") and std.mem.eql(u8, x[1], "v"))
            "Scatter"
        else if (pads) (if (comptime std.mem.eql(u8, x[2][x[2].len - 1], "constant")) "Pad" else "Slice") else refused_shapeless.get(x[0]);
        checkShapelessCase(x[0], x[1], x[2], refused) catch |err| {
            std.debug.print("{s}\n", .{@errorName(err)});
            failed += 1;
        };
    };
    inline for (accepted_shapeless) |x| checkShapelessCase(x[0], x[1], x[2], null) catch |err| {
        std.debug.print("{s}\n", .{@errorName(err)});
        failed += 1;
    };
    try expectEqual(0, failed);
}

/// `b = broadcast_to(x, [3, 4, 6])` and what reads it; `b` is a result too.
fn broadcastAndReader(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const b = c.do("mlx_broadcast_to", .{ c.arg(in, 0), d(&.{ 3, 4, 6 }), 3 });
    return c.give(res, &.{ b, c.do("mlx_negative", .{b}) });
}
/// A broadcast of a broadcast, both read, the second one a result.
fn broadcastTwice(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const x = c.do("mlx_abs", .{c.arg(in, 0)});
    const b = c.do("mlx_broadcast_to", .{ c.do("mlx_broadcast_to", .{ x, d(&.{ 1, 4, 6 }), 3 }), d(&.{ 3, 4, 6 }), 3 });
    return c.give(res, &.{ c.add(b, b), b });
}
/// `broadcast_arrays`, both results and what reads both.
fn broadcastPair(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const args = m.mlx_vector_array_new_data(&[_]Array{ c.arg(in, 0), c.arg(in, 1) }, 2);
    defer _ = m.mlx_vector_array_free(args);
    var both = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(both);
    if (m.mlx_broadcast_arrays(&both, args, gpu()) != 0) return -1;
    const x = c.arg(both, 0);
    const y = c.arg(both, 1);
    return c.give(res, &.{ x, c.mul(x, y), y });
}

test "gpu: #1351 a broadcast that is a result of the function can be in a group" {
    defer m.compile_kernel.setWhenMissingForTest(null);
    inline for (.{ .separate, .wait }) |mode| {
        m.compile_kernel.setWhenMissingForTest(mode);
        inline for (.{ .{ &broadcastAndReader, "v" }, .{ &broadcastAndReader, "z" }, .{ &broadcastTwice, "v" }, .{ &broadcastTwice, "t" }, .{ &broadcastPair, "zf" }, .{ &broadcastPair, "fv" }, .{ &broadcastPair, "vt" } }) |x| {
            // MLX's shapeless kernel takes its shape from the inputs, not from the shape that `broadcast_to` was given.
            for ([_]bool{ false, true }) |shapeless| {
                if (shapeless and x[0] != &broadcastPair) continue;
                errdefer std.debug.print("{s} {s} shapeless={}\n", .{ @tagName(mode), x[1], shapeless });
                var inputs: Inputs = .{};
                defer inputs.pool.deinit();
                var args: [x[1].len]Array = undefined;
                for (&args, x[1]) |*a, letter| a.* = try inputs.get(letter);
                const c = try Compiled.init(x[0], null, shapeless);
                defer c.deinit();
                var want: [3]Array = undefined;
                var got: [3]Array = undefined;
                const n = try inputs.pool.apply(c.plain, &args, &want);
                for (0..2) |_| {
                    try expectEqual(n, try inputs.pool.apply(c.compiled, &args, &got));
                    for (want[0..n], got[0..n]) |a, b| try sameArray(&inputs.pool, a, b);
                }
            }
        }
    }
}

/// Functions with a group of operations around something that has a shape of its own.
const Shaped = struct {
    /// `-|op(-|x|)|`: the operation can go into the group before it, after it, or both.
    fn around(comptime name: []const u8, comptime tail: anytype) Fn {
        return &struct {
            fn call(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
                var c: Calc = .{};
                const x = c.do("mlx_negative", .{c.do("mlx_abs", .{c.arg(in, 0)})});
                const y = c.do(name, .{x} ++ tail);
                return c.give(res, &.{c.do("mlx_negative", .{c.do("mlx_abs", .{y})})});
            }
        }.call;
    }
    /// `|x| + op(shape)`: a constant of a fixed shape.
    fn plusConstant(comptime name: []const u8, comptime args: anytype) Fn {
        return &struct {
            fn call(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
                var c: Calc = .{};
                return c.give(res, &.{c.add(c.do("mlx_abs", .{c.arg(in, 0)}), c.do(name, args))});
            }
        }.call;
    }
    /// `x * sigmoid(x)` of a broadcast, which has a kernel made before.
    fn siluOfBroadcast(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
        var c: Calc = .{};
        const x = c.do("mlx_broadcast_to", .{ c.arg(in, 0), d(&.{ 3, 4, 6 }), 3 });
        return c.give(res, &.{c.mul(x, c.do("mlx_sigmoid", .{x}))});
    }
    /// Two results that read `x`, and only one of them `y`.
    fn twoResults(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
        var c: Calc = .{};
        const x = c.arg(in, 0);
        return c.give(res, &.{ c.do("mlx_abs", .{c.do("mlx_negative", .{x})}), c.add(x, c.arg(in, 1)) });
    }
    /// The same as `broadcastTo` on the CPU, for float64.
    fn broadcastToOnCpu(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
        const cpu = m.mlx_default_cpu_stream_new();
        var c: Calc = .{};
        const b = c.out();
        const y = c.out();
        c.failed = m.mlx_broadcast_to(b, c.arg(in, 0), d(&.{ 3, 4, 6 }), 3, cpu) != 0 or m.mlx_negative(y, b.*, cpu) != 0;
        return c.give(res, &.{ b.*, y.* });
    }
    fn broadcastTo(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
        var c: Calc = .{};
        const b = c.do("mlx_broadcast_to", .{ c.arg(in, 0), d(&.{ 3, 4, 6 }), 3 });
        return c.give(res, &.{ b, c.do("mlx_negative", .{b}) });
    }
};

/// The results for `then` of a function that was traced with `first`, on each way to run a group: as MLX's kernel, which has
/// the shape that MLX gives, and one by one.
fn sameOnEveryPath(f: Fn, shapeless: bool, first: []const Array, then: []const Array, want: ?[]const c_int) !void {
    var p: Pool = .{};
    defer p.deinit();
    defer m.compile_kernel.setWhenMissingForTest(null);
    var kernel: [3]Array = undefined;
    var n: usize = 0;
    inline for (.{ .wait, .separate }) |mode| {
        m.compile_kernel.setWhenMissingForTest(mode);
        errdefer std.debug.print("{s}\n", .{@tagName(mode)});
        const c = try Compiled.init(f, null, shapeless);
        defer c.deinit();
        var got: [3]Array = undefined;
        _ = try p.apply(c.compiled, first, &got);
        for (0..2) |_| {
            const k = try p.apply(c.compiled, then, &got);
            if (mode == .wait) {
                n = k;
                kernel = got;
            }
            try expectEqual(n, k);
            for (kernel[0..n], got[0..n]) |a, b| {
                try sameArray(&p, a, b);
                if (want) |shape| try std.testing.expectEqualSlices(c_int, shape, m.mlx_array_shape(b)[0..m.mlx_array_ndim(b)]);
            }
        }
    }
}

test "gpu: #1520 the shape of a compiled group does not depend on how the group runs" {
    var inputs: Inputs = .{};
    defer inputs.pool.deinit();
    const v = try inputs.get('v'); // [6]
    const f = try inputs.get('f'); // [4, 6]
    const t = try inputs.get('t'); // [4, 6], not row contiguous
    const x3 = try inputs.get('3'); // [2, 4, 6]
    const row = try inputs.pool.as(&.{ 0.5, -1, 2, 0.25, -3, 1 }, &.{ 1, 6 }, .float32);
    const complex = inputs.pool.of(f32, &.{ 1, 2, -3, 0.5, 0, -0.0, 4, -1, 2, 2, -5, 0.25 }, &.{ 1, 6 }, .complex64);
    const double = inputs.pool.keep(test_operands.mlxValuesF64(&.{ 1, -2, 0.1, 4, -0.0, 6 }, &.{ 1, 6 }));
    const six = &[_]c_int{6};
    const full = &[_]c_int{ 3, 4, 6 };
    var failed: usize = 0;

    // MLX gives each result of a group in a shapeless function the shape that the group's inputs have together
    // (`Compiled::output_shapes`), whatever `broadcast_to` was asked for.
    const Case = struct { name: []const u8, f: Fn, shapeless: bool, first: []const Array, then: []const Array, want: ?[]const c_int };
    const list = [_]Case{
        .{ .name = "broadcast_to", .f = &Shaped.broadcastTo, .shapeless = true, .first = &.{v}, .then = &.{v}, .want = six },
        .{ .name = "broadcast_to of another shape", .f = &Shaped.broadcastTo, .shapeless = true, .first = &.{v}, .then = &.{row}, .want = &.{ 1, 6 } },
        .{ .name = "broadcast_to in a chain", .f = Shaped.around("mlx_broadcast_to", .{ d(&.{ 3, 4, 6 }), 3 }), .shapeless = true, .first = &.{f}, .then = &.{t}, .want = &.{ 4, 6 } },
        .{ .name = "broadcast_to in silu", .f = &Shaped.siluOfBroadcast, .shapeless = true, .first = &.{v}, .then = &.{v}, .want = six },
        .{ .name = "two results", .f = &Shaped.twoResults, .shapeless = true, .first = &.{ f, f }, .then = &.{ row, f }, .want = &.{ 4, 6 } },
        .{ .name = "two results, transposed", .f = &Shaped.twoResults, .shapeless = true, .first = &.{ f, f }, .then = &.{ row, t }, .want = &.{ 4, 6 } },
        // With fixed shapes the traced one counts.
        .{ .name = "fixed broadcast_to", .f = &Shaped.broadcastTo, .shapeless = false, .first = &.{v}, .then = &.{v}, .want = full },
        .{ .name = "fixed broadcast_to in a chain", .f = Shaped.around("mlx_broadcast_to", .{ d(&.{ 3, 4, 6 }), 3 }), .shapeless = false, .first = &.{t}, .then = &.{t}, .want = full },
        .{ .name = "fixed broadcast_to in silu", .f = &Shaped.siluOfBroadcast, .shapeless = false, .first = &.{v}, .then = &.{v}, .want = full },
        .{ .name = "complex64", .f = &Shaped.broadcastTo, .shapeless = true, .first = &.{complex}, .then = &.{complex}, .want = &.{ 1, 6 } },
        .{ .name = "fixed complex64", .f = &Shaped.broadcastTo, .shapeless = false, .first = &.{complex}, .then = &.{complex}, .want = full },
        .{ .name = "float64", .f = &Shaped.broadcastToOnCpu, .shapeless = true, .first = &.{double}, .then = &.{double}, .want = &.{ 1, 6 } },
        .{ .name = "fixed float64", .f = &Shaped.broadcastToOnCpu, .shapeless = false, .first = &.{double}, .then = &.{double}, .want = full },
        // Every other operation with a shape, an axis list or a count of its own that a shapeless function takes.
        .{ .name = "reshape", .f = Shaped.around("mlx_reshape", .{ d(&.{ -1, 2 }), 2 }), .shapeless = true, .first = &.{f}, .then = &.{x3}, .want = null },
        .{ .name = "reshape to the traced shape", .f = Shaped.around("mlx_reshape", .{ d(&.{ 4, 6 }), 2 }), .shapeless = true, .first = &.{f}, .then = &.{row}, .want = null },
        .{ .name = "unflatten", .f = Shaped.around("mlx_unflatten", .{ -1, d(&.{ 2, 3 }), 2 }), .shapeless = true, .first = &.{f}, .then = &.{row}, .want = null },
        .{ .name = "flatten", .f = Shaped.around("mlx_flatten", .{ 0, -1 }), .shapeless = true, .first = &.{f}, .then = &.{row}, .want = null },
        .{ .name = "expand_dims", .f = Shaped.around("mlx_expand_dims_axes", .{ d(&.{ 0, 3 }), 2 }), .shapeless = true, .first = &.{f}, .then = &.{row}, .want = null },
        .{ .name = "tile", .f = Shaped.around("mlx_tile", .{ d(&.{ 2, 1 }), 2 }), .shapeless = true, .first = &.{f}, .then = &.{f}, .want = null },
        .{ .name = "repeat", .f = Shaped.around("mlx_repeat_axis", .{ 3, 1 }), .shapeless = true, .first = &.{f}, .then = &.{f}, .want = null },
        .{ .name = "zeros_like", .f = Shaped.around("mlx_zeros_like", .{}), .shapeless = true, .first = &.{f}, .then = &.{row}, .want = null },
        .{ .name = "tril", .f = Shaped.around("mlx_tril", .{0}), .shapeless = true, .first = &.{f}, .then = &.{f}, .want = null },
        .{ .name = "atleast_3d", .f = Shaped.around("mlx_atleast_3d", .{}), .shapeless = true, .first = &.{f}, .then = &.{row}, .want = null },
        .{ .name = "diagonal", .f = Shaped.around("mlx_diagonal", .{ 0, 0, 1 }), .shapeless = true, .first = &.{f}, .then = &.{f}, .want = null },
        .{ .name = "softmax", .f = Shaped.around("mlx_softmax_axis", .{ -1, false }), .shapeless = true, .first = &.{f}, .then = &.{row}, .want = null },
        .{ .name = "var", .f = Shaped.around("mlx_var_axis", .{ -1, true, 1 }), .shapeless = true, .first = &.{f}, .then = &.{row}, .want = null },
        .{ .name = "zeros", .f = Shaped.plusConstant("mlx_zeros", .{ d(&.{ 3, 1, 1 }), 3, .float32 }), .shapeless = true, .first = &.{f}, .then = &.{row}, .want = &.{ 3, 1, 6 } },
        .{ .name = "ones of one element", .f = Shaped.plusConstant("mlx_ones", .{ d(&.{ 1, 1, 1 }), 3, .float32 }), .shapeless = true, .first = &.{f}, .then = &.{v}, .want = &.{ 1, 1, 6 } },
        .{ .name = "arange", .f = Shaped.plusConstant("mlx_arange", .{ 0, 6, 1, .float32 }), .shapeless = true, .first = &.{f}, .then = &.{try inputs.pool.as(&.{ 1, 2 }, &.{ 2, 1 }, .float32)}, .want = &.{ 2, 6 } },
        .{ .name = "linspace", .f = Shaped.plusConstant("mlx_linspace", .{ 0.0, 1.0, 6, .float32 }), .shapeless = true, .first = &.{f}, .then = &.{row}, .want = &.{ 1, 6 } },
        .{ .name = "tri", .f = Shaped.plusConstant("mlx_tri", .{ 4, 6, 0, .float32 }), .shapeless = true, .first = &.{f}, .then = &.{row}, .want = &.{ 4, 6 } },
    };
    for (list) |c| sameOnEveryPath(c.f, c.shapeless, c.first, c.then, c.want) catch |err| {
        std.debug.print("{s}: {s}\n", .{ c.name, @errorName(err) });
        failed += 1;
    };
    try expectEqual(0, failed);

    // MLX refuses inputs that have no shape together, on every path.
    inline for (.{ .wait, .separate }) |mode| {
        m.compile_kernel.setWhenMissingForTest(mode);
        defer m.compile_kernel.setWhenMissingForTest(null);
        const c = try Compiled.init(&Shaped.twoResults, null, true);
        defer c.deinit();
        var got: [3]Array = undefined;
        _ = try inputs.pool.apply(c.compiled, &.{ f, f }, &got);
        try expectRefusal(c, &.{ f, try inputs.get('m') }, "[broadcast_shapes]");
    }
}

/// The input `(((0 .. n) % 7) - 3) / 4` of MLX's own tests, or its last axis reversed in memory order when `transposed`.
fn ramp(p: *Pool, dims: []const c_int, dt: m.mlx_dtype, transposed: bool) !Array {
    var v: [256]f32 = undefined;
    for (&v, 0..) |*x, i| x.* = (@as(f32, @floatFromInt(i % 7)) - 3) / 4;
    var n: usize = 1;
    for (dims) |x| n *= @intCast(x);
    const x = try p.as(v[0..n], dims, dt);
    if (!transposed) return x;
    var flipped: Array = .{};
    var packed_: Array = .{};
    var back: Array = .{};
    try ok(m.mlx_transpose(&flipped, x, gpu()));
    _ = p.keep(flipped);
    try ok(m.mlx_contiguous(&packed_, flipped, false, gpu()));
    _ = p.keep(packed_);
    try ok(m.mlx_transpose(&back, packed_, gpu()));
    return p.keep(back);
}

/// `x.reshape(x.shape[0] * x.shape[1], -1)`.
fn joinFirstTwo(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const x = c.arg(in, 0);
    const dims = [_]c_int{ m.mlx_array_dim(x, 0) * m.mlx_array_dim(x, 1), -1 };
    return c.give(res, &.{c.do("mlx_reshape", .{ x, &dims, 2 })});
}

/// `x * x.sum(-1, keepdims)`.
fn TimesSum(comptime keepdims: bool) type {
    return struct {
        fn call(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
            g_calls += 1;
            var c: Calc = .{};
            const x = c.arg(in, 0);
            return c.give(res, &.{c.mul(x, c.do("mlx_sum_axis", .{ x, -1, keepdims }))});
        }
    };
}

// The cases of MLX's `test_shapeless_compile_{scan,unflatten,unflatten_invalid_shape,with_reduction,with_reshape}`.
test "gpu: #1351 shapeless compiled calls pass the cases of MLX's own tests" {
    m.compile_kernel.setWhenMissingForTest(.separate);
    defer m.compile_kernel.setWhenMissingForTest(null);
    inline for (.{ 0, 1, -1 }) |axis| {
        inline for (.{ false, true }) |reverse| inline for (.{ false, true }) |inclusive| {
            var p: Pool = .{};
            defer p.deinit();
            var in: [4]Array = undefined;
            for (&in, [_][2]c_int{ .{ 3, 4 }, .{ 5, 7 }, .{ 1, 2 }, .{ 2, 1 } }) |*x, dims| x.* = try ramp(&p, &dims, .float32, false);
            inline for (.{ "mlx_cumsum_axis", "mlx_cumprod_axis" }) |n| try checkShapeless(&One(n, .{ axis, reverse, inclusive, no_dtype }).call, &in);
            inline for (.{ "mlx_cummin_axis", "mlx_cummax_axis", "mlx_logcumsumexp_axis" }) |n| try checkShapeless(&One(n, .{ axis, reverse, inclusive }).call, &in);
        };
        inline for (.{ &[_]c_int{ 2, -1 }, &[_]c_int{ -1, 2 }, &[_]c_int{ 2, -1, 2 }, &[_]c_int{-1} }) |to| for ([_]bool{ false, true }) |transposed| {
            var p: Pool = .{};
            defer p.deinit();
            var in: [5]Array = undefined;
            for (&in, [_]c_int{ 8, 12, 4, 0, 8 }) |*x, n| {
                var dims = [_]c_int{ 3, 3, 3 };
                dims[if (axis < 0) 2 else axis] = n;
                x.* = try ramp(&p, &dims, .float32, transposed);
            }
            try checkShapeless(&One("mlx_unflatten", .{ axis, to.ptr, to.len }).call, &in);
        };
    }
    var p: Pool = .{};
    defer p.deinit();
    var got: [1]Array = undefined;
    inline for (.{
        .{ &[_]c_int{ 2, -1 }, [_]c_int{ 3, 9 }, "axis 0 with size 9 into shape (2,4)." },
        .{ &[_]c_int{ 2, 4 }, [_]c_int{ 4, 12 }, "axis 0 with size 12 into shape (2,4)." },
        .{ &[_]c_int{8}, [_]c_int{ 4, 12 }, "axis 0 with size 12 into shape (8)." },
    }) |case| {
        const c = try Compiled.init(&One("mlx_unflatten", .{ 0, case[0].ptr, case[0].len }).call, null, true);
        defer c.deinit();
        const eight = try ramp(&p, &.{8}, .int32, false);
        _ = try p.apply(c.compiled, &.{eight}, &got);
        for (case[1]) |n| try expectRefusal(c, &.{try ramp(&p, &.{n}, .int32, false)}, "[Unflatten] Cannot unflatten axis 0 with size ");
        try expectRefusal(c, &.{try ramp(&p, &.{case[1][1]}, .int32, false)}, case[2]);
        _ = try p.apply(c.compiled, &.{eight}, &got);
    }
    for ([_][2]c_int{ .{ 0, -1 }, .{ -1, 0 }, .{ -1, -1 } }) |to| {
        var y: Array = .{};
        try expect(m.mlx_unflatten(&y, try ramp(&p, &.{0}, .float32, false), 0, &to, 2, gpu()) != 0);
    }

    try checkShapeless(&TimesSum(true).call, &.{ try ramp(&p, &.{ 3, 2 }, .int32, false), try ramp(&p, &.{ 1, 2 }, .int32, false) });
    try checkShapeless(&TimesSum(false).call, &.{try ramp(&p, &.{ 1, 2 }, .int32, false)});
    // The reduced axis is 1 long only in a later call, in a dense array, a strided one and another dtype.
    var strided: Array = .{};
    try ok(m.mlx_slice(&strided, try ramp(&p, &.{ 1, 16 }, .float32, false), d(&.{ 0, 0 }), 2, d(&.{ 1, 16 }), 2, d(&.{ 1, 2 }), 2, gpu()));
    _ = p.keep(strided);
    const later = [_]Array{ try ramp(&p, &.{ 4, 8 }, .float32, false), try ramp(&p, &.{ 1, 8 }, .float32, false), strided };
    try checkShapeless(&One("mlx_sum_axis", .{ 0, false }).call, &later);
    try checkShapeless(&One("mlx_sum_axis", .{ 0, false }).call, &.{ try ramp(&p, &.{ 3, 4 }, .bool_, false), try ramp(&p, &.{ 1, 4 }, .bool_, false) });
    try checkShapeless(&One("mlx_all_axis", .{ 0, false }).call, &.{ try ramp(&p, &.{ 3, 2 }, .float32, false), p.of(f32, &.{ -0.0, 1.5 }, &.{ 1, 2 }, .float32) });

    const c = try Compiled.init(joinFirstTwo, null, true);
    defer c.deinit();
    for ([_]c_int{ 4, 8 }) |n| {
        _ = try p.apply(c.compiled, &.{try ramp(&p, &.{ 2, 3, n }, .float32, false)}, &got);
        try std.testing.expectEqualSlices(c_int, &.{ 6, n }, m.mlx_array_shape(got[0])[0..2]);
    }
    try expectRefusal(c, &.{try ramp(&p, &.{ 5, 5, 5 }, .float32, false)}, "reshape"); // the text of the direct call
}

fn expectRefusal(c: Compiled, in: []const Array, text: []const u8) !void {
    const args = m.mlx_vector_array_new_data(in.ptr, in.len);
    defer _ = m.mlx_vector_array_free(args);
    var res = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(res);
    m.installErrorHandler();
    var buf: [1024]u8 = undefined;
    _ = m.takeError(&buf);
    try expect(m.mlx_closure_apply(&res, c.compiled, args) != 0);
    const got = m.takeError(&buf) orelse "";
    if (std.mem.indexOf(u8, got, text) == null) {
        std.debug.print("want: {s}\ngot:  {s}\n", .{ text, got });
        return error.WrongRefusal;
    }
}

// ── What a program may write into ────────────────────────────────────────────

const WRITTEN = 2048; // large enough for a buffer of its own

/// `x[0:2] + v` written over the first two elements of `x`, by the call that takes the buffer of an array nobody else holds.
fn writeFirstTwo(c: *Calc, x: Array, v: Array) Array {
    const part = c.do("mlx_slice", .{ x, d(&.{0}), 1, d(&.{2}), 1, d(&.{1}), 1 });
    return c.do("qsSliceUpdateDonate", .{ x, c.add(part, v), d(&.{0}), 1, d(&.{2}), 1, d(&.{1}), 1 });
}

fn writesCaptured(res: *Vector, in: Vector, payload: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const captured: *Array = @ptrCast(@alignCast(payload.?));
    return c.give(res, &.{writeFirstTwo(&c, captured.*, c.arg(in, 0))});
}
fn writesArgument(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    return c.give(res, &.{writeFirstTwo(&c, c.arg(in, 0), c.arg(in, 1))});
}
/// Both the written array and what was made from it before.
fn writesReadAgain(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const y = c.do("mlx_sort_axis", .{ c.arg(in, 0), 0 });
    return c.give(res, &.{ writeFirstTwo(&c, y, c.arg(in, 1)), y, c.do("mlx_sort_axis", .{ y, 0 }) });
}

fn firstThree(a: Array) ![3]f32 {
    try ok(m.mlx_array_eval(a));
    return (m.mlx_array_data_float32(a) orelse return error.NoData)[0..3].*;
}

test "gpu: #1351 a compiled function never writes into a captured array, an argument or an array that is read again" {
    var p: Pool = .{};
    defer p.deinit();
    const one = p.of(f32, &.{1}, &.{1}, .float32);
    var got: [3]Array = undefined;
    // Captured arrays that the program is the last to hold. The second is made from the argument before any function is
    // compiled, which MLX refuses and we do not see: it must stay as it is all the same.
    for ([_]bool{ false, true }) |from_argument| {
        if (from_argument) m.compile_trace.forgetForTest();
        var captured: Array = .{};
        try ok(m.mlx_zeros(&captured, &[_]c_int{WRITTEN}, 1, .float32, gpu()));
        if (from_argument) try ok(m.mlx_multiply(&captured, captured, one, gpu()));
        if (!from_argument) try ok(m.mlx_array_eval(captured));
        const f = try Compiled.init(writesCaptured, &captured, false);
        defer f.deinit();
        _ = try p.apply(f.compiled, &.{one}, &got);
        try expectEqual([3]f32{ 1, 1, 0 }, try firstThree(got[0]));
        _ = m.mlx_array_free(captured);
        for (0..3) |_| {
            _ = try p.apply(f.compiled, &.{one}, &got);
            try expectEqual([3]f32{ 1, 1, 0 }, try firstThree(got[0]));
        }
    }
    // An argument that only the caller's vector holds.
    {
        const f = try Compiled.init(writesArgument, null, false);
        defer f.deinit();
        var x: Array = .{};
        try ok(m.mlx_zeros(&x, &[_]c_int{WRITTEN}, 1, .float32, gpu()));
        try ok(m.mlx_array_eval(x));
        const args = m.mlx_vector_array_new_data(&[_]Array{ x, one }, 2);
        defer _ = m.mlx_vector_array_free(args);
        _ = m.mlx_array_free(x);
        for (0..3) |_| {
            var res = m.mlx_vector_array_new();
            defer _ = m.mlx_vector_array_free(res);
            try ok(m.mlx_closure_apply(&res, f.compiled, args));
            var y: Array = .{};
            try ok(m.mlx_vector_array_get(&y, res, 0));
            try expectEqual([3]f32{ 1, 1, 0 }, try firstThree(p.keep(y)));
        }
    }
    // A result inside the program that another step or the caller reads.
    {
        const f = try Compiled.init(writesReadAgain, null, false);
        defer f.deinit();
        var x: Array = .{};
        try ok(m.mlx_zeros(&x, &[_]c_int{WRITTEN}, 1, .float32, gpu()));
        _ = p.keep(x);
        for (0..2) |_| {
            _ = try p.apply(f.compiled, &.{ x, one }, &got);
            try expectEqual([3]f32{ 1, 1, 0 }, try firstThree(got[0]));
            for (got[1..]) |y| try expectEqual([3]f32{ 0, 0, 0 }, try firstThree(y));
        }
    }
}

/// A sum of zeros with two values written over its start: the second step can take the first one's buffer.
fn SumThenWrite(comptime write: []const u8, comptime read_again: bool) type {
    return struct {
        fn call(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
            var c: Calc = .{};
            const y = c.do("mlx_cumsum_axis", .{ c.arg(in, 0), 0, false, true, no_dtype });
            const z = c.do(write, .{ y, c.arg(in, 1), d(&.{0}), 1, d(&.{2}), 1, d(&.{1}), 1 });
            return c.give(res, if (read_again) &.{ z, y } else &.{z});
        }
    };
}

test "gpu: #1351 a compiled function reuses the buffer of a result that nobody reads again, and no other" {
    var p: Pool = .{};
    defer p.deinit();
    const N = 16 << 20;
    var x: Array = .{};
    try ok(m.mlx_zeros(&x, &[_]c_int{N}, 1, .float32, gpu()));
    _ = p.keep(x);
    try ok(m.mlx_array_eval(x));
    const two = p.of(f32, &.{ 3, 4 }, &.{2}, .float32);
    inline for (.{ "qsSliceUpdateDonate", "mlx_slice_update" }) |write| inline for (.{ false, true }) |read_again| {
        const f = try Compiled.init(&SumThenWrite(write, read_again).call, null, false);
        defer f.deinit();
        for (0..2) |_| {
            var before: usize = 0;
            var peak: usize = 0;
            var got: [2]Array = undefined;
            try ok(m.mlx_synchronize(gpu()));
            try ok(m.mlx_get_active_memory(&before));
            try ok(m.mlx_reset_peak_memory());
            const n = try p.apply(f.compiled, &.{ x, two }, &got);
            try expectEqual([3]f32{ 3, 4, 0 }, try firstThree(got[0]));
            if (n > 1) try expectEqual([3]f32{ 0, 0, 0 }, try firstThree(got[1]));
            try ok(m.mlx_get_peak_memory(&peak));
            const arrays = @as(f64, @floatFromInt(peak - before)) / (4 * N);
            try std.testing.expectApproxEqAbs(if (read_again) 2.0 else 1.0, arrays, 0.1);
        }
    };
}

fn silu(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const cpu = m.mlx_default_cpu_stream_new();
    const x = c.arg(in, 0);
    const gate = c.out();
    c.failed = c.failed or m.mlx_sigmoid(gate, x, cpu) != 0;
    const y = c.out();
    c.failed = c.failed or m.mlx_multiply(y, x, gate.*, cpu) != 0;
    return c.give(res, &.{y.*});
}

test "gpu: #1351 a compiled function on the CPU stream takes no GPU kernel" {
    var p: Pool = .{};
    defer p.deinit();
    const x = p.of(f32, &.{ -1, 0.5, 2 }, &.{3}, .float32);
    var got: [1]Array = undefined;
    const k = try kernelsOf(&p, silu, &.{x}, &got);
    try expectEqual(0, k.prebuilt + k.generated);
    try expectEqual(1, k.separate);
}

/// Counts its traces and asks for the default stream.
fn onDefaultStream(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    g_calls += 1;
    var c: Calc = .{};
    var device: m.mlx_device = .{};
    var stream: m.mlx_stream = .{};
    if (m.mlx_get_default_device(&device) != 0 or m.mlx_get_default_stream(&stream, device) != 0) return 1;
    const y = c.out();
    c.failed = c.failed or m.mlx_exp(y, c.arg(in, 0), stream) != 0;
    return c.give(res, &.{y.*});
}

test "gpu: #1351 a compiled function is traced again for another default stream" {
    var p: Pool = .{};
    defer p.deinit();
    const x = p.of(f32, &.{ -1, 0.5, 2 }, &.{3}, .float32);
    const f = try Compiled.init(onDefaultStream, null, false);
    defer f.deinit();
    var got: [1]Array = undefined;
    const cpu = m.mlx_device_new_type(.cpu, 0);
    defer _ = m.mlx_device_free(cpu);
    const on_gpu = m.mlx_device_new_type(.gpu, 0);
    defer _ = m.mlx_device_free(on_gpu);
    defer _ = m.mlx_set_default_device(on_gpu);
    g_calls = 0;
    for ([_]struct { m.mlx_device, usize }{ .{ on_gpu, 1 }, .{ on_gpu, 1 }, .{ cpu, 2 }, .{ on_gpu, 2 }, .{ cpu, 2 } }) |call| {
        try ok(m.mlx_set_default_device(call[0]));
        _ = try p.apply(f.compiled, &.{x}, &got);
        try expectEqual(call[1], g_calls);
    }
}

fn runsKernel(res: *Vector, in: Vector, payload: ?*anyopaque) callconv(.c) c_int {
    const k: *const m.mlx_fast_metal_kernel = @ptrCast(@alignCast(payload.?));
    const config = m.mlx_fast_metal_kernel_config_new();
    defer _ = m.mlx_fast_metal_kernel_config_free(config);
    if (m.mlx_fast_metal_kernel_config_add_output_arg(config, &[_]c_int{WRITTEN}, 1, .float32) != 0) return 1;
    if (m.mlx_fast_metal_kernel_config_set_grid(config, WRITTEN, 1, 1) != 0) return 1;
    if (m.mlx_fast_metal_kernel_config_set_thread_group(config, 64, 1, 1) != 0) return 1;
    return m.mlx_fast_metal_kernel_apply(res, k.*, in, config, gpu());
}

test "gpu: #1351 a kernel that writes into its inputs is refused in a compiled function" {
    const in_names = m.mlx_vector_string_new_data(&.{"w"}, 1);
    defer _ = m.mlx_vector_string_free(in_names);
    const out_names = m.mlx_vector_string_new_data(&.{"y"}, 1);
    defer _ = m.mlx_vector_string_free(out_names);
    var k = m.mlx_fast_metal_kernel_new("compile_writes_input", in_names, out_names,
        \\uint i = thread_position_in_grid.x;
        \\((device float*)w)[i] = 9.0f;
        \\y[i] = w[i];
    , "", true, false);
    defer _ = m.mlx_fast_metal_kernel_free(k);
    try m.setFastMetalKernelWriteMask(k.ctx, 0b1);
    var x: Array = .{};
    try ok(m.mlx_zeros(&x, &[_]c_int{WRITTEN}, 1, .float32, gpu()));
    defer _ = m.mlx_array_free(x);
    const f = try Compiled.init(runsKernel, &k, false);
    defer f.deinit();
    try expectRefusal(f, &.{x}, "[compile] A kernel that writes into its inputs cannot be part of a compiled function.");
    try expectEqual([3]f32{ 0, 0, 0 }, try firstThree(x));
}

// ── Refusals ─────────────────────────────────────────────────────────────────

var g_captured: Array = .{};

var g_was_called: bool = false;

fn notesCall(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    g_was_called = true;
    var c: Calc = .{};
    return c.give(res, &.{c.add(c.arg(in, 0), c.num(1))});
}

fn usesCaptured(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    return c.give(res, &.{c.add(c.arg(in, 0), g_captured)});
}

const UNCAPTURED = "[compile] Attempting to compile a function with uncaptured inputs is not allowed.";

test "gpu: #1351 a compiled function must not capture what was made from its argument" {
    var p: Pool = .{};
    defer p.deinit();
    var c: Calc = .{};
    defer c.deinit();
    var got: [1]Array = undefined;
    const f = try Compiled.init(usesCaptured, null, false);
    defer f.deinit();
    const x = p.of(f32, &.{ 1, 2, 3 }, &.{3}, .float32);
    const other = p.of(f32, &.{ 4, 5, 6 }, &.{3}, .float32);
    // The argument itself, also an evaluated one.
    g_captured = x;
    try expectRefusal(f, &.{x}, UNCAPTURED);
    // Two steps away and not evaluated.
    const y = c.add(x, c.num(1));
    g_captured = c.mul(y, c.num(2));
    try expectRefusal(f, &.{x}, UNCAPTURED);
    // MLX forgets how an array was made when it evaluates it or anything made from it.
    g_captured = y;
    const z = c.mul(y, c.num(2));
    try ok(m.mlx_array_eval(z));
    _ = try p.apply(f.compiled, &.{x}, &got);
    try sameArray(&p, c.add(x, y), got[0]);
    // An array that has nothing to do with the argument.
    g_captured = c.add(other, c.num(1));
    const g = try Compiled.init(usesCaptured, null, false);
    defer g.deinit();
    _ = try p.apply(g.compiled, &.{x}, &got);
    try sameArray(&p, c.add(x, g_captured), got[0]);
}

/// Two calls that differ only in which optional array is missing.
fn weightOrBias(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const x = c.arg(in, 0);
    const p = c.arg(in, 1);
    const none: Array = .{ .ctx = null };
    return c.give(res, &.{c.add(c.do("mlx_fast_layer_norm", .{ x, p, none, 1e-5 }), c.do("mlx_fast_layer_norm", .{ x, none, p, 1e-5 }))});
}

/// Its constant part is a group of its own. The function puts the end of it aside.
var g_put_aside: Array = .{};
fn putsAside(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const k = c.do("mlx_sort", .{c.do("mlx_negative", .{c.do("mlx_abs", .{c.add(g_captured, g_captured)})})});
    c.failed = c.failed or m.mlx_array_set(&g_put_aside, k) != 0;
    return c.give(res, &.{c.mul(c.do("mlx_abs", .{c.arg(in, 0)}), k)});
}

/// `x + 2`. The captured array goes into a sum that no result reads.
fn dropsCaptured(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const x = c.arg(in, 0);
    _ = c.add(x, g_captured);
    return c.give(res, &.{c.add(x, c.num(2))});
}

/// `(x + 2) + captured`.
fn addsTwoAndCaptured(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    return c.give(res, &.{c.add(c.add(c.arg(in, 0), c.num(2)), g_captured)});
}

/// 20 arrays that broadcast together, and their sum.
fn broadcastsMany(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    var all: [20]Array = undefined;
    for (&all, 0..) |*x, i| x.* = if (i % 2 == 0) c.arg(in, 0) else c.arg(in, 1);
    const vec = m.mlx_vector_array_new_data(&all, all.len);
    defer _ = m.mlx_vector_array_free(vec);
    var both = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(both);
    c.failed = c.failed or m.mlx_broadcast_arrays(&both, vec, gpu()) != 0;
    if (c.failed) return c.give(res, &.{});
    var sum = c.arg(both, 0);
    for (1..all.len) |i| sum = c.add(sum, c.arg(both, i));
    return c.give(res, &.{sum});
}

test "gpu: #1351 a compiled function knows which arrays each call was given" {
    var p: Pool = .{};
    defer p.deinit();
    var want: [1]Array = undefined;
    var got: [1]Array = undefined;
    const x = p.of(f32, &.{ 1, 2, 3, 5, -1, 0, 4, 2 }, &.{ 2, 4 }, .float32);
    const w = p.of(f32, &.{ 2, 0.5, -1, 3 }, &.{4}, .float32);
    {
        const f = try Compiled.init(weightOrBias, null, false);
        defer f.deinit();
        _ = try p.apply(f.plain, &.{ x, w }, &want);
        _ = try p.apply(f.compiled, &.{ x, w }, &got);
        try sameArray(&p, want[0], got[0]);
    }
    // An array without a value is refused before the function is called.
    g_was_called = false;
    const f = try Compiled.init(notesCall, null, false);
    defer f.deinit();
    const empty = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty);
    for (0..2) |_| try expectRefusal(f, &.{empty}, "expected a non-empty mlx_array");
    try expect(!g_was_called);
}

test "gpu: #1351 an array that a compiled function puts aside keeps its value" {
    var p: Pool = .{};
    defer p.deinit();
    defer _ = m.mlx_array_free(g_put_aside);
    g_captured = p.of(f32, &.{ 1, -2, 3 }, &.{3}, .float32);
    const x = p.of(f32, &.{ -1, 1, 2 }, &.{3}, .float32);
    const f = try Compiled.init(putsAside, null, false);
    defer f.deinit();
    var got: [1]Array = undefined;
    _ = try p.apply(f.compiled, &.{x}, &got);
    try sameArray(&p, p.of(f32, &.{ -6, -4, -4 }, &.{3}, .float32), got[0]);
    try sameArray(&p, p.of(f32, &.{ -6, -4, -2 }, &.{3}, .float32), g_put_aside);
}

test "gpu: #1351 an equal constant does not hide an uncaptured input" {
    var p: Pool = .{};
    defer p.deinit();
    const f = try Compiled.init(addsTwoAndCaptured, null, false);
    defer f.deinit();
    g_captured = p.of(f32, &.{2}, &.{}, .float32);
    try expectRefusal(f, &.{g_captured}, UNCAPTURED);
    // What no result reads does not count.
    const unused = try Compiled.init(dropsCaptured, null, false);
    defer unused.deinit();
    var got: [1]Array = undefined;
    _ = try p.apply(unused.compiled, &.{g_captured}, &got);
    try sameArray(&p, p.of(f32, &.{4}, &.{}, .float32), got[0]);
}

test "gpu: #1351 a compiled function broadcasts more than 16 arrays" {
    var p: Pool = .{};
    defer p.deinit();
    const x = p.of(f32, &.{ 1, 2, 3 }, &.{ 1, 3 }, .float32);
    const y = p.of(f32, &.{ 10, 20 }, &.{ 2, 1 }, .float32);
    for ([_]bool{ false, true }) |shapeless| {
        const f = try Compiled.init(broadcastsMany, null, shapeless);
        defer f.deinit();
        var got: [1]Array = undefined;
        _ = try p.apply(f.compiled, &.{ x, y }, &got);
        try sameArray(&p, p.of(f32, &.{ 110, 120, 130, 210, 220, 230 }, &.{ 2, 3 }, .float32), got[0]);
    }
}

var g_complex: [2]f32 = undefined;

fn infiniteComplex(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const k = c.out();
    k.* = test_operands.mlxElements([2]f32, &.{g_complex}, &.{}, .complex64);
    const x = c.arg(in, 0);
    return c.give(res, &.{c.add(c.add(x, k.*), x)});
}

test "gpu: #1351 a kernel takes a complex constant that is not finite" {
    var p: Pool = .{};
    defer p.deinit();
    const x = p.of(f32, &.{ 1, 2, -3, 4 }, &.{ 2, 2 }, .float32);
    var z: Array = .{};
    try ok(m.mlx_astype(&z, x, .complex64, gpu()));
    _ = p.keep(z);
    m.compile_kernel.setWhenMissingForTest(.wait);
    defer m.compile_kernel.setWhenMissingForTest(null);
    const inf = std.math.inf(f32);
    for ([_][2]f32{ .{ -inf, 1.5 }, .{ inf, std.math.nan(f32) } }) |value| {
        g_complex = value;
        var want: [1]Array = undefined;
        var got: [1]Array = undefined;
        const f = try Compiled.init(infiniteComplex, null, false);
        defer f.deinit();
        const before = stats().generated_total;
        _ = try p.apply(f.plain, &.{z}, &want);
        _ = try p.apply(f.compiled, &.{z}, &got);
        try expectEqual(before + 1, stats().generated_total);
        try sameArray(&p, want[0], got[0]);
    }
}

var g_reads: enum { eval, async_eval, item, text } = .eval;
var g_read_ok: bool = false;

/// Reads a value while it is traced. A failure of the read is the function's failure.
fn reads(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const x = c.arg(in, 0);
    const y = c.add(x, x);
    // What no argument goes into can be read, as in MLX.
    const constant = c.add(c.num(1), c.num(2));
    var three: f32 = 0;
    g_read_ok = m.mlx_array_item_float32(&three, constant) == 0 and three == 3;
    const vec = m.mlx_vector_array_new_value(y);
    defer _ = m.mlx_vector_array_free(vec);
    var v: f32 = 0;
    var s = m.mlx_string_new();
    defer _ = m.mlx_string_free(s);
    const rc = switch (g_reads) {
        .eval => m.mlx_eval(vec),
        .async_eval => m.mlx_async_eval(vec),
        .item => m.mlx_array_item_float32(&v, y),
        .text => m.mlx_array_tostring(&s, y),
    };
    if (rc != 0) {
        c.deinit();
        return rc;
    }
    return c.give(res, &.{y});
}

test "gpu: #1351 the value of a traced array cannot be read" {
    var p: Pool = .{};
    defer p.deinit();
    const x = p.of(f32, &.{2}, &.{}, .float32);
    var buf: [1024]u8 = undefined;
    for ([_]@TypeOf(g_reads){ .eval, .async_eval, .item, .text }) |how| {
        g_reads = how;
        const f = try Compiled.init(reads, null, false);
        defer f.deinit();
        const args = m.mlx_vector_array_new_value(x);
        defer _ = m.mlx_vector_array_free(args);
        var res = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(res);
        _ = m.takeError(&buf);
        try expect(m.mlx_closure_apply(&res, f.compiled, args) != 0);
        try expect(g_read_ok);
        const want = if (how == .async_eval) m.compile_trace.TRACED_ASYNC_EVAL else m.compile_trace.TRACED_EVAL;
        try std.testing.expectEqualStrings(want, m.takeError(&buf) orelse "");
    }
}

var g_leaked: Array = .{};

fn leaks(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const y = c.add(c.arg(in, 0), c.num(1));
    _ = m.mlx_array_set(&g_leaked, y);
    return c.give(res, &.{c.mul(y, y)});
}

test "gpu: #1351 a traced array that leaves its function has no value" {
    var p: Pool = .{};
    defer p.deinit();
    const f = try Compiled.init(leaks, null, false);
    defer f.deinit();
    var got: [1]Array = undefined;
    _ = try p.apply(f.compiled, &.{p.of(f32, &.{ 1, 2 }, &.{2}, .float32)}, &got);
    defer {
        _ = m.mlx_array_free(g_leaked);
        g_leaked = .{};
    }
    var buf: [1024]u8 = undefined;
    _ = m.takeError(&buf);
    try expect(m.mlx_array_eval(g_leaked) != 0);
    const text = m.takeError(&buf) orelse "";
    try expect(std.mem.indexOf(u8, text, "[eval] Attempting to eval an array without a primitive.") != null);
}

fn f64CpuTanhSigmoidAdd(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const cpu = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu);
    const x = c.arg(in, 0);
    const y = c.arg(in, 1);
    const tx = c.out();
    const sy = c.out();
    const sum = c.out();
    c.failed = c.failed or m.mlx_tanh(tx, x, cpu) != 0;
    c.failed = c.failed or m.mlx_sigmoid(sy, y, cpu) != 0;
    c.failed = c.failed or m.mlx_add(sum, tx.*, sy.*, cpu) != 0;
    return c.give(res, &.{sum.*});
}

test "gpu: #1295 compiled float64 CPU ops match stock with no host work during tracing" {
    var p: Pool = .{};
    defer p.deinit();

    const x1 = p.of(f64, &.{ 0.25, -0.5, 1.0, 2.0 }, &.{4}, .float64);
    const y1 = p.of(f64, &.{ -1.0, 0.0, 0.5, 1.5 }, &.{4}, .float64);
    const x2 = p.of(f64, &.{ 1.5, -2.0, 0.125, -0.75 }, &.{4}, .float64);
    const y2 = p.of(f64, &.{ 0.75, -0.25, 2.5, -1.5 }, &.{4}, .float64);

    // Stock MLX 0.33.0 CPU bit-exact reference for add(tanh(x), sigmoid(y)).
    const stock1 = [_]u64{ 0x3fe0718ab3d0e464, 0x3fa36561454ba868, 0x3ff6251544f41b92, 0x3ffc817128629e74 };
    const stock2 = [_]u64{ 0x3ff9596738088cb2, 0xbfe0d6a9f0d80f57, 0x3ff0c6a2819716ff, 0xbfdcf96baff8d678 };

    const f = try Compiled.init(f64CpuTanhSigmoidAdd, null, false);
    defer f.deinit();

    var want1: [1]Array = undefined;
    var want2: [1]Array = undefined;
    var got1: [1]Array = undefined;
    var got2: [1]Array = undefined;
    _ = try p.apply(f.plain, &.{ x1, y1 }, &want1);
    _ = try p.apply(f.plain, &.{ x2, y2 }, &want2);

    const zeros_before = m.compile_trace.runs_on_zeros.load(.monotonic);
    const k = try kernelsOf(&p, f64CpuTanhSigmoidAdd, &.{ x1, y1 }, &got1);
    try expectEqual(0, k.prebuilt + k.generated);
    try expectEqual(zeros_before, m.compile_trace.runs_on_zeros.load(.monotonic));
    try sameArray(&p, want1[0], got1[0]);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&stock1), try bytesOf(&p, got1[0]));

    // Compiled trace + replay on cached plan.
    _ = try p.apply(f.compiled, &.{ x1, y1 }, &got1);
    _ = try p.apply(f.compiled, &.{ x2, y2 }, &got2);
    try expectEqual(zeros_before, m.compile_trace.runs_on_zeros.load(.monotonic));
    try sameArray(&p, want1[0], got1[0]);
    try sameArray(&p, want2[0], got2[0]);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&stock2), try bytesOf(&p, got2[0]));

    // Shapeless compile across a second shape [3, 2].
    const f_sl = try Compiled.init(f64CpuTanhSigmoidAdd, null, true);
    defer f_sl.deinit();
    const x3 = p.of(f64, &.{ 0.5, -0.5, 1.0, -1.0, 0.25, 2.0 }, &.{ 3, 2 }, .float64);
    const y3 = p.of(f64, &.{ -0.25, 0.75, 0.0, 1.5, -1.0, 0.5 }, &.{ 3, 2 }, .float64);
    var want3: [1]Array = undefined;
    var got_sl1: [1]Array = undefined;
    var got_sl2: [1]Array = undefined;
    _ = try p.apply(f_sl.plain, &.{ x3, y3 }, &want3);
    _ = try p.apply(f_sl.compiled, &.{ x1, y1 }, &got_sl1);
    _ = try p.apply(f_sl.compiled, &.{ x3, y3 }, &got_sl2);
    try expectEqual(zeros_before, m.compile_trace.runs_on_zeros.load(.monotonic));
    try sameArray(&p, want1[0], got_sl1[0]);
    try sameArray(&p, want3[0], got_sl2[0]);

    // Refusal preserved during tracing: float64 op on GPU stream fails cleanly with no host work.
    const gpuTanh = struct {
        fn call(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
            var c: Calc = .{};
            const y = c.out();
            c.failed = c.failed or m.mlx_tanh(y, c.arg(in, 0), gpu()) != 0;
            return c.give(res, &.{y.*});
        }
    }.call;
    const f_gpu = try Compiled.init(gpuTanh, null, false);
    defer f_gpu.deinit();
    try expectRefusal(f_gpu, &.{x1}, "[mlx_tanh] float64 is not supported on the GPU");
    try expectEqual(zeros_before, m.compile_trace.runs_on_zeros.load(.monotonic));
}

fn checkF64Compiled(f: Fn, args1: []const Array, args2: []const Array) !void {
    var p: Pool = .{};
    defer p.deinit();
    const c = try Compiled.init(f, null, false);
    defer c.deinit();
    var want1: [16]Array = undefined;
    var want2: [16]Array = undefined;
    var got1: [16]Array = undefined;
    var got2: [16]Array = undefined;
    const n1 = try p.apply(c.plain, args1, &want1);
    const n2 = try p.apply(c.plain, args2, &want2);
    const zeros_before = m.compile_trace.runs_on_zeros.load(.monotonic);
    try expectEqual(n1, try p.apply(c.compiled, args1, &got1));
    try expectEqual(n2, try p.apply(c.compiled, args2, &got2));
    try expectEqual(zeros_before, m.compile_trace.runs_on_zeros.load(.monotonic));
    for (want1[0..n1], got1[0..n1]) |w, g| try sameArray(&p, w, g);
    for (want2[0..n2], got2[0..n2]) |w, g| try sameArray(&p, w, g);
}

fn f64CpuElemAndCompare(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const cpu = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu);
    const x = c.arg(in, 0);
    const y = c.arg(in, 1);
    const neg = c.out();
    const lnot = c.out();
    const isf = c.out();
    const cp = c.out();
    const prod = c.out();
    const eq = c.out();
    const lt = c.out();
    const land = c.out();
    const lor = c.out();
    const wh = c.out();
    const q = c.out();
    const r = c.out();
    c.failed = c.failed or m.mlx_negative(neg, x, cpu) != 0;
    c.failed = c.failed or m.mlx_logical_not(lnot, x, cpu) != 0;
    c.failed = c.failed or m.mlx_isfinite(isf, x, cpu) != 0;
    c.failed = c.failed or m.mlx_copy(cp, x, cpu) != 0;
    c.failed = c.failed or m.mlx_multiply(prod, x, y, cpu) != 0;
    c.failed = c.failed or m.mlx_equal(eq, x, y, cpu) != 0;
    c.failed = c.failed or m.mlx_less(lt, x, y, cpu) != 0;
    c.failed = c.failed or m.mlx_logical_and(land, x, y, cpu) != 0;
    c.failed = c.failed or m.mlx_logical_or(lor, x, y, cpu) != 0;
    c.failed = c.failed or m.mlx_where(wh, lt.*, x, y, cpu) != 0;
    var dm = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(dm);
    c.failed = c.failed or m.mlx_divmod(&dm, x, y, cpu) != 0;
    if (!c.failed) {
        c.failed = c.failed or m.mlx_vector_array_get(q, dm, 0) != 0;
        c.failed = c.failed or m.mlx_vector_array_get(r, dm, 1) != 0;
    }
    return c.give(res, &.{ neg.*, lnot.*, isf.*, cp.*, prod.*, eq.*, lt.*, land.*, lor.*, wh.*, q.*, r.* });
}

fn f64CpuIndexSortSearch(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const cpu = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu);
    const x = c.arg(in, 0); // [2, 3] f64
    const idx1 = c.arg(in, 1); // [2] int32
    const idx2 = c.arg(in, 2); // [2, 2] int32
    const seq = c.arg(in, 3); // [4] f64 sorted
    const amax = c.out();
    const amin = c.out();
    const tk = c.out();
    const tka = c.out();
    const srt = c.out();
    const asrt = c.out();
    const ss = c.out();
    c.failed = c.failed or m.mlx_argmax_axis(amax, x, 1, false, cpu) != 0;
    c.failed = c.failed or m.mlx_argmin_axis(amin, x, 1, true, cpu) != 0;
    c.failed = c.failed or m.mlx_take_axis(tk, x, idx1, 1, cpu) != 0;
    c.failed = c.failed or m.mlx_take_along_axis(tka, x, idx2, 1, cpu) != 0;
    c.failed = c.failed or m.mlx_sort_axis(srt, x, 1, cpu) != 0;
    c.failed = c.failed or m.mlx_argsort_axis(asrt, x, 1, cpu) != 0;
    c.failed = c.failed or m.mlx_searchsorted(ss, seq, x, "left", cpu) != 0;
    return c.give(res, &.{ amax.*, amin.*, tk.*, tka.*, srt.*, asrt.*, ss.* });
}

fn f64CpuReduceScanSoftmax(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const cpu = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu);
    const x = c.arg(in, 0);
    const ax = [_]c_int{1};
    const rsum = c.out();
    const rmax = c.out();
    const rany = c.out();
    const rall = c.out();
    const lse = c.out();
    const sm = c.out();
    const cs = c.out();
    const cp = c.out();
    const cmx = c.out();
    const cmn = c.out();
    const opt_none = m.mlx_optional_dtype.none();
    c.failed = c.failed or m.mlx_sum_axes(rsum, x, &ax, 1, false, cpu) != 0;
    c.failed = c.failed or m.mlx_max_axes(rmax, x, &ax, 1, true, cpu) != 0;
    c.failed = c.failed or m.mlx_any_axes(rany, x, &ax, 1, false, cpu) != 0;
    c.failed = c.failed or m.mlx_all_axes(rall, x, &ax, 1, true, cpu) != 0;
    c.failed = c.failed or m.mlx_logsumexp_axes(lse, x, &ax, 1, false, cpu) != 0;
    c.failed = c.failed or m.mlx_softmax_axes(sm, x, &ax, 1, false, cpu) != 0;
    c.failed = c.failed or m.mlx_cumsum_axis(cs, x, 1, false, true, opt_none, cpu) != 0;
    c.failed = c.failed or m.mlx_cumprod_axis(cp, x, 1, false, true, opt_none, cpu) != 0;
    c.failed = c.failed or m.mlx_cummax_axis(cmx, x, 1, false, true, cpu) != 0;
    c.failed = c.failed or m.mlx_cummin_axis(cmn, x, 1, false, true, cpu) != 0;
    return c.give(res, &.{ rsum.*, rmax.*, rany.*, rall.*, lse.*, sm.*, cs.*, cp.*, cmx.*, cmn.* });
}

fn f64CpuMatmulConvPadConcatCastFp8(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const cpu = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu);
    const a = c.arg(in, 0); // [2, 3] f64
    const b = c.arg(in, 1); // [3, 2] f64
    const bias = c.arg(in, 2); // [2, 2] f64
    const cin = c.arg(in, 3); // [1, 4, 2] f64
    const cwt = c.arg(in, 4); // [2, 2, 2] f64
    const pv = c.arg(in, 5); // scalar f64
    const mm = c.out();
    const am = c.out();
    const cv = c.out();
    const pd = c.out();
    const cc = c.out();
    const as32 = c.out();
    const back64 = c.out();
    const fp8 = c.out();
    const unfp8 = c.out();
    c.failed = c.failed or m.mlx_matmul(mm, a, b, cpu) != 0;
    c.failed = c.failed or m.mlx_addmm(am, bias, a, b, 1.5, 0.5, cpu) != 0;
    c.failed = c.failed or m.mlx_conv1d(cv, cin, cwt, 1, 0, 1, 1, cpu) != 0;
    const p_axes = [_]c_int{ 0, 1 };
    const p_lo = [_]c_int{ 1, 0 };
    const p_hi = [_]c_int{ 0, 1 };
    c.failed = c.failed or m.mlx_pad(pd, a, &p_axes, 2, &p_lo, 2, &p_hi, 2, pv, "constant", cpu) != 0;
    const cat_v = m.mlx_vector_array_new_data(&.{ a, a }, 2);
    defer _ = m.mlx_vector_array_free(cat_v);
    c.failed = c.failed or m.mlx_concatenate_axis(cc, cat_v, 0, cpu) != 0;
    c.failed = c.failed or m.mlx_astype(as32, a, .float32, cpu) != 0;
    c.failed = c.failed or m.mlx_astype(back64, as32.*, .float64, cpu) != 0;
    c.failed = c.failed or m.mlx_to_fp8(fp8, a, cpu) != 0;
    c.failed = c.failed or m.mlx_from_fp8(unfp8, fp8.*, .float64, cpu) != 0;
    return c.give(res, &.{ mm.*, am.*, cv.*, pd.*, cc.*, as32.*, back64.*, fp8.*, unfp8.* });
}

fn f64CpuCreationOps(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const cpu = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu);
    const x1d = c.arg(in, 0); // [4] f64
    const x2d = c.arg(in, 1); // [2, 3] f64
    const fill_s = c.arg(in, 2); // scalar f64
    const s1 = [_]c_int{4};
    const z = c.out();
    const o = c.out();
    const fl = c.out();
    const ar = c.out();
    const ls = c.out();
    const tr = c.out();
    const y0 = c.out();
    const y1 = c.out();
    const y2 = c.out();
    const y3 = c.out();
    const y4 = c.out();
    const y5 = c.out();
    c.failed = c.failed or m.mlx_zeros(z, &s1, 1, .float64, cpu) != 0;
    c.failed = c.failed or m.mlx_ones(o, &s1, 1, .float64, cpu) != 0;
    c.failed = c.failed or m.mlx_full(fl, &s1, 1, fill_s, .float64, cpu) != 0;
    c.failed = c.failed or m.mlx_arange(ar, 0.0, 2.0, 0.5, .float64, cpu) != 0;
    c.failed = c.failed or m.mlx_linspace(ls, -1.0, 2.0, 4, .float64, cpu) != 0;
    c.failed = c.failed or m.mlx_tri(tr, 2, 3, 0, .float64, cpu) != 0;
    c.failed = c.failed or m.mlx_add(y0, x1d, z.*, cpu) != 0;
    c.failed = c.failed or m.mlx_add(y1, x1d, o.*, cpu) != 0;
    c.failed = c.failed or m.mlx_add(y2, x1d, fl.*, cpu) != 0;
    c.failed = c.failed or m.mlx_add(y3, x1d, ar.*, cpu) != 0;
    c.failed = c.failed or m.mlx_add(y4, x1d, ls.*, cpu) != 0;
    c.failed = c.failed or m.mlx_add(y5, x2d, tr.*, cpu) != 0;
    return c.give(res, &.{ y0.*, y1.*, y2.*, y3.*, y4.*, y5.* });
}

test "gpu: #1295 compiled float64 CPU op sweep traces with zero host fallbacks" {
    var p: Pool = .{};
    defer p.deinit();

    // 1. Unary, binary, compare, where, divmod, copy
    const x1 = p.of(f64, &.{ 0.0, -2.5, 3.75, 1.25, -0.5, 4.5 }, &.{ 2, 3 }, .float64);
    const y1 = p.of(f64, &.{ 1.5, -1.0, 2.0, 1.25, 0.5, -2.0 }, &.{ 2, 3 }, .float64);
    const x2 = p.of(f64, &.{ -3.0, 0.0, 5.5, -1.25, 2.25, 0.75 }, &.{ 2, 3 }, .float64);
    const y2 = p.of(f64, &.{ 2.0, 1.5, -2.5, -1.25, 1.0, 0.5 }, &.{ 2, 3 }, .float64);
    try checkF64Compiled(f64CpuElemAndCompare, &.{ x1, y1 }, &.{ x2, y2 });

    // 2. Reductions (sum, max, any, all), logsumexp, softmax, scans (cumsum/prod/max/min)
    try checkF64Compiled(f64CpuReduceScanSoftmax, &.{x1}, &.{x2});

    // 3. Matmul, addmm, conv1d, pad, concatenate, astype (both directions), to_fp8/from_fp8
    const b1 = p.of(f64, &.{ 1.0, -0.5, 0.25, 2.0, -1.5, 0.75 }, &.{ 3, 2 }, .float64);
    const b2 = p.of(f64, &.{ -0.5, 1.25, 0.5, -1.0, 2.0, 0.25 }, &.{ 3, 2 }, .float64);
    const bias1 = p.of(f64, &.{ 0.5, -1.0, 2.0, 0.25 }, &.{ 2, 2 }, .float64);
    const bias2 = p.of(f64, &.{ -0.25, 0.75, -1.5, 1.0 }, &.{ 2, 2 }, .float64);
    const cin1 = p.of(f64, &.{ 1.0, -0.5, 0.25, 2.0, -1.0, 0.5, 1.5, -0.25 }, &.{ 1, 4, 2 }, .float64);
    const cin2 = p.of(f64, &.{ -0.5, 1.0, 1.5, -2.0, 0.25, -0.75, 0.5, 1.25 }, &.{ 1, 4, 2 }, .float64);
    const cwt1 = p.of(f64, &.{ 0.5, -0.25, 1.0, 0.75, -0.5, 1.25, 0.25, -1.0 }, &.{ 2, 2, 2 }, .float64);
    const cwt2 = p.of(f64, &.{ -0.75, 0.5, -0.25, 1.5, 1.0, -0.5, 0.75, 0.25 }, &.{ 2, 2, 2 }, .float64);
    const pv1 = p.of(f64, &.{3.25}, &.{}, .float64);
    const pv2 = p.of(f64, &.{-1.75}, &.{}, .float64);
    try checkF64Compiled(f64CpuMatmulConvPadConcatCastFp8, &.{ x1, b1, bias1, cin1, cwt1, pv1 }, &.{ x2, b2, bias2, cin2, cwt2, pv2 });

    // 4. Creation ops (zeros, ones, full, arange, linspace, tri)
    const v1 = p.of(f64, &.{ 0.25, -0.5, 1.0, 2.0 }, &.{4}, .float64);
    const v2 = p.of(f64, &.{ -1.5, 0.75, 2.5, -0.25 }, &.{4}, .float64);
    try checkF64Compiled(f64CpuCreationOps, &.{ v1, x1, pv1 }, &.{ v2, x2, pv2 });

    // 5. Arg-reduces, take / take_along_axis, sort / argsort, searchsorted
    const idx1 = p.of(i32, &.{ 2, 0 }, &.{2}, .int32);
    const idx2 = p.of(i32, &.{ 2, 1, 0, 2 }, &.{ 2, 2 }, .int32);
    const seq1 = p.of(f64, &.{ -3.0, 0.0, 2.0, 5.0 }, &.{4}, .float64);
    const seq2 = p.of(f64, &.{ -2.0, 0.5, 1.5, 6.0 }, &.{4}, .float64);
    try checkF64Compiled(f64CpuIndexSortSearch, &.{ x1, idx1, idx2, seq1 }, &.{ x2, idx1, idx2, seq2 });
}

fn f64CpuBucketBScatterSlice(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const cpu = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu);
    const a = c.arg(in, 0); // [2, 3] f64
    const u = c.arg(in, 1); // [2, 2] f64
    const idx2 = c.arg(in, 2); // [2, 2] i32
    const mask = c.arg(in, 3); // [2, 3] bool
    const msrc = c.arg(in, 4); // [3] f64
    const st = c.arg(in, 5); // [2] i32
    const sc_idx = c.arg(in, 6); // [2] i32
    const sc_u = c.arg(in, 7); // [2, 1, 3] f64

    const o0 = c.out();
    const o1 = c.out();
    const o2 = c.out();
    const o3 = c.out();
    const o4 = c.out();
    const o5 = c.out();
    const o6 = c.out();
    const o7 = c.out();
    const o8 = c.out();
    const o9 = c.out();
    const o10 = c.out();
    const o11 = c.out();
    const o12 = c.out();
    const o13 = c.out();
    const o14 = c.out();

    c.failed = c.failed or m.mlx_put_along_axis(o0, a, idx2, u, 1, cpu) != 0;
    c.failed = c.failed or m.mlx_scatter_add_axis(o1, a, idx2, u, 1, cpu) != 0;
    c.failed = c.failed or m.mlx_masked_scatter(o2, a, mask, msrc, cpu) != 0;
    const ax01 = [_]c_int{ 0, 1 };
    const sz22 = [_]c_int{ 2, 2 };
    c.failed = c.failed or m.mlx_slice_dynamic(o3, a, st, &ax01, 2, &sz22, 2, cpu) != 0;
    c.failed = c.failed or m.mlx_slice_update_dynamic(o4, a, u, st, &ax01, 2, cpu) != 0;
    const s0 = [_]c_int{ 0, 0 };
    const sp = [_]c_int{ 2, 2 };
    const sr = [_]c_int{ 1, 1 };
    c.failed = c.failed or m.mlx_slice_update(o5, a, u, &s0, 2, &sp, 2, &sr, 2, cpu) != 0;
    c.failed = c.failed or m.mlx_slice_update_add(o6, a, u, &s0, 2, &sp, 2, &sr, 2, cpu) != 0;
    c.failed = c.failed or m.mlx_slice_update_max(o7, a, u, &s0, 2, &sp, 2, &sr, 2, cpu) != 0;
    c.failed = c.failed or m.mlx_slice_update_min(o8, a, u, &s0, 2, &sp, 2, &sr, 2, cpu) != 0;
    c.failed = c.failed or m.mlx_slice_update_prod(o9, a, u, &s0, 2, &sp, 2, &sr, 2, cpu) != 0;
    const iv = m.mlx_vector_array_new_value(sc_idx);
    defer _ = m.mlx_vector_array_free(iv);
    const ax0 = [_]c_int{0};
    c.failed = c.failed or m.mlx_scatter(o10, a, iv, sc_u, &ax0, 1, cpu) != 0;
    c.failed = c.failed or m.mlx_scatter_add(o11, a, iv, sc_u, &ax0, 1, cpu) != 0;
    c.failed = c.failed or m.mlx_scatter_max(o12, a, iv, sc_u, &ax0, 1, cpu) != 0;
    c.failed = c.failed or m.mlx_scatter_min(o13, a, iv, sc_u, &ax0, 1, cpu) != 0;
    c.failed = c.failed or m.mlx_scatter_prod(o14, a, iv, sc_u, &ax0, 1, cpu) != 0;
    return c.give(res, &.{ o0.*, o1.*, o2.*, o3.*, o4.*, o5.*, o6.*, o7.*, o8.*, o9.*, o10.*, o11.*, o12.*, o13.*, o14.* });
}

fn f64CpuBucketBConvSegNormRopeDequant(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const cpu = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu);
    const cin = c.arg(in, 0); // [1, 3, 2] f64
    const cwt = c.arg(in, 1); // [2, 2, 2] f64
    const sm_a = c.arg(in, 2); // [2, 4] f64
    const sm_b = c.arg(in, 3); // [4, 2] f64
    const segs = c.arg(in, 4); // [2, 2] i32
    const nw = c.arg(in, 5); // [4] f64
    const nb = c.arg(in, 6); // [4] f64
    const rope_x = c.arg(in, 7); // [1, 1, 2, 4] f64
    const rope_off = c.arg(in, 8); // [1] i32
    const dq_w = c.arg(in, 9); // [1, 4] u32
    const dq_s = c.arg(in, 10); // [1, 1] f64
    const dq_b = c.arg(in, 11); // [1, 1] f64
    const fp_s = c.arg(in, 12); // [1, 2] u8
    const fp_gs = c.arg(in, 13); // [] f32

    const o0 = c.out();
    const o1 = c.out();
    const o2 = c.out();
    const o3 = c.out();
    const o4 = c.out();
    const o5 = c.out();
    const o6 = c.out();
    const o7 = c.out();
    const no_arr = m.mlx_array_new();
    defer _ = m.mlx_array_free(no_arr);

    c.failed = c.failed or m.mlx_conv_transpose1d(o0, cin, cwt, 1, 0, 1, 0, 1, cpu) != 0;
    c.failed = c.failed or m.mlx_segmented_mm(o1, sm_a, sm_b, segs, cpu) != 0;
    c.failed = c.failed or m.mlx_fast_rms_norm(o2, sm_a, nw, 1e-5, cpu) != 0;
    c.failed = c.failed or m.mlx_fast_layer_norm(o3, sm_a, nw, nb, 1e-5, cpu) != 0;
    c.failed = c.failed or m.mlx_fast_rope(o4, rope_x, 4, false, .{ .value = 10000.0, .has_value = true }, 1.0, 2, no_arr, cpu) != 0;
    c.failed = c.failed or m.mlx_fast_rope_dynamic(o5, rope_x, 4, true, .{ .value = 10000.0, .has_value = true }, 1.0, rope_off, no_arr, cpu) != 0;
    c.failed = c.failed or m.mlx_dequantize(o6, dq_w, dq_s, dq_b, .{ .value = 32, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", no_arr, .{ .value = .float64, .has_value = true }, cpu) != 0;
    c.failed = c.failed or m.mlx_dequantize(o7, dq_w, fp_s, no_arr, .{ .value = 16, .has_value = true }, .{ .value = 4, .has_value = true }, "nvfp4", fp_gs, .{ .value = .float64, .has_value = true }, cpu) != 0;
    return c.give(res, &.{ o0.*, o1.*, o2.*, o3.*, o4.*, o5.*, o6.*, o7.* });
}

fn f64CpuBucketBRandom(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const cpu = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu);
    const key = c.arg(in, 0); // [2] u32
    const loc = c.arg(in, 1); // [1, 3] f64
    const sc = c.arg(in, 2); // [2, 1] f64
    const prob = c.arg(in, 3); // [3] f64
    const logits2 = c.arg(in, 4); // [2, 3] f64
    const logits1 = c.arg(in, 5); // [3] f64

    const sh23 = [_]c_int{ 2, 3 };
    const o0 = c.out();
    const o1 = c.out();
    const o2 = c.out();
    const o3 = c.out();
    const o4 = c.out();
    const o5 = c.out();
    const o6 = c.out();
    const o7 = c.out();
    c.failed = c.failed or m.mlx_random_normal(o0, &sh23, 2, .float64, 0.5, 1.25, key, cpu) != 0;
    c.failed = c.failed or m.mlx_random_normal_broadcast(o1, &sh23, 2, .float64, loc, sc, key, cpu) != 0;
    c.failed = c.failed or m.mlx_random_laplace(o2, &sh23, 2, .float64, -0.25, 1.5, key, cpu) != 0;
    c.failed = c.failed or m.mlx_random_gumbel(o3, &sh23, 2, .float64, key, cpu) != 0;
    c.failed = c.failed or m.mlx_random_bernoulli(o4, prob, &sh23, 2, key, cpu) != 0;
    c.failed = c.failed or m.mlx_random_categorical(o5, logits2, -1, key, cpu) != 0;
    c.failed = c.failed or m.mlx_random_categorical_num_samples(o6, logits1, -1, 4, key, cpu) != 0;
    c.failed = c.failed or m.mlx_random_categorical_shape(o7, logits1, -1, &sh23, 2, key, cpu) != 0;
    return c.give(res, &.{ o0.*, o1.*, o2.*, o3.*, o4.*, o5.*, o6.*, o7.* });
}

test "gpu: #1295 compiled float64 Bucket B CPU ops trace with zero host fallbacks" {
    var p: Pool = .{};
    defer p.deinit();

    // 1. Scatter & slice update family (15 ops)
    const a1 = p.of(f64, &.{ 1.0, -2.0, 3.0, 4.0, -5.0, 6.0 }, &.{ 2, 3 }, .float64);
    const a2 = p.of(f64, &.{ -1.5, 2.5, -3.5, 0.5, 1.5, -2.5 }, &.{ 2, 3 }, .float64);
    const upd1 = p.of(f64, &.{ 10.0, -0.0, 0.0, 20.0 }, &.{ 2, 2 }, .float64);
    const upd2 = p.of(f64, &.{ -7.0, 8.0, -9.0, 11.0 }, &.{ 2, 2 }, .float64);
    const idx2 = p.of(i32, &.{ 2, 0, 1, 2 }, &.{ 2, 2 }, .int32);
    const mask = p.of(bool, &.{ true, false, true, false, true, false }, &.{ 2, 3 }, .bool_);
    const msrc1 = p.of(f64, &.{ 9.0, 8.0, 7.0 }, &.{3}, .float64);
    const msrc2 = p.of(f64, &.{ -4.0, -5.0, -6.0 }, &.{3}, .float64);
    const st = p.of(i32, &.{ 0, 1 }, &.{2}, .int32);
    const sc_idx = p.of(i32, &.{ 1, 0 }, &.{2}, .int32);
    const sc_u1 = p.of(f64, &.{ 1.5, 2.5, 3.5, -1.5, -2.5, -3.5 }, &.{ 2, 1, 3 }, .float64);
    const sc_u2 = p.of(f64, &.{ 0.25, 0.5, 0.75, 4.0, 5.0, 6.0 }, &.{ 2, 1, 3 }, .float64);
    try checkF64Compiled(
        f64CpuBucketBScatterSlice,
        &.{ a1, upd1, idx2, mask, msrc1, st, sc_idx, sc_u1 },
        &.{ a2, upd2, idx2, mask, msrc2, st, sc_idx, sc_u2 },
    );

    // 2. Conv transpose, segmented_mm, fast_rms_norm, fast_layer_norm, fast_rope{,_dynamic}, dequantize
    const cin1 = p.of(f64, &.{ 1.0, -0.5, 0.25, 2.0, -1.0, 0.5 }, &.{ 1, 3, 2 }, .float64);
    const cin2 = p.of(f64, &.{ -0.5, 1.0, 1.5, -2.0, 0.25, -0.75 }, &.{ 1, 3, 2 }, .float64);
    const cwt1 = p.of(f64, &.{ 0.5, -0.25, 1.0, 0.75, -0.5, 1.25, 0.25, -1.0 }, &.{ 2, 2, 2 }, .float64);
    const cwt2 = p.of(f64, &.{ -0.75, 0.5, -0.25, 1.5, 1.0, -0.5, 0.75, 0.25 }, &.{ 2, 2, 2 }, .float64);
    const sm_a1 = p.of(f64, &.{ 1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.5, -3.0 }, &.{ 2, 4 }, .float64);
    const sm_a2 = p.of(f64, &.{ -2.0, 1.5, -0.5, 3.0, 4.0, -1.5, 0.25, 2.0 }, &.{ 2, 4 }, .float64);
    const sm_b1 = p.of(f64, &.{ 0.5, -1.0, 2.0, 0.25, -0.5, 1.5, 1.0, -2.0 }, &.{ 4, 2 }, .float64);
    const sm_b2 = p.of(f64, &.{ 1.5, 0.5, -1.0, 2.0, 0.75, -0.25, -1.5, 1.0 }, &.{ 4, 2 }, .float64);
    const segs = p.of(i32, &.{ 0, 2, 1, 4 }, &.{ 2, 2 }, .int32);
    const nw1 = p.of(f64, &.{ 1.0, 0.5, 1.5, 2.0 }, &.{4}, .float64);
    const nw2 = p.of(f64, &.{ 0.75, 1.25, 0.5, 1.5 }, &.{4}, .float64);
    const nb1 = p.of(f64, &.{ 0.1, -0.2, 0.3, -0.4 }, &.{4}, .float64);
    const nb2 = p.of(f64, &.{ -0.3, 0.2, -0.1, 0.5 }, &.{4}, .float64);
    const rx1 = p.of(f64, &.{ 1.0, -2.0, 3.0, -4.0, 0.5, 1.5, -2.5, 3.5 }, &.{ 1, 1, 2, 4 }, .float64);
    const rx2 = p.of(f64, &.{ -1.0, 2.5, -0.5, 4.0, 2.0, -3.0, 1.0, -1.5 }, &.{ 1, 1, 2, 4 }, .float64);
    const roff = p.of(i32, &.{3}, &.{1}, .int32);
    const dq_w = p.of(u32, &.{ 0x01234567, 0x89abcdef, 0x76543210, 0xfedcba98 }, &.{ 1, 4 }, .uint32);
    const dq_s1 = p.of(f64, &.{0.25}, &.{ 1, 1 }, .float64);
    const dq_s2 = p.of(f64, &.{0.5}, &.{ 1, 1 }, .float64);
    const dq_b1 = p.of(f64, &.{-0.5}, &.{ 1, 1 }, .float64);
    const dq_b2 = p.of(f64, &.{0.75}, &.{ 1, 1 }, .float64);
    const fp_s = p.of(u8, &.{ 0x38, 0x40 }, &.{ 1, 2 }, .uint8);
    const fp_gs1 = p.of(f32, &.{3.5}, &.{}, .float32);
    const fp_gs2 = p.of(f32, &.{1.25}, &.{}, .float32);
    try checkF64Compiled(
        f64CpuBucketBConvSegNormRopeDequant,
        &.{ cin1, cwt1, sm_a1, sm_b1, segs, nw1, nb1, rx1, roff, dq_w, dq_s1, dq_b1, fp_s, fp_gs1 },
        &.{ cin2, cwt2, sm_a2, sm_b2, segs, nw2, nb2, rx2, roff, dq_w, dq_s2, dq_b2, fp_s, fp_gs2 },
    );

    // 3. Random distributions (8 ops)
    const key1 = p.of(u32, &.{ 0, 42 }, &.{2}, .uint32);
    const key2 = p.of(u32, &.{ 0, 99 }, &.{2}, .uint32);
    const loc1 = p.of(f64, &.{ 0.0, 1.0, -1.0 }, &.{ 1, 3 }, .float64);
    const loc2 = p.of(f64, &.{ 2.0, -0.5, 0.5 }, &.{ 1, 3 }, .float64);
    const sc1 = p.of(f64, &.{ 0.5, 1.5 }, &.{ 2, 1 }, .float64);
    const sc2 = p.of(f64, &.{ 1.0, 2.0 }, &.{ 2, 1 }, .float64);
    const prob1 = p.of(f64, &.{ 0.0, 0.5, 1.0 }, &.{3}, .float64);
    const prob2 = p.of(f64, &.{ 0.25, 0.75, 0.5 }, &.{3}, .float64);
    const log2_1 = p.of(f64, &.{ 0.1, 0.5, -0.2, 1.0, -1.0, 0.25 }, &.{ 2, 3 }, .float64);
    const log2_2 = p.of(f64, &.{ -0.5, 1.2, 0.3, -0.2, 0.8, 0.1 }, &.{ 2, 3 }, .float64);
    const log1_1 = p.of(f64, &.{ 0.2, 0.8, -0.4 }, &.{3}, .float64);
    const log1_2 = p.of(f64, &.{ -0.3, 0.1, 0.9 }, &.{3}, .float64);
    try checkF64Compiled(
        f64CpuBucketBRandom,
        &.{ key1, loc1, sc1, prob1, log2_1, log1_1 },
        &.{ key2, loc2, sc2, prob2, log2_2, log1_2 },
    );
}

fn swigluPairForParity(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const gate = c.arg(in, 0);
    const up = c.arg(in, 1);
    return c.give(res, &.{c.mul(c.mul(gate, c.do("mlx_sigmoid", .{gate})), up)});
}

fn siluForParity(res: *Vector, in: Vector, _: ?*anyopaque) callconv(.c) c_int {
    var c: Calc = .{};
    const x = c.arg(in, 0);
    return c.give(res, &.{c.mul(x, c.do("mlx_sigmoid", .{x}))});
}

test "gpu: single-flight stampede compiles a missing kernel once across threads and second run adds zero compiles" {
    const ctx = try m.getContext();
    const N_THREADS = 6;

    // Distinct missing kernel source unique to this test so it is never prebuilt or cached yet.
    const unique_src =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void qs_sf_gpu_stampede_unique_k(
        \\    const device float* x [[buffer(0)]],
        \\    device float* y [[buffer(1)]],
        \\    uint gid [[thread_position_in_grid]]) {
        \\    y[gid] = fma(x[gid], 1652.0f, 1351.0f);
        \\}
    ;

    const Barrier = struct {
        mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
        cv: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
        arrived: usize = 0,
        target: usize,
        fn wait(self: *@This()) void {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            self.arrived += 1;
            if (self.arrived >= self.target) {
                _ = std.c.pthread_cond_broadcast(&self.cv);
            } else {
                while (self.arrived < self.target) {
                    _ = std.c.pthread_cond_wait(&self.cv, &self.mu);
                }
            }
        }
    };

    var barrier: Barrier = .{ .target = N_THREADS };
    defer {
        _ = std.c.pthread_cond_destroy(&barrier.cv);
        _ = std.c.pthread_mutex_destroy(&barrier.mu);
    }

    const rt_mark = ctx.dev.markRuntimeCompiles();

    const Worker = struct {
        ctx: *qs.Context,
        barrier: *Barrier,
        src: []const u8,
        pipe: ?qs.Pipeline = null,
        err: ?qs.Error = null,
        built_new: bool = false,
        fn run(self: *@This()) void {
            self.barrier.wait();
            self.pipe = self.ctx.pipelines.getOrCompileTracked(
                self.ctx.dev,
                self.src,
                "qs_sf_gpu_stampede_unique_k",
                .mlx_safe,
                &self.built_new,
            ) catch |e| {
                self.err = e;
                return;
            };
        }
    };

    var workers: [N_THREADS]Worker = undefined;
    var threads: [N_THREADS]std.Thread = undefined;
    for (0..N_THREADS) |i| {
        workers[i] = .{ .ctx = ctx, .barrier = &barrier, .src = unique_src };
        threads[i] = try std.Thread.spawn(.{}, Worker.run, .{&workers[i]});
    }
    for (&threads) |*t| t.join();

    try expectEqual(@as(u64, 1), try ctx.dev.runtimeCompileCountForName(rt_mark, "qs_sf_gpu_stampede_unique_k"));

    var built_count: usize = 0;
    const first_raw = workers[0].pipe.?.raw;
    for (&workers) |*w| {
        try expectEqual(@as(?qs.Error, null), w.err);
        try expectEqual(first_raw, w.pipe.?.raw);
        if (w.built_new) built_count += 1;
    }
    try expectEqual(@as(usize, 1), built_count);

    // Second run on the same kernel adds 0 runtime compiles.
    const rt_mark_second = ctx.dev.markRuntimeCompiles();
    var second_built = false;
    const second_pipe = try ctx.pipelines.getOrCompileTracked(
        ctx.dev,
        unique_src,
        "qs_sf_gpu_stampede_unique_k",
        .mlx_safe,
        &second_built,
    );
    try expectEqual(false, second_built);
    try expectEqual(first_raw, second_pipe.raw);
    try expectEqual(@as(u64, 0), try ctx.dev.runtimeCompileCountForName(rt_mark_second, "qs_sf_gpu_stampede_unique_k"));

    // Foreground arriving on the same key as a QOS_CLASS_UTILITY background compile never
    // double-builds (per-name compile count rises by exactly 1) and boosts the background thread.
    const unique_bg_src =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void qs_sf_gpu_bg_join_unique_k(
        \\    const device float* x [[buffer(0)]],
        \\    device float* y [[buffer(1)]],
        \\    uint gid [[thread_position_in_grid]]) {
        \\    y[gid] = fma(x[gid], 2026.0f, 1652.0f);
        \\}
    ;
    const rt_mark_bg = ctx.dev.markRuntimeCompiles();
    const BgWorker = struct {
        ctx: *qs.Context,
        src: []const u8,
        started: std.atomic.Value(bool) = .init(false),
        pipe: ?qs.Pipeline = null,
        err: ?qs.Error = null,
        fn run(self: *@This()) void {
            if (comptime @import("builtin").os.tag == .macos) {
                const qos = struct {
                    extern "c" fn pthread_set_qos_class_self_np(qos_class: c_uint, rel: c_int) c_int;
                };
                _ = qos.pthread_set_qos_class_self_np(0x11, 0); // QOS_CLASS_UTILITY
            }
            self.started.store(true, .release);
            self.pipe = catalog.precompiled_catalog.compileUnitFcBackground(
                &self.ctx.pipelines,
                self.ctx.dev,
                .msl,
                self.src,
                "qs_sf_gpu_bg_join_unique_k",
                .mlx_safe,
                &.none,
            ) catch |e| {
                self.err = e;
                return;
            };
        }
    };
    var bg_w: BgWorker = .{ .ctx = ctx, .src = unique_bg_src };
    var bg_t = try std.Thread.spawn(.{}, BgWorker.run, .{&bg_w});
    while (!bg_w.started.load(.acquire)) {
        var ts: std.c.timespec = .{ .sec = 0, .nsec = 100_000 };
        _ = std.c.nanosleep(&ts, null);
    }
    var ts_wait: std.c.timespec = .{ .sec = 0, .nsec = 1_000_000 };
    _ = std.c.nanosleep(&ts_wait, null);
    const fg_pipe = try catalog.precompiled_catalog.compileUnitFc(
        &ctx.pipelines,
        ctx.dev,
        .msl,
        unique_bg_src,
        "qs_sf_gpu_bg_join_unique_k",
        .mlx_safe,
        &.none,
    );
    bg_t.join();
    try expectEqual(@as(?qs.Error, null), bg_w.err);
    try expectEqual(bg_w.pipe.?.raw, fg_pipe.raw);
    try expectEqual(@as(u64, 1), try ctx.dev.runtimeCompileCountForName(rt_mark_bg, "qs_sf_gpu_bg_join_unique_k"));
}

test "gpu: dropped prebuilt variant compiled on demand matches prebuilt KGDAG bits and second run adds zero compiles" {
    var pool: Pool = .{};
    defer pool.deinit();
    defer m.compile_trace.setSkipPrebuiltForTest(false);

    var g_vals: [256]f32 = undefined;
    var u_vals: [256]f32 = undefined;
    for (0..256) |i| {
        g_vals[i] = (@as(f32, @floatFromInt((i * 37 + 11) % 97)) - 48.0) / 13.0;
        u_vals[i] = (@as(f32, @floatFromInt((i * 53 + 3) % 89)) - 44.0) / 11.0;
    }

    const dtypes = [_]m.mlx_dtype{ .bfloat16, .float32 };
    for (dtypes) |dt| {
        const gate = try pool.as(&g_vals, &.{ 16, 16 }, dt);
        const up = try pool.as(&u_vals, &.{ 16, 16 }, dt);

        // 1. Prebuilt KGDAG SwiGLU
        m.compile_trace.setSkipPrebuiltForTest(false);
        const f_prebuilt = try Compiled.init(swigluPairForParity, null, false);
        defer f_prebuilt.deinit();
        const fused_before = stats().fused_total;
        var want: [1]Array = undefined;
        _ = try pool.apply(f_prebuilt.compiled, &.{ gate, up }, &want);
        try expectEqual(fused_before + 1, stats().fused_total);

        // 2. Dropped/on-demand compile_kernel SwiGLU -> bit-identical 0-ULP output
        m.compile_trace.setSkipPrebuiltForTest(true);
        const f_ondemand = try Compiled.init(swigluPairForParity, null, false);
        defer f_ondemand.deinit();
        const gen_before = stats().generated_total;
        var got1: [1]Array = undefined;
        _ = try pool.apply(f_ondemand.compiled, &.{ gate, up }, &got1);
        try expectEqual(gen_before + 1, stats().generated_total);
        try sameArray(&pool, want[0], got1[0]);

        // 3. Second run of the same step adds 0 runtime compiles
        const ctx = try m.getContext();
        const rt_mark_second = ctx.dev.markRuntimeCompiles();
        const builds_before_second = m.compile_kernel.builds_total.load(.monotonic);
        var got2: [1]Array = undefined;
        _ = try pool.apply(f_ondemand.compiled, &.{ gate, up }, &got2);
        try sameArray(&pool, want[0], got2[0]);
        try expectEqual(@as(u64, 0), try ctx.dev.runtimeCompileCountForName(rt_mark_second, "compiled"));
        try expectEqual(builds_before_second, m.compile_kernel.builds_total.load(.monotonic));

        // 4. Same check for 1-input SiLU
        m.compile_trace.setSkipPrebuiltForTest(false);
        const f_silu_pre = try Compiled.init(siluForParity, null, false);
        defer f_silu_pre.deinit();
        var silu_want: [1]Array = undefined;
        _ = try pool.apply(f_silu_pre.compiled, &.{gate}, &silu_want);

        m.compile_trace.setSkipPrebuiltForTest(true);
        const f_silu_od = try Compiled.init(siluForParity, null, false);
        defer f_silu_od.deinit();
        var silu_got: [1]Array = undefined;
        _ = try pool.apply(f_silu_od.compiled, &.{gate}, &silu_got);
        try sameArray(&pool, silu_want[0], silu_got[0]);
    }
}

test "gpu: #1697 late compileInBackground compile does not skew per-name runtime compile count" {
    const ctx = try m.getContext();

    const target_src =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void qs_1697_target_k(device float* y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        \\    y[i] = fma(y[i], 1697.0f, 1.0f);
        \\}
    ;
    const bg_src_1 =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void qs_1697_bg_late_k1(device float* y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        \\    y[i] = fma(y[i], 1697.0f, 2.0f);
        \\}
    ;
    const bg_src_2 =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void qs_1697_bg_late_k2(device float* y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        \\    y[i] = fma(y[i], 1697.0f, 3.0f);
        \\}
    ;

    const waitStaticCached = struct {
        fn run(c: *qs.Context, key: qs.PipelineCache.StaticKey) !void {
            var spins: usize = 0;
            while (c.pipelines.findStatic(c.dev, .msl, key) == null) : (spins += 1) {
                if (spins >= 15_000) return error.BackgroundCompileTimedOut;
                var ts: std.c.timespec = .{ .sec = 0, .nsec = 2_000_000 };
                _ = std.c.nanosleep(&ts, null);
            }
        }
    }.run;

    // 1. First compile of target kernel while a detached `compileInBackground` finishes inside the window.
    const mark1 = ctx.dev.markRuntimeCompiles();
    const bg_key_1: qs.PipelineCache.StaticKey = .{ .source = bg_src_1, .name = "qs_1697_bg_late_k1", .math_mode = .mlx_safe };
    m.compileInBackground(bg_key_1);
    var built1 = false;
    _ = try ctx.pipelines.getOrCompileTracked(ctx.dev, target_src, "qs_1697_target_k", .mlx_safe, &built1);
    try expectEqual(true, built1);
    try waitStaticCached(ctx, bg_key_1);

    // Anti-vacuous: the process-wide counter rose by >= 2 (the old raw +1 assertion would fail here),
    // while the per-name query reports exactly 1 for the target kernel and 1 for the background kernel.
    try std.testing.expect(ctx.dev.runtimeCompileCount() >= mark1.start + 2);
    try expectEqual(@as(u64, 1), try ctx.dev.runtimeCompileCountForName(mark1, "qs_1697_bg_late_k1"));
    try expectEqual(@as(u64, 1), try ctx.dev.runtimeCompileCountForName(mark1, "qs_1697_target_k"));

    // 2. Second (cached) run of target kernel while another detached `compileInBackground` finishes inside the window.
    const mark2 = ctx.dev.markRuntimeCompiles();
    const bg_key_2: qs.PipelineCache.StaticKey = .{ .source = bg_src_2, .name = "qs_1697_bg_late_k2", .math_mode = .mlx_safe };
    m.compileInBackground(bg_key_2);
    var built2 = false;
    _ = try ctx.pipelines.getOrCompileTracked(ctx.dev, target_src, "qs_1697_target_k", .mlx_safe, &built2);
    try expectEqual(false, built2);
    try waitStaticCached(ctx, bg_key_2);

    try std.testing.expect(ctx.dev.runtimeCompileCount() >= mark2.start + 1);
    try expectEqual(@as(u64, 1), try ctx.dev.runtimeCompileCountForName(mark2, "qs_1697_bg_late_k2"));
    try expectEqual(@as(u64, 0), try ctx.dev.runtimeCompileCountForName(mark2, "qs_1697_target_k"));
}
