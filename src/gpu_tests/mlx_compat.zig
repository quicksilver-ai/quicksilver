//! quicksilver.mlx drop-in ABI parity (eval/async_eval, reshape views, remainder/bitwise, gather_mm/gather_qmm, result dtypes).
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_operands");
const fsopen = @import("fsopen");
const common = @import("common.zig");

test "gpu: drop-in quicksilver.mlx ABI + ext.Arena + ext.ReplayGraph auto-capture" {
    const m = qs.mlx;
    const ext = qs.ext;

    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();

    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4101 });
    defer case.deinit();

    // Distinct non-unit dims; H=64 hits vectorized `qs_rms_norm_bf16` (lines 79-82).
    const d = try case.dims(.{ .V = 16, .N = 5, .H = 64 });
    const N: usize = @intCast(d.N);
    const H: usize = @intCast(d.H);
    const eps: f32 = 1e-6;

    const tbl = try case.mlxInput("tbl", .bfloat16, &.{ d.V, d.H }, .{ .layout = .packed_no_contract });
    const ids_op = try case.indices("ids", &.{d.N}, .{ .lo = 0, .hi = d.V, .layout = .packed_no_contract });
    const ids_l = try ids_op.logical(i32);
    const ids = try case.mlxInput("ids_mlx", .int32, &.{d.N}, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = ids_l } });
    // Non-uniform seeded weights (pins `w0`/`w1` multiply in `qs_rms_norm_bf16` at :81/:82)
    // and distinct `bias` (pins `b0` read in `qs_add_bf16` instead of `a + a`).
    const w = try case.mlxInput("w", .bfloat16, &.{d.H}, .{ .layout = .packed_no_contract });
    const bias = try case.mlxInput("bias", .bfloat16, &.{ d.N, d.H }, .{ .layout = .packed_no_contract });

    // Eager drop-in mlx_* call chain: take_axis -> fast_rms_norm -> add
    var emb = m.mlx_array_new();
    defer _ = m.mlx_array_free(emb);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_axis(&emb, tbl.mlx_arr.?, ids.mlx_arr.?, 0, s));

    var normed = m.mlx_array_new();
    defer _ = m.mlx_array_free(normed);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&normed, emb, w.mlx_arr.?, eps, s));

    var added = m.mlx_array_new();
    defer _ = m.mlx_array_free(added);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&added, normed, bias.mlx_arr.?, s));

    // Full independent host reference checks for every stage (take_axis, rms_norm, add).
    const tbl_l = try tbl.logical(u16);
    const w_l = try w.logical(u16);
    const bias_l = try bias.logical(u16);
    const e_ptr = m.mlx_array_data_bfloat16(emb).?;
    const n_ptr = m.mlx_array_data_bfloat16(normed).?;
    const a_ptr = m.mlx_array_data_bfloat16(added).?;

    for (0..N) |n| {
        const uid: usize = @intCast(ids_l[n]);
        var sum_sq: f64 = 0.0;
        for (0..H) |h| {
            const want_e = tbl_l[uid * H + h];
            try std.testing.expectEqual(want_e, e_ptr[n * H + h]);
            const fv: f64 = ext.bf16ToF32(want_e);
            sum_sq += fv * fv;
        }
        const inv_rms: f64 = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(H)) + @as(f64, eps));
        for (0..H) |h| {
            const idx = n * H + h;
            const ref_n_f: f64 = @as(f64, ext.bf16ToF32(tbl_l[uid * H + h])) * inv_rms * @as(f64, ext.bf16ToF32(w_l[h]));
            const got_n_f: f32 = ext.bf16ToF32(n_ptr[idx]);
            const tol_n: f32 = test_operands.rmsNormFloor(H, ref_n_f) + test_operands.BF16_2ULP_REL * @as(f32, @floatCast(@abs(ref_n_f)));
            try std.testing.expect(@abs(got_n_f - @as(f32, @floatCast(ref_n_f))) <= tol_n);

            const want_add = ext.f32ToBf16(got_n_f + ext.bf16ToF32(bias_l[idx]));
            try std.testing.expectEqual(want_add, a_ptr[idx]);
        }
    }

    // Record-only ReplayGraph capture (`live XOR recording`), then explicit replay vs direct execution!
    var scratch = try case.stepScratch(4 * 1024 * 1024);
    defer scratch.deinit();
    var graph = ext.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();

    var rec_enc: ext.Encoder = .{ .vt = ctx.dev.vt, .raw = null };
    try rec_enc.attachRecorder(&graph);
    var sess: m.ActiveSession = .{ .ctx = ctx, .arena = &scratch, .enc = &rec_enc, .record_only = true };
    const prev = m.beginSession(&sess);
    var s_emb = m.mlx_array_new();
    defer _ = m.mlx_array_free(s_emb);
    var s_norm = m.mlx_array_new();
    defer _ = m.mlx_array_free(s_norm);
    var s_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(s_out);
    {
        defer m.endSession(prev);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_axis(&s_emb, tbl.mlx_arr.?, ids.mlx_arr.?, 0, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&s_norm, s_emb, w.mlx_arr.?, eps, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&s_out, s_norm, bias.mlx_arr.?, s));
    }
    rec_enc.end();

    try std.testing.expectEqual(@as(usize, 3), graph.cmdCount());

    // Replay the captured graph into a live encoder (and verify attaching a recorder to a live
    // encoder is refused under `live XOR recording`).
    const NoopHold = struct {
        fn drop(_: *ext.Hold) void {}
    };
    var graph_hold = ext.Hold.init(NoopHold.drop, ctx.hold_ctx);
    defer graph_hold.release();
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try std.testing.expectError(ext.Error.UnsupportedOperation, enc.attachRecorder(&graph));
    try enc.addGraphHold(&graph_hold);
    try graph.replay(&enc, &.{});
    enc.end();
    _ = try cb.commitAndWait();

    const so_ptr = m.mlx_array_data_bfloat16(s_out).?;
    try std.testing.expectEqualSlices(u16, a_ptr[0 .. N * H], so_ptr[0 .. N * H]);
    try case.finish();
}

/// Runs `call` and checks that it fails closed: rc -1 and a recorded diagnostic.
fn expectQuantRefused(err_buf: []u8, call: anytype, args: anytype) !void {
    const m = qs.mlx;
    _ = m.takeError(err_buf);
    try std.testing.expectEqual(@as(c_int, -1), @call(.auto, call, args));
    const msg = m.takeError(err_buf) orelse return error.MissingDiagnostic;
    try std.testing.expect(msg.len > 0);
}

test "gpu: negative refuses bool and bitwise_invert refuses floats, as stock's ops.cpp does" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4102 });
    defer case.deinit();
    var err_buf: [512]u8 = undefined;
    const b_op = try case.mlxInput("b", .bool_, &.{3}, .{ .set = .{ .literal_bool = &.{ true, false, true } } });
    const f_op = try case.mlxInput("f", .float32, &.{3}, .{ .set = .{ .literal_f32 = &.{ 1.5, -2.0, 0.0 } } });
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try expectQuantRefused(&err_buf, m.mlx_negative, .{ &out, b_op.mlx_arr.?, s });
    try expectQuantRefused(&err_buf, m.mlx_bitwise_invert, .{ &out, f_op.mlx_arr.?, s });
    try expectQuantRefused(&err_buf, m.mlx_bitwise_or, .{ &out, f_op.mlx_arr.?, f_op.mlx_arr.?, s });
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_bitwise_invert(&out, b_op.mlx_arr.?, s));
    try std.testing.expectEqual(m.mlx_dtype.bool_, m.mlx_array_dtype(out));
    try case.finish();
}

test "gpu: concatenate's result dtype is stock's promote_types on every pair of stored dtypes" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4103 });
    defer case.deinit();
    const d = try case.dimsAllow(.{ .N = 1 }, .{ .one = &.{.N} });
    var by_dt = std.EnumArray(qs.ext.DType, m.mlx_array).initUndefined();
    for (std.enums.values(qs.ext.DType)) |dt| {
        const op = try case.mlxInput(@tagName(dt), dt, &.{d.N}, .{ .layout = .packed_no_contract });
        by_dt.set(dt, op.mlx_arr.?);
    }
    for (std.enums.values(qs.ext.DType)) |a| for (std.enums.values(qs.ext.DType)) |b| {
        const parts = [_]m.mlx_array{ by_dt.get(a), by_dt.get(b) };
        const vec = m.mlx_vector_array_new_data(&parts, parts.len);
        defer _ = m.mlx_vector_array_free(vec);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&out, vec, 0, s));
        try std.testing.expectEqual(m.fromQsDType(m.dtype_rules.promote(a, b)), m.mlx_array_dtype(out));
    };
    try case.finish();
}

test "gpu: rms_norm returns result_type(x, weight), as stock's fast.cpp does" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4104 });
    defer case.deinit();
    const d = try case.dims(.{ .M = 2, .H = 8 });
    const x_op = try case.mlxInput("x", .bfloat16, &.{ d.M, d.H }, .{});
    const w_op = try case.mlxInput("w", .float32, &.{d.H}, .{});
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&out, x_op.mlx_arr.?, w_op.mlx_arr.?, 1e-6, s));
    try std.testing.expectEqual(m.mlx_dtype.float32, m.mlx_array_dtype(out));
    try case.finish();
}

test "gpu: binary ops' result dtype is stock's rule on every pair of stored dtypes" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4105 });
    defer case.deinit();
    var err_buf: [512]u8 = undefined;
    defer _ = m.takeError(&err_buf);
    // Stock mlx/ops.cpp: add .. power and the bitwise ops keep promote_types; divide and logaddexp
    // take at_least_float of it; bitwise ops refuse floats; shifts also turn bool into uint8.
    const Rule = enum { promote, at_least_float, bitwise, shift };
    const BinFn = *const fn (*m.mlx_array, m.mlx_array, m.mlx_array, m.mlx_stream) callconv(.c) c_int;
    const ops = [_]struct { name: []const u8, f: BinFn, rule: Rule }{
        .{ .name = "add", .f = m.mlx_add, .rule = .promote },
        .{ .name = "subtract", .f = m.mlx_subtract, .rule = .promote },
        .{ .name = "multiply", .f = m.mlx_multiply, .rule = .promote },
        .{ .name = "floor_divide", .f = m.mlx_floor_divide, .rule = .promote },
        .{ .name = "remainder", .f = m.mlx_remainder, .rule = .promote },
        .{ .name = "maximum", .f = m.mlx_maximum, .rule = .promote },
        .{ .name = "minimum", .f = m.mlx_minimum, .rule = .promote },
        .{ .name = "power", .f = m.mlx_power, .rule = .promote },
        .{ .name = "divide", .f = m.mlx_divide, .rule = .at_least_float },
        .{ .name = "logaddexp", .f = m.mlx_logaddexp, .rule = .at_least_float },
        .{ .name = "bitwise_and", .f = m.mlx_bitwise_and, .rule = .bitwise },
        .{ .name = "bitwise_xor", .f = m.mlx_bitwise_xor, .rule = .bitwise },
        .{ .name = "left_shift", .f = m.mlx_left_shift, .rule = .shift },
        .{ .name = "right_shift", .f = m.mlx_right_shift, .rule = .shift },
    };
    const d = try case.dimsAllow(.{ .N = 1 }, .{ .one = &.{.N} });
    const bf1_one = [_]u16{qs.f32ToBf16(1.0)};
    var by_dt = std.EnumArray(qs.ext.DType, m.mlx_array).initUndefined();
    for (std.enums.values(qs.ext.DType)) |dt| {
        const set: test_operands.ValueSet = switch (dt) {
            .bool_ => .{ .literal_bool = &.{true} },
            .uint8 => .{ .literal_u8 = &.{1} },
            .int8 => .{ .literal_i8 = &.{1} },
            .uint16 => .{ .literal_u16 = &.{1} },
            .int16 => .{ .literal_i16 = &.{1} },
            .uint32 => .{ .literal_u32 = &.{1} },
            .int32 => .{ .literal_i32 = &.{1} },
            .uint64 => .{ .literal_u64 = &.{1} },
            .int64 => .{ .literal_i64 = &.{1} },
            .float16 => .{ .literal_f16 = &.{1.0} },
            .float32 => .{ .literal_f32 = &.{1.0} },
            .bfloat16 => .{ .literal_u16 = &bf1_one },
        };
        const op = try case.mlxInput(@tagName(dt), dt, &.{d.N}, .{ .layout = .packed_no_contract, .set = set });
        by_dt.set(dt, op.mlx_arr.?);
    }
    var wrong: usize = 0;
    for (ops) |op| for (std.enums.values(qs.ext.DType)) |a| for (std.enums.values(qs.ext.DType)) |b| {
        const p = m.dtype_rules.promote(a, b);
        const is_float = p == .float16 or p == .float32 or p == .bfloat16;
        const want: ?qs.ext.DType = switch (op.rule) {
            .promote => p,
            .at_least_float => if (is_float) p else .float32,
            .bitwise => if (is_float) null else p,
            .shift => if (is_float) null else if (p == .bool_) .uint8 else p,
        };
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        const rc = op.f(&out, by_dt.get(a), by_dt.get(b), s);
        _ = m.takeError(&err_buf);
        const got: ?qs.ext.DType = if (rc == 0) m.toQsDType(m.mlx_array_dtype(out)) catch unreachable else null;
        if (got != want) {
            const name = struct {
                fn of(dt: ?qs.ext.DType) []const u8 {
                    return if (dt) |dd| @tagName(dd) else "refused";
                }
            }.of;
            if (wrong < 40) std.debug.print("{s}({s}, {s}): want {s}, got {s}\n", .{ op.name, @tagName(a), @tagName(b), name(want), name(got) });
            wrong += 1;
        }
    };
    try std.testing.expectEqual(@as(usize, 0), wrong);
    try case.finish();
}

test "gpu: #579 quantized_matmul refuses x whose last dim is not w.shape[-1] * 32 / bits" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4106 });
    defer case.deinit();
    var err_buf: [512]u8 = undefined;
    defer _ = m.takeError(&err_buf);

    const K: i32 = 128;
    const N: i32 = 8;
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);

    // (bits, group_size): the gs64 fast path for 2 and 4 bits, the generic path otherwise.
    for ([_][2]c_int{ .{ 4, 64 }, .{ 2, 64 }, .{ 8, 64 }, .{ 4, 32 } }) |c| {
        const words: i32 = @divExact(K * @as(i32, c[0]), 32);
        const ng: i32 = @divExact(K, @as(i32, c[1]));
        const w_op = try case.mlxInput("w", .uint32, &.{ N, words }, .{});
        const sb_op = try case.mlxInput("sb", .bfloat16, &.{ N, ng }, .{});
        const gs = m.mlx_optional_int.some(c[1]);
        const b = m.mlx_optional_int.some(c[0]);

        for ([_]i32{ K - 1, K + 1 }) |cols| {
            const x_op = try case.mlxInput("x", .bfloat16, &.{ 2, cols }, .{});
            const xf_op = try case.mlxInput("xf", .float32, &.{ 2, cols }, .{});
            try expectQuantRefused(&err_buf, m.mlx_quantized_matmul, .{ &out, x_op.mlx_arr.?, w_op.mlx_arr.?, sb_op.mlx_arr.?, sb_op.mlx_arr.?, true, gs, b, "affine", s });
            try expectQuantRefused(&err_buf, m.mlx_quantized_matmul, .{ &out, xf_op.mlx_arr.?, w_op.mlx_arr.?, sb_op.mlx_arr.?, sb_op.mlx_arr.?, true, gs, b, "affine", s });
        }
    }
    try case.finish();
}

test "gpu: #579 quantized_matmul 2/4/8-bit known answers on the gs64 fast path and the generic path" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4107 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .NG1 = 1 }, .{ .one = &.{.NG1} });

    const M = 3;
    const N = 8;
    const K = 128;
    // (bits, group_size): 2/4-bit gs64 take the NAX fast path, the rest the generic kernel.
    for ([_][2]u32{ .{ 2, 64 }, .{ 4, 64 }, .{ 8, 64 }, .{ 2, 32 }, .{ 4, 32 }, .{ 8, 128 } }) |c| {
        const bits = c[0];
        const group = c[1];
        const pack = 32 / bits;
        const ng = K / group;

        // Dyadic values keep every product and partial sum exact in f32, and every dequantized
        // weight (q - 2^(bits-1)) * scale exact in bf16, so the only rounding is the final one.
        var rng = test_operands.Rng.init(0x579b_0000 + bits * 1000 + group);
        var x_host: [M * K]u16 = undefined;
        var x_f: [M * K]f32 = undefined;
        for (&x_host, &x_f) |*h, *f| {
            f.* = (@as(f32, @floatFromInt(rng.nextU64() % 5)) - 2.0) * 0.5;
            h.* = qs.f32ToBf16(f.*);
        }
        var codes: [N * K]u32 = undefined;
        for (&codes) |*q| q.* = @intCast(rng.nextU64() % (@as(u64, 1) << @intCast(bits)));
        var w_host: [N * K / 4]u32 = @splat(0);
        for (codes, 0..) |q, i| w_host[i / pack] |= q << @intCast((i % pack) * bits);
        var sc_f: [N * 4]f32 = undefined;
        var sc_host: [N * 4]u16 = undefined;
        var bi_host: [N * 4]u16 = undefined;
        const mid: f32 = @floatFromInt(@as(u32, 1) << @intCast(bits - 1));
        for (0..N * ng) |i| {
            sc_f[i] = ([_]f32{ 1.0, 0.5, 0.25 })[@intCast(rng.nextU64() % 3)];
            sc_host[i] = qs.f32ToBf16(sc_f[i]);
            bi_host[i] = qs.f32ToBf16(-mid * sc_f[i]);
        }

        const w_cols: usize = K / pack;
        const x_op = try case.mlxInput("x", .bfloat16, &.{ M, K }, .{ .set = .{ .literal_u16 = &x_host } });
        const w_op = try case.mlxInput("w", .uint32, &.{ N, @intCast(w_cols) }, .{ .set = .{ .literal_u32 = w_host[0 .. N * w_cols] } });
        const sc_op = try case.mlxInput("sc", .bfloat16, &.{ N, @intCast(ng) }, .{ .set = .{ .literal_u16 = sc_host[0 .. N * ng] } });
        const bi_op = try case.mlxInput("bi", .bfloat16, &.{ N, @intCast(ng) }, .{ .set = .{ .literal_u16 = bi_host[0 .. N * ng] } });
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(
            &out,
            x_op.mlx_arr.?,
            w_op.mlx_arr.?,
            sc_op.mlx_arr.?,
            bi_op.mlx_arr.?,
            true,
            m.mlx_optional_int.some(@intCast(group)),
            m.mlx_optional_int.some(@intCast(bits)),
            "affine",
            s,
        ));
        const got = m.mlx_array_data_bfloat16(out).?[0 .. M * N];
        for (0..M) |row| {
            for (0..N) |n| {
                var acc: f32 = 0.0;
                for (0..K) |k| {
                    const g = n * ng + k / group;
                    const wv = (@as(f32, @floatFromInt(codes[n * K + k])) - mid) * sc_f[g];
                    acc += x_f[row * K + k] * wv;
                }
                try std.testing.expectEqual(qs.f32ToBf16(acc), got[row * N + n]);
            }
        }
    }
    try case.finish();
}

test "gpu: mlx_async_eval coalescing preserves exact host readback flush semantics" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4108 });
    defer case.deinit();
    const d = try case.dims(.{ .R = 4, .C = 64 });
    var a_host: [4 * 64]u16 = undefined;
    for (&a_host, 0..) |*v, idx| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((idx % 13) + 1)) * 0.25);
    const a_op = try case.mlxInput("a", .bfloat16, &.{ d.R, d.C }, .{ .set = .{ .literal_u16 = &a_host } });
    const a_arr = a_op.mlx_arr.?;

    var cur = m.mlx_array_new();
    defer _ = m.mlx_array_free(cur);
    _ = m.mlx_array_set(&cur, a_arr);

    // 6 dispatches (< default 32 threshold) with mlx_async_eval after every op:
    // coalesced into open CB, then auto-flushed cleanly on host readback.
    for (0..6) |_| {
        var next = m.mlx_array_new();
        defer _ = m.mlx_array_free(next);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&next, cur, a_arr, s));
        const vec = m.mlx_vector_array_new_value(next);
        defer _ = m.mlx_vector_array_free(vec);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_async_eval(vec));
        _ = m.mlx_array_set(&cur, next);
    }

    const got = m.mlx_array_data_bfloat16(cur).?[0 .. 4 * 64];
    for (0..4 * 64) |idx| {
        const expected = qs.bf16ToF32(a_host[idx]) * 7.0;
        try std.testing.expectApproxEqAbs(expected, qs.bf16ToF32(got[idx]), 0.05);
    }
    try case.finish();
}

test "gpu: mlx_eval returns after its arrays are computed, as stock MLX eval does" {
    // Stock MLX `eval` blocks until its outputs are computed; `async_eval` does not. Before this
    // test, `mlx_eval` only committed the command buffer and returned, the same as `mlx_async_eval`.
    // The chain below is large enough that it cannot finish between the commit and the return.
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const sh = [_]c_int{ 4096, 4096 };
    var a = m.mlx_array_new();
    defer _ = m.mlx_array_free(a);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&a, &sh, 2, .bfloat16, s));
    var cur = m.mlx_array_new();
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&cur, a, a, s));
    for (0..16) |_| {
        var next = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&next, cur, a, s));
        _ = m.mlx_array_free(cur);
        cur = next;
    }
    defer _ = m.mlx_array_free(cur);
    const v = m.mlx_vector_array_new_value(cur);
    defer _ = m.mlx_vector_array_free(v);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_eval(v));
    // Read the epoch state directly: a data access would wait by itself and hide the defect.
    try std.testing.expect(m.arrayWritesTerminalForTest(cur));
    try std.testing.expectEqual(qs.f32ToBf16(2.0), m.mlx_array_data_bfloat16(cur).?[0]);
}

test "gpu: Wave 5 Lane C mlx_eval epoch-aware flush + scalar zeros/ones + vectorized fill + strided concat + full-overwrite slice_update" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1. Scalar zeros/ones fast path (0-d) + materializedOwnedCopy pattern (`x + scalar_zero`).
    var z0 = m.mlx_array_new();
    defer _ = m.mlx_array_free(z0);
    var o0 = m.mlx_array_new();
    defer _ = m.mlx_array_free(o0);
    const dummy_sh = [_]c_int{1};
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&z0, &dummy_sh, 0, .bfloat16, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&o0, &dummy_sh, 0, .bfloat16, s));
    try std.testing.expectEqual(@as(u16, 0), m.mlx_array_data_bfloat16(z0).?[0]);
    try std.testing.expectEqual(qs.f32ToBf16(1.0), m.mlx_array_data_bfloat16(o0).?[0]);

    // 2. Vectorized 64-bit fill (`mlx_zeros` / `mlx_ones` >= 64 bytes) + epoch-aware `mlx_array_eval` / `mlx_eval`.
    const sh2 = [_]c_int{ 4, 32 };
    var z_big = m.mlx_array_new();
    defer _ = m.mlx_array_free(z_big);
    var o_big = m.mlx_array_new();
    defer _ = m.mlx_array_free(o_big);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&z_big, &sh2, 2, .bfloat16, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&o_big, &sh2, 2, .bfloat16, s));
    // Evaluating a static host scalar (write_epoch == 0) must not error or disturb pending GPU ops.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(z0));
    const eval_vec = m.mlx_vector_array_new_value(o_big);
    defer _ = m.mlx_vector_array_free(eval_vec);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_eval(eval_vec));
    // Re-evaluating already-submitted/completed tensors is a clean no-op.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(z_big));
    const zb_ptr = m.mlx_array_data_bfloat16(z_big).?;
    const ob_ptr = m.mlx_array_data_bfloat16(o_big).?;
    for (0..4 * 32) |idx| {
        try std.testing.expectEqual(@as(u16, 0), zb_ptr[idx]);
        try std.testing.expectEqual(qs.f32ToBf16(1.0), ob_ptr[idx]);
    }

    // 3. Strided `mlx_concatenate_axis` batched single-encodeOp path (non-contiguous transposed views).
    {
        const ctx_c = try m.getContext();
        var case_c = try test_operands.Case.init(ctx_c, std.testing.allocator, .{ .seed = 0x5d9a_4109 });
        defer case_c.deinit();
        const dc = try case_c.dims(.{ .R = 4, .C = 8 });
        var t_a = m.mlx_array_new();
        defer _ = m.mlx_array_free(t_a);
        var t_b = m.mlx_array_new();
        defer _ = m.mlx_array_free(t_b);
        var h_a: [4 * 8]u16 = undefined;
        var h_b: [4 * 8]u16 = undefined;
        for (0..4 * 8) |idx| {
            h_a[idx] = qs.f32ToBf16(@as(f32, @floatFromInt(idx + 1)) * 0.25);
            h_b[idx] = qs.f32ToBf16(@as(f32, @floatFromInt(idx + 100)) * 0.25);
        }
        const a_op = try case_c.mlxInput("a_raw", .bfloat16, &.{ dc.R, dc.C }, .{ .set = .{ .literal_u16 = &h_a } });
        const b_op = try case_c.mlxInput("b_raw", .bfloat16, &.{ dc.R, dc.C }, .{ .set = .{ .literal_u16 = &h_b } });
        const a_raw = a_op.mlx_arr.?;
        const b_raw = b_op.mlx_arr.?;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&t_a, a_raw, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&t_b, b_raw, s));

        var parts = [_]m.mlx_array{ t_a, t_b };
        const pvec = m.mlx_vector_array_new_data(&parts, 2);
        defer _ = m.mlx_vector_array_free(pvec);
        var cat_strided = m.mlx_array_new();
        defer _ = m.mlx_array_free(cat_strided);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&cat_strided, pvec, 1, s));
        const cs_ptr = m.mlx_array_data_bfloat16(cat_strided).?;
        for (0..8) |r| {
            for (0..4) |c| {
                try std.testing.expectEqual(h_a[c * 8 + r], cs_ptr[r * 8 + c]);
                try std.testing.expectEqual(h_b[c * 8 + r], cs_ptr[r * 8 + (c + 4)]);
            }
        }

        // 4. `mlx_slice_update` full-overwrite fast path + `mlx_slice_update_inplace` leading-1 dim promotion.
        const st2 = [_]c_int{ 0, 0 };
        const sp2 = [_]c_int{ 4, 8 };
        const sr2 = [_]c_int{ 1, 1 };
        var full_upd = m.mlx_array_new();
        defer _ = m.mlx_array_free(full_upd);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&full_upd, a_raw, b_raw, &st2, 2, &sp2, 2, &sr2, 2, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(full_upd));
        // Stock `ops.cpp:910-913`: whole-array slice_update returns `upd` itself (preserving its strides).
        const fu_st = m.mlx_array_strides(full_upd);
        const b_st = m.mlx_array_strides(b_raw);
        try std.testing.expectEqualSlices(usize, b_st[0..2], fu_st[0..2]);
        const fu_ptr = m.mlx_array_data_bfloat16(full_upd).?;
        for (0..4) |r| {
            for (0..8) |c| {
                try std.testing.expectEqual(h_b[r * 8 + c], fu_ptr[r * fu_st[0] + c * fu_st[1]]);
            }
        }
        try case_c.finish();
    }

    // 4D padded KV cache `[B=1, H=3, CAP=7, D=16]` (`dst_ss > D`, non-zero offset) updated in-place
    // by 3D `[H=3, S_new=2, D=16]` (leading size-1 dim promoted) at non-zero step offset.
    {
        var ctx = try qs.Context.init(std.testing.allocator);
        defer ctx.deinit();
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_1001 });
        defer case.deinit();

        const d = try case.dimsAllow(.{ .B = 1, .H = 5, .CAP = 7, .S_new = 2, .D = 16 }, .{ .one = &.{.B} });
        const step: i32 = try case.offset("kv3d_step", 1, d.CAP - d.S_new);
        const kv_op = try case.mlxInput("kv3d", .bfloat16, &.{ d.B, d.H, d.CAP, d.D }, .{ .gpu_writable = true });
        const upd3_op = try case.mlxInput("upd3", .bfloat16, &.{ d.H, d.S_new, d.D }, .{});

        // `.kv_append` fast path requires full B/H/D match, so only axis 2 (`step`) has shape freedom.
        const kv_st = [_]c_int{ 0, 0, @intCast(step), 0 };
        const kv_sp = [_]c_int{ 1, @intCast(d.H), @intCast(step + d.S_new), @intCast(d.D) };
        const kv_sr = [_]c_int{ 1, 1, 1, 1 };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(kv_op.mlx_arr.?, upd3_op.mlx_arr.?, &kv_st, 4, &kv_sp, 4, &kv_sr, 4, s));

        // Follow-up 3D->4D promoted sub-slice update seeding every axis whose shape allows non-zero start (H, CAP, D).
        const ds = try case.dims(.{ .Hs = 2, .Ss = 3, .Ds = 8 });
        const h0: i32 = try case.offset("kv3d_h0", 1, d.H - ds.Hs);
        const s0: i32 = try case.offset("kv3d_s0", 1, d.CAP - ds.Ss);
        const d0: i32 = try case.offset("kv3d_d0", 1, d.D - ds.Ds);
        const sub3_op = try case.mlxInput("sub3", .bfloat16, &.{ ds.Hs, ds.Ss, ds.Ds }, .{});
        const sub_st = [_]c_int{ 0, @intCast(h0), @intCast(s0), @intCast(d0) };
        const sub_sp = [_]c_int{ 1, @intCast(h0 + ds.Hs), @intCast(s0 + ds.Ss), @intCast(d0 + ds.Ds) };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(kv_op.mlx_arr.?, sub3_op.mlx_arr.?, &sub_st, 4, &sub_sp, 4, &kv_sr, 4, s));

        var kv_mat = m.mlx_array_new();
        defer _ = m.mlx_array_free(kv_mat);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&kv_mat, kv_op.mlx_arr.?, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(kv_mat));
        const kv_ptr = m.mlx_array_data_bfloat16(kv_mat).?;

        const kv_init = try kv_op.logical(u16);
        const upd3_log = try upd3_op.logical(u16);
        const sub3_log = try sub3_op.logical(u16);
        const h_u: usize = @intCast(d.H);
        const cap_u: usize = @intCast(d.CAP);
        const snew_u: usize = @intCast(d.S_new);
        const d_u: usize = @intCast(d.D);
        const step_u: usize = @intCast(step);
        const h0_u: usize = @intCast(h0);
        const s0_u: usize = @intCast(s0);
        const d0_u: usize = @intCast(d0);
        const ss_u: usize = @intCast(ds.Ss);
        const ds_u: usize = @intCast(ds.Ds);
        for (0..h_u) |h| {
            for (0..cap_u) |seq| {
                for (0..d_u) |d_i| {
                    const idx = (h * cap_u + seq) * d_u + d_i;
                    const in_sub = h >= h0_u and h < h0_u + @as(usize, @intCast(ds.Hs)) and
                        seq >= s0_u and seq < s0_u + ss_u and
                        d_i >= d0_u and d_i < d0_u + ds_u;
                    const want = if (in_sub)
                        sub3_log[((h - h0_u) * ss_u + (seq - s0_u)) * ds_u + (d_i - d0_u)]
                    else if (seq >= step_u and seq < step_u + snew_u)
                        upd3_log[(h * snew_u + (seq - step_u)) * d_u + d_i]
                    else
                        kv_init[idx];
                    try std.testing.expectEqual(want, kv_ptr[idx]);
                }
            }
        }
        try case.finish();
    }
}

test "gpu: Wave 16 zero-copy strided mlx_reshape view + cross-boundary fallback 0-ULP exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_410a });
    defer case.deinit();
    const d = try case.dimsAllow(.{ .B = 1, .T = 8, .C = 24 }, .{ .one = &.{.B} });

    // Base tensor [1, 8, 24] bf16 (simulates joined_qkvi); slice [1, 8, 16] has stride [192, 24, 1].
    var host_base: [1 * 8 * 24]u16 = undefined;
    for (0..host_base.len) |i| host_base[i] = qs.f32ToBf16(@as(f32, @floatFromInt(i % 97)) * 0.25 - 12.0);
    const base_op = try case.mlxInput("base", .bfloat16, &.{ d.B, d.T, d.C }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = &host_base },
    });
    const base_arr = base_op.mlx_arr.?;

    const st3 = [_]c_int{ 1, 1, 1 };
    var sl = m.mlx_array_new();
    defer _ = m.mlx_array_free(sl);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&sl, base_arr, &[_]c_int{ 0, 0, 4 }, 3, &[_]c_int{ 1, 8, 20 }, 3, &st3, 3, s));

    // 1) Zero-copy strided reshape [1, 8, 16] -> [1, 8, 4, 4]: must remain a non-contiguous view!
    var view4 = m.mlx_array_new();
    defer _ = m.mlx_array_free(view4);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&view4, sl, &[_]c_int{ 1, 8, 4, 4 }, 4, s));
    var is_rc = true;
    try std.testing.expectEqual(@as(c_int, 0), m._mlx_array_is_row_contiguous(&is_rc, view4));
    try std.testing.expect(!is_rc);

    // Materialize view4 via mlx_copy and compare bit-for-bit against host reference.
    var view4_c = m.mlx_array_new();
    defer _ = m.mlx_array_free(view4_c);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&view4_c, view4, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(view4_c));
    const got4 = m.mlx_array_data_bfloat16(view4_c).?;
    for (0..8) |t| {
        for (0..16) |c| {
            try std.testing.expectEqual(host_base[t * 24 + 4 + c], got4[t * 16 + c]);
        }
    }

    // 2) Cross-boundary reshape [1, 8, 16] -> [32, 4]: must fall back to contiguous copy & match bit-for-bit!
    var cross2 = m.mlx_array_new();
    defer _ = m.mlx_array_free(cross2);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&cross2, sl, &[_]c_int{ 32, 4 }, 2, s));
    var cross_rc = false;
    try std.testing.expectEqual(@as(c_int, 0), m._mlx_array_is_row_contiguous(&cross_rc, cross2));
    try std.testing.expect(cross_rc);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(cross2));
    const got2 = m.mlx_array_data_bfloat16(cross2).?;
    for (0..8) |t| {
        for (0..16) |c| {
            try std.testing.expectEqual(host_base[t * 24 + 4 + c], got2[t * 16 + c]);
        }
    }
    try case.finish();
}

test "gpu: #505 mlx_remainder int64 and uint64 floor-mod semantics" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_5051 });
    defer case.deinit();

    // 1. int64: all four sign combinations, exact multiple, zero numerator, 64-bit extremes,
    //    INT64_MIN % -1, and a zero divisor. Stock's kernel has no guard: on the GPU, x % 0 is x
    //    (the binary.remainder parity rows compare it with stock bit for bit).
    {
        const a_vals = [_]i64{
            7,
            -7,
            7,
            -7,
            -6,
            0,
            std.math.maxInt(i64),
            std.math.minInt(i64),
            std.math.minInt(i64),
            7,
        };
        const b_vals = [_]i64{ 3, 3, -3, -3, 3, 5, 3, 3, -1, 0 };
        const want = [_]i64{ 1, 2, -2, -1, 0, 0, 1, 1, 0, 7 };
        const d1 = try case.dims(.{ .N1 = @as(i32, @intCast(a_vals.len)) });

        const a = try case.mlxInput("i64_a", .int64, &.{d1.N1}, .{ .layout = .packed_no_contract, .set = .{ .literal_i64 = &a_vals } });
        const b = try case.mlxInput("i64_b", .int64, &.{d1.N1}, .{ .layout = .packed_no_contract, .set = .{ .literal_i64 = &b_vals } });

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_remainder(&out, a.mlx_arr.?, b.mlx_arr.?, s));
        const got = m.mlx_array_data_int64(out).?;
        try std.testing.expectEqualSlices(i64, &want, got[0..want.len]);
    }

    // 2. uint64: standard values, > 32-bit values, UINT64_MAX, and a zero divisor (x % 0 is x, as stock).
    {
        const a_vals = [_]u64{ 7, 10, 0, std.math.maxInt(u64), 1_000_000_000_007, 7 };
        const b_vals = [_]u64{ 3, 5, 7, 10, 1_000_000_000_000, 0 };
        const want = [_]u64{ 1, 0, 0, 5, 7, 7 };
        const d2 = try case.dims(.{ .N2 = @as(i32, @intCast(a_vals.len)) });

        const a = try case.mlxInput("u64_a", .uint64, &.{d2.N2}, .{ .layout = .packed_no_contract, .set = .{ .literal_u64 = &a_vals } });
        const b = try case.mlxInput("u64_b", .uint64, &.{d2.N2}, .{ .layout = .packed_no_contract, .set = .{ .literal_u64 = &b_vals } });

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_remainder(&out, a.mlx_arr.?, b.mlx_arr.?, s));
        const got = m.mlx_array_data_uint64(out).?;
        try std.testing.expectEqualSlices(u64, &want, got[0..want.len]);
    }

    // 3. Strided + broadcast int64 & uint64: padded `.default_inner_unit` [3, 5] % [5]
    //    (non-contiguous `a` exercises general strided indexing).
    {
        const d3 = try case.dims(.{ .R = 3, .C = 5 });
        const a_i64 = [_]i64{
            7,   -7,  11,  -11, 25,
            -19, 31,  -37, 43,  -53,
            61,  -67, 71,  -73, 89,
        };
        const b_i64 = [_]i64{ 3, 4, -5, -7, 6 };
        const a = try case.mlxInput("i64_strided_a", .int64, &.{ d3.R, d3.C }, .{
            .layout = .default_inner_unit,
            .set = .{ .literal_i64 = &a_i64 },
        });
        const b = try case.mlxInput("i64_bcast_b", .int64, &.{d3.C}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i64 = &b_i64 },
        });

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_remainder(&out, a.mlx_arr.?, b.mlx_arr.?, s));
        const got = m.mlx_array_data_int64(out).?;
        for (0..3) |r| {
            for (0..5) |c| {
                const av = a_i64[r * 5 + c];
                const bv = b_i64[c];
                const rem = @rem(av, bv);
                const want_v = if (rem != 0 and ((rem < 0) != (bv < 0))) rem + bv else rem;
                try std.testing.expectEqual(want_v, got[r * 5 + c]);
            }
        }

        const a_u64 = [_]u64{
            17,  29,  41,  53,  67,
            71,  83,  97,  109, 127,
            131, 149, 163, 179, 191,
        };
        const b_u64 = [_]u64{ 5, 7, 11, 13, 17 };
        const au = try case.mlxInput("u64_strided_a", .uint64, &.{ d3.R, d3.C }, .{
            .layout = .default_inner_unit,
            .set = .{ .literal_u64 = &a_u64 },
        });
        const bu = try case.mlxInput("u64_bcast_b", .uint64, &.{d3.C}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u64 = &b_u64 },
        });
        var out_u = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_u);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_remainder(&out_u, au.mlx_arr.?, bu.mlx_arr.?, s));
        const got_u = m.mlx_array_data_uint64(out_u).?;
        for (0..3) |r| {
            for (0..5) |c| {
                try std.testing.expectEqual(a_u64[r * 5 + c] % b_u64[c], got_u[r * 5 + c]);
            }
        }
    }
    try case.finish();
}

test "gpu: #505 mlx bitwise and shift ops refuse float dtypes before dispatch" {
    const m = qs.mlx;
    const ext = qs.ext;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_410b });
    defer case.deinit();

    var err_buf: [512]u8 = undefined;
    _ = m.takeError(&err_buf);
    defer _ = m.takeError(&err_buf);

    const d = try case.dims(.{ .N = 2 });
    const f32_a = (try case.mlxInput("f32_a", .float32, &.{d.N}, .{ .set = .{ .literal_f32 = &.{ 3.0, 5.0 } } })).mlx_arr.?;
    const f32_b = (try case.mlxInput("f32_b", .float32, &.{d.N}, .{ .set = .{ .literal_f32 = &.{ 2.0, 1.0 } } })).mlx_arr.?;
    const f16_a = (try case.mlxInput("f16_a", .float16, &.{d.N}, .{ .set = .{ .literal_f16 = &.{ 3.0, 5.0 } } })).mlx_arr.?;
    const f16_b = (try case.mlxInput("f16_b", .float16, &.{d.N}, .{ .set = .{ .literal_f16 = &.{ 2.0, 1.0 } } })).mlx_arr.?;
    const bf16_a = (try case.mlxInput("bf16_a", .bfloat16, &.{d.N}, .{ .set = .{ .literal_u16 = &.{ ext.f32ToBf16(3.0), ext.f32ToBf16(5.0) } } })).mlx_arr.?;
    const bf16_b = (try case.mlxInput("bf16_b", .bfloat16, &.{d.N}, .{ .set = .{ .literal_u16 = &.{ ext.f32ToBf16(2.0), ext.f32ToBf16(1.0) } } })).mlx_arr.?;
    const i32_a = (try case.mlxInput("i32_a", .int32, &.{d.N}, .{ .set = .{ .literal_i32 = &.{ 0b1100, 0b1010 } } })).mlx_arr.?;
    const i32_b = (try case.mlxInput("i32_b", .int32, &.{d.N}, .{ .set = .{ .literal_i32 = &.{ 0b1010, 0b0011 } } })).mlx_arr.?;
    const u64_a = (try case.mlxInput("u64_a", .uint64, &.{d.N}, .{ .set = .{ .literal_u64 = &.{ 4, 8 } } })).mlx_arr.?;
    const f32_empty = (try case.mlxEmpty("f32_empty", .float32, &.{0})).mlx_arr.?;

    const BinFn = *const fn (*m.mlx_array, m.mlx_array, m.mlx_array, m.mlx_stream) callconv(.c) c_int;
    const ops = [_]BinFn{
        m.mlx_bitwise_and,
        m.mlx_bitwise_xor,
        m.mlx_left_shift,
        m.mlx_right_shift,
    };
    const float_pairs = [_][2]m.mlx_array{
        .{ f32_a, f32_b },
        .{ f16_a, f16_b },
        .{ bf16_a, bf16_b },
        .{ f32_a, i32_b },
        .{ u64_a, i32_b }, // promotes to float32
        .{ f32_empty, f32_empty }, // refused before total == 0 fast return
    };

    for (ops) |op_fn| {
        for (float_pairs) |pair| {
            _ = m.takeError(&err_buf);
            const ops_before = m.op_count.load(.acquire);
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);

            try std.testing.expectEqual(@as(c_int, -1), op_fn(&out, pair[0], pair[1], s));
            try std.testing.expectEqual(ops_before, m.op_count.load(.acquire));
            try std.testing.expect(m.errorPending());
            const msg = m.takeError(&err_buf) orelse return error.MissingDiagnostic;
            try std.testing.expect(msg.len > 0);
        }
    }

    // Positive integer control: bitwise and shift on int32 still succeed with exact results.
    {
        var out_and = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_and);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_bitwise_and(&out_and, i32_a, i32_b, s));
        try std.testing.expectEqualSlices(i32, &[_]i32{ 0b1000, 0b0010 }, m.mlx_array_data_int32(out_and).?[0..2]);

        var out_xor = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_xor);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_bitwise_xor(&out_xor, i32_a, i32_b, s));
        try std.testing.expectEqualSlices(i32, &[_]i32{ 0b0110, 0b1001 }, m.mlx_array_data_int32(out_xor).?[0..2]);

        const sh = (try case.mlxInput("sh", .int32, &.{d.N}, .{ .set = .{ .literal_i32 = &.{ 1, 2 } } })).mlx_arr.?;

        var out_lsh = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_lsh);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_left_shift(&out_lsh, i32_a, sh, s));
        try std.testing.expectEqualSlices(i32, &[_]i32{ 0b11000, 0b101000 }, m.mlx_array_data_int32(out_lsh).?[0..2]);

        var out_rsh = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_rsh);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_right_shift(&out_rsh, i32_a, sh, s));
        try std.testing.expectEqualSlices(i32, &[_]i32{ 0b0110, 0b0010 }, m.mlx_array_data_int32(out_rsh).?[0..2]);
    }
    try case.finish();
}

const GatherCase = struct {
    name: []const u8,
    a_shape: []const c_int,
    lhs: ?[]const u32 = null,
    lhs_shape: []const c_int = &.{},
    lhs_dtype: qs.mlx.mlx_dtype = .int32,
    rhs: ?[]const u32 = null,
    rhs_shape: []const c_int = &.{},
    rhs_dtype: qs.mlx.mlx_dtype = .int32,
    // Flattened broadcast indices and output shape stock produces; null when stock refuses the call.
    want_lhs: ?[]const u32 = null,
    want_rhs: []const u32 = &.{},
    want_shape: []const c_int = &.{},
};

/// The bit pattern of the int32 index -v, for the u32 case tables.
fn neg(comptime v: i32) u32 {
    return @bitCast(-v);
}

/// An index array of dtype `dt` holding `vals`: each entry is a u32 bit pattern, read as i32
/// for signed dtypes (sign-extended to 64 bits) and as u32 otherwise. Owned by `case`.
fn gatherIndexArray(
    case: *test_operands.Case,
    name: []const u8,
    vals: ?[]const u32,
    shape: []const c_int,
    dt: qs.mlx.mlx_dtype,
) !?qs.mlx.mlx_array {
    const v = vals orelse return null;
    var i_shape: [8]i32 = undefined;
    for (shape, 0..) |dim, idx| i_shape[idx] = @intCast(dim);
    const sh = i_shape[0..shape.len];
    const qs_dt = try qs.mlx.toQsDType(dt);
    const op = switch (dt) {
        .bool_ => blk: {
            var tmp: [16]bool = undefined;
            for (v, 0..) |bits, i| tmp[i] = bits != 0;
            break :blk try case.mlxInput(name, qs_dt, sh, .{ .set = .{ .literal_bool = tmp[0..v.len] } });
        },
        .int8 => blk: {
            var tmp: [16]i8 = undefined;
            for (v, 0..) |bits, i| tmp[i] = @intCast(@as(i32, @bitCast(bits)));
            break :blk try case.mlxInput(name, qs_dt, sh, .{ .set = .{ .literal_i8 = tmp[0..v.len] } });
        },
        .uint8 => blk: {
            var tmp: [16]u8 = undefined;
            for (v, 0..) |bits, i| tmp[i] = @intCast(bits);
            break :blk try case.mlxInput(name, qs_dt, sh, .{ .set = .{ .literal_u8 = tmp[0..v.len] } });
        },
        .int16 => blk: {
            var tmp: [16]i16 = undefined;
            for (v, 0..) |bits, i| tmp[i] = @intCast(@as(i32, @bitCast(bits)));
            break :blk try case.mlxInput(name, qs_dt, sh, .{ .set = .{ .literal_i16 = tmp[0..v.len] } });
        },
        .uint16 => blk: {
            var tmp: [16]u16 = undefined;
            for (v, 0..) |bits, i| tmp[i] = @intCast(bits);
            break :blk try case.mlxInput(name, qs_dt, sh, .{ .set = .{ .literal_u16 = tmp[0..v.len] } });
        },
        .int32 => blk: {
            var tmp: [16]i32 = undefined;
            for (v, 0..) |bits, i| tmp[i] = @bitCast(bits);
            break :blk try case.mlxInput(name, qs_dt, sh, .{ .set = .{ .literal_i32 = tmp[0..v.len] } });
        },
        .uint32 => try case.mlxInput(name, qs_dt, sh, .{ .set = .{ .literal_u32 = v } }),
        .int64 => blk: {
            var tmp: [16]i64 = undefined;
            for (v, 0..) |bits, i| tmp[i] = @as(i32, @bitCast(bits));
            break :blk try case.mlxInput(name, qs_dt, sh, .{ .set = .{ .literal_i64 = tmp[0..v.len] } });
        },
        .uint64 => blk: {
            var tmp: [16]u64 = undefined;
            for (v, 0..) |bits, i| tmp[i] = bits;
            break :blk try case.mlxInput(name, qs_dt, sh, .{ .set = .{ .literal_u64 = tmp[0..v.len] } });
        },
        .float32 => blk: {
            var tmp: [16]f32 = undefined;
            for (v, 0..) |bits, i| tmp[i] = @floatFromInt(@as(i32, @bitCast(bits)));
            break :blk try case.mlxInput(name, qs_dt, sh, .{ .set = .{ .literal_f32 = tmp[0..v.len] } });
        },
        else => unreachable,
    };
    return op.mlx_arr.?;
}

test "gpu: mlx gather_mm and gather_qmm broadcast lhs and rhs indices as stock does" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_410c });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .U1 = 1, .U2 = 1 }, .{ .one = &.{ .U1, .U2 }, .equal = &.{.{ .U1, .U2 }} });

    const T = 4;
    const E = 3;
    const K = 128;
    const N = 8;
    const GS = 64;
    const NG = K / GS;

    const X_ROWS = 6;
    var x_host: [X_ROWS * K]u16 = undefined;
    for (0..X_ROWS) |t| for (0..K) |k| {
        x_host[t * K + k] = qs.f32ToBf16(@floatFromInt(@as(i32, @intCast((t * 7 + k * 3) % 9)) - 4));
    };
    // 4-bit affine weights with dyadic scales and integer biases: every product and partial sum is exact
    // in f32, so the only rounding is the final one to bf16. gather_mm gets the same weights dequantized.
    var wq_host: [E * N * K / 8]u32 = @splat(0);
    var sc_host: [E * N * NG]u16 = undefined;
    var bi_host: [E * N * NG]u16 = undefined;
    var deq: [E * N * K]f32 = undefined;
    var w_dense: [E * K * N]u16 = undefined;
    for (0..E) |e| for (0..N) |n| {
        for (0..NG) |g| {
            const half = (e + n + g) % 2 == 0;
            sc_host[(e * N + n) * NG + g] = qs.f32ToBf16(if (half) 0.5 else 1.0);
            bi_host[(e * N + n) * NG + g] = qs.f32ToBf16(if (half) -4.0 else -8.0);
        }
        for (0..K) |k| {
            const i = (e * N + n) * K + k;
            const code: u32 = @intCast((e * 5 + n * 3 + k * 7 + (k / 16) * e) % 16);
            wq_host[i / 8] |= code << @intCast((k % 8) * 4);
            const sg = (e * N + n) * NG + k / GS;
            deq[i] = @as(f32, @floatFromInt(code)) * qs.bf16ToF32(sc_host[sg]) + qs.bf16ToF32(bi_host[sg]);
            w_dense[(e * K + k) * N + n] = qs.f32ToBf16(deq[i]);
        }
    };
    const b_arr = (try case.mlxInput("w_dense", .bfloat16, &.{ E, K, N }, .{ .set = .{ .literal_u16 = &w_dense } })).mlx_arr.?;
    // Batch-strided view of `w_dense`: slice `[0..E, 0..K, 0..N]` from `[E, K + 8, N]` with poisoned
    // tail rows so `mat_batch_stride = (K + 8) * N != K * N` (pins `tid.z * p.mat_batch_stride`).
    const K_PAD = K + 8;
    var w_dense_pad: [E * K_PAD * N]u16 = @splat(qs.f32ToBf16(47.0));
    for (0..E) |e| for (0..K) |k| for (0..N) |n| {
        w_dense_pad[(e * K_PAD + k) * N + n] = w_dense[(e * K + k) * N + n];
    };
    const b_pad_arr = (try case.mlxInput("w_dense_pad", .bfloat16, &.{ E, K_PAD, N }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &w_dense_pad } })).mlx_arr.?;
    var b_strided = m.mlx_array_new();
    defer _ = m.mlx_array_free(b_strided);
    try std.testing.expectEqual(
        @as(c_int, 0),
        m.mlx_slice(&b_strided, b_pad_arr, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ E, K, N }, 3, &[_]c_int{ 1, 1, 1 }, 3, s),
    );
    const wq = (try case.mlxInput("wq", .uint32, &.{ E, N, K / 8 }, .{ .set = .{ .literal_u32 = &wq_host } })).mlx_arr.?;
    const sc = (try case.mlxInput("sc", .bfloat16, &.{ E, N, NG }, .{ .set = .{ .literal_u16 = &sc_host } })).mlx_arr.?;
    const bi = (try case.mlxInput("bi", .bfloat16, &.{ E, N, NG }, .{ .set = .{ .literal_u16 = &bi_host } })).mlx_arr.?;
    const no_scale = m.mlx_array_new();
    defer _ = m.mlx_array_free(no_scale);
    const no_idx = m.mlx_array_new();
    defer _ = m.mlx_array_free(no_idx);

    const rhs_tk = [_]u32{ 2, 0, 1, 2, 0, 0, 2, 1 };
    const rhs_kt = [_]u32{ 2, 0, 1, 2, 0, 1, 2, 0 };
    const cases = [_]GatherCase{
        // The MoE call: a batch [T,1] against rhs [T,topk]; lhs defaults to arange(T).reshape(T,1).
        .{ .name = "a [4,1,1,K], rhs [4,2]", .a_shape = &.{ T, 1, 1, K }, .rhs = &rhs_tk, .rhs_shape = &.{ T, 2 }, .want_lhs = &.{ 0, 0, 1, 1, 2, 2, 3, 3 }, .want_rhs = &rhs_tk, .want_shape = &.{ T, 2, 1, N } },
        // The default lhs has shape [4], which does not broadcast against [4,2].
        .{ .name = "a [4,1,K], rhs [4,2]", .a_shape = &.{ T, 1, K }, .rhs = &rhs_tk, .rhs_shape = &.{ T, 2 } },
        // a batch [1,T] against rhs [topk,T]: the default lhs is m % T, not m / topk.
        .{ .name = "a [1,4,1,K], rhs [2,4]", .a_shape = &.{ 1, T, 1, K }, .rhs = &rhs_kt, .rhs_shape = &.{ 2, T }, .want_lhs = &.{ 0, 1, 2, 3, 0, 1, 2, 3 }, .want_rhs = &rhs_kt, .want_shape = &.{ 2, T, 1, N } },
        // lhs [T,1] against rhs [T,topk]: lhs has fewer elements than the output batch.
        .{ .name = "lhs [4,1] u32, rhs [4,2]", .a_shape = &.{ T, 1, K }, .lhs = &.{ 2, 0, 3, 1 }, .lhs_shape = &.{ T, 1 }, .lhs_dtype = .uint32, .rhs = &rhs_tk, .rhs_shape = &.{ T, 2 }, .want_lhs = &.{ 2, 2, 0, 0, 3, 3, 1, 1 }, .want_rhs = &rhs_tk, .want_shape = &.{ T, 2, 1, N } },
        // lhs given, rhs absent: rhs defaults to arange(E), and the output shape is the broadcast's.
        .{ .name = "lhs [2,1], no rhs", .a_shape = &.{ T, 1, K }, .lhs = &.{ 3, 1 }, .lhs_shape = &.{ 2, 1 }, .want_lhs = &.{ 3, 3, 3, 1, 1, 1 }, .want_rhs = &.{ 0, 1, 2, 0, 1, 2 }, .want_shape = &.{ 2, E, 1, N } },
        // Negative int32 indices wrap once, as qs_read_idx does on main: -1 is the last row or expert.
        .{ .name = "negative i32 lhs [4,1], rhs [4,2]", .a_shape = &.{ T, 1, K }, .lhs = &.{ neg(1), 0, neg(2), 1 }, .lhs_shape = &.{ T, 1 }, .rhs = &.{ neg(1), 0, 1, neg(1), 0, 0, 2, 1 }, .rhs_shape = &.{ T, 2 }, .want_lhs = &.{ 3, 3, 0, 0, 2, 2, 1, 1 }, .want_rhs = &rhs_tk, .want_shape = &.{ T, 2, 1, N } },
        // 1-, 2- and 8-byte integer indices are converted to 32 bits before the kernel reads them.
        .{ .name = "int8 lhs [4,1], int64 rhs [4,2]", .a_shape = &.{ T, 1, K }, .lhs = &.{ neg(1), 0, neg(2), 1 }, .lhs_shape = &.{ T, 1 }, .lhs_dtype = .int8, .rhs = &.{ neg(1), 0, 1, neg(1), 0, 0, 2, 1 }, .rhs_shape = &.{ T, 2 }, .rhs_dtype = .int64, .want_lhs = &.{ 3, 3, 0, 0, 2, 2, 1, 1 }, .want_rhs = &rhs_tk, .want_shape = &.{ T, 2, 1, N } },
        .{ .name = "uint16 lhs [4,1], uint64 rhs [4,2]", .a_shape = &.{ T, 1, K }, .lhs = &.{ 2, 0, 3, 1 }, .lhs_shape = &.{ T, 1 }, .lhs_dtype = .uint16, .rhs = &rhs_tk, .rhs_shape = &.{ T, 2 }, .rhs_dtype = .uint64, .want_lhs = &.{ 2, 2, 0, 0, 3, 3, 1, 1 }, .want_rhs = &rhs_tk, .want_shape = &.{ T, 2, 1, N } },
        .{ .name = "int16 lhs [4,1], uint8 rhs [4,2]", .a_shape = &.{ T, 1, K }, .lhs = &.{ 2, neg(4), 3, 1 }, .lhs_shape = &.{ T, 1 }, .lhs_dtype = .int16, .rhs = &rhs_tk, .rhs_shape = &.{ T, 2 }, .rhs_dtype = .uint8, .want_lhs = &.{ 2, 2, 0, 0, 3, 3, 1, 1 }, .want_rhs = &rhs_tk, .want_shape = &.{ T, 2, 1, N } },
        // lhs [1] broadcasts against the default rhs [3], so the dtype is the only reason to refuse.
        .{ .name = "bool lhs [1]", .a_shape = &.{ T, 1, K }, .lhs = &.{1}, .lhs_shape = &.{1}, .lhs_dtype = .bool_ },
        .{ .name = "float lhs [1]", .a_shape = &.{ T, 1, K }, .lhs = &.{1}, .lhs_shape = &.{1}, .lhs_dtype = .float32 },
        // No indices: stock forwards gather_mm -> matmul (broadcasts 2-D a with 3-D b to [E,2,N])
        // and gather_qmm -> quantized_matmul (ops.cpp:5097 broadcasts only when x.ndim > 2 && w.ndim > 2,
        // so 2-D a with 3-D w produces [2,N] using w[0]).
        .{ .name = "a [3,1,K], no indices", .a_shape = &.{ E, 1, K }, .want_lhs = &.{ 0, 1, 2 }, .want_rhs = &.{ 0, 1, 2 }, .want_shape = &.{ E, 1, N } },
        .{ .name = "a [3,2,K], no indices", .a_shape = &.{ E, 2, K }, .want_lhs = &.{ 0, 1, 2, 3, 4, 5 }, .want_rhs = &.{ 0, 0, 1, 1, 2, 2 }, .want_shape = &.{ E, 2, N } },
        .{ .name = "a [2,K], no indices", .a_shape = &.{ 2, K }, .want_lhs = &.{ 0, 1, 0, 1, 0, 1 }, .want_rhs = &.{ 0, 0, 1, 1, 2, 2 }, .want_shape = &.{ E, 2, N } },
    };

    var failed: usize = 0;
    inline for (.{ false, true }) |quantized| {
        cases: for (cases) |c| {
            const is_qmm_2dx3d = quantized and c.lhs == null and c.rhs == null and c.a_shape.len == 2;
            const eff_want_lhs: ?[]const u32 = if (is_qmm_2dx3d) &.{ 0, 1 } else c.want_lhs;
            const eff_want_rhs: []const u32 = if (is_qmm_2dx3d) &.{ 0, 0 } else c.want_rhs;
            const eff_want_shape: []const c_int = if (is_qmm_2dx3d) &.{ 2, N } else c.want_shape;
            var a_sh_i32: [4]i32 = undefined;
            var a_elems: usize = 1;
            for (c.a_shape, 0..) |dim, di| {
                a_sh_i32[di] = @intCast(dim);
                a_elems *= @intCast(dim);
            }
            const a_arr = (try case.mlxInput("a", .bfloat16, a_sh_i32[0..c.a_shape.len], .{
                .set = .{ .literal_u16 = x_host[0..a_elems] },
            })).mlx_arr.?;
            const lhs = (try gatherIndexArray(&case, "lhs", c.lhs, c.lhs_shape, c.lhs_dtype)) orelse no_idx;
            const rhs = (try gatherIndexArray(&case, "rhs", c.rhs, c.rhs_shape, c.rhs_dtype)) orelse no_idx;
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            const rc = if (quantized)
                m.mlx_gather_qmm(&out, a_arr, wq, sc, bi, lhs, rhs, true, m.mlx_optional_int.some(GS), m.mlx_optional_int.some(4), "affine", no_scale, false, s)
            else
                m.mlx_gather_mm(&out, a_arr, if (c.lhs == null and c.rhs == null) b_strided else b_arr, lhs, rhs, false, s);
            const want_lhs = eff_want_lhs orelse {
                if (rc == 0) {
                    std.debug.print("[quicksilver] gather quantized={} '{s}': want an error, got rc=0\n", .{ quantized, c.name });
                    failed += 1;
                }
                continue;
            };
            if (rc != 0) {
                std.debug.print("[quicksilver] gather quantized={} '{s}': rc={d}\n", .{ quantized, c.name, rc });
                failed += 1;
                continue;
            }
            const got_shape = m.mlx_array_shape(out)[0..m.mlx_array_ndim(out)];
            if (!std.mem.eql(c_int, eff_want_shape, got_shape)) {
                std.debug.print("[quicksilver] gather quantized={} '{s}': shape {any}, want {any}\n", .{ quantized, c.name, got_shape, eff_want_shape });
                failed += 1;
                continue;
            }
            const got = m.mlx_array_data_bfloat16(out).?[0 .. want_lhs.len * N];
            for (want_lhs, eff_want_rhs, 0..) |xr, e, p| for (0..N) |n| {
                var acc: f32 = 0;
                for (0..K) |k| acc += qs.bf16ToF32(x_host[xr * K + k]) * deq[(e * N + n) * K + k];
                const want = qs.f32ToBf16(acc);
                if (got[p * N + n] != want) {
                    std.debug.print("[quicksilver] gather quantized={} '{s}': row {d} col {d} got {d}, want {d}\n", .{ quantized, c.name, p, n, qs.bf16ToF32(got[p * N + n]), qs.bf16ToF32(want) });
                    failed += 1;
                    continue :cases;
                }
            };
        }
    }
    try std.testing.expectEqual(@as(usize, 0), failed);
    try case.finish();
}

test "gpu: #1484 clip and random apply or refuse a float64 operand, never drop it" {
    const m = qs.mlx;
    const cpu = m.mlx_default_cpu_stream_new();
    const gpu = m.mlx_default_gpu_stream_new();
    const f = test_operands.mlxValues(&.{ 1, 0.25 }, &.{2}, .float32);
    defer _ = m.mlx_array_free(f);
    const half = test_operands.mlxValues(&.{0.5}, &.{}, .float32);
    defer _ = m.mlx_array_free(half);
    var x = m.mlx_array_new();
    defer _ = m.mlx_array_free(x);
    var bound = m.mlx_array_new();
    defer _ = m.mlx_array_free(bound);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&x, f, .float64, cpu));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&bound, half, .float64, cpu));
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    for ([_]bool{ true, false }, [_][2]f32{ .{ 1, 0.5 }, .{ 0.5, 0.25 } }) |lower, want| {
        const none: m.mlx_array = .{ .ctx = null };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_clip(&out, x, if (lower) bound else none, if (lower) none else bound, cpu));
        try std.testing.expectEqual(m.mlx_dtype.float64, m.mlx_array_dtype(out));
        var back = m.mlx_array_new();
        defer _ = m.mlx_array_free(back);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&back, out, .float32, cpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(back));
        try std.testing.expectEqualSlices(f32, &want, (m.mlx_array_data_float32(back) orelse return error.NoData)[0..2]);
    }
    // A float64 key is not a key: the call fails instead of using the default sequence.
    try std.testing.expect(m.mlx_random_normal(&out, &[_]c_int{4}, 1, .float32, 0, 1, x, gpu) != 0);
}

test "gpu: #1484 quantized calls refuse a float64 biases or global_scale instead of ignoring it" {
    const m = qs.mlx;
    const ok = std.testing.expectEqual;
    const gpu = m.mlx_default_gpu_stream_new();
    const cpu = m.mlx_default_cpu_stream_new();
    const none: m.mlx_array = .{ .ctx = null };
    const no_int: m.mlx_optional_int = .{ .value = 0, .has_value = false };
    const no_dt: m.mlx_optional_dtype = .{ .value = .float32, .has_value = false };
    var vals: [64]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @floatFromInt(i % 7);
    const w = test_operands.mlxValues(&vals, &.{ 2, 32 }, .float32);
    defer _ = m.mlx_array_free(w);
    const one = test_operands.mlxValues(&.{1}, &.{}, .float32);
    defer _ = m.mlx_array_free(one);
    var f64_one = m.mlx_array_new();
    defer _ = m.mlx_array_free(f64_one);
    try ok(@as(c_int, 0), m.mlx_astype(&f64_one, one, .float64, cpu));
    for ([_][*:0]const u8{ "mxfp8", "nvfp4" }) |mode| {
        var q = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(q);
        try ok(@as(c_int, 0), m.mlx_quantize(&q, w, no_int, no_int, mode, none, gpu));
        var qw = m.mlx_array_new();
        defer _ = m.mlx_array_free(qw);
        var qs_ = m.mlx_array_new();
        defer _ = m.mlx_array_free(qs_);
        try ok(@as(c_int, 0), m.mlx_vector_array_get(&qw, q, 0));
        try ok(@as(c_int, 0), m.mlx_vector_array_get(&qs_, q, 1));
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        // Without the extra operand each call works.
        try ok(@as(c_int, 0), m.mlx_dequantize(&out, qw, qs_, none, no_int, no_int, mode, none, no_dt, gpu));
        try ok(@as(c_int, 0), m.mlx_quantized_matmul(&out, w, qw, qs_, none, true, no_int, no_int, mode, gpu));
        try std.testing.expect(m.mlx_quantize(&q, w, no_int, no_int, mode, f64_one, gpu) != 0);
        try std.testing.expect(m.mlx_dequantize(&out, qw, qs_, f64_one, no_int, no_int, mode, none, no_dt, gpu) != 0);
        try std.testing.expect(m.mlx_dequantize(&out, qw, qs_, none, no_int, no_int, mode, f64_one, no_dt, gpu) != 0);
        try std.testing.expect(m.mlx_quantized_matmul(&out, w, qw, qs_, f64_one, true, no_int, no_int, mode, gpu) != 0);
        try std.testing.expect(m.mlx_quantized_matmul_global_scale(&out, w, qw, qs_, none, true, no_int, no_int, mode, f64_one, gpu) != 0);
    }
}

test "gpu: #1484 a shapeless compiled function returns constants of the shape it is called with" {
    const m = qs.mlx;
    const ok = std.testing.expectEqual;
    var stream = m.mlx_default_gpu_stream_new();
    // Outputs: zeros_like(x), and x + ones_like(x).
    const f = struct {
        fn call(res: *m.mlx_vector_array, inp: m.mlx_vector_array, raw: ?*anyopaque) callconv(.c) c_int {
            const s: *const m.mlx_stream = @ptrCast(@alignCast(raw.?));
            var a: [4]m.mlx_array = undefined;
            for (&a) |*v| v.* = m.mlx_array_new();
            defer for (a) |v| {
                _ = m.mlx_array_free(v);
            };
            if (m.mlx_vector_array_get(&a[0], inp, 0) != 0) return -1;
            if (m.mlx_zeros_like(&a[1], a[0], s.*) != 0) return -1;
            if (m.mlx_ones_like(&a[2], a[0], s.*) != 0) return -1;
            if (m.mlx_add(&a[3], a[0], a[2], s.*) != 0) return -1;
            if (res.ctx != null) _ = m.mlx_vector_array_free(res.*);
            res.* = m.mlx_vector_array_new_data(&[_]m.mlx_array{ a[1], a[3] }, 2);
            return 0;
        }
    }.call;
    const eager = m.mlx_closure_new_func_payload(f, &stream, null);
    defer _ = m.mlx_closure_free(eager);
    var fun = m.mlx_closure{ .ctx = null };
    try ok(@as(c_int, 0), m.mlx_compile(&fun, eager, true));
    defer _ = m.mlx_closure_free(fun);
    const vals: [6]f32 = @splat(2);
    for ([_][2]c_int{ .{ 1, 2 }, .{ 2, 3 }, .{ 1, 2 } }) |shape| {
        const n: usize = @intCast(shape[0] * shape[1]);
        const x = test_operands.mlxValues(vals[0..n], &shape, .float32);
        defer _ = m.mlx_array_free(x);
        const ins = m.mlx_vector_array_new_value(x);
        defer _ = m.mlx_vector_array_free(ins);
        var outs = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(outs);
        try ok(@as(c_int, 0), m.mlx_closure_apply(&outs, fun, ins));
        for ([_]f32{ 0, 3 }, 0..) |want, oi| {
            var y = m.mlx_array_new();
            defer _ = m.mlx_array_free(y);
            try ok(@as(c_int, 0), m.mlx_vector_array_get(&y, outs, oi));
            try std.testing.expectEqualSlices(c_int, &shape, m.mlx_array_shape(y)[0..m.mlx_array_ndim(y)]);
            try ok(@as(c_int, 0), m.mlx_array_eval(y));
            for ((m.mlx_array_data_float32(y) orelse return error.NoData)[0..n]) |v| try ok(want, v);
        }
    }
}

test "gpu: #1484 a view at an unaligned byte offset, bf16 prod on the CPU stream, and complex64 text match stock" {
    const m = qs.mlx;
    const ok = std.testing.expectEqual;
    const gpu = m.mlx_default_gpu_stream_new();
    const cpu = m.mlx_default_cpu_stream_new();
    // bytes 0..63; bytes [start, start+16) viewed as int32 and read by a kernel.
    var bytes = m.mlx_array_new();
    defer _ = m.mlx_array_free(bytes);
    try ok(@as(c_int, 0), m.mlx_arange(&bytes, 0, 64, 1, .uint8, gpu));
    const zero = test_operands.mlxValues(&.{0}, &.{}, .float32);
    defer _ = m.mlx_array_free(zero);
    var zero_i = m.mlx_array_new();
    defer _ = m.mlx_array_free(zero_i);
    try ok(@as(c_int, 0), m.mlx_astype(&zero_i, zero, .int32, gpu));
    for (0..8) |start| {
        const lo = [_]c_int{@intCast(start)};
        const hi = [_]c_int{@intCast(start + 16)};
        var cut = m.mlx_array_new();
        defer _ = m.mlx_array_free(cut);
        try ok(@as(c_int, 0), m.mlx_slice(&cut, bytes, &lo, 1, &hi, 1, &[_]c_int{1}, 1, gpu));
        var ints = m.mlx_array_new();
        defer _ = m.mlx_array_free(ints);
        try ok(@as(c_int, 0), m.mlx_view(&ints, cut, .int32, gpu));
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);
        try ok(@as(c_int, 0), m.mlx_add(&y, ints, zero_i, gpu));
        try ok(@as(c_int, 0), m.mlx_array_eval(y));
        const got = (m.mlx_array_data_int32(y) orelse return error.NoData)[0..4];
        for (got, 0..) |v, i| {
            var want: [4]u8 = undefined;
            for (&want, 0..) |*b, j| b.* = @intCast(start + 4 * i + j);
            try ok(std.mem.readInt(i32, &want, .little), v);
        }
    }
    // A slice that is not contiguous: the same item size, and a smaller one, share the slice's own memory.
    var grid = m.mlx_array_new();
    defer _ = m.mlx_array_free(grid);
    try ok(@as(c_int, 0), m.mlx_arange(&grid, 0, 24, 1, .int32, gpu));
    try ok(@as(c_int, 0), m.mlx_reshape(&grid, grid, &[_]c_int{ 4, 6 }, 2, gpu));
    var part = m.mlx_array_new();
    defer _ = m.mlx_array_free(part);
    try ok(@as(c_int, 0), m.mlx_slice(&part, grid, &[_]c_int{ 1, 2 }, 2, &[_]c_int{ 3, 5 }, 2, &[_]c_int{ 1, 1 }, 2, gpu));
    try ok(@as(c_int, 0), m.mlx_array_eval(part));
    for ([_]m.mlx_dtype{ .uint32, .uint16 }) |dt| {
        var v2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(v2);
        try ok(@as(c_int, 0), m.mlx_view(&v2, part, dt, gpu));
        const words: usize = if (dt == .uint16) 2 else 1;
        try ok(@as(c_int, @intCast(3 * words)), m.mlx_array_dim(v2, 1));
        const at: usize = if (dt == .uint16) @intFromPtr(m.mlx_array_data_uint16(v2)) else @intFromPtr(m.mlx_array_data_uint32(v2));
        try ok(@intFromPtr(m.mlx_array_data_int32(part)), at);
        // Read by a kernel: row 1 of the part is 14, 15, 16, whose high halves are 0.
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);
        try ok(@as(c_int, 0), m.mlx_astype(&y, v2, .float32, gpu));
        var c = m.mlx_array_new();
        defer _ = m.mlx_array_free(c);
        try ok(@as(c_int, 0), m.mlx_contiguous(&c, y, false, gpu));
        try ok(@as(c_int, 0), m.mlx_array_eval(c));
        const got = m.mlx_array_data_float32(c) orelse return error.NoData;
        for (0..2) |row| for (0..3) |col| {
            try ok(@as(f32, @floatFromInt(6 * (row + 1) + 2 + col)), got[(row * 3 + col) * words]);
            if (words == 2) try ok(@as(f32, 0), got[(row * 3 + col) * words + 1]);
        };
    }
    // 128 factors of 1 + 2^-7: 2.703125 when accumulated in f32 (stock's CPU).
    const vals: [128]f32 = @splat(1.0078125);
    const f = test_operands.mlxValues(&vals, &.{128}, .float32);
    defer _ = m.mlx_array_free(f);
    var b = m.mlx_array_new();
    defer _ = m.mlx_array_free(b);
    try ok(@as(c_int, 0), m.mlx_astype(&b, f, .bfloat16, gpu));
    var p = m.mlx_array_new();
    defer _ = m.mlx_array_free(p);
    try ok(@as(c_int, 0), m.mlx_prod_axis(&p, b, 0, false, cpu));
    try ok(m.mlx_dtype.bfloat16, m.mlx_array_dtype(p));
    try ok(@as(c_int, 0), m.mlx_astype(&p, p, .float32, gpu));
    var v: f32 = 0;
    try ok(@as(c_int, 0), m.mlx_array_item_float32(&v, p));
    try ok(@as(f32, 2.703125), v);

    const c = test_operands.mlxValues(&.{ 1, -1, 0.5, 2, -3, -0.0 }, &.{3}, .complex64);
    defer _ = m.mlx_array_free(c);
    var str = m.mlx_string_new();
    defer _ = m.mlx_string_free(str);
    try ok(@as(c_int, 0), m.mlx_array_tostring(&str, c));
    // -0.0 >= 0, so stock writes '+' and then the value's own sign.
    try std.testing.expectEqualStrings("array([1-1j, 0.5+2j, -3+-0j], dtype=complex64)", std.mem.span(m.mlx_string_data(str)));
}

test "gpu: #1484 a slice update writes in place into an array made lazily, unless something else holds it" {
    const m = qs.mlx;
    const ok = std.testing.expectEqual;
    const s = m.mlx_default_gpu_stream_new();
    const ones = test_operands.mlxValues(&.{ 7, 7, 7, 7 }, &.{ 1, 4 }, .float32);
    defer _ = m.mlx_array_free(ones);
    const Holder = enum { none, handle, view, view_dropped };
    for ([_]bool{ false, true }) |random| for (std.enums.values(Holder)) |holder| {
        var a = m.mlx_array_new();
        defer _ = m.mlx_array_free(a);
        const sh = [_]c_int{ 3, 4 };
        if (random) {
            try ok(@as(c_int, 0), m.mlx_random_normal(&a, &sh, 2, .float32, 0, 1, .{ .ctx = null }, s));
        } else try ok(@as(c_int, 0), m.mlx_zeros(&a, &sh, 2, .float32, s));
        try ok(@as(c_int, 0), m.mlx_array_eval(a));
        const before = m.mlx_array_data_float32(a) orelse return error.NoData;
        const old = before[4];
        const first = before[0];

        var other = m.mlx_array_new();
        defer _ = m.mlx_array_free(other);
        switch (holder) {
            .none => {},
            .handle => try ok(@as(c_int, 0), m.mlx_array_set(&other, a)),
            .view, .view_dropped => try ok(@as(c_int, 0), m.mlx_slice(&other, a, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 2, 4 }, 2, &[_]c_int{ 1, 1 }, 2, s)),
        }
        try ok(@as(c_int, 0), m.mlx_slice_update(&a, a, ones, &[_]c_int{ 1, 0 }, 2, &[_]c_int{ 2, 4 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        // A holder that is gone before the eval does not force a copy.
        if (holder == .view_dropped) try ok(@as(c_int, 0), m.mlx_array_set(&other, ones));
        try ok(@as(c_int, 0), m.mlx_array_eval(a));
        const after = m.mlx_array_data_float32(a) orelse return error.NoData;
        try ok(@as(f32, 7), after[4]);
        try ok(first, after[0]);
        const in_place = holder == .none or holder == .view_dropped;
        try ok(in_place, before == after);
        if (!in_place) {
            // The other holder still sees the old value.
            try ok(@as(c_int, 0), m.mlx_array_eval(other));
            try ok(old, (m.mlx_array_data_float32(other) orelse return error.NoData)[4]);
        }
    };
}

test "gpu: #1484 slice updates of a held array make one copy at the eval, or none when the holder is gone" {
    const m = qs.mlx;
    const ok = std.testing.expectEqual;
    const s = m.mlx_default_gpu_stream_new();
    const sh = [_]c_int{ 1024, 1024 };
    const bytes: usize = 4 << 20;
    const step = [_]c_int{ 1, 1 };
    const sevens = test_operands.mlxValues(&.{7}, &.{ 1, 1 }, .float32);
    defer _ = m.mlx_array_free(sevens);
    const nines = test_operands.mlxValues(&.{9}, &.{ 1, 1 }, .float32);
    defer _ = m.mlx_array_free(nines);
    for ([_]bool{ true, false }) |held| {
        errdefer std.debug.print("held {}\n", .{held});
        var a = m.mlx_array_new();
        defer _ = m.mlx_array_free(a);
        try ok(@as(c_int, 0), m.mlx_ones(&a, &sh, 2, .float32, s));
        try ok(@as(c_int, 0), m.mlx_array_eval(a));
        const before = m.mlx_array_data_float32(a) orelse return error.NoData;
        var other = m.mlx_array_new();
        defer _ = m.mlx_array_free(other);
        try ok(@as(c_int, 0), m.mlx_slice(&other, a, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 8, 1024 }, 2, &step, 2, s));
        try ok(@as(c_int, 0), m.mlx_synchronize(s));
        try ok(@as(c_int, 0), m.mlx_clear_cache());
        var base: usize = 0;
        try ok(@as(c_int, 0), m.mlx_get_active_memory(&base));
        try ok(@as(c_int, 0), m.mlx_reset_peak_memory());
        // The second write covers part of the first.
        try ok(@as(c_int, 0), m.mlx_slice_update(&a, a, sevens, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 4, 1024 }, 2, &step, 2, s));
        if (!held) try ok(@as(c_int, 0), m.mlx_array_set(&other, sevens));
        try ok(@as(c_int, 0), m.mlx_slice_update(&a, a, nines, &[_]c_int{ 2, 0 }, 2, &[_]c_int{ 6, 1024 }, 2, &step, 2, s));
        try ok(@as(c_int, 0), m.mlx_array_eval(a));
        const after = m.mlx_array_data_float32(a) orelse return error.NoData;
        for ([_]f32{ 7, 7, 9, 9, 9, 9, 1, 1 }, 0..) |want, row| try ok(want, after[row * 1024 + 5]);
        try ok(!held, before == after);
        var peak: usize = 0;
        try ok(@as(c_int, 0), m.mlx_get_peak_memory(&peak));
        try std.testing.expect(peak <= base + bytes / 2 + (if (held) bytes else 0));
        if (held) {
            try ok(@as(c_int, 0), m.mlx_array_eval(other));
            try ok(@as(f32, 1), (m.mlx_array_data_float32(other) orelse return error.NoData)[5]);
        }
    }
}

test "gpu: #1484 joining loaded weights keeps an exact buffer when one of them is small" {
    const m = qs.mlx;
    const ok = std.testing.expectEqual;
    const s = m.mlx_default_gpu_stream_new();
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const big = 1088 * 1024;
    const small = 8 * 1024;
    const json = "{\"big\":{\"dtype\":\"U8\",\"shape\":[1088,1024],\"data_offsets\":[0,1114112]}," ++
        "\"small\":{\"dtype\":\"U8\",\"shape\":[8,1024],\"data_offsets\":[1114112,1122304]}}";
    const len = u64Le(json.len);
    const bytes = try alloc.alloc(u8, big + small);
    defer alloc.free(bytes);
    for (bytes, 0..) |*b, i| b.* = @truncate(i / 1024);
    try writeTmpFile(tmp, "bank.safetensors", &.{ &len, json, bytes });
    const path = try loadTmpPath(tmp, "bank.safetensors");
    defer alloc.free(path);
    var arrays: m.mlx_map_string_to_array = .{};
    var meta: m.mlx_map_string_to_string = .{};
    try ok(@as(c_int, 0), m.mlx_load_safetensors(&arrays, &meta, path.ptr, s));
    defer _ = m.mlx_map_string_to_array_free(arrays);
    defer _ = m.mlx_map_string_to_string_free(meta);
    var parts: [2]m.mlx_array = .{ m.mlx_array_new(), m.mlx_array_new() };
    defer for (parts) |a| {
        _ = m.mlx_array_free(a);
    };
    try ok(@as(c_int, 0), m.mlx_map_string_to_array_get(&parts[0], arrays, "big"));
    try ok(@as(c_int, 0), m.mlx_map_string_to_array_get(&parts[1], arrays, "small"));
    const v = m.mlx_vector_array_new_data(&parts, 2);
    defer _ = m.mlx_vector_array_free(v);
    var bank = m.mlx_array_new();
    defer _ = m.mlx_array_free(bank);
    try ok(@as(c_int, 0), m.mlx_concatenate_axis(&bank, v, 0, s));
    try ok(@as(c_int, 0), m.mlx_array_eval(bank));
    // The pool class would be 1.5 MiB.
    try ok(bytes.len, m.arrayBackingCapacityForTest(bank));
    try std.testing.expectEqualSlices(u8, bytes, m.mlx_array_data_uint8(bank).?[0..bytes.len]);
}

test "gpu: #1484 an operation with nothing to do returns its input, float64 on a GPU stream included" {
    const m = qs.mlx;
    const ok = std.testing.expectEqual;
    const s = m.mlx_default_gpu_stream_new();
    const vals = [_]f64{ 1, 2, 3, 4, 5, 6 };
    const sh = [_]c_int{ 2, 3 };
    const f32s = test_operands.mlxValues(&.{ 1, 2, 3, 4, 5, 6 }, &sh, .float32);
    defer _ = m.mlx_array_free(f32s);
    var a = m.mlx_array_new();
    defer _ = m.mlx_array_free(a);
    try ok(@as(c_int, 0), m.mlx_astype(&a, f32s, .float64, m.mlx_default_cpu_stream_new()));
    const one = m.mlx_vector_array_new_value(a);
    defer _ = m.mlx_vector_array_free(one);
    const zero = [_]c_int{ 0, 0 };
    const step = [_]c_int{ 1, 1 };
    var none: [1]c_int = undefined;
    for (0..11) |i| {
        errdefer std.debug.print("case {d}\n", .{i});
        var r = m.mlx_array_new();
        defer _ = m.mlx_array_free(r);
        try ok(@as(c_int, 0), switch (i) {
            0 => m.mlx_reshape(&r, a, &[_]c_int{ -1, 3 }, 2, s),
            1 => m.mlx_broadcast_to(&r, a, &sh, 2, s),
            2 => m.mlx_view(&r, a, .float64, s),
            3 => m.mlx_expand_dims_axes(&r, a, &none, 0, s),
            4 => m.mlx_squeeze_axes(&r, a, &none, 0, s),
            5 => m.mlx_roll_axes(&r, a, &step, 1, &none, 0, s),
            6 => m.mlx_slice(&r, a, &zero, 2, &sh, 2, &step, 2, s),
            7 => m.mlx_flatten(&r, a, 1, 1, s),
            8 => m.mlx_concatenate_axis(&r, one, 5, s), // MLX does not look at the axis of a single array
            9 => m.mlx_tile(&r, a, &step, 2, s),
            else => m.mlx_repeat_axis(&r, a, 1, 0, s),
        });
        try ok(m.mlx_dtype.float64, m.mlx_array_dtype(r));
        try std.testing.expectEqualSlices(c_int, &sh, m.mlx_array_shape(r)[0..m.mlx_array_ndim(r)]);
        try std.testing.expectEqualSlices(f64, &vals, m.mlx_array_data_float64(r).?[0..6]);
    }
    // With something to do, a GPU stream still refuses float64.
    var r = m.mlx_array_new();
    defer _ = m.mlx_array_free(r);
    try std.testing.expect(m.mlx_reshape(&r, a, &[_]c_int{ 3, 2 }, 2, s) != 0);
}

test "gpu: #1484 einsum contracts through a scalar intermediate" {
    const m = qs.mlx;
    const ok = std.testing.expectEqual;
    const s = m.mlx_default_gpu_stream_new();
    const two = test_operands.mlxValues(&.{2}, &.{}, .float32);
    defer _ = m.mlx_array_free(two);
    const v = test_operands.mlxValues(&.{ 1, 2, 3 }, &.{3}, .float32);
    defer _ = m.mlx_array_free(v);
    const w = test_operands.mlxValues(&.{ 5, 7 }, &.{2}, .float32);
    defer _ = m.mlx_array_free(w);
    const cases = [_]struct { sub: [*:0]const u8, ops: [3]m.mlx_array, want: []const f32 }{
        .{ .sub = ",,->", .ops = .{ two, two, two }, .want = &.{8} },
        .{ .sub = "i,i,j->j", .ops = .{ v, v, w }, .want = &.{ 70, 98 } },
        .{ .sub = "i,,j->", .ops = .{ v, two, w }, .want = &.{144} },
    };
    for (cases) |tc| {
        const ops = m.mlx_vector_array_new_data(&tc.ops, tc.ops.len);
        defer _ = m.mlx_vector_array_free(ops);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try ok(@as(c_int, 0), m.mlx_einsum(&out, tc.sub, ops, s));
        try ok(@as(c_int, 0), m.mlx_array_eval(out));
        try ok(tc.want.len, m.mlx_array_size(out));
        try std.testing.expectEqualSlices(f32, tc.want, (m.mlx_array_data_float32(out) orelse return error.NoData)[0..tc.want.len]);
    }
}

test "gpu: #1468 gather_mm takes 1-D operands and drops the dimension it adds" {
    const m = qs.mlx;
    const ok = std.testing.expectEqual;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    // a = [1,2]; b = 2 matrices [[1,2,3],[4,5,6]] and [[7,8,9],[10,11,12]].
    const a = test_operands.mlxValues(&.{ 1, 2 }, &.{2}, .float32);
    defer _ = m.mlx_array_free(a);
    const b = test_operands.mlxValues(&.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }, &.{ 2, 2, 3 }, .float32);
    defer _ = m.mlx_array_free(b);
    const c = test_operands.mlxValues(&.{ 1, 2, 3, 4, 5, 6, 7, 8 }, &.{ 2, 2, 2 }, .float32);
    defer _ = m.mlx_array_free(c);
    var idx = test_operands.mlxValues(&.{ 1, 0, 1 }, &.{3}, .float32);
    defer _ = m.mlx_array_free(idx);
    try ok(@as(c_int, 0), m.mlx_astype(&idx, idx, .int32, s));
    var zeros = test_operands.mlxValues(&.{ 0, 0, 0 }, &.{3}, .float32);
    defer _ = m.mlx_array_free(zeros);
    try ok(@as(c_int, 0), m.mlx_astype(&zeros, zeros, .int32, s));
    const none: m.mlx_array = .{ .ctx = null };

    const cases = [_]struct { a: m.mlx_array, b: m.mlx_array, l: m.mlx_array, r: m.mlx_array, shape: []const c_int, want: []const f32 }{
        .{ .a = a, .b = b, .l = none, .r = idx, .shape = &.{ 3, 3 }, .want = &.{ 27, 30, 33, 9, 12, 15, 27, 30, 33 } },
        .{ .a = c, .b = a, .l = idx, .r = none, .shape = &.{ 3, 2 }, .want = &.{ 17, 23, 5, 11, 17, 23 } },
        .{ .a = a, .b = a, .l = zeros, .r = none, .shape = &.{3}, .want = &.{ 5, 5, 5 } },
    };
    for (cases) |tc| {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try ok(@as(c_int, 0), m.mlx_gather_mm(&out, tc.a, tc.b, tc.l, tc.r, false, s));
        try std.testing.expectEqualSlices(c_int, tc.shape, m.mlx_array_shape(out)[0..m.mlx_array_ndim(out)]);
        try ok(@as(c_int, 0), m.mlx_array_eval(out));
        try std.testing.expectEqualSlices(f32, tc.want, (m.mlx_array_data_float32(out) orelse return error.NoData)[0..tc.want.len]);
    }
}

test "gpu: #579 gather_mm and quantized_matmul compute in stock's result dtype, not bf16" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_410d });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .U = 1 }, .{ .one = &.{.U} });

    const R = 2;
    const E = 3;
    const K = 32;
    const N = 4;
    const eps: f64 = 1.0 / 1024.0;
    // Fill all K=32 elements across all 8 4-element chunks (covering both lanes lk=0..3 and
    // lk=4..7 plus all 4 K-passes) with exact f16/f32 dyadic pairs (1 + m*eps, -1). Every
    // 4-element pattern cancels +1/-1 to leave m*eps (exact in f16 and f32, vanishes to 0 in bf16).
    var x64: [R * K]f64 = undefined;
    for (0..R) |r| {
        for (0..K / 4) |c| {
            const a: f64 = @floatFromInt((r + c) % 3 + 1);
            const b: f64 = @floatFromInt((r + 2 * c + 1) % 3 + 1);
            x64[r * K + c * 4 + 0] = 1.0 + a * eps;
            x64[r * K + c * 4 + 1] = -1.0;
            x64[r * K + c * 4 + 2] = 1.0 + b * eps;
            x64[r * K + c * 4 + 3] = -1.0;
        }
    }
    const patterns = [4][4]u32{ .{ 1, 1, 0, 0 }, .{ 0, 0, 1, 1 }, .{ 1, 1, 1, 1 }, .{ 1, 0, 0, 1 } };
    var w64: [E * K * N]f64 = undefined; // [e][k][n]
    for (0..E) |e| for (0..K / 4) |c| for (0..4) |j| for (0..N) |n| {
        const k = c * 4 + j;
        w64[(e * K + k) * N + n] = @floatFromInt(patterns[(n + e + c) % 4][j]);
    };
    // -1 wraps to expert E - 1, as the bf16 kernel's qs_read_idx wraps it.
    const rhs_host = [_]i32{ -1, 0 };

    var x_f32: [R * K]f32 = undefined;
    var x_f16: [R * K]f16 = undefined;
    var x_bf16: [R * K]u16 = undefined;
    var x64_bf16: [R * K]f64 = undefined;
    for (x64, &x_f32, &x_f16, &x_bf16, &x64_bf16) |v, *a, *b, *c, *d| {
        a.* = @floatCast(v);
        b.* = @floatCast(v);
        c.* = qs.f32ToBf16(@floatCast(v));
        d.* = qs.bf16ToF32(c.*);
    }
    var b_f32: [E * K * N]f32 = undefined;
    var b_f16: [E * K * N]f16 = undefined;
    var b_bf16: [E * K * N]u16 = undefined;
    for (w64, &b_f32, &b_f16, &b_bf16) |v, *a, *b, *c| {
        a.* = @floatCast(v);
        b.* = @floatCast(v);
        c.* = qs.f32ToBf16(@floatCast(v));
    }
    // Expert 0 as 4-bit affine with scale 1 and bias -1: code w + 1 dequantizes to w exactly.
    var wq_host: [N * K / 8]u32 = @splat(0);
    for (0..N) |n| for (0..K) |k| {
        const code: u32 = @intFromFloat(w64[k * N + n] + 1);
        const i = n * K + k;
        wq_host[i / 8] |= code << @intCast((i % 8) * 4);
    };
    const sc_f32: [N]f32 = @splat(1);
    const bi_f32: [N]f32 = @splat(-1);
    const sc_bf16: [N]u16 = @splat(qs.f32ToBf16(1));
    const bi_bf16: [N]u16 = @splat(qs.f32ToBf16(-1));

    const xa_f32 = (try case.mlxInput("xa_f32", .float32, &.{ R, 1, K }, .{ .set = .{ .literal_f32 = &x_f32 } })).mlx_arr.?;
    const xa_f16 = (try case.mlxInput("xa_f16", .float16, &.{ R, 1, K }, .{ .set = .{ .literal_f16 = &x_f16 } })).mlx_arr.?;
    const xa_bf16 = (try case.mlxInput("xa_bf16", .bfloat16, &.{ R, 1, K }, .{ .set = .{ .literal_u16 = &x_bf16 } })).mlx_arr.?;
    const wq0 = (try case.mlxInput("wq0", .uint32, &.{ N, K / 8 }, .{ .set = .{ .literal_u32 = &wq_host } })).mlx_arr.?;
    const sc0_f32 = (try case.mlxInput("sc0_f32", .float32, &.{ N, 1 }, .{ .set = .{ .literal_f32 = &sc_f32 } })).mlx_arr.?;
    const bi0_f32 = (try case.mlxInput("bi0_f32", .float32, &.{ N, 1 }, .{ .set = .{ .literal_f32 = &bi_f32 } })).mlx_arr.?;
    const sc0_bf16 = (try case.mlxInput("sc0_bf16", .bfloat16, &.{ N, 1 }, .{ .set = .{ .literal_u16 = &sc_bf16 } })).mlx_arr.?;
    const bi0_bf16 = (try case.mlxInput("bi0_bf16", .bfloat16, &.{ N, 1 }, .{ .set = .{ .literal_u16 = &bi_bf16 } })).mlx_arr.?;
    const ba_f32 = (try case.mlxInput("ba_f32", .float32, &.{ E, K, N }, .{ .set = .{ .literal_f32 = &b_f32 } })).mlx_arr.?;
    const ba_f16 = (try case.mlxInput("ba_f16", .float16, &.{ E, K, N }, .{ .set = .{ .literal_f16 = &b_f16 } })).mlx_arr.?;
    const ba_bf16 = (try case.mlxInput("ba_bf16", .bfloat16, &.{ E, K, N }, .{ .set = .{ .literal_u16 = &b_bf16 } })).mlx_arr.?;
    const rhs = (try case.mlxInput("rhs", .int32, &.{R}, .{ .set = .{ .literal_i32 = &rhs_host } })).mlx_arr.?;
    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);

    const Op = enum { gather_mm, quantized_matmul };
    const Case = struct { name: []const u8, op: Op, x: m.mlx_array, x_vals: []const f64, w: m.mlx_array, scales: [2]m.mlx_array, want_dt: m.mlx_dtype };
    const cases = [_]Case{
        .{ .name = "gather_mm f32 x f32", .op = .gather_mm, .x = xa_f32, .x_vals = &x64, .w = ba_f32, .scales = .{ none, none }, .want_dt = .float32 },
        .{ .name = "gather_mm f16 x f16", .op = .gather_mm, .x = xa_f16, .x_vals = &x64, .w = ba_f16, .scales = .{ none, none }, .want_dt = .float16 },
        .{ .name = "gather_mm f32 x bf16", .op = .gather_mm, .x = xa_f32, .x_vals = &x64, .w = ba_bf16, .scales = .{ none, none }, .want_dt = .float32 },
        .{ .name = "quantized_matmul f32, f32 scales", .op = .quantized_matmul, .x = xa_f32, .x_vals = &x64, .w = wq0, .scales = .{ sc0_f32, bi0_f32 }, .want_dt = .float32 },
        .{ .name = "quantized_matmul f16, bf16 scales", .op = .quantized_matmul, .x = xa_f16, .x_vals = &x64, .w = wq0, .scales = .{ sc0_bf16, bi0_bf16 }, .want_dt = .float32 },
        .{ .name = "quantized_matmul bf16, f32 scales", .op = .quantized_matmul, .x = xa_bf16, .x_vals = &x64_bf16, .w = wq0, .scales = .{ sc0_f32, bi0_f32 }, .want_dt = .float32 },
    };

    var failed: usize = 0;
    cases: for (cases) |c| {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        const gs = m.mlx_optional_int.some(K);
        const bits = m.mlx_optional_int.some(4);
        const rc = switch (c.op) {
            .gather_mm => m.mlx_gather_mm(&out, c.x, c.w, none, rhs, false, s),
            .quantized_matmul => m.mlx_quantized_matmul(&out, c.x, c.w, c.scales[0], c.scales[1], true, gs, bits, "affine", s),
        };
        if (rc != 0) {
            std.debug.print("[quicksilver] '{s}': rc={d}\n", .{ c.name, rc });
            failed += 1;
            continue;
        }
        if (m.mlx_array_dtype(out) != c.want_dt) {
            std.debug.print("[quicksilver] '{s}': dtype {t}, want {t}\n", .{ c.name, m.mlx_array_dtype(out), c.want_dt });
            failed += 1;
            continue;
        }
        for (0..R) |r| for (0..N) |n| {
            const e: usize = if (c.op == .quantized_matmul) 0 else @intCast(@mod(rhs_host[r], E));
            var want: f64 = 0;
            for (0..K) |k| want += c.x_vals[r * K + k] * w64[(e * K + k) * N + n];
            const got: f64 = switch (c.want_dt) {
                .float16 => m.mlx_array_data_float16(out).?[r * N + n],
                else => m.mlx_array_data_float32(out).?[r * N + n],
            };
            if (got != want) {
                std.debug.print("[quicksilver] '{s}': row {d} col {d} got {d}, want {d}\n", .{ c.name, r, n, got, want });
                failed += 1;
                continue :cases;
            }
        };
    }

    // gather_mm on the non-bf16 path with a.dtype != out dtype, a permuting lhs and a 2-D rhs.
    // Each a row is a permutation of 1..4 and each b entry is 1 + c*eps with c < 4, so every
    // output is 10 + t*eps with t < 32: exact in f32, and rounds to 10 in bf16.
    {
        const B = 4;
        var a2_host: [B * K]u16 = @splat(qs.f32ToBf16(0));
        var a2_64: [B * K]f64 = @splat(0);
        for (0..B) |i| for (0..4) |k| {
            a2_64[i * K + k] = @floatFromInt((i + k) % 4 + 1);
            a2_host[i * K + k] = qs.f32ToBf16(@floatCast(a2_64[i * K + k]));
        };
        var b2_host: [E * K * N]f32 = @splat(0);
        for (0..E) |e| for (0..4) |k| for (0..N) |n| {
            b2_host[(e * K + k) * N + n] = @floatCast(1 + @as(f64, @floatFromInt((e * 7 + k * 3 + n) % 4)) * eps);
        };
        const lhs2_host = [_]i32{ 2, 0, 3, 1 };
        const rhs2_host = [_]i32{ 1, 2, 0, 1, 2, 2, -1, 0 };
        const a2 = (try case.mlxInput("a2", .bfloat16, &.{ B, 1, K }, .{ .set = .{ .literal_u16 = &a2_host } })).mlx_arr.?;
        const b2 = (try case.mlxInput("b2", .float32, &.{ E, K, N }, .{ .set = .{ .literal_f32 = &b2_host } })).mlx_arr.?;
        const lhs2 = (try case.mlxInput("lhs2", .int32, &.{ B, 1 }, .{ .set = .{ .literal_i32 = &lhs2_host } })).mlx_arr.?;
        const rhs2 = (try case.mlxInput("rhs2", .int32, &.{ B, 2 }, .{ .set = .{ .literal_i32 = &rhs2_host } })).mlx_arr.?;
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        const name = "gather_mm bf16 x f32, lhs [4,1] permuted, rhs [4,2]";
        const want_shape = [_]c_int{ B, 2, 1, N };
        const rc = m.mlx_gather_mm(&out, a2, b2, lhs2, rhs2, false, s);
        if (rc != 0) {
            std.debug.print("[quicksilver] '{s}': rc={d}\n", .{ name, rc });
            failed += 1;
        } else if (m.mlx_array_dtype(out) != .float32) {
            std.debug.print("[quicksilver] '{s}': dtype {t}, want float32\n", .{ name, m.mlx_array_dtype(out) });
            failed += 1;
        } else if (!std.mem.eql(c_int, &want_shape, m.mlx_array_shape(out)[0..m.mlx_array_ndim(out)])) {
            std.debug.print("[quicksilver] '{s}': shape {any}, want {any}\n", .{ name, m.mlx_array_shape(out)[0..m.mlx_array_ndim(out)], want_shape });
            failed += 1;
        } else {
            const got = m.mlx_array_data_float32(out).?;
            check: for (0..B) |i| for (0..2) |j| for (0..N) |n| {
                const row: usize = @intCast(lhs2_host[i]);
                const e: usize = @intCast(@mod(rhs2_host[i * 2 + j], E));
                var want: f64 = 0;
                for (0..K) |k| want += a2_64[row * K + k] * b2_host[(e * K + k) * N + n];
                if (got[(i * 2 + j) * N + n] != want) {
                    std.debug.print("[quicksilver] '{s}': [{d},{d},0,{d}] got {d}, want {d}\n", .{ name, i, j, n, got[(i * 2 + j) * N + n], want });
                    failed += 1;
                    break :check;
                }
            };
        }
    }
    try std.testing.expectEqual(@as(usize, 0), failed);
    try case.finish();
}

// ============================================================================
// #1369 Stock MLX v0.33.0 Indexing GPU Tests (`take_axis`, `take_along_axis`,
// `put_along_axis`, `scatter_add_axis`, `scatter*`, `masked_scatter`,
// precompiled hot-set zero-JIT + counted JIT-tail verification)
// ============================================================================

fn elemSlice4aExpectShape(arr: qs.mlx.mlx_array, expected: []const c_int) !void {
    const m = qs.mlx;
    try std.testing.expectEqual(expected.len, m.mlx_array_ndim(arr));
    for (expected, 0..) |dim, d| {
        try std.testing.expectEqual(dim, m.mlx_array_dim(arr, @intCast(d)));
    }
}

fn elemSlice4aEvalAndRead(comptime T: type, arr: qs.mlx.mlx_array, n: usize) ![]const T {
    const m = qs.mlx;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(arr));
    try std.testing.expectEqual(n, m.mlx_array_size(arr));
    const ptr: ?[*]const T = switch (T) {
        u8 => m.mlx_array_data_uint8(arr),
        u16 => m.mlx_array_data_uint16(arr),
        u32 => m.mlx_array_data_uint32(arr),
        u64 => m.mlx_array_data_uint64(arr),
        i32 => m.mlx_array_data_int32(arr),
        f32 => m.mlx_array_data_float32(arr),
        else => @compileError("unsupported elemSlice4aEvalAndRead type"),
    };
    try std.testing.expect(ptr != null);
    return ptr.?[0..n];
}

fn elemSlice4aRefIdxI32(raw: i32, axis_len: usize) usize {
    const al: i32 = @intCast(axis_len);
    const v: i32 = if (raw < 0) raw + al else raw;
    return @intCast(v);
}

test "gpu: #1369 stock take_axis (u8, u16, u32, u64) i32 neg-wrap + u32 exact with zero JIT" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4a01 });
    defer case.deinit();

    m.stock_indexing.resetJitDispatchCount();
    const O: usize = 2;
    const A: usize = 5;
    const I: usize = 3;
    const ids_i32 = [_]i32{ 4, -1, 0, -5, 2, -3 };
    const ids_u32 = [_]u32{ 3, 1, 0, 4, 2, 1 };
    const id_i32_arr = (try case.mlxInput("ids_i32", .int32, &.{ 2, 3 }, .{ .set = .{ .literal_i32 = &ids_i32 } })).mlx_arr.?;
    const id_u32_arr = (try case.mlxInput("ids_u32", .uint32, &.{ 2, 3 }, .{ .set = .{ .literal_u32 = &ids_u32 } })).mlx_arr.?;

    const Helper = struct {
        fn run(comptime T: type, dt: qs.DType, c: *test_operands.Case, seed: u64, id_i: m.mlx_array, id_u: m.mlx_array, stream: m.mlx_stream) !void {
            var tbl_h: [O * A * I]T = undefined;
            for (&tbl_h, 0..) |*v, idx| {
                const raw = seed +% @as(u64, @intCast(idx * 17 + 3));
                v.* = if (T == u64) (raw << 32) | (raw ^ 0xA55A_1234) else @truncate(raw);
            }
            const set: test_operands.ValueSet = switch (T) {
                u8 => .{ .literal_u8 = &tbl_h },
                u16 => .{ .literal_u16 = &tbl_h },
                u32 => .{ .literal_u32 = &tbl_h },
                u64 => .{ .literal_u64 = &tbl_h },
                else => unreachable,
            };
            const tbl = (try c.mlxInput("tbl", dt, &.{ O, A, I }, .{ .set = set })).mlx_arr.?;

            {
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_axis(&out, tbl, id_i, 1, stream));
                try elemSlice4aExpectShape(out, &.{ O, 2, 3, I });
                var out_c = m.mlx_array_new();
                defer _ = m.mlx_array_free(out_c);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&out_c, out, false, stream));
                const got = try elemSlice4aEvalAndRead(T, out_c, O * 6 * I);
                for (0..O) |o| for (0..6) |p| for (0..I) |inn| {
                    const ax = elemSlice4aRefIdxI32(ids_i32[p], A);
                    try std.testing.expectEqual(tbl_h[(o * A + ax) * I + inn], got[(o * 6 + p) * I + inn]);
                };
            }
            {
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_axis(&out, tbl, id_u, 1, stream));
                try elemSlice4aExpectShape(out, &.{ O, 2, 3, I });
                var out_c = m.mlx_array_new();
                defer _ = m.mlx_array_free(out_c);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&out_c, out, false, stream));
                const got = try elemSlice4aEvalAndRead(T, out_c, O * 6 * I);
                for (0..O) |o| for (0..6) |p| for (0..I) |inn| {
                    const ax: usize = ids_u32[p];
                    try std.testing.expectEqual(tbl_h[(o * A + ax) * I + inn], got[(o * 6 + p) * I + inn]);
                };
            }
        }
    };

    try Helper.run(u8, .uint8, &case, 0x10, id_i32_arr, id_u32_arr, s);
    try Helper.run(u16, .uint16, &case, 0x2200, id_i32_arr, id_u32_arr, s);
    try Helper.run(u32, .uint32, &case, 0x3000_1000, id_i32_arr, id_u32_arr, s);
    try Helper.run(u64, .uint64, &case, 0x7000_0001, id_i32_arr, id_u32_arr, s);
    try std.testing.expectEqual(@as(u64, 0), m.stock_indexing.jitDispatchCount());
    try case.finish();
}

test "gpu: #1369 stock take_along_axis (u8, u16, u32, u64) i32 neg-wrap + u32 exact with zero JIT" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4a02 });
    defer case.deinit();

    m.stock_indexing.resetJitDispatchCount();
    const O: usize = 2;
    const A: usize = 5;
    const K: usize = 4;
    const I: usize = 3;

    const idx_i32 = [_]i32{
        0,  -1, 4,
        3,  -5, 1,
        -2, 2,  -4,
        1,  0,  -3,
        4,  1,  -1,
        -4, 3,  2,
        2,  -2, 0,
        -5, 3,  1,
    };
    const idx_u32 = [_]u32{
        4, 0, 2,
        1, 4, 3,
        0, 2, 1,
        3, 4, 1,
        2, 3, 0,
        0, 1, 4,
        3, 0, 2,
        1, 4, 3,
    };
    const idx_i_arr = (try case.mlxInput("idx_i32", .int32, &.{ O, K, I }, .{ .set = .{ .literal_i32 = &idx_i32 } })).mlx_arr.?;
    const idx_u_arr = (try case.mlxInput("idx_u32", .uint32, &.{ O, K, I }, .{ .set = .{ .literal_u32 = &idx_u32 } })).mlx_arr.?;

    const Helper = struct {
        fn run(comptime T: type, dt: qs.DType, c: *test_operands.Case, seed: u64, ii: m.mlx_array, iu: m.mlx_array, stream: m.mlx_stream) !void {
            var src_h: [O * A * I]T = undefined;
            for (&src_h, 0..) |*v, idx| {
                const raw = seed +% @as(u64, @intCast(idx * 23 + 5));
                v.* = if (T == u64) (raw << 32) | (raw ^ 0x55AA_6789) else @truncate(raw);
            }
            const set: test_operands.ValueSet = switch (T) {
                u8 => .{ .literal_u8 = &src_h },
                u16 => .{ .literal_u16 = &src_h },
                u32 => .{ .literal_u32 = &src_h },
                u64 => .{ .literal_u64 = &src_h },
                else => unreachable,
            };
            const src = (try c.mlxInput("src", dt, &.{ O, A, I }, .{ .set = set })).mlx_arr.?;

            {
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_along_axis(&out, src, ii, 1, stream));
                try elemSlice4aExpectShape(out, &.{ O, K, I });
                const got = try elemSlice4aEvalAndRead(T, out, O * K * I);
                for (0..O) |o| for (0..K) |k| for (0..I) |inn| {
                    const pos = (o * K + k) * I + inn;
                    const ax = elemSlice4aRefIdxI32(idx_i32[pos], A);
                    try std.testing.expectEqual(src_h[(o * A + ax) * I + inn], got[pos]);
                };
            }
            {
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_along_axis(&out, src, iu, 1, stream));
                try elemSlice4aExpectShape(out, &.{ O, K, I });
                const got = try elemSlice4aEvalAndRead(T, out, O * K * I);
                for (0..O) |o| for (0..K) |k| for (0..I) |inn| {
                    const pos = (o * K + k) * I + inn;
                    const ax: usize = idx_u32[pos];
                    try std.testing.expectEqual(src_h[(o * A + ax) * I + inn], got[pos]);
                };
            }
        }
    };

    try Helper.run(u8, .uint8, &case, 0x15, idx_i_arr, idx_u_arr, s);
    try Helper.run(u16, .uint16, &case, 0x3100, idx_i_arr, idx_u_arr, s);
    try Helper.run(u32, .uint32, &case, 0x4000_2000, idx_i_arr, idx_u_arr, s);
    try Helper.run(u64, .uint64, &case, 0x9000_0003, idx_i_arr, idx_u_arr, s);
    try std.testing.expectEqual(@as(u64, 0), m.stock_indexing.jitDispatchCount());
    try case.finish();
}

test "gpu: #1369 stock put_along_axis (u8, u16, u32) unique-per-lane + scalar + neg-wrap exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4a03 });
    defer case.deinit();

    m.stock_indexing.resetJitDispatchCount();
    const O: usize = 2;
    const A: usize = 5;
    const K: usize = 4;
    const I: usize = 3;

    // Distinct destination indices per lane (o, i), covering positive and negative wrap.
    const idx_i32 = [_]i32{
        2,  1,  4,
        -1, 3,  0,
        0,  -5, -2,
        -4, 2,  1,
        0,  -2, 1,
        4,  2,  -1,
        -3, 1,  2,
        1,  0,  3,
    };
    const idx_u32 = [_]u32{
        2, 3, 1,
        0, 4, 4,
        3, 1, 2,
        4, 0, 0,
        1, 2, 3,
        0, 0, 1,
        4, 3, 0,
        2, 4, 2,
    };
    const idx_i_arr = (try case.mlxInput("idx_i32", .int32, &.{ O, K, I }, .{ .set = .{ .literal_i32 = &idx_i32 } })).mlx_arr.?;
    const idx_u_arr = (try case.mlxInput("idx_u32", .uint32, &.{ O, K, I }, .{ .set = .{ .literal_u32 = &idx_u32 } })).mlx_arr.?;

    const Helper = struct {
        fn run(comptime T: type, dt: qs.DType, c: *test_operands.Case, base_seed: u64, val_seed: u64, sc_val: T, ii: m.mlx_array, iu: m.mlx_array, stream: m.mlx_stream) !void {
            var dst_h: [O * A * I]T = undefined;
            for (&dst_h, 0..) |*v, idx| v.* = @truncate(base_seed +% @as(u64, @intCast(idx * 7 + 1)));
            var vals_h: [O * K * I]T = undefined;
            for (&vals_h, 0..) |*v, idx| v.* = @truncate(val_seed +% @as(u64, @intCast(idx * 13 + 3)));

            const dst_set: test_operands.ValueSet = switch (T) {
                u8 => .{ .literal_u8 = &dst_h },
                u16 => .{ .literal_u16 = &dst_h },
                u32 => .{ .literal_u32 = &dst_h },
                else => unreachable,
            };
            const vals_set: test_operands.ValueSet = switch (T) {
                u8 => .{ .literal_u8 = &vals_h },
                u16 => .{ .literal_u16 = &vals_h },
                u32 => .{ .literal_u32 = &vals_h },
                else => unreachable,
            };
            const sc_arr = [_]T{sc_val};
            const sc_set: test_operands.ValueSet = switch (T) {
                u8 => .{ .literal_u8 = &sc_arr },
                u16 => .{ .literal_u16 = &sc_arr },
                u32 => .{ .literal_u32 = &sc_arr },
                else => unreachable,
            };

            const dst = (try c.mlxInput("dst", dt, &.{ O, A, I }, .{ .set = dst_set })).mlx_arr.?;
            const vals = (try c.mlxInput("vals", dt, &.{ O, K, I }, .{ .set = vals_set })).mlx_arr.?;
            const scalar = (try c.mlxScalar("scalar", dt, sc_set)).mlx_arr.?;

            {
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_put_along_axis(&out, dst, ii, vals, 1, stream));
                try elemSlice4aExpectShape(out, &.{ O, A, I });
                var ref = dst_h;
                for (0..O) |o| for (0..I) |inn| for (0..K) |k| {
                    const i_off = (o * K + k) * I + inn;
                    const ax = elemSlice4aRefIdxI32(idx_i32[i_off], A);
                    ref[(o * A + ax) * I + inn] = vals_h[i_off];
                };
                try std.testing.expectEqualSlices(T, &ref, try elemSlice4aEvalAndRead(T, out, O * A * I));
            }
            {
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_put_along_axis(&out, dst, iu, scalar, 1, stream));
                try elemSlice4aExpectShape(out, &.{ O, A, I });
                var ref = dst_h;
                for (0..O) |o| for (0..I) |inn| for (0..K) |k| {
                    const i_off = (o * K + k) * I + inn;
                    const ax: usize = idx_u32[i_off];
                    ref[(o * A + ax) * I + inn] = sc_val;
                };
                try std.testing.expectEqualSlices(T, &ref, try elemSlice4aEvalAndRead(T, out, O * A * I));
            }
        }
    };

    try Helper.run(u8, .uint8, &case, 0x10, 0x80, 0xFE, idx_i_arr, idx_u_arr, s);
    try Helper.run(u16, .uint16, &case, 0x1000, 0x8000, 0xBEEF, idx_i_arr, idx_u_arr, s);
    try Helper.run(u32, .uint32, &case, 0x1000_0000, 0x8000_0000, 0xCAFE_BABE, idx_i_arr, idx_u_arr, s);
    try std.testing.expectEqual(@as(u64, 0), m.stock_indexing.jitDispatchCount());
    try case.finish();
}

test "gpu: #1369 stock scatter_add_axis (f32, bf16, i32) + scatter* + masked_scatter + JIT tail counter" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4a05 });
    defer case.deinit();

    m.stock_indexing.resetJitDispatchCount();
    const O: usize = 2;
    const A: usize = 5;
    const K: usize = 4;
    const I: usize = 3;

    // Colliding indices in f32/i32 (exact dyadic floats / integers so atomic order is invariant).
    const idx_i32 = [_]i32{
        2, 1,  -1,
        2, 1,  4,
        2, 3,  -1,
        0, 0,  2,
        1, 2,  0,
        1, -5, 0,
        3, 2,  -4,
        1, 4,  0,
    };
    const idx_u32 = [_]u32{
        2, 0, 3,
        2, 1, 3,
        4, 1, 0,
        0, 4, 2,
        3, 2, 1,
        3, 2, 0,
        0, 4, 1,
        3, 0, 4,
    };
    const idx_i_arr = (try case.mlxInput("idx_i32", .int32, &.{ O, K, I }, .{ .set = .{ .literal_i32 = &idx_i32 } })).mlx_arr.?;
    const idx_u_arr = (try case.mlxInput("idx_u32", .uint32, &.{ O, K, I }, .{ .set = .{ .literal_u32 = &idx_u32 } })).mlx_arr.?;

    // 1. scatter_add_axis f32 (exact quarter-integer values so atomic order is invariant)
    {
        var dst_h: [O * A * I]f32 = undefined;
        for (&dst_h, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(idx)) - 12)) * 0.5;
        var vals_h: [O * K * I]f32 = undefined;
        for (&vals_h, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((idx * 7 + 3) % 19)) - 9)) * 0.25;
        const sc: f32 = 1.75;

        const dst = (try case.mlxInput("dst_f32", .float32, &.{ O, A, I }, .{ .set = .{ .literal_f32 = &dst_h } })).mlx_arr.?;
        const vals = (try case.mlxInput("vals_f32", .float32, &.{ O, K, I }, .{ .set = .{ .literal_f32 = &vals_h } })).mlx_arr.?;
        const scalar = (try case.mlxScalar("sc_f32", .float32, .{ .literal_f32 = &.{sc} })).mlx_arr.?;

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_scatter_add_axis(&out, dst, idx_i_arr, vals, 1, s));
        var ref = dst_h;
        for (0..O) |o| for (0..I) |inn| for (0..K) |k| {
            const i_off = (o * K + k) * I + inn;
            const ax = elemSlice4aRefIdxI32(idx_i32[i_off], A);
            ref[(o * A + ax) * I + inn] += vals_h[i_off];
        };
        try std.testing.expectEqualSlices(f32, &ref, try elemSlice4aEvalAndRead(f32, out, O * A * I));

        var out_sc = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_sc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_scatter_add_axis(&out_sc, dst, idx_u_arr, scalar, 1, s));
        var ref_sc = dst_h;
        for (0..O) |o| for (0..I) |inn| for (0..K) |k| {
            const i_off = (o * K + k) * I + inn;
            ref_sc[(o * A + idx_u32[i_off]) * I + inn] += sc;
        };
        try std.testing.expectEqualSlices(f32, &ref_sc, try elemSlice4aEvalAndRead(f32, out_sc, O * A * I));
    }

    // 2. scatter_add_axis i32 (exact colliding integer sums)
    {
        var dst_h: [O * A * I]i32 = undefined;
        for (&dst_h, 0..) |*v, idx| v.* = -500 + @as(i32, @intCast(idx * 37));
        var vals_h: [O * K * I]i32 = undefined;
        for (&vals_h, 0..) |*v, idx| v.* = -90 + @as(i32, @intCast((idx * 29 + 5) % 181));
        const sc: i32 = -13;

        const dst = (try case.mlxInput("dst_i32", .int32, &.{ O, A, I }, .{ .set = .{ .literal_i32 = &dst_h } })).mlx_arr.?;
        const vals = (try case.mlxInput("vals_i32", .int32, &.{ O, K, I }, .{ .set = .{ .literal_i32 = &vals_h } })).mlx_arr.?;
        const scalar = (try case.mlxScalar("sc_i32", .int32, .{ .literal_i32 = &.{sc} })).mlx_arr.?;

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_scatter_add_axis(&out, dst, idx_i_arr, vals, 1, s));
        var ref = dst_h;
        for (0..O) |o| for (0..I) |inn| for (0..K) |k| {
            const i_off = (o * K + k) * I + inn;
            const ax = elemSlice4aRefIdxI32(idx_i32[i_off], A);
            ref[(o * A + ax) * I + inn] +%= vals_h[i_off];
        };
        try std.testing.expectEqualSlices(i32, &ref, try elemSlice4aEvalAndRead(i32, out, O * A * I));

        var out_sc = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_sc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_scatter_add_axis(&out_sc, dst, idx_u_arr, scalar, 1, s));
        var ref_sc = dst_h;
        for (0..O) |o| for (0..I) |inn| for (0..K) |k| {
            const i_off = (o * K + k) * I + inn;
            ref_sc[(o * A + idx_u32[i_off]) * I + inn] +%= sc;
        };
        try std.testing.expectEqualSlices(i32, &ref_sc, try elemSlice4aEvalAndRead(i32, out_sc, O * A * I));
    }

    // 3. masked_scatter + precompiled zero-JIT check
    {
        const dst_h = [_]f32{ 1, 2, 3, 4, 5, 6 };
        const mask_h = [_]u8{ 0, 1, 0, 1, 1, 0 };
        const src_h = [_]f32{ 10, 20, 30, 40 };
        const dst = (try case.mlxInput("ms_dst", .float32, &.{ 2, 3 }, .{ .set = .{ .literal_f32 = &dst_h } })).mlx_arr.?;
        const msk = (try case.mlxInput("ms_mask", .bool_, &.{ 2, 3 }, .{ .set = .{ .literal_u8 = &mask_h } })).mlx_arr.?;
        const src = (try case.mlxInput("ms_src", .float32, &.{4}, .{ .set = .{ .literal_f32 = &src_h } })).mlx_arr.?;
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_masked_scatter(&out, dst, msk, src, s));
        const expected = [_]f32{ 1, 10, 3, 20, 30, 6 };
        try std.testing.expectEqualSlices(f32, &expected, try elemSlice4aEvalAndRead(f32, out, 6));
    }
    try std.testing.expectEqual(@as(u64, 0), m.stock_indexing.jitDispatchCount());

    // 4. Counted JIT tail: 4-index gather (nidx = 4 > precompiled max 3) compiles verbatim template and increments counter
    {
        var a_h: [16]f32 = undefined;
        for (&a_h, 0..) |*v, i| v.* = @floatFromInt(i + 1);
        const a4 = (try case.mlxInput("g4_a", .float32, &.{ 2, 2, 2, 2 }, .{ .set = .{ .literal_f32 = &a_h } })).mlx_arr.?;
        const idx0 = (try case.mlxInput("g4_i0", .int32, &.{2}, .{ .set = .{ .literal_i32 = &.{ 0, 1 } } })).mlx_arr.?;
        const idx1 = (try case.mlxInput("g4_i1", .int32, &.{2}, .{ .set = .{ .literal_i32 = &.{ 1, 0 } } })).mlx_arr.?;
        const idx2 = (try case.mlxInput("g4_i2", .int32, &.{2}, .{ .set = .{ .literal_i32 = &.{ 1, 1 } } })).mlx_arr.?;
        const idx3 = (try case.mlxInput("g4_i3", .int32, &.{2}, .{ .set = .{ .literal_i32 = &.{ 0, 1 } } })).mlx_arr.?;
        const iv = m.mlx_vector_array_new_data(&[_]m.mlx_array{ idx0, idx1, idx2, idx3 }, 4);
        defer _ = m.mlx_vector_array_free(iv);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        const axes4 = [_]c_int{ 0, 1, 2, 3 };
        const sl4 = [_]c_int{ 1, 1, 1, 1 };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_gather(&out, a4, iv, &axes4, 4, &sl4, 4, s));
        const expected = [_]f32{ 7.0, 12.0 };
        try std.testing.expectEqualSlices(f32, &expected, try elemSlice4aEvalAndRead(f32, out, 2));
        try std.testing.expectEqual(@as(u64, 1), m.stock_indexing.jitDispatchCount());
    }
    try case.finish();
}

// ============================================================================
// #667 quickgroup-elem Slice 4b: 9 kernels in qs_elem_index_sort_quant.qk.hpp
// (qs_bitonic_{init,local_block,step_global,extract}, qs_quantize_affine_f32,
//  qs_dequantize_affine_{bf16,f16}) and the random ops
// ============================================================================

fn elemSlice4bEvalAndReadF16(arr: qs.mlx.mlx_array, n: usize) ![]const f16 {
    const m = qs.mlx;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(arr));
    try std.testing.expectEqual(n, m.mlx_array_size(arr));
    const ptr = m.mlx_array_data_float16(arr);
    try std.testing.expect(ptr != null);
    return ptr.?[0..n];
}

fn elemSlice4bEvalAndReadBf16(arr: qs.mlx.mlx_array, n: usize) ![]const u16 {
    const m = qs.mlx;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(arr));
    try std.testing.expectEqual(n, m.mlx_array_size(arr));
    const ptr = m.mlx_array_data_bfloat16(arr);
    try std.testing.expect(ptr != null);
    return ptr.?[0..n];
}

fn elemSlice4bThreefryWord(k0: u32, k1: u32, index: u32, count: u32) u32 {
    const rots = [_]u5{ 13, 15, 26, 6, 17, 29, 16, 24 };
    const split = count / 2 + count % 2;
    const i = index % split;
    var x: u32 = i +% k0;
    var y: u32 = (if (i < count / 2) i +% split else 0) +% k1;
    const ks = [_]u32{ k0, k1, k0 ^ k1 ^ 0x1bd11bda };
    for (0..20) |round| {
        x +%= y;
        y = std.math.rotl(u32, y, rots[round % 8]) ^ x;
        if (round % 4 == 3) {
            const inject: u32 = @intCast(round / 4 + 1);
            x +%= ks[inject % 3];
            y +%= ks[(inject + 1) % 3] +% inject;
        }
    }
    return if (index < split) x else y;
}

fn elemSlice4bThreefryUnit(k0: u32, k1: u32, index: u32, count: u32) f32 {
    const w: f32 = @floatFromInt(elemSlice4bThreefryWord(k0, k1, index, count));
    return @min(w * @as(f32, 0x1p-32), @as(f32, 0x1.fffffep-1));
}

test "gpu: #667 qs_elem_slice4b bitonic large argsort (init, local_block, step_global, extract) f32/bf16/f16/i32/u32 exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4b01 });
    defer case.deinit();

    // n = 1100 > 1024 (non-power-of-2 -> p2 = 2048): exercises qs_bitonic_init (with 948 pad slots),
    // qs_bitonic_local_block (both k==0 initial 512-sort and k!=0 j=256..1 finish),
    // qs_bitonic_step_global (k=1024 j=512; k=2048 j=1024,512), and qs_bitonic_extract (2048 -> 1100).
    const ROWS: usize = 2;
    const N: usize = 1100;

    // Stock MLX 0.33.0 float total order: NaN sorts last, -0.0 == +0.0 (IEEE '<'), ties break by ascending index.
    const FloatEntry = struct {
        val: f32,
        idx: u32,
        fn lessThan(_: void, a: @This(), b: @This()) bool {
            const a_nan = std.math.isNan(a.val);
            const b_nan = std.math.isNan(b.val);
            if (a_nan != b_nan) return !a_nan;
            if (a_nan and b_nan) return a.idx < b.idx;
            if (a.val != b.val) return a.val < b.val;
            return a.idx < b.idx;
        }
    };
    const IntEntry = struct {
        key: u32,
        idx: u32,
        fn lessThan(_: void, a: @This(), b: @This()) bool {
            return if (a.key != b.key) a.key < b.key else a.idx < b.idx;
        }
    };

    const Check = struct {
        fn verifyFloat(src: m.mlx_array, vals: [ROWS][N]f32, stream: m.mlx_stream) !void {
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_argsort_axis(&out, src, 1, stream));
            try elemSlice4aExpectShape(out, &.{ ROWS, N });
            const got = try elemSlice4aEvalAndRead(u32, out, ROWS * N);
            var entries: [N]FloatEntry = undefined;
            var want: [N]u32 = undefined;
            for (0..ROWS) |r| {
                for (0..N) |i| entries[i] = .{ .val = vals[r][i], .idx = @intCast(i) };
                std.mem.sort(FloatEntry, &entries, {}, FloatEntry.lessThan);
                for (0..N) |i| want[i] = entries[i].idx;
                try std.testing.expectEqualSlices(u32, &want, got[r * N ..][0..N]);
            }
        }
        fn verifyInt(src: m.mlx_array, keys: [ROWS][N]u32, stream: m.mlx_stream) !void {
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_argsort_axis(&out, src, 1, stream));
            try elemSlice4aExpectShape(out, &.{ ROWS, N });
            const got = try elemSlice4aEvalAndRead(u32, out, ROWS * N);
            var entries: [N]IntEntry = undefined;
            var want: [N]u32 = undefined;
            for (0..ROWS) |r| {
                for (0..N) |i| entries[i] = .{ .key = keys[r][i], .idx = @intCast(i) };
                std.mem.sort(IntEntry, &entries, {}, IntEntry.lessThan);
                for (0..N) |i| want[i] = entries[i].idx;
                try std.testing.expectEqualSlices(u32, &want, got[r * N ..][0..N]);
            }
        }
    };

    // 1. float32 (cross-block ties, +0.0 ties, +/-inf, two NaNs for stable ascending index tie-break)
    {
        var data: [ROWS * N]f32 = undefined;
        var vals: [ROWS][N]f32 = undefined;
        for (0..ROWS) |r| {
            for (0..N) |i| {
                const raw: i32 = @as(i32, @intCast(((i * 73 + r * 311 + 17) % 97))) - 48;
                data[r * N + i] = @as(f32, @floatFromInt(raw)) * 0.25;
            }
            data[r * N + 3] = std.math.nan(f32);
            data[r * N + 700] = std.math.nan(f32);
            data[r * N + 1099] = -std.math.inf(f32);
            data[r * N + 1] = std.math.inf(f32);
            data[r * N + 600] = -std.math.inf(f32);
            data[r * N + 511] = 0.0;
            data[r * N + 512] = 0.0;
            data[r * N + 1024] = 0.0;
            for (0..N) |i| vals[r][i] = data[r * N + i];
        }
        const src = (try case.mlxInput("bitonic_f32", .float32, &.{ ROWS, N }, .{ .set = .{ .literal_f32 = &data } })).mlx_arr.?;
        try Check.verifyFloat(src, vals, s);
    }

    // 1b. Promoted from known-red (#922 K02/K03, #1190 PR B) on large bitonic path (N=1100):
    // Stock MLX 0.33.0 treats +0.0 == -0.0 so index 27 (+0.0) precedes index 511 (-0.0).
    {
        var data: [N]f32 = @splat(1.0);
        data[27] = 0.0;
        data[511] = @bitCast(@as(u32, 0x8000_0000)); // -0.0
        const src = (try case.mlxInput("bitonic_f32_neg0", .float32, &.{N}, .{ .set = .{ .literal_f32 = &data } })).mlx_arr.?;
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argsort_axis(&out, src, 0, s));
        const got = try elemSlice4aEvalAndRead(u32, out, N);
        try std.testing.expectEqualSlices(u32, &.{ 27, 511 }, got[0..2]);
    }

    // 2. bfloat16 (ties, +0.0 ties, +/-inf, multiple NaNs)
    {
        var data: [ROWS * N]u16 = undefined;
        var vals: [ROWS][N]f32 = undefined;
        for (0..ROWS) |r| {
            for (0..N) |i| {
                const raw: i32 = @as(i32, @intCast(((i * 41 + r * 193 + 5) % 61))) - 30;
                data[r * N + i] = qs.f32ToBf16(@as(f32, @floatFromInt(raw)) * 0.5);
            }
            data[r * N + 10] = 0x7FC0; // NaN
            data[r * N + 900] = 0x7FC1; // NaN (distinct payload)
            data[r * N + 1050] = 0xFF80; // -inf
            data[r * N + 250] = 0x7F80; // +inf
            data[r * N + 510] = 0x0000; // +0.0
            data[r * N + 513] = 0x0000; // +0.0
            for (0..N) |i| vals[r][i] = qs.bf16ToF32(data[r * N + i]);
        }
        const src = (try case.mlxInput("bitonic_bf16", .bfloat16, &.{ ROWS, N }, .{ .set = .{ .literal_u16 = &data } })).mlx_arr.?;
        try Check.verifyFloat(src, vals, s);
    }

    // 3. float16 (ties, +0.0 ties, +/-inf, multiple NaNs)
    {
        var data: [ROWS * N]f16 = undefined;
        var vals: [ROWS][N]f32 = undefined;
        for (0..ROWS) |r| {
            for (0..N) |i| {
                const raw: i32 = @as(i32, @intCast(((i * 53 + r * 127 + 9) % 59))) - 29;
                data[r * N + i] = @floatCast(@as(f32, @floatFromInt(raw)) * 0.5);
            }
            data[r * N + 7] = std.math.nan(f16);
            data[r * N + 811] = std.math.nan(f16);
            data[r * N + 1090] = -std.math.inf(f16);
            data[r * N + 123] = std.math.inf(f16);
            data[r * N + 509] = 0.0;
            data[r * N + 514] = 0.0;
            for (0..N) |i| vals[r][i] = @floatCast(data[r * N + i]);
        }
        const src = (try case.mlxInput("bitonic_f16", .float16, &.{ ROWS, N }, .{ .set = .{ .literal_f16 = &data } })).mlx_arr.?;
        try Check.verifyFloat(src, vals, s);
    }

    // 4. int32 (INT_MIN, INT_MAX, negatives, ties)
    {
        var data: [ROWS * N]i32 = undefined;
        var keys: [ROWS][N]u32 = undefined;
        for (0..ROWS) |r| {
            for (0..N) |i| {
                const raw: i32 = @as(i32, @intCast(((i * 37 + r * 211) % 83))) - 41;
                data[r * N + i] = raw * 1000;
            }
            data[r * N + 0] = std.math.maxInt(i32);
            data[r * N + 600] = std.math.minInt(i32);
            data[r * N + 1098] = std.math.minInt(i32);
            data[r * N + 512] = std.math.maxInt(i32);
            for (0..N) |i| keys[r][i] = @as(u32, @bitCast(data[r * N + i])) ^ 0x8000_0000;
        }
        const src = (try case.mlxInput("bitonic_i32", .int32, &.{ ROWS, N }, .{ .set = .{ .literal_i32 = &data } })).mlx_arr.?;
        try Check.verifyInt(src, keys, s);
    }

    // 5. uint32 (0, UINT_MAX, high-bit values, ties — exercises raw uint key path)
    {
        var data: [ROWS * N]u32 = undefined;
        var keys: [ROWS][N]u32 = undefined;
        for (0..ROWS) |r| {
            for (0..N) |i| {
                const raw: u32 = @intCast((i * 89 + r * 179 + 3) % 71);
                data[r * N + i] = if ((i & 1) == 0) raw else (0x8000_0000 | raw);
            }
            data[r * N + 5] = 0xFFFF_FFFF;
            data[r * N + 777] = 0xFFFF_FFFF;
            data[r * N + 1099] = 0;
            data[r * N + 512] = 0;
            for (0..N) |i| keys[r][i] = data[r * N + i];
        }
        const src = (try case.mlxInput("bitonic_u32", .uint32, &.{ ROWS, N }, .{ .set = .{ .literal_u32 = &data } })).mlx_arr.?;
        try Check.verifyInt(src, keys, s);
    }
    try case.finish();
}

test "gpu: #667 qs_elem_slice4b affine quantize_f32 and dequantize_{bf16,f16} all bit-widths (2,3,4,5,6,8) exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4b02 });
    defer case.deinit();

    const ROWS: usize = 3;
    const K: usize = 128;
    const null_arr = m.mlx_array_new();
    defer _ = m.mlx_array_free(null_arr);

    // Build [3, 128] f32 weights exercising all 4 branches of qs_quantize_affine_f32 across the 4
    // 32-element groups of each row:
    //   group 0 (0..31):   |w_min| > |w_max| (side=true, positive scale, bias=w_min)
    //   group 1 (32..63):  |w_max| >= |w_min| (side=false, negative scale, bias=w_max)
    //   group 2 (64..95):  all zeros on row 0 (at_zero=true, eps clamp, bias=0); constant 3.25 on row 1 (eps clamp);
    //                      symmetric [-4, +4] on row 2
    //   group 3 (96..127): mixed fractional values with ties and half-way rounding points
    var w_f32: [ROWS * K]f32 = undefined;
    for (0..ROWS) |r| {
        const rf: f32 = @floatFromInt(r);
        for (0..32) |i| {
            const t: f32 = @as(f32, @floatFromInt(i)) / 31.0;
            w_f32[r * K + i] = (-6.0 - rf) + t * (8.5 + rf * 0.5); // min = -6-r, max = 2.5-0.5r -> |min| > |max|
        }
        for (0..32) |i| {
            const t: f32 = @as(f32, @floatFromInt(i)) / 31.0;
            w_f32[r * K + 32 + i] = (-1.5 - rf * 0.25) + t * (9.0 + rf); // max = 7.5+0.75r -> |max| > |min|
        }
        for (0..32) |i| {
            w_f32[r * K + 64 + i] = switch (r) {
                0 => 0.0,
                1 => 3.25,
                else => -4.0 + @as(f32, @floatFromInt(i)) * (8.0 / 31.0),
            };
        }
        for (0..32) |i| {
            const raw: i32 = @as(i32, @intCast(((i * 11 + r * 7) % 19))) - 9;
            w_f32[r * K + 96 + i] = @as(f32, @floatFromInt(raw)) * 0.375;
        }
    }
    const w_arr = (try case.mlxInput("w_f32", .float32, &.{ ROWS, K }, .{ .set = .{ .literal_f32 = &w_f32 } })).mlx_arr.?;

    const configs = [_]struct { gs: usize, bits: usize }{
        .{ .gs = 32, .bits = 2 },
        .{ .gs = 32, .bits = 3 }, // word-crossing bitstream
        .{ .gs = 32, .bits = 4 },
        .{ .gs = 32, .bits = 5 }, // word-crossing bitstream
        .{ .gs = 32, .bits = 6 }, // word-crossing bitstream
        .{ .gs = 64, .bits = 8 },
    };

    for (configs) |cfg| {
        const ng = K / cfg.gs;
        const words_per_row = (K * cfg.bits) / 32;
        const words_per_group = (cfg.gs * cfg.bits) / 32;
        const n_bins: f32 = @floatFromInt((@as(u32, 1) << @intCast(cfg.bits)) - 1);
        const eps: f32 = 1e-7;

        // 1. CPU reference for qs_quantize_affine_f32
        var ref_wq: [ROWS * 32]u32 = @splat(0); // max words_per_row = 128*8/32 = 32
        var ref_sc: [ROWS * 4]f32 = @splat(0); // max ng = 128/32 = 4
        var ref_bi: [ROWS * 4]f32 = @splat(0);
        for (0..ROWS) |r| {
            for (0..ng) |g| {
                const base = r * K + g * cfg.gs;
                var w_min: f32 = std.math.inf(f32);
                var w_max: f32 = -std.math.inf(f32);
                for (0..cfg.gs) |i| {
                    const v = w_f32[base + i];
                    w_min = @min(w_min, v);
                    w_max = @max(w_max, v);
                }
                var scale: f32 = @max((w_max - w_min) / n_bins, eps);
                const side = @abs(w_min) > @abs(w_max);
                scale = if (side) scale else -scale;
                const edge = if (side) w_min else w_max;
                const q0 = @round(edge / scale);
                const at_zero = (q0 == 0.0);
                scale = if (at_zero) scale else (edge / q0);
                const bias: f32 = if (at_zero) 0.0 else edge;
                ref_sc[r * ng + g] = scale;
                ref_bi[r * ng + g] = bias;

                var q_out_idx = r * words_per_row + g * words_per_group;
                var packed_w: u32 = 0;
                var bit_off: u32 = 0;
                for (0..cfg.gs) |i| {
                    const v = w_f32[base + i];
                    const q: u32 = @intFromFloat(std.math.clamp(@round((v - bias) / scale), 0.0, n_bins));
                    packed_w |= q << @intCast(bit_off);
                    bit_off += @intCast(cfg.bits);
                    if (bit_off >= 32) {
                        ref_wq[q_out_idx] = packed_w;
                        q_out_idx += 1;
                        bit_off -= 32;
                        packed_w = if (bit_off == 0) 0 else (q >> @intCast(cfg.bits - bit_off));
                    }
                }
            }
        }

        // Dispatch qs_quantize_affine_f32 via mlx_quantize
        var qvec = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(qvec);
        try std.testing.expectEqual(
            @as(c_int, 0),
            m.mlx_quantize(
                &qvec,
                w_arr,
                .{ .value = @intCast(cfg.gs), .has_value = true },
                .{ .value = @intCast(cfg.bits), .has_value = true },
                "affine",
                null_arr,
                s,
            ),
        );
        var wq_arr = m.mlx_array_new();
        var sc_arr = m.mlx_array_new();
        var bi_arr = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(wq_arr);
            _ = m.mlx_array_free(sc_arr);
            _ = m.mlx_array_free(bi_arr);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq_arr, qvec, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc_arr, qvec, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&bi_arr, qvec, 2));

        try elemSlice4aExpectShape(wq_arr, &.{ ROWS, @intCast(words_per_row) });
        try elemSlice4aExpectShape(sc_arr, &.{ ROWS, @intCast(ng) });
        try elemSlice4aExpectShape(bi_arr, &.{ ROWS, @intCast(ng) });

        const got_wq = try elemSlice4aEvalAndRead(u32, wq_arr, ROWS * words_per_row);
        const got_sc = try elemSlice4aEvalAndRead(f32, sc_arr, ROWS * ng);
        const got_bi = try elemSlice4aEvalAndRead(f32, bi_arr, ROWS * ng);
        try std.testing.expectEqualSlices(u32, ref_wq[0 .. ROWS * words_per_row], got_wq);
        for (ref_sc[0 .. ROWS * ng], got_sc) |w, g| try std.testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
        for (ref_bi[0 .. ROWS * ng], got_bi) |w, g| try std.testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));

        // Helper to unpack code k from ref_wq row
        const mask: u32 = (@as(u32, 1) << @intCast(cfg.bits)) - 1;

        // 2. qs_dequantize_affine_bf16 (via mlx_dequantize with bf16 scales/biases)
        {
            var sc_bf: [ROWS * 4]u16 = @splat(0);
            var bi_bf: [ROWS * 4]u16 = @splat(0);
            for (0..ROWS * ng) |idx| {
                sc_bf[idx] = qs.f32ToBf16(ref_sc[idx]);
                bi_bf[idx] = qs.f32ToBf16(ref_bi[idx]);
            }
            const sc_bf_arr = (try case.mlxInput("sc_bf", .bfloat16, &.{ ROWS, @intCast(ng) }, .{ .set = .{ .literal_u16 = sc_bf[0 .. ROWS * ng] } })).mlx_arr.?;
            const bi_bf_arr = (try case.mlxInput("bi_bf", .bfloat16, &.{ ROWS, @intCast(ng) }, .{ .set = .{ .literal_u16 = bi_bf[0 .. ROWS * ng] } })).mlx_arr.?;
            var deq_bf = m.mlx_array_new();
            defer _ = m.mlx_array_free(deq_bf);
            try std.testing.expectEqual(
                @as(c_int, 0),
                m.mlx_dequantize(
                    &deq_bf,
                    wq_arr,
                    sc_bf_arr,
                    bi_bf_arr,
                    .{ .value = @intCast(cfg.gs), .has_value = true },
                    .{ .value = @intCast(cfg.bits), .has_value = true },
                    "affine",
                    null_arr,
                    .{ .value = .bfloat16, .has_value = true },
                    s,
                ),
            );
            try elemSlice4aExpectShape(deq_bf, &.{ ROWS, K });
            const got_bf = try elemSlice4bEvalAndReadBf16(deq_bf, ROWS * K);
            for (0..ROWS) |r| {
                for (0..K) |k| {
                    const g = k / cfg.gs;
                    const bit_pos = k * cfg.bits;
                    const w_idx = r * words_per_row + (bit_pos >> 5);
                    const b_off: u5 = @intCast(bit_pos & 31);
                    var q: u32 = (ref_wq[w_idx] >> b_off) & mask;
                    if (@as(usize, b_off) + cfg.bits > 32) {
                        q |= (ref_wq[w_idx + 1] << @intCast(32 - @as(usize, b_off))) & mask;
                    }
                    const q_bf = qs.bf16ToF32(qs.f32ToBf16(@floatFromInt(q)));
                    const sc_v = qs.bf16ToF32(sc_bf[r * ng + g]);
                    const bi_v = qs.bf16ToF32(bi_bf[r * ng + g]);
                    const want_fma = qs.f32ToBf16(@mulAdd(f32, sc_v, q_bf, bi_v));
                    try std.testing.expectEqual(want_fma, got_bf[r * K + k]);
                }
            }
        }

        // 3. qs_dequantize_affine_f16 (exact metal::fma(half(q), scale, bias) -> 0-ULP bit-exact!)
        {
            var sc_f16: [ROWS * 4]f16 = @splat(0);
            var bi_f16: [ROWS * 4]f16 = @splat(0);
            for (0..ROWS * ng) |idx| {
                sc_f16[idx] = @floatCast(ref_sc[idx]);
                bi_f16[idx] = @floatCast(ref_bi[idx]);
            }
            const sc_h_arr = (try case.mlxInput("sc_f16", .float16, &.{ ROWS, @intCast(ng) }, .{ .set = .{ .literal_f16 = sc_f16[0 .. ROWS * ng] } })).mlx_arr.?;
            const bi_h_arr = (try case.mlxInput("bi_f16", .float16, &.{ ROWS, @intCast(ng) }, .{ .set = .{ .literal_f16 = bi_f16[0 .. ROWS * ng] } })).mlx_arr.?;
            var deq_h = m.mlx_array_new();
            defer _ = m.mlx_array_free(deq_h);
            try std.testing.expectEqual(
                @as(c_int, 0),
                m.mlx_dequantize(
                    &deq_h,
                    wq_arr,
                    sc_h_arr,
                    bi_h_arr,
                    .{ .value = @intCast(cfg.gs), .has_value = true },
                    .{ .value = @intCast(cfg.bits), .has_value = true },
                    "affine",
                    null_arr,
                    .{ .value = .float16, .has_value = true },
                    s,
                ),
            );
            try elemSlice4aExpectShape(deq_h, &.{ ROWS, K });
            const got_h = try elemSlice4bEvalAndReadF16(deq_h, ROWS * K);
            for (0..ROWS) |r| {
                for (0..K) |k| {
                    const g = k / cfg.gs;
                    const bit_pos = k * cfg.bits;
                    const w_idx = r * words_per_row + (bit_pos >> 5);
                    const b_off: u5 = @intCast(bit_pos & 31);
                    var q: u32 = (ref_wq[w_idx] >> b_off) & mask;
                    if (@as(usize, b_off) + cfg.bits > 32) {
                        q |= (ref_wq[w_idx + 1] << @intCast(32 - @as(usize, b_off))) & mask;
                    }
                    const q_h: f16 = @floatFromInt(q);
                    // Exact IEEE fp16 FMA: single rounding from exact f64 product+sum.
                    const want_h: f16 = @floatCast(@mulAdd(f64, @as(f64, q_h), @as(f64, sc_f16[r * ng + g]), @as(f64, bi_f16[r * ng + g])));
                    try std.testing.expectEqual(@as(u16, @bitCast(want_h)), @as(u16, @bitCast(got_h[r * K + k])));
                }
            }
        }
    }
    try case.finish();
}

test "gpu: #667 qs_elem_slice4b threefry_gen (bits, uniform, normal finite, randint) exact vs CPU Threefry2x32-20" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4b03 });
    defer case.deinit();

    const seed: u64 = 0x1234_5678_9ABC_DEF0;
    const k0: u32 = @truncate(seed >> 32);
    const k1: u32 = @truncate(seed);
    var key = m.mlx_array_new();
    defer _ = m.mlx_array_free(key);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_key(&key, seed));

    // 1. mode=0: mlx_random_bits for width=1 (u8, odd len 13), width=2 (u16, odd len 9), width=4 (u32, odd len 11)
    {
        const sh8 = [_]c_int{13};
        var out8 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out8);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_bits(&out8, &sh8, 1, 1, key, s));
        const got8 = try elemSlice4aEvalAndRead(u8, out8, 13);
        const words8: u32 = (13 + 3) / 4;
        for (0..13) |tid| {
            const w = elemSlice4bThreefryWord(k0, k1, @intCast(tid / 4), words8);
            const want: u8 = @truncate(w >> @intCast(8 * (tid % 4)));
            try std.testing.expectEqual(want, got8[tid]);
        }

        const sh16 = [_]c_int{9};
        var out16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out16);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_bits(&out16, &sh16, 1, 2, key, s));
        const got16 = try elemSlice4aEvalAndRead(u16, out16, 9);
        const words16: u32 = (9 + 1) / 2;
        for (0..9) |tid| {
            const w = elemSlice4bThreefryWord(k0, k1, @intCast(tid / 2), words16);
            const want: u16 = @truncate(w >> @intCast(16 * (tid % 2)));
            try std.testing.expectEqual(want, got16[tid]);
        }

        const sh32 = [_]c_int{11};
        var out32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_bits(&out32, &sh32, 1, 4, key, s));
        const got32 = try elemSlice4aEvalAndRead(u32, out32, 11);
        for (0..11) |tid| {
            try std.testing.expectEqual(elemSlice4bThreefryWord(k0, k1, @intCast(tid), 11), got32[tid]);
        }
    }

    // 2. mode=1: mlx_random_uniform for f32 (scalar + per-elem bounds), bf16, f16
    {
        const N: usize = 17;
        const sh = [_]c_int{N};
        const lo_sc_v: f32 = -3.5;
        const hi_sc_v: f32 = 2.25;
        const lo_sc = (try case.mlxScalar("u_lo_sc", .float32, .{ .literal_f32 = &.{lo_sc_v} })).mlx_arr.?;
        const hi_sc = (try case.mlxScalar("u_hi_sc", .float32, .{ .literal_f32 = &.{hi_sc_v} })).mlx_arr.?;

        // f32 scalar bounds (flags = 3)
        var u_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(u_f32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_uniform(&u_f32, lo_sc, hi_sc, &sh, 1, .float32, key, s));
        const got_f32 = try elemSlice4aEvalAndRead(f32, u_f32, N);
        for (0..N) |tid| {
            const u = elemSlice4bThreefryUnit(k0, k1, @intCast(tid), N);
            const want: f32 = ((hi_sc_v - lo_sc_v) * u) + lo_sc_v;
            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got_f32[tid])));
        }

        // f32 per-element tensor bounds (flags = 0)
        var lo_vec_h: [N]f32 = undefined;
        var hi_vec_h: [N]f32 = undefined;
        for (0..N) |i| {
            lo_vec_h[i] = -@as(f32, @floatFromInt(i + 1)) * 0.5;
            hi_vec_h[i] = @as(f32, @floatFromInt(i + 2)) * 0.75;
        }
        const lo_vec = (try case.mlxInput("u_lo_vec", .float32, &.{N}, .{ .set = .{ .literal_f32 = &lo_vec_h } })).mlx_arr.?;
        const hi_vec = (try case.mlxInput("u_hi_vec", .float32, &.{N}, .{ .set = .{ .literal_f32 = &hi_vec_h } })).mlx_arr.?;
        var u_vec = m.mlx_array_new();
        defer _ = m.mlx_array_free(u_vec);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_uniform(&u_vec, lo_vec, hi_vec, &sh, 1, .float32, key, s));
        const got_vec = try elemSlice4aEvalAndRead(f32, u_vec, N);
        for (0..N) |tid| {
            const u = elemSlice4bThreefryUnit(k0, k1, @intCast(tid), N);
            const want: f32 = ((hi_vec_h[tid] - lo_vec_h[tid]) * u) + lo_vec_h[tid];
            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got_vec[tid])));
        }

        // bf16 & f16 scalar bounds against stock MLX 0.33.0 oracle (random.cpp:124-157 computes in T).
        // Promoted from expectKnownRed to exact expectEqual (#1187).
        const want_mlx_u_bf16 = [_]u16{
            0xC010, 0xBE88, 0xC009, 0xC01D, 0x400A, 0xBFD4, 0xC008, 0xBF10,
            0x3FF0, 0x4004, 0x3F08, 0xC057, 0x3EF0, 0x3FD8, 0xC018, 0xBFFA,
            0x3FFC,
        };
        const want_mlx_u_f16 = [_]u16{
            0xC081, 0xB410, 0xC048, 0xC0E9, 0x4056, 0xBEA8, 0xC044, 0xB870,
            0x3F88, 0x4022, 0x3850, 0xC2B4, 0x3788, 0x3EC0, 0xC0C3, 0xBFCE,
            0x3FF0,
        };
        var u_bf = m.mlx_array_new();
        var u_h = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(u_bf);
            _ = m.mlx_array_free(u_h);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_uniform(&u_bf, lo_sc, hi_sc, &sh, 1, .bfloat16, key, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_uniform(&u_h, lo_sc, hi_sc, &sh, 1, .float16, key, s));
        const got_bf = try elemSlice4bEvalAndReadBf16(u_bf, N);
        const got_h = try elemSlice4bEvalAndReadF16(u_h, N);
        for (0..N) |tid| {
            try std.testing.expectEqual(want_mlx_u_bf16[tid], got_bf[tid]);
            try std.testing.expectEqual(want_mlx_u_f16[tid], @as(u16, @bitCast(got_h[tid])));
        }
    }

    // 3. mode=2 (device-independent checks): mlx_random_normal finiteness across all 4096 f32 outputs
    //    (verifying the 5 |t|>6.125 tail indices and 4091 body indices are finite on every GPU) plus
    //    f32/bf16/f16 finiteness on N=64. Exact M5 Stock MLX 0.33.0 bits live in the dedicated
    //    `threefry_gen normal` test gated by `requireRecordedHostFamily`.
    {
        const N0: usize = 4096;
        const sh0 = [_]c_int{N0};
        var z0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(z0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal(&z0, &sh0, 1, .float32, 0.0, 1.0, key, s));
        try elemSlice4aExpectShape(z0, &.{N0});
        const got0 = try elemSlice4aEvalAndRead(f32, z0, N0);

        var tail_hits: usize = 0;
        var body_hits: usize = 0;
        for (0..N0) |tid| {
            try std.testing.expect(std.math.isFinite(got0[tid]));
            const a: f32 = 2.0 * elemSlice4bThreefryUnit(k0, k1, @intCast(tid), N0) - @as(f32, 0x1.fffffep-1);
            const t = @log(@mulAdd(f32, a, -a, 1.0));
            if (@abs(t) > 6.125) tail_hits += 1 else body_hits += 1;
        }
        try std.testing.expectEqual(@as(usize, 5), tail_hits);
        try std.testing.expectEqual(@as(usize, N0 - 5), body_hits);

        const N: usize = 64;
        const sh = [_]c_int{N};
        const loc: f32 = -1.25;
        const scale: f32 = 2.5;
        var n_f32 = m.mlx_array_new();
        var n_bf = m.mlx_array_new();
        var n_h = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(n_f32);
            _ = m.mlx_array_free(n_bf);
            _ = m.mlx_array_free(n_h);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal(&n_f32, &sh, 1, .float32, loc, scale, key, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal(&n_bf, &sh, 1, .bfloat16, loc, scale, key, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal(&n_h, &sh, 1, .float16, loc, scale, key, s));
        const got_f32 = try elemSlice4aEvalAndRead(f32, n_f32, N);
        const got_bf = try elemSlice4bEvalAndReadBf16(n_bf, N);
        const got_h = try elemSlice4bEvalAndReadF16(n_h, N);
        for (0..N) |tid| {
            try std.testing.expect(std.math.isFinite(got_f32[tid]));
            try std.testing.expect(std.math.isFinite(qs.bf16ToF32(got_bf[tid])));
            try std.testing.expect(std.math.isFinite(@as(f32, @floatCast(got_h[tid]))));
        }
    }

    // 4. mode=3: mlx_random_randint for i32 and u32 (scalar bounds, tensor bounds, and hi <= lo edge cases)
    {
        const N: usize = 12;
        const sh = [_]c_int{N};
        const lo_i_v: i32 = -10;
        const hi_i_v: i32 = 25;
        const lo_sc = (try case.mlxScalar("ri_lo_sc", .int32, .{ .literal_i32 = &.{lo_i_v} })).mlx_arr.?;
        const hi_sc = (try case.mlxScalar("ri_hi_sc", .int32, .{ .literal_i32 = &.{hi_i_v} })).mlx_arr.?;
        var ri = m.mlx_array_new();
        defer _ = m.mlx_array_free(ri);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_randint(&ri, lo_sc, hi_sc, &sh, 1, .int32, key, s));
        const got_ri = try elemSlice4aEvalAndRead(i32, ri, N);
        for (0..N) |tid| {
            const u = elemSlice4bThreefryUnit(k0, k1, @intCast(tid), N);
            const scaled: f32 = (@as(f32, @floatFromInt(hi_i_v)) - @as(f32, @floatFromInt(lo_i_v))) * u;
            const raw: i32 = @intFromFloat(@floor(scaled + @as(f32, @floatFromInt(lo_i_v))));
            const want = std.math.clamp(raw, lo_i_v, hi_i_v - 1);
            try std.testing.expectEqual(want, got_ri[tid]);
        }

        // u32 with per-element tensor bounds including hi == lo (idx 0) and hi < lo (idx 1)
        const lo_u_h = [_]i32{ 5, 9, 0, 10, 2, 100, 3, 7, 1, 20, 4, 50 };
        const hi_u_h = [_]i32{ 5, 3, 100, 11, 50, 200, 40, 8, 99, 25, 44, 51 };
        const lo_u_arr = (try case.mlxInput("ru_lo", .int32, &.{N}, .{ .set = .{ .literal_i32 = &lo_u_h } })).mlx_arr.?;
        const hi_u_arr = (try case.mlxInput("ru_hi", .int32, &.{N}, .{ .set = .{ .literal_i32 = &hi_u_h } })).mlx_arr.?;
        var ru = m.mlx_array_new();
        defer _ = m.mlx_array_free(ru);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_randint(&ru, lo_u_arr, hi_u_arr, &sh, 1, .uint32, key, s));
        const got_ru = try elemSlice4aEvalAndRead(u32, ru, N);
        for (0..N) |tid| {
            const lo_v = lo_u_h[tid];
            const hi_v = hi_u_h[tid];
            const want_i: i32 = if (hi_v <= lo_v) lo_v else blk: {
                const u = elemSlice4bThreefryUnit(k0, k1, @intCast(tid), N);
                const scaled: f32 = (@as(f32, @floatFromInt(hi_v)) - @as(f32, @floatFromInt(lo_v))) * u;
                const raw: i32 = @intFromFloat(@floor(scaled + @as(f32, @floatFromInt(lo_v))));
                break :blk std.math.clamp(raw, lo_v, hi_v - 1);
            };
            try std.testing.expectEqual(@as(u32, @bitCast(want_i)), got_ru[tid]);
        }
    }
    try case.finish();
}

test "gpu: #1187 random uniform bf16/f16 all forms exact vs stock MLX 0.33.0" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4b04 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .U = 1 }, .{ .one = &.{.U} });

    const seed: u64 = 0x1234_5678_9ABC_DEF0;
    var key = m.mlx_array_new();
    defer _ = m.mlx_array_free(key);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_key(&key, seed));

    // 1. uniform(0, 1, [4096]) below_one<T> upper clamp: strictly < 1.0 and exact 0x3F7F / 0x3BFF at clamp indices.
    {
        const N4K: usize = 4096;
        const sh4k = [_]c_int{N4K};
        const lo0 = (try case.mlxScalar("lo0", .float32, .{ .literal_f32 = &.{0.0} })).mlx_arr.?;
        const hi1 = (try case.mlxScalar("hi1", .float32, .{ .literal_f32 = &.{1.0} })).mlx_arr.?;
        var u_bf = m.mlx_array_new();
        var u_h = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(u_bf);
            _ = m.mlx_array_free(u_h);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_uniform(&u_bf, lo0, hi1, &sh4k, 1, .bfloat16, key, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_uniform(&u_h, lo0, hi1, &sh4k, 1, .float16, key, s));
        const got_bf = try elemSlice4bEvalAndReadBf16(u_bf, N4K);
        const got_h = try elemSlice4bEvalAndReadF16(u_h, N4K);
        for (0..N4K) |i| {
            try std.testing.expect(got_bf[i] <= 0x3F7F);
            try std.testing.expect(@as(u16, @bitCast(got_h[i])) <= 0x3BFF);
        }
        for ([_]usize{ 168, 594, 1017, 1356, 1573, 2174 }) |idx| {
            try std.testing.expectEqual(@as(u16, 0x3F7F), got_bf[idx]);
        }
        for ([_]usize{ 2174, 3891 }) |idx| {
            try std.testing.expectEqual(@as(u16, 0x3BFF), @as(u16, @bitCast(got_h[idx])));
        }
    }

    // 2. uniform 2D broadcast low=[2,1], high=[1,8] into [2,8] with non-exact f32 bounds (exact vs stock MLX 0.33.0).
    {
        const lo_data = [_]f32{ -1.1, 0.3 };
        const hi_data = [_]f32{ 0.7, 1.3, 2.7, 3.1, 4.9, 5.2, 6.6, 7.8 };
        const out_sh = [_]c_int{ 2, 8 };
        const lo_arr = (try case.mlxInput("lo2d", .float32, &.{ 2, 1 }, .{ .set = .{ .literal_f32 = &lo_data } })).mlx_arr.?;
        const hi_arr = (try case.mlxInput("hi2d", .float32, &.{ 1, 8 }, .{ .set = .{ .literal_f32 = &hi_data } })).mlx_arr.?;
        const want_bf = [_]u16{
            0xBE10, 0xBF01, 0xBF6C, 0x4040, 0x3F04, 0x3FA7, 0x3FF3, 0x40E5,
            0x3F1E, 0x3F86, 0x3F8E, 0x4035, 0x4066, 0x3F06, 0x40A5, 0x40F4,
        };
        const want_h = [_]u16{
            0xB040, 0xB80B, 0xBB5B, 0x4205, 0x381C, 0x3D3E, 0x3FAA, 0x471E,
            0x38EE, 0x3C37, 0x3C73, 0x41A8, 0x4339, 0x382E, 0x452D, 0x479E,
        };
        const want_f = [_]u32{
            0xBE08671C, 0xBF0159D3, 0xBF6B724A, 0x4040BC7A, 0x3F03428A, 0x3FA7E0EB, 0x3FF4DEDD, 0x40E3D769,
            0x3F1DA09B, 0x3F86ECEC, 0x3F8E720B, 0x40350821, 0x40672D4A, 0x3F05ADB9, 0x40A5856E, 0x40F3CA1D,
        };
        var u_bf = m.mlx_array_new();
        var u_h = m.mlx_array_new();
        var u_f = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(u_bf);
            _ = m.mlx_array_free(u_h);
            _ = m.mlx_array_free(u_f);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_uniform(&u_bf, lo_arr, hi_arr, &out_sh, 2, .bfloat16, key, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_uniform(&u_h, lo_arr, hi_arr, &out_sh, 2, .float16, key, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_uniform(&u_f, lo_arr, hi_arr, &out_sh, 2, .float32, key, s));
        const got_bf = try elemSlice4bEvalAndReadBf16(u_bf, 16);
        const got_h = try elemSlice4bEvalAndReadF16(u_h, 16);
        const got_f = try elemSlice4aEvalAndRead(f32, u_f, 16);
        for (0..16) |i| {
            try std.testing.expectEqual(want_bf[i], got_bf[i]);
            try std.testing.expectEqual(want_h[i], @as(u16, @bitCast(got_h[i])));
            try std.testing.expectEqual(want_f[i], @as(u32, @bitCast(got_f[i])));
        }
    }
    try case.finish();
}

test "gpu: #667 qs_elem_slice4b threefry_gen normal (mlx_random_normal) exact vs Stock MLX 0.33.0" {
    {
        var dev = qs.Device.initBackend(.metal) catch |err| return common.handleMissingDevice(err);
        defer dev.deinit();
        try common.requireRecordedHostFamily(
            dev.info,
            "gpu_tests.mlx_compat.test.gpu: #667 qs_elem_slice4b threefry_gen normal (mlx_random_normal) exact vs Stock MLX 0.33.0",
        );
    }

    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const seed: u64 = 0x1234_5678_9ABC_DEF0;
    const k0: u32 = @truncate(seed >> 32);
    const k1: u32 = @truncate(seed);
    var key = m.mlx_array_new();
    defer _ = m.mlx_array_free(key);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_key(&key, seed));

    // mode=2: mlx_random_normal for f32, bf16, f16 against recorded M5 Stock MLX 0.33.0 bits
    // (zero tolerances). On Apple Paravirtual CI Macs, f32 `mlx_random_normal` is a temporary #919
    // host-dependent parity row so f32 exact bits are pinned on M5 only until #919 lands; CI Macs
    // unconditionally verify finiteness on all 4096 f32 outputs above and enforce bit-exact parity
    // on `random_normal.{bf16,f16}`, `random_normal_affine.{bf16,f16}`, and 64x64 tail-hitting
    // `random_normal.tail.{bf16,f16}` in `scripts/abi/parity-cases.tsv`.
    const N0: usize = 4096;
    const sh0 = [_]c_int{N0};
    var z0 = m.mlx_array_new();
    defer _ = m.mlx_array_free(z0);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal(&z0, &sh0, 1, .float32, 0.0, 1.0, key, s));
    try elemSlice4aExpectShape(z0, &.{N0});
    const got0 = try elemSlice4aEvalAndRead(f32, z0, N0);

    const mlx_n4096_tails = [_]struct { idx: usize, bits: u32 }{
        .{ .idx = 582, .bits = 0xC05B10A2 },
        .{ .idx = 1552, .bits = 0xC0587306 },
        .{ .idx = 2174, .bits = 0x405868F8 },
        .{ .idx = 3891, .bits = 0x4054AC03 },
        .{ .idx = 3899, .bits = 0x4051B5E9 },
    };
    const mlx_n4096_head16 = [_]u32{
        0xBE8F8012, 0x3F8E5E44, 0xBF3F9283, 0xBFF2C6EE,
        0x400D0215, 0xBF73B739, 0x3F8E3AEB, 0x3F58F160,
        0x3FA10893, 0xBF0D156E, 0xBF7A078E, 0x3ED71F4E,
        0xBD9B3FA5, 0x3F600F83, 0x3F2BF521, 0x3F0D4273,
    };
    var tail_hits: usize = 0;
    var body_hits: usize = 0;
    for (0..N0) |tid| {
        try std.testing.expect(std.math.isFinite(got0[tid]));
        const a: f32 = 2.0 * elemSlice4bThreefryUnit(k0, k1, @intCast(tid), N0) - @as(f32, 0x1.fffffep-1);
        const t = @log(@mulAdd(f32, a, -a, 1.0));
        if (@abs(t) > 6.125) tail_hits += 1 else body_hits += 1;
    }
    try std.testing.expectEqual(@as(usize, 5), tail_hits);
    try std.testing.expectEqual(@as(usize, N0 - 5), body_hits);
    for (mlx_n4096_tails) |tc| {
        try std.testing.expectEqual(tc.bits, @as(u32, @bitCast(got0[tc.idx])));
    }
    for (mlx_n4096_head16, 0..) |want_bits, idx| {
        try std.testing.expectEqual(want_bits, @as(u32, @bitCast(got0[idx])));
    }

    const N: usize = 64;
    const sh = [_]c_int{N};
    const loc: f32 = -1.25;
    const scale: f32 = 2.5;
    const want_mlx_n64_f32 = [_]u32{
        0xC0B298B6, 0x3F758D50, 0xC0C385E4, 0xC004D721, 0xC011816E, 0xBFB4C29D, 0x40200D73, 0x40689DF0,
        0xBFBB4F83, 0x3D636A80, 0xBF172516, 0xBFE3241D, 0x400124EC, 0xC0805D46, 0xC08E8372, 0xBFC2CC62,
        0xBFA13319, 0x3FFE159C, 0xC0BEB4F7, 0x3E23A5C0, 0xC0852BF0, 0xC03BB1B6, 0xBFD08A08, 0xC06684F0,
        0xC06B35CB, 0xBF8F8D35, 0x3FEE76DA, 0xBE335FD0, 0xBE722BD0, 0xBF88B784, 0xC04A03BD, 0xBED80F44,
        0x3FB91398, 0x409A6138, 0x3F973600, 0x3FE0EFCA, 0x3F584514, 0xC0AFDC08, 0x40116CFC, 0xBFA2448A,
        0xBFAC41ED, 0x400F3F3E, 0xC05A04BF, 0x3F653C48, 0xBEFDB208, 0xC0946EDE, 0xBDDEC130, 0x3F9980DC,
        0xBF9F5879, 0xC07E225E, 0x4030C35C, 0xBFF54947, 0xC0932CC4, 0x3F981E98, 0xC072C923, 0xBE7CF440,
        0x4090C517, 0xC0C0F974, 0xBF3C322D, 0xC01A49F5, 0xC05F7CCD, 0xC0C5A7CA, 0xC08624E4, 0xBED552DC,
    };
    const want_mlx_n64_bf16 = [_]u16{
        0xC0B3, 0x3F74, 0xC0C3, 0xC005, 0xC012, 0xBFB5, 0x4020, 0x4068,
        0xBFBB, 0x3D60, 0xBF17, 0xBFE3, 0x4001, 0xC080, 0xC08E, 0xBFC3,
        0xBFA1, 0x3FFE, 0xC0BF, 0x3E20, 0xC085, 0xC03C, 0xBFD0, 0xC066,
        0xC06B, 0xBF90, 0x3FEE, 0xBE30, 0xBE70, 0xBF89, 0xC04A, 0xBED8,
        0x3FB8, 0x409A, 0x3F96, 0x3FE0, 0x3F58, 0xC0B0, 0x4011, 0xBFA2,
        0xBFAC, 0x400F, 0xC05A, 0x3F64, 0xBEFE, 0xC094, 0xBDE0, 0x3F98,
        0xBF9F, 0xC07E, 0x4030, 0xBFF5, 0xC094, 0x3F98, 0xC072, 0xBE80,
        0x4091, 0xC0C1, 0xBF3C, 0xC01A, 0xC05F, 0xC0C5, 0xC086, 0xBED6,
    };
    const want_mlx_n64_f16 = [_]u16{
        0xC594, 0x3BAC, 0xC61C, 0xC027, 0xC08C, 0xBDA6, 0x4100, 0x4346,
        0xBDDA, 0x2B00, 0xB8BA, 0xBF19, 0x4009, 0xC403, 0xC474, 0xBE16,
        0xBD0A, 0x3FF0, 0xC5F5, 0x3118, 0xC42A, 0xC1DE, 0xBE84, 0xC334,
        0xC35A, 0xBC7C, 0x3F72, 0xB1A0, 0xB390, 0xBC46, 0xC250, 0xB6C0,
        0x3DC8, 0x44D3, 0x3CB8, 0x3F08, 0x3AC0, 0xC57F, 0x408B, 0xBD12,
        0xBD62, 0x407A, 0xC2D0, 0x3B2C, 0xB7EE, 0xC4A4, 0xAF00, 0x3CCC,
        0xBCFB, 0xC3F1, 0x4186, 0xBFAA, 0xC49A, 0x3CC0, 0xC396, 0xB3E8,
        0x4486, 0xC608, 0xB9E2, 0xC0D2, 0xC2FC, 0xC62D, 0xC431, 0xB6AA,
    };

    var n_f32 = m.mlx_array_new();
    var n_bf = m.mlx_array_new();
    var n_h = m.mlx_array_new();
    defer {
        _ = m.mlx_array_free(n_f32);
        _ = m.mlx_array_free(n_bf);
        _ = m.mlx_array_free(n_h);
    }
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal(&n_f32, &sh, 1, .float32, loc, scale, key, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal(&n_bf, &sh, 1, .bfloat16, loc, scale, key, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal(&n_h, &sh, 1, .float16, loc, scale, key, s));
    const got_f32 = try elemSlice4aEvalAndRead(f32, n_f32, N);
    const got_bf = try elemSlice4bEvalAndReadBf16(n_bf, N);
    const got_h = try elemSlice4bEvalAndReadF16(n_h, N);
    for (0..N) |tid| {
        try std.testing.expect(std.math.isFinite(got_f32[tid]));
        try std.testing.expectEqual(want_mlx_n64_f32[tid], @as(u32, @bitCast(got_f32[tid])));
        try std.testing.expectEqual(want_mlx_n64_bf16[tid], got_bf[tid]);
        try std.testing.expectEqual(want_mlx_n64_f16[tid], @as(u16, @bitCast(got_h[tid])));
    }

    // (c) normal across all 4 (loc, scale) forms: (0,1), (0.3,1), (0,0.7), (0.3,0.7) in bf16, f16, f32.
    {
        const Case = struct {
            loc: f32,
            scale: f32,
            bf16: [16]u16,
            f16: [16]u16,
            f32: [16]u32,
        };
        const cases = [_]Case{
            .{
                .loc = 0.0,
                .scale = 1.0,
                .bf16 = .{ 0x3DBF, 0xBF2F, 0xBFD6, 0x4002, 0xBF1E, 0xBE99, 0xBE8D, 0x3FB6, 0x3F4E, 0x3F30, 0xBED6, 0x3FA6, 0x3F15, 0xBFD8, 0x3F40, 0x3FFD },
                .f16 = .{ 0x2DF6, 0xB974, 0xBEAE, 0x4010, 0xB8EF, 0xB4C5, 0xB46A, 0x3DB8, 0x3A6E, 0x3980, 0xB6A8, 0x3D33, 0x38A9, 0xBEC4, 0x3A00, 0x3FE5 },
                .f32 = .{ 0x3DBEC592, 0xBF2E71DC, 0xBFD5C7BA, 0x40020E55, 0xBF1DD19A, 0xBE98A9FB, 0xBE8D452C, 0x3FB700E7, 0x3F4DD95D, 0x3F2FFDBE, 0xBED5036F, 0x3FA64F61, 0x3F153B02, 0xBFD88C77, 0x3F400A07, 0x3FFCA0CC },
            },
            .{
                .loc = 0.3,
                .scale = 1.0,
                .bf16 = .{ 0x3ECA, 0xBEC4, 0xBFB0, 0x4015, 0xBEA2, 0x3B00, 0x3CD0, 0x3FDC, 0x3F8E, 0x3F7D, 0xBDF0, 0x3FCC, 0x3F62, 0xBFB2, 0x3F86, 0x4012 },
                .f16 = .{ 0x364A, 0xB61B, 0xBD7B, 0x40AA, 0xB511, 0x1800, 0x2630, 0x3EEB, 0x3C6A, 0x3BE6, 0xAF6C, 0x3E66, 0x3B10, 0xBD91, 0x3C33, 0x408C },
                .f32 = .{ 0x3EC94AFE, 0xBEC34A1E, 0xBFAF6154, 0x40154188, 0xBEA2099A, 0x3AEF9F00, 0x3CC546E0, 0x3FDD674E, 0x3F8D5315, 0x3F7CCA8B, 0xBDEDA754, 0x3FCCB5C8, 0x3F6207CF, 0xBFB22610, 0x3F866B6A, 0x40118399 },
            },
            .{
                .loc = 0.0,
                .scale = 0.7,
                .bf16 = .{ 0x3D85, 0xBEF4, 0xBF95, 0x3FB6, 0xBEDC, 0xBE55, 0xBE46, 0x3F7F, 0x3F10, 0x3EF6, 0xBE95, 0x3F68, 0x3ED1, 0xBF97, 0x3F06, 0x3FB1 },
                .f16 = .{ 0x2C2C, 0xB7A3, 0xBCAD, 0x3DB1, 0xB6E9, 0xB2AE, 0xB22E, 0x3C01, 0x3881, 0x37B4, 0xB4A9, 0x3B48, 0x3688, 0xBCBD, 0x3833, 0x3D87 },
                .f32 = .{ 0x3D858A4D, 0xBEF43901, 0xBF95A569, 0x3FB61410, 0xBEDCF23D, 0xBE55BAC6, 0xBE45C73D, 0x3F801A3B, 0x3F101828, 0x3EF6633D, 0xBE951C01, 0x3F68D588, 0x3ED0EC36, 0xBF979586, 0x3F066D6B, 0x3FB0D6F5 },
            },
            .{
                .loc = 0.3,
                .scale = 0.7,
                .bf16 = .{ 0x3EBB, 0xBE34, 0xBF5D, 0x3FDC, 0xBE04, 0x3DBE, 0x3DDC, 0x3FA6, 0x3F5D, 0x3F48, 0x3C20, 0x3F9A, 0x3F36, 0xBF61, 0x3F53, 0x3FD8 },
                .f16 = .{ 0x35D8, 0xB1AC, 0xBAF4, 0x3EE4, 0xB038, 0x2DD8, 0x2ED8, 0x3D34, 0x3AE8, 0x3A40, 0x2080, 0x3CD7, 0x39AA, 0xBB14, 0x3A9A, 0x3EBA },
                .f32 = .{ 0x3EBAFC2D, 0xBE353ECE, 0xBF5E7E05, 0x3FDC7A76, 0xBE06B146, 0x3DBAF0DC, 0x3DDAD7EE, 0x3FA680A2, 0x3F5CE4F5, 0x3F47FE6C, 0x3C0FB320, 0x3F9AD12A, 0x3F3542E8, 0xBF625E3F, 0x3F533A38, 0x3FD73D5C },
            },
        };
        const sh16 = [_]c_int{16};
        for (cases) |tc| {
            var c_bf = m.mlx_array_new();
            var c_h = m.mlx_array_new();
            var c_f = m.mlx_array_new();
            defer {
                _ = m.mlx_array_free(c_bf);
                _ = m.mlx_array_free(c_h);
                _ = m.mlx_array_free(c_f);
            }
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal(&c_bf, &sh16, 1, .bfloat16, tc.loc, tc.scale, key, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal(&c_h, &sh16, 1, .float16, tc.loc, tc.scale, key, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal(&c_f, &sh16, 1, .float32, tc.loc, tc.scale, key, s));
            const g_bf = try elemSlice4bEvalAndReadBf16(c_bf, 16);
            const g_h = try elemSlice4bEvalAndReadF16(c_h, 16);
            const g_f = try elemSlice4aEvalAndRead(f32, c_f, 16);
            for (0..16) |i| {
                try std.testing.expect(std.math.isFinite(qs.bf16ToF32(g_bf[i])));
                try std.testing.expect(std.math.isFinite(@as(f32, @floatCast(g_h[i]))));
                try std.testing.expect(std.math.isFinite(g_f[i]));
                try std.testing.expectEqual(tc.bf16[i], g_bf[i]);
                try std.testing.expectEqual(tc.f16[i], @as(u16, @bitCast(g_h[i])));
                try std.testing.expectEqual(tc.f32[i], @as(u32, @bitCast(g_f[i])));
            }
        }
    }
}

test "gpu: #667 qs_elem_slice4b random_categorical (f32 + bf16, axis_len > 256 + 3D stride) exact vs CPU Gumbel-max" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4b05 });
    defer case.deinit();

    const seed: u64 = 0xCAFE_BABE_0123_4567;
    const k0: u32 = @truncate(seed >> 32);
    const k1: u32 = @truncate(seed);
    var key = m.mlx_array_new();
    defer _ = m.mlx_array_free(key);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_key(&key, seed));

    // 3D shape [O=2, A=300, I=3] sampled along middle axis=1 -> output [2, 3]:
    // A = 300 > 256 exercises multi-stride k += 256 loop, non-unit inner stride I=3, and 256-thread tree reduction.
    const O: usize = 2;
    const A: usize = 300;
    const I: usize = 3;
    const total: u32 = O * A * I;

    // 1. float32 logits (is_bf16 = 0)
    {
        var logits_f32: [O * A * I]f32 = undefined;
        for (0..O) |o| for (0..A) |k| for (0..I) |inn| {
            const idx = (o * A + k) * I + inn;
            const raw: i32 = @as(i32, @intCast(((k * 13 + o * 59 + inn * 31) % 29))) - 14;
            logits_f32[idx] = @as(f32, @floatFromInt(raw)) * 0.2;
        };
        // Lane (1, 2) has an extreme dominant logit at k = 287 (> 256) so argmax is guaranteed in the 2nd stride.
        logits_f32[(1 * A + 287) * I + 2] = 100.0;

        const l_arr = (try case.mlxInput("logits_f32", .float32, &.{ O, A, I }, .{ .set = .{ .literal_f32 = &logits_f32 } })).mlx_arr.?;
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_categorical(&out, l_arr, 1, key, s));
        try elemSlice4aExpectShape(out, &.{ O, I });
        const got = try elemSlice4aEvalAndRead(u32, out, O * I);

        for (0..O) |o| for (0..I) |inn| {
            var best_v: f32 = -std.math.inf(f32);
            var best_i: u32 = 0xFFFF_FFFF;
            for (0..A) |k| {
                const idx = (o * A + k) * I + inn;
                const u = elemSlice4bThreefryUnit(k0, k1, @intCast(idx), total);
                const gumbel: f32 = -@log(-@log(u));
                const score = logits_f32[idx] + gumbel;
                if (best_i == 0xFFFF_FFFF or score > best_v or (score == best_v and @as(u32, @intCast(k)) < best_i)) {
                    best_v = score;
                    best_i = @intCast(k);
                }
            }
            try std.testing.expectEqual(best_i, got[o * I + inn]);
        };
        try std.testing.expectEqual(@as(u32, 287), got[1 * I + 2]);
    }

    // 2. bfloat16 logits (is_bf16 = 1)
    {
        var logits_bf: [O * A * I]u16 = undefined;
        for (0..O) |o| for (0..A) |k| for (0..I) |inn| {
            const idx = (o * A + k) * I + inn;
            const raw: i32 = @as(i32, @intCast(((k * 17 + o * 43 + inn * 19) % 23))) - 11;
            logits_bf[idx] = qs.f32ToBf16(@as(f32, @floatFromInt(raw)) * 0.25);
        };
        // Lane (0, 1) has a dominant logit at k = 271 (> 256)
        logits_bf[(0 * A + 271) * I + 1] = qs.f32ToBf16(100.0);

        const l_arr = (try case.mlxInput("logits_bf16", .bfloat16, &.{ O, A, I }, .{ .set = .{ .literal_u16 = &logits_bf } })).mlx_arr.?;
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_categorical(&out, l_arr, 1, key, s));
        try elemSlice4aExpectShape(out, &.{ O, I });
        const got = try elemSlice4aEvalAndRead(u32, out, O * I);

        for (0..O) |o| for (0..I) |inn| {
            var best_v: f32 = -std.math.inf(f32);
            var best_i: u32 = 0xFFFF_FFFF;
            for (0..A) |k| {
                const idx = (o * A + k) * I + inn;
                const u = elemSlice4bThreefryUnit(k0, k1, @intCast(idx), total);
                const gumbel: f32 = -@log(-@log(u));
                const score = qs.bf16ToF32(logits_bf[idx]) + gumbel;
                if (best_i == 0xFFFF_FFFF or score > best_v or (score == best_v and @as(u32, @intCast(k)) < best_i)) {
                    best_v = score;
                    best_i = @intCast(k);
                }
            }
            try std.testing.expectEqual(best_i, got[o * I + inn]);
        };
        try std.testing.expectEqual(@as(u32, 271), got[0 * I + 1]);
    }
    try case.finish();
}

test "gpu: mlx_clear_cache in the middle of work leaves at most its floor cached, and after a synchronize nothing" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();
    const cached = struct {
        fn get() usize {
            var n: usize = 0;
            _ = m.mlx_get_cache_memory(&n);
            return n;
        }
    }.get;
    // Makes `n` arrays of `bytes`, evaluates them and frees them, as a layer or a dropped model does.
    const churn = struct {
        fn run(n: usize, bytes: usize, st: m.mlx_stream) !void {
            var arrs: [8]m.mlx_array = undefined;
            for (arrs[0..n]) |*a| {
                a.* = m.mlx_array_new();
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(a, &[_]c_int{@intCast(bytes / 4)}, 1, .float32, st));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(a.*));
            }
            for (arrs[0..n]) |a| _ = m.mlx_array_free(a);
        }
    }.run;

    // A layer's buffers stay for the next layer.
    try churn(2, 1 << 20, gs);
    const before = cached();
    try std.testing.expect(before >= 2 << 20);
    _ = m.mlx_clear_cache();
    try std.testing.expectEqual(before, cached());
    // Twice the floor, freed without a synchronize: a dropped model does not stay.
    const floor = m.clearCacheFloor((try m.getContext()).holdContext().budgetBytes());
    try churn(8, floor / 4, gs);
    try std.testing.expect(cached() > floor);
    _ = m.mlx_clear_cache();
    try std.testing.expect(cached() <= floor);
    // Synchronized: everything goes, as on stock MLX.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    _ = m.mlx_clear_cache();
    try std.testing.expectEqual(@as(usize, 0), cached());

    // Synchronized, then new work that is still in the open command buffer: that is the middle of work again.
    const small = [_]c_int{64};
    var x = m.mlx_array_new();
    defer _ = m.mlx_array_free(x);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&x, &small, 1, .float32, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(x));
    try churn(2, 1 << 20, gs);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const submitted = m.streamSubmittedEpochForTest();
    var y = m.mlx_array_new();
    defer _ = m.mlx_array_free(y);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&y, x, x, gs));
    try std.testing.expectEqual(submitted, m.streamSubmittedEpochForTest());
    _ = m.mlx_clear_cache();
    try std.testing.expect(cached() >= 2 << 20);
}

test "gpu: calls after a mlx_clear_cache keep their arrays, results and later clears" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x1304_0001 });
    defer case.deinit();
    const N: usize = 256 * 1024; // 1 MiB of f32
    var vals: [N]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @floatFromInt(i % 4096);

    const Clear = enum { in_open_work, after_eval, after_synchronize };
    const kept = (try case.mlxInput("kept", .float32, &.{@intCast(N)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &vals } })).mlx_arr.?;
    var x = m.mlx_array_new();
    defer _ = m.mlx_array_free(x);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_set(&x, kept));

    // Six layers. Each frees its input, reuses cached buffers, and is followed by a clear.
    for ([_]Clear{ .in_open_work, .after_eval, .after_synchronize, .in_open_work, .after_eval, .after_synchronize }, 0..) |clear, layer| {
        errdefer std.debug.print("layer {d}, clear {t}\n", .{ layer, clear });
        for (0..4) |_| try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&x, x, kept, gs));
        switch (clear) {
            .in_open_work => {},
            .after_eval => try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(x)),
            .after_synchronize => try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs)),
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_clear_cache());
        var cached: usize = 0;
        _ = m.mlx_get_cache_memory(&cached);
        // A synchronize empties the cache, whatever clears came before it.
        if (clear == .after_synchronize) try std.testing.expectEqual(@as(usize, 0), cached);
    }
    const got = m.mlx_array_data_float32(x).?[0..N];
    for (got, vals) |g, v| try std.testing.expectEqual(v * 25.0, g);
    try std.testing.expectEqualSlices(f32, &vals, m.mlx_array_data_float32(kept).?[0..N]);
    try case.finish();
}

test "gpu: Option 0 host-writable staging (mlx_empty + mlx_array_data_raw parallel scatter, warm reuse, R1 active memory)" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4b06 });
    defer case.deinit();

    const N: usize = 16384; // 64 KiB f32 tensor
    const sh = [_]c_int{@intCast(N)};

    // Keep an in-flight Metal workload touching a same-size pooled tensor.
    const ones_data = try std.testing.allocator.alloc(f32, N);
    defer std.testing.allocator.free(ones_data);
    @memset(ones_data, 2.0);
    const a = (try case.mlxInput("a", .float32, &.{@intCast(N)}, .{ .set = .{ .literal_f32 = ones_data } })).mlx_arr.?;
    var in_flight = m.mlx_array_new();
    defer _ = m.mlx_array_free(in_flight);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&in_flight, a, a, gs));

    // R1 active memory check around Option 0 `mlx_empty` + `mlx_array_data_raw` parallel CPU scatter.
    var mem_before: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&mem_before));
    var host_arr = m.mlx_array_new();
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_empty(&host_arr, &sh, 1, .float32, gs));
    var mem_after_alloc: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&mem_after_alloc));
    try std.testing.expect(mem_after_alloc >= mem_before + N * @sizeOf(f32));

    const raw_ptr = m.mlx_array_data_raw(host_arr) orelse return error.TestUnexpectedResult;
    const dst_f32: [*]f32 = @ptrCast(@alignCast(raw_ptr));

    const Scatter = struct {
        fn run(ptr: [*]f32, start: usize, end: usize) void {
            for (start..end) |i| ptr[i] = @floatFromInt(i % 251);
        }
    };
    var workers: [4]std.Thread = undefined;
    const chunk = N / 4;
    for (0..4) |w| {
        workers[w] = try std.Thread.spawn(.{}, Scatter.run, .{ dst_f32, w * chunk, (w + 1) * chunk });
    }
    for (&workers) |t| t.join();

    // Consumer GPU op reads the scattered tensor; verify bit-exact 0-ULP output and in-flight op integrity.
    var sum = m.mlx_array_new();
    defer _ = m.mlx_array_free(sum);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&sum, host_arr, a, gs));
    const sum_ptr = m.mlx_array_data_float32(sum).?;
    const inf_ptr = m.mlx_array_data_float32(in_flight).?;
    for (0..N) |i| {
        try std.testing.expectEqual(@as(f32, 4.0), inf_ptr[i]);
        try std.testing.expectEqual(@as(f32, @floatFromInt(i % 251)) + 2.0, sum_ptr[i]);
    }

    // Free host_arr (returns slab to bucket) and confirm R1 active memory drops by >= N * 4 bytes.
    var mem_before_free: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&mem_before_free));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_free(host_arr));
    var mem_after_free: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&mem_after_free));
    try std.testing.expect(mem_after_free + N * @sizeOf(f32) <= mem_before_free);

    // Warm reuse + unspecified contents overwrite contract (R7): acquire again, overwrite every byte,
    // and assert 0-ULP bit-exact GPU consumer output.
    var warm_arr = m.mlx_array_new();
    defer _ = m.mlx_array_free(warm_arr);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_empty(&warm_arr, &sh, 1, .float32, gs));
    const warm_raw = m.mlx_array_data_raw(warm_arr) orelse return error.TestUnexpectedResult;
    const warm_f32: [*]f32 = @ptrCast(@alignCast(warm_raw));
    for (0..N) |i| warm_f32[i] = 9.5;
    var warm_sum = m.mlx_array_new();
    defer _ = m.mlx_array_free(warm_sum);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&warm_sum, warm_arr, a, gs));
    const ws_ptr = m.mlx_array_data_float32(warm_sum).?;
    for (0..N) |i| try std.testing.expectEqual(@as(f32, 11.5), ws_ptr[i]);
    try case.finish();
}

fn expectLayout(arr: qs.mlx.mlx_array, shape: []const c_int, strides: []const usize) !void {
    const m = qs.mlx;
    try std.testing.expectEqual(shape.len, m.mlx_array_ndim(arr));
    try std.testing.expectEqualSlices(c_int, shape, m.mlx_array_shape(arr)[0..shape.len]);
    try std.testing.expectEqualSlices(usize, strides, m.mlx_array_strides(arr)[0..strides.len]);
}

test "gpu: expand_dims_axes and squeeze_axes refuse what stock refuses and give stock's view strides" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4b07 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .U1 = 1, .U2 = 1 }, .{ .one = &.{ .U1, .U2 }, .equal = &.{.{ .U1, .U2 }} });

    const host = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const x = (try case.mlxInput("x", .float32, &.{ 2, 3 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &host } })).mlx_arr.?;
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);

    // Stock normalizes each axis against the result's rank and gives each new axis stride 1.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_expand_dims_axes(&out, x, &[_]c_int{ 2, -4 }, 2, s));
    try expectLayout(out, &.{ 1, 2, 1, 3 }, &.{ 1, 3, 1, 1 });
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_expand_dims(&out, x, -1, s));
    try expectLayout(out, &.{ 2, 3, 1 }, &.{ 3, 1, 1 });
    // An axis out of range for the result's rank, and two axes that name one position.
    try std.testing.expect(m.mlx_expand_dims_axes(&out, x, &[_]c_int{3}, 1, s) != 0);
    try std.testing.expect(m.mlx_expand_dims_axes(&out, x, &[_]c_int{-4}, 1, s) != 0);
    try std.testing.expect(m.mlx_expand_dims_axes(&out, x, &[_]c_int{ 1, -3 }, 2, s) != 0);
    try std.testing.expect(m.mlx_expand_dims(&out, x, 3, s) != 0);
    // Quicksilver stores at most 8 dimensions; stock has no limit.
    try std.testing.expect(m.mlx_expand_dims_axes(&out, x, &[_]c_int{ 0, 1, 2, 3, 4, 5, 6 }, 7, s) != 0);

    const y = (try case.mlxInput("y", .float32, &.{ 1, 2, 1, 3 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &host } })).mlx_arr.?;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_squeeze_axes(&out, y, &[_]c_int{ -2, 0 }, 2, s));
    try expectLayout(out, &.{ 2, 3 }, &.{ 3, 1 });
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_squeeze_axis(&out, y, 2, s));
    try expectLayout(out, &.{ 1, 2, 3 }, &.{ 6, 3, 1 });
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_squeeze(&out, y, s));
    try expectLayout(out, &.{ 2, 3 }, &.{ 3, 1 });
    // An axis whose size is not 1, axes out of range, one axis twice, any axis of a 0-d array.
    try std.testing.expect(m.mlx_squeeze_axes(&out, y, &[_]c_int{1}, 1, s) != 0);
    try std.testing.expect(m.mlx_squeeze_axis(&out, y, 4, s) != 0);
    try std.testing.expect(m.mlx_squeeze_axis(&out, y, -5, s) != 0);
    try std.testing.expect(m.mlx_squeeze_axes(&out, y, &[_]c_int{ 0, -4 }, 2, s) != 0);
    const scalar = (try case.mlxScalar("scalar", .float32, .{ .literal_f32 = &.{host[0]} })).mlx_arr.?;
    try std.testing.expect(m.mlx_squeeze_axis(&out, scalar, 0, s) != 0);
    try case.finish();
}

// A refusal that reports its reason: rc nonzero and a message for the error handler. The latch is
// cleared first, so a bare -1 leaves no message and fails this check.
fn expectReported(call: anytype, args: anytype) !void {
    var buf: [512]u8 = undefined;
    _ = qs.mlx.takeError(&buf);
    try std.testing.expect(@call(.auto, call, args) != 0);
    try std.testing.expect(qs.mlx.takeError(&buf) != null);
}

test "gpu: broadcast_arrays refuses shapes that do not broadcast and gives stock's view strides" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4b08 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .U = 1 }, .{ .one = &.{.U} });

    const host = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const col = (try case.mlxInput("col", .float32, &.{ 2, 1 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = host[0..2] } })).mlx_arr.?;
    const row = (try case.mlxInput("row", .float32, &.{ 1, 3 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = host[0..3] } })).mlx_arr.?;
    const wide = (try case.mlxInput("wide", .float32, &.{ 2, 3 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &host } })).mlx_arr.?;
    const four = (try case.mlxInput("four", .float32, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = host[0..4] } })).mlx_arr.?;

    const pair = m.mlx_vector_array_new_data(&[_]m.mlx_array{ col, row }, 2);
    defer _ = m.mlx_vector_array_free(pair);
    var outs = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(outs);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_broadcast_arrays(&outs, pair, s));
    try std.testing.expectEqual(@as(usize, 2), m.mlx_vector_array_size(outs));
    var got = m.mlx_array_new();
    defer _ = m.mlx_array_free(got);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&got, outs, 0));
    try expectLayout(got, &.{ 2, 3 }, &.{ 1, 0 });
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&got, outs, 1));
    try expectLayout(got, &.{ 2, 3 }, &.{ 0, 1 });

    // Stock gives every size-1 input axis stride 0 in a broadcast, also where the result's axis is 1.
    // An input already of the target shape keeps its strides, and an empty result is row-major.
    var view = m.mlx_array_new();
    defer _ = m.mlx_array_free(view);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_broadcast_to(&view, row, &[_]c_int{ 2, 1, 3 }, 3, s));
    try expectLayout(view, &.{ 2, 1, 3 }, &.{ 0, 0, 1 });
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_broadcast_to(&view, row, &[_]c_int{ 1, 3 }, 2, s));
    try expectLayout(view, &.{ 1, 3 }, &.{ 3, 1 });
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_broadcast_to(&view, col, &[_]c_int{ 2, 0 }, 2, s));
    try expectLayout(view, &.{ 2, 0 }, &.{ 0, 1 });

    // (2,3) and (4) do not broadcast; neither does (4) into (2,3).
    const bad = m.mlx_vector_array_new_data(&[_]m.mlx_array{ wide, row, four }, 3);
    defer _ = m.mlx_vector_array_free(bad);
    try expectReported(m.mlx_broadcast_arrays, .{ &outs, bad, s });
    try expectReported(m.mlx_broadcast_to, .{ &view, four, &[_]c_int{ 2, 3 }, 2, s });
    // A negative dimension, fewer dimensions than the input, an empty input, an empty vector handle.
    try expectReported(m.mlx_broadcast_to, .{ &view, row, &[_]c_int{ -1, 3 }, 2, s });
    try expectReported(m.mlx_broadcast_to, .{ &view, wide, &[_]c_int{3}, 1, s });
    const empty = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty);
    try expectReported(m.mlx_broadcast_to, .{ &view, empty, &[_]c_int{ 2, 3 }, 2, s });
    const with_empty = m.mlx_vector_array_new_data(&[_]m.mlx_array{ col, empty }, 2);
    defer _ = m.mlx_vector_array_free(with_empty);
    try expectReported(m.mlx_broadcast_arrays, .{ &outs, with_empty, s });
    try expectReported(m.mlx_broadcast_arrays, .{ &outs, m.mlx_vector_array{ .ctx = null }, s });

    // No inputs give no outputs; one input is returned as it is.
    const none = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(none);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_broadcast_arrays(&outs, none, s));
    try std.testing.expectEqual(@as(usize, 0), m.mlx_vector_array_size(outs));
    const one = m.mlx_vector_array_new_value(col);
    defer _ = m.mlx_vector_array_free(one);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_broadcast_arrays(&outs, one, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&got, outs, 0));
    try expectLayout(got, &.{ 2, 1 }, &.{ 1, 1 });
    try case.finish();
}

test "gpu: mlx_array_tostring prints as stock's formatter does and refuses an empty handle" {
    const m = qs.mlx;
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4b09 });
    defer case.deinit();

    var text = m.mlx_string_new();
    defer _ = m.mlx_string_free(text);
    const ints = [_]i32{ 1, -2, 30, 4 };
    const x = (try case.mlxInput("x", .int32, &.{ 2, 2 }, .{ .set = .{ .literal_i32 = &ints } })).mlx_arr.?;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_tostring(&text, x));
    try std.testing.expectEqualStrings("array([[1, -2],\n       [30, 4]], dtype=int32)", std.mem.span(m.mlx_string_data(text)));
    const b = (try case.mlxScalar("b", .bool_, .{ .literal_bool = &.{true} })).mlx_arr.?;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_tostring(&text, b));
    try std.testing.expectEqualStrings("array(true, dtype=bool)", std.mem.span(m.mlx_string_data(text)));
    const empty = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty);
    try std.testing.expect(m.mlx_array_tostring(&text, empty) != 0);
    try case.finish();

    // Stock's text for each value (the stock wheel's repr): "%.6g", ties to even on the exact value.
    const cases = [_]struct { f32, []const u8 }{
        .{ 0.1, "0.1" },
        .{ -0.0, "-0" },
        .{ 1e-5, "1e-05" },
        .{ 1e7, "1e+07" },
        .{ 1234565, "1.23456e+06" },
        .{ 1234575, "1.23458e+06" },
        .{ 999999.5, "1e+06" },
        .{ 65520, "65520" },
        .{ 1e-40, "9.99995e-41" },
        .{ 1e-45, "1.4013e-45" },
        .{ 1e-4, "0.0001" },
        .{ 3.140625, "3.14062" },
        .{ 123456, "123456" },
        .{ 1.0 / 3.0, "0.333333" },
        .{ 123456789.0, "1.23457e+08" },
        .{ 3.4028235e38, "3.40282e+38" },
        .{ -1e-7, "-1e-07" },
        .{ 1.00390625, "1.00391" },
        .{ std.math.inf(f32), "inf" },
        .{ -std.math.inf(f32), "-inf" },
        .{ std.math.nan(f32), "nan" },
        .{ -std.math.nan(f32), "nan" },
    };
    for (cases) |c| {
        var buf: [32]u8 = undefined;
        try std.testing.expectEqualStrings(c[1], m.array_format.formatFloat(&buf, c[0]));
    }
}

test "gpu: mlx_set_default_stream sets the default stream of the stream's device" {
    const m = qs.mlx;
    const cpu_dev = m.mlx_device_new_type(.cpu, 0);
    const gpu_dev = m.mlx_device_new_type(.gpu, 0);
    const cpu = m.mlx_default_cpu_stream_new();
    const gpu = m.mlx_default_gpu_stream_new();
    var got = m.mlx_stream_new();
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_set_default_stream(cpu));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_default_stream(&got, cpu_dev));
    try std.testing.expect(m.mlx_stream_equal(got, cpu));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_default_stream(&got, gpu_dev));
    try std.testing.expect(m.mlx_stream_equal(got, gpu));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_set_default_stream(gpu));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_default_stream(&got, gpu_dev));
    try std.testing.expect(m.mlx_stream_equal(got, gpu));
    // An empty handle and a handle that is not one of Quicksilver's streams.
    var other: u8 = 0;
    try std.testing.expect(m.mlx_set_default_stream(.{ .ctx = null }) != 0);
    try std.testing.expect(m.mlx_set_default_stream(.{ .ctx = @ptrCast(&other) }) != 0);
}

test "gpu: #1468 a new stream and each thread's default stream have their own identity" {
    const m = qs.mlx;
    const ok = std.testing.expectEqual;
    const dev = m.mlx_device_new_type(.gpu, 0);
    const main_default = m.mlx_default_gpu_stream_new();
    const fresh = m.mlx_stream_new_device(dev);
    try std.testing.expect(!m.mlx_stream_equal(fresh, main_default));
    try std.testing.expect(!m.mlx_stream_equal(fresh, m.mlx_stream_new_device(dev)));
    var index: c_int = -1;
    try ok(@as(c_int, 0), m.mlx_stream_get_index(&index, fresh));
    var str = m.mlx_string_new();
    defer _ = m.mlx_string_free(str);
    try ok(@as(c_int, 0), m.mlx_stream_tostring(&str, fresh));
    var buf: [48]u8 = undefined;
    try std.testing.expectEqualStrings(try std.fmt.bufPrint(&buf, "Stream(Device(gpu, 0), {d})", .{index}), std.mem.span(m.mlx_string_data(str)));

    const tls = m.mlx_stream_thread_local_new(dev);
    const Seen = struct {
        default: m.mlx_stream = .{ .ctx = null },
        own: [2]m.mlx_stream = @splat(.{ .ctx = null }),
        got: m.mlx_stream = .{ .ctx = null },
        sum: f32 = 0,
        fn run(self: *@This(), t: m.mlx_stream_thread_local, set: m.mlx_stream) void {
            self.default = m.mlx_default_gpu_stream_new();
            for (&self.own) |*o| _ = m.mlx_stream_from_thread_local(o, t);
            _ = m.mlx_set_default_stream(set);
            self.got = m.mlx_default_gpu_stream_new();
            // Work on a stream of this thread runs like any other.
            const one = test_operands.mlxValues(&.{1.5}, &.{1}, .float32);
            defer _ = m.mlx_array_free(one);
            var y = m.mlx_array_new();
            defer _ = m.mlx_array_free(y);
            if (m.mlx_add(&y, one, one, self.own[0]) == 0) _ = m.mlx_array_item_float32(&self.sum, y);
        }
    };
    var seen: [2]Seen = @splat(.{});
    for (&seen) |*r| (try std.Thread.spawn(.{}, Seen.run, .{ r, tls, fresh })).join();
    for (seen) |r| {
        try std.testing.expect(!m.mlx_stream_equal(r.default, main_default));
        try std.testing.expect(m.mlx_stream_equal(r.own[0], r.own[1]));
        try std.testing.expect(!m.mlx_stream_equal(r.own[0], r.default));
        try std.testing.expect(m.mlx_stream_equal(r.got, fresh));
        try ok(@as(f32, 3.0), r.sum);
    }
    try std.testing.expect(!m.mlx_stream_equal(seen[0].default, seen[1].default));
    // Another thread's choice does not reach this one.
    try std.testing.expect(m.mlx_stream_equal(m.mlx_default_gpu_stream_new(), main_default));
}

test "gpu: #1514 KV caches get page-exact buffers through start, growth, leave, and pad; other arrays stay in the pool" {
    const m = qs.mlx;
    const s = m.gpuStream();
    const ok = std.testing.expectEqual;
    const page = 16 * 1024;
    const H = struct {
        fn exact(want_elems: usize, before: u64) !void {
            const held = m.kvAllocStats().kv_bytes - before;
            try std.testing.expectEqual(std.mem.alignForward(usize, want_elems * 2, page), held);
        }
        fn at(a: m.mlx_array, i: usize) !f32 {
            var f = m.mlx_array_new();
            defer _ = m.mlx_array_free(f);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&f, a, .float32, m.gpuStream()));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(f));
            return m.mlx_array_data_float32(f).?[i];
        }
        fn ints(vals: []const f32) !m.mlx_array {
            const f = test_operands.mlxValues(vals, &.{@intCast(vals.len)}, .float32);
            defer _ = m.mlx_array_free(f);
            var i = m.mlx_array_new();
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&i, f, .int32, m.gpuStream()));
            return i;
        }
        fn write(k: *m.mlx_array, rows: c_int, from: c_int, to: c_int, v: f32) !void {
            const one = test_operands.mlxValues(&.{v}, &.{}, .float32);
            defer _ = m.mlx_array_free(one);
            var upd = m.mlx_array_new();
            defer _ = m.mlx_array_free(upd);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&upd, &[_]c_int{ rows, 8, to - from, 128 }, 4, one, .float16, m.gpuStream()));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(k, k.*, upd, &[_]c_int{ 0, 0, from, 0 }, 4, &[_]c_int{ rows, 8, to, 128 }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, m.gpuStream()));
        }
    };
    const start = m.kvAllocStats();

    // `born`: the first chunk is written into fresh zeros.
    var k = m.mlx_array_new();
    defer _ = m.mlx_array_free(k);
    try ok(@as(c_int, 0), m.mlx_zeros(&k, &[_]c_int{ 3, 8, 2048, 128 }, 4, .float16, s));
    try H.write(&k, 3, 0, 2000, 2);
    try ok(@as(f32, 2), try H.at(k, 0));
    try H.exact(3 * 8 * 2048 * 128, start.kv_bytes);

    // `grow`: one step past a power of two, where the pool class is 1.5x.
    {
        var more = m.mlx_array_new();
        defer _ = m.mlx_array_free(more);
        try ok(@as(c_int, 0), m.mlx_zeros(&more, &[_]c_int{ 3, 8, 256, 128 }, 4, .float16, s));
        const v = m.mlx_vector_array_new_data(&[_]m.mlx_array{ k, more }, 2);
        defer _ = m.mlx_vector_array_free(v);
        try ok(@as(c_int, 0), m.mlx_concatenate_axis(&k, v, 2, s));
    }
    try H.write(&k, 3, 2048, 2049, 3);
    try ok(@as(f32, 2), try H.at(k, 0));
    try ok(@as(f32, 3), try H.at(k, 2048 * 128));
    try H.exact(3 * 8 * 2304 * 128, start.kv_bytes);
    try ok(start.n_grow + 1, m.kvAllocStats().n_grow);

    // A read inside the rows is attention, not a cache.
    {
        const pick = try H.ints(&.{ 0, 1, 2, 3, 4, 5, 6, 7 });
        defer _ = m.mlx_array_free(pick);
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);
        try ok(@as(c_int, 0), m.mlx_take_axis(&y, k, pick, 1, s));
        try ok(@as(c_int, 0), m.mlx_array_eval(y));
        try H.exact(3 * 8 * 2304 * 128, start.kv_bytes);
    }

    // A copy of the filled prefix or of one head is a temporary.
    for ([_][4]c_int{ .{ 3, 8, 2050, 128 }, .{ 3, 1, 2304, 128 } }) |stop| {
        var part = m.mlx_array_new();
        defer _ = m.mlx_array_free(part);
        try ok(@as(c_int, 0), m.mlx_slice(&part, k, &[_]c_int{ 0, 0, 0, 0 }, 4, &stop, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        var flat = m.mlx_array_new();
        defer _ = m.mlx_array_free(flat);
        try ok(@as(c_int, 0), m.mlx_contiguous(&flat, part, false, s));
        var copy = m.mlx_array_new();
        defer _ = m.mlx_array_free(copy);
        try ok(@as(c_int, 0), m.mlx_copy(&copy, part, s));
        try ok(@as(c_int, 0), m.mlx_array_eval(flat));
        try H.exact(3 * 8 * 2304 * 128, start.kv_bytes);
    }

    // `rows`: one of three requests leaves, while a write still waits because another handle holds the cache.
    {
        var held = m.mlx_array_new();
        defer _ = m.mlx_array_free(held);
        try ok(@as(c_int, 0), m.mlx_array_set(&held, k));
        try H.write(&k, 3, 2049, 2050, 4);
        const stay = try H.ints(&.{ 0, 2 });
        defer _ = m.mlx_array_free(stay);
        try ok(@as(c_int, 0), m.mlx_take_axis(&k, k, stay, 0, s));
    }
    try ok(@as(f32, 3), try H.at(k, (8 * 2304 + 2048) * 128));
    try ok(@as(f32, 4), try H.at(k, (8 * 2304 + 2049) * 128));
    try H.exact(2 * 8 * 2304 * 128, start.kv_bytes);

    // `pad`: a longer request joins.
    {
        const zero = test_operands.mlxValues(&.{0}, &.{}, .float32);
        defer _ = m.mlx_array_free(zero);
        try ok(@as(c_int, 0), m.mlx_pad(&k, k, &[_]c_int{2}, 1, &[_]c_int{256}, 1, &[_]c_int{0}, 1, zero, "constant", s));
    }
    try ok(@as(f32, 2), try H.at(k, 256 * 128));
    try H.exact(2 * 8 * 2560 * 128, start.kv_bytes);

    // Two arrays of the explicit API joined are KV too, not weights, which skip the wait for memory.
    {
        var part: [2]m.mlx_array = .{ m.mlx_array_new(), m.mlx_array_new() };
        defer for (part) |p| {
            _ = m.mlx_array_free(p);
        };
        for (&part) |*p| try ok(@as(c_int, 0), m.qs_mlx_empty_exact(p, &[_]c_int{ 1, 8, 1024, 128 }, 4, .float16));
        const v = m.mlx_vector_array_new_data(&part, 2);
        defer _ = m.mlx_vector_array_free(v);
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);
        try ok(@as(c_int, 0), m.mlx_concatenate_axis(&y, v, 0, s));
        try std.testing.expect(m.arrayIsExact(y));
    }

    // Everything goes back, and an ordinary large result is counted as pool memory with its waste.
    try ok(@as(c_int, 0), m.mlx_array_set(&k, m.mlx_array_new()));
    try ok(start.kv_bytes, m.kvAllocStats().kv_bytes);
    const large = m.kvAllocStats();
    var one = m.mlx_array_new();
    try ok(@as(c_int, 0), m.mlx_ones(&one, &[_]c_int{ 1025, 1024 }, 2, .float16, s));
    var two = m.mlx_array_new();
    try ok(@as(c_int, 0), m.mlx_add(&two, one, one, s));
    _ = m.mlx_array_free(one);
    try ok(@as(c_int, 0), m.mlx_array_eval(two));
    try ok(large.kv_bytes, m.kvAllocStats().kv_bytes);
    try std.testing.expect(m.kvAllocStats().large_waste > large.large_waste);
    _ = m.mlx_array_free(two);
}

test "gpu: #1514 a compiled function starts and grows a KV cache in page-exact buffers, a captured zero array included" {
    const m = qs.mlx;
    const ok = std.testing.expectEqual;
    const s = m.gpuStream();
    const chunk = [_]c_int{ 1, 8, 2048, 128 };
    // The captured array stays zeros: writing into it makes a new array.
    var captured = m.mlx_array_new();
    defer _ = m.mlx_array_free(captured);
    try ok(@as(c_int, 0), m.mlx_zeros(&captured, &chunk, 4, .float16, s));
    const f = struct {
        // Outputs: a cache started in new zeros, one started in the captured zeros, and the first one grown.
        fn call(res: *m.mlx_vector_array, inp: m.mlx_vector_array, raw: ?*anyopaque) callconv(.c) c_int {
            const zeros: *const m.mlx_array = @ptrCast(@alignCast(raw.?));
            const st = m.gpuStream();
            var a: [6]m.mlx_array = undefined;
            for (&a) |*v| v.* = m.mlx_array_new();
            defer for (a) |v| {
                _ = m.mlx_array_free(v);
            };
            const from = [_]c_int{ 0, 0, 0, 0 };
            const to = [_]c_int{ 1, 8, 2, 128 };
            const step = [_]c_int{ 1, 1, 1, 1 };
            if (m.mlx_vector_array_get(&a[0], inp, 0) != 0) return -1;
            if (m.mlx_zeros(&a[1], &chunk, 4, .float16, st) != 0) return -1;
            if (m.mlx_slice_update(&a[2], a[1], a[0], &from, 4, &to, 4, &step, 4, st) != 0) return -1;
            if (m.mlx_slice_update(&a[3], zeros.*, a[0], &from, 4, &to, 4, &step, 4, st) != 0) return -1;
            if (m.mlx_zeros(&a[4], &[_]c_int{ 1, 8, 256, 128 }, 4, .float16, st) != 0) return -1;
            const both = m.mlx_vector_array_new_data(&[_]m.mlx_array{ a[2], a[4] }, 2);
            defer _ = m.mlx_vector_array_free(both);
            if (m.mlx_concatenate_axis(&a[5], both, 2, st) != 0) return -1;
            if (res.ctx != null) _ = m.mlx_vector_array_free(res.*);
            res.* = m.mlx_vector_array_new_data(&[_]m.mlx_array{ a[2], a[3], a[5] }, 3);
            return 0;
        }
    }.call;
    const eager = m.mlx_closure_new_func_payload(f, &captured, null);
    defer _ = m.mlx_closure_free(eager);
    var fun = m.mlx_closure{ .ctx = null };
    try ok(@as(c_int, 0), m.mlx_compile(&fun, eager, false));
    defer _ = m.mlx_closure_free(fun);
    for ([_]f32{ 3, 5 }) |v| {
        const one = test_operands.mlxValues(&.{v}, &.{}, .float32);
        defer _ = m.mlx_array_free(one);
        var x = m.mlx_array_new();
        defer _ = m.mlx_array_free(x);
        try ok(@as(c_int, 0), m.mlx_full(&x, &[_]c_int{ 1, 8, 2, 128 }, 4, one, .float16, s));
        const ins = m.mlx_vector_array_new_value(x);
        defer _ = m.mlx_vector_array_free(ins);
        const before = m.kvAllocStats();
        var outs = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(outs);
        try ok(@as(c_int, 0), m.mlx_closure_apply(&outs, fun, ins));
        try ok(@as(c_int, 0), m.mlx_eval(outs));
        try ok(before.n_born + 2, m.kvAllocStats().n_born);
        try ok(before.n_grow + 1, m.kvAllocStats().n_grow);
        for (0..3) |i| {
            var y = m.mlx_array_new();
            defer _ = m.mlx_array_free(y);
            try ok(@as(c_int, 0), m.mlx_vector_array_get(&y, outs, i));
            try std.testing.expect(m.arrayIsExact(y));
            var y32 = m.mlx_array_new();
            defer _ = m.mlx_array_free(y32);
            try ok(@as(c_int, 0), m.mlx_astype(&y32, y, .float32, s));
            try ok(@as(c_int, 0), m.mlx_array_eval(y32));
            const got = m.mlx_array_data_float32(y32) orelse return error.NoData;
            try ok(v, got[0]);
            try ok(@as(f32, 0), got[2 * 128]);
        }
        try std.testing.expect(!m.arrayIsExact(captured));
    }
}

test "gpu: #1514 exact owner (1) empty slice update keeps KV array exact" {
    const m = qs.mlx;
    const s = m.gpuStream();
    const ok = std.testing.expectEqual;
    const shape = [_]c_int{ 1, 8, 1024, 128 }; // 2 MiB in f16 (>= 1 MiB)
    var kv = m.mlx_array_new();
    defer _ = m.mlx_array_free(kv);
    try ok(@as(c_int, 0), m.qs_mlx_empty_exact(&kv, &shape, 4, .float16));
    try std.testing.expect(m.arrayIsExact(kv));

    var empty_upd = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty_upd);
    try ok(@as(c_int, 0), m.mlx_zeros(&empty_upd, &[_]c_int{ 1, 8, 0, 128 }, 4, .float16, s));

    const before = m.kvAllocStats();
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try ok(@as(c_int, 0), m.mlx_slice_update(
        &out,
        kv,
        empty_upd,
        &[_]c_int{ 0, 0, 16, 0 },
        4,
        &[_]c_int{ 1, 8, 16, 128 },
        4,
        &[_]c_int{ 1, 1, 1, 1 },
        4,
        s,
    ));
    try ok(@as(c_int, 0), m.mlx_array_eval(out));
    try std.testing.expect(m.arrayIsExact(out));
    try ok(before.n_copy + 1, m.kvAllocStats().n_copy);
}

test "gpu: #1514 exact owner (2) slice_update add/max/min/prod and dynamic keep KV array exact" {
    const m = qs.mlx;
    const s = m.gpuStream();
    const ok = std.testing.expectEqual;
    const shape = [_]c_int{ 1, 8, 1024, 128 }; // 2 MiB in f16 (>= 1 MiB)
    var kv = m.mlx_array_new();
    defer _ = m.mlx_array_free(kv);
    try ok(@as(c_int, 0), m.qs_mlx_empty_exact(&kv, &shape, 4, .float16));
    try std.testing.expect(m.arrayIsExact(kv));

    const one = test_operands.mlxValues(&.{1.0}, &.{}, .float32);
    defer _ = m.mlx_array_free(one);
    var upd = m.mlx_array_new();
    defer _ = m.mlx_array_free(upd);
    try ok(@as(c_int, 0), m.mlx_full(&upd, &[_]c_int{ 1, 8, 4, 128 }, 4, one, .float16, s));
    var empty_upd = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty_upd);
    try ok(@as(c_int, 0), m.mlx_zeros(&empty_upd, &[_]c_int{ 1, 8, 0, 128 }, 4, .float16, s));

    const start = [_]c_int{ 0, 0, 0, 0 };
    const stop = [_]c_int{ 1, 8, 4, 128 };
    const stop_empty = [_]c_int{ 1, 8, 0, 128 };
    const step = [_]c_int{ 1, 1, 1, 1 };

    // Empty slice_update_add + non-empty add/max/min/prod
    {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try ok(@as(c_int, 0), m.mlx_slice_update_add(&out, kv, empty_upd, &start, 4, &stop_empty, 4, &step, 4, s));
        try ok(@as(c_int, 0), m.mlx_array_eval(out));
        try std.testing.expect(m.arrayIsExact(out));
    }
    const ops = [_]*const @TypeOf(m.mlx_slice_update_add){
        &m.mlx_slice_update_add,
        &m.mlx_slice_update_max,
        &m.mlx_slice_update_min,
        &m.mlx_slice_update_prod,
    };
    for (ops) |op_fn| {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try ok(@as(c_int, 0), op_fn(&out, kv, upd, &start, 4, &stop, 4, &step, 4, s));
        try ok(@as(c_int, 0), m.mlx_array_eval(out));
        try std.testing.expect(m.arrayIsExact(out));
    }
    // Dynamic slice update
    {
        const st_f = test_operands.mlxValues(&.{0.0}, &.{1}, .float32);
        defer _ = m.mlx_array_free(st_f);
        var st_i = m.mlx_array_new();
        defer _ = m.mlx_array_free(st_i);
        try ok(@as(c_int, 0), m.mlx_astype(&st_i, st_f, .int32, s));
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try ok(@as(c_int, 0), m.mlx_slice_update_dynamic(&out, kv, upd, st_i, &[_]c_int{2}, 1, s));
        try ok(@as(c_int, 0), m.mlx_array_eval(out));
        try std.testing.expect(m.arrayIsExact(out));
    }
}

test "gpu: #1514 exact owner (3) mixed-dtype concatenate keeps KV array exact" {
    const m = qs.mlx;
    const s = m.gpuStream();
    const ok = std.testing.expectEqual;
    var kv = m.mlx_array_new();
    defer _ = m.mlx_array_free(kv);
    try ok(@as(c_int, 0), m.qs_mlx_empty_exact(&kv, &[_]c_int{ 1, 8, 1024, 128 }, 4, .float16));
    try std.testing.expect(m.arrayIsExact(kv));

    const one = test_operands.mlxValues(&.{1.0}, &.{}, .float32);
    defer _ = m.mlx_array_free(one);
    var tail = m.mlx_array_new();
    defer _ = m.mlx_array_free(tail);
    try ok(@as(c_int, 0), m.mlx_full(&tail, &[_]c_int{ 1, 8, 64, 128 }, 4, one, .float32, s));
    try ok(@as(c_int, 0), m.mlx_array_eval(tail));

    const vec = m.mlx_vector_array_new_data(&[_]m.mlx_array{ kv, tail }, 2);
    defer _ = m.mlx_vector_array_free(vec);
    const before = m.kvAllocStats();
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try ok(@as(c_int, 0), m.mlx_concatenate_axis(&out, vec, 2, s));
    try ok(@as(c_int, 0), m.mlx_array_eval(out));
    try std.testing.expect(m.arrayIsExact(out));
    try ok(before.n_grow + 1, m.kvAllocStats().n_grow);
}

test "gpu: #1514 exact owner (4) concatenate of >256 inputs keeps KV array exact" {
    const m = qs.mlx;
    const s = m.gpuStream();
    const ok = std.testing.expectEqual;
    var kv = m.mlx_array_new();
    defer _ = m.mlx_array_free(kv);
    try ok(@as(c_int, 0), m.qs_mlx_empty_exact(&kv, &[_]c_int{ 1, 8, 1024, 128 }, 4, .float16));
    try std.testing.expect(m.arrayIsExact(kv));

    const one = test_operands.mlxValues(&.{1.0}, &.{}, .float32);
    defer _ = m.mlx_array_free(one);
    var tiny = m.mlx_array_new();
    defer _ = m.mlx_array_free(tiny);
    try ok(@as(c_int, 0), m.mlx_full(&tiny, &[_]c_int{ 1, 8, 1, 128 }, 4, one, .float16, s));
    try ok(@as(c_int, 0), m.mlx_array_eval(tiny));

    var inputs: [257]m.mlx_array = undefined;
    inputs[0] = kv;
    for (inputs[1..]) |*slot| slot.* = tiny;
    const vec = m.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = m.mlx_vector_array_free(vec);

    const before = m.kvAllocStats();
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try ok(@as(c_int, 0), m.mlx_concatenate_axis(&out, vec, 2, s));
    try ok(@as(c_int, 0), m.mlx_array_eval(out));
    try std.testing.expect(m.arrayIsExact(out));
    try ok(before.n_grow + 1, m.kvAllocStats().n_grow);
}

test "gpu: #1514 exact owner (5) pad with large non-scalar pad_value does not leak exactness to temp cast" {
    const m = qs.mlx;
    const s = m.gpuStream();
    const ok = std.testing.expectEqual;
    var kv = m.mlx_array_new();
    defer _ = m.mlx_array_free(kv);
    try ok(@as(c_int, 0), m.qs_mlx_empty_exact(&kv, &[_]c_int{ 1, 8, 1024, 128 }, 4, .float16));
    try std.testing.expect(m.arrayIsExact(kv));

    // >= 1 MiB non-scalar pad_value of different dtype (f32 -> f16 cast inside mlx_pad).
    const zero = test_operands.mlxValues(&.{0.0}, &.{}, .float32);
    defer _ = m.mlx_array_free(zero);
    var big_pad = m.mlx_array_new();
    defer _ = m.mlx_array_free(big_pad);
    try ok(@as(c_int, 0), m.mlx_full(&big_pad, &[_]c_int{ 1024, 512 }, 2, zero, .float32, s)); // 2 MiB f32 -> 1 MiB f16 cast
    try ok(@as(c_int, 0), m.mlx_array_eval(big_pad));

    const before = m.kvAllocStats();
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try ok(@as(c_int, 0), m.mlx_pad(&out, kv, &[_]c_int{2}, 1, &[_]c_int{64}, 1, &[_]c_int{0}, 1, big_pad, "constant", s));
    try ok(@as(c_int, 0), m.mlx_array_eval(out));
    try std.testing.expect(m.arrayIsExact(out));
    // Must count exactly 1 `.pad` allocation (the padded output), NOT 2 (the temp `pad_value` cast must stay pooled).
    try ok(before.n_pad + 1, m.kvAllocStats().n_pad);
}

test "gpu: #1514 an operation that writes a whole KV cache again gives it an exact buffer, custom kernels too" {
    const m = qs.mlx;
    const s = m.gpuStream();
    const ok = std.testing.expectEqual;
    // 1.06 MiB, for which the pool takes 1.5 MiB.
    const sh = [_]c_int{ 2, 8, 272, 128 };
    var kv = m.mlx_array_new();
    defer _ = m.mlx_array_free(kv);
    try ok(@as(c_int, 0), m.qs_mlx_empty_exact(&kv, &sh, 4, .float16));
    const names = [_][*:0]const u8{ "x", "y" };
    const in_names = m.mlx_vector_string_new_data(names[0..1].ptr, 1);
    defer _ = m.mlx_vector_string_free(in_names);
    const out_names = m.mlx_vector_string_new_data(names[1..2].ptr, 1);
    defer _ = m.mlx_vector_string_free(out_names);
    const kernel = m.mlx_fast_metal_kernel_new("qs_test_kv_rewrite_1514", in_names, out_names, "y[thread_position_in_grid.x] = x[thread_position_in_grid.x];", "", true, false);
    defer _ = m.mlx_fast_metal_kernel_free(kernel);
    const last = [_]c_int{ 2, 8, 271, 128 };
    const step = [_]c_int{ 1, 1, 1, 1 };
    const zero = [_]c_int{ 0, 0, 0, 0 };

    for (0..5) |i| {
        errdefer std.debug.print("case {d}\n", .{i});
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);
        switch (i) {
            // The roll that lines up the rows of a batch.
            0 => {
                var pos = m.mlx_array_new();
                defer _ = m.mlx_array_free(pos);
                try ok(@as(c_int, 0), m.mlx_arange(&pos, 0, 272, 1, .int32, s));
                try ok(@as(c_int, 0), m.mlx_reshape(&pos, pos, &[_]c_int{ 1, 1, 272, 1 }, 4, s));
                try ok(@as(c_int, 0), m.mlx_take_along_axis(&y, kv, pos, 2, s));
            },
            1 => {
                const cfg = m.mlx_fast_metal_kernel_config_new();
                defer _ = m.mlx_fast_metal_kernel_config_free(cfg);
                try ok(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sh, 4, .float16));
                try ok(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(cfg, 2 * 8 * 272 * 128, 1, 1));
                try ok(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
                const in = m.mlx_vector_array_new_value(kv);
                defer _ = m.mlx_vector_array_free(in);
                var res = m.mlx_vector_array_new();
                defer _ = m.mlx_vector_array_free(res);
                try ok(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&res, kernel, in, cfg, s));
                try ok(@as(c_int, 0), m.mlx_vector_array_get(&y, res, 0));
            },
            // Another dtype, a part of the cache, and a result of an array that is no cache stay in the pool.
            2 => try ok(@as(c_int, 0), m.mlx_astype(&y, kv, .float32, s)),
            3 => {
                var part = m.mlx_array_new();
                defer _ = m.mlx_array_free(part);
                try ok(@as(c_int, 0), m.mlx_slice(&part, kv, &zero, 4, &last, 4, &step, 4, s));
                try ok(@as(c_int, 0), m.mlx_abs(&y, part, s));
            },
            else => {
                var plain = m.mlx_array_new();
                defer _ = m.mlx_array_free(plain);
                try ok(@as(c_int, 0), m.mlx_ones(&plain, &sh, 4, .float16, s));
                try ok(@as(c_int, 0), m.mlx_abs(&y, plain, s));
            },
        }
        try ok(@as(c_int, 0), m.mlx_array_eval(y));
        try ok(i < 2, m.arrayIsExact(y));
    }
}

// Stock refuses this at the eval ("There is no Stream(gpu, N) in current thread."). Our streams accept every thread.
test "gpu: #1484 two threads that work on one stream at once both get right values" {
    const m = qs.mlx;
    const Worker = struct {
        fn run(s: m.mlx_stream, seed: f32, right: *usize) void {
            for (0..200) |i| {
                const v = seed + @as(f32, @floatFromInt(i));
                const x = test_operands.mlxValues(&.{ v, 2 * v, 3 * v }, &.{3}, .float32);
                defer _ = m.mlx_array_free(x);
                var y = m.mlx_array_new();
                defer _ = m.mlx_array_free(y);
                var z = m.mlx_array_new();
                defer _ = m.mlx_array_free(z);
                if (m.mlx_add(&y, x, x, s) != 0 or m.mlx_multiply(&z, y, x, s) != 0 or m.mlx_array_eval(z) != 0) return;
                const got = m.mlx_array_data_float32(z) orelse return;
                for (0..3) |j| {
                    const want = v * @as(f32, @floatFromInt(j + 1));
                    if (got[j] != 2 * want * want) return;
                }
                right.* += 1;
            }
        }
    };
    const s = m.mlx_stream_new_device(m.mlx_device_new_type(.gpu, 0));
    var right: [2]usize = @splat(0);
    const a = try std.Thread.spawn(.{}, Worker.run, .{ s, 1, &right[0] });
    const b = std.Thread.spawn(.{}, Worker.run, .{ s, 1000, &right[1] }) catch |e| {
        a.join();
        return e;
    };
    a.join();
    b.join();
    try std.testing.expectEqual([2]usize{ 200, 200 }, right);
}

test "gpu: mlx_save_safetensors + mlx_map_string_to_string roundtrip, key sort, padding, overwrite, and empty/zero-byte refusal" {
    const m = qs.mlx;
    {
        var clear_eb: [256]u8 = undefined;
        _ = m.takeError(&clear_eb);
    }
    defer {
        var clear_eb: [256]u8 = undefined;
        _ = m.takeError(&clear_eb);
    }
    defer m.shutdown();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const path_z = try std.fmt.allocPrintSentinel(std.testing.allocator, ".zig-cache/tmp/{s}/saved.safetensors", .{&tmp.sub_path}, 0);
    defer std.testing.allocator.free(path_z);

    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4b0a });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .U = 1 }, .{ .one = &.{.U} });

    const a_vals = [_]i32{42};
    const a_arr = (try case.mlxInput("a", .int32, &.{1}, .{ .set = .{ .literal_i32 = &a_vals } })).mlx_arr.?;

    const b_vals = [_]i32{ 10, -20 };
    const b_arr = (try case.mlxInput("b", .int32, &.{2}, .{ .set = .{ .literal_i32 = &b_vals } })).mlx_arr.?;

    const m_vals = [_]f32{9.5};
    const m_arr = (try case.mlxInput("m", .float32, &.{1}, .{ .set = .{ .literal_f32 = &m_vals } })).mlx_arr.?;

    const z_vals = [_]f32{ 1.25, -2.5, 3.75, 4.0, 5.5, -6.25 };
    const z_arr_data = (try case.mlxInput("z", .float32, &.{ 2, 3 }, .{ .set = .{ .literal_f32 = &z_vals } })).mlx_arr.?;

    // Insert 4 keys in unsorted order so hash-map iteration order differs from sorted order ("a", "b", "m", "z").
    const tmap = m.mlx_map_string_to_array_new();
    defer _ = m.mlx_map_string_to_array_free(tmap);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(tmap, "z", z_arr_data));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(tmap, "m", m_arr));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(tmap, "a", a_arr));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(tmap, "b", b_arr));

    // Exercise overwrite in `mlx_map_string_to_string_insert` ("old_value" -> "qs_test").
    const mmap = m.mlx_map_string_to_string_new();
    defer _ = m.mlx_map_string_to_string_free(mmap);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_string_insert(mmap, "format", "old_value"));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_string_insert(mmap, "format", "qs_test"));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_string_insert(mmap, "version", "1"));
    var got_val: [*:0]const u8 = undefined;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_string_get(&got_val, mmap, "format"));
    try std.testing.expectEqualStrings("qs_test", std.mem.span(got_val));

    try std.testing.expectEqual(@as(c_int, 0), m.mlx_save_safetensors(path_z.ptr, tmap, mmap));

    // Read raw file back and verify exact sorted header JSON, non-zero 0x20 padding to 8-byte alignment,
    // and exact payload bytes.
    const raw = try tmp.dir.readFileAlloc(std.testing.io, "saved.safetensors", std.testing.allocator, .limited(1024 * 1024));
    defer std.testing.allocator.free(raw);
    try std.testing.expect(raw.len >= 8);
    const hdr_len = std.mem.readInt(u64, raw[0..8], .little);
    try std.testing.expectEqual(@as(u64, 0), hdr_len & 7);
    const hdr_end: usize = @intCast(8 + hdr_len);
    const hdr_json = raw[8..hdr_end];
    const payload = raw[hdr_end..];
    const want_payload_len = @sizeOf(@TypeOf(a_vals)) + @sizeOf(@TypeOf(b_vals)) + @sizeOf(@TypeOf(m_vals)) + @sizeOf(@TypeOf(z_vals));
    try std.testing.expectEqual(@as(usize, want_payload_len), payload.len);

    const want_hdr =
        "{\"__metadata__\":{\"format\":\"qs_test\",\"version\":\"1\"}," ++
        "\"a\":{\"data_offsets\":[0,4],\"dtype\":\"I32\",\"shape\":[1]}," ++
        "\"b\":{\"data_offsets\":[4,12],\"dtype\":\"I32\",\"shape\":[2]}," ++
        "\"m\":{\"data_offsets\":[12,16],\"dtype\":\"F32\",\"shape\":[1]}," ++
        "\"z\":{\"data_offsets\":[16,40],\"dtype\":\"F32\",\"shape\":[2,3]}}";
    // Unpadded header is not a multiple of 8 (268 B -> 4 padding spaces to 272 B).
    try std.testing.expect((want_hdr.len & 7) != 0);
    const pad_len = hdr_json.len - want_hdr.len;
    try std.testing.expect(pad_len > 0 and pad_len < 8);
    try std.testing.expectEqualStrings(want_hdr, hdr_json[0..want_hdr.len]);
    for (hdr_json[want_hdr.len..]) |ch| {
        try std.testing.expectEqual(@as(u8, 0x20), ch);
    }

    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&a_vals), payload[0..4]);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&b_vals), payload[4..12]);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&m_vals), payload[12..16]);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&z_vals), payload[16..40]);

    // Zero-byte tensors are written as empty spans, equal offsets and no bytes, as stock's
    // safetensors.cpp does (its test_load.py round-trips (0,), (0,3), (3,0) and (2,0,4)), before
    // and after a tensor with bytes.
    {
        const zmap = m.mlx_map_string_to_array_new();
        defer _ = m.mlx_map_string_to_array_free(zmap);
        const shapes = [_][]const c_int{ &.{0}, &.{ 0, 3 }, &.{ 3, 0 }, &.{ 2, 0, 4 } };
        const names = [_][:0]const u8{ "a", "b", "d", "e" };
        for (shapes, names) |shp, name| {
            var z = m.mlx_array_new();
            defer _ = m.mlx_array_free(z);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&z, shp.ptr, shp.len, .float32, m.gpuStream()));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(zmap, name, z));
        }
        const c_vals = [_]f32{ 1.5, -2.0 };
        const c_arr = (try case.mlxInput("c", .float32, &.{2}, .{ .set = .{ .literal_f32 = &c_vals } })).mlx_arr.?;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(zmap, "c", c_arr));
        const zpath_z = try std.fmt.allocPrintSentinel(std.testing.allocator, ".zig-cache/tmp/{s}/empty.safetensors", .{&tmp.sub_path}, 0);
        defer std.testing.allocator.free(zpath_z);
        const zmeta = m.mlx_map_string_to_string_new();
        defer _ = m.mlx_map_string_to_string_free(zmeta);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_save_safetensors(zpath_z.ptr, zmap, zmeta));

        const zraw = try tmp.dir.readFileAlloc(std.testing.io, "empty.safetensors", std.testing.allocator, .limited(1024 * 1024));
        defer std.testing.allocator.free(zraw);
        const zhdr_end: usize = @intCast(8 + std.mem.readInt(u64, zraw[0..8], .little));
        const want_zhdr =
            "{\"__metadata__\":null," ++
            "\"a\":{\"data_offsets\":[0,0],\"dtype\":\"F32\",\"shape\":[0]}," ++
            "\"b\":{\"data_offsets\":[0,0],\"dtype\":\"F32\",\"shape\":[0,3]}," ++
            "\"c\":{\"data_offsets\":[0,8],\"dtype\":\"F32\",\"shape\":[2]}," ++
            "\"d\":{\"data_offsets\":[8,8],\"dtype\":\"F32\",\"shape\":[3,0]}," ++
            "\"e\":{\"data_offsets\":[8,8],\"dtype\":\"F32\",\"shape\":[2,0,4]}}";
        try std.testing.expectEqualStrings(want_zhdr, zraw[8..][0..want_zhdr.len]);
        for (zraw[8 + want_zhdr.len .. zhdr_end]) |ch| try std.testing.expectEqual(@as(u8, 0x20), ch);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&c_vals), zraw[zhdr_end..]);
    }

    // Verify uninitialized empty-storage array (`mlx_array_new()`) refusal (`InvalidArray`,
    // not `UnreadableBuffer`) and that no file is created.
    const uninit_arr = m.mlx_array_new();
    defer _ = m.mlx_array_free(uninit_arr);
    const emap = m.mlx_map_string_to_array_new();
    defer _ = m.mlx_map_string_to_array_free(emap);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(emap, "uninit", uninit_arr));
    const epath_z = try std.fmt.allocPrintSentinel(std.testing.allocator, ".zig-cache/tmp/{s}/uninit.safetensors", .{&tmp.sub_path}, 0);
    defer std.testing.allocator.free(epath_z);
    try std.testing.expectEqual(@as(c_int, 1), m.mlx_save_safetensors(epath_z.ptr, emap, mmap));
    {
        var ebuf: [128]u8 = undefined;
        try std.testing.expectEqualStrings("mlx_save_safetensors: InvalidArray", m.takeError(&ebuf) orelse "");
    }
    try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(std.testing.io, "uninit.safetensors", .{ .follow_symlinks = false }));
    try case.finish();
}

test "gpu: #397 mlx_fast_* optional array shape and bounds validation" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();

    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x3970_0001 });
    defer case.deinit();

    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);
    const rope_base = m.mlx_optional_float{ .value = 10000.0, .has_value = true };

    // ── 1. mlx_fast_rope & mlx_fast_rope_dynamic: optional freqs + dynamic offset ──
    const rd = try case.dimsAllow(.{ .B = 2, .H = 3, .S = 5, .D = 64, .U = 1 }, .{ .one = &.{.U} });
    const half_dims: i32 = @divExact(rd.D, 2);

    const x_f32 = try case.mlxInput("rope_x_f32", .float32, &.{ rd.B, rd.H, rd.S, rd.D }, .{ .layout = .packed_no_contract });
    const x_bf16 = try case.mlxInput("rope_x_bf16", .bfloat16, &.{ rd.B, rd.H, rd.S, rd.D }, .{ .layout = .packed_no_contract });
    const freqs_short1 = try case.mlxInput("freqs_1", .float32, &.{1}, .{ .layout = .packed_no_contract });
    const freqs_short31 = try case.mlxInput("freqs_31", .float32, &.{half_dims - 1}, .{ .layout = .packed_no_contract });
    const freqs_long33 = try case.mlxInput("freqs_33", .float32, &.{half_dims + 1}, .{ .layout = .packed_no_contract });
    const freqs_2d = try case.mlxInput("freqs_2d", .float32, &.{ 2, @divExact(half_dims, 2) }, .{ .layout = .packed_no_contract });
    const freqs_2d_col = try case.mlxInput("freqs_2d_col", .float32, &.{ half_dims, 1 }, .{ .layout = .packed_no_contract });
    var freqs_empty = m.mlx_array_new();
    defer _ = m.mlx_array_free(freqs_empty);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&freqs_empty, &[_]c_int{0}, 1, .float32, s));

    // Positive non-uniform valid freqs (1-D, len == dims/2).
    var valid_freqs_vals: [32]f32 = undefined;
    for (&valid_freqs_vals, 0..) |*v, i| v.* = 1.25 + @as(f32, @floatFromInt(i)) * 0.37;
    const freqs_ok = try case.mlxInput("freqs_ok", .float32, &.{half_dims}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = &valid_freqs_vals },
    });

    const off_ok_1 = try case.mlxInput("off_ok_1", .int32, &.{1}, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = &.{3} } });
    const off_ok_b = try case.mlxInput("off_ok_b", .int32, &.{rd.B}, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = &.{ 3, 7 } } });
    const off_2d = try case.mlxInput("off_2d", .int32, &.{ rd.B, 1 }, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = &.{ 3, 7 } } });
    const off_f32 = try case.mlxInput("off_f32", .float32, &.{1}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &.{3.0} } });
    const off_bad_len = try case.mlxInput("off_bad_len", .int32, &.{rd.B + 1}, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = &.{ 1, 2, 3 } } });

    const bad_freqs = [_]m.mlx_array{
        freqs_short1.mlx_arr.?,
        freqs_short31.mlx_arr.?,
        freqs_long33.mlx_arr.?,
        freqs_2d.mlx_arr.?,
        freqs_2d_col.mlx_arr.?,
        freqs_empty,
    };
    for ([_]m.mlx_array{ x_f32.mlx_arr.?, x_bf16.mlx_arr.? }) |x_arr| {
        for (bad_freqs) |bf| {
            var o1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(o1);
            try std.testing.expect(m.mlx_fast_rope(&o1, x_arr, rd.D, false, rope_base, 1.0, 3, bf, s) != 0);

            var o2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(o2);
            try std.testing.expect(m.mlx_fast_rope_dynamic(&o2, x_arr, rd.D, false, rope_base, 1.0, off_ok_1.mlx_arr.?, bf, s) != 0);
        }
    }

    // Dynamic offset shape/dtype checks (including empty S=0 input).
    var x_empty_s = m.mlx_array_new();
    defer _ = m.mlx_array_free(x_empty_s);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&x_empty_s, &[_]c_int{ rd.B, rd.H, 0, rd.D }, 4, .float32, s));
    for ([_]m.mlx_array{ off_2d.mlx_arr.?, off_f32.mlx_arr.?, off_bad_len.mlx_arr.? }) |bo| {
        var o = m.mlx_array_new();
        defer _ = m.mlx_array_free(o);
        try std.testing.expect(m.mlx_fast_rope_dynamic(&o, x_f32.mlx_arr.?, rd.D, false, rope_base, 1.0, bo, none, s) != 0);
    }
    {
        var o = m.mlx_array_new();
        defer _ = m.mlx_array_free(o);
        try std.testing.expect(m.mlx_fast_rope_dynamic(&o, x_empty_s, rd.D, false, rope_base, 1.0, off_bad_len.mlx_arr.?, none, s) != 0);
    }

    // Valid freqs control: verify every output element against host f64 reference (static + dynamic).
    {
        var out_s = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_s);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rope(&out_s, x_f32.mlx_arr.?, rd.D, false, rope_base, 1.0, 3, freqs_ok.mlx_arr.?, s));
        var out_d = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_d);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rope_dynamic(&out_d, x_f32.mlx_arr.?, rd.D, false, rope_base, 1.0, off_ok_b.mlx_arr.?, freqs_ok.mlx_arr.?, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));

        const x_vals = try x_f32.logical(f32);
        const got_s = m.mlx_array_data_float32(out_s).?[0..x_vals.len];
        const got_d = m.mlx_array_data_float32(out_d).?[0..x_vals.len];
        const B: usize = @intCast(rd.B);
        const H: usize = @intCast(rd.H);
        const S: usize = @intCast(rd.S);
        const D: usize = @intCast(rd.D);
        const half: usize = D / 2;
        const dyn_offs = [_]i32{ 3, 7 };
        for (0..B) |b| {
            for (0..H) |h| {
                for (0..S) |si| {
                    const row_off = ((b * H + h) * S + si) * D;
                    for (0..half) |di| {
                        const x0: f64 = x_vals[row_off + di];
                        const x1: f64 = x_vals[row_off + di + half];
                        const inv_f: f64 = 1.0 / @as(f64, valid_freqs_vals[di]);
                        const th_s: f64 = @as(f64, @floatFromInt(3 + @as(i32, @intCast(si)))) * inv_f;
                        const th_d: f64 = @as(f64, @floatFromInt(dyn_offs[b] + @as(i32, @intCast(si)))) * inv_f;
                        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(x0 * @cos(th_s) - x1 * @sin(th_s))), got_s[row_off + di], 1e-5);
                        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(x0 * @sin(th_s) + x1 * @cos(th_s))), got_s[row_off + di + half], 1e-5);
                        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(x0 * @cos(th_d) - x1 * @sin(th_d))), got_d[row_off + di], 1e-5);
                        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(x0 * @sin(th_d) + x1 * @cos(th_d))), got_d[row_off + di + half], 1e-5);
                    }
                }
            }
        }
    }

    // ── 2. mlx_fast_scaled_dot_product_attention(_window): optional sinks & mask_arr ──
    // Use D=64 (a Stock MLX fused vector head dim) so the control executes pure FP32 `sdpa_vector`
    // within 1e-4 of f64 rather than Stock MLX's unfused TF32 NAX matmul fallback (D=32).
    const sd = try case.dimsAllow(.{ .B = 2, .HQ = 6, .HKV = 3, .SQ = 4, .SK = 5, .D = 64, .U = 1 }, .{ .one = &.{.U} });
    const q = try case.mlxInput("sdpa_q", .float32, &.{ sd.B, sd.HQ, sd.SQ, sd.D }, .{ .layout = .packed_no_contract });
    const k = try case.mlxInput("sdpa_k", .float32, &.{ sd.B, sd.HKV, sd.SK, sd.D }, .{ .layout = .packed_no_contract });
    const v = try case.mlxInput("sdpa_v", .float32, &.{ sd.B, sd.HKV, sd.SK, sd.D }, .{ .layout = .packed_no_contract });

    const sinks_short1 = try case.mlxInput("sinks_1", .float32, &.{1}, .{ .layout = .packed_no_contract });
    const sinks_short5 = try case.mlxInput("sinks_5", .float32, &.{sd.HQ - 1}, .{ .layout = .packed_no_contract });
    const sinks_long7 = try case.mlxInput("sinks_7", .float32, &.{sd.HQ + 1}, .{ .layout = .packed_no_contract });
    const sinks_2d = try case.mlxInput("sinks_2d", .float32, &.{ 1, sd.HQ }, .{ .layout = .packed_no_contract });
    const sinks_2d_col = try case.mlxInput("sinks_2d_col", .float32, &.{ sd.HQ, 1 }, .{ .layout = .packed_no_contract });
    const sinks_ok = try case.mlxInput("sinks_ok", .float32, &.{sd.HQ}, .{ .layout = .packed_no_contract });

    const mask_5d = try case.mlxInput("mask_5d", .float32, &.{ 2, 2, 2, 2, sd.SK }, .{ .layout = .packed_no_contract });
    const mask_bad_sk = try case.mlxInput("mask_bad_sk", .float32, &.{3}, .{ .layout = .packed_no_contract });
    const mask_bad_hq = try case.mlxInput("mask_bad_hq", .float32, &.{ 1, sd.HQ - 1, sd.SQ, sd.SK }, .{ .layout = .packed_no_contract });
    const mask_bad_b = try case.mlxInput("mask_bad_b", .float32, &.{ sd.B + 1, 1, sd.SQ, sd.SK }, .{ .layout = .packed_no_contract });
    var mask_zero_sq = m.mlx_array_new();
    defer _ = m.mlx_array_free(mask_zero_sq);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&mask_zero_sq, &[_]c_int{ 1, 1, 0, sd.SK }, 4, .float32, s));
    const mask_ok = try case.mlxInput("mask_ok", .float32, &.{ sd.SQ, sd.SK }, .{ .layout = .packed_no_contract });

    for ([_]m.mlx_array{ sinks_short1.mlx_arr.?, sinks_short5.mlx_arr.?, sinks_long7.mlx_arr.?, sinks_2d.mlx_arr.?, sinks_2d_col.mlx_arr.? }) |bs| {
        var o = m.mlx_array_new();
        defer _ = m.mlx_array_free(o);
        try std.testing.expect(m.mlx_fast_scaled_dot_product_attention(&o, q.mlx_arr.?, k.mlx_arr.?, v.mlx_arr.?, 0.25, "", none, bs, false, s) != 0);
    }
    // mask_arr passed alongside mask_mode="causal" must be rejected.
    {
        var o = m.mlx_array_new();
        defer _ = m.mlx_array_free(o);
        try std.testing.expect(m.mlx_fast_scaled_dot_product_attention(&o, q.mlx_arr.?, k.mlx_arr.?, v.mlx_arr.?, 0.25, "causal", mask_ok.mlx_arr.?, none, false, s) != 0);
    }
    for ([_]m.mlx_array{ mask_5d.mlx_arr.?, mask_bad_sk.mlx_arr.?, mask_bad_hq.mlx_arr.?, mask_bad_b.mlx_arr.?, mask_zero_sq }) |bm| {
        var o = m.mlx_array_new();
        defer _ = m.mlx_array_free(o);
        try std.testing.expect(m.mlx_fast_scaled_dot_product_attention(&o, q.mlx_arr.?, k.mlx_arr.?, v.mlx_arr.?, 0.25, "array", bm, none, false, s) != 0);
    }
    // Valid sinks + broadcastable 2-D mask control: verify against host f64 SDPA reference.
    {
        var o = m.mlx_array_new();
        defer _ = m.mlx_array_free(o);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&o, q.mlx_arr.?, k.mlx_arr.?, v.mlx_arr.?, 0.25, "array", mask_ok.mlx_arr.?, sinks_ok.mlx_arr.?, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));

        const qv = try q.logical(f32);
        const kv = try k.logical(f32);
        const vv = try v.logical(f32);
        const mv = try mask_ok.logical(f32);
        const sv = try sinks_ok.logical(f32);
        const got = m.mlx_array_data_float32(o).?[0..qv.len];
        const B: usize = @intCast(sd.B);
        const HQ: usize = @intCast(sd.HQ);
        const HKV: usize = @intCast(sd.HKV);
        const SQ: usize = @intCast(sd.SQ);
        const SK: usize = @intCast(sd.SK);
        const D: usize = @intCast(sd.D);
        const gqa = HQ / HKV;
        for (0..B) |b| {
            for (0..HQ) |hq| {
                const hkv = hq / gqa;
                for (0..SQ) |sq| {
                    var scores: [5]f64 = undefined;
                    var max_sc: f64 = sv[hq];
                    for (0..SK) |sk| {
                        var dot: f64 = 0.0;
                        for (0..D) |dd| {
                            dot += @as(f64, qv[((b * HQ + hq) * SQ + sq) * D + dd]) *
                                @as(f64, kv[((b * HKV + hkv) * SK + sk) * D + dd]);
                        }
                        scores[sk] = dot * 0.25 + @as(f64, mv[sq * SK + sk]);
                        if (scores[sk] > max_sc) max_sc = scores[sk];
                    }
                    var denom: f64 = @exp(@as(f64, sv[hq]) - max_sc);
                    var exps: [5]f64 = undefined;
                    for (0..SK) |sk| {
                        exps[sk] = @exp(scores[sk] - max_sc);
                        denom += exps[sk];
                    }
                    for (0..D) |dd| {
                        var acc: f64 = 0.0;
                        for (0..SK) |sk| {
                            acc += (exps[sk] / denom) * @as(f64, vv[((b * HKV + hkv) * SK + sk) * D + dd]);
                        }
                        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc)), got[((b * HQ + hq) * SQ + sq) * D + dd], 1e-4);
                    }
                }
            }
        }
    }

    // ── 3. Regression: already-validated optional args on layer_norm and gated_delta_update ──
    const ln_x = try case.mlxInput("ln_x", .float32, &.{ 2, 16 }, .{ .layout = .packed_no_contract });
    const ln_bad_w = try case.mlxInput("ln_bad_w", .float32, &.{1}, .{ .layout = .packed_no_contract });
    const ln_2d_w = try case.mlxInput("ln_2d_w", .float32, &.{ 1, 16 }, .{ .layout = .packed_no_contract });
    {
        var o = m.mlx_array_new();
        defer _ = m.mlx_array_free(o);
        try std.testing.expect(m.mlx_fast_layer_norm(&o, ln_x.mlx_arr.?, ln_bad_w.mlx_arr.?, none, 1e-5, s) != 0);
        try std.testing.expect(m.mlx_fast_layer_norm(&o, ln_x.mlx_arr.?, none, ln_bad_w.mlx_arr.?, 1e-5, s) != 0);
        try std.testing.expect(m.mlx_fast_layer_norm(&o, ln_x.mlx_arr.?, ln_2d_w.mlx_arr.?, none, 1e-5, s) != 0);
    }

    const gd_q = try case.mlxInput("gd_q", .float32, &.{ 2, 3, 2, 8 }, .{ .layout = .packed_no_contract });
    const gd_v = try case.mlxInput("gd_v", .float32, &.{ 2, 3, 2, 10 }, .{ .layout = .packed_no_contract });
    const gd_g = try case.mlxInput("gd_g", .float32, &.{ 2, 3, 2 }, .{ .layout = .packed_no_contract });
    const gd_bad_init = try case.mlxInput("gd_bad_init", .float32, &.{ 2, 2, 10, 4 }, .{ .layout = .packed_no_contract });
    const gd_bad_mask = try case.mlxInput("gd_bad_mask", .bool_, &.{ 2, 2 }, .{ .layout = .packed_no_contract });
    {
        var out_v = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(out_v);
        try std.testing.expect(m.mlx_fast_gated_delta_update(&out_v, gd_q.mlx_arr.?, gd_q.mlx_arr.?, gd_v.mlx_arr.?, gd_g.mlx_arr.?, gd_g.mlx_arr.?, gd_bad_init.mlx_arr.?, none, s) != 0);
        try std.testing.expect(m.mlx_fast_gated_delta_update(&out_v, gd_q.mlx_arr.?, gd_q.mlx_arr.?, gd_v.mlx_arr.?, gd_g.mlx_arr.?, gd_g.mlx_arr.?, none, gd_bad_mask.mlx_arr.?, s) != 0);
    }

    try case.finish();
}

test "gpu: every gather_qmm path of MLX 0.33.0 gives the exact answer, with and without NAX" {
    const g = qs.mlx.stock_gather_qmm;
    const a = std.testing.allocator;
    var ctx = try qs.Context.init(a);
    defer ctx.deinit();
    const E = 3;
    // Small integers and scales of 1 or 1/2 keep every sum exact in all three dtypes.
    const FP4 = [16]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };
    const FP8 = [4]struct { u8, f32 }{ .{ 0x38, 1 }, .{ 0x40, 2 }, .{ 0xb8, -1 }, .{ 0x00, 0 } }; // E4M3
    const Shape = struct { b: usize, m: usize, transpose: bool, sorted: bool, path: g.Path };
    const shapes = [_]Shape{
        .{ .b = 24, .m = 1, .transpose = true, .sorted = true, .path = .rhs },
        .{ .b = 24, .m = 1, .transpose = false, .sorted = true, .path = .rhs },
        .{ .b = 4, .m = 40, .transpose = true, .sorted = false, .path = .qmm },
        .{ .b = 4, .m = 5, .transpose = false, .sorted = false, .path = .qmm },
        .{ .b = 4, .m = 2, .transpose = true, .sorted = false, .path = .qmv },
        .{ .b = 4, .m = 2, .transpose = false, .sorted = false, .path = .qvm },
    };
    const Quant = struct { mode: g.Mode, bits: u32, gs: u32, hgs: bool = false };
    const quants = [_]Quant{
        .{ .mode = .affine, .bits = 4, .gs = 64 },
        .{ .mode = .affine, .bits = 1, .gs = 32 },
        .{ .mode = .affine, .bits = 3, .gs = 64 },
        .{ .mode = .mxfp8, .bits = 8, .gs = 32 },
        .{ .mode = .mxfp4, .bits = 4, .gs = 32 },
        .{ .mode = .nvfp4, .bits = 4, .gs = 16 },
        .{ .mode = .nvfp4, .bits = 4, .gs = 16, .hgs = true },
    };
    const NAX = [_]bool{ false, true };
    for (shapes, 0..) |sh, si| for (quants, 0..) |q, qi| for ([_]g.FloatDType{ .bfloat16, .float16, .float32 }) |fdt| for (NAX) |nax| {
        if (nax and !ctx.dev.info.supportsNax()) continue;
        const dt = fdt.toDType();
        const rows: usize = 72; // w as stored: rows x cols
        const cols: usize = 128;
        const n = if (sh.transpose) rows else cols;
        const k = if (sh.transpose) cols else rows;
        const seed = 0x1468_0000 + si * 64 + qi;
        var rng = test_operands.Rng.init(seed);

        const wd = try a.alloc(f32, E * rows * cols);
        defer a.free(wd);
        const words = cols * q.bits / 32;
        const wq = try a.alloc(u32, E * rows * words);
        defer a.free(wq);
        @memset(wq, 0);
        const groups = cols / q.gs;
        const sc = try a.alloc(f32, E * rows * groups);
        defer a.free(sc);
        const bi = try a.alloc(f32, E * rows * groups);
        defer a.free(bi);
        const sc8 = try a.alloc(u8, E * rows * groups);
        defer a.free(sc8);
        for (sc, bi, sc8) |*x, *y, *z| {
            const half = rng.nextU64() % 2 == 0;
            x.* = if (half) 0.5 else 1;
            y.* = -x.*;
            // 1/2 or 1: an exponent with bias 127 for mxfp, an E4M3 byte for nvfp4.
            z.* = if (q.mode == .nvfp4) (if (half) 0x30 else 0x38) else if (half) 126 else 127;
        }
        // nvfp4 multiplies by global_scale / (448 * 6), the largest E4M3 and E2M1 values.
        const factor = [E]f32{ 2, 0.5, 4 };
        const gscale = [E]f32{ 2 * 2688, 0.5 * 2688, 4 * 2688 };
        for (wd, 0..) |*w, i| {
            const r = i / cols;
            const c = i % cols;
            var code: u32 = @truncate(rng.nextU64() & ((@as(u64, 1) << @intCast(q.bits)) - 1));
            const s = sc[r * groups + c / q.gs];
            w.* = switch (q.mode) {
                .affine => @as(f32, @floatFromInt(code)) * s + bi[r * groups + c / q.gs],
                .mxfp4, .nvfp4 => FP4[code] * s,
                .mxfp8 => blk: {
                    const e = FP8[code % 4];
                    code = e[0];
                    break :blk e[1] * s;
                },
            };
            if (q.hgs) w.* *= factor[r / rows];
            const bit = c * q.bits;
            const off: u5 = @intCast(bit % 32);
            wq[r * words + bit / 32] |= code << off;
            if (@as(u32, off) + q.bits > 32) wq[r * words + bit / 32 + 1] |= code >> @intCast(32 - @as(u32, off));
        }
        const xv = try a.alloc(f32, sh.b * sh.m * k);
        defer a.free(xv);
        for (xv) |*x| x.* = @as(f32, @floatFromInt(rng.nextU64() % 3)) - 1;
        const li = try a.alloc(u32, sh.b);
        defer a.free(li);
        const ri = try a.alloc(u32, sh.b);
        defer a.free(ri);
        for (li, ri, 0..) |*l, *r, i| {
            l.* = @intCast(if (sh.sorted) i else sh.b - 1 - i);
            r.* = @intCast(if (sh.sorted) i * E / sh.b else (i * 2 + 1) % E);
        }
        const want = try a.alloc(f32, sh.b * sh.m * n);
        defer a.free(want);
        for (want, 0..) |*y, i| {
            const o = i % n;
            const xr = xv[(li[i / (n * sh.m)] * sh.m + i / n % sh.m) * k ..][0..k];
            const w = wd[ri[i / (n * sh.m)] * rows * cols ..][0 .. rows * cols];
            y.* = 0;
            for (xr, 0..) |x, j| y.* += x * if (sh.transpose) w[o * cols + j] else w[j * cols + o];
        }

        const plan = g.plan(.{ .mode = q.mode, .dtype = fdt, .bits = q.bits, .group_size = q.gs, .has_global_scale = q.hgs, .transpose = sh.transpose, .m = @intCast(sh.m), .n = @intCast(n), .k = @intCast(k), .b = @intCast(sh.b), .e = E, .right_sorted = sh.sorted, .supports_nax = nax, .enable_tf32 = true, .arch_gen = 17, .arch_size = 's' });
        try std.testing.expectEqual(sh.path, plan.path);

        var case = try test_operands.Case.init(&ctx, a, .{ .seed = seed });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .M = 1 }, .{ .one = &.{.M} });
        const E_i: i32 = E;
        const x_op = try test_operands.inputValues(&case, "x", dt, &.{ @intCast(sh.b), @intCast(sh.m), @intCast(k) }, xv);
        const w_op = try case.input("w", .uint32, &.{ E_i, @intCast(rows), @intCast(words) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = wq } });
        const sb_shape = [_]i32{ E_i, @intCast(rows), @intCast(groups) };
        const s_op = if (q.mode == .affine)
            try test_operands.inputValues(&case, "scales", dt, &sb_shape, sc)
        else
            try case.input("scales", .uint8, &sb_shape, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = sc8 } });
        const third: ?qs.Tensor = if (q.mode == .affine)
            (try test_operands.inputValues(&case, "biases", dt, &sb_shape, bi)).tensor
        else if (q.hgs)
            (try test_operands.inputValues(&case, "global_scale", .float32, &.{E_i}, &gscale)).tensor
        else
            null;
        const l_op = try case.input("lhs", .uint32, &.{@intCast(sh.b)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = li } });
        const r_op = try case.input("rhs", .uint32, &.{@intCast(sh.b)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = ri } });
        const offsets: ?qs.Tensor = if (sh.path == .rhs) (try case.scratch("offsets", .int32, &.{E_i}, .{ .layout = .packed_no_contract })).tensor else null;
        const y_op = try case.output("y", dt, &.{ @intCast(sh.b), @intCast(sh.m), @intCast(n) }, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try g.encode(&ctx, &enc, &plan, .{ .x = x_op.tensor, .w = w_op.tensor, .scales = s_op.tensor, .third = third, .lhs_indices = l_op.tensor, .rhs_indices = r_op.tensor, .offsets = offsets, .out = y_op.tensor });
        enc.end();
        _ = try cb.commitAndWait();
        test_operands.expectValues(y_op, dt, want) catch |e| {
            std.debug.print("[quicksilver] {s}: wrong answer\n", .{plan.kernel_name.slice()});
            return e;
        };
        try case.finish();
    };
}

// ── mlx_load / mlx_load_safetensors / map iterators / mlx_moveaxis ──────────────

fn loadTmpPath(tmp: anytype, name: []const u8) ![:0]u8 {
    return std.fmt.allocPrintSentinel(std.testing.allocator, ".zig-cache/tmp/{s}/{s}", .{ &tmp.sub_path, name }, 0);
}

/// Writes the concatenation of `parts` to the file `name` in the test's temporary directory.
fn writeTmpFile(tmp: anytype, name: []const u8, parts: []const []const u8) !void {
    try fsopen.replaceFileChunks(std.testing.allocator, tmp.dir.handle, name, parts, .{ .source = .project, .max_bytes = std.math.maxInt(usize) });
}

fn u64Le(n: u64) [8]u8 {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, n, .little);
    return b;
}

/// An .npy file: magic, version, header length (little-endian host), the dict padded with spaces
/// and a newline to a 16-byte boundary, then the data.
fn writeNpy(tmp: anytype, name: []const u8, version: u8, dict: []const u8, data: []const u8) !void {
    const alloc = std.testing.allocator;
    var out: std.ArrayListUnmanaged(u8) = .empty;
    defer out.deinit(alloc);
    try out.appendSlice(alloc, "\x93NUMPY");
    try out.appendSlice(alloc, &.{ version, 0 });
    const len_size: usize = if (version == 1) 2 else 4;
    var hlen = dict.len + 1;
    while ((8 + len_size + hlen) % 16 != 0) hlen += 1;
    if (version == 1) {
        var b: [2]u8 = undefined;
        std.mem.writeInt(u16, &b, @intCast(hlen), .little);
        try out.appendSlice(alloc, &b);
    } else {
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, @intCast(hlen), .little);
        try out.appendSlice(alloc, &b);
    }
    try out.appendSlice(alloc, dict);
    try out.appendNTimes(alloc, ' ', hlen - dict.len - 1);
    try out.append(alloc, '\n');
    try writeTmpFile(tmp, name, &.{ out.items, data });
}

/// The row-major bytes of `arr` (contiguous copy into `dense`, evaluated).
fn denseBytes(arr: qs.mlx.mlx_array, dense: *qs.mlx.mlx_array) ![]const u8 {
    const m = qs.mlx;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(dense, arr, false, m.gpuStream()));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(dense.*));
    const p = m.mlx_array_data_uint8(dense.*) orelse return error.NoData;
    return p[0..m.mlx_array_nbytes(dense.*)];
}

fn expectDims(arr: qs.mlx.mlx_array, dims: []const c_int) !void {
    const m = qs.mlx;
    try std.testing.expectEqual(dims.len, m.mlx_array_ndim(arr));
    for (dims, 0..) |d, i| try std.testing.expectEqual(d, m.mlx_array_dim(arr, @intCast(i)));
}

test "gpu: mlx_load_safetensors refusals and map set semantics" {
    const m = qs.mlx;
    defer m.shutdown();
    const alloc = std.testing.allocator;
    const s = m.gpuStream();
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, alloc, .{ .seed = 0x9160_0004 });
    defer case.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const good_json = "{\"__metadata__\":{\"format\":\"mlx\"},\"e8\":{\"dtype\":\"F8_E8M0\",\"shape\":[3],\"data_offsets\":[8,11]}," ++
        "\"w\":{\"dtype\":\"I16\",\"shape\":[2,2],\"data_offsets\":[0,8]},\"z\":{\"dtype\":\"F32\",\"shape\":[0,3],\"data_offsets\":[11,11]}}";
    const w_vals = [_]i16{ -3, 7, 300, -32768 };
    const e8_vals = [_]u8{ 0x7f, 0x80, 0x01 };
    const good_len = u64Le(good_json.len);
    try writeTmpFile(tmp, "good.safetensors", &.{ &good_len, good_json, std.mem.sliceAsBytes(&w_vals), &e8_vals });
    const good = try loadTmpPath(tmp, "good.safetensors");
    defer alloc.free(good);

    // Maps that already hold entries are overwritten in place (mlx-c set_ semantics).
    var arrays = m.mlx_map_string_to_array_new();
    defer _ = m.mlx_map_string_to_array_free(arrays);
    var meta = m.mlx_map_string_to_string_new();
    defer _ = m.mlx_map_string_to_string_free(meta);
    const stale = (try case.mlxScalar("stale", .float32, .{ .literal_f32 = &.{1.0} })).mlx_arr.?;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(arrays, "stale", stale));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_string_insert(meta, "stale", "x"));
    const arrays_ctx = arrays.ctx;
    const meta_ctx = meta.ctx;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_load_safetensors(&arrays, &meta, good.ptr, s));
    try std.testing.expect(arrays.ctx == arrays_ctx and meta.ctx == meta_ctx);

    var got = m.mlx_array_new();
    defer _ = m.mlx_array_free(got);
    var dense = m.mlx_array_new();
    defer _ = m.mlx_array_free(dense);
    var sv: [*:0]const u8 = undefined;
    try std.testing.expect(m.mlx_map_string_to_array_get(&got, arrays, "stale") != 0);
    try std.testing.expect(m.mlx_map_string_to_string_get(&sv, meta, "stale") != 0);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_string_get(&sv, meta, "format"));
    try std.testing.expectEqualStrings("mlx", std.mem.span(sv));

    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&got, arrays, "w"));
    try std.testing.expectEqual(m.mlx_dtype.int16, m.mlx_array_dtype(got));
    try expectDims(got, &.{ 2, 2 });
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&w_vals), try denseBytes(got, &dense));
    // F8_E8M0 (and F8_E4M3) load as uint8, as in stock.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&got, arrays, "e8"));
    try std.testing.expectEqual(m.mlx_dtype.uint8, m.mlx_array_dtype(got));
    try std.testing.expectEqualSlices(u8, &e8_vals, try denseBytes(got, &dense));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&got, arrays, "z"));
    try expectDims(got, &.{ 0, 3 });

    // Empty handles get new maps.
    var fresh_arrays: m.mlx_map_string_to_array = .{};
    var fresh_meta: m.mlx_map_string_to_string = .{};
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_load_safetensors(&fresh_arrays, &fresh_meta, good.ptr, s));
    defer _ = m.mlx_map_string_to_array_free(fresh_arrays);
    defer _ = m.mlx_map_string_to_string_free(fresh_meta);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&got, fresh_arrays, "w"));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_string_get(&sv, fresh_meta, "format"));

    // Every file stock refuses is refused, and a refusal leaves the caller's maps as they were.
    const Case = struct { name: []const u8, json: []const u8, hdr_len: ?u64 = null, payload: usize = 0 };
    const cases = [_]Case{
        .{ .name = "len_zero", .json = "{}", .hdr_len = 0 },
        .{ .name = "len_limit", .json = "{}", .hdr_len = 100_000_000 },
        .{ .name = "len_past_end", .json = "{}", .hdr_len = 64 },
        .{ .name = "not_object", .json = "[1]" },
        .{ .name = "offsets_three", .json = "{\"a\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[0,1,2]}}", .payload = 2 },
        .{ .name = "offsets_length", .json = "{\"a\":{\"dtype\":\"U16\",\"shape\":[2],\"data_offsets\":[0,3]}}", .payload = 4 },
        .{ .name = "offsets_reversed", .json = "{\"a\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[4,0]}}", .payload = 4 },
        .{ .name = "past_end", .json = "{\"a\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}", .payload = 3 },
        .{ .name = "f8_e5m2", .json = "{\"a\":{\"dtype\":\"F8_E5M2\",\"shape\":[1],\"data_offsets\":[0,1]}}", .payload = 1 },
        .{ .name = "f64", .json = "{\"a\":{\"dtype\":\"F64\",\"shape\":[1],\"data_offsets\":[0,8]}}", .payload = 8 },
        .{ .name = "unknown_dtype", .json = "{\"a\":{\"dtype\":\"X9\",\"shape\":[1],\"data_offsets\":[0,1]}}", .payload = 1 },
        .{ .name = "missing_dtype", .json = "{\"a\":{\"shape\":[1],\"data_offsets\":[0,1]}}", .payload = 1 },
        .{ .name = "metadata_number", .json = "{\"__metadata__\":{\"k\":1}}" },
        .{ .name = "empty_file", .json = "", .hdr_len = null },
    };
    for (cases) |c| {
        errdefer std.debug.print("refusal case {s}\n", .{c.name});
        const payload = try alloc.alloc(u8, c.payload);
        defer alloc.free(payload);
        @memset(payload, 0);
        const len_b = u64Le(c.hdr_len orelse c.json.len);
        const parts: []const []const u8 = if (c.json.len == 0) &.{} else &.{ &len_b, c.json, payload };
        try writeTmpFile(tmp, c.name, parts);
        const p = try loadTmpPath(tmp, c.name);
        defer alloc.free(p);
        try std.testing.expect(m.mlx_load_safetensors(&arrays, &meta, p.ptr, s) != 0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&got, arrays, "w"));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_string_get(&sv, meta, "format"));
    }
    const missing = try loadTmpPath(tmp, "missing.safetensors");
    defer alloc.free(missing);
    try std.testing.expect(m.mlx_load_safetensors(&arrays, &meta, missing.ptr, s) != 0);
    try case.finish();
}

test "gpu: mlx_load npy refusals with byte swap and fortran order" {
    const m = qs.mlx;
    defer m.shutdown();
    const alloc = std.testing.allocator;
    const s = m.gpuStream();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var got = m.mlx_array_new();
    defer _ = m.mlx_array_free(got);
    var dense = m.mlx_array_new();
    defer _ = m.mlx_array_free(dense);

    const Good = struct { name: []const u8, version: u8 = 1, dict: []const u8, data: []const u8, dtype: qs.mlx.mlx_dtype, dims: []const c_int, want: []const u8 };
    // '>' data is stored big-endian and swapped to native; fortran_order reads column-major data.
    const be_i32 = [_]u8{ 0, 0, 0, 1, 0xff, 0xff, 0xff, 0xfe, 1, 2, 3, 4 };
    const le_i32 = std.mem.sliceAsBytes(&[_]i32{ 1, -2, 0x01020304 });
    const col_major = std.mem.sliceAsBytes(&[_]f32{ 0, 10, 1, 11, 2, 12 });
    const row_major = std.mem.sliceAsBytes(&[_]f32{ 0, 1, 2, 10, 11, 12 });
    const bf16 = std.mem.sliceAsBytes(&[_]u16{ 0x3f80, 0xc000 });
    const be_bf16 = [_]u8{ 0x3f, 0x80, 0xc0, 0x00 };
    const u16s = std.mem.sliceAsBytes(&[_]u16{ 1, 2, 3, 4, 5, 6 });
    const goods = [_]Good{
        .{ .name = "be_i4", .dict = "{'descr': '>i4', 'fortran_order': False, 'shape': (3,), }", .data = &be_i32, .dtype = .int32, .dims = &.{3}, .want = le_i32 },
        .{ .name = "fortran_f4", .dict = "{'descr': '<f4', 'fortran_order': True, 'shape': (2, 3), }", .data = col_major, .dtype = .float32, .dims = &.{ 2, 3 }, .want = row_major },
        .{ .name = "v2_bf16", .dict = "{'descr': '<V2', 'fortran_order': False, 'shape': (2,), }", .data = bf16, .dtype = .bfloat16, .dims = &.{2}, .want = bf16 },
        .{ .name = "be_v2_bf16", .dict = "{'descr': '>V2', 'fortran_order': False, 'shape': (2,), }", .data = &be_bf16, .dtype = .bfloat16, .dims = &.{2}, .want = bf16 },
        .{ .name = "scalar_u2", .dict = "{'descr': '<u2', 'fortran_order': False, 'shape': (), }", .data = u16s[0..2], .dtype = .uint16, .dims = &.{}, .want = u16s[0..2] },
        .{ .name = "v2_header", .version = 2, .dict = "{'descr': '<u2', 'fortran_order': False, 'shape': (3,), }", .data = u16s, .dtype = .uint16, .dims = &.{3}, .want = u16s[0..6] },
        // Stock skips two characters after each number, so "(2,3)" reads as (2,).
        .{ .name = "no_space", .dict = "{'descr': '<u2', 'fortran_order': False, 'shape': (2,3), }", .data = u16s, .dtype = .uint16, .dims = &.{2}, .want = u16s[0..4] },
    };
    for (goods) |g| {
        errdefer std.debug.print("load case {s}\n", .{g.name});
        try writeNpy(tmp, g.name, g.version, g.dict, g.data);
        const p = try loadTmpPath(tmp, g.name);
        defer alloc.free(p);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_load(&got, p.ptr, s));
        try std.testing.expectEqual(g.dtype, m.mlx_array_dtype(got));
        try expectDims(got, g.dims);
        try std.testing.expectEqualSlices(u8, g.want, try denseBytes(got, &dense));
    }

    const Bad = struct { name: []const u8, version: u8 = 1, dict: []const u8, data_len: usize = 16 };
    const bads = [_]Bad{
        .{ .name = "version3", .version = 3, .dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }" },
        .{ .name = "short_header", .dict = "{'descr': '<f4'}" },
        // Stock refuses float64 on GPU; complex64 loads on both GPU and CPU (#1484).
        .{ .name = "f8", .dict = "{'descr': '<f8', 'fortran_order': False, 'shape': (2,), }" },
        .{ .name = "unknown_kind", .dict = "{'descr': '<x4', 'fortran_order': False, 'shape': (2,), }" },
        .{ .name = "unknown_size", .dict = "{'descr': '<f3', 'fortran_order': False, 'shape': (2,), }" },
        .{ .name = "negative_dim", .dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (-1,), }" },
        .{ .name = "shape_text", .dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (2a), }" },
        .{ .name = "shape_word", .dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (x,), }" },
        .{ .name = "dim_overflow", .dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (4294967296,), }" },
        // Stock refuses missing data bytes when the array is evaluated; Quicksilver at load.
        .{ .name = "short_data", .dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (4,), }", .data_len = 8 },
    };
    for (bads) |b| {
        errdefer std.debug.print("refusal case {s}\n", .{b.name});
        const data = try alloc.alloc(u8, b.data_len);
        defer alloc.free(data);
        @memset(data, 0);
        try writeNpy(tmp, b.name, b.version, b.dict, data);
        const p = try loadTmpPath(tmp, b.name);
        defer alloc.free(p);
        try std.testing.expect(m.mlx_load(&got, p.ptr, s) != 0);
    }
    try writeTmpFile(tmp, "bad_magic", &.{"\x93NUMPZ\x01\x00\x10\x00{'descr': '<f4', 'fortran_order': False, 'shape': (1,), }    \n"});
    try writeTmpFile(tmp, "magic_only", &.{"\x93NUMPY\x01\x00"});
    try writeTmpFile(tmp, "empty", &.{});
    for ([_][]const u8{ "bad_magic", "magic_only", "empty", "missing" }) |name| {
        errdefer std.debug.print("refusal case {s}\n", .{name});
        const p = try loadTmpPath(tmp, name);
        defer alloc.free(p);
        try std.testing.expect(m.mlx_load(&got, p.ptr, s) != 0);
    }
}

test "gpu: mlx_moveaxis refusals and transpose view" {
    const m = qs.mlx;
    defer m.shutdown();
    const s = m.gpuStream();
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x9160_0001 });
    defer case.deinit();
    var vals: [24]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @floatFromInt(i);
    const a = (try case.mlxInput("a", .float32, &.{ 2, 3, 4 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &vals } })).mlx_arr.?;
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    var dense = m.mlx_array_new();
    defer _ = m.mlx_array_free(dense);

    // Each axis must be in [-ndim, ndim); a 0-d array has none.
    try std.testing.expect(m.mlx_moveaxis(&out, a, 3, 0, s) != 0);
    try std.testing.expect(m.mlx_moveaxis(&out, a, 0, 3, s) != 0);
    try std.testing.expect(m.mlx_moveaxis(&out, a, -4, 0, s) != 0);
    const scalar = (try case.mlxScalar("scalar", .float32, .{ .literal_f32 = &.{1.0} })).mlx_arr.?;
    try std.testing.expect(m.mlx_moveaxis(&out, scalar, 0, 0, s) != 0);

    // Equal axes (after normalizing) return the input itself.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_moveaxis(&out, a, 1, -2, s));
    try std.testing.expect(out.ctx == a.ctx);

    // moveaxis(0, 2): out[j][k][i] = a[i][j][k].
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_moveaxis(&out, a, 0, 2, s));
    try expectDims(out, &.{ 3, 4, 2 });
    var want: [24]f32 = undefined;
    for (0..3) |j| {
        for (0..4) |k| {
            for (0..2) |i| want[(j * 4 + k) * 2 + i] = vals[i * 12 + j * 4 + k];
        }
    }
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&want), try denseBytes(out, &dense));

    // moveaxis(-1, 0): out[k][i][j] = a[i][j][k].
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_moveaxis(&out, a, -1, 0, s));
    try expectDims(out, &.{ 4, 2, 3 });
    for (0..4) |k| {
        for (0..2) |i| {
            for (0..3) |j| want[(k * 2 + i) * 3 + j] = vals[i * 12 + j * 4 + k];
        }
    }
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&want), try denseBytes(out, &dense));
    try case.finish();
}

test "gpu: map iterators return 0 per entry and 2 at the end" {
    const m = qs.mlx;
    defer m.shutdown();
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x9160_0005 });
    defer case.deinit();

    const arrays = m.mlx_map_string_to_array_new();
    defer _ = m.mlx_map_string_to_array_free(arrays);
    const names = [_][:0]const u8{ "a", "bb", "ccc" };
    for (names, 0..) |name, i| {
        const val = [_]f32{@floatFromInt(i + 1)};
        const v = (try case.mlxScalar(name, .float32, .{ .literal_f32 = &val })).mlx_arr.?;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(arrays, name.ptr, v));
    }
    // Replacing a value adds no second entry.
    const twenty = (try case.mlxScalar("twenty", .float32, .{ .literal_f32 = &.{20.0} })).mlx_arr.?;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(arrays, "bb", twenty));

    var first_keys: [3]?[*:0]const u8 = @splat(null);
    var value = m.mlx_array_new();
    defer _ = m.mlx_array_free(value);
    for (0..2) |walk| {
        const it = m.mlx_map_string_to_array_iterator_new(arrays);
        defer _ = m.mlx_map_string_to_array_iterator_free(it);
        var seen: [3]u8 = @splat(0);
        var key: ?[*:0]const u8 = null;
        var n: usize = 0;
        var rc = m.mlx_map_string_to_array_iterator_next(&key, &value, it);
        while (rc == 0) : (rc = m.mlx_map_string_to_array_iterator_next(&key, &value, it)) {
            const k = std.mem.span(key.?);
            const idx = for (names, 0..) |name, i| {
                if (std.mem.eql(u8, name, k)) break i;
            } else return error.UnknownKey;
            seen[idx] += 1;
            const want: f32 = if (idx == 1) 20.0 else @floatFromInt(idx + 1);
            try std.testing.expectEqual(want, m.mlx_array_data_float32(value).?[0]);
            // Key pointers stay valid and stable while the map lives.
            if (walk == 0) first_keys[n] = key else try std.testing.expect(first_keys[n].? == key.?);
            n += 1;
        }
        try std.testing.expectEqual(@as(c_int, 2), rc);
        try std.testing.expectEqual(@as(c_int, 2), m.mlx_map_string_to_array_iterator_next(&key, &value, it));
        try std.testing.expectEqualSlices(u8, &.{ 1, 1, 1 }, &seen);
    }

    const strings = m.mlx_map_string_to_string_new();
    defer _ = m.mlx_map_string_to_string_free(strings);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_string_insert(strings, "k1", "v1"));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_string_insert(strings, "k2", "v2"));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_string_insert(strings, "k1", "w1"));
    const sit = m.mlx_map_string_to_string_iterator_new(strings);
    defer _ = m.mlx_map_string_to_string_iterator_free(sit);
    var skey: ?[*:0]const u8 = null;
    var sval: ?[*:0]const u8 = null;
    var mask: u8 = 0;
    var src = m.mlx_map_string_to_string_iterator_next(&skey, &sval, sit);
    while (src == 0) : (src = m.mlx_map_string_to_string_iterator_next(&skey, &sval, sit)) {
        const k = std.mem.span(skey.?);
        const v = std.mem.span(sval.?);
        if (std.mem.eql(u8, k, "k1")) {
            try std.testing.expectEqualStrings("w1", v);
            try std.testing.expect(mask & 1 == 0);
            mask |= 1;
        } else if (std.mem.eql(u8, k, "k2")) {
            try std.testing.expectEqualStrings("v2", v);
            try std.testing.expect(mask & 2 == 0);
            mask |= 2;
        } else return error.UnknownKey;
    }
    try std.testing.expectEqual(@as(c_int, 2), src);
    try std.testing.expectEqual(@as(u8, 3), mask);

    // Empty handles: no iterator, and next reports an error (not the end).
    const none_it = m.mlx_map_string_to_array_iterator_new(.{});
    try std.testing.expect(none_it.ctx == null);
    var key: ?[*:0]const u8 = null;
    try std.testing.expectEqual(@as(c_int, 1), m.mlx_map_string_to_array_iterator_next(&key, &value, none_it));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_iterator_free(none_it));
    const none_sit = m.mlx_map_string_to_string_iterator_new(.{});
    try std.testing.expect(none_sit.ctx == null);
    try std.testing.expectEqual(@as(c_int, 1), m.mlx_map_string_to_string_iterator_next(&key, &sval, none_sit));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_string_iterator_free(none_sit));
    try case.finish();
}

test "gpu: #1422 lazy parallel-pread file load across all byte-touching paths, errors, and save-over-same-path" {
    const m = qs.mlx;
    defer m.shutdown();
    const alloc = std.testing.allocator;
    const s = m.gpuStream();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // 1. Deliberately misaligned header (base mod 4 == 1) + aligned/odd tensors: lazy on load,
    //    never mmap'd as GPU memory, fd closes as soon as all pending tensors materialize or free.
    const json = "{\"__metadata__\":{\"k\":\"v\"},\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}," ++
        "\"b\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[16,32]}," ++
        "\"odd\":{\"dtype\":\"I16\",\"shape\":[2],\"data_offsets\":[33,37]}," ++
        "\"pad\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[32,33]}}";
    // Add 0..3 spaces so 8 + hdr.len has mod 4 == 1 (every F32/I16 offset is unaligned in the file).
    const hdr_pad_len = blk: {
        var n = json.len;
        while ((8 + n) % 4 != 1) n += 1;
        break :blk n;
    };
    const hdr_bytes = try alloc.alloc(u8, hdr_pad_len);
    defer alloc.free(hdr_bytes);
    @memset(hdr_bytes, ' ');
    @memcpy(hdr_bytes[0..json.len], json);
    const a_vals = [_]f32{ 1.5, -2.0, 3.25, 4.0 };
    const b_vals = [_]f32{ 10.0, 20.0, 30.0, 40.0 };
    const pad_val = [_]u8{0x5a};
    const odd_vals = [_]i16{ -7, 300 };
    const len_b = u64Le(hdr_bytes.len);
    try writeTmpFile(tmp, "lazy.safetensors", &.{
        &len_b,
        hdr_bytes,
        std.mem.sliceAsBytes(&a_vals),
        std.mem.sliceAsBytes(&b_vals),
        &pad_val,
        std.mem.sliceAsBytes(&odd_vals),
    });
    const path = try loadTmpPath(tmp, "lazy.safetensors");
    defer alloc.free(path);

    const live0 = m.pendingFileLoadsLiveForTest();
    var arrays: m.mlx_map_string_to_array = .{};
    var meta: m.mlx_map_string_to_string = .{};
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_load_safetensors(&arrays, &meta, path.ptr, s));
    try std.testing.expectEqual(live0 + 1, m.pendingFileLoadsLiveForTest());

    var a = m.mlx_array_new();
    var b = m.mlx_array_new();
    var odd = m.mlx_array_new();
    var pad = m.mlx_array_new();
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&a, arrays, "a"));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&b, arrays, "b"));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&odd, arrays, "odd"));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&pad, arrays, "pad"));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_free(arrays));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_string_free(meta));

    // All 4 tensors are pending after load; dropping `pad` leaves the fd open for the rest.
    try std.testing.expect(m.isPendingFileLoadForTest(a));
    try std.testing.expect(m.isPendingFileLoadForTest(b));
    try std.testing.expect(m.isPendingFileLoadForTest(odd));
    try std.testing.expect(m.isPendingFileLoadForTest(pad));
    _ = m.mlx_array_free(pad);
    try std.testing.expectEqual(live0 + 1, m.pendingFileLoadsLiveForTest());

    // Views (reshape, slice, transpose) MUST NOT materialize the pending file load.
    var a_view = m.mlx_array_new();
    defer _ = m.mlx_array_free(a_view);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&a_view, a, &[_]c_int{ 2, 2 }, 2, s));
    var a_t = m.mlx_array_new();
    defer _ = m.mlx_array_free(a_t);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&a_t, a_view, s));
    var b_sl = m.mlx_array_new();
    defer _ = m.mlx_array_free(b_sl);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&b_sl, b, &[_]c_int{1}, 1, &[_]c_int{3}, 1, &[_]c_int{1}, 1, s));
    try std.testing.expect(m.isPendingFileLoadForTest(a));
    try std.testing.expect(m.isPendingFileLoadForTest(a_t));
    try std.testing.expect(m.isPendingFileLoadForTest(b));
    try std.testing.expect(m.isPendingFileLoadForTest(b_sl));

    // A cast waits with its weight, also after another cast, and gives the weight's values.
    {
        var half = m.mlx_array_new();
        defer _ = m.mlx_array_free(half);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&half, odd, .float16, s));
        var wide = m.mlx_array_new();
        defer _ = m.mlx_array_free(wide);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&wide, half, .float32, s));
        try std.testing.expect(m.isPendingFileLoadForTest(odd) and m.isPendingFileLoadForTest(half) and m.isPendingFileLoadForTest(wide));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(wide));
        try std.testing.expect(!m.isPendingFileLoadForTest(odd) and !m.isPendingFileLoadForTest(half) and !m.isPendingFileLoadForTest(wide));
        try std.testing.expectEqualSlices(f32, &.{ -7, 300 }, m.mlx_array_data_float32(wide).?[0..2]);
    }

    // Batch eval (`mlx_eval`) materializes `a_t` (root `a`) and `odd` together, leaving `b` pending.
    const ev_vec = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(ev_vec);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_append_value(ev_vec, a_t));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_append_value(ev_vec, odd));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_eval(ev_vec));
    try std.testing.expect(!m.isPendingFileLoadForTest(a));
    try std.testing.expect(!m.isPendingFileLoadForTest(a_t));
    try std.testing.expect(!m.isPendingFileLoadForTest(odd));
    try std.testing.expect(m.isPendingFileLoadForTest(b)); // untouched tensor stays lazy!
    try std.testing.expectEqual(live0 + 1, m.pendingFileLoadsLiveForTest());
    try std.testing.expectEqualSlices(f32, &a_vals, m.mlx_array_data_float32(a).?[0..4]);
    try std.testing.expectEqualSlices(i16, &odd_vals, m.mlx_array_data_int16(odd).?[0..2]);

    // Loaded tensors live in real writable GPU buffers (never immutable mmap).
    try std.testing.expect(m.mlx_array_data_raw(a) != null);

    // Unlink file BEFORE materializing `b` — POSIX open fd keeps `b` readable!
    try fsopen.unlinkAtZ(tmp.dir.handle, "lazy.safetensors", false);
    const b_vec = m.mlx_vector_array_new_value(b_sl);
    defer _ = m.mlx_vector_array_free(b_vec);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_async_eval(b_vec));
    try std.testing.expect(!m.isPendingFileLoadForTest(b));
    // All pending tensors from the shard are now materialized -> shard fd closed immediately!
    try std.testing.expectEqual(live0, m.pendingFileLoadsLiveForTest());
    var b_sl_c = m.mlx_array_new();
    defer _ = m.mlx_array_free(b_sl_c);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&b_sl_c, b_sl, false, s));
    try std.testing.expectEqualSlices(f32, &.{ 20.0, 30.0 }, m.mlx_array_data_float32(b_sl_c).?[0..2]);
    _ = m.mlx_array_free(a);
    _ = m.mlx_array_free(b);
    _ = m.mlx_array_free(odd);

    // 2. Remaining byte-touching paths: GPU op (`mlx_add`), `item`, `copy`, `array_eval`, `data_*`.
    const path2 = try loadTmpPath(tmp, "paths.safetensors");
    defer alloc.free(path2);
    const json2 = "{\"p_op\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}," ++
        "\"p_item\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[16,20]}," ++
        "\"p_copy\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[20,36]}," ++
        "\"p_eval\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[36,52]}," ++
        "\"p_data\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[52,68]}}";
    const sc_val = [_]f32{42.5};
    const len2 = u64Le(json2.len);
    try writeTmpFile(tmp, "paths.safetensors", &.{
        &len2,                         json2,
        std.mem.sliceAsBytes(&a_vals), std.mem.sliceAsBytes(&sc_val),
        std.mem.sliceAsBytes(&b_vals), std.mem.sliceAsBytes(&a_vals),
        std.mem.sliceAsBytes(&b_vals),
    });
    var m2: m.mlx_map_string_to_array = .{};
    var meta2: m.mlx_map_string_to_string = .{};
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_load_safetensors(&m2, &meta2, path2.ptr, s));
    defer _ = m.mlx_map_string_to_array_free(m2);
    defer _ = m.mlx_map_string_to_string_free(meta2);

    var p_op = m.mlx_array_new();
    defer _ = m.mlx_array_free(p_op);
    var p_item = m.mlx_array_new();
    defer _ = m.mlx_array_free(p_item);
    var p_copy = m.mlx_array_new();
    defer _ = m.mlx_array_free(p_copy);
    var p_eval = m.mlx_array_new();
    defer _ = m.mlx_array_free(p_eval);
    var p_data = m.mlx_array_new();
    defer _ = m.mlx_array_free(p_data);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&p_op, m2, "p_op"));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&p_item, m2, "p_item"));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&p_copy, m2, "p_copy"));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&p_eval, m2, "p_eval"));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&p_data, m2, "p_data"));

    // GPU op materializes `p_op`
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, alloc, .{ .seed = 0x1422_0001 });
    defer case.deinit();
    const one = (try case.mlxScalar("one", .float32, .{ .literal_f32 = &.{1.0} })).mlx_arr.?;
    var sum = m.mlx_array_new();
    defer _ = m.mlx_array_free(sum);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&sum, p_op, one, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
    try std.testing.expectEqualSlices(f32, &.{ 2.5, -1.0, 4.25, 5.0 }, m.mlx_array_data_float32(sum).?[0..4]);

    // `item` materializes `p_item`
    var iv: f32 = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_float32(&iv, p_item));
    try std.testing.expectEqual(@as(f32, 42.5), iv);

    // `copy` materializes `p_copy`
    var cp = m.mlx_array_new();
    defer _ = m.mlx_array_free(cp);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&cp, p_copy, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
    try std.testing.expectEqualSlices(f32, &b_vals, m.mlx_array_data_float32(cp).?[0..4]);

    // `mlx_array_eval` materializes `p_eval`
    try std.testing.expect(m.isPendingFileLoadForTest(p_eval));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(p_eval));
    try std.testing.expect(!m.isPendingFileLoadForTest(p_eval));
    try std.testing.expectEqualSlices(f32, &a_vals, m.mlx_array_data_float32(p_eval).?[0..4]);

    // `mlx_array_data_*` materializes `p_data`
    try std.testing.expect(m.isPendingFileLoadForTest(p_data));
    try std.testing.expectEqualSlices(f32, &b_vals, m.mlx_array_data_float32(p_data).?[0..4]);
    try std.testing.expect(!m.isPendingFileLoadForTest(p_data));
    try std.testing.expectEqual(live0, m.pendingFileLoadsLiveForTest());

    // 3. Multi-tensor whole-tensor parallel pread across `FileLoadPool` (largest tensors first,
    //    varied sizes including non-page-aligned >= 64 KiB and 8 MiB). Use an injective
    //    offset-dependent pattern (bijection mod 2^24 -> exact f32) so any wrong, swapped, or
    //    corrupted tensor read fails immediately.
    const batch_counts = [_]usize{ 2048, 20_000, 1_048_576, 300_000, 2_097_152, 65_537 }; // mixed small, non-page-aligned >= 64 KiB, and 8 MiB
    var batch_total_elems: usize = 0;
    for (batch_counts) |cnt| batch_total_elems += cnt;
    const big_vals = try alloc.alloc(f32, batch_total_elems);
    defer alloc.free(big_vals);
    for (big_vals, 0..) |*v, i| {
        const uniq_u24: u32 = @truncate((i *% 2654435761) & 0x00ff_ffff);
        v.* = @floatFromInt(uniq_u24);
    }
    const big_bytes = std.mem.sliceAsBytes(big_vals);
    var big_json_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer big_json_buf.deinit(alloc);
    try big_json_buf.append(alloc, '{');
    var byte_off: usize = 0;
    for (batch_counts, 0..) |cnt, idx| {
        const nb = cnt * @sizeOf(f32);
        if (idx > 0) try big_json_buf.append(alloc, ',');
        try big_json_buf.print(alloc, "\"t{d}\":{{\"dtype\":\"F32\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ idx, cnt, byte_off, byte_off + nb });
        byte_off += nb;
    }
    try big_json_buf.append(alloc, '}');
    const big_len = u64Le(big_json_buf.items.len);
    try writeTmpFile(tmp, "big.safetensors", &.{ &big_len, big_json_buf.items, big_bytes });
    const big_path = try loadTmpPath(tmp, "big.safetensors");
    defer alloc.free(big_path);
    var big_map: m.mlx_map_string_to_array = .{};
    defer _ = m.mlx_map_string_to_array_free(big_map);
    var big_meta: m.mlx_map_string_to_string = .{};
    defer _ = m.mlx_map_string_to_string_free(big_meta);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_load_safetensors(&big_map, &big_meta, big_path.ptr, s));
    var big_arrs: [batch_counts.len]m.mlx_array = undefined;
    const big_vec = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(big_vec);
    for (0..batch_counts.len) |idx| {
        big_arrs[idx] = m.mlx_array_new();
        var kbuf: [16]u8 = @splat(0);
        _ = std.fmt.bufPrint(&kbuf, "t{d}", .{idx}) catch unreachable;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&big_arrs[idx], big_map, @ptrCast(&kbuf)));
        try std.testing.expect(m.isPendingFileLoadForTest(big_arrs[idx]));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_append_value(big_vec, big_arrs[idx]));
    }
    defer for (big_arrs) |ba| {
        _ = m.mlx_array_free(ba);
    };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_eval(big_vec));
    var elem_off: usize = 0;
    for (batch_counts, 0..) |cnt, idx| {
        try std.testing.expect(!m.isPendingFileLoadForTest(big_arrs[idx]));
        const got = m.mlx_array_data_float32(big_arrs[idx]).?[0..cnt];
        try std.testing.expectEqualSlices(f32, big_vals[elem_off .. elem_off + cnt], got);
        elem_off += cnt;
    }

    // 4. Save over the SAME file while tensors are still pending:
    //    (a) load {a, b} -> modify a -> save {a_mod, b} to same path -> reload & verify;
    //    (b) load {a, b} -> save {a_mod} to same path -> eval still-pending b -> original bytes survive.
    const rw_path = try loadTmpPath(tmp, "samepath.safetensors");
    defer alloc.free(rw_path);
    const rw_json = "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]},\"b\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[16,32]}}";
    const rw_len = u64Le(rw_json.len);
    try writeTmpFile(tmp, "samepath.safetensors", &.{ &rw_len, rw_json, std.mem.sliceAsBytes(&a_vals), std.mem.sliceAsBytes(&b_vals) });

    var rw_map: m.mlx_map_string_to_array = .{};
    var rw_meta: m.mlx_map_string_to_string = .{};
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_load_safetensors(&rw_map, &rw_meta, rw_path.ptr, s));
    var rw_a = m.mlx_array_new();
    var rw_b = m.mlx_array_new();
    defer _ = m.mlx_array_free(rw_a);
    defer _ = m.mlx_array_free(rw_b);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&rw_a, rw_map, "a"));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&rw_b, rw_map, "b"));
    var rw_a_mod = m.mlx_array_new();
    defer _ = m.mlx_array_free(rw_a_mod);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&rw_a_mod, rw_a, one, s));
    try std.testing.expect(m.isPendingFileLoadForTest(rw_b)); // b still pending!
    const save_a_only = m.mlx_map_string_to_array_new();
    defer _ = m.mlx_map_string_to_array_free(save_a_only);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(save_a_only, "a", rw_a_mod));
    const empty_meta = m.mlx_map_string_to_string_new();
    defer _ = m.mlx_map_string_to_string_free(empty_meta);
    // Overwrite same path with only `a_mod`; still-pending `rw_b` keeps old inode open and reads original bytes!
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_save_safetensors(rw_path.ptr, save_a_only, empty_meta));
    try std.testing.expectEqualSlices(f32, &b_vals, m.mlx_array_data_float32(rw_b).?[0..4]);
    _ = m.mlx_map_string_to_array_free(rw_map);
    _ = m.mlx_map_string_to_string_free(rw_meta);

    // Now save-over-same-path including a pending tensor inside the saved map itself:
    try writeTmpFile(tmp, "samepath.safetensors", &.{ &rw_len, rw_json, std.mem.sliceAsBytes(&a_vals), std.mem.sliceAsBytes(&b_vals) });
    var rw2_map: m.mlx_map_string_to_array = .{};
    var rw2_meta: m.mlx_map_string_to_string = .{};
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_load_safetensors(&rw2_map, &rw2_meta, rw_path.ptr, s));
    defer _ = m.mlx_map_string_to_array_free(rw2_map);
    defer _ = m.mlx_map_string_to_string_free(rw2_meta);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(rw2_map, "a", rw_a_mod));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_save_safetensors(rw_path.ptr, rw2_map, empty_meta));
    var rw3_map: m.mlx_map_string_to_array = .{};
    var rw3_meta: m.mlx_map_string_to_string = .{};
    defer _ = m.mlx_map_string_to_array_free(rw3_map);
    defer _ = m.mlx_map_string_to_string_free(rw3_meta);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_load_safetensors(&rw3_map, &rw3_meta, rw_path.ptr, s));
    var got_a = m.mlx_array_new();
    var got_b = m.mlx_array_new();
    defer _ = m.mlx_array_free(got_a);
    defer _ = m.mlx_array_free(got_b);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&got_a, rw3_map, "a"));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&got_b, rw3_map, "b"));
    try std.testing.expectEqualSlices(f32, &.{ 2.5, -1.0, 4.25, 5.0 }, m.mlx_array_data_float32(got_a).?[0..4]);
    try std.testing.expectEqualSlices(f32, &b_vals, m.mlx_array_data_float32(got_b).?[0..4]);

    // 5. Post-load truncation (ftruncate in place) -> exact Stock error `[read] Unable to read from file.`
    //    Test BOTH single-tensor `mlx_array_eval` (`materializeOneFileLoad`) AND multi-tensor
    //    batch `mlx_eval` (`materializeFileLoadRoots`, kills mutant dropping `c.failed.load`).
    const tr_path = try loadTmpPath(tmp, "trunc.safetensors");
    defer alloc.free(tr_path);
    try writeTmpFile(tmp, "trunc.safetensors", &.{ &rw_len, rw_json, std.mem.sliceAsBytes(&a_vals), std.mem.sliceAsBytes(&b_vals) });
    var tr_map: m.mlx_map_string_to_array = .{};
    var tr_meta: m.mlx_map_string_to_string = .{};
    defer _ = m.mlx_map_string_to_array_free(tr_map);
    defer _ = m.mlx_map_string_to_string_free(tr_meta);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_load_safetensors(&tr_map, &tr_meta, tr_path.ptr, s));
    var tr_a = m.mlx_array_new();
    var tr_b = m.mlx_array_new();
    defer _ = m.mlx_array_free(tr_a);
    defer _ = m.mlx_array_free(tr_b);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&tr_a, tr_map, "a"));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&tr_b, tr_map, "b"));
    // Truncate inode in place to 8 bytes so pread hits EOF.
    const tr_fd = try std.posix.openatZ(tmp.dir.handle, "trunc.safetensors", .{ .ACCMODE = .WRONLY }, 0);
    defer _ = std.c.close(tr_fd);
    try std.testing.expectEqual(@as(c_int, 0), std.c.ftruncate(tr_fd, 8));
    var err_buf: [512]u8 = undefined;
    _ = m.takeError(&err_buf);
    try std.testing.expect(m.mlx_array_eval(tr_a) != 0);
    const err_msg = m.takeError(&err_buf) orelse return error.NoErrorLatched;
    try std.testing.expectEqualStrings("[read] Unable to read from file.", err_msg);
    try std.testing.expect(m.isPendingFileLoadForTest(tr_a));

    // Batch `mlx_eval` on vector holding both truncated tensors routes through `materializeFileLoadRoots`.
    const tr_vec = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(tr_vec);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_append_value(tr_vec, tr_a));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_append_value(tr_vec, tr_b));
    _ = m.takeError(&err_buf);
    try std.testing.expect(m.mlx_eval(tr_vec) != 0);
    const batch_err_msg = m.takeError(&err_buf) orelse return error.NoErrorLatched;
    try std.testing.expectEqualStrings("[read] Unable to read from file.", batch_err_msg);
    try std.testing.expect(m.isPendingFileLoadForTest(tr_a));
    try std.testing.expect(m.isPendingFileLoadForTest(tr_b));

    // 6. Stock error strings for missing file & truncated JSON header, plus mlx_stack_axis batch load.
    {
        const miss = try loadTmpPath(tmp, "does_not_exist.safetensors");
        defer alloc.free(miss);
        var emap: m.mlx_map_string_to_array = .{};
        var emeta: m.mlx_map_string_to_string = .{};
        _ = m.takeError(&err_buf);
        try std.testing.expect(m.mlx_load_safetensors(&emap, &emeta, miss.ptr, s) != 0);
        const open_err = m.takeError(&err_buf) orelse return error.NoErrorLatched;
        try std.testing.expect(std.mem.startsWith(u8, open_err, "[load_safetensors] Failed to open file "));

        const short_hdr_len = u64Le(500);
        try writeTmpFile(tmp, "short_hdr.safetensors", &.{ &short_hdr_len, "{\"a\":{}}" });
        const sh_path = try loadTmpPath(tmp, "short_hdr.safetensors");
        defer alloc.free(sh_path);
        _ = m.takeError(&err_buf);
        try std.testing.expect(m.mlx_load_safetensors(&emap, &emeta, sh_path.ptr, s) != 0);
        const sh_err = m.takeError(&err_buf) orelse return error.NoErrorLatched;
        try std.testing.expectEqualStrings("[load_safetensors] The JSON header is 500 bytes long but the file is only 16 bytes. Perhaps an incomplete download or corrupt file?", sh_err);

        // Data-truncated safetensors (valid header length & JSON, payload truncated by 8 bytes,
        // matching `test_lora_adapters.py`): MUST report `[load_safetensors] ` prefix so the C++
        // bridge raises `RuntimeError`, not `ValueError` (`mlx_load_safetensors: InvalidShape`).
        try writeTmpFile(tmp, "trunc_payload.safetensors", &.{ &rw_len, rw_json, std.mem.sliceAsBytes(&a_vals), std.mem.sliceAsBytes(&b_vals)[0..8] });
        const tp_path = try loadTmpPath(tmp, "trunc_payload.safetensors");
        defer alloc.free(tp_path);
        _ = m.takeError(&err_buf);
        try std.testing.expect(m.mlx_load_safetensors(&emap, &emeta, tp_path.ptr, s) != 0);
        const tp_err = m.takeError(&err_buf) orelse return error.NoErrorLatched;
        try std.testing.expect(std.mem.startsWith(u8, tp_err, "[load_safetensors] "));
        try std.testing.expect(std.mem.indexOf(u8, tp_err, ": InvalidShape") == null);

        // mlx_stack_axis batch-materializes multiple pending tensors cleanly.
        try writeTmpFile(tmp, "stack.safetensors", &.{ &rw_len, rw_json, std.mem.sliceAsBytes(&a_vals), std.mem.sliceAsBytes(&b_vals) });
        const st_path = try loadTmpPath(tmp, "stack.safetensors");
        defer alloc.free(st_path);
        var smap: m.mlx_map_string_to_array = .{};
        var smeta: m.mlx_map_string_to_string = .{};
        defer _ = m.mlx_map_string_to_array_free(smap);
        defer _ = m.mlx_map_string_to_string_free(smeta);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_load_safetensors(&smap, &smeta, st_path.ptr, s));
        var sa = m.mlx_array_new();
        var sb = m.mlx_array_new();
        defer _ = m.mlx_array_free(sa);
        defer _ = m.mlx_array_free(sb);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&sa, smap, "a"));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&sb, smap, "b"));
        try std.testing.expect(m.isPendingFileLoadForTest(sa) and m.isPendingFileLoadForTest(sb));
        const st_in = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(st_in);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_append_value(st_in, sa));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_append_value(st_in, sb));
        var stacked = m.mlx_array_new();
        defer _ = m.mlx_array_free(stacked);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_stack_axis(&stacked, st_in, 0, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
        try std.testing.expect(!m.isPendingFileLoadForTest(sa) and !m.isPendingFileLoadForTest(sb));
        try std.testing.expectEqualSlices(f32, &a_vals, m.mlx_array_data_float32(stacked).?[0..4]);
        try std.testing.expectEqualSlices(f32, &b_vals, m.mlx_array_data_float32(stacked).?[4..8]);
    }

    // 7. .npy lazy load: native, fortran-order lazy transpose view, big-endian byte swap, and save-over-same-path.
    var be_vals: [4]u32 = undefined;
    for (&be_vals, a_vals) |*o, v| o.* = std.mem.nativeToBig(u32, @bitCast(v));
    try writeNpy(tmp, "le.npy", 1, "{'descr': '<f4', 'fortran_order': False, 'shape': (4,), }", std.mem.sliceAsBytes(&a_vals));
    try writeNpy(tmp, "fo.npy", 1, "{'descr': '<f4', 'fortran_order': True, 'shape': (2, 2), }", std.mem.sliceAsBytes(&a_vals));
    try writeNpy(tmp, "be.npy", 1, "{'descr': '>f4', 'fortran_order': False, 'shape': (4,), }", std.mem.sliceAsBytes(&be_vals));
    for ([_][]const u8{ "le.npy", "fo.npy", "be.npy" }) |name| {
        var got = m.mlx_array_new();
        defer _ = m.mlx_array_free(got);
        const p = try loadTmpPath(tmp, name);
        defer alloc.free(p);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_load(&got, p.ptr, s));
        try std.testing.expect(m.isPendingFileLoadForTest(got));
        if (std.mem.eql(u8, name, "le.npy")) {
            // Save pending .npy directly over its own path.
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_save(p.ptr, got));
            try std.testing.expect(!m.isPendingFileLoadForTest(got));
        } else {
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(got));
            try std.testing.expect(!m.isPendingFileLoadForTest(got));
        }
        if (!std.mem.eql(u8, name, "fo.npy")) {
            try std.testing.expectEqualSlices(f32, &a_vals, m.mlx_array_data_float32(got).?[0..4]);
        }
    }

    // 8. Pending `.file_load` first materialized inside `mlx_compile` trace (`LazyFillScope`, #1478).
    {
        const cw_vals = [_]f32{ 1.5, -2.0, 3.25, 4.0 };
        try writeMappedW(tmp, "compile_pending.safetensors", &cw_vals);
        const cpath = try loadTmpPath(tmp, "compile_pending.safetensors");
        defer alloc.free(cpath);
        var cmap: m.mlx_map_string_to_array = .{};
        var cmeta: m.mlx_map_string_to_string = .{};
        defer _ = m.mlx_map_string_to_array_free(cmap);
        defer _ = m.mlx_map_string_to_string_free(cmeta);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_load_safetensors(&cmap, &cmeta, cpath.ptr, s));
        var cw = m.mlx_array_new();
        defer _ = m.mlx_array_free(cw);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&cw, cmap, "w"));
        // Must still be pending when `mlx_compile` traces `affineClosure` (`materializeFileLoadRoots`
        // runs with `tls_compile_scope != null` and suspends it via `LazyFillScope`).
        try std.testing.expect(m.isPendingFileLoadForTest(cw));

        const x1_vals = [_]f32{ 0.5, 3.0, -1.25, 2.0 };
        const x2_vals = [_]f32{ -4.0, 0.125, 7.5, -0.75 };
        const x1 = (try case.mlxInput("cx1", .float32, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &x1_vals } })).mlx_arr.?;
        const x2 = (try case.mlxInput("cx2", .float32, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &x2_vals } })).mlx_arr.?;

        var payload: AffinePayload = .{ .w = cw, .one = one };
        const cls = m.mlx_closure_new_func_payload(affineClosure, &payload, null);
        defer _ = m.mlx_closure_free(cls);
        var compiled: m.mlx_closure = .{ .ctx = null };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&compiled, cls, false));
        defer _ = m.mlx_closure_free(compiled);

        const cy1 = try applyOne(compiled, x1);
        defer _ = m.mlx_array_free(cy1);
        const cy2 = try applyOne(compiled, x2);
        defer _ = m.mlx_array_free(cy2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
        try std.testing.expect(!m.isPendingFileLoadForTest(cw));

        const ey1 = try applyOne(cls, x1);
        defer _ = m.mlx_array_free(ey1);
        const ey2 = try applyOne(cls, x2);
        defer _ = m.mlx_array_free(ey2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
        try expectSameBits4(ey1, cy1);
        try expectSameBits4(ey2, cy2);
    }

    // 9. Post-unload physical RSS return + non-page-aligned exact length + in-flight CB lifetime
    //    (#1422 `allocExactHostBox` VM-backed NoCopy):
    //    (a) Load 16 tensors of 8 MiB + 4096 B (non-page-aligned exact > 64 KiB, ~128 MiB total).
    //    (b) Verify `active_memory` tracks exact logical bytes (not rounded up to 16 KiB pages).
    //    (c) Submit a GPU op (`mlx_add`) reading the VM-backed tensors and FREE the source arrays
    //        and map BEFORE `mlx_synchronize`, proving `GpuHold.drop` defers `mach_vm_deallocate`
    //        strictly until after the last in-flight command buffer finishes.
    //    (d) Verify exact GPU output AND macOS `resident_size` returns >= 96 MiB after unload.
    if (comptime @import("builtin").os.tag == .macos) {
        const Mach = struct {
            extern "c" var mach_task_self_: u32;
            extern "c" fn task_info(target_task: u32, flavor: i32, out: *anyopaque, count: *u32) i32;
            const BasicInfo = extern struct {
                virtual_size: u64,
                resident_size: u64,
                resident_size_max: u64,
                user_time: [2]i32,
                system_time: [2]i32,
                policy: i32,
                suspend_count: i32,
            };
            fn residentBytes() u64 {
                var info: BasicInfo = std.mem.zeroes(BasicInfo);
                var cnt: u32 = @sizeOf(BasicInfo) / @sizeOf(u32);
                const rc = task_info(mach_task_self_, 20, &info, &cnt); // MACH_TASK_BASIC_INFO = 20
                return if (rc == 0) info.resident_size else 0;
            }
        };
        const n_t: usize = 16;
        const t_bytes: usize = 8 * 1024 * 1024 + 4096; // non-page-aligned on 16 KiB Apple Silicon
        const t_elems: usize = t_bytes / @sizeOf(f32);
        var r_json: std.ArrayListUnmanaged(u8) = .empty;
        defer r_json.deinit(alloc);
        try r_json.append(alloc, '{');
        for (0..n_t) |i| {
            if (i > 0) try r_json.append(alloc, ',');
            try r_json.print(alloc, "\"w{d}\":{{\"dtype\":\"F32\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ i, t_elems, i * t_bytes, (i + 1) * t_bytes });
        }
        try r_json.append(alloc, '}');
        const r_len = u64Le(r_json.items.len);
        const r_path = try loadTmpPath(tmp, "rss_return.safetensors");
        defer alloc.free(r_path);
        {
            const blk_f32 = try alloc.alloc(f32, t_elems);
            defer alloc.free(blk_f32);
            @memset(blk_f32, 1.5);
            const blk = std.mem.sliceAsBytes(blk_f32);
            var parts: [n_t + 2][]const u8 = undefined;
            parts[0] = &r_len;
            parts[1] = r_json.items;
            for (0..n_t) |i| parts[i + 2] = blk;
            try writeTmpFile(tmp, "rss_return.safetensors", &parts);
        }

        _ = m.mlx_clear_cache();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
        var act_before: usize = 0;
        _ = m.mlx_get_active_memory(&act_before);

        var rss_loaded: u64 = 0;
        var rsum = m.mlx_array_new();
        defer _ = m.mlx_array_free(rsum);
        {
            var rmap: m.mlx_map_string_to_array = .{};
            var rmeta: m.mlx_map_string_to_string = .{};
            defer _ = m.mlx_map_string_to_array_free(rmap);
            defer _ = m.mlx_map_string_to_string_free(rmeta);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_load_safetensors(&rmap, &rmeta, r_path.ptr, s));
            const rvec = m.mlx_vector_array_new();
            defer _ = m.mlx_vector_array_free(rvec);
            var rarrs: [n_t]m.mlx_array = undefined;
            for (0..n_t) |i| {
                rarrs[i] = m.mlx_array_new();
                var kbuf: [16]u8 = @splat(0);
                _ = std.fmt.bufPrint(&kbuf, "w{d}", .{i}) catch unreachable;
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&rarrs[i], rmap, @ptrCast(&kbuf)));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_append_value(rvec, rarrs[i]));
            }
            defer for (rarrs) |ra| {
                _ = m.mlx_array_free(ra);
            };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_eval(rvec));
            var act_after: usize = 0;
            _ = m.mlx_get_active_memory(&act_after);
            try std.testing.expectEqual(@as(usize, n_t * t_bytes), act_after - act_before);
            // Submit GPU op (`mlx_add`) reading VM-backed inputs, record RSS while loaded, then
            // let `rarrs`/`rmap` drop BEFORE `mlx_synchronize` so `GpuHold` must keep VM pages
            // alive across the in-flight command buffer.
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&rsum, rarrs[0], rarrs[1], s));
            rss_loaded = Mach.residentBytes();
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
        const sum_data = m.mlx_array_data_float32(rsum).?;
        try std.testing.expectEqual(@as(f32, 3.0), sum_data[0]);
        try std.testing.expectEqual(@as(f32, 3.0), sum_data[t_elems - 1]);
        _ = m.mlx_array_free(rsum);
        rsum = m.mlx_array_new();
        _ = m.mlx_clear_cache();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
        const rss_freed = Mach.residentBytes();
        try std.testing.expect(rss_loaded > rss_freed);
        try std.testing.expect(rss_loaded - rss_freed >= 96 * 1024 * 1024);
    }

    // 10. Reversed slice (`a[::-1]`, negative stride) over a still-pending `.file_load` array.
    {
        const rv_vals = [_]f32{ 1.5, -2.0, 3.25, 4.0 };
        try writeMappedW(tmp, "rev_slice.safetensors", &rv_vals);
        const rv_path = try loadTmpPath(tmp, "rev_slice.safetensors");
        defer alloc.free(rv_path);
        var rv_map: m.mlx_map_string_to_array = .{};
        var rv_meta: m.mlx_map_string_to_string = .{};
        defer _ = m.mlx_map_string_to_array_free(rv_map);
        defer _ = m.mlx_map_string_to_string_free(rv_meta);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_load_safetensors(&rv_map, &rv_meta, rv_path.ptr, s));
        var rv_w = m.mlx_array_new();
        defer _ = m.mlx_array_free(rv_w);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&rv_w, rv_map, "w"));
        try std.testing.expect(m.isPendingFileLoadForTest(rv_w));
        const sl_start = [_]c_int{3};
        const sl_stop = [_]c_int{-5};
        const sl_stride = [_]c_int{-1};
        var rv_view = m.mlx_array_new();
        defer _ = m.mlx_array_free(rv_view);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&rv_view, rv_w, &sl_start, 1, &sl_stop, 1, &sl_stride, 1, s));
        var rv_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(rv_out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&rv_out, rv_view, one, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
        try std.testing.expect(!m.isPendingFileLoadForTest(rv_w));
        try std.testing.expectEqualSlices(f32, &.{ 5.0, 4.25, -1.0, 2.5 }, m.mlx_array_data_float32(rv_out).?[0..4]);
    }
    try case.finish();
}

/// Writes a safetensors file holding one f32[4] tensor "w". Spaces pad the header so the payload
/// starts at an 8-byte file offset, and the loaded "w" views the read-only mapping.
fn writeMappedW(tmp: anytype, name: []const u8, w_vals: *const [4]f32) !void {
    const json = "{\"w\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
    const header_bytes = comptime blk: {
        var buf: [std.mem.alignForward(usize, json.len, 8)]u8 = @splat(' ');
        @memcpy(buf[0..json.len], json);
        break :blk buf;
    };
    const header: []const u8 = &header_bytes;
    const len_b = u64Le(header.len);
    try writeTmpFile(tmp, name, &.{ &len_b, header, std.mem.sliceAsBytes(w_vals) });
}

/// Checks that two f32[4] arrays hold the same bits.
fn expectSameBits4(want: qs.mlx.mlx_array, got: qs.mlx.mlx_array) !void {
    const m = qs.mlx;
    const a = m.mlx_array_data_float32(want) orelse return error.NoData;
    const b = m.mlx_array_data_float32(got) orelse return error.NoData;
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(a[0..4]), std.mem.sliceAsBytes(b[0..4]));
}

/// out = w * x + 1, where `w` and the scalar 1 come from the payload.
const AffinePayload = struct { w: qs.mlx.mlx_array, one: qs.mlx.mlx_array };

fn affineClosure(res: *qs.mlx.mlx_vector_array, input: qs.mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
    const m = qs.mlx;
    const p: *const AffinePayload = @ptrCast(@alignCast(payload orelse return -1));
    const s = m.gpuStream();
    var x = m.mlx_array_new();
    defer _ = m.mlx_array_free(x);
    if (m.mlx_vector_array_get(&x, input, 0) != 0) return -1;
    var prod = m.mlx_array_new();
    defer _ = m.mlx_array_free(prod);
    if (m.mlx_multiply(&prod, p.w, x, s) != 0) return -1;
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    if (m.mlx_add(&out, prod, p.one, s) != 0) return -1;
    const out_vec = m.mlx_vector_array_new_value(out);
    if (out_vec.ctx == null) return -1;
    if (res.ctx != null) _ = m.mlx_vector_array_free(res.*);
    res.* = out_vec;
    return 0;
}

/// Applies `cls` to `x` and returns its one output, owned by the caller.
fn applyOne(cls: qs.mlx.mlx_closure, x: qs.mlx.mlx_array) !qs.mlx.mlx_array {
    const m = qs.mlx;
    const ins = m.mlx_vector_array_new_value(x);
    defer _ = m.mlx_vector_array_free(ins);
    var outs = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(outs);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&outs, cls, ins));
    try std.testing.expectEqual(@as(usize, 1), m.mlx_vector_array_size(outs));
    var y = m.mlx_array_new();
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&y, outs, 0));
    return y;
}

test "gpu: compiled calls and graph replays that only read a loaded array match the uncompiled call bit for bit" {
    const m = qs.mlx;
    defer m.shutdown();
    const alloc = std.testing.allocator;
    const s = m.gpuStream();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const w_vals = [_]f32{ 1.5, -2.0, 3.25, 4.0 };
    try writeMappedW(tmp, "ro.safetensors", &w_vals);
    const path = try loadTmpPath(tmp, "ro.safetensors");
    defer alloc.free(path);
    var arrays: m.mlx_map_string_to_array = .{};
    defer _ = m.mlx_map_string_to_array_free(arrays);
    var meta: m.mlx_map_string_to_string = .{};
    defer _ = m.mlx_map_string_to_string_free(meta);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_load_safetensors(&arrays, &meta, path.ptr, s));
    var w = m.mlx_array_new();
    defer _ = m.mlx_array_free(w);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&w, arrays, "w"));
    try std.testing.expect(m.isPendingFileLoadForTest(w));

    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x9160_0002 });
    defer case.deinit();
    const x1_vals = [_]f32{ 0.5, 3.0, -1.25, 2.0 };
    const x2_vals = [_]f32{ -4.0, 0.125, 7.5, -0.75 };
    const x1 = (try case.mlxInput("x1", .float32, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &x1_vals } })).mlx_arr.?;
    const x2 = (try case.mlxInput("x2", .float32, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &x2_vals } })).mlx_arr.?;
    const one = (try case.mlxScalar("one", .float32, .{ .literal_f32 = &.{1.0} })).mlx_arr.?;

    // The uncompiled call is the reference.
    var payload: AffinePayload = .{ .w = w, .one = one };
    const cls = m.mlx_closure_new_func_payload(affineClosure, &payload, null);
    defer _ = m.mlx_closure_free(cls);
    const ref1 = try applyOne(cls, x1);
    defer _ = m.mlx_array_free(ref1);
    const ref2 = try applyOne(cls, x2);
    defer _ = m.mlx_array_free(ref2);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
    const want1 = [_]f32{ 1.75, -5.0, -3.0625, 9.0 };
    try std.testing.expectEqualSlices(f32, &want1, m.mlx_array_data_float32(ref1).?[0..4]);

    // mlx_compile over the loaded weight: two calls, same bits.
    var compiled: m.mlx_closure = .{ .ctx = null };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&compiled, cls, false));
    defer _ = m.mlx_closure_free(compiled);
    for ([_]m.mlx_array{ x1, x2, x1 }, [_]m.mlx_array{ ref1, ref2, ref1 }) |x, ref| {
        const y = try applyOne(compiled, x);
        defer _ = m.mlx_array_free(y);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
        try expectSameBits4(ref, y);
    }

    // A captured graph with the loaded weight bound as a read-only replay input: it replays (both
    // replay entry points), so the read-only guard refuses only slots the graph writes.
    {
        var ng = m.NativeGraph.init(std.testing.allocator);
        defer ng.deinit();
        try ng.beginCaptureDefault();
        const dyn_w = try ng.bindDynamic(w);
        defer _ = m.mlx_array_free(dyn_w);
        const dyn_x = try ng.bindDynamic(x1);
        defer _ = m.mlx_array_free(dyn_x);
        var prod = m.mlx_array_new();
        defer _ = m.mlx_array_free(prod);
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&prod, dyn_w, dyn_x, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&y, prod, one, s));
        try ng.finalizeCapture(&.{y});
        try std.testing.expectEqualSlices(bool, &.{ false, false }, ng.input_is_write.items);

        var outs1 = [_]m.mlx_array{m.mlx_array_new()};
        defer _ = m.mlx_array_free(outs1[0]);
        var outs2 = [_]m.mlx_array{m.mlx_array_new()};
        defer _ = m.mlx_array_free(outs2[0]);
        _ = try ng.replayAndWait(&.{ w, x1 }, &outs1);
        _ = try ng.replayAsync(&.{ w, x2 }, &outs2);
        try m.syncAll();
        try expectSameBits4(ref1, outs1[0]);
        try expectSameBits4(ref2, outs2[0]);
    }

    // A captured graph that holds the loaded weight as a constant replays too.
    {
        var ng = m.NativeGraph.init(std.testing.allocator);
        defer ng.deinit();
        try ng.beginCaptureDefault();
        const dyn_x = try ng.bindDynamic(x1);
        defer _ = m.mlx_array_free(dyn_x);
        var prod = m.mlx_array_new();
        defer _ = m.mlx_array_free(prod);
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&prod, w, dyn_x, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&y, prod, one, s));
        try ng.finalizeCapture(&.{y});

        for ([_]m.mlx_array{ x2, x1 }, [_]m.mlx_array{ ref2, ref1 }) |x, ref| {
            var outs = [_]m.mlx_array{m.mlx_array_new()};
            defer _ = m.mlx_array_free(outs[0]);
            _ = try ng.replayAndWait(&.{x}, &outs);
            try expectSameBits4(ref, outs[0]);
        }
    }

    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
    try std.testing.expectEqualSlices(f32, &w_vals, m.mlx_array_data_float32(w).?[0..4]);
    try case.finish();
}

test "gpu: zero-byte tensors saved by mlx_save_safetensors load back with their shapes" {
    const m = qs.mlx;
    defer m.shutdown();
    const alloc = std.testing.allocator;
    const s = m.gpuStream();
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x9160_0003 });
    defer case.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // Stock's test_load.py round-trips these shapes; "c" has bytes between them.
    const shapes = [_][]const c_int{ &.{0}, &.{ 0, 3 }, &.{ 3, 0 }, &.{ 2, 0, 4 } };
    const names = [_][:0]const u8{ "a", "b", "d", "e" };
    const saved = m.mlx_map_string_to_array_new();
    defer _ = m.mlx_map_string_to_array_free(saved);
    for (shapes, names) |shp, name| {
        var z = m.mlx_array_new();
        defer _ = m.mlx_array_free(z);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&z, shp.ptr, shp.len, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(saved, name, z));
    }
    const c_vals = [_]f32{ 1.5, -2.0 };
    const c_arr = (try case.mlxInput("c", .float32, &.{2}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &c_vals } })).mlx_arr.?;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(saved, "c", c_arr));
    const path = try loadTmpPath(tmp, "zero.safetensors");
    defer alloc.free(path);
    const no_meta = m.mlx_map_string_to_string_new();
    defer _ = m.mlx_map_string_to_string_free(no_meta);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_save_safetensors(path.ptr, saved, no_meta));

    var arrays: m.mlx_map_string_to_array = .{};
    defer _ = m.mlx_map_string_to_array_free(arrays);
    var meta: m.mlx_map_string_to_string = .{};
    defer _ = m.mlx_map_string_to_string_free(meta);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_load_safetensors(&arrays, &meta, path.ptr, s));
    var got = m.mlx_array_new();
    defer _ = m.mlx_array_free(got);
    for (shapes, names) |shp, name| {
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&got, arrays, name));
        try std.testing.expectEqual(m.mlx_dtype.float32, m.mlx_array_dtype(got));
        try std.testing.expectEqualSlices(c_int, shp, m.mlx_array_shape(got)[0..shp.len]);
        try std.testing.expectEqual(@as(usize, 0), m.mlx_array_size(got));
    }
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&got, arrays, "c"));
    try std.testing.expectEqualSlices(f32, &c_vals, m.mlx_array_data_float32(got).?[0..2]);
    try case.finish();
}

test "gpu: mlx_load_safetensors refuses a header with a duplicate key" {
    const m = qs.mlx;
    defer m.shutdown();
    const alloc = std.testing.allocator;
    const s = m.gpuStream();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const a0 = "\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}";
    const a1 = "\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[1,2]}";
    const b1 = "\"b\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[1,2]}";
    const Case = struct { name: []const u8, json: []const u8, loads: bool };
    const cases = [_]Case{
        // The control: the same file with distinct keys loads.
        .{ .name = "distinct", .json = "{\"__metadata__\":{\"k\":\"v\"}," ++ a0 ++ "," ++ b1 ++ "}", .loads = true },
        // Stock (nlohmann JSON) keeps the last value of a repeated key; Quicksilver refuses the file.
        .{ .name = "tensor_twice", .json = "{" ++ a0 ++ "," ++ a1 ++ "}", .loads = false },
        .{ .name = "metadata_twice", .json = "{\"__metadata__\":{\"k\":\"v\"},\"__metadata__\":{\"k\":\"w\"}," ++ a0 ++ "}", .loads = false },
        .{ .name = "metadata_key_twice", .json = "{\"__metadata__\":{\"k\":\"v\",\"k\":\"w\"}," ++ a0 ++ "}", .loads = false },
        .{ .name = "field_twice", .json = "{\"a\":{\"dtype\":\"U8\",\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", .loads = false },
    };
    const payload = [_]u8{ 0x11, 0x22 };
    for (cases) |c| {
        errdefer std.debug.print("duplicate-key case {s}\n", .{c.name});
        const len_b = u64Le(c.json.len);
        try writeTmpFile(tmp, c.name, &.{ &len_b, c.json, &payload });
        const p = try loadTmpPath(tmp, c.name);
        defer alloc.free(p);
        var arrays: m.mlx_map_string_to_array = .{};
        defer _ = m.mlx_map_string_to_array_free(arrays);
        var meta: m.mlx_map_string_to_string = .{};
        defer _ = m.mlx_map_string_to_string_free(meta);
        const rc = m.mlx_load_safetensors(&arrays, &meta, p.ptr, s);
        if (c.loads) {
            try std.testing.expectEqual(@as(c_int, 0), rc);
            var got = m.mlx_array_new();
            defer _ = m.mlx_array_free(got);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&got, arrays, "a"));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&got, arrays, "b"));
        } else {
            try std.testing.expect(rc != 0);
        }
    }
}

test "gpu: #1059 PR B lazy init ops allocate zero active memory until read and preserve exact bits" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    // Clear any cached slabs before measuring baseline active & cache memory.
    _ = m.mlx_clear_cache();
    var active0: usize = 0;
    var cache0: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&active0));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_cache_memory(&cache0));

    // 1. Red-first core claim: constructing large random/zeros/ones/full/arange tensors and
    //    quantizing them (simulating Model(config) + nn.quantize before load_weights) MUST
    //    allocate 0 active GPU bytes and report is_available == false.
    {
        const ctx = try m.getContext();
        var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4b0c });
        defer case.deinit();

        const sh_w = [_]c_int{ 512, 1024 }; // 2 MiB f32 / 1 MiB bf16
        const lo = (try case.mlxScalar("lo", .float32, .{ .literal_f32 = &.{-0.1} })).mlx_arr.?;
        const hi = (try case.mlxScalar("hi", .float32, .{ .literal_f32 = &.{0.1} })).mlx_arr.?;
        const fill_v = (try case.mlxScalar("fill_v", .float32, .{ .literal_f32 = &.{3.25} })).mlx_arr.?;
        const empty_key = m.mlx_array_new();
        defer _ = m.mlx_array_free(empty_key);
        const empty_gs = m.mlx_array_new();
        defer _ = m.mlx_array_free(empty_gs);

        var act_after_scalars: usize = 0;
        var cache_after_scalars: usize = 0;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&act_after_scalars));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_cache_memory(&cache_after_scalars));

        var u_bf16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(u_bf16);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_uniform(&u_bf16, lo, hi, &sh_w, 2, .bfloat16, empty_key, gs));

        var n_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(n_f32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal(&n_f32, &sh_w, 2, .float32, 0.0, 0.02, empty_key, gs));

        var z_bf16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(z_bf16);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&z_bf16, &sh_w, 2, .bfloat16, gs));

        var o_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(o_f32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&o_f32, &sh_w, 2, .float32, gs));

        var f_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(f_f32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&f_f32, &sh_w, 2, fill_v, .float32, gs));

        var ar_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(ar_f32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&ar_f32, 0.0, 65536.0, 1.0, .float32, gs));

        var q_affine = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(q_affine);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&q_affine, u_bf16, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", empty_gs, gs));

        var q_mxfp4 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(q_mxfp4);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&q_mxfp4, n_f32, .{ .value = 32, .has_value = true }, .{ .value = 4, .has_value = true }, "mxfp4", empty_gs, gs));

        // Zero active memory allocated for all lazy init + quantize placeholders.
        var act_lazy: usize = 0;
        var cache_lazy: usize = 0;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&act_lazy));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_cache_memory(&cache_lazy));
        try std.testing.expectEqual(act_after_scalars, act_lazy);
        try std.testing.expectEqual(cache_after_scalars, cache_lazy);

        // Lazy arrays report unavailable before materialization.
        try std.testing.expect(!m.arrayIsAvailable(u_bf16));
        try std.testing.expect(!m.arrayIsAvailable(n_f32));
        try std.testing.expect(!m.arrayIsAvailable(z_bf16));
        try std.testing.expect(!m.arrayIsAvailable(o_f32));
        try std.testing.expect(!m.arrayIsAvailable(f_f32));
        try std.testing.expect(!m.arrayIsAvailable(ar_f32));
        var qa0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(qa0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&qa0, q_affine, 0));
        try std.testing.expect(!m.arrayIsAvailable(qa0));
        try std.testing.expectEqual(@as(usize, 2), m.mlx_array_ndim(qa0));
        try std.testing.expectEqual(@as(c_int, 512), m.mlx_array_dim(qa0, 0));
        try std.testing.expectEqual(@as(c_int, 128), m.mlx_array_dim(qa0, 1));
        try case.finish();
    }

    // Dropping all unmaterialized placeholders leaves active and cache memory untouched.
    var act_dropped: usize = 0;
    var cache_dropped: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&act_dropped));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_cache_memory(&cache_dropped));
    try std.testing.expectEqual(active0, act_dropped);
    try std.testing.expectEqual(cache0, cache_dropped);

    // 2. Call-time RNG key capture & exact bit parity vs immediate eager eval (even when global
    //    seed is overwritten and arrays are materialized in reverse order).
    {
        const ctx = try m.getContext();
        var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4b0d });
        defer case.deinit();

        const sh = [_]c_int{ 8, 64 };
        const n_elem: usize = 8 * 64;
        const lo = (try case.mlxScalar("lo2", .float32, .{ .literal_f32 = &.{-2.0} })).mlx_arr.?;
        const hi = (try case.mlxScalar("hi2", .float32, .{ .literal_f32 = &.{3.0} })).mlx_arr.?;
        const empty_key = m.mlx_array_new();
        defer _ = m.mlx_array_free(empty_key);
        const empty_gs = m.mlx_array_new();
        defer _ = m.mlx_array_free(empty_gs);

        // Reference: seed(42), create and immediately materialize each array in order.
        _ = m.mlx_random_seed(42);
        var ref_u1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(ref_u1);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_uniform(&ref_u1, lo, hi, &sh, 2, .float32, empty_key, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ref_u1));

        var ref_u2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(ref_u2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_uniform(&ref_u2, lo, hi, &sh, 2, .bfloat16, empty_key, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ref_u2));

        var ref_n1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(ref_n1);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal(&ref_n1, &sh, 2, .float32, 0.5, 1.5, empty_key, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ref_n1));

        var ref_q = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(ref_q);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&ref_q, ref_u2, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", empty_gs, gs));

        // Lazy: seed(42), create all 3 + quantize(u2), overwrite global seed, materialize in REVERSE order.
        _ = m.mlx_random_seed(42);
        var lazy_u1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(lazy_u1);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_uniform(&lazy_u1, lo, hi, &sh, 2, .float32, empty_key, gs));

        var lazy_u2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(lazy_u2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_uniform(&lazy_u2, lo, hi, &sh, 2, .bfloat16, empty_key, gs));

        var lazy_n1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(lazy_n1);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal(&lazy_n1, &sh, 2, .float32, 0.5, 1.5, empty_key, gs));

        var lazy_q = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(lazy_q);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&lazy_q, lazy_u2, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", empty_gs, gs));

        _ = m.mlx_random_seed(999999);

        // Materialize in reverse order: lazy_q -> lazy_n1 -> lazy_u2 -> lazy_u1.
        for (0..3) |qi| {
            var ra = m.mlx_array_new();
            defer _ = m.mlx_array_free(ra);
            var la = m.mlx_array_new();
            defer _ = m.mlx_array_free(la);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&ra, ref_q, qi));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&la, lazy_q, qi));
            const nb = m.mlx_array_nbytes(ra);
            try std.testing.expectEqual(nb, m.mlx_array_nbytes(la));
            try std.testing.expectEqualSlices(u8, m.mlx_array_data_uint8(ra).?[0..nb], m.mlx_array_data_uint8(la).?[0..nb]);
        }
        try std.testing.expectEqualSlices(u8, m.mlx_array_data_uint8(ref_n1).?[0 .. n_elem * 4], m.mlx_array_data_uint8(lazy_n1).?[0 .. n_elem * 4]);
        try std.testing.expectEqualSlices(u8, m.mlx_array_data_uint8(ref_u2).?[0 .. n_elem * 2], m.mlx_array_data_uint8(lazy_u2).?[0 .. n_elem * 2]);
        try std.testing.expectEqualSlices(u8, m.mlx_array_data_uint8(ref_u1).?[0 .. n_elem * 4], m.mlx_array_data_uint8(lazy_u1).?[0 .. n_elem * 4]);
        try case.finish();
    }

    // 3. View hazards: sibling reshape/transpose views + slice + as_strided of a lazy root
    //    must preserve exact bits and byte offsets on both CPU and GPU after materialization.
    {
        var lazy_ar = m.mlx_array_new();
        defer _ = m.mlx_array_free(lazy_ar);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&lazy_ar, 0.0, 64.0, 1.0, .float32, gs));
        try std.testing.expect(!m.arrayIsAvailable(lazy_ar));

        // Sibling views created BEFORE materialization.
        var v_reshape = m.mlx_array_new();
        defer _ = m.mlx_array_free(v_reshape);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&v_reshape, lazy_ar, &[_]c_int{ 8, 8 }, 2, gs));

        var v_trans = m.mlx_array_new();
        defer _ = m.mlx_array_free(v_trans);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&v_trans, v_reshape, gs));

        // Slice with non-zero start and stride > 1 created BEFORE materialization.
        var v_slice = m.mlx_array_new();
        defer _ = m.mlx_array_free(v_slice);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&v_slice, lazy_ar, &[_]c_int{10}, 1, &[_]c_int{30}, 1, &[_]c_int{2}, 1, gs));

        // as_strided with non-zero offset created BEFORE materialization.
        var v_strided = m.mlx_array_new();
        defer _ = m.mlx_array_free(v_strided);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&v_strided, lazy_ar, &[_]c_int{ 3, 4 }, 2, &[_]i64{ 5, 1 }, 2, 7, gs));

        // Still lazy after creating all four views.
        try std.testing.expect(!m.arrayIsAvailable(lazy_ar));

        // Materialize through `v_reshape` ONLY; sibling `v_trans`, `v_slice`, and `v_strided`
        // must all sync their backing buffer + relative byte offset cleanly on CPU and GPU.
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(v_reshape));
        try std.testing.expect(m.arrayIsAvailable(lazy_ar));

        // Check `v_slice` via GPU copy (tests GPU byte_offset sync) + CPU read.
        var slice_copy = m.mlx_array_new();
        defer _ = m.mlx_array_free(slice_copy);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&slice_copy, v_slice, gs));
        const sp = m.mlx_array_data_float32(slice_copy).?;
        for (0..10) |i| {
            try std.testing.expectEqual(@as(f32, @floatFromInt(10 + i * 2)), sp[i]);
        }

        // Check `v_strided` via GPU copy (tests as_strided offset + strides sync).
        var strided_copy = m.mlx_array_new();
        defer _ = m.mlx_array_free(strided_copy);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&strided_copy, v_strided, gs));
        const stp = m.mlx_array_data_float32(strided_copy).?;
        for (0..3) |r| {
            for (0..4) |c| {
                try std.testing.expectEqual(@as(f32, @floatFromInt(7 + r * 5 + c)), stp[r * 4 + c]);
            }
        }

        // Check sibling `v_trans` via GPU copy (preserves transposed strides [1, 8], #1441).
        var trans_copy = m.mlx_array_new();
        defer _ = m.mlx_array_free(trans_copy);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&trans_copy, v_trans, gs));
        const ts = m.mlx_array_strides(trans_copy);
        try std.testing.expectEqual(@as(usize, 1), ts[0]);
        try std.testing.expectEqual(@as(usize, 8), ts[1]);
        const tp = m.mlx_array_data_float32(trans_copy).?;
        for (0..8) |r| {
            for (0..8) |c| {
                try std.testing.expectEqual(@as(f32, @floatFromInt(c * 8 + r)), tp[r * ts[0] + c * ts[1]]);
            }
        }
    }

    // 4. `mlx_eval`, `mlx_async_eval`, and `mlx_array_eval` must materialize lazy arrays even
    //    when `g_rt == null` (after `shutdown()`).
    m.shutdown();
    {
        var lazy_z = m.mlx_array_new();
        defer _ = m.mlx_array_free(lazy_z);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&lazy_z, &[_]c_int{ 4, 4 }, 2, .float32, gs));
        try std.testing.expect(!m.arrayIsAvailable(lazy_z));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(lazy_z));
        try std.testing.expect(m.arrayIsAvailable(lazy_z));
        const zp = m.mlx_array_data_float32(lazy_z).?;
        for (0..16) |i| try std.testing.expectEqual(@as(f32, 0.0), zp[i]);
    }
    m.shutdown();
    {
        var lazy_o = m.mlx_array_new();
        defer _ = m.mlx_array_free(lazy_o);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&lazy_o, &[_]c_int{8}, 1, .float32, gs));
        const arrs = [_]m.mlx_array{lazy_o};
        const vec = m.mlx_vector_array_new_data(&arrs, 1);
        defer _ = m.mlx_vector_array_free(vec);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_eval(vec));
        try std.testing.expect(m.arrayIsAvailable(lazy_o));
        const op = m.mlx_array_data_float32(lazy_o).?;
        for (0..8) |i| try std.testing.expectEqual(@as(f32, 1.0), op[i]);
    }
    m.shutdown();
    {
        var lazy_ar2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(lazy_ar2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&lazy_ar2, 10.0, 2.0, -2.0, .int32, gs));
        const arrs = [_]m.mlx_array{lazy_ar2};
        const vec = m.mlx_vector_array_new_data(&arrs, 1);
        defer _ = m.mlx_vector_array_free(vec);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_async_eval(vec));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        try std.testing.expect(m.arrayIsAvailable(lazy_ar2));
        const ap = m.mlx_array_data_int32(lazy_ar2).?;
        try std.testing.expectEqualSlices(i32, &[_]i32{ 10, 8, 6, 4 }, ap[0..4]);
    }

    // 5. Custom Metal kernel (`mlx_fast_metal_kernel_apply`) consuming a lazy array and a lazy slice view.
    {
        var lazy_in = m.mlx_array_new();
        defer _ = m.mlx_array_free(lazy_in);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&lazy_in, 1.0, 17.0, 1.0, .float32, gs));
        var lazy_in_slice = m.mlx_array_new();
        defer _ = m.mlx_array_free(lazy_in_slice);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&lazy_in_slice, lazy_in, &[_]c_int{4}, 1, &[_]c_int{12}, 1, &[_]c_int{1}, 1, gs));
        try std.testing.expect(!m.arrayIsAvailable(lazy_in));

        const in_names_arr = [_]?[*:0]const u8{"x"};
        const in_names = m.mlx_vector_string_new_data(&in_names_arr, in_names_arr.len);
        defer _ = m.mlx_vector_string_free(in_names);
        const out_names_arr = [_]?[*:0]const u8{"y"};
        const out_names = m.mlx_vector_string_new_data(&out_names_arr, out_names_arr.len);
        defer _ = m.mlx_vector_string_free(out_names);

        const kern = m.mlx_fast_metal_kernel_new(
            "lazy_in_double",
            in_names,
            out_names,
            "uint i = thread_position_in_grid.x; y[i] = x[i] * 2.0f;",
            "",
            true,
            false,
        );
        defer _ = m.mlx_fast_metal_kernel_free(kern);

        const cfg = m.mlx_fast_metal_kernel_config_new();
        defer _ = m.mlx_fast_metal_kernel_config_free(cfg);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(cfg, 8, 1, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_thread_group(cfg, 8, 1, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{8}, 1, .float32));

        const ins_arr = [_]m.mlx_array{lazy_in_slice};
        const ins_vec = m.mlx_vector_array_new_data(&ins_arr, 1);
        defer _ = m.mlx_vector_array_free(ins_vec);
        var outs_vec = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(outs_vec);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&outs_vec, kern, ins_vec, cfg, gs));

        var y_arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_arr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&y_arr, outs_vec, 0));
        const yp = m.mlx_array_data_float32(y_arr).?;
        for (0..8) |i| {
            try std.testing.expectEqual(@as(f32, @floatFromInt((5 + i) * 2)), yp[i]);
        }
    }

    // 6. `mlx_save_safetensors` on a lazy array and a strided view of a lazy array.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();

        var lazy_a = m.mlx_array_new();
        defer _ = m.mlx_array_free(lazy_a);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&lazy_a, 0.0, 16.0, 1.0, .float32, gs));
        var lazy_s = m.mlx_array_new();
        defer _ = m.mlx_array_free(lazy_s);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&lazy_s, lazy_a, &[_]c_int{2}, 1, &[_]c_int{14}, 1, &[_]c_int{3}, 1, gs));
        try std.testing.expect(!m.arrayIsAvailable(lazy_a));

        const smap = m.mlx_map_string_to_array_new();
        defer _ = m.mlx_map_string_to_array_free(smap);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(smap, "full", lazy_a));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(smap, "strided", lazy_s));
        const meta = m.mlx_map_string_to_string_new();
        defer _ = m.mlx_map_string_to_string_free(meta);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_string_insert(meta, "format", "pt"));

        const path_z = try std.fmt.allocPrintSentinel(std.testing.allocator, ".zig-cache/tmp/{s}/lazy.safetensors", .{&tmp.sub_path}, 0);
        defer std.testing.allocator.free(path_z);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_save_safetensors(path_z.ptr, smap, meta));

        var sf = try qs.weights.SafetensorsFile.openHostReadOnly(std.testing.allocator, path_z);
        defer sf.deinit();
        const full_bytes = sf.getBytes("full") orelse return error.TestUnexpectedResult;
        const strided_bytes = sf.getBytes("strided") orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(@as(usize, 16 * 4), full_bytes.len);
        const expected_full = [_]f32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&expected_full), full_bytes);
        try std.testing.expectEqual(@as(usize, 4 * 4), strided_bytes.len);
        const expected_strided = [_]f32{ 2.0, 5.0, 8.0, 11.0 };
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&expected_strided), strided_bytes);
    }

    // 7. Explicit `mlx_random_key`, lazy scalar `mlx_full`, and `mxfp4` `mlx_quantize` bit-exact parity.
    {
        var k_expl = m.mlx_array_new();
        defer _ = m.mlx_array_free(k_expl);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_key(&k_expl, 0x1234_5678_9ABC_DEF0));

        const sh_mx = [_]c_int{ 8, 64 };
        var ref_w = m.mlx_array_new();
        defer _ = m.mlx_array_free(ref_w);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal(&ref_w, &sh_mx, 2, .bfloat16, 0.0, 1.0, k_expl, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ref_w));
        var ref_mx = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(ref_mx);
        const empty_gs2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(empty_gs2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&ref_mx, ref_w, .{ .value = 32, .has_value = true }, .{ .value = 4, .has_value = true }, "mxfp4", empty_gs2, gs));

        var lazy_w = m.mlx_array_new();
        defer _ = m.mlx_array_free(lazy_w);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal(&lazy_w, &sh_mx, 2, .bfloat16, 0.0, 1.0, k_expl, gs));
        var lazy_mx = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(lazy_mx);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&lazy_mx, lazy_w, .{ .value = 32, .has_value = true }, .{ .value = 4, .has_value = true }, "mxfp4", empty_gs2, gs));
        try std.testing.expect(!m.arrayIsAvailable(lazy_w));

        for (0..2) |qi| {
            var ra = m.mlx_array_new();
            defer _ = m.mlx_array_free(ra);
            var la = m.mlx_array_new();
            defer _ = m.mlx_array_free(la);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&ra, ref_mx, qi));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&la, lazy_mx, qi));
            const nb = m.mlx_array_nbytes(ra);
            try std.testing.expectEqual(nb, m.mlx_array_nbytes(la));
            try std.testing.expectEqualSlices(u8, m.mlx_array_data_uint8(ra).?[0..nb], m.mlx_array_data_uint8(la).?[0..nb]);
        }

        // `mlx_full` consuming a lazy 1-element scalar value.
        var lazy_scalar = m.mlx_array_new();
        defer _ = m.mlx_array_free(lazy_scalar);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&lazy_scalar, &[_]c_int{1}, 1, .float32, gs));
        var full_from_lazy = m.mlx_array_new();
        defer _ = m.mlx_array_free(full_from_lazy);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&full_from_lazy, &[_]c_int{16}, 1, lazy_scalar, .float32, gs));
        try std.testing.expect(!m.arrayIsAvailable(full_from_lazy));
        const fp = m.mlx_array_data_float32(full_from_lazy).?;
        for (0..16) |i| try std.testing.expectEqual(@as(f32, 1.0), fp[i]);
    }
}

test "gpu: #1059 PR B slice and as_strided of a pre-materialization view after root eval" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    var root = m.mlx_array_new();
    defer _ = m.mlx_array_free(root);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&root, 0.0, 64.0, 1.0, .float32, gs));
    var v = m.mlx_array_new();
    defer _ = m.mlx_array_free(v);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&v, root, &[_]c_int{ 8, 8 }, 2, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(root));

    var s = m.mlx_array_new();
    defer _ = m.mlx_array_free(s);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&s, v, &[_]c_int{ 2, 0 }, 2, &[_]c_int{ 8, 8 }, 2, &[_]c_int{ 1, 1 }, 2, gs));
    var sc = m.mlx_array_new();
    defer _ = m.mlx_array_free(sc);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&sc, s, gs));
    const sp = m.mlx_array_data_float32(sc).?;
    for (0..48) |i| try std.testing.expectEqual(@as(f32, @floatFromInt(16 + i)), sp[i]);

    var root2 = m.mlx_array_new();
    defer _ = m.mlx_array_free(root2);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&root2, 0.0, 64.0, 1.0, .float32, gs));
    var v3 = m.mlx_array_new();
    defer _ = m.mlx_array_free(v3);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&v3, root2, &[_]c_int{ 8, 8 }, 2, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(root2));
    var st = m.mlx_array_new();
    defer _ = m.mlx_array_free(st);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&st, v3, &[_]c_int{ 3, 4 }, 2, &[_]i64{ 5, 1 }, 2, 7, gs));
    var stc = m.mlx_array_new();
    defer _ = m.mlx_array_free(stc);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&stc, st, gs));
    const stp = m.mlx_array_data_float32(stc).?;
    for (0..3) |r| {
        for (0..4) |c| {
            try std.testing.expectEqual(@as(f32, @floatFromInt(7 + r * 5 + c)), stp[r * 4 + c]);
        }
    }
}

test "gpu: #1059 PR B mlx_full scalar from a pre-materialization view after root eval" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    var one = m.mlx_array_new();
    defer _ = m.mlx_array_free(one);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&one, &[_]c_int{ 1, 1 }, 2, .float32, gs));
    var v = m.mlx_array_new();
    defer _ = m.mlx_array_free(v);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&v, one, &[_]c_int{1}, 1, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(one));

    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&out, &[_]c_int{4}, 1, v, .float32, gs));
    const p = m.mlx_array_data_float32(out).?;
    for (0..4) |i| try std.testing.expectEqual(@as(f32, 1.0), p[i]);
}

test "gpu: #1059 PR B mlx_pad and slice_update with a pre-materialization view after root eval" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    // 1. `mlx_pad` with pad_value from a pre-materialization view after root eval.
    {
        const ctx = try m.getContext();
        var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4b0e });
        defer case.deinit();

        const pv_in = (try case.mlxScalar("pv_in", .float32, .{ .literal_f32 = &.{7.5} })).mlx_arr.?;
        var pv_root = m.mlx_array_new();
        defer _ = m.mlx_array_free(pv_root);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&pv_root, &[_]c_int{ 1, 1 }, 2, pv_in, .float32, gs));
        var pv_view = m.mlx_array_new();
        defer _ = m.mlx_array_free(pv_view);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&pv_view, pv_root, &[_]c_int{1}, 1, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(pv_root));

        var base = m.mlx_array_new();
        defer _ = m.mlx_array_free(base);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&base, 1.0, 5.0, 1.0, .float32, gs));
        var padded = m.mlx_array_new();
        defer _ = m.mlx_array_free(padded);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad(
            &padded,
            base,
            &[_]c_int{0},
            1,
            &[_]c_int{1},
            1,
            &[_]c_int{2},
            1,
            pv_view,
            "constant",
            gs,
        ));
        const pp = m.mlx_array_data_float32(padded).?;
        try std.testing.expectEqualSlices(f32, &[_]f32{ 7.5, 1.0, 2.0, 3.0, 4.0, 7.5, 7.5 }, pp[0..7]);
        try case.finish();
    }

    // 2. `qsSliceUpdateDonate` + `mlx_slice_update` with an update from a pre-materialization view after root eval.
    {
        var upd_root = m.mlx_array_new();
        defer _ = m.mlx_array_free(upd_root);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&upd_root, 10.0, 14.0, 1.0, .float32, gs));
        var upd_view = m.mlx_array_new();
        defer _ = m.mlx_array_free(upd_view);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&upd_view, upd_root, &[_]c_int{ 2, 2 }, 2, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(upd_root));

        // Sole-owner pooled buffer destination so `qsSliceUpdateDonate` enters its alias check.
        var dst_lazy = m.mlx_array_new();
        defer _ = m.mlx_array_free(dst_lazy);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&dst_lazy, &[_]c_int{ 4, 2 }, 2, .float32, gs));
        var dst = m.mlx_array_new();
        defer _ = m.mlx_array_free(dst);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&dst, dst_lazy, gs));

        var donated = m.mlx_array_new();
        defer _ = m.mlx_array_free(donated);
        try std.testing.expectEqual(@as(c_int, 0), m.qsSliceUpdateDonate(
            &donated,
            dst,
            upd_view,
            &[_]c_int{ 1, 0 },
            2,
            &[_]c_int{ 3, 2 },
            2,
            &[_]c_int{ 1, 1 },
            2,
            gs,
        ));
        const dp = m.mlx_array_data_float32(donated).?;
        try std.testing.expectEqualSlices(f32, &[_]f32{ 0, 0, 10, 11, 12, 13, 0, 0 }, dp[0..8]);
    }
}

test "gpu: #1059 PR B lazy mlx_random_normal_broadcast and mlx_stop_gradient" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_4b0f });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .U = 1 }, .{ .one = &.{.U} });

    _ = m.mlx_clear_cache();
    const sh = [_]c_int{ 64, 1024 }; // 256 KiB f32
    const loc_s = (try case.mlxScalar("loc_s", .float32, .{ .literal_f32 = &.{0.25} })).mlx_arr.?;
    const scale_s = (try case.mlxScalar("scale_s", .float32, .{ .literal_f32 = &.{0.5} })).mlx_arr.?;
    const empty_key = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty_key);

    // 1. Red-first: mlx_random_normal_broadcast with non-null loc/scale allocates 0 active bytes
    //    and reports unavailable until read; stop_gradient view stays lazy and shares backing on eval.
    var act_before: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&act_before));

    _ = m.mlx_random_seed(777);
    var lazy_nb = m.mlx_array_new();
    defer _ = m.mlx_array_free(lazy_nb);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal_broadcast(&lazy_nb, &sh, 2, .float32, loc_s, scale_s, empty_key, gs));

    var sg = m.mlx_array_new();
    defer _ = m.mlx_array_free(sg);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_stop_gradient(&sg, lazy_nb, gs));

    var act_after: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&act_after));
    try std.testing.expectEqual(act_before, act_after);
    try std.testing.expect(!m.arrayIsAvailable(lazy_nb));
    try std.testing.expect(!m.arrayIsAvailable(sg));

    // Overwrite global RNG seed before materializing to prove call-time key capture.
    _ = m.mlx_random_seed(123456);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sg));
    try std.testing.expect(m.arrayIsAvailable(lazy_nb));
    try std.testing.expect(m.arrayIsAvailable(sg));
    // `mlx_stop_gradient` must share the materialized backing buffer with `lazy_nb`.
    try std.testing.expectEqual(m.arrayTensorForTest(lazy_nb).?.mtlBuf().?, m.arrayTensorForTest(sg).?.mtlBuf().?);

    // 2. Bit-exact parity against immediate eval with the same seed and broadcast 1-D loc/scale.
    const loc_v_data = [_]f32{ -1.0, 0.5, 2.0, -0.25 };
    const scale_v_data = [_]f32{ 0.5, 1.5, 0.25, 2.0 };
    const loc_v = (try case.mlxInput("loc_v", .float32, &.{ 1, 4 }, .{ .set = .{ .literal_f32 = &loc_v_data } })).mlx_arr.?;
    const scale_v = (try case.mlxInput("scale_v", .float32, &.{ 1, 4 }, .{ .set = .{ .literal_f32 = &scale_v_data } })).mlx_arr.?;
    const sh2 = [_]c_int{ 8, 4 };

    _ = m.mlx_random_seed(2026);
    var ref_nb = m.mlx_array_new();
    defer _ = m.mlx_array_free(ref_nb);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal_broadcast(&ref_nb, &sh2, 2, .bfloat16, loc_v, scale_v, empty_key, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ref_nb));

    _ = m.mlx_random_seed(2026);
    var lazy_nb2 = m.mlx_array_new();
    defer _ = m.mlx_array_free(lazy_nb2);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal_broadcast(&lazy_nb2, &sh2, 2, .bfloat16, loc_v, scale_v, empty_key, gs));
    try std.testing.expect(!m.arrayIsAvailable(lazy_nb2));
    _ = m.mlx_random_seed(999999);
    const nb_bytes = m.mlx_array_nbytes(ref_nb);
    try std.testing.expectEqualSlices(u8, m.mlx_array_data_uint8(ref_nb).?[0..nb_bytes], m.mlx_array_data_uint8(lazy_nb2).?[0..nb_bytes]);
    try case.finish();
}

test "#1259 mlx_gather: single dispatch for 3-index int64/narrow/strided gathers, and the mixed-index refusal" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x1259_0001 });
    defer case.deinit();

    // Source 3D int32 [4, 6, 5] with unique element values a[i,j,k] = i*100 + j*10 + k.
    var src_host: [4 * 6 * 5]i32 = undefined;
    for (0..4) |i| {
        for (0..6) |j| {
            for (0..5) |k| {
                src_host[(i * 6 + j) * 5 + k] = @intCast(i * 100 + j * 10 + k);
            }
        }
    }
    const src = (try case.mlxInput("src", .int32, &.{ 4, 6, 5 }, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = &src_host } })).mlx_arr.?;

    // Verify live values for narrow negative int8/int16 indices (kills negative-offset mutant)
    // and out-of-range 64-bit indices including high-word non-zero with valid low 32 bits
    // (kills 64-bit-to-32-bit truncation mutant).
    const n8_host = [_]i8{ -1, 0, -4, 2 };
    const n16_host = [_]i16{ -2, 3, -6, 1 };
    const n8 = (try case.mlxInput("n8", .int8, &.{ 2, 2 }, .{ .layout = .packed_no_contract, .set = .{ .literal_i8 = &n8_host } })).mlx_arr.?;
    const n16 = (try case.mlxInput("n16", .int16, &.{ 2, 2 }, .{ .layout = .packed_no_contract, .set = .{ .literal_i16 = &n16_host } })).mlx_arr.?;
    const vec_narrow = m.mlx_vector_array_new_data(&[_]m.mlx_array{ n8, n16 }, 2);
    defer _ = m.mlx_vector_array_free(vec_narrow);
    const axes2 = [_]c_int{ 0, 1 };
    const slice_narrow = [_]c_int{ 1, 1, 5 };
    var out_narrow = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_narrow);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_gather(&out_narrow, src, vec_narrow, &axes2, 2, &slice_narrow, 3, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_narrow));
    const got_narrow = m.mlx_array_data_int32(out_narrow).?;
    // (-1 -> 3, -2 -> 4) => 340..344; (0, 3) => 30..34; (-4 -> 0, -6 -> 0) => 0..4; (2, 1) => 210..214.
    try std.testing.expectEqual(@as(i32, 340), got_narrow[0]);
    try std.testing.expectEqual(@as(i32, 344), got_narrow[4]);
    try std.testing.expectEqual(@as(i32, 30), got_narrow[5]);
    try std.testing.expectEqual(@as(i32, 0), got_narrow[10]);
    try std.testing.expectEqual(@as(i32, 210), got_narrow[15]);

    // Stock promotes int64 with uint64 to float32 and refuses (ops.cpp:3860).
    const mix_i64 = (try case.mlxInput("mix_i64", .int64, &.{2}, .{ .layout = .packed_no_contract, .set = .{ .literal_i64 = &.{ 0, 1 } } })).mlx_arr.?;
    const mix_u64 = (try case.mlxInput("mix_u64", .uint64, &.{2}, .{ .layout = .packed_no_contract, .set = .{ .literal_u64 = &.{ 0, 1 } } })).mlx_arr.?;
    const vec_mix = m.mlx_vector_array_new_data(&[_]m.mlx_array{ mix_i64, mix_u64 }, 2);
    defer _ = m.mlx_vector_array_free(vec_mix);
    var out_mix = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_mix);
    try std.testing.expectEqual(@as(c_int, -1), m.mlx_gather(&out_mix, src, vec_mix, &axes2, 2, &[_]c_int{ 1, 1, 1 }, 3, s));
    try case.finish();
}

/// Command buffers committed by `ops` chained `mlx_add` calls, before the synchronize that ends them.
/// With `replay_first`, a captured graph is replayed into the first command buffer.
fn commitsOfChainedAdds(ops: usize, dtype: qs.mlx.mlx_dtype, elems: c_int, replay_first: bool) !u64 {
    const m = qs.mlx;
    const s = m.gpuStream();
    var x = m.mlx_array_new();
    defer _ = m.mlx_array_free(x);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&x, &[_]c_int{elems}, 1, dtype, s));
    var y = m.mlx_array_new();
    defer _ = m.mlx_array_free(y);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&y, &[_]c_int{elems}, 1, dtype, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(x));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));

    // Every result stays alive, so each add binds a new output buffer.
    const outs = try std.testing.allocator.alloc(m.mlx_array, ops);
    defer std.testing.allocator.free(outs);
    for (outs) |*o| o.* = m.mlx_array_new();
    defer for (outs) |o| {
        _ = m.mlx_array_free(o);
    };
    var ng = m.NativeGraph.init(std.testing.allocator);
    defer ng.deinit();
    var replayed = [_]m.mlx_array{m.mlx_array_new()};
    defer _ = m.mlx_array_free(replayed[0]);
    if (replay_first) {
        try ng.beginCapture(1024 * 1024, 64 * 1024);
        const dyn_x = try ng.bindDynamic(x);
        defer _ = m.mlx_array_free(dyn_x);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&out, dyn_x, y, s));
        try ng.finalizeCapture(&.{out});
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
    }
    const before = m.streamSubmittedEpochForTest();
    if (replay_first) _ = try ng.replayIntoOpenStream(&.{x}, &replayed);
    for (outs, 0..) |*o, i| {
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(o, if (i == 0) x else outs[i - 1], y, s));
    }
    const commits = m.streamSubmittedEpochForTest() - before;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
    return commits;
}

test "gpu: MLX operations commit by stock MLX's rule, and a dispatch override replaces it (#1251)" {
    const m = qs.mlx;
    const big_chip = switch ((try m.getContext()).dev.info.skuTier()) {
        .max, .ultra => true,
        .base, .pro => false,
    };
    defer _ = m.setStreamCbDispatches(0);
    _ = m.setStreamCbDispatches(0);

    // 48 dispatches per command buffer would give 5 commits, and no element limit would give 0.
    const small: u64 = if (big_chip) 4 else 6; // a commit after every 51st or 41st dispatch
    const large: u64 = if (big_chip) 3 else 6; // 48 Mi elements for the first add of a buffer, then 16 Mi each
    try std.testing.expectEqual(small, try commitsOfChainedAdds(246, .float32, 64, false));
    try std.testing.expectEqual(large, try commitsOfChainedAdds(6, .uint8, 16 << 20, false));

    // Each add binds the same `y`, which counts once per command buffer: 6 Mi elements, then 2 Mi per add.
    // Counted on every bind, these adds would commit 3 or 4 times.
    try std.testing.expectEqual(@as(u64, 1), try commitsOfChainedAdds(30, .uint8, 2 << 20, false));
    // A command buffer with a graph replay keeps its own limit of 2048 dispatches.
    try std.testing.expectEqual(@as(u64, 0), try commitsOfChainedAdds(246, .float32, 64, true));

    // Passing back the value the override returned restores the rule.
    const prev = m.setStreamCbDispatches(82);
    try std.testing.expectEqual(@as(u64, 3), try commitsOfChainedAdds(246, .float32, 64, false));
    try std.testing.expectEqual(@as(u64, 0), try commitsOfChainedAdds(6, .uint8, 16 << 20, false));
    _ = m.setStreamCbDispatches(prev);
    try std.testing.expectEqual(small, try commitsOfChainedAdds(246, .float32, 64, false));
    try std.testing.expectEqual(large, try commitsOfChainedAdds(6, .uint8, 16 << 20, false));
}

test "gpu: #1313 mlx_quantize reads bf16/f16/f32 directly (exact 2/4/6/8-bit and peak memory near stock)" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const null_arr = m.mlx_array_new();
    defer _ = m.mlx_array_free(null_arr);

    const ROWS: usize = 3;
    const COLS: usize = 128;
    const dtypes = [_]m.mlx_dtype{ .bfloat16, .float16, .float32 };
    const bits_list = [_]u32{ 2, 4, 6, 8 };
    const gs_list = [_]u32{ 32, 64, 128 };

    // Deterministic test matrix covering all-zero, constant non-zero, negative-dominant, and positive-dominant groups.
    var base_f32: [ROWS * COLS]f32 = undefined;
    for (0..ROWS) |r| {
        for (0..COLS) |c| {
            const idx = r * COLS + c;
            base_f32[idx] = switch (r) {
                0 => if (c < 32) 0.0 else if (c < 64) 1.25 else @as(f32, @floatFromInt(@as(i32, @intCast(c)) - 96)) * 0.125,
                1 => -3.5 + @as(f32, @floatFromInt(c)) * 0.04,
                else => -0.75 + @as(f32, @floatFromInt(c)) * 0.05,
            };
        }
    }

    {
        const ctx = try m.getContext();
        var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x1313_0001 });
        defer case.deinit();

        for (dtypes) |dt| {
            var w_f32: [ROWS * COLS]f32 = undefined;
            var w_bf16: [ROWS * COLS]u16 = undefined;
            var w_f16: [ROWS * COLS]u16 = undefined;
            for (0..ROWS * COLS) |i| {
                switch (dt) {
                    .bfloat16 => {
                        const b = qs.f32ToBf16(base_f32[i]);
                        w_bf16[i] = b;
                        w_f32[i] = @bitCast(@as(u32, b) << 16);
                    },
                    .float16 => {
                        const h: f16 = @floatCast(base_f32[i]);
                        w_f16[i] = @bitCast(h);
                        w_f32[i] = @floatCast(h);
                    },
                    .float32 => w_f32[i] = base_f32[i],
                    else => unreachable,
                }
            }
            const w_arr = (switch (dt) {
                .bfloat16 => try case.mlxInput("w_bf16", .bfloat16, &.{ ROWS, COLS }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &w_bf16 } }),
                .float16 => try case.mlxInput("w_f16", .float16, &.{ ROWS, COLS }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &w_f16 } }),
                .float32 => try case.mlxInput("w_f32", .float32, &.{ ROWS, COLS }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &w_f32 } }),
                else => unreachable,
            }).mlx_arr.?;

            for (gs_list) |gs| {
                const ng: usize = COLS / gs;
                for (bits_list) |bits| {
                    const words_per_row: usize = (COLS * bits) / 32;
                    var ref_wq: [ROWS * 32]u32 = @splat(0);
                    var ref_sc_f32: [ROWS * 4]f32 = @splat(0);
                    var ref_bi_f32: [ROWS * 4]f32 = @splat(0);
                    const n_bins: f32 = @floatFromInt((@as(u32, 1) << @intCast(bits)) - 1);
                    const eps: f32 = 1e-7;

                    for (0..ROWS) |r| {
                        var q_out_idx: usize = r * words_per_row;
                        for (0..ng) |g| {
                            const base = r * COLS + g * gs;
                            var w_min: f32 = std.math.inf(f32);
                            var w_max: f32 = -std.math.inf(f32);
                            for (0..gs) |i| {
                                const v = w_f32[base + i];
                                if (v < w_min) w_min = v;
                                if (v > w_max) w_max = v;
                            }
                            var scale = @max((w_max - w_min) / n_bins, eps);
                            const side = @abs(w_min) > @abs(w_max);
                            if (!side) scale = -scale;
                            const edge = if (side) w_min else w_max;
                            const q0 = @round(edge / scale);
                            const at_zero = (q0 == 0.0);
                            scale = if (at_zero) scale else (edge / q0);
                            const bias: f32 = if (at_zero) 0.0 else edge;
                            ref_sc_f32[r * ng + g] = scale;
                            ref_bi_f32[r * ng + g] = bias;

                            var packed_w: u32 = 0;
                            var bit_off: u32 = 0;
                            for (0..gs) |i| {
                                const v = w_f32[base + i];
                                const q: u32 = @intFromFloat(std.math.clamp(@round((v - bias) / scale), 0.0, n_bins));
                                packed_w |= q << @intCast(bit_off);
                                bit_off += bits;
                                if (bit_off >= 32) {
                                    ref_wq[q_out_idx] = packed_w;
                                    q_out_idx += 1;
                                    bit_off -= 32;
                                    packed_w = if (bit_off == 0) 0 else (q >> @intCast(bits - bit_off));
                                }
                            }
                        }
                    }

                    var qvec = m.mlx_vector_array_new();
                    defer _ = m.mlx_vector_array_free(qvec);
                    try std.testing.expectEqual(
                        @as(c_int, 0),
                        m.mlx_quantize(
                            &qvec,
                            w_arr,
                            .{ .value = @intCast(gs), .has_value = true },
                            .{ .value = @intCast(bits), .has_value = true },
                            "affine",
                            null_arr,
                            s,
                        ),
                    );
                    var wq_arr = m.mlx_array_new();
                    var sc_arr = m.mlx_array_new();
                    var bi_arr = m.mlx_array_new();
                    defer {
                        _ = m.mlx_array_free(wq_arr);
                        _ = m.mlx_array_free(sc_arr);
                        _ = m.mlx_array_free(bi_arr);
                    }
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq_arr, qvec, 0));
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc_arr, qvec, 1));
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&bi_arr, qvec, 2));

                    const got_wq = try elemSlice4aEvalAndRead(u32, wq_arr, ROWS * words_per_row);
                    try std.testing.expectEqualSlices(u32, ref_wq[0 .. ROWS * words_per_row], got_wq);

                    switch (dt) {
                        .bfloat16 => {
                            const got_sc = try elemSlice4aEvalAndRead(u16, sc_arr, ROWS * ng);
                            const got_bi = try elemSlice4aEvalAndRead(u16, bi_arr, ROWS * ng);
                            for (0..ROWS * ng) |idx| {
                                try std.testing.expectEqual(qs.f32ToBf16(ref_sc_f32[idx]), got_sc[idx]);
                                try std.testing.expectEqual(qs.f32ToBf16(ref_bi_f32[idx]), got_bi[idx]);
                            }
                        },
                        .float16 => {
                            const got_sc = try elemSlice4aEvalAndRead(u16, sc_arr, ROWS * ng);
                            const got_bi = try elemSlice4aEvalAndRead(u16, bi_arr, ROWS * ng);
                            for (0..ROWS * ng) |idx| {
                                const want_sc: u16 = @bitCast(@as(f16, @floatCast(ref_sc_f32[idx])));
                                const want_bi: u16 = @bitCast(@as(f16, @floatCast(ref_bi_f32[idx])));
                                try std.testing.expectEqual(want_sc, got_sc[idx]);
                                try std.testing.expectEqual(want_bi, got_bi[idx]);
                            }
                        },
                        .float32 => {
                            const got_sc = try elemSlice4aEvalAndRead(f32, sc_arr, ROWS * ng);
                            const got_bi = try elemSlice4aEvalAndRead(f32, bi_arr, ROWS * ng);
                            for (0..ROWS * ng) |idx| {
                                try std.testing.expectEqual(@as(u32, @bitCast(ref_sc_f32[idx])), @as(u32, @bitCast(got_sc[idx])));
                                try std.testing.expectEqual(@as(u32, @bitCast(ref_bi_f32[idx])), @as(u32, @bitCast(got_bi[idx])));
                            }
                        },
                        else => unreachable,
                    }
                }
            }
        }
        try case.finish();
    }

    // Peak-memory ceiling on the 248320 x 2048 bf16 6-bit case (#1313):
    // Before this fix, upcasting w to f32 spiked peak_mlx to 3,390 MiB vs stock MLX's 1,365 MiB.
    {
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
        _ = m.mlx_clear_cache();
        _ = m.mlx_reset_peak_memory();

        const N: c_int = 248320;
        const K: c_int = 2048;
        const w_sh = [_]c_int{ N, K };
        var w_big = m.mlx_array_new();
        defer _ = m.mlx_array_free(w_big);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&w_big, &w_sh, 2, .bfloat16, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(w_big));

        var qvec = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(qvec);
        try std.testing.expectEqual(
            @as(c_int, 0),
            m.mlx_quantize(&qvec, w_big, .{ .value = 64, .has_value = true }, .{ .value = 6, .has_value = true }, "affine", null_arr, s),
        );
        var wq = m.mlx_array_new();
        var sc = m.mlx_array_new();
        var bi = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(wq);
            _ = m.mlx_array_free(sc);
            _ = m.mlx_array_free(bi);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq, qvec, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc, qvec, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&bi, qvec, 2));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(wq));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sc));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(bi));

        var peak_bytes: usize = 0;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_peak_memory(&peak_bytes));
        // w (970 MiB) + w_q (364 MiB) + scales (15.1 MiB) + biases (15.1 MiB) ~= 1,365 MiB.
        // Ceiling of 1,600 MiB fails immediately if any full-matrix f32 upcast (+1,940 MiB) returns.
        try std.testing.expect(peak_bytes < 1600 * 1024 * 1024);
    }
}

test "gpu: #1378 mlx_slice_update / inplace / donate refuse higher-rank and non-broadcastable empty-slice updates" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();

    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x1378_0001 });
    defer case.deinit();

    const st_2x2 = [_]c_int{ 0, 0 };
    const sp_2x2 = [_]c_int{ 2, 2 };
    const st_empty = [_]c_int{ 2, 0 };
    const sp_empty4 = [_]c_int{ 2, 4 };
    const sp_empty2 = [_]c_int{ 2, 2 };
    const sr_1 = [_]c_int{ 1, 1 };

    const base_2x2 = try case.mlxInput("base_2x2", .float32, &.{ 2, 2 }, .{ .layout = .packed_no_contract });
    var extra1 = m.mlx_array_new();
    defer _ = m.mlx_array_free(extra1);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_expand_dims(&extra1, base_2x2.mlx_arr.?, 0, s));
    const extra5 = try case.mlxInput("extra5", .float32, &.{ 5, 2, 2 }, .{ .layout = .packed_no_contract });
    const big = try case.mlxInput("big", .float32, &.{ 4, 4 }, .{ .layout = .packed_no_contract });
    const base_4 = try case.mlxInput("base_4", .float32, &.{4}, .{ .layout = .packed_no_contract });
    var ok_empty = m.mlx_array_new();
    defer _ = m.mlx_array_free(ok_empty);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_expand_dims(&ok_empty, base_4.mlx_arr.?, 0, s));

    // 1. Direct `mlx_slice_update_inplace` refuses higher-rank and non-broadcastable empty-slice updates,
    // leaving `dst` untouched, while still accepting broadcastable `(1, 4)` into empty `(0, 4)`.
    {
        const dst_op = try case.mlxInput("dst", .float32, &.{ 6, 8 }, .{ .layout = .packed_no_contract });
        var dst = m.mlx_array_new();
        defer _ = m.mlx_array_free(dst);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&dst, dst_op.mlx_arr.?, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(dst));
        var before: [48]f32 = undefined;
        @memcpy(&before, m.mlx_array_data_float32(dst).?[0..48]);

        try std.testing.expect(m.mlx_slice_update_inplace(dst, extra1, &st_2x2, 2, &sp_2x2, 2, &sr_1, 2, s) != 0);
        try std.testing.expect(m.mlx_slice_update_inplace(dst, extra5.mlx_arr.?, &st_2x2, 2, &sp_2x2, 2, &sr_1, 2, s) != 0);
        try std.testing.expect(m.mlx_slice_update_inplace(dst, big.mlx_arr.?, &st_empty, 2, &sp_empty4, 2, &sr_1, 2, s) != 0);
        try std.testing.expect(m.mlx_slice_update_inplace(dst, extra1, &st_empty, 2, &sp_empty2, 2, &sr_1, 2, s) != 0);
        // Valid broadcastable empty slice still succeeds:
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(dst, ok_empty, &st_empty, 2, &sp_empty4, 2, &sr_1, 2, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(dst));
        try std.testing.expectEqualSlices(f32, &before, m.mlx_array_data_float32(dst).?[0..48]);
    }

    // 2. Donated `mlx_slice_update` (`res == src`) and `qsSliceUpdateDonate` refuse and leave `src` intact.
    {
        const src_op = try case.mlxInput("don_src", .float32, &.{ 6, 8 }, .{ .layout = .packed_no_contract });
        // Copy into a sole-owner pooled_buf array so `sliceUpdateDonated` enters `mlx_slice_update_inplace`.
        var don = m.mlx_array_new();
        defer _ = m.mlx_array_free(don);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&don, src_op.mlx_arr.?, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(don));
        var before: [48]f32 = undefined;
        @memcpy(&before, m.mlx_array_data_float32(don).?[0..48]);

        try std.testing.expect(m.mlx_slice_update(&don, don, extra1, &st_2x2, 2, &sp_2x2, 2, &sr_1, 2, s) != 0);
        try std.testing.expect(m.mlx_slice_update(&don, don, extra5.mlx_arr.?, &st_2x2, 2, &sp_2x2, 2, &sr_1, 2, s) != 0);
        try std.testing.expect(m.mlx_slice_update(&don, don, big.mlx_arr.?, &st_empty, 2, &sp_empty4, 2, &sr_1, 2, s) != 0);
        try std.testing.expect(m.mlx_slice_update(&don, don, extra1, &st_empty, 2, &sp_empty2, 2, &sr_1, 2, s) != 0);
        var out_don = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_don);
        try std.testing.expect(m.qsSliceUpdateDonate(&out_don, don, extra1, &st_2x2, 2, &sp_2x2, 2, &sr_1, 2, s) != 0);
        try std.testing.expect(m.qsSliceUpdateDonate(&out_don, don, big.mlx_arr.?, &st_empty, 2, &sp_empty4, 2, &sr_1, 2, s) != 0);
        // Valid broadcastable empty slice still succeeds on donated path:
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&don, don, ok_empty, &st_empty, 2, &sp_empty4, 2, &sr_1, 2, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(don));
        try std.testing.expectEqualSlices(f32, &before, m.mlx_array_data_float32(don).?[0..48]);
    }
    try case.finish();
}

test "gpu: #1351 mlx_compile fuses swiglu/silu/gelu/geglu with bit-exact parity, nested compile, and unfused counter" {
    const m = qs.mlx;
    // It compares with eager calls, and a kernel that is built at the call rounds differently from separate ones.
    m.compile_kernel.setWhenMissingForTest(.separate);
    defer m.compile_kernel.setWhenMissingForTest(null);
    const cf = m.compile_fuse;
    const s = m.mlx_default_gpu_stream_new();
    const ctx = try m.getContext();

    const ActPayload = struct {
        c_sqrt2: m.mlx_array,
        c_1: m.mlx_array,
        c_2: m.mlx_array,
        c_m10: m.mlx_array,
        c_p10: m.mlx_array,
        c_3: m.mlx_array,
        c_k: m.mlx_array,
        c_s: m.mlx_array,
        c_half: m.mlx_array,
        c_fast: m.mlx_array,
        nested_cls: m.mlx_closure = .{ .ctx = null },
    };

    const Fns = struct {
        fn runSilu(x: m.mlx_array, st: m.mlx_stream) ?m.mlx_array {
            var sg = m.mlx_array_new();
            defer _ = m.mlx_array_free(sg);
            if (m.mlx_sigmoid(&sg, x, st) != 0) return null;
            var o = m.mlx_array_new();
            if (m.mlx_multiply(&o, x, sg, st) != 0) {
                _ = m.mlx_array_free(o);
                return null;
            }
            return o;
        }

        fn runGelu(x: m.mlx_array, p: *const ActPayload, st: m.mlx_stream) ?m.mlx_array {
            var t1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(t1);
            var t2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(t2);
            var t3 = m.mlx_array_new();
            defer _ = m.mlx_array_free(t3);
            var t4 = m.mlx_array_new();
            defer _ = m.mlx_array_free(t4);
            var o = m.mlx_array_new();
            if (m.mlx_divide(&t1, x, p.c_sqrt2, st) != 0) return null;
            if (m.mlx_erf(&t2, t1, st) != 0) return null;
            if (m.mlx_add(&t3, p.c_1, t2, st) != 0) return null;
            if (m.mlx_multiply(&t4, x, t3, st) != 0) return null;
            if (m.mlx_divide(&o, t4, p.c_2, st) != 0) {
                _ = m.mlx_array_free(o);
                return null;
            }
            return o;
        }

        fn runGeluApprox(x: m.mlx_array, p: *const ActPayload, st: m.mlx_stream) ?m.mlx_array {
            var t = m.mlx_array_new();
            defer _ = m.mlx_array_free(t);
            var t3 = m.mlx_array_new();
            defer _ = m.mlx_array_free(t3);
            var m1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(m1);
            var a1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(a1);
            var m2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(m2);
            var th = m.mlx_array_new();
            defer _ = m.mlx_array_free(th);
            var u = m.mlx_array_new();
            defer _ = m.mlx_array_free(u);
            var v = m.mlx_array_new();
            defer _ = m.mlx_array_free(v);
            var hx = m.mlx_array_new();
            defer _ = m.mlx_array_free(hx);
            var p1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(p1);
            var ht = m.mlx_array_new();
            defer _ = m.mlx_array_free(ht);
            var du = m.mlx_array_new();
            defer _ = m.mlx_array_free(du);
            var p2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(p2);
            var o = m.mlx_array_new();
            if (m.mlx_clip(&t, x, p.c_m10, p.c_p10, st) != 0) return null;
            if (m.mlx_power(&t3, t, p.c_3, st) != 0) return null;
            if (m.mlx_multiply(&m1, p.c_k, t3, st) != 0) return null;
            if (m.mlx_add(&a1, t, m1, st) != 0) return null;
            if (m.mlx_multiply(&m2, p.c_s, a1, st) != 0) return null;
            if (m.mlx_tanh(&th, m2, st) != 0) return null;
            if (m.mlx_add(&u, p.c_1, th, st) != 0) return null;
            if (m.mlx_stop_gradient(&v, u, st) != 0) return null;
            if (m.mlx_multiply(&hx, p.c_half, x, st) != 0) return null;
            if (m.mlx_multiply(&p1, hx, v, st) != 0) return null;
            if (m.mlx_multiply(&ht, p.c_half, t, st) != 0) return null;
            if (m.mlx_subtract(&du, u, v, st) != 0) return null;
            if (m.mlx_multiply(&p2, ht, du, st) != 0) return null;
            if (m.mlx_add(&o, p1, p2, st) != 0) {
                _ = m.mlx_array_free(o);
                return null;
            }
            return o;
        }

        fn runGeluApproxPlain(x: m.mlx_array, p: *const ActPayload, st: m.mlx_stream) ?m.mlx_array {
            var x3 = m.mlx_array_new();
            defer _ = m.mlx_array_free(x3);
            var m1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(m1);
            var a1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(a1);
            var m2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(m2);
            var th = m.mlx_array_new();
            defer _ = m.mlx_array_free(th);
            var u = m.mlx_array_new();
            defer _ = m.mlx_array_free(u);
            var hx = m.mlx_array_new();
            defer _ = m.mlx_array_free(hx);
            var o = m.mlx_array_new();
            if (m.mlx_power(&x3, x, p.c_3, st) != 0) return null;
            if (m.mlx_multiply(&m1, p.c_k, x3, st) != 0) return null;
            if (m.mlx_add(&a1, x, m1, st) != 0) return null;
            if (m.mlx_multiply(&m2, p.c_s, a1, st) != 0) return null;
            if (m.mlx_tanh(&th, m2, st) != 0) return null;
            if (m.mlx_add(&u, p.c_1, th, st) != 0) return null;
            if (m.mlx_multiply(&hx, p.c_half, x, st) != 0) return null;
            if (m.mlx_multiply(&o, hx, u, st) != 0) {
                _ = m.mlx_array_free(o);
                return null;
            }
            return o;
        }

        fn runGeluFast(x: m.mlx_array, p: *const ActPayload, st: m.mlx_stream) ?m.mlx_array {
            var mx = m.mlx_array_new();
            defer _ = m.mlx_array_free(mx);
            var sg = m.mlx_array_new();
            defer _ = m.mlx_array_free(sg);
            var o = m.mlx_array_new();
            if (m.mlx_multiply(&mx, p.c_fast, x, st) != 0) return null;
            if (m.mlx_sigmoid(&sg, mx, st) != 0) return null;
            if (m.mlx_multiply(&o, x, sg, st) != 0) {
                _ = m.mlx_array_free(o);
                return null;
            }
            return o;
        }

        fn clsSilu(out: *m.mlx_vector_array, inp: m.mlx_vector_array, _: ?*anyopaque) callconv(.c) c_int {
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            const o = runSilu(x, m.mlx_default_gpu_stream_new()) orelse return -1;
            defer _ = m.mlx_array_free(o);
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsGelu(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const p: *const ActPayload = @ptrCast(@alignCast(payload.?));
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            const o = runGelu(x, p, m.mlx_default_gpu_stream_new()) orelse return -1;
            defer _ = m.mlx_array_free(o);
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsGeluApprox(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const p: *const ActPayload = @ptrCast(@alignCast(payload.?));
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            const o = runGeluApprox(x, p, m.mlx_default_gpu_stream_new()) orelse return -1;
            defer _ = m.mlx_array_free(o);
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsGeluApproxPlain(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const p: *const ActPayload = @ptrCast(@alignCast(payload.?));
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            const o = runGeluApproxPlain(x, p, m.mlx_default_gpu_stream_new()) orelse return -1;
            defer _ = m.mlx_array_free(o);
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsGeluFast(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const p: *const ActPayload = @ptrCast(@alignCast(payload.?));
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            const o = runGeluFast(x, p, m.mlx_default_gpu_stream_new()) orelse return -1;
            defer _ = m.mlx_array_free(o);
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsSwiglu(out: *m.mlx_vector_array, inp: m.mlx_vector_array, _: ?*anyopaque) callconv(.c) c_int {
            var gate = m.mlx_array_new();
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(gate);
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&gate, inp, 0) != 0) return -1;
            if (m.mlx_vector_array_get(&x, inp, 1) != 0) return -1;
            const st = m.mlx_default_gpu_stream_new();
            const sg = runSilu(gate, st) orelse return -1;
            defer _ = m.mlx_array_free(sg);
            var o = m.mlx_array_new();
            defer _ = m.mlx_array_free(o);
            if (m.mlx_multiply(&o, sg, x, st) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsGeglu(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const p: *const ActPayload = @ptrCast(@alignCast(payload.?));
            var gate = m.mlx_array_new();
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(gate);
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&gate, inp, 0) != 0) return -1;
            if (m.mlx_vector_array_get(&x, inp, 1) != 0) return -1;
            const st = m.mlx_default_gpu_stream_new();
            const g = runGeluApprox(gate, p, st) orelse return -1;
            defer _ = m.mlx_array_free(g);
            var o = m.mlx_array_new();
            defer _ = m.mlx_array_free(o);
            if (m.mlx_multiply(&o, g, x, st) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsGegluWith(
            comptime act_fn: *const fn (*m.mlx_vector_array, m.mlx_vector_array, ?*anyopaque) callconv(.c) c_int,
            out: *m.mlx_vector_array,
            inp: m.mlx_vector_array,
            payload: ?*anyopaque,
        ) c_int {
            var gate = m.mlx_array_new();
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(gate);
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&gate, inp, 0) != 0) return -1;
            if (m.mlx_vector_array_get(&x, inp, 1) != 0) return -1;
            const g_in = m.mlx_vector_array_new_value(gate);
            defer _ = m.mlx_vector_array_free(g_in);
            var g_out = m.mlx_vector_array_new();
            defer _ = m.mlx_vector_array_free(g_out);
            if (act_fn(&g_out, g_in, payload) != 0) return -1;
            var g = m.mlx_array_new();
            defer _ = m.mlx_array_free(g);
            if (m.mlx_vector_array_get(&g, g_out, 0) != 0) return -1;
            var o = m.mlx_array_new();
            defer _ = m.mlx_array_free(o);
            if (m.mlx_multiply(&o, g, x, m.mlx_default_gpu_stream_new()) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsGegluPlain(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            return clsGegluWith(clsGeluApproxPlain, out, inp, payload);
        }

        fn clsGegluExact(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            return clsGegluWith(clsGelu, out, inp, payload);
        }

        fn clsGegluFast(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            return clsGegluWith(clsGeluFast, out, inp, payload);
        }

        fn clsNestedGated(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const p: *const ActPayload = @ptrCast(@alignCast(payload.?));
            var gate = m.mlx_array_new();
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(gate);
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&gate, inp, 0) != 0) return -1;
            if (m.mlx_vector_array_get(&x, inp, 1) != 0) return -1;
            const g_in = m.mlx_vector_array_new_value(gate);
            defer _ = m.mlx_vector_array_free(g_in);
            var g_out = m.mlx_vector_array_new();
            defer _ = m.mlx_vector_array_free(g_out);
            if (m.mlx_closure_apply(&g_out, p.nested_cls, g_in) != 0) return -1;
            var act = m.mlx_array_new();
            defer _ = m.mlx_array_free(act);
            if (m.mlx_vector_array_get(&act, g_out, 0) != 0) return -1;
            var o = m.mlx_array_new();
            defer _ = m.mlx_array_free(o);
            if (m.mlx_multiply(&o, act, x, m.mlx_default_gpu_stream_new()) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsUnfusedExpAdd(out: *m.mlx_vector_array, inp: m.mlx_vector_array, _: ?*anyopaque) callconv(.c) c_int {
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            const st = m.mlx_default_gpu_stream_new();
            var e = m.mlx_array_new();
            defer _ = m.mlx_array_free(e);
            var o = m.mlx_array_new();
            defer _ = m.mlx_array_free(o);
            if (m.mlx_exp(&e, x, st) != 0) return -1;
            if (m.mlx_add(&o, e, x, st) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsTwoOutputs(out: *m.mlx_vector_array, inp: m.mlx_vector_array, _: ?*anyopaque) callconv(.c) c_int {
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            const st = m.mlx_default_gpu_stream_new();
            var sg = m.mlx_array_new();
            defer _ = m.mlx_array_free(sg);
            var o = m.mlx_array_new();
            defer _ = m.mlx_array_free(o);
            if (m.mlx_sigmoid(&sg, x, st) != 0) return -1;
            if (m.mlx_multiply(&o, x, sg, st) != 0) return -1;
            const arrs = [_]m.mlx_array{ sg, o };
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_data(&arrs, 2);
            return 0;
        }

        fn expectExactBytes(a: m.mlx_array, b: m.mlx_array, st: m.mlx_stream) !void {
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(st));
            try std.testing.expectEqual(m.mlx_array_nbytes(a), m.mlx_array_nbytes(b));
            const n = m.mlx_array_nbytes(a);
            const pa: [*]const u8 = @ptrCast(m.mlx_array_data_uint8(a).?);
            const pb: [*]const u8 = @ptrCast(m.mlx_array_data_uint8(b).?);
            try std.testing.expectEqualSlices(u8, pa[0..n], pb[0..n]);
        }

        fn expectFastFpClose(a: m.mlx_array, b: m.mlx_array, dt: qs.DType, st: m.mlx_stream) !void {
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(st));
            try std.testing.expectEqual(m.mlx_array_nbytes(a), m.mlx_array_nbytes(b));
            const n = m.mlx_array_nbytes(a);
            switch (dt) {
                .float16 => {
                    const count = n / 2;
                    const pa: [*]const f16 = @ptrCast(@alignCast(m.mlx_array_data_uint8(a).?));
                    const pb: [*]const f16 = @ptrCast(@alignCast(m.mlx_array_data_uint8(b).?));
                    for (0..count) |i| {
                        const va: f32 = @floatCast(pa[i]);
                        const vb: f32 = @floatCast(pb[i]);
                        const tol: f32 = @max(1e-3, @abs(va) * 2e-3);
                        try std.testing.expect(@abs(va - vb) <= tol);
                    }
                },
                .float32 => {
                    const count = n / 4;
                    const pa: [*]const f32 = @ptrCast(@alignCast(m.mlx_array_data_uint8(a).?));
                    const pb: [*]const f32 = @ptrCast(@alignCast(m.mlx_array_data_uint8(b).?));
                    for (0..count) |i| {
                        const va = pa[i];
                        const vb = pb[i];
                        const tol: f32 = @max(1e-5, @abs(va) * 1e-5);
                        try std.testing.expect(@abs(va - vb) <= tol);
                    }
                },
                else => unreachable,
            }
        }

        fn expectFastFpCloseF32(a: m.mlx_array, b: m.mlx_array, st: m.mlx_stream) !void {
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(st));
            try std.testing.expectEqual(m.mlx_array_nbytes(a), m.mlx_array_nbytes(b));
            const count = m.mlx_array_nbytes(a) / 4;
            const pa: [*]const f32 = @ptrCast(@alignCast(m.mlx_array_data_uint8(a).?));
            const pb: [*]const f32 = @ptrCast(@alignCast(m.mlx_array_data_uint8(b).?));
            for (0..count) |i| {
                const tol: f32 = @max(1e-5, @abs(pa[i]) * 1e-5);
                try std.testing.expect(@abs(pa[i] - pb[i]) <= tol);
            }
        }

        fn applyVec(cls: m.mlx_closure, args: []const m.mlx_array) !m.mlx_vector_array {
            const ins = m.mlx_vector_array_new_data(args.ptr, args.len);
            defer _ = m.mlx_vector_array_free(ins);
            var outs = m.mlx_vector_array_new();
            errdefer _ = m.mlx_vector_array_free(outs);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&outs, cls, ins));
            return outs;
        }
    };

    for ([_]qs.DType{ .bfloat16, .float16, .float32 }) |dt| {
        var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = @as(u64, 0x1351_0001) +% @backingInt(dt) });
        defer case.deinit();
        const d = try case.dims(.{ .R = 5, .C = 37 });
        const gate_op = try case.mlxInput("gate", dt, &.{ d.R, d.C }, .{ .layout = .packed_no_contract, .set = .{ .dist = .wide } });
        const x_op = try case.mlxInput("x", dt, &.{ d.R, d.C }, .{ .layout = .packed_no_contract, .set = .seeded });
        const gate = gate_op.mlx_arr.?;
        const x = x_op.mlx_arr.?;

        const sc = struct {
            fn make(c: *test_operands.Case, name: []const u8, dty: qs.DType, v: f32) !m.mlx_array {
                const f_lit = [_]f32{v};
                return switch (dty) {
                    .float32 => (try c.mlxScalar(name, .float32, .{ .literal_f32 = &f_lit })).mlx_arr.?,
                    .float16 => blk: {
                        const h = [_]u16{@bitCast(@as(f16, @floatCast(v)))};
                        break :blk (try c.mlxScalar(name, .float16, .{ .literal_u16 = &h })).mlx_arr.?;
                    },
                    .bfloat16 => blk: {
                        const bf = [_]u16{cf.f32ToBf16Rne(v)};
                        break :blk (try c.mlxScalar(name, .bfloat16, .{ .literal_u16 = &bf })).mlx_arr.?;
                    },
                    else => unreachable,
                };
            }
        };

        var payload: ActPayload = .{
            .c_sqrt2 = try sc.make(&case, "c_sqrt2", dt, 1.4142135623730951),
            .c_1 = try sc.make(&case, "c_1", dt, 1.0),
            .c_2 = try sc.make(&case, "c_2", dt, 2.0),
            .c_m10 = try sc.make(&case, "c_m10", dt, -10.0),
            .c_p10 = try sc.make(&case, "c_p10", dt, 10.0),
            .c_3 = try sc.make(&case, "c_3", dt, 3.0),
            .c_k = try sc.make(&case, "c_k", dt, 0.044715),
            .c_s = try sc.make(&case, "c_s", dt, 0.7978845608028654),
            .c_half = try sc.make(&case, "c_half", dt, 0.5),
            .c_fast = try sc.make(&case, "c_fast", dt, 1.702),
        };

        // 1-input fused activations
        const unary_cases = [_]struct {
            kind: cf.ChainKind,
            fn_ptr: *const fn (*m.mlx_vector_array, m.mlx_vector_array, ?*anyopaque) callconv(.c) c_int,
        }{
            .{ .kind = .silu, .fn_ptr = Fns.clsSilu },
            .{ .kind = .gelu, .fn_ptr = Fns.clsGelu },
            .{ .kind = .gelu_approx, .fn_ptr = Fns.clsGeluApprox },
            .{ .kind = .gelu_approx_plain, .fn_ptr = Fns.clsGeluApproxPlain },
            .{ .kind = .gelu_fast_approx, .fn_ptr = Fns.clsGeluFast },
        };
        for (unary_cases) |uc| {
            const eager = m.mlx_closure_new_func_payload(uc.fn_ptr, &payload, null);
            defer _ = m.mlx_closure_free(eager);
            var compiled: m.mlx_closure = .{ .ctx = null };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&compiled, eager, true));
            defer _ = m.mlx_closure_free(compiled);

            const before_eager = cf.statsSnapshot();
            const ref_vec = try Fns.applyVec(eager, &.{gate});
            defer _ = m.mlx_vector_array_free(ref_vec);
            const after_eager = cf.statsSnapshot();
            try std.testing.expectEqual(before_eager.fused_total, after_eager.fused_total);
            try std.testing.expectEqual(before_eager.unfused_total, after_eager.unfused_total);

            const fused_vec = try Fns.applyVec(compiled, &.{gate});
            defer _ = m.mlx_vector_array_free(fused_vec);
            const after_fused = cf.statsSnapshot();
            try std.testing.expectEqual(after_eager.fused_by_kind[@backingInt(uc.kind)] + 1, after_fused.fused_by_kind[@backingInt(uc.kind)]);
            try std.testing.expectEqual(after_eager.unfused_total, after_fused.unfused_total);

            var ref_y = m.mlx_array_new();
            var got_y = m.mlx_array_new();
            defer _ = m.mlx_array_free(ref_y);
            defer _ = m.mlx_array_free(got_y);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&ref_y, ref_vec, 0));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&got_y, fused_vec, 0));
            // Stock's JIT mx.compile uses MTLMathFloatingPointFunctionsFast (.mlx_safe), which
            // differs from AOT .mlx_stock on f16 divide-by-const (gelu.f16) and f32 pow(t,3)
            // (gelu_approx*.f32); bit-exact parity vs stock mx.compile is verified in parity-cases.tsv.
            const uses_fast_fp_diff = (dt == .float16 and uc.kind == .gelu) or
                (dt == .float32 and (uc.kind == .gelu_approx or uc.kind == .gelu_approx_plain));
            if (uses_fast_fp_diff) {
                try Fns.expectFastFpClose(ref_y, got_y, dt, s);
            } else {
                try Fns.expectExactBytes(ref_y, got_y, s);
            }
        }

        // 2-input gated activations (direct + nested compiled closures)
        const binary_cases = [_]struct {
            kind: cf.ChainKind,
            fn_ptr: *const fn (*m.mlx_vector_array, m.mlx_vector_array, ?*anyopaque) callconv(.c) c_int,
            inner_fn: *const fn (*m.mlx_vector_array, m.mlx_vector_array, ?*anyopaque) callconv(.c) c_int,
        }{
            .{ .kind = .swiglu, .fn_ptr = Fns.clsSwiglu, .inner_fn = Fns.clsSilu },
            .{ .kind = .geglu, .fn_ptr = Fns.clsGeglu, .inner_fn = Fns.clsGeluApprox },
            .{ .kind = .geglu_plain, .fn_ptr = Fns.clsGegluPlain, .inner_fn = Fns.clsGeluApproxPlain },
            .{ .kind = .geglu_exact, .fn_ptr = Fns.clsGegluExact, .inner_fn = Fns.clsGelu },
            .{ .kind = .geglu_fast, .fn_ptr = Fns.clsGegluFast, .inner_fn = Fns.clsGeluFast },
        };
        for (binary_cases) |bc| {
            const eager = m.mlx_closure_new_func_payload(bc.fn_ptr, &payload, null);
            defer _ = m.mlx_closure_free(eager);
            var compiled: m.mlx_closure = .{ .ctx = null };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&compiled, eager, true));
            defer _ = m.mlx_closure_free(compiled);

            const ref_vec = try Fns.applyVec(eager, &.{ gate, x });
            defer _ = m.mlx_vector_array_free(ref_vec);

            const st0 = cf.statsSnapshot();
            const fused_vec = try Fns.applyVec(compiled, &.{ gate, x });
            defer _ = m.mlx_vector_array_free(fused_vec);
            const st1 = cf.statsSnapshot();
            try std.testing.expectEqual(st0.fused_by_kind[@backingInt(bc.kind)] + 1, st1.fused_by_kind[@backingInt(bc.kind)]);
            try std.testing.expectEqual(st0.unfused_total, st1.unfused_total);

            var ref_y = m.mlx_array_new();
            var got_y = m.mlx_array_new();
            defer _ = m.mlx_array_free(ref_y);
            defer _ = m.mlx_array_free(got_y);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&ref_y, ref_vec, 0));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&got_y, fused_vec, 0));
            const bin_fast_fp = (dt == .float32 and (bc.kind == .geglu or bc.kind == .geglu_plain)) or
                (dt == .float16 and bc.kind == .geglu_exact);
            if (bin_fast_fp) {
                try Fns.expectFastFpClose(ref_y, got_y, dt, s);
            } else {
                try Fns.expectExactBytes(ref_y, got_y, s);
            }

            // Nested mx.compile: outer gated closure calls inner compiled activation closure -> 1 fused op.
            const inner_raw = m.mlx_closure_new_func_payload(bc.inner_fn, &payload, null);
            defer _ = m.mlx_closure_free(inner_raw);
            var inner_compiled: m.mlx_closure = .{ .ctx = null };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&inner_compiled, inner_raw, true));
            defer _ = m.mlx_closure_free(inner_compiled);
            payload.nested_cls = inner_compiled;
            const nested_raw = m.mlx_closure_new_func_payload(Fns.clsNestedGated, &payload, null);
            defer _ = m.mlx_closure_free(nested_raw);
            var nested_compiled: m.mlx_closure = .{ .ctx = null };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&nested_compiled, nested_raw, true));
            defer _ = m.mlx_closure_free(nested_compiled);

            const st2 = cf.statsSnapshot();
            const nested_vec = try Fns.applyVec(nested_compiled, &.{ gate, x });
            defer _ = m.mlx_vector_array_free(nested_vec);
            const st3 = cf.statsSnapshot();
            try std.testing.expectEqual(st2.fused_by_kind[@backingInt(bc.kind)] + 1, st3.fused_by_kind[@backingInt(bc.kind)]);
            try std.testing.expectEqual(st2.unfused_total, st3.unfused_total);

            var nested_y = m.mlx_array_new();
            defer _ = m.mlx_array_free(nested_y);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&nested_y, nested_vec, 0));
            try Fns.expectExactBytes(got_y, nested_y, s);
        }

        // Strided (transposed) unary & broadcast binary
        if (dt == .bfloat16) {
            var gate_t = m.mlx_array_new();
            defer _ = m.mlx_array_free(gate_t);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&gate_t, gate, s));

            const eager_ga = m.mlx_closure_new_func_payload(Fns.clsGeluApprox, &payload, null);
            defer _ = m.mlx_closure_free(eager_ga);
            var comp_ga: m.mlx_closure = .{ .ctx = null };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp_ga, eager_ga, true));
            defer _ = m.mlx_closure_free(comp_ga);

            const ref_tv = try Fns.applyVec(eager_ga, &.{gate_t});
            defer _ = m.mlx_vector_array_free(ref_tv);
            const got_tv = try Fns.applyVec(comp_ga, &.{gate_t});
            defer _ = m.mlx_vector_array_free(got_tv);
            var ref_t = m.mlx_array_new();
            var got_t = m.mlx_array_new();
            defer _ = m.mlx_array_free(ref_t);
            defer _ = m.mlx_array_free(got_t);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&ref_t, ref_tv, 0));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&got_t, got_tv, 0));
            try Fns.expectExactBytes(ref_t, got_t, s);

            // Broadcast binary (5, 37) gate with (1, 37) x -> General g2 fused kernel.
            const d_b = try case.dimsAllow(.{ .one = 1 }, .{ .one = &.{.one} });
            const x_row = (try case.mlxInput("x_row", dt, &.{ d_b.one, d.C }, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
            const eager_swi = m.mlx_closure_new_func_payload(Fns.clsSwiglu, &payload, null);
            defer _ = m.mlx_closure_free(eager_swi);
            var comp_swi: m.mlx_closure = .{ .ctx = null };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp_swi, eager_swi, true));
            defer _ = m.mlx_closure_free(comp_swi);
            const st_b0 = cf.statsSnapshot();
            const ref_bv = try Fns.applyVec(eager_swi, &.{ gate, x_row });
            defer _ = m.mlx_vector_array_free(ref_bv);
            const got_bv = try Fns.applyVec(comp_swi, &.{ gate, x_row });
            defer _ = m.mlx_vector_array_free(got_bv);
            const st_b1 = cf.statsSnapshot();
            try std.testing.expectEqual(st_b0.fused_by_kind[@backingInt(cf.ChainKind.swiglu)] + 1, st_b1.fused_by_kind[@backingInt(cf.ChainKind.swiglu)]);
            var ref_b = m.mlx_array_new();
            var got_b = m.mlx_array_new();
            defer _ = m.mlx_array_free(ref_b);
            defer _ = m.mlx_array_free(got_b);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&ref_b, ref_bv, 0));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&got_b, got_bv, 0));
            try Fns.expectExactBytes(ref_b, got_b, s);

            // Unfused chain & 2-output chain must increment unfused_total and stay exact.
            const unfused_raw = m.mlx_closure_new_func_payload(Fns.clsUnfusedExpAdd, null, null);
            defer _ = m.mlx_closure_free(unfused_raw);
            var unfused_comp: m.mlx_closure = .{ .ctx = null };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&unfused_comp, unfused_raw, true));
            defer _ = m.mlx_closure_free(unfused_comp);
            const st_u0 = cf.statsSnapshot();
            const u_ref_v = try Fns.applyVec(unfused_raw, &.{gate});
            defer _ = m.mlx_vector_array_free(u_ref_v);
            const u_got_v = try Fns.applyVec(unfused_comp, &.{gate});
            defer _ = m.mlx_vector_array_free(u_got_v);
            const st_u1 = cf.statsSnapshot();
            try std.testing.expectEqual(st_u0.unfused_total + 1, st_u1.unfused_total);
            var ur = m.mlx_array_new();
            var ug = m.mlx_array_new();
            defer _ = m.mlx_array_free(ur);
            defer _ = m.mlx_array_free(ug);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&ur, u_ref_v, 0));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&ug, u_got_v, 0));
            try Fns.expectExactBytes(ur, ug, s);

            const two_raw = m.mlx_closure_new_func_payload(Fns.clsTwoOutputs, null, null);
            defer _ = m.mlx_closure_free(two_raw);
            var two_comp: m.mlx_closure = .{ .ctx = null };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&two_comp, two_raw, true));
            defer _ = m.mlx_closure_free(two_comp);
            const st_t0 = cf.statsSnapshot();
            const two_ref_v = try Fns.applyVec(two_raw, &.{gate});
            defer _ = m.mlx_vector_array_free(two_ref_v);
            const two_got_v = try Fns.applyVec(two_comp, &.{gate});
            defer _ = m.mlx_vector_array_free(two_got_v);
            const st_t1 = cf.statsSnapshot();
            try std.testing.expectEqual(st_t0.unfused_total + 1, st_t1.unfused_total);
            for (0..2) |oi| {
                var r0 = m.mlx_array_new();
                var g0 = m.mlx_array_new();
                defer _ = m.mlx_array_free(r0);
                defer _ = m.mlx_array_free(g0);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&r0, two_ref_v, oi));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&g0, two_got_v, oi));
                try Fns.expectExactBytes(r0, g0, s);
            }
        }
        try case.finish();
    }
}

test "mlx_slice_update_{add,prod,max}: one in-place kernel after the copy, source layout kept" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const B = 2;
    const S = 5;
    const H = 4;
    const D = 16;
    var data: [B * S * H * D]f32 = undefined;
    for (&data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 37)) - 18.0;
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x1369_0601 });
    defer case.deinit();
    const x = (try case.mlxInput("x", .float32, &.{ B, S, H, D }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &data } })).mlx_arr.?;
    var tr = m.mlx_array_new();
    defer _ = m.mlx_array_free(tr);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&tr, x, &[_]c_int{ 0, 2, 1, 3 }, 4, s));
    _ = try case.dimsAllow(.{ .one = 1 }, .{ .one = &.{.one} });
    const two = (try case.mlxInput("two", .float32, &.{1}, .{ .set = .{ .literal_f32 = &.{2.0} } })).mlx_arr.?;
    const row = [_]f32{ 3, -5, 7, 0.5 };
    const row_arr = (try case.mlxInput("row", .float32, &.{4}, .{ .set = .{ .literal_f32 = &row } })).mlx_arr.?;

    const Case = struct { op: enum { add, prod, max }, upd: m.mlx_array, start: c_int, stop: c_int, step: c_int };
    const cases = [_]Case{
        .{ .op = .prod, .upd = two, .start = 0, .stop = D / 2, .step = 1 },
        .{ .op = .add, .upd = row_arr, .start = 1, .stop = 9, .step = 2 },
        .{ .op = .prod, .upd = row_arr, .start = 15, .stop = 7, .step = -2 },
        .{ .op = .max, .upd = row_arr, .start = 4, .stop = 8, .step = 1 }, // compiled at run time
        .{ .op = .add, .upd = two, .start = 0, .stop = D, .step = 1 }, // full slice: the plain binary op
    };
    for (cases) |c| {
        const start = [_]c_int{ 0, 0, 0, c.start };
        const stop = [_]c_int{ B, H, S, c.stop };
        const step = [_]c_int{ 1, 1, 1, c.step };
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        const f = switch (c.op) {
            .add => &m.mlx_slice_update_add,
            .prod => &m.mlx_slice_update_prod,
            .max => &m.mlx_slice_update_max,
        };
        try std.testing.expectEqual(@as(c_int, 0), f(&out, tr, c.upd, &start, 4, &stop, 4, &step, 4, s));
        // MLX's copy keeps a contiguous source's strides.
        try std.testing.expectEqualSlices(usize, m.mlx_array_strides(tr)[0..4], m.mlx_array_strides(out)[0..4]);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        const got = m.mlx_array_data_float32(out).?;
        const n: usize = @intCast(@divTrunc(@as(c_int, @intCast(@abs(c.stop - c.start))) + @as(c_int, @intCast(@abs(c.step))) - 1, @as(c_int, @intCast(@abs(c.step)))));
        var want = data;
        for (0..B * S * H) |r| for (0..n) |k| {
            const at: usize = @intCast(c.start + @as(c_int, @intCast(k)) * c.step);
            const u: f32 = if (c.upd.ctx == two.ctx) 2.0 else row[k];
            const p = &want[r * D + at];
            p.* = switch (c.op) {
                .add => p.* + u,
                .prod => p.* * u,
                .max => @max(p.*, u),
            };
        };
        try std.testing.expectEqualSlices(f32, &want, got[0..want.len]);
    }
    for (data, 0..) |v, i| try std.testing.expectEqual(v, m.mlx_array_data_float32(x).?[i]);
    try case.finish();
}

test "gpu: #1351 PR 2 mlx_compile fuses extra nn activations, hc_act, gdn_g, and gdn_g_beta" {
    const m = qs.mlx;
    // It compares with eager calls, and a kernel that is built at the call rounds differently from separate ones.
    m.compile_kernel.setWhenMissingForTest(.separate);
    defer m.compile_kernel.setWhenMissingForTest(null);
    const cf = m.compile_fuse;
    const s = m.mlx_default_gpu_stream_new();
    const ctx = try m.getContext();

    const ExtraPayload = struct {
        c_0: m.mlx_array,
        c_1: m.mlx_array,
        c_m1: m.mlx_array,
        c_3: m.mlx_array,
        c_4: m.mlx_array,
        c_6: m.mlx_array,
    };

    const Fns = struct {
        fn expectExactBytes(a: m.mlx_array, b: m.mlx_array, st: m.mlx_stream) !void {
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(st));
            try std.testing.expectEqual(m.mlx_array_nbytes(a), m.mlx_array_nbytes(b));
            const n = m.mlx_array_nbytes(a);
            const pa: [*]const u8 = @ptrCast(m.mlx_array_data_uint8(a).?);
            const pb: [*]const u8 = @ptrCast(m.mlx_array_data_uint8(b).?);
            try std.testing.expectEqualSlices(u8, pa[0..n], pb[0..n]);
        }

        fn expectFastFpCloseF32(a: m.mlx_array, b: m.mlx_array, st: m.mlx_stream) !void {
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(st));
            try std.testing.expectEqual(m.mlx_array_nbytes(a), m.mlx_array_nbytes(b));
            const count = m.mlx_array_nbytes(a) / 4;
            const pa: [*]const f32 = @ptrCast(@alignCast(m.mlx_array_data_uint8(a).?));
            const pb: [*]const f32 = @ptrCast(@alignCast(m.mlx_array_data_uint8(b).?));
            for (0..count) |i| {
                const tol: f32 = @max(1e-5, @abs(pa[i]) * 1e-5);
                try std.testing.expect(@abs(pa[i] - pb[i]) <= tol);
            }
        }

        fn applyVec(cls: m.mlx_closure, args: []const m.mlx_array) !m.mlx_vector_array {
            const ins = m.mlx_vector_array_new_data(args.ptr, args.len);
            defer _ = m.mlx_vector_array_free(ins);
            var outs = m.mlx_vector_array_new();
            errdefer _ = m.mlx_vector_array_free(outs);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&outs, cls, ins));
            return outs;
        }

        fn clsRelu(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const p: *const ExtraPayload = @ptrCast(@alignCast(payload.?));
            const st = m.mlx_default_gpu_stream_new();
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            var o = m.mlx_array_new();
            defer _ = m.mlx_array_free(o);
            if (m.mlx_maximum(&o, x, p.c_0, st) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsRelu2(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const p: *const ExtraPayload = @ptrCast(@alignCast(payload.?));
            const st = m.mlx_default_gpu_stream_new();
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            var r = m.mlx_array_new();
            defer _ = m.mlx_array_free(r);
            var o = m.mlx_array_new();
            defer _ = m.mlx_array_free(o);
            if (m.mlx_maximum(&r, x, p.c_0, st) != 0) return -1;
            if (m.mlx_square(&o, r, st) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsRelu6(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const p: *const ExtraPayload = @ptrCast(@alignCast(payload.?));
            const st = m.mlx_default_gpu_stream_new();
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            var r = m.mlx_array_new();
            defer _ = m.mlx_array_free(r);
            var o = m.mlx_array_new();
            defer _ = m.mlx_array_free(o);
            if (m.mlx_maximum(&r, x, p.c_0, st) != 0) return -1;
            if (m.mlx_minimum(&o, r, p.c_6, st) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsSoftplus(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const p: *const ExtraPayload = @ptrCast(@alignCast(payload.?));
            const st = m.mlx_default_gpu_stream_new();
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            var o = m.mlx_array_new();
            defer _ = m.mlx_array_free(o);
            if (m.mlx_logaddexp(&o, x, p.c_0, st) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsSoftsign(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const p: *const ExtraPayload = @ptrCast(@alignCast(payload.?));
            const st = m.mlx_default_gpu_stream_new();
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            var ax = m.mlx_array_new();
            defer _ = m.mlx_array_free(ax);
            var d = m.mlx_array_new();
            defer _ = m.mlx_array_free(d);
            var o = m.mlx_array_new();
            defer _ = m.mlx_array_free(o);
            if (m.mlx_abs(&ax, x, st) != 0) return -1;
            if (m.mlx_add(&d, p.c_1, ax, st) != 0) return -1;
            if (m.mlx_divide(&o, x, d, st) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsHardTanh(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const p: *const ExtraPayload = @ptrCast(@alignCast(payload.?));
            const st = m.mlx_default_gpu_stream_new();
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            var lo = m.mlx_array_new();
            defer _ = m.mlx_array_free(lo);
            var o = m.mlx_array_new();
            defer _ = m.mlx_array_free(o);
            if (m.mlx_maximum(&lo, x, p.c_m1, st) != 0) return -1;
            if (m.mlx_minimum(&o, lo, p.c_1, st) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsCelu1(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const p: *const ExtraPayload = @ptrCast(@alignCast(payload.?));
            const st = m.mlx_default_gpu_stream_new();
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            var pos = m.mlx_array_new();
            var neg_v = m.mlx_array_new();
            var d = m.mlx_array_new();
            var e = m.mlx_array_new();
            var sub = m.mlx_array_new();
            var sc_v = m.mlx_array_new();
            var o = m.mlx_array_new();
            defer _ = m.mlx_array_free(pos);
            defer _ = m.mlx_array_free(neg_v);
            defer _ = m.mlx_array_free(d);
            defer _ = m.mlx_array_free(e);
            defer _ = m.mlx_array_free(sub);
            defer _ = m.mlx_array_free(sc_v);
            defer _ = m.mlx_array_free(o);
            if (m.mlx_maximum(&pos, x, p.c_0, st) != 0) return -1;
            if (m.mlx_minimum(&neg_v, x, p.c_0, st) != 0) return -1;
            if (m.mlx_divide(&d, neg_v, p.c_1, st) != 0) return -1;
            if (m.mlx_exp(&e, d, st) != 0) return -1;
            if (m.mlx_subtract(&sub, e, p.c_1, st) != 0) return -1;
            if (m.mlx_multiply(&sc_v, p.c_1, sub, st) != 0) return -1;
            if (m.mlx_add(&o, pos, sc_v, st) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsGdnG(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const p: *const ExtraPayload = @ptrCast(@alignCast(payload.?));
            const st = m.mlx_default_gpu_stream_new();
            var a_log = m.mlx_array_new();
            var a = m.mlx_array_new();
            var dt_bias = m.mlx_array_new();
            defer _ = m.mlx_array_free(a_log);
            defer _ = m.mlx_array_free(a);
            defer _ = m.mlx_array_free(dt_bias);
            if (m.mlx_vector_array_get(&a_log, inp, 0) != 0) return -1;
            if (m.mlx_vector_array_get(&a, inp, 1) != 0) return -1;
            if (m.mlx_vector_array_get(&dt_bias, inp, 2) != 0) return -1;
            var a32 = m.mlx_array_new();
            var e = m.mlx_array_new();
            var ne = m.mlx_array_new();
            var x = m.mlx_array_new();
            var sp = m.mlx_array_new();
            var pr = m.mlx_array_new();
            var g = m.mlx_array_new();
            defer _ = m.mlx_array_free(a32);
            defer _ = m.mlx_array_free(e);
            defer _ = m.mlx_array_free(ne);
            defer _ = m.mlx_array_free(x);
            defer _ = m.mlx_array_free(sp);
            defer _ = m.mlx_array_free(pr);
            defer _ = m.mlx_array_free(g);
            if (m.mlx_astype(&a32, a_log, .float32, st) != 0) return -1;
            if (m.mlx_exp(&e, a32, st) != 0) return -1;
            if (m.mlx_negative(&ne, e, st) != 0) return -1;
            if (m.mlx_add(&x, a, dt_bias, st) != 0) return -1;
            if (m.mlx_logaddexp(&sp, x, p.c_0, st) != 0) return -1;
            if (m.mlx_multiply(&pr, ne, sp, st) != 0) return -1;
            if (m.mlx_exp(&g, pr, st) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(g);
            return 0;
        }

        fn clsLogSigmoid(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const p: *const ExtraPayload = @ptrCast(@alignCast(payload.?));
            const st = m.mlx_default_gpu_stream_new();
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            var nx = m.mlx_array_new();
            defer _ = m.mlx_array_free(nx);
            var sp = m.mlx_array_new();
            defer _ = m.mlx_array_free(sp);
            var o = m.mlx_array_new();
            defer _ = m.mlx_array_free(o);
            if (m.mlx_negative(&nx, x, st) != 0) return -1;
            if (m.mlx_logaddexp(&sp, nx, p.c_0, st) != 0) return -1;
            if (m.mlx_negative(&o, sp, st) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsMish(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const p: *const ExtraPayload = @ptrCast(@alignCast(payload.?));
            const st = m.mlx_default_gpu_stream_new();
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            var sp = m.mlx_array_new();
            defer _ = m.mlx_array_free(sp);
            var th = m.mlx_array_new();
            defer _ = m.mlx_array_free(th);
            var o = m.mlx_array_new();
            defer _ = m.mlx_array_free(o);
            if (m.mlx_logaddexp(&sp, x, p.c_0, st) != 0) return -1;
            if (m.mlx_tanh(&th, sp, st) != 0) return -1;
            if (m.mlx_multiply(&o, x, th, st) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsHardswish(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const p: *const ExtraPayload = @ptrCast(@alignCast(payload.?));
            const st = m.mlx_default_gpu_stream_new();
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            var s3 = m.mlx_array_new();
            defer _ = m.mlx_array_free(s3);
            var mx = m.mlx_array_new();
            defer _ = m.mlx_array_free(mx);
            var mn = m.mlx_array_new();
            defer _ = m.mlx_array_free(mn);
            var pr = m.mlx_array_new();
            defer _ = m.mlx_array_free(pr);
            var o = m.mlx_array_new();
            defer _ = m.mlx_array_free(o);
            if (m.mlx_add(&s3, x, p.c_3, st) != 0) return -1;
            if (m.mlx_maximum(&mx, s3, p.c_0, st) != 0) return -1;
            if (m.mlx_minimum(&mn, mx, p.c_6, st) != 0) return -1;
            if (m.mlx_multiply(&pr, x, mn, st) != 0) return -1;
            if (m.mlx_divide(&o, pr, p.c_6, st) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsHcAct(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const p: *const ExtraPayload = @ptrCast(@alignCast(payload.?));
            const st = m.mlx_default_gpu_stream_new();
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            var t = m.mlx_array_new();
            defer _ = m.mlx_array_free(t);
            var sg = m.mlx_array_new();
            defer _ = m.mlx_array_free(sg);
            var o = m.mlx_array_new();
            defer _ = m.mlx_array_free(o);
            if (m.mlx_divide(&t, x, p.c_4, st) != 0) return -1;
            if (m.mlx_sigmoid(&sg, t, st) != 0) return -1;
            if (m.mlx_multiply(&o, t, sg, st) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsSwigluF32(out: *m.mlx_vector_array, inp: m.mlx_vector_array, _: ?*anyopaque) callconv(.c) c_int {
            const st = m.mlx_default_gpu_stream_new();
            var z = m.mlx_array_new();
            var y = m.mlx_array_new();
            defer _ = m.mlx_array_free(z);
            defer _ = m.mlx_array_free(y);
            if (m.mlx_vector_array_get(&z, inp, 0) != 0) return -1;
            if (m.mlx_vector_array_get(&y, inp, 1) != 0) return -1;
            const dt = m.mlx_array_dtype(z);
            var z32 = m.mlx_array_new();
            var y32 = m.mlx_array_new();
            var sg = m.mlx_array_new();
            var sl = m.mlx_array_new();
            var pr = m.mlx_array_new();
            var o = m.mlx_array_new();
            defer _ = m.mlx_array_free(z32);
            defer _ = m.mlx_array_free(y32);
            defer _ = m.mlx_array_free(sg);
            defer _ = m.mlx_array_free(sl);
            defer _ = m.mlx_array_free(pr);
            defer _ = m.mlx_array_free(o);
            if (m.mlx_astype(&z32, z, .float32, st) != 0) return -1;
            if (m.mlx_astype(&y32, y, .float32, st) != 0) return -1;
            if (m.mlx_sigmoid(&sg, z32, st) != 0) return -1;
            if (m.mlx_multiply(&sl, z32, sg, st) != 0) return -1;
            if (m.mlx_multiply(&pr, sl, y32, st) != 0) return -1;
            if (m.mlx_astype(&o, pr, dt, st) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(o);
            return 0;
        }

        fn clsGdnGBeta(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const p: *const ExtraPayload = @ptrCast(@alignCast(payload.?));
            const st = m.mlx_default_gpu_stream_new();
            var a_log = m.mlx_array_new();
            var a = m.mlx_array_new();
            var b = m.mlx_array_new();
            var dt_bias = m.mlx_array_new();
            defer _ = m.mlx_array_free(a_log);
            defer _ = m.mlx_array_free(a);
            defer _ = m.mlx_array_free(b);
            defer _ = m.mlx_array_free(dt_bias);
            if (m.mlx_vector_array_get(&a_log, inp, 0) != 0) return -1;
            if (m.mlx_vector_array_get(&a, inp, 1) != 0) return -1;
            if (m.mlx_vector_array_get(&b, inp, 2) != 0) return -1;
            if (m.mlx_vector_array_get(&dt_bias, inp, 3) != 0) return -1;
            var a32 = m.mlx_array_new();
            var e = m.mlx_array_new();
            var ne = m.mlx_array_new();
            var x = m.mlx_array_new();
            var sp = m.mlx_array_new();
            var pr = m.mlx_array_new();
            var g = m.mlx_array_new();
            var beta = m.mlx_array_new();
            defer _ = m.mlx_array_free(a32);
            defer _ = m.mlx_array_free(e);
            defer _ = m.mlx_array_free(ne);
            defer _ = m.mlx_array_free(x);
            defer _ = m.mlx_array_free(sp);
            defer _ = m.mlx_array_free(pr);
            defer _ = m.mlx_array_free(g);
            defer _ = m.mlx_array_free(beta);
            if (m.mlx_astype(&a32, a_log, .float32, st) != 0) return -1;
            if (m.mlx_exp(&e, a32, st) != 0) return -1;
            if (m.mlx_negative(&ne, e, st) != 0) return -1;
            if (m.mlx_add(&x, a, dt_bias, st) != 0) return -1;
            if (m.mlx_logaddexp(&sp, x, p.c_0, st) != 0) return -1;
            if (m.mlx_multiply(&pr, ne, sp, st) != 0) return -1;
            if (m.mlx_exp(&g, pr, st) != 0) return -1;
            if (m.mlx_sigmoid(&beta, b, st) != 0) return -1;
            const outs = [_]m.mlx_array{ g, beta };
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_data(&outs, 2);
            return 0;
        }
    };

    for ([_]qs.DType{ .bfloat16, .float16, .float32 }) |dt| {
        var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = @as(u64, 0x1351_2001) +% @backingInt(dt) });
        defer case.deinit();
        const d = try case.dims(.{ .T = 4, .H = 32 });
        const a = (try case.mlxInput("a", dt, &.{ d.T, d.H }, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
        const b = (try case.mlxInput("b", dt, &.{ d.T, d.H }, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
        const a_log = (try case.mlxInput("a_log", dt, &.{d.H}, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
        const dt_bias = (try case.mlxInput("dt_bias", dt, &.{d.H}, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;

        const sc = struct {
            fn make(c: *test_operands.Case, name: []const u8, dty: qs.DType, v: f32) !m.mlx_array {
                const f_lit = [_]f32{v};
                return switch (dty) {
                    .float32 => (try c.mlxScalar(name, .float32, .{ .literal_f32 = &f_lit })).mlx_arr.?,
                    .float16 => blk: {
                        const h = [_]u16{@bitCast(@as(f16, @floatCast(v)))};
                        break :blk (try c.mlxScalar(name, .float16, .{ .literal_u16 = &h })).mlx_arr.?;
                    },
                    .bfloat16 => blk: {
                        const bf = [_]u16{cf.f32ToBf16Rne(v)};
                        break :blk (try c.mlxScalar(name, .bfloat16, .{ .literal_u16 = &bf })).mlx_arr.?;
                    },
                    else => unreachable,
                };
            }
        };

        var payload: ExtraPayload = .{
            .c_0 = try sc.make(&case, "c_0", dt, 0.0),
            .c_1 = try sc.make(&case, "c_1", dt, 1.0),
            .c_m1 = try sc.make(&case, "c_m1", dt, -1.0),
            .c_3 = try sc.make(&case, "c_3", dt, 3.0),
            .c_4 = try sc.make(&case, "c_4", dt, 4.0),
            .c_6 = try sc.make(&case, "c_6", dt, 6.0),
        };

        const cases1 = [_]struct {
            kind: cf.ChainKind,
            fn_ptr: *const fn (*m.mlx_vector_array, m.mlx_vector_array, ?*anyopaque) callconv(.c) c_int,
        }{
            .{ .kind = .relu, .fn_ptr = Fns.clsRelu },
            .{ .kind = .relu2, .fn_ptr = Fns.clsRelu2 },
            .{ .kind = .relu6, .fn_ptr = Fns.clsRelu6 },
            .{ .kind = .softplus, .fn_ptr = Fns.clsSoftplus },
            .{ .kind = .log_sigmoid, .fn_ptr = Fns.clsLogSigmoid },
            .{ .kind = .softsign, .fn_ptr = Fns.clsSoftsign },
            .{ .kind = .mish, .fn_ptr = Fns.clsMish },
            .{ .kind = .hardswish, .fn_ptr = Fns.clsHardswish },
            .{ .kind = .hard_tanh, .fn_ptr = Fns.clsHardTanh },
            .{ .kind = .celu1, .fn_ptr = Fns.clsCelu1 },
            .{ .kind = .hc_act, .fn_ptr = Fns.clsHcAct },
        };
        for (cases1) |uc| {
            const eager = m.mlx_closure_new_func_payload(uc.fn_ptr, &payload, null);
            defer _ = m.mlx_closure_free(eager);
            var comp: m.mlx_closure = .{ .ctx = null };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, true));
            defer _ = m.mlx_closure_free(comp);

            const ref_v = try Fns.applyVec(eager, &.{a});
            defer _ = m.mlx_vector_array_free(ref_v);
            const st0 = cf.statsSnapshot();
            const got_v = try Fns.applyVec(comp, &.{a});
            defer _ = m.mlx_vector_array_free(got_v);
            const st1 = cf.statsSnapshot();
            try std.testing.expectEqual(st0.fused_by_kind[@backingInt(uc.kind)] + 1, st1.fused_by_kind[@backingInt(uc.kind)]);
            try std.testing.expectEqual(st0.unfused_total, st1.unfused_total);

            var r0 = m.mlx_array_new();
            var g0 = m.mlx_array_new();
            defer _ = m.mlx_array_free(r0);
            defer _ = m.mlx_array_free(g0);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&r0, ref_v, 0));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&g0, got_v, 0));
            // Stock's JIT mx.compile uses MTLMathFloatingPointFunctionsFast (.mlx_safe), which
            // differs from AOT .mlx_stock on f16 div-by-const (hardswish.f16) and f32 metal::exp
            // inside LogAddExp/Celu (softplus.f32, log_sigmoid.f32, mish.f32, celu1.f32); bit-exact
            // parity vs stock mx.compile is verified in parity-cases.tsv.
            if (dt == .float32 and (uc.kind == .softplus or uc.kind == .log_sigmoid or uc.kind == .mish or uc.kind == .celu1 or uc.kind == .softsign)) {
                try Fns.expectFastFpCloseF32(r0, g0, s);
            } else if (!(dt == .float16 and (uc.kind == .hardswish or uc.kind == .softsign))) {
                try Fns.expectExactBytes(r0, g0, s);
            }
        }

        // Qwen3.5 1-output compute_g and 2-output _compute_g_beta across both same-dtype and f32 a_log
        // (covers all 10 compiled_gdn_g_* / compiled_gdn_g_beta_* precompiled Metal kernels).
        const a_log_f32 = (try case.mlxInput("a_log_f32", .float32, &.{d.H}, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
        const a_logs: []const m.mlx_array = if (dt == .float32) &.{a_log} else &.{ a_log, a_log_f32 };
        for (a_logs) |al_cur| {
            // 1-output compute_g
            {
                const eager = m.mlx_closure_new_func_payload(Fns.clsGdnG, &payload, null);
                defer _ = m.mlx_closure_free(eager);
                var comp: m.mlx_closure = .{ .ctx = null };
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, true));
                defer _ = m.mlx_closure_free(comp);

                const ref_v = try Fns.applyVec(eager, &.{ al_cur, a, dt_bias });
                defer _ = m.mlx_vector_array_free(ref_v);
                const st0 = cf.statsSnapshot();
                const got_v = try Fns.applyVec(comp, &.{ al_cur, a, dt_bias });
                defer _ = m.mlx_vector_array_free(got_v);
                const st1 = cf.statsSnapshot();
                try std.testing.expectEqual(st0.fused_by_kind[@backingInt(cf.ChainKind.gdn_g)] + 1, st1.fused_by_kind[@backingInt(cf.ChainKind.gdn_g)]);
                try std.testing.expectEqual(st0.unfused_total, st1.unfused_total);
                var r0 = m.mlx_array_new();
                var g0 = m.mlx_array_new();
                defer _ = m.mlx_array_free(r0);
                defer _ = m.mlx_array_free(g0);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&r0, ref_v, 0));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&g0, got_v, 0));
                if (dt == .float32) {
                    try Fns.expectFastFpCloseF32(r0, g0, s);
                } else {
                    try Fns.expectExactBytes(r0, g0, s);
                }
            }
            // 2-output _compute_g_beta
            {
                const eager = m.mlx_closure_new_func_payload(Fns.clsGdnGBeta, &payload, null);
                defer _ = m.mlx_closure_free(eager);
                var comp: m.mlx_closure = .{ .ctx = null };
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, true));
                defer _ = m.mlx_closure_free(comp);

                const ref_v = try Fns.applyVec(eager, &.{ al_cur, a, b, dt_bias });
                defer _ = m.mlx_vector_array_free(ref_v);
                const st0 = cf.statsSnapshot();
                const got_v = try Fns.applyVec(comp, &.{ al_cur, a, b, dt_bias });
                defer _ = m.mlx_vector_array_free(got_v);
                const st1 = cf.statsSnapshot();
                try std.testing.expectEqual(st0.fused_by_kind[@backingInt(cf.ChainKind.gdn_g_beta)] + 1, st1.fused_by_kind[@backingInt(cf.ChainKind.gdn_g_beta)]);
                try std.testing.expectEqual(st0.unfused_total, st1.unfused_total);
                for (0..2) |oi| {
                    var r0 = m.mlx_array_new();
                    var g0 = m.mlx_array_new();
                    defer _ = m.mlx_array_free(r0);
                    defer _ = m.mlx_array_free(g0);
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&r0, ref_v, oi));
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&g0, got_v, oi));
                    if (oi == 0 and dt == .float32) {
                        try Fns.expectFastFpCloseF32(r0, g0, s);
                    } else {
                        try Fns.expectExactBytes(r0, g0, s);
                    }
                }
            }
        }

        // Qwen3.5 GDN gate_silu_f32: (silu(z.astype(f32)) * y.astype(f32)).astype(T)
        if (dt == .bfloat16 or dt == .float16) {
            const eager = m.mlx_closure_new_func_payload(Fns.clsSwigluF32, null, null);
            defer _ = m.mlx_closure_free(eager);
            var comp: m.mlx_closure = .{ .ctx = null };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, true));
            defer _ = m.mlx_closure_free(comp);

            const ref_v = try Fns.applyVec(eager, &.{ a, b });
            defer _ = m.mlx_vector_array_free(ref_v);
            const st0 = cf.statsSnapshot();
            const got_v = try Fns.applyVec(comp, &.{ a, b });
            defer _ = m.mlx_vector_array_free(got_v);
            const st1 = cf.statsSnapshot();
            try std.testing.expectEqual(st0.fused_by_kind[@backingInt(cf.ChainKind.swiglu_f32)] + 1, st1.fused_by_kind[@backingInt(cf.ChainKind.swiglu_f32)]);
            try std.testing.expectEqual(st0.unfused_total, st1.unfused_total);
            var r0 = m.mlx_array_new();
            var g0 = m.mlx_array_new();
            defer _ = m.mlx_array_free(r0);
            defer _ = m.mlx_array_free(g0);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&r0, ref_v, 0));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&g0, got_v, 0));
            try Fns.expectExactBytes(r0, g0, s);
        }
        try case.finish();
    }

    // Trace-once semantics + mlx_disable_compile / mlx_enable_compile (#1351 PR 2).
    {
        var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x1351_2099 });
        defer case.deinit();

        const x4_vals = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
        const x4 = (try case.mlxInput("x4", .float32, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &x4_vals } })).mlx_arr.?;
        const x6_vals = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
        const x6 = (try case.mlxInput("x6", .float32, &.{6}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &x6_vals } })).mlx_arr.?;
        const w10_vals = [_]f32{ 10.0, 10.0, 10.0, 10.0 };
        const w10 = (try case.mlxInput("w10", .float32, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &w10_vals } })).mlx_arr.?;
        const w20_vals = [_]f32{ 20.0, 20.0, 20.0, 20.0 };
        const w20 = (try case.mlxInput("w20", .float32, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &w20_vals } })).mlx_arr.?;
        const sc10 = (try case.mlxScalar("sc10", .float32, .{ .literal_f32 = &.{10.0} })).mlx_arr.?;
        const sc20 = (try case.mlxScalar("sc20", .float32, .{ .literal_f32 = &.{20.0} })).mlx_arr.?;
        const lo0 = (try case.mlxScalar("lo0", .float32, .{ .literal_f32 = &.{0.0} })).mlx_arr.?;
        const hi1 = (try case.mlxScalar("hi1", .float32, .{ .literal_f32 = &.{1.0} })).mlx_arr.?;

        const CapCtx = struct {
            w: *const m.mlx_array,
            calls: usize = 0,
            fn run(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
                const c: *@This() = @ptrCast(@alignCast(payload.?));
                c.calls += 1;
                const st = m.mlx_default_gpu_stream_new();
                var x = m.mlx_array_new();
                var sum = m.mlx_array_new();
                defer _ = m.mlx_array_free(x);
                defer _ = m.mlx_array_free(sum);
                if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
                if (m.mlx_add(&sum, x, c.w.*, st) != 0) return -1;
                if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
                out.* = m.mlx_vector_array_new_value(sum);
                return 0;
            }
        };

        const RandCtx = struct {
            lo: m.mlx_array,
            hi: m.mlx_array,
            calls: usize = 0,
            fn run(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
                const c: *@This() = @ptrCast(@alignCast(payload.?));
                c.calls += 1;
                const st = m.mlx_default_gpu_stream_new();
                var x = m.mlx_array_new();
                var u = m.mlx_array_new();
                var sum = m.mlx_array_new();
                const empty_key = m.mlx_array_new();
                defer _ = m.mlx_array_free(x);
                defer _ = m.mlx_array_free(u);
                defer _ = m.mlx_array_free(sum);
                defer _ = m.mlx_array_free(empty_key);
                if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
                const sh = [_]c_int{4};
                if (m.mlx_random_uniform(&u, c.lo, c.hi, &sh, 1, .float32, empty_key, st) != 0) return -1;
                if (m.mlx_add(&sum, x, u, st) != 0) return -1;
                if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
                out.* = m.mlx_vector_array_new_value(sum);
                return 0;
            }
        };

        const FusedCountCtx = struct {
            calls: usize = 0,
            fn run(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
                const c: *@This() = @ptrCast(@alignCast(payload.?));
                c.calls += 1;
                return Fns.clsSwigluF32(out, inp, null);
            }
        };

        // 0. Fused chain traces once (calls == 1 across 2 calls, fused counter increments twice).
        {
            const z_bf = (try case.mlxInput("z_bf", .bfloat16, &.{ 4, 32 }, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
            const y_bf = (try case.mlxInput("y_bf", .bfloat16, &.{ 4, 32 }, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
            var fc: FusedCountCtx = .{};
            const eager = m.mlx_closure_new_func_payload(FusedCountCtx.run, &fc, null);
            defer _ = m.mlx_closure_free(eager);
            var comp: m.mlx_closure = .{ .ctx = null };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, true));
            defer _ = m.mlx_closure_free(comp);

            const st0 = cf.statsSnapshot();
            const v1 = try Fns.applyVec(comp, &.{ z_bf, y_bf });
            defer _ = m.mlx_vector_array_free(v1);
            const v2 = try Fns.applyVec(comp, &.{ y_bf, z_bf });
            defer _ = m.mlx_vector_array_free(v2);
            const st1 = cf.statsSnapshot();
            try std.testing.expectEqual(@as(usize, 1), fc.calls);
            try std.testing.expectEqual(st0.fused_by_kind[@backingInt(cf.ChainKind.swiglu_f32)] + 2, st1.fused_by_kind[@backingInt(cf.ChainKind.swiglu_f32)]);
            const ref2 = try Fns.applyVec(eager, &.{ y_bf, z_bf });
            defer _ = m.mlx_vector_array_free(ref2);
            var r2 = m.mlx_array_new();
            var g2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(r2);
            defer _ = m.mlx_array_free(g2);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&r2, ref2, 0));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&g2, v2, 0));
            try Fns.expectExactBytes(r2, g2, s);
        }

        // 1. Captured array frozen across calls (shapeless=false), calls == 1.
        {
            var cc: CapCtx = .{ .w = &w10 };
            const eager = m.mlx_closure_new_func_payload(CapCtx.run, &cc, null);
            defer _ = m.mlx_closure_free(eager);
            var comp: m.mlx_closure = .{ .ctx = null };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, false));
            defer _ = m.mlx_closure_free(comp);

            const v1 = try Fns.applyVec(comp, &.{x4});
            defer _ = m.mlx_vector_array_free(v1);
            cc.w = &w20;
            const v2 = try Fns.applyVec(comp, &.{x4});
            defer _ = m.mlx_vector_array_free(v2);
            try std.testing.expectEqual(@as(usize, 1), cc.calls);
            var o2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(o2);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&o2, v2, 0));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
            try std.testing.expectEqualSlices(f32, &.{ 11.0, 12.0, 13.0, 14.0 }, m.mlx_array_data_float32(o2).?[0..4]);
        }

        // 2. shapeless=true reuses trace across different shapes; shapeless=false retraces.
        {
            var cc_sh: CapCtx = .{ .w = &sc10 };
            const e_sh = m.mlx_closure_new_func_payload(CapCtx.run, &cc_sh, null);
            defer _ = m.mlx_closure_free(e_sh);
            var comp_sh: m.mlx_closure = .{ .ctx = null };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp_sh, e_sh, true));
            defer _ = m.mlx_closure_free(comp_sh);
            const v1 = try Fns.applyVec(comp_sh, &.{x4});
            defer _ = m.mlx_vector_array_free(v1);
            cc_sh.w = &sc20;
            const v2 = try Fns.applyVec(comp_sh, &.{x6});
            defer _ = m.mlx_vector_array_free(v2);
            try std.testing.expectEqual(@as(usize, 1), cc_sh.calls);
            var o2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(o2);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&o2, v2, 0));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
            try std.testing.expectEqualSlices(f32, &.{ 11.0, 12.0, 13.0, 14.0, 15.0, 16.0 }, m.mlx_array_data_float32(o2).?[0..6]);

            var cc_st: CapCtx = .{ .w = &sc10 };
            const e_st = m.mlx_closure_new_func_payload(CapCtx.run, &cc_st, null);
            defer _ = m.mlx_closure_free(e_st);
            var comp_st: m.mlx_closure = .{ .ctx = null };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp_st, e_st, false));
            defer _ = m.mlx_closure_free(comp_st);
            const st_v1 = try Fns.applyVec(comp_st, &.{x4});
            defer _ = m.mlx_vector_array_free(st_v1);
            cc_st.w = &sc20;
            const st_v2 = try Fns.applyVec(comp_st, &.{x6});
            defer _ = m.mlx_vector_array_free(st_v2);
            try std.testing.expectEqual(@as(usize, 2), cc_st.calls);
        }

        // 3. Unkeyed random draw frozen across calls (exact bytes identical, calls == 1).
        {
            var rc: RandCtx = .{ .lo = lo0, .hi = hi1 };
            const eager = m.mlx_closure_new_func_payload(RandCtx.run, &rc, null);
            defer _ = m.mlx_closure_free(eager);
            var comp: m.mlx_closure = .{ .ctx = null };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, false));
            defer _ = m.mlx_closure_free(comp);
            const v1 = try Fns.applyVec(comp, &.{x4});
            defer _ = m.mlx_vector_array_free(v1);
            const v2 = try Fns.applyVec(comp, &.{x4});
            defer _ = m.mlx_vector_array_free(v2);
            try std.testing.expectEqual(@as(usize, 1), rc.calls);
            var a1 = m.mlx_array_new();
            var a2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(a1);
            defer _ = m.mlx_array_free(a2);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&a1, v1, 0));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&a2, v2, 0));
            try Fns.expectExactBytes(a1, a2, s);
        }

        // 4. mlx_disable_compile / mlx_enable_compile global switch.
        {
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_disable_compile());
            defer _ = m.mlx_enable_compile();

            var cc: CapCtx = .{ .w = &w10 };
            const eager = m.mlx_closure_new_func_payload(CapCtx.run, &cc, null);
            defer _ = m.mlx_closure_free(eager);
            var comp: m.mlx_closure = .{ .ctx = null };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, false));
            defer _ = m.mlx_closure_free(comp);
            const v1 = try Fns.applyVec(comp, &.{x4});
            defer _ = m.mlx_vector_array_free(v1);
            cc.w = &w20;
            const v2 = try Fns.applyVec(comp, &.{x4});
            defer _ = m.mlx_vector_array_free(v2);
            try std.testing.expectEqual(@as(usize, 2), cc.calls);
            var o2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(o2);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&o2, v2, 0));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
            try std.testing.expectEqualSlices(f32, &.{ 21.0, 22.0, 23.0, 24.0 }, m.mlx_array_data_float32(o2).?[0..4]);

            try std.testing.expectEqual(@as(c_int, 0), m.mlx_enable_compile());
            var cc2: CapCtx = .{ .w = &w10 };
            const eager2 = m.mlx_closure_new_func_payload(CapCtx.run, &cc2, null);
            defer _ = m.mlx_closure_free(eager2);
            var comp2: m.mlx_closure = .{ .ctx = null };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp2, eager2, false));
            defer _ = m.mlx_closure_free(comp2);
            const e1 = try Fns.applyVec(comp2, &.{x4});
            defer _ = m.mlx_vector_array_free(e1);
            cc2.w = &w20;
            const e2 = try Fns.applyVec(comp2, &.{x4});
            defer _ = m.mlx_vector_array_free(e2);
            try std.testing.expectEqual(@as(usize, 1), cc2.calls);
        }

        // 5. Review #1448 regression checks:
        //    (a) single-op relu / softplus never fuse and preserve exact eager bits (including f32 softplus & signed-zero maximum(0, -0.0));
        //    (b) swapped maximum(0, x) in relu6 never fuses and preserves signed-zero bits;
        //    (c) cached fused gdn_g_beta falls back cleanly on a transposed `a` of the same shape,
        //        and refuses to fuse when `a_log.ndim > a.ndim` so broadcast output shape is exact.
        {
            const ReviewFns = struct {
                fn swappedRelu(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
                    const c0: *const m.mlx_array = @ptrCast(@alignCast(payload.?));
                    const st = m.mlx_default_gpu_stream_new();
                    var x = m.mlx_array_new();
                    var o = m.mlx_array_new();
                    defer _ = m.mlx_array_free(x);
                    defer _ = m.mlx_array_free(o);
                    if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
                    if (m.mlx_maximum(&o, c0.*, x, st) != 0) return -1;
                    if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
                    out.* = m.mlx_vector_array_new_value(o);
                    return 0;
                }
                fn swappedRelu6(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
                    const cs: *const [2]m.mlx_array = @ptrCast(@alignCast(payload.?));
                    const st = m.mlx_default_gpu_stream_new();
                    var x = m.mlx_array_new();
                    var r = m.mlx_array_new();
                    var o = m.mlx_array_new();
                    defer _ = m.mlx_array_free(x);
                    defer _ = m.mlx_array_free(r);
                    defer _ = m.mlx_array_free(o);
                    if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
                    if (m.mlx_maximum(&r, cs[0], x, st) != 0) return -1;
                    if (m.mlx_minimum(&o, r, cs[1], st) != 0) return -1;
                    if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
                    out.* = m.mlx_vector_array_new_value(o);
                    return 0;
                }
                fn singleSoftplus(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
                    const c0: *const m.mlx_array = @ptrCast(@alignCast(payload.?));
                    const st = m.mlx_default_gpu_stream_new();
                    var x = m.mlx_array_new();
                    var o = m.mlx_array_new();
                    defer _ = m.mlx_array_free(x);
                    defer _ = m.mlx_array_free(o);
                    if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
                    if (m.mlx_logaddexp(&o, x, c0.*, st) != 0) return -1;
                    if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
                    out.* = m.mlx_vector_array_new_value(o);
                    return 0;
                }
            };

            const bf_zero_lit = [_]u16{0x0000};
            const bf_six_lit = [_]u16{cf.f32ToBf16Rne(6.0)};
            const bf_c0 = (try case.mlxScalar("bf_c0", .bfloat16, .{ .literal_u16 = &bf_zero_lit })).mlx_arr.?;
            const bf_c6 = (try case.mlxScalar("bf_c6", .bfloat16, .{ .literal_u16 = &bf_six_lit })).mlx_arr.?;
            const bf_neg0_vals = [_]u16{ 0x8000, 0x3F80, 0xBF80, 0x8000 };
            const bf_neg0 = (try case.mlxInput("bf_neg0", .bfloat16, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &bf_neg0_vals } })).mlx_arr.?;

            // (a) swapped maximum(0, -0.0) keeps -0.0 (0x8000)
            {
                const eager = m.mlx_closure_new_func_payload(ReviewFns.swappedRelu, @constCast(&bf_c0), null);
                defer _ = m.mlx_closure_free(eager);
                var comp: m.mlx_closure = .{ .ctx = null };
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, true));
                defer _ = m.mlx_closure_free(comp);
                const ref_v = try Fns.applyVec(eager, &.{bf_neg0});
                defer _ = m.mlx_vector_array_free(ref_v);
                const got_v = try Fns.applyVec(comp, &.{bf_neg0});
                defer _ = m.mlx_vector_array_free(got_v);
                var r0 = m.mlx_array_new();
                var g0 = m.mlx_array_new();
                defer _ = m.mlx_array_free(r0);
                defer _ = m.mlx_array_free(g0);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&r0, ref_v, 0));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&g0, got_v, 0));
                try Fns.expectExactBytes(r0, g0, s);
            }

            // (b) swapped relu6 minimum(maximum(0, x), 6) does not fuse and keeps -0.0 (0x8000)
            {
                const cs = [2]m.mlx_array{ bf_c0, bf_c6 };
                const eager = m.mlx_closure_new_func_payload(ReviewFns.swappedRelu6, @constCast(&cs), null);
                defer _ = m.mlx_closure_free(eager);
                var comp: m.mlx_closure = .{ .ctx = null };
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, true));
                defer _ = m.mlx_closure_free(comp);
                const st0 = cf.statsSnapshot();
                const ref_v = try Fns.applyVec(eager, &.{bf_neg0});
                defer _ = m.mlx_vector_array_free(ref_v);
                const got_v = try Fns.applyVec(comp, &.{bf_neg0});
                defer _ = m.mlx_vector_array_free(got_v);
                const st1 = cf.statsSnapshot();
                try std.testing.expectEqual(st0.fused_by_kind[@backingInt(cf.ChainKind.relu6)], st1.fused_by_kind[@backingInt(cf.ChainKind.relu6)]);
                var r0 = m.mlx_array_new();
                var g0 = m.mlx_array_new();
                defer _ = m.mlx_array_free(r0);
                defer _ = m.mlx_array_free(g0);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&r0, ref_v, 0));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&g0, got_v, 0));
                try Fns.expectExactBytes(r0, g0, s);
            }

            // (c) f32 softplus fuses on ndim >= 1 (Broadcast(0) + LogAddExp, matching stock
            //     mx.compile .mlx_safe) and stays unfused on 0-D scalar (no Broadcast, exact eager bits);
            //     relu fuses maximum(x, 0) on ndim >= 1 (preserving -0.0 -> +0.0 and NaN) and stays unfused on 0-D scalar.
            {
                const ReluRhs = struct {
                    fn run(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
                        const c0: *const m.mlx_array = @ptrCast(@alignCast(payload.?));
                        const st = m.mlx_default_gpu_stream_new();
                        var x = m.mlx_array_new();
                        var o = m.mlx_array_new();
                        defer _ = m.mlx_array_free(x);
                        defer _ = m.mlx_array_free(o);
                        if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
                        if (m.mlx_maximum(&o, x, c0.*, st) != 0) return -1;
                        if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
                        out.* = m.mlx_vector_array_new_value(o);
                        return 0;
                    }
                };
                const f32_c0 = (try case.mlxScalar("f32_c0", .float32, .{ .literal_f32 = &.{0.0} })).mlx_arr.?;
                const f32_x = (try case.mlxInput("f32_sp_x", .float32, &.{4096}, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
                const f32_sc = (try case.mlxScalar("f32_sp_sc", .float32, .{ .literal_f32 = &.{-10.65} })).mlx_arr.?;
                const eager = m.mlx_closure_new_func_payload(ReviewFns.singleSoftplus, @constCast(&f32_c0), null);
                defer _ = m.mlx_closure_free(eager);
                var comp: m.mlx_closure = .{ .ctx = null };
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, true));
                defer _ = m.mlx_closure_free(comp);

                // ndim >= 1 fuses softplus
                const st0 = cf.statsSnapshot();
                const ref_v = try Fns.applyVec(eager, &.{f32_x});
                defer _ = m.mlx_vector_array_free(ref_v);
                const got_v = try Fns.applyVec(comp, &.{f32_x});
                defer _ = m.mlx_vector_array_free(got_v);
                const st1 = cf.statsSnapshot();
                try std.testing.expectEqual(st0.fused_by_kind[@backingInt(cf.ChainKind.softplus)] + 1, st1.fused_by_kind[@backingInt(cf.ChainKind.softplus)]);
                var r0 = m.mlx_array_new();
                var g0 = m.mlx_array_new();
                defer _ = m.mlx_array_free(r0);
                defer _ = m.mlx_array_free(g0);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&r0, ref_v, 0));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&g0, got_v, 0));
                try Fns.expectFastFpCloseF32(r0, g0, s);

                // ndim == 0 does NOT fuse softplus and matches eager bit-for-bit
                const st2 = cf.statsSnapshot();
                const ref_sc = try Fns.applyVec(eager, &.{f32_sc});
                defer _ = m.mlx_vector_array_free(ref_sc);
                const got_sc = try Fns.applyVec(comp, &.{f32_sc});
                defer _ = m.mlx_vector_array_free(got_sc);
                const st3 = cf.statsSnapshot();
                try std.testing.expectEqual(st2.fused_by_kind[@backingInt(cf.ChainKind.softplus)], st3.fused_by_kind[@backingInt(cf.ChainKind.softplus)]);
                var r_sc = m.mlx_array_new();
                var g_sc = m.mlx_array_new();
                defer _ = m.mlx_array_free(r_sc);
                defer _ = m.mlx_array_free(g_sc);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&r_sc, ref_sc, 0));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&g_sc, got_sc, 0));
                try Fns.expectExactBytes(r_sc, g_sc, s);

                // relu(x) = maximum(x, 0): fuses on ndim >= 1, stays unfused on ndim == 0, preserves -0.0 and NaN
                const bf_edge_vals = [_]u16{ 0x8000, 0x0000, 0x7FC0, 0x3F80 };
                const bf_edge = (try case.mlxInput("bf_relu_edge", .bfloat16, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &bf_edge_vals } })).mlx_arr.?;
                const bf_sc_lit = [_]u16{0x8000};
                const bf_sc = (try case.mlxScalar("bf_relu_sc", .bfloat16, .{ .literal_u16 = &bf_sc_lit })).mlx_arr.?;
                const eager_r = m.mlx_closure_new_func_payload(ReluRhs.run, @constCast(&bf_c0), null);
                defer _ = m.mlx_closure_free(eager_r);
                var comp_r: m.mlx_closure = .{ .ctx = null };
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp_r, eager_r, true));
                defer _ = m.mlx_closure_free(comp_r);

                const sr0 = cf.statsSnapshot();
                const rr_v = try Fns.applyVec(eager_r, &.{bf_edge});
                defer _ = m.mlx_vector_array_free(rr_v);
                const gr_v = try Fns.applyVec(comp_r, &.{bf_edge});
                defer _ = m.mlx_vector_array_free(gr_v);
                const sr1 = cf.statsSnapshot();
                try std.testing.expectEqual(sr0.fused_by_kind[@backingInt(cf.ChainKind.relu)] + 1, sr1.fused_by_kind[@backingInt(cf.ChainKind.relu)]);
                var rr0 = m.mlx_array_new();
                var gr0 = m.mlx_array_new();
                defer _ = m.mlx_array_free(rr0);
                defer _ = m.mlx_array_free(gr0);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&rr0, rr_v, 0));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&gr0, gr_v, 0));
                try Fns.expectExactBytes(rr0, gr0, s);

                const sr2 = cf.statsSnapshot();
                const gr_sc = try Fns.applyVec(comp_r, &.{bf_sc});
                defer _ = m.mlx_vector_array_free(gr_sc);
                const sr3 = cf.statsSnapshot();
                try std.testing.expectEqual(sr2.fused_by_kind[@backingInt(cf.ChainKind.relu)], sr3.fused_by_kind[@backingInt(cf.ChainKind.relu)]);
            }

            // (d) cached fused gdn_g_beta falls back cleanly on transposed `a` of same shape,
            //     and higher-ndim `a_log` (1,1,4) with `a` (4,4) produces broadcast shape (1,4,4).
            {
                var p_bf: ExtraPayload = .{
                    .c_0 = bf_c0,
                    .c_1 = bf_c0,
                    .c_m1 = bf_c0,
                    .c_3 = bf_c0,
                    .c_4 = bf_c0,
                    .c_6 = bf_c6,
                };
                const ga = (try case.mlxInput("gdn_a", .bfloat16, &.{ 4, 4 }, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
                const gb = (try case.mlxInput("gdn_b", .bfloat16, &.{ 4, 4 }, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
                const gal = (try case.mlxInput("gdn_al", .bfloat16, &.{4}, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
                const gdb = (try case.mlxInput("gdn_db", .bfloat16, &.{4}, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
                var gal3 = m.mlx_array_new();
                defer _ = m.mlx_array_free(gal3);
                const sh_al3 = [_]c_int{ 1, 1, 4 };
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&gal3, gal, &sh_al3, 3, s));
                var ga_t = m.mlx_array_new();
                defer _ = m.mlx_array_free(ga_t);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&ga_t, ga, s));

                const eager = m.mlx_closure_new_func_payload(Fns.clsGdnGBeta, &p_bf, null);
                defer _ = m.mlx_closure_free(eager);
                var comp: m.mlx_closure = .{ .ctx = null };
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, false));
                defer _ = m.mlx_closure_free(comp);

                // Call 1 contiguous -> fuses & caches.
                const st0 = cf.statsSnapshot();
                const o1 = try Fns.applyVec(comp, &.{ gal, ga, gb, gdb });
                defer _ = m.mlx_vector_array_free(o1);
                const st1 = cf.statsSnapshot();
                try std.testing.expectEqual(st0.fused_by_kind[@backingInt(cf.ChainKind.gdn_g_beta)] + 1, st1.fused_by_kind[@backingInt(cf.ChainKind.gdn_g_beta)]);

                // Call 2 transposed `a` of same shape (4, 4) -> falls back cleanly (rc 0) & matches eager.
                const o2 = try Fns.applyVec(comp, &.{ gal, ga_t, gb, gdb });
                defer _ = m.mlx_vector_array_free(o2);
                const e2_ref = try Fns.applyVec(eager, &.{ gal, ga_t, gb, gdb });
                defer _ = m.mlx_vector_array_free(e2_ref);
                for (0..2) |oi| {
                    var r0 = m.mlx_array_new();
                    var g0 = m.mlx_array_new();
                    defer _ = m.mlx_array_free(r0);
                    defer _ = m.mlx_array_free(g0);
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&r0, e2_ref, oi));
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&g0, o2, oi));
                    try Fns.expectExactBytes(r0, g0, s);
                }

                // Higher-ndim a_log (1, 1, 4) with a (4, 4) -> does not fuse; g has broadcast shape (1, 4, 4).
                const st2 = cf.statsSnapshot();
                const o3 = try Fns.applyVec(comp, &.{ gal3, ga, gb, gdb });
                defer _ = m.mlx_vector_array_free(o3);
                const o3b = try Fns.applyVec(comp, &.{ gal3, ga, gb, gdb });
                defer _ = m.mlx_vector_array_free(o3b);
                const st3 = cf.statsSnapshot();
                try std.testing.expectEqual(st2.fused_by_kind[@backingInt(cf.ChainKind.gdn_g_beta)], st3.fused_by_kind[@backingInt(cf.ChainKind.gdn_g_beta)]);
                var g3 = m.mlx_array_new();
                defer _ = m.mlx_array_free(g3);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&g3, o3b, 0));
                try std.testing.expectEqual(@as(usize, 3), m.mlx_array_ndim(g3));
                try std.testing.expectEqualSlices(c_int, &.{ 1, 4, 4 }, m.mlx_array_shape(g3)[0..3]);
            }
        }

        try case.finish();
    }
}

test "gpu: #1231 mlx_take_along_axis and GPU op failures record op, error, shapes, and dtypes" {
    const m = qs.mlx;
    const ErrCap = struct {
        calls: usize = 0,
        len: usize = 0,
        buf: [1024]u8 = @splat(0),

        fn onErr(msg_z: ?[*:0]const u8, data: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(data.?));
            self.calls += 1;
            const s = if (msg_z) |p| std.mem.span(p) else "";
            const n = @min(s.len, self.buf.len);
            @memcpy(self.buf[0..n], s[0..n]);
            self.len = n;
        }

        fn reset(self: *@This()) void {
            self.calls = 0;
            self.len = 0;
            var drain: [1024]u8 = undefined;
            _ = m.takeError(&drain);
        }

        fn msg(self: *const @This()) []const u8 {
            return self.buf[0..self.len];
        }
    };

    var cap: ErrCap = .{};
    m.mlx_set_error_handler(&ErrCap.onErr, &cap, null);
    defer m.mlx_set_error_handler(null, null, null);
    defer cap.reset();

    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x1231_0001 });
    defer case.deinit();

    const x_bf = (try case.mlxInput("x_bf", .bfloat16, &.{ 2, 4 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
    const y_bf = (try case.mlxInput("y_bf", .bfloat16, &.{ 3, 5 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
    const idx_ok = (try case.mlxInput("idx_ok", .int32, &.{ 2, 2 }, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = &.{ 0, 1, 2, 3 } } })).mlx_arr.?;

    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);

    // 1. mlx_take_along_axis: out-of-bounds axis names op, axis error, and both shapes/dtypes.
    cap.reset();
    try std.testing.expectEqual(@as(c_int, -1), m.mlx_take_along_axis(&out, x_bf, idx_ok, 5, s));
    try std.testing.expectEqual(@as(usize, 1), cap.calls);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "mlx_take_along_axis") != null);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "axis") != null);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "bfloat16[2,4]") != null);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "int32[2,2]") != null);

    // 2. mlx_take_along_axis: unbroadcastable indices preserves inner broadcast cause under single callback.
    cap.reset();
    try std.testing.expectEqual(@as(c_int, -1), m.mlx_take_along_axis(&out, y_bf, idx_ok, 1, s));
    try std.testing.expectEqual(@as(usize, 1), cap.calls);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "mlx_take_along_axis") != null);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "broadcast") != null);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "bfloat16[3,5]") != null);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "int32[2,2]") != null);

    // 3. mlx_take_along_axis: bufferless input tensor surfaces the exact error, op, and shapes/dtypes.
    const raw_nobuf = (try m.asTensor(x_bf)).clearBacking();
    const nobuf_arr = try m.fromArenaTensor(raw_nobuf);
    defer _ = m.mlx_array_free(nobuf_arr);
    cap.reset();
    try std.testing.expectEqual(@as(c_int, -1), m.mlx_take_along_axis(&out, nobuf_arr, idx_ok, 1, s));
    try std.testing.expectEqual(@as(usize, 1), cap.calls);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "mlx_take_along_axis") != null);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "NoBackingBuffer") != null);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "bfloat16[2,4]") != null);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "int32[2,2]") != null);

    // 4. mlx_matmul: shape mismatch records op and both operand shapes/dtypes.
    cap.reset();
    try std.testing.expectEqual(@as(c_int, -1), m.mlx_matmul(&out, x_bf, y_bf, s));
    try std.testing.expectEqual(@as(usize, 1), cap.calls);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "mlx_matmul") != null);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "bfloat16[2,4]") != null);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "bfloat16[3,5]") != null);

    // 5. mlx_add: shape mismatch records op and both operand shapes/dtypes.
    cap.reset();
    try std.testing.expectEqual(@as(c_int, -1), m.mlx_add(&out, x_bf, y_bf, s));
    try std.testing.expectEqual(@as(usize, 1), cap.calls);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "mlx_add") != null);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "bfloat16[2,4]") != null);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "bfloat16[3,5]") != null);

    // 6. mlx_reshape: incompatible element count records op and operand shape/dtype.
    cap.reset();
    try std.testing.expectEqual(@as(c_int, -1), m.mlx_reshape(&out, x_bf, &[_]c_int{ 3, 3 }, 2, s));
    try std.testing.expectEqual(@as(usize, 1), cap.calls);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "mlx_reshape") != null);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "bfloat16[2,4]") != null);

    // 7. Failed command buffer read via mlx_array_tostring, mlx_array_item_float32 (scalarBits),
    //    and mlx_array_item_int32 must fire the error handler ONCE (calls == 1) and latch a message
    //    naming the failing function alongside the Metal CommandBufferExecutionFailed cause.
    {
        const fa = (try case.mlxInput("fa", .float32, &.{4}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &.{ 1.0, 2.0, 3.0, 4.0 } },
        })).mlx_arr.?;
        const fb = (try case.mlxInput("fb", .float32, &.{4}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &.{ 5.0, 6.0, 7.0, 8.0 } },
        })).mlx_arr.?;
        const s1_a = (try case.mlxInput("s1_a", .float32, &.{2}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &.{ 1.0, 2.0 } },
        })).mlx_arr.?;
        const s1_b = (try case.mlxInput("s1_b", .float32, &.{2}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &.{ 3.0, 4.0 } },
        })).mlx_arr.?;
        const i1_a = (try case.mlxInput("i1_a", .int32, &.{2}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i32 = &.{ 1, 2 } },
        })).mlx_arr.?;
        const i1_b = (try case.mlxInput("i1_b", .int32, &.{2}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i32 = &.{ 3, 4 } },
        })).mlx_arr.?;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));

        var never_ev = try m.createSharedEventForTest();
        defer never_ev.deinit();
        m.armNextEagerWaitEventForTest(never_ev, 1);
        defer m.armNextEagerWaitEventForTest(null, 0);

        var fail_vec = m.mlx_array_new();
        defer _ = m.mlx_array_free(fail_vec);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&fail_vec, fa, fb, s));

        var fail_f_sum = m.mlx_array_new();
        defer _ = m.mlx_array_free(fail_f_sum);
        var fail_f_add = m.mlx_array_new();
        defer _ = m.mlx_array_free(fail_f_add);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&fail_f_add, s1_a, s1_b, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sum_axis(&fail_f_sum, fail_f_add, 0, false, s));

        var fail_i_sum = m.mlx_array_new();
        defer _ = m.mlx_array_free(fail_i_sum);
        var fail_i_add = m.mlx_array_new();
        defer _ = m.mlx_array_free(fail_i_add);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&fail_i_add, i1_a, i1_b, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sum_axis(&fail_i_sum, fail_i_add, 0, false, s));

        // 7a: mlx_array_tostring
        var str_res = m.mlx_string_new();
        defer _ = m.mlx_string_free(str_res);
        cap.reset();
        try std.testing.expectEqual(@as(c_int, -1), m.mlx_array_tostring(&str_res, fail_vec));
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        var lbuf: [1024]u8 = undefined;
        const l1 = m.takeError(&lbuf) orelse return error.TestExpectedEqual;
        try std.testing.expect(std.mem.indexOf(u8, l1, "mlx_array_tostring") != null);
        try std.testing.expect(std.mem.indexOf(u8, l1, "CommandBufferExecutionFailed") != null);
        try std.testing.expect(std.mem.indexOf(u8, l1, "float32[4]") != null);

        // 7b: mlx_array_item_float32 (via scalarBits + ensureHostReadable)
        var f_item: f32 = 0;
        cap.reset();
        try std.testing.expectEqual(@as(c_int, -1), m.mlx_array_item_float32(&f_item, fail_f_sum));
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        const l2 = m.takeError(&lbuf) orelse return error.TestExpectedEqual;
        try std.testing.expect(std.mem.indexOf(u8, l2, "mlx_array_item_float32") != null);
        try std.testing.expect(std.mem.indexOf(u8, l2, "CommandBufferExecutionFailed") != null);

        // 7c: mlx_array_item_int32 (direct ensureHostReadable)
        var i_item: i32 = 0;
        cap.reset();
        try std.testing.expectEqual(@as(c_int, -1), m.mlx_array_item_int32(&i_item, fail_i_sum));
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        const l3 = m.takeError(&lbuf) orelse return error.TestExpectedEqual;
        try std.testing.expect(std.mem.indexOf(u8, l3, "mlx_array_item_int32") != null);
        try std.testing.expect(std.mem.indexOf(u8, l3, "CommandBufferExecutionFailed") != null);

        // Runtime stays usable after the failed command buffer.
        var ok_vec = m.mlx_array_new();
        defer _ = m.mlx_array_free(ok_vec);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&ok_vec, fa, fb, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ok_vec));

        // Drain the intentionally-failed epoch from ActiveStream.synced_through so subsequent
        // tests calling `mlx_synchronize(m.gpuStream())` start clean.
        try std.testing.expectEqual(@as(c_int, -1), m.mlx_synchronize(s));
        _ = m.takeError(&lbuf);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
    }

    try case.finish();
}

test "gpu: #1231 Row 1 & Row 2 refuse-then-recover across calls and within same call" {
    const m = qs.mlx;
    const ErrCap = struct {
        calls: usize = 0,
        len: usize = 0,
        buf: [1024]u8 = @splat(0),
        fn onErr(msg_z: ?[*:0]const u8, data: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(data.?));
            self.calls += 1;
            const txt = if (msg_z) |ptr| std.mem.span(ptr) else "";
            const n = @min(txt.len, self.buf.len);
            @memcpy(self.buf[0..n], txt[0..n]);
            self.len = n;
        }
        fn reset(self: *@This()) void {
            self.calls = 0;
            self.len = 0;
            var drain: [1024]u8 = undefined;
            _ = m.takeError(&drain);
        }
        fn msg(self: *const @This()) []const u8 {
            return self.buf[0..self.len];
        }
    };
    var cap: ErrCap = .{};
    m.mlx_set_error_handler(&ErrCap.onErr, &cap, null);
    defer m.mlx_set_error_handler(null, null, null);
    defer cap.reset();

    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x1231_0002 });
    defer case.deinit();

    // Row 1 (reviewer's probe): qsSliceUpdateDonate + mlx_slice_update with res==src & strides {-1, 1}
    // fail inplace and recover via copy -> rc==0, calls==0; subsequent mlx_quantize(group_size=7)
    // must report ONLY group_size and ZERO slice_update text.
    const x1_in = (try case.mlxInput("x1", .float32, &.{ 4, 2 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } } })).mlx_arr.?;
    const upd1 = (try case.mlxInput("u1", .float32, &.{ 2, 2 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &.{ 10, 20, 30, 40 } } })).mlx_arr.?;
    var x1 = m.mlx_array_new();
    defer _ = m.mlx_array_free(x1);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&x1, x1_in, s));
    var res1 = m.mlx_array_new();
    defer _ = m.mlx_array_free(res1);
    cap.reset();
    try std.testing.expectEqual(@as(c_int, 0), m.qsSliceUpdateDonate(&res1, x1, upd1, &[_]c_int{ 2, 0 }, 2, &[_]c_int{ 0, 2 }, 2, &[_]c_int{ -1, 1 }, 2, s));
    try std.testing.expectEqual(@as(usize, 0), cap.calls);
    try std.testing.expect(!m.errorPending());

    var x2 = m.mlx_array_new();
    defer _ = m.mlx_array_free(x2);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&x2, x1_in, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&x2, x2, upd1, &[_]c_int{ 2, 0 }, 2, &[_]c_int{ 0, 2 }, 2, &[_]c_int{ -1, 1 }, 2, s));
    try std.testing.expectEqual(@as(usize, 0), cap.calls);

    const w = (try case.mlxInput("w_q", .float32, &.{ 2, 64 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
    var qvec = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(qvec);
    cap.reset();
    try std.testing.expectEqual(@as(c_int, -1), m.mlx_quantize(&qvec, w, .{ .value = 7, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", m.mlx_array_new(), s));
    try std.testing.expectEqual(@as(usize, 1), cap.calls);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "group_size") != null);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "slice_update") == null);

    // Row 2: refuse-then-recover then fail in the SAME call (`mlx_slice_update` with res==src,
    // negative stride fails inplace -> clearRecoveredError(), then copy path fails on shape mismatch).
    var x3 = m.mlx_array_new();
    defer _ = m.mlx_array_free(x3);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&x3, x1_in, s));
    const bad_u = (try case.mlxInput("bad_u", .float32, &.{ 3, 3 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
    cap.reset();
    try std.testing.expectEqual(@as(c_int, -1), m.mlx_slice_update(&x3, x3, bad_u, &[_]c_int{ 2, 0 }, 2, &[_]c_int{ 0, 2 }, 2, &[_]c_int{ -1, 1 }, 2, s));
    try std.testing.expectEqual(@as(usize, 1), cap.calls);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "mlx_slice_update") != null);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "cannot broadcast") != null or std.mem.indexOf(u8, cap.msg(), "shape mismatch") != null);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "invalid slice step") == null);
    try case.finish();
}

test "gpu: MLX's own error text reaches the handler as MLX writes it" {
    const m = qs.mlx;
    const Cap = struct {
        calls: usize = 0,
        buf: [1024]u8 = undefined,
        len: usize = 0,
        fn onErr(msg: ?[*:0]const u8, data: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(data.?));
            const got = std.mem.span(msg.?);
            self.len = @min(got.len, self.buf.len);
            @memcpy(self.buf[0..self.len], got[0..self.len]);
            self.calls += 1;
        }
        fn text(self: *const @This()) []const u8 {
            return self.buf[0..self.len];
        }
    };
    var cap: Cap = .{};
    m.mlx_set_error_handler(&Cap.onErr, &cap, null);
    defer {
        m.mlx_set_error_handler(null, null, null);
        var drain: [1024]u8 = undefined;
        _ = m.takeError(&drain);
    }

    const s = m.gpuStream();
    const a = test_operands.mlxValues(&[_]f32{ 4, 1, 1, 5 }, &[_]c_int{ 2, 2 }, .float32);
    defer _ = m.mlx_array_free(a);
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    const refused = " This op is not yet supported on the GPU. Explicitly pass a CPU stream to run it.";

    // The text is recorded by a check, and the function then returns its own failure.
    try std.testing.expect(m.mlx_linalg_cholesky(&out, a, false, s) != 0);
    try std.testing.expectEqualStrings("[linalg::cholesky]" ++ refused, cap.text());
    // The same through an inner function with another name.
    try std.testing.expect(m.mlx_linalg_inv(&out, a, s) != 0);
    try std.testing.expectEqualStrings("[linalg::inv]" ++ refused, cap.text());
    // The nuclear norm fails inside the svd it calls.
    try std.testing.expect(m.mlx_linalg_norm_matrix(&out, a, "nuc", &[_]c_int{ 0, 1 }, 2, false, s) != 0);
    try std.testing.expect(std.mem.startsWith(u8, cap.text(), "[linalg::"));
    try std.testing.expect(std.mem.endsWith(u8, cap.text(), refused));
    try std.testing.expectEqual(@as(usize, 3), cap.calls);
}

test "gpu: a slice update writes one row of a broadcast, never the memory its rows share" {
    const m = qs.mlx;
    const s = m.gpuStream();
    const one = test_operands.mlxValues(&[_]f32{ 1, 2, 3, 4 }, &[_]c_int{ 1, 4 }, .float32);
    defer _ = m.mlx_array_free(one);
    const upd = test_operands.mlxValues(&[_]f32{ 10, 20, 30, 40 }, &[_]c_int{ 1, 4 }, .float32);
    defer _ = m.mlx_array_free(upd);
    var src = m.mlx_array_new();
    defer _ = m.mlx_array_free(src);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_broadcast_to(&src, one, &[_]c_int{ 3, 4 }, 2, s));
    const st = [_]c_int{ 1, 0 };
    const sp = [_]c_int{ 2, 4 };
    const sd = [_]c_int{ 1, 1 };

    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_add(&out, src, upd, &st, 2, &sp, 2, &sd, 2, s));
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4, 11, 22, 33, 44, 1, 2, 3, 4 }, m.mlx_array_data_float32(out).?[0..12]);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&out, src, upd, &st, 2, &sp, 2, &sd, 2, s));
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4, 10, 20, 30, 40, 1, 2, 3, 4 }, m.mlx_array_data_float32(out).?[0..12]);

    // A cast keeps the broadcast's strides. Its rows share memory, so the in-place write is refused.
    var cast = m.mlx_array_new();
    defer _ = m.mlx_array_free(cast);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&cast, src, .int32, s));
    try std.testing.expect(m.mlx_slice_update_inplace(cast, upd, &st, 2, &sp, 2, &sd, 2, s) != 0);
    var drain: [1024]u8 = undefined;
    try std.testing.expect(std.mem.indexOf(u8, m.takeError(&drain).?, "share memory") != null);
}

test "gpu: complex64 reversed slice, abs and norm, and no -0.0 in L" {
    const m = qs.mlx;
    const s = m.gpuStream();
    const cpu = m.mlx_default_cpu_stream_new();
    const c = test_operands.mlxValues(&[_]f32{ 3, -4, 0, 1, 6, 8, -2, 0 }, &[_]c_int{4}, .complex64);
    defer _ = m.mlx_array_free(c);
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&out, c, &[_]c_int{3}, 1, &[_]c_int{-5}, 1, &[_]c_int{-1}, 1, cpu));
    try std.testing.expectEqual(@as(i64, -1), m.arrayTensorForTest(out).?.strides[0]);
    var out_c = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_c);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&out_c, out, false, cpu));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_c));
    const rev: [*]align(1) const f32 = @ptrCast(m.mlx_array_data_uint8(out_c).?);
    try std.testing.expectEqualSlices(f32, &.{ -2, 0, 6, 8, 0, 1, 3, -4 }, @as([*]const f32, @alignCast(rev))[0..8]);

    try std.testing.expectEqual(@as(c_int, 0), m.mlx_linalg_norm_l2(&out, c, null, 0, false, s));
    try std.testing.expectEqual(m.mlx_dtype.float32, m.mlx_array_dtype(out));
    try std.testing.expectApproxEqRel(@as(f32, @sqrt(130.0)), m.mlx_array_data_float32(out).?[0], 1e-6);

    var ab = m.mlx_array_new();
    defer _ = m.mlx_array_free(ab);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_abs(&ab, c, s));
    try std.testing.expectEqualSlices(f32, &.{ 5, 1, 10, 2 }, m.mlx_array_data_float32(ab).?[0..4]);

    const a = test_operands.mlxValues(&[_]f32{ 0, 1, -2, 1 }, &[_]c_int{ 2, 2 }, .float32);
    defer _ = m.mlx_array_free(a);
    var plu = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(plu);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_linalg_lu(&plu, a, cpu));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&out, plu, 1));
    try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(m.mlx_array_data_float32(out).?[2])));
}

test "gpu: abs of 70,000 complex64 elements runs MLX's kernel" {
    const m = qs.mlx;
    const s = m.gpuStream();
    const vals = try std.testing.allocator.alloc(f32, 2 * 70_000);
    defer std.testing.allocator.free(vals);
    for (vals, 0..) |*v, i| v.* = if (i % 2 == 0) 3 else -4;
    const dense = test_operands.mlxValues(vals, &.{70_000}, .complex64);
    defer _ = m.mlx_array_free(dense);
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_abs(&out, dense, s));
    for (m.mlx_array_data_float32(out).?[0..70_000]) |v| try std.testing.expectEqual(@as(f32, 5), v);
}

test "gpu: #1351 mlx_compile fuses SwigluOAI with captured alpha/limit, edge matrix, broadcasts, and mutants" {
    const m = qs.mlx;
    const cf = m.compile_fuse;
    const s = m.mlx_default_gpu_stream_new();
    const ctx = try m.getContext();

    const OaiPayload = struct {
        c_alpha: m.mlx_array,
        c_limit: m.mlx_array,
        c_neg_limit: m.mlx_array,
        c_1: m.mlx_array,
        calls: usize = 0,
        swap_gate_min: bool = false,
        asym_lo: ?m.mlx_array = null,
    };

    const Fns = struct {
        fn expectExactBytes(a: m.mlx_array, b: m.mlx_array, st: m.mlx_stream) !void {
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(st));
            try std.testing.expectEqual(m.mlx_array_nbytes(a), m.mlx_array_nbytes(b));
            const n = m.mlx_array_nbytes(a);
            const pa: [*]const u8 = @ptrCast(m.mlx_array_data_uint8(a).?);
            const pb: [*]const u8 = @ptrCast(m.mlx_array_data_uint8(b).?);
            try std.testing.expectEqualSlices(u8, pa[0..n], pb[0..n]);
        }

        fn applyVec(cls: m.mlx_closure, args: []const m.mlx_array) !m.mlx_vector_array {
            const ins = m.mlx_vector_array_new_data(args.ptr, args.len);
            defer _ = m.mlx_vector_array_free(ins);
            var outs = m.mlx_vector_array_new();
            errdefer _ = m.mlx_vector_array_free(outs);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&outs, cls, ins));
            return outs;
        }

        fn clsSwigluOai(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const p: *OaiPayload = @ptrCast(@alignCast(payload.?));
            p.calls += 1;
            const st = m.mlx_default_gpu_stream_new();
            var gate = m.mlx_array_new();
            var x = m.mlx_array_new();
            var g = m.mlx_array_new();
            var x_cl = m.mlx_array_new();
            var x_p1 = m.mlx_array_new();
            var ag = m.mlx_array_new();
            var sg = m.mlx_array_new();
            var glu = m.mlx_array_new();
            var res = m.mlx_array_new();
            defer _ = m.mlx_array_free(gate);
            defer _ = m.mlx_array_free(x);
            defer _ = m.mlx_array_free(g);
            defer _ = m.mlx_array_free(x_cl);
            defer _ = m.mlx_array_free(x_p1);
            defer _ = m.mlx_array_free(ag);
            defer _ = m.mlx_array_free(sg);
            defer _ = m.mlx_array_free(glu);
            defer _ = m.mlx_array_free(res);

            if (m.mlx_vector_array_get(&gate, inp, 0) != 0) return -1;
            if (m.mlx_vector_array_get(&x, inp, 1) != 0) return -1;
            if (p.swap_gate_min) {
                if (m.mlx_minimum(&g, p.c_limit, gate, st) != 0) return -1;
            } else {
                if (m.mlx_minimum(&g, gate, p.c_limit, st) != 0) return -1;
            }
            const lo = p.asym_lo orelse p.c_neg_limit;
            if (m.mlx_clip(&x_cl, x, lo, p.c_limit, st) != 0) return -1;
            if (m.mlx_add(&x_p1, x_cl, p.c_1, st) != 0) return -1;
            if (m.mlx_multiply(&ag, p.c_alpha, g, st) != 0) return -1;
            if (m.mlx_sigmoid(&sg, ag, st) != 0) return -1;
            if (m.mlx_multiply(&glu, g, sg, st) != 0) return -1;
            if (m.mlx_multiply(&res, x_p1, glu, st) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(res);
            return 0;
        }

        fn makeScalar(case: *test_operands.Case, name: []const u8, dt: qs.DType, v: f32) !m.mlx_array {
            return switch (dt) {
                .float32 => (try case.mlxScalar(name, .float32, .{ .literal_f32 = &.{v} })).mlx_arr.?,
                .float16 => blk: {
                    const bits: u16 = @bitCast(@as(f16, @floatCast(v)));
                    break :blk (try case.mlxScalar(name, .float16, .{ .literal_u16 = &.{bits} })).mlx_arr.?;
                },
                .bfloat16 => blk: {
                    const bits: u16 = cf.f32ToBf16Rne(v);
                    break :blk (try case.mlxScalar(name, .bfloat16, .{ .literal_u16 = &.{bits} })).mlx_arr.?;
                },
                else => unreachable,
            };
        }

        fn makeEdgeArray(case: *test_operands.Case, name: []const u8, dt: qs.DType, vals: []const f32) !m.mlx_array {
            const dims = [_]i32{@intCast(vals.len)};
            return switch (dt) {
                .float32 => (try case.mlxInput(name, .float32, &dims, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = vals } })).mlx_arr.?,
                .float16 => blk: {
                    var buf: [256]u16 = undefined;
                    for (vals, 0..) |v, i| {
                        const u: u32 = @bitCast(v);
                        if ((u & 0x7FFF_FFFF) > 0x7F80_0000) {
                            buf[i] = @truncate(((u >> 16) & 0x8000) | 0x7E00 | ((u >> 13) & 0x03FF));
                        } else {
                            buf[i] = @bitCast(@as(f16, @floatCast(v)));
                        }
                    }
                    break :blk (try case.mlxInput(name, .float16, &dims, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = buf[0..vals.len] } })).mlx_arr.?;
                },
                .bfloat16 => blk: {
                    var buf: [256]u16 = undefined;
                    for (vals, 0..) |v, i| {
                        buf[i] = cf.f32ToBf16Rne(v);
                    }
                    break :blk (try case.mlxInput(name, .bfloat16, &dims, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = buf[0..vals.len] } })).mlx_arr.?;
                },
                else => unreachable,
            };
        }
    };

    const dtypes = [_]qs.DType{ .bfloat16, .float16, .float32 };
    const configs = [_][2]f32{ .{ 1.702, 7.0 }, .{ 1.5, 5.0 } };

    for (dtypes) |dt| {
        var case = try test_operands.Case.init(ctx, std.testing.allocator, .{
            .seed = 0x1351_3000 + @as(u64, @backingInt(dt)),
        });
        defer case.deinit();

        const c_1 = try Fns.makeScalar(&case, "c1", dt, 1.0);

        for (configs, 0..) |cfg, ci| {
            const alpha = cfg[0];
            const limit = cfg[1];
            var p: OaiPayload = .{
                .c_alpha = try Fns.makeScalar(&case, if (ci == 0) "a0" else "a1", dt, alpha),
                .c_limit = try Fns.makeScalar(&case, if (ci == 0) "l0" else "l1", dt, limit),
                .c_neg_limit = try Fns.makeScalar(&case, if (ci == 0) "nl0" else "nl1", dt, -limit),
                .c_1 = c_1,
            };

            const eager = m.mlx_closure_new_func_payload(Fns.clsSwigluOai, &p, null);
            defer _ = m.mlx_closure_free(eager);
            var comp: m.mlx_closure = .{ .ctx = null };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, true));
            defer _ = m.mlx_closure_free(comp);

            // 1. Edge matrix: NaN, -NaN, payload NaN, -0.0, +0.0, +/-1, +/-limit, +/-(limit+-0.5), +/-inf (15x15 = 225)
            const qnan: f32 = @bitCast(@as(u32, 0x7FC0_0000));
            const nnan: f32 = @bitCast(@as(u32, 0xFFC0_0000));
            const pnan: f32 = @bitCast(@as(u32, 0x7FC5_A000));
            const neg0: f32 = @bitCast(@as(u32, 0x8000_0000));
            const pos_inf = std.math.inf(f32);
            const neg_inf = -std.math.inf(f32);
            const edge_vals = [_]f32{
                neg_inf,     -(limit + 0.5), -limit, -(limit - 0.5), -1.0,
                neg0,        0.0,            1.0,    limit - 0.5,    limit,
                limit + 0.5, pos_inf,        qnan,   nnan,           pnan,
            };
            var g_edges_f32: [225]f32 = undefined;
            var x_edges_f32: [225]f32 = undefined;
            for (edge_vals, 0..) |gv, i| {
                for (edge_vals, 0..) |xv, j| {
                    g_edges_f32[i * 15 + j] = gv;
                    x_edges_f32[i * 15 + j] = xv;
                }
            }
            const g_edge = try Fns.makeEdgeArray(&case, if (ci == 0) "ge0" else "ge1", dt, &g_edges_f32);
            const x_edge = try Fns.makeEdgeArray(&case, if (ci == 0) "xe0" else "xe1", dt, &x_edges_f32);

            const st0 = cf.statsSnapshot();
            const got_edge = try Fns.applyVec(comp, &.{ g_edge, x_edge });
            defer _ = m.mlx_vector_array_free(got_edge);
            const st1 = cf.statsSnapshot();
            try std.testing.expectEqual(@as(usize, 1), p.calls);
            try std.testing.expectEqual(st0.fused_by_kind[@backingInt(cf.ChainKind.swiglu_oai)] + 1, st1.fused_by_kind[@backingInt(cf.ChainKind.swiglu_oai)]);
            const ref_edge = try Fns.applyVec(eager, &.{ g_edge, x_edge });
            defer _ = m.mlx_vector_array_free(ref_edge);
            var r_e = m.mlx_array_new();
            var g_e = m.mlx_array_new();
            defer _ = m.mlx_array_free(r_e);
            defer _ = m.mlx_array_free(g_e);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&r_e, ref_edge, 0));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&g_e, got_edge, 0));
            try Fns.expectExactBytes(r_e, g_e, s);

            // 2. GPT-OSS decode (1x4x1x2880 -> vv), large (>=65536 -> vvn), broadcast (4x1 x 4x64 -> g2),
            //    and transposed non-contiguous (4x4 -> g2 after contiguous cache hit).
            if (ci == 0) {
                const g_dec_2d = (try case.mlxInput("g_dec", dt, &.{ 4, 2880 }, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
                const x_dec_2d = (try case.mlxInput("x_dec", dt, &.{ 4, 2880 }, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
                const g_big_3d = (try case.mlxInput("g_big", dt, &.{ 32, 4, 2880 }, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
                const x_big_3d = (try case.mlxInput("x_big", dt, &.{ 32, 4, 2880 }, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
                const g_bc_1d = (try case.mlxInput("g_bc", dt, &.{4}, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
                const x_bc = (try case.mlxInput("x_bc", dt, &.{ 4, 64 }, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
                const g_sq = (try case.mlxInput("g_sq", dt, &.{ 4, 4 }, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
                const x_sq = (try case.mlxInput("x_sq", dt, &.{ 4, 4 }, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
                var g_dec = m.mlx_array_new();
                var x_dec = m.mlx_array_new();
                var g_big = m.mlx_array_new();
                var x_big = m.mlx_array_new();
                var g_bc = m.mlx_array_new();
                var g_sq_t = m.mlx_array_new();
                defer _ = m.mlx_array_free(g_dec);
                defer _ = m.mlx_array_free(x_dec);
                defer _ = m.mlx_array_free(g_big);
                defer _ = m.mlx_array_free(x_big);
                defer _ = m.mlx_array_free(g_bc);
                defer _ = m.mlx_array_free(g_sq_t);
                const sh_dec = [_]c_int{ 1, 4, 1, 2880 };
                const sh_big = [_]c_int{ 32, 4, 1, 2880 };
                const sh_bc = [_]c_int{ 4, 1 };
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&g_dec, g_dec_2d, &sh_dec, 4, s));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&x_dec, x_dec_2d, &sh_dec, 4, s));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&g_big, g_big_3d, &sh_big, 4, s));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&x_big, x_big_3d, &sh_big, 4, s));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&g_bc, g_bc_1d, &sh_bc, 2, s));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&g_sq_t, g_sq, s));

                const pair_list = [_][2]m.mlx_array{
                    .{ g_dec, x_dec },
                    .{ g_big, x_big },
                    .{ g_bc, x_bc },
                    .{ g_sq, x_sq },
                    .{ g_sq_t, x_sq },
                };
                for (pair_list) |pr| {
                    const st_a = cf.statsSnapshot();
                    const gv = try Fns.applyVec(comp, &.{ pr[0], pr[1] });
                    defer _ = m.mlx_vector_array_free(gv);
                    const st_b = cf.statsSnapshot();
                    try std.testing.expectEqual(st_a.fused_by_kind[@backingInt(cf.ChainKind.swiglu_oai)] + 1, st_b.fused_by_kind[@backingInt(cf.ChainKind.swiglu_oai)]);
                    const rv = try Fns.applyVec(eager, &.{ pr[0], pr[1] });
                    defer _ = m.mlx_vector_array_free(rv);
                    var r0 = m.mlx_array_new();
                    var g0 = m.mlx_array_new();
                    defer _ = m.mlx_array_free(r0);
                    defer _ = m.mlx_array_free(g0);
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&r0, rv, 0));
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&g0, gv, 0));
                    try Fns.expectExactBytes(r0, g0, s);
                }

                // 3. Mutant closures must NOT fuse and must still match eager bit-for-bit:
                //    (a) reversed minimum(limit, gate); (b) asymmetric clip(-5, 7)
                var p_swap = p;
                p_swap.swap_gate_min = true;
                var p_asym = p;
                p_asym.asym_lo = try Fns.makeScalar(&case, "lo_m5", dt, -5.0);
                for ([_]*OaiPayload{ &p_swap, &p_asym }) |mp| {
                    const m_eager = m.mlx_closure_new_func_payload(Fns.clsSwigluOai, mp, null);
                    defer _ = m.mlx_closure_free(m_eager);
                    var m_comp: m.mlx_closure = .{ .ctx = null };
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&m_comp, m_eager, true));
                    defer _ = m.mlx_closure_free(m_comp);

                    const st_m0 = cf.statsSnapshot();
                    const mv = try Fns.applyVec(m_comp, &.{ g_edge, x_edge });
                    defer _ = m.mlx_vector_array_free(mv);
                    const st_m1 = cf.statsSnapshot();
                    try std.testing.expectEqual(st_m0.fused_by_kind[@backingInt(cf.ChainKind.swiglu_oai)], st_m1.fused_by_kind[@backingInt(cf.ChainKind.swiglu_oai)]);
                    const rv = try Fns.applyVec(m_eager, &.{ g_edge, x_edge });
                    defer _ = m.mlx_vector_array_free(rv);
                    var r0 = m.mlx_array_new();
                    var g0 = m.mlx_array_new();
                    defer _ = m.mlx_array_free(r0);
                    defer _ = m.mlx_array_free(g0);
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&r0, rv, 0));
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&g0, mv, 0));
                    try Fns.expectExactBytes(r0, g0, s);
                }
            }
        }

        try case.finish();
    }
}

test "gpu: port-1369-part2 #6/#7/#8/#11 match MLX kernels and views" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x1369_0002 });
    defer case.deinit();

    // Item #7: masked_scatter scans bool mask straight into uint32 (`contig_scan_exclusive_sum_bool__uint32`)
    // without an intermediate AsType castBox dispatch.
    {
        const dst_vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
        const mask_vals = [_]bool{ true, false, true, false, false, true, false, true, true, true, false, false };
        const src_vals = [_]f32{ 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112 };
        const dst = (try case.mlxInput("ms_dst", .float32, &.{ 3, 4 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &dst_vals } })).mlx_arr.?;
        const mask = (try case.mlxInput("ms_mask", .bool_, &.{ 3, 4 }, .{ .layout = .packed_no_contract, .set = .{ .literal_bool = &mask_vals } })).mlx_arr.?;
        const src = (try case.mlxInput("ms_src", .float32, &.{12}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &src_vals } })).mlx_arr.?;

        m.stock_scan.resetLastScanKernelNameForTest();
        const casts_before = m.castBoxDispatchCountForTest();
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_masked_scatter(&out, dst, mask, src, s));
        const casts_after = m.castBoxDispatchCountForTest();
        try std.testing.expectEqual(@as(u64, 0), casts_after - casts_before);
        try std.testing.expectEqualStrings("contig_scan_exclusive_sum_bool__uint32", m.stock_scan.lastScanKernelNameForTest());

        const got = m.mlx_array_data_float32(out).?[0..12];
        var want: [12]f32 = undefined;
        var k: usize = 0;
        for (0..12) |i| {
            if (mask_vals[i]) {
                want[i] = src_vals[k];
                k += 1;
            } else {
                want[i] = dst_vals[i];
            }
        }
        try std.testing.expectEqualSlices(f32, &want, got);
    }

    // Item #8: non-contiguous bool cumsum copies directly into int32 output then scans int32 -> int32
    // (`contig_scan_inclusive_sum_int32_int32`), matching MLX scan.cpp:137-141.
    {
        var b_host: [40]bool = undefined;
        for (0..40) |i| b_host[i] = ((i * 7 + 3) % 3) != 0;
        const b_arr = (try case.mlxInput("cs_bool", .bool_, &.{ 4, 10 }, .{ .layout = .packed_no_contract, .set = .{ .literal_bool = &b_host } })).mlx_arr.?;
        var b_strided = m.mlx_array_new();
        defer _ = m.mlx_array_free(b_strided);
        try std.testing.expectEqual(
            @as(c_int, 0),
            m.mlx_slice(&b_strided, b_arr, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 4, 10 }, 2, &[_]c_int{ 1, 2 }, 2, s),
        );

        m.stock_scan.resetLastScanKernelNameForTest();
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(
            @as(c_int, 0),
            m.mlx_cumsum_axis(&out, b_strided, 1, false, true, m.mlx_optional_dtype.none(), s),
        );
        try std.testing.expectEqualStrings("contig_scan_inclusive_sum_int32_int32", m.stock_scan.lastScanKernelNameForTest());

        const got = m.mlx_array_data_int32(out).?[0..20];
        for (0..4) |r| {
            var acc: i32 = 0;
            for (0..5) |c| {
                acc += @intFromBool(b_host[r * 10 + c * 2]);
                try std.testing.expectEqual(acc, got[r * 5 + c]);
            }
        }
    }

    // Item #11: unique uses Scatter (scatter_max / scatter / scatter_add), never scatter_axis.
    {
        const u_in = [_]i32{ 5, 2, 5, 1, 2, 5, 9, 1 };
        const a_arr = (try case.mlxInput("uniq_in", .int32, &.{8}, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = &u_in } })).mlx_arr.?;
        const no_fill: m.mlx_array = .{ .ctx = null };

        const sc_before = m.stock_indexing.scatterDispatchCountForTest();
        const sca_before = m.stock_indexing.scatterAxisDispatchCountForTest();
        var out_vec = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(out_vec);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_unique(&out_vec, a_arr, 4, true, true, true, no_fill, s));
        const sc_after = m.stock_indexing.scatterDispatchCountForTest();
        const sca_after = m.stock_indexing.scatterAxisDispatchCountForTest();
        try std.testing.expectEqual(@as(u64, 0), sca_after - sca_before);
        try std.testing.expectEqual(@as(u64, 3), sc_after - sc_before);

        var vals = m.mlx_array_new();
        defer _ = m.mlx_array_free(vals);
        var idxs = m.mlx_array_new();
        defer _ = m.mlx_array_free(idxs);
        var inv = m.mlx_array_new();
        defer _ = m.mlx_array_free(inv);
        var cnts = m.mlx_array_new();
        defer _ = m.mlx_array_free(cnts);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&vals, out_vec, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&idxs, out_vec, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&inv, out_vec, 2));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&cnts, out_vec, 3));

        try std.testing.expectEqualSlices(i32, &.{ 1, 2, 5, 9 }, m.mlx_array_data_int32(vals).?[0..4]);
        try std.testing.expectEqualSlices(u32, &.{ 3, 1, 0, 6 }, m.mlx_array_data_uint32(idxs).?[0..4]);
        try std.testing.expectEqualSlices(u32, &.{ 2, 1, 2, 0, 1, 2, 3, 0 }, m.mlx_array_data_uint32(inv).?[0..8]);
        try std.testing.expectEqualSlices(i32, &.{ 2, 2, 3, 1 }, m.mlx_array_data_int32(cnts).?[0..4]);
    }

    // Item #6: FFT multi-upload Bluestein returns a strided view (no sliceGpuContiguous copy)
    // matching MLX fft.cpp:410,467,474: rfftn f32 (2, 4099) has strides [4099, 1], not [2050, 1],
    // and round-trips accurately via irfftn (exercising negative-stride view at :1715 too).
    {
        const B: usize = 2;
        const N: usize = 4099;
        const HN: usize = N / 2 + 1;
        const in_host = try std.testing.allocator.alloc(f32, B * N);
        defer std.testing.allocator.free(in_host);
        for (0..B * N) |i| {
            in_host[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 19 + 5) % 23)) - 11)) * 0.125;
        }
        const a_arr = (try case.mlxInput("fft_blue", .float32, &.{ B, N }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = in_host } })).mlx_arr.?;
        const n_arg = [_]c_int{@intCast(N)};
        const ax_arg = [_]c_int{1};

        var rfft_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(rfft_out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fft_rfftn(&rfft_out, a_arr, &n_arg, 1, &ax_arg, 1, .backward, s));

        // Strided view of temp1_out [2, 4099]: strides must be [4099, 1] (matches MLX slice_gpu).
        try std.testing.expectEqual(@as(usize, 2), m.mlx_array_ndim(rfft_out));
        const st = m.mlx_array_strides(rfft_out)[0..2];
        try std.testing.expectEqual(@as(usize, N), st[0]);
        try std.testing.expectEqual(@as(usize, 1), st[1]);

        // norm=ortho multiplies the strided rfft_out cleanly (takes g2_Multiply just like MLX).
        var rfft_ortho = m.mlx_array_new();
        defer _ = m.mlx_array_free(rfft_ortho);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fft_rfftn(&rfft_ortho, a_arr, &n_arg, 1, &ax_arg, 1, .ortho, s));
        var ortho_re = m.mlx_array_new();
        defer _ = m.mlx_array_free(ortho_re);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_real(&ortho_re, rfft_ortho, s));
        const ortho_re_data = m.mlx_array_data_float32(ortho_re).?[0 .. B * HN];
        // DC component of row 0 & row 1 scaled by 1/sqrt(4099).
        const inv_sqrt_n: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(N))));
        for (0..B) |row| {
            var sum: f64 = 0.0;
            for (0..N) |col| sum += in_host[row * N + col];
            const want_dc: f32 = @as(f32, @floatCast(sum)) * inv_sqrt_n;
            try std.testing.expect(@abs(ortho_re_data[row * HN] - want_dc) < 1e-2);
        }

        // Round-trip irfftn on the strided rfft_out (exercises negative-stride view in multiUploadBluesteinFft).
        var irfft_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(irfft_out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fft_irfftn(&irfft_out, rfft_out, &n_arg, 1, &ax_arg, 1, .backward, s));
        const back = m.mlx_array_data_float32(irfft_out).?[0 .. B * N];
        var max_err: f32 = 0.0;
        for (0..B * N) |i| {
            try std.testing.expect(std.math.isFinite(back[i]));
            max_err = @max(max_err, @abs(back[i] - in_host[i]));
        }
        try std.testing.expect(max_err < 1e-3);
    }

    try case.finish();
}

test "gpu: #1369 MLX_ENABLE_TF32=0 switches f32 matmul, qmm, and sdpa from NAX TF32 to full IEEE-754 f32" {
    const m = qs.mlx;
    defer {
        m.setEnableTf32Override(null);
        m.shutdown();
    }

    const ctx = try m.getContext();
    const s = m.gpuStream();
    const has_nax = ctx.dev.info.supportsNax();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x1369_7f32 });
    defer case.deinit();

    // 1.0 + 2^-15: TF32 (10-bit mantissa) rounds this to 1.0; IEEE-754 f32 (23-bit mantissa) preserves it.
    const eps: f32 = @as(f32, 1.0) / 32768.0;
    const one_plus_eps: f32 = 1.0 + eps;

    // 1. Float32 matmul (64x64 @ 64x64): routes through NAX when TF32=1, Steel f32 when TF32=0.
    {
        const n: usize = 64;
        var a_vals: [n * n]f32 = @splat(one_plus_eps);
        var b_vals: [n * n]f32 = @splat(one_plus_eps);
        const a = (try case.mlxInput("tf32_mm_a", .float32, &.{ n, n }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &a_vals } })).mlx_arr.?;
        const b = (try case.mlxInput("tf32_mm_b", .float32, &.{ n, n }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &b_vals } })).mlx_arr.?;

        m.setEnableTf32Override(false);
        var out_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_f32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&out_f32, a, b, s));
        const val_f32 = m.mlx_array_data_float32(out_f32).?[0];
        const want_f32: f32 = @as(f32, @floatFromInt(n)) * (one_plus_eps * one_plus_eps);
        try std.testing.expect(@abs(val_f32 - want_f32) < 1e-5);

        m.setEnableTf32Override(true);
        var out_tf32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_tf32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&out_tf32, a, b, s));
        const val_tf32 = m.mlx_array_data_float32(out_tf32).?[0];
        if (has_nax) {
            // NAX TF32 rounds 1 + 2^-15 -> 1.0, giving 64.0 (differs from 64.00390625).
            try std.testing.expect(@abs(val_tf32 - 64.0) < 1e-5);
            try std.testing.expect(@abs(val_f32 - val_tf32) > 1e-3);
        } else {
            try std.testing.expect(@abs(val_tf32 - want_f32) < 1e-5);
        }
    }

    // 2. Float32 affine QMM (64x256 @ 256x256, 8-bit g64): NAX QMM when TF32=1, non-NAX f32 QMM when TF32=0.
    {
        const M: usize = 64;
        const K: usize = 256;
        const N: usize = 256;
        const x_vals = try std.testing.allocator.alloc(f32, M * K);
        defer std.testing.allocator.free(x_vals);
        @memset(x_vals, one_plus_eps);
        const w_vals = try std.testing.allocator.alloc(f32, N * K);
        defer std.testing.allocator.free(w_vals);
        @memset(w_vals, 1.0);
        const x = (try case.mlxInput("tf32_qmm_x", .float32, &.{ M, K }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = x_vals } })).mlx_arr.?;
        const wf = (try case.mlxInput("tf32_qmm_w", .float32, &.{ N, K }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = w_vals } })).mlx_arr.?;

        var q_out = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(q_out);
        const gs_opt: m.mlx_optional_int = .{ .value = 64, .has_value = true };
        const bits_opt: m.mlx_optional_int = .{ .value = 8, .has_value = true };
        const empty_gs = m.mlx_array_new();
        defer _ = m.mlx_array_free(empty_gs);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&q_out, wf, gs_opt, bits_opt, "affine", empty_gs, s));
        var qw = m.mlx_array_new();
        var qs_arr = m.mlx_array_new();
        var qb_arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(qw);
        defer _ = m.mlx_array_free(qs_arr);
        defer _ = m.mlx_array_free(qb_arr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&qw, q_out, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&qs_arr, q_out, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&qb_arr, q_out, 2));

        m.setEnableTf32Override(false);
        var out_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_f32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&out_f32, x, qw, qs_arr, qb_arr, true, gs_opt, bits_opt, "affine", s));
        const val_f32 = m.mlx_array_data_float32(out_f32).?[0];
        const want_f32: f32 = @as(f32, @floatFromInt(K)) * one_plus_eps;
        try std.testing.expect(@abs(val_f32 - want_f32) < 1e-5);

        m.setEnableTf32Override(true);
        var out_tf32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_tf32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&out_tf32, x, qw, qs_arr, qb_arr, true, gs_opt, bits_opt, "affine", s));
        const val_tf32 = m.mlx_array_data_float32(out_tf32).?[0];
        if (has_nax) {
            try std.testing.expect(@abs(val_tf32 - 256.0) < 1e-5);
            try std.testing.expect(@abs(val_f32 - val_tf32) > 1e-3);
        } else {
            try std.testing.expect(@abs(val_tf32 - want_f32) < 1e-5);
        }
    }

    // 3. Float32 SDPA prefill (2x2x64x128 causal): NAX full attention when TF32=1, Steel f32 when TF32=0.
    {
        const total: usize = 2 * 2 * 64 * 128;
        const qk_vals = try std.testing.allocator.alloc(f32, total);
        defer std.testing.allocator.free(qk_vals);
        @memset(qk_vals, 1.0);
        const v_vals = try std.testing.allocator.alloc(f32, total);
        defer std.testing.allocator.free(v_vals);
        @memset(v_vals, one_plus_eps);

        const q = (try case.mlxInput("tf32_sdpa_q", .float32, &.{ 2, 2, 64, 128 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = qk_vals } })).mlx_arr.?;
        const k = (try case.mlxInput("tf32_sdpa_k", .float32, &.{ 2, 2, 64, 128 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = qk_vals } })).mlx_arr.?;
        const v = (try case.mlxInput("tf32_sdpa_v", .float32, &.{ 2, 2, 64, 128 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = v_vals } })).mlx_arr.?;
        const empty_arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(empty_arr);
        const scale: f32 = 1.0 / @sqrt(@as(f32, 128.0));

        m.setEnableTf32Override(false);
        var out_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_f32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&out_f32, q, k, v, scale, "causal", empty_arr, empty_arr, false, s));
        const val_f32 = m.mlx_array_data_float32(out_f32).?[0];
        try std.testing.expect(@abs(val_f32 - one_plus_eps) < 1e-6);

        m.setEnableTf32Override(true);
        var out_tf32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_tf32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&out_tf32, q, k, v, scale, "causal", empty_arr, empty_arr, false, s));
        const val_tf32 = m.mlx_array_data_float32(out_tf32).?[0];
        if (has_nax) {
            try std.testing.expect(@abs(val_tf32 - 1.0) < 1e-6);
            try std.testing.expect(@abs(val_f32 - val_tf32) > 1e-5);
        } else {
            try std.testing.expect(@abs(val_tf32 - one_plus_eps) < 1e-6);
        }
    }

    try case.finish();
}

test "gpu: strided gather_qmm and gather_mm pass lhs/rhs indices without copy dispatches" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x1369_571d });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .U1 = 1, .U2 = 1, .U3 = 1 }, .{ .one = &.{ .U1, .U2, .U3 }, .equal = &.{ .{ .U1, .U2 }, .{ .U1, .U3 }, .{ .U2, .U3 } } });

    const E: usize = 6;
    const N: usize = 64;
    const K: usize = 128;

    // Build deterministic bf16 expert weights [E, N, K] and transposed [E, K, N] for gather_mm.
    var w_host: [E * N * K]u16 = undefined;
    var w_t_host: [E * K * N]u16 = undefined;
    for (0..E) |e| for (0..N) |n| for (0..K) |k| {
        const val: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((e * 13 + n * 7 + k * 5) % 15)) - 7)) * 0.25;
        const b = qs.f32ToBf16(val);
        w_host[(e * N + n) * K + k] = b;
        w_t_host[(e * K + k) * N + n] = b;
    };
    const w_bf16 = (try case.mlxInput("w_bf16", .bfloat16, &.{ E, N, K }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &w_host } })).mlx_arr.?;
    const w_dense = (try case.mlxInput("w_dense", .bfloat16, &.{ E, K, N }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &w_t_host } })).mlx_arr.?;

    // Quantize once into mxfp4 (gs=32, b=4), mxfp8 (gs=32, b=8), and affine (gs=64, b=4).
    const no_arr = m.mlx_array_new();
    defer _ = m.mlx_array_free(no_arr);

    const QuantBundle = struct {
        mode: [*:0]const u8,
        gs: c_int,
        bits: c_int,
        wq: m.mlx_array,
        sc: m.mlx_array,
        bi: m.mlx_array,

        fn init(w_in: m.mlx_array, mode: [*:0]const u8, gs: c_int, bits: c_int, has_bi: bool, st: m.mlx_stream) !@This() {
            const none = m.mlx_array_new();
            defer _ = m.mlx_array_free(none);
            var qv = m.mlx_vector_array_new();
            defer _ = m.mlx_vector_array_free(qv);
            try std.testing.expectEqual(
                @as(c_int, 0),
                m.mlx_quantize(&qv, w_in, m.mlx_optional_int.some(gs), m.mlx_optional_int.some(bits), mode, none, st),
            );
            var wq = m.mlx_array_new();
            errdefer _ = m.mlx_array_free(wq);
            var sc = m.mlx_array_new();
            errdefer _ = m.mlx_array_free(sc);
            var bi = m.mlx_array_new();
            errdefer _ = m.mlx_array_free(bi);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq, qv, 0));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc, qv, 1));
            if (has_bi) {
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&bi, qv, 2));
            }
            // Materialize quantized weights upfront so copy counter reflects only gather_qmm.
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(wq));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sc));
            if (has_bi) try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(bi));
            return .{ .mode = mode, .gs = gs, .bits = bits, .wq = wq, .sc = sc, .bi = bi };
        }

        fn deinit(self: @This()) void {
            _ = m.mlx_array_free(self.wq);
            _ = m.mlx_array_free(self.sc);
            _ = m.mlx_array_free(self.bi);
        }
    };

    const bundles = [_]QuantBundle{
        try QuantBundle.init(w_bf16, "mxfp4", 32, 4, false, s),
        try QuantBundle.init(w_bf16, "mxfp8", 32, 8, false, s),
        try QuantBundle.init(w_bf16, "affine", 64, 4, true, s),
    };
    defer for (bundles) |b| b.deinit();

    // Shared x pools: 1-row [1, 1, 1, K] (gpt-oss decode) and 4-row [4, 1, K].
    var x4_host: [4 * K]u16 = undefined;
    for (0..4) |r| for (0..K) |k| {
        x4_host[r * K + k] = qs.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((r * 17 + k * 3) % 11)) - 5)) * 0.5);
    };
    const x1 = (try case.mlxInput("x1", .bfloat16, &.{ 1, 1, 1, K }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = x4_host[0..K] } })).mlx_arr.?;
    const x4 = (try case.mlxInput("x4", .bfloat16, &.{ 4, 1, K }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &x4_host } })).mlx_arr.?;

    // Helper: run gather_qmm (for all 3 bundles) + gather_mm with strided indices vs contiguous
    // reference indices, asserting bit-exact outputs and optional zero-copy dispatch count.
    const checkPair = struct {
        fn run(
            st: m.mlx_stream,
            bs: []const QuantBundle,
            w_d: m.mlx_array,
            x_in: m.mlx_array,
            lhs_strided: m.mlx_array,
            rhs_strided: m.mlx_array,
            lhs_ref: m.mlx_array,
            rhs_ref: m.mlx_array,
            out_elems: usize,
            expect_zero_copies: bool,
        ) !void {
            const none = m.mlx_array_new();
            defer _ = m.mlx_array_free(none);

            for (bs) |b| {
                var ref = m.mlx_array_new();
                defer _ = m.mlx_array_free(ref);
                try std.testing.expectEqual(
                    @as(c_int, 0),
                    m.mlx_gather_qmm(&ref, x_in, b.wq, b.sc, b.bi, lhs_ref, rhs_ref, true, m.mlx_optional_int.some(b.gs), m.mlx_optional_int.some(b.bits), b.mode, none, false, st),
                );
                const ref_data = m.mlx_array_data_bfloat16(ref).?[0..out_elems];

                const copies_before = m.copyBoxDispatchCountForTest();
                var got = m.mlx_array_new();
                defer _ = m.mlx_array_free(got);
                try std.testing.expectEqual(
                    @as(c_int, 0),
                    m.mlx_gather_qmm(&got, x_in, b.wq, b.sc, b.bi, lhs_strided, rhs_strided, true, m.mlx_optional_int.some(b.gs), m.mlx_optional_int.some(b.bits), b.mode, none, false, st),
                );
                const copies_after = m.copyBoxDispatchCountForTest();
                if (expect_zero_copies) {
                    try std.testing.expectEqual(@as(u64, 0), copies_after - copies_before);
                }
                const got_data = m.mlx_array_data_bfloat16(got).?[0..out_elems];
                try std.testing.expectEqualSlices(u16, ref_data, got_data);
            }

            // Also verify mlx_gather_mm (gather_mv path) on the exact same strided indices.
            var ref_mm = m.mlx_array_new();
            defer _ = m.mlx_array_free(ref_mm);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_gather_mm(&ref_mm, x_in, w_d, lhs_ref, rhs_ref, false, st));
            const ref_mm_data = m.mlx_array_data_bfloat16(ref_mm).?[0..out_elems];

            const mm_copies_before = m.copyBoxDispatchCountForTest();
            var got_mm = m.mlx_array_new();
            defer _ = m.mlx_array_free(got_mm);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_gather_mm(&got_mm, x_in, w_d, lhs_strided, rhs_strided, false, st));
            const mm_copies_after = m.copyBoxDispatchCountForTest();
            if (expect_zero_copies) {
                try std.testing.expectEqual(@as(u64, 0), mm_copies_after - mm_copies_before);
            }
            const got_mm_data = m.mlx_array_data_bfloat16(got_mm).?[0..out_elems];
            try std.testing.expectEqualSlices(u16, ref_mm_data, got_mm_data);
        }
    }.run;

    // Case A (gpt-oss decode): x=[1,1,1,K], lhs_indices=null (broadcast [1,1]->[1,1,4]),
    // rhs_indices=[1,1,4] non-contiguous slice from [1,1,8] (strides [8,8,1], uint32).
    {
        const rhs_wide = (try case.mlxInput("rhs_wide", .uint32, &.{ 1, 1, 8 }, .{
            .set = .{ .literal_u32 = &.{ 5, 2, 0, 4, 1, 3, 2, 5 } },
        })).mlx_arr.?;
        var rhs_slice = m.mlx_array_new();
        defer _ = m.mlx_array_free(rhs_slice);
        try std.testing.expectEqual(
            @as(c_int, 0),
            m.mlx_slice(&rhs_slice, rhs_wide, &[_]c_int{ 0, 0, 2 }, 3, &[_]c_int{ 1, 1, 6 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s),
        );
        const lhs_ref = (try case.mlxInput("a_lhs_ref", .uint32, &.{ 1, 1, 4 }, .{ .set = .{ .literal_u32 = &.{ 0, 0, 0, 0 } } })).mlx_arr.?;
        const rhs_ref = (try case.mlxInput("a_rhs_ref", .uint32, &.{ 1, 1, 4 }, .{ .set = .{ .literal_u32 = &.{ 0, 4, 1, 3 } } })).mlx_arr.?;
        try checkPair(s, &bundles, w_dense, x1, no_arr, rhs_slice, lhs_ref, rhs_ref, 4 * N, true);
    }

    // Case B (2D cross-broadcast, batch_ndims == 2): lhs [2,1], rhs [1,3] -> [2,3] via elem_to_loc_broadcast.
    {
        const lhs_21 = (try case.mlxInput("b_lhs_21", .uint32, &.{ 2, 1 }, .{ .set = .{ .literal_u32 = &.{ 3, 1 } } })).mlx_arr.?;
        const rhs_13 = (try case.mlxInput("b_rhs_13", .uint32, &.{ 1, 3 }, .{ .set = .{ .literal_u32 = &.{ 4, 0, 5 } } })).mlx_arr.?;
        const lhs_ref = (try case.mlxInput("b_lhs_ref", .uint32, &.{ 2, 3 }, .{ .set = .{ .literal_u32 = &.{ 3, 3, 3, 1, 1, 1 } } })).mlx_arr.?;
        const rhs_ref = (try case.mlxInput("b_rhs_ref", .uint32, &.{ 2, 3 }, .{ .set = .{ .literal_u32 = &.{ 4, 0, 5, 4, 0, 5 } } })).mlx_arr.?;
        try checkPair(s, &bundles, w_dense, x4, lhs_21, rhs_13, lhs_ref, rhs_ref, 6 * N, true);
    }

    // Case C (transposed non-contiguous views): [3,2].T -> [2,3] (strides [1,2]).
    {
        const lhs_src = (try case.mlxInput("c_lhs_src", .uint32, &.{ 3, 2 }, .{ .set = .{ .literal_u32 = &.{ 0, 2, 1, 3, 2, 0 } } })).mlx_arr.?;
        const rhs_src = (try case.mlxInput("c_rhs_src", .uint32, &.{ 3, 2 }, .{ .set = .{ .literal_u32 = &.{ 5, 1, 3, 4, 0, 2 } } })).mlx_arr.?;
        var lhs_t = m.mlx_array_new();
        defer _ = m.mlx_array_free(lhs_t);
        var rhs_t = m.mlx_array_new();
        defer _ = m.mlx_array_free(rhs_t);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&lhs_t, lhs_src, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&rhs_t, rhs_src, s));
        const lhs_ref = (try case.mlxInput("c_lhs_ref", .uint32, &.{ 2, 3 }, .{ .set = .{ .literal_u32 = &.{ 0, 1, 2, 2, 3, 0 } } })).mlx_arr.?;
        const rhs_ref = (try case.mlxInput("c_rhs_ref", .uint32, &.{ 2, 3 }, .{ .set = .{ .literal_u32 = &.{ 5, 3, 0, 1, 4, 2 } } })).mlx_arr.?;
        try checkPair(s, &bundles, w_dense, x4, lhs_t, rhs_t, lhs_ref, rhs_ref, 6 * N, true);
    }

    // Case D (0-D scalar indices): ndim == 0, normalizes to batch_ndims == 1, shape {1}, strides {0}.
    {
        const lhs_0 = (try case.mlxInput("d_lhs_0", .uint32, &.{}, .{ .set = .{ .literal_u32 = &.{2} } })).mlx_arr.?;
        const rhs_0 = (try case.mlxInput("d_rhs_0", .uint32, &.{}, .{ .set = .{ .literal_u32 = &.{4} } })).mlx_arr.?;
        const lhs_ref = (try case.mlxInput("d_lhs_ref", .uint32, &.{1}, .{ .set = .{ .literal_u32 = &.{2} } })).mlx_arr.?;
        const rhs_ref = (try case.mlxInput("d_rhs_ref", .uint32, &.{1}, .{ .set = .{ .literal_u32 = &.{4} } })).mlx_arr.?;
        try checkPair(s, &bundles, w_dense, x4, lhs_0, rhs_0, lhs_ref, rhs_ref, 1 * N, true);
    }

    // Case E (negative-stride reversed slice): safely materialized before kernel dispatch.
    {
        const rhs_src = (try case.mlxInput("e_rhs_src", .uint32, &.{ 1, 1, 4 }, .{ .set = .{ .literal_u32 = &.{ 1, 5, 2, 3 } } })).mlx_arr.?;
        var rhs_rev = m.mlx_array_new();
        defer _ = m.mlx_array_free(rhs_rev);
        try std.testing.expectEqual(
            @as(c_int, 0),
            m.mlx_slice(&rhs_rev, rhs_src, &[_]c_int{ 0, 0, 3 }, 3, &[_]c_int{ 1, 1, -5 }, 3, &[_]c_int{ 1, 1, -1 }, 3, s),
        );
        const lhs_ref = (try case.mlxInput("e_lhs_ref", .uint32, &.{ 1, 1, 4 }, .{ .set = .{ .literal_u32 = &.{ 0, 0, 0, 0 } } })).mlx_arr.?;
        const rhs_ref = (try case.mlxInput("e_rhs_ref", .uint32, &.{ 1, 1, 4 }, .{ .set = .{ .literal_u32 = &.{ 3, 2, 5, 1 } } })).mlx_arr.?;
        try checkPair(s, &bundles, w_dense, x1, no_arr, rhs_rev, lhs_ref, rhs_ref, 4 * N, false);
    }

    // Case F (signed int32 broadcast with negative index wrap): lhs [-1, 0], rhs [0, -1, 2].
    {
        const lhs_i32 = (try case.mlxInput("f_lhs_i32", .int32, &.{ 2, 1 }, .{ .set = .{ .literal_i32 = &.{ -1, 0 } } })).mlx_arr.?;
        const rhs_i32 = (try case.mlxInput("f_rhs_i32", .int32, &.{ 1, 3 }, .{ .set = .{ .literal_i32 = &.{ 0, -1, 2 } } })).mlx_arr.?;
        const lhs_ref = (try case.mlxInput("f_lhs_ref", .uint32, &.{ 2, 3 }, .{ .set = .{ .literal_u32 = &.{ 3, 3, 3, 0, 0, 0 } } })).mlx_arr.?;
        const rhs_ref = (try case.mlxInput("f_rhs_ref", .uint32, &.{ 2, 3 }, .{ .set = .{ .literal_u32 = &.{ 0, 5, 2, 0, 5, 2 } } })).mlx_arr.?;
        try checkPair(s, &bundles, w_dense, x4, lhs_i32, rhs_i32, lhs_ref, rhs_ref, 6 * N, false);
    }

    try case.finish();
}

test "gpu: #1478 a lazy fill first materialized inside a compile trace stays off the tape" {
    const m = qs.mlx;
    const ok = std.testing.expectEqual;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const Fill = enum { normal, arange, loaded };
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // Same-dtype astype hands the lazy argument itself to the tape; `abs` of a view of it then
    // needs the argument's bytes in the middle of the trace.
    const closure_fn = struct {
        fn call(res: *m.mlx_vector_array, inp: m.mlx_vector_array, raw_s: ?*anyopaque) callconv(.c) c_int {
            const st: *const m.mlx_stream = @ptrCast(@alignCast(raw_s.?));
            var arrs: [4]m.mlx_array = undefined;
            for (&arrs) |*a| a.* = m.mlx_array_new();
            defer for (arrs) |a| {
                _ = m.mlx_array_free(a);
            };
            const sh = [_]c_int{ -1, 4 };
            if (m.mlx_vector_array_get(&arrs[0], inp, 0) != 0) return -1;
            if (m.mlx_astype(&arrs[1], arrs[0], m.mlx_array_dtype(arrs[0]), st.*) != 0) return -1;
            if (m.mlx_reshape(&arrs[2], arrs[1], &sh, 2, st.*) != 0) return -1;
            if (m.mlx_abs(&arrs[3], arrs[2], st.*) != 0) return -1;
            if (res.ctx != null) _ = m.mlx_vector_array_free(res.*);
            res.* = m.mlx_vector_array_new_value(arrs[3]);
            return 0;
        }
    }.call;

    var stream = s;
    const eager = m.mlx_closure_new_func_payload(closure_fn, &stream, null);
    defer _ = m.mlx_closure_free(eager);

    for ([_]m.mlx_dtype{ .float32, .float16, .bfloat16 }) |dt| {
        const path = try std.fmt.allocPrintSentinel(std.testing.allocator, ".zig-cache/tmp/{s}/{s}.safetensors", .{ &tmp.sub_path, @tagName(dt) }, 0);
        defer std.testing.allocator.free(path);
        {
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            try ok(@as(c_int, 0), m.mlx_arange(&x, -48.0, 48.0, 1.0, dt, s));
            try ok(@as(c_int, 0), m.mlx_reshape(&x, x, &[_]c_int{ 4, 24 }, 2, s));
            const arrays = m.mlx_map_string_to_array_new();
            defer _ = m.mlx_map_string_to_array_free(arrays);
            const meta = m.mlx_map_string_to_string_new();
            defer _ = m.mlx_map_string_to_string_free(meta);
            try ok(@as(c_int, 0), m.mlx_map_string_to_array_insert(arrays, "x", x));
            try ok(@as(c_int, 0), m.mlx_save_safetensors(path.ptr, arrays, meta));
        }
        for (std.enums.values(Fill)) |fill| for ([_]bool{ false, true }) |transposed| {
            var bits: [2][96]u32 = undefined;
            // Each side builds its own array, so neither sees one the other already materialized.
            for (&bits, [_]bool{ false, true }) |*dst, compile| {
                var x = m.mlx_array_new();
                defer _ = m.mlx_array_free(x);
                const sh = [_]c_int{ 4, 24 };
                switch (fill) {
                    .normal => {
                        var key = m.mlx_array_new();
                        defer _ = m.mlx_array_free(key);
                        try ok(@as(c_int, 0), m.mlx_random_key(&key, 7));
                        try ok(@as(c_int, 0), m.mlx_random_normal(&x, &sh, 2, dt, 0.0, 1.0, key, s));
                    },
                    .arange => {
                        try ok(@as(c_int, 0), m.mlx_arange(&x, -48.0, 48.0, 1.0, dt, s));
                        try ok(@as(c_int, 0), m.mlx_reshape(&x, x, &sh, 2, s));
                    },
                    .loaded => {
                        var arrays = m.mlx_map_string_to_array_new();
                        defer _ = m.mlx_map_string_to_array_free(arrays);
                        var meta = m.mlx_map_string_to_string_new();
                        defer _ = m.mlx_map_string_to_string_free(meta);
                        try ok(@as(c_int, 0), m.mlx_load_safetensors(&arrays, &meta, path.ptr, s));
                        try ok(@as(c_int, 0), m.mlx_map_string_to_array_get(&x, arrays, "x"));
                    },
                }
                if (transposed) try ok(@as(c_int, 0), m.mlx_transpose(&x, x, s));

                var fun = m.mlx_closure{ .ctx = null };
                defer if (fun.ctx != null) {
                    _ = m.mlx_closure_free(fun);
                };
                if (compile) try ok(@as(c_int, 0), m.mlx_compile(&fun, eager, false));
                const ins = m.mlx_vector_array_new_value(x);
                defer _ = m.mlx_vector_array_free(ins);
                var outs = m.mlx_vector_array_new();
                defer _ = m.mlx_vector_array_free(outs);
                try ok(@as(c_int, 0), m.mlx_closure_apply(&outs, if (compile) fun else eager, ins));
                var got = m.mlx_array_new();
                defer _ = m.mlx_array_free(got);
                try ok(@as(c_int, 0), m.mlx_vector_array_get(&got, outs, 0));
                try ok(dt, m.mlx_array_dtype(got));
                try ok(@as(c_int, 0), m.mlx_astype(&got, got, .float32, s));
                try ok(@as(c_int, 0), m.mlx_array_eval(got));
                try ok(@as(usize, 96), m.mlx_array_size(got));
                const p = m.mlx_array_data_float32(got) orelse return error.NoData;
                for (dst, 0..) |*d, i| d.* = @bitCast(p[i]);
            }
            try std.testing.expectEqualSlices(u32, &bits[0], &bits[1]);
            try std.testing.expect(bits[0][0] != bits[0][1]);
        };
    }
}

test "gpu: #1478 compiled astype, stop_gradient, identity, and duplicate output on sliced/transposed/broadcast/reversed inputs" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x1478_beef });
    defer case.deinit();

    const OpKind = enum {
        astype_same,
        stop_grad,
        astype_then_stop_grad,
        identity,
        return_twice,
        escaped_slice_after_astype,
        astype_mul_self,
        abs_on_col_contig,
    };
    const Payload = struct {
        kind: OpKind,
        stream: m.mlx_stream,
    };
    const closure_fn = struct {
        fn call(res: *m.mlx_vector_array, inp: m.mlx_vector_array, raw_p: ?*anyopaque) callconv(.c) c_int {
            const p: *const Payload = @ptrCast(@alignCast(raw_p.?));
            var a = m.mlx_array_new();
            defer _ = m.mlx_array_free(a);
            if (m.mlx_vector_array_get(&a, inp, 0) != 0) return -1;
            const out_vec: m.mlx_vector_array = switch (p.kind) {
                .return_twice => blk: {
                    const pair = [_]m.mlx_array{ a, a };
                    break :blk m.mlx_vector_array_new_data(&pair, 2);
                },
                .identity => m.mlx_vector_array_new_value(a),
                .astype_same => blk: {
                    var out = m.mlx_array_new();
                    defer _ = m.mlx_array_free(out);
                    if (m.mlx_astype(&out, a, .float32, p.stream) != 0) return -1;
                    break :blk m.mlx_vector_array_new_value(out);
                },
                .stop_grad => blk: {
                    var out = m.mlx_array_new();
                    defer _ = m.mlx_array_free(out);
                    if (m.mlx_stop_gradient(&out, a, p.stream) != 0) return -1;
                    break :blk m.mlx_vector_array_new_value(out);
                },
                .astype_then_stop_grad => blk: {
                    var tmp = m.mlx_array_new();
                    defer _ = m.mlx_array_free(tmp);
                    var out = m.mlx_array_new();
                    defer _ = m.mlx_array_free(out);
                    if (m.mlx_astype(&tmp, a, .float32, p.stream) != 0) return -1;
                    if (m.mlx_stop_gradient(&out, tmp, p.stream) != 0) return -1;
                    break :blk m.mlx_vector_array_new_value(out);
                },
                .escaped_slice_after_astype => blk: {
                    // Forces materializeSlow on `.compile_node` via a `.view_of` slice child.
                    var tmp = m.mlx_array_new();
                    defer _ = m.mlx_array_free(tmp);
                    var out = m.mlx_array_new();
                    defer _ = m.mlx_array_free(out);
                    if (m.mlx_astype(&tmp, a, .float32, p.stream) != 0) return -1;
                    const sh = m.mlx_array_shape(tmp);
                    const st = [_]c_int{ 0, 0, 1, 0 };
                    const sp = [_]c_int{ sh[0], sh[1], sh[2], sh[3] };
                    const sr = [_]c_int{ 1, 1, 1, 1 };
                    if (m.mlx_slice(&out, tmp, &st, 4, &sp, 4, &sr, 4, p.stream) != 0) return -1;
                    break :blk m.mlx_vector_array_new_value(out);
                },
                .astype_mul_self => blk: {
                    var t1 = m.mlx_array_new();
                    defer _ = m.mlx_array_free(t1);
                    var t2 = m.mlx_array_new();
                    defer _ = m.mlx_array_free(t2);
                    var out = m.mlx_array_new();
                    defer _ = m.mlx_array_free(out);
                    if (m.mlx_astype(&t1, a, .float32, p.stream) != 0) return -1;
                    if (m.mlx_astype(&t2, a, .float32, p.stream) != 0) return -1;
                    if (m.mlx_multiply(&out, t1, t2, p.stream) != 0) return -1;
                    break :blk m.mlx_vector_array_new_value(out);
                },
                .abs_on_col_contig => blk: {
                    var out = m.mlx_array_new();
                    defer _ = m.mlx_array_free(out);
                    if (m.mlx_abs(&out, a, p.stream) != 0) return -1;
                    break :blk m.mlx_vector_array_new_value(out);
                },
            };
            if (res.ctx != null) _ = m.mlx_vector_array_free(res.*);
            res.* = out_vec;
            return 0;
        }
    }.call;

    // Helper: run compiled closure TWICE (Call 1 = traced/bindLazyToReal, Call 2 = cached plan)
    // and check bit-exact equality against eager reference bits.
    const checkCompiled = struct {
        fn run(stream: m.mlx_stream, kind: OpKind, v: m.mlx_array, ref_bits: []const u32) !void {
            var payload = Payload{ .kind = kind, .stream = stream };
            const eager = m.mlx_closure_new_func_payload(closure_fn, &payload, null);
            defer _ = m.mlx_closure_free(eager);
            var compiled = m.mlx_closure{ .ctx = null };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&compiled, eager, false));
            defer _ = m.mlx_closure_free(compiled);

            const ins = m.mlx_vector_array_new_value(v);
            defer _ = m.mlx_vector_array_free(ins);

            for (0..2) |_| {
                var outs = m.mlx_vector_array_new();
                defer _ = m.mlx_vector_array_free(outs);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&outs, compiled, ins));
                const n_outs: usize = if (kind == .return_twice) 2 else 1;
                try std.testing.expectEqual(n_outs, m.mlx_vector_array_size(outs));
                for (0..n_outs) |oi| {
                    var got = m.mlx_array_new();
                    defer _ = m.mlx_array_free(got);
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&got, outs, oi));
                    var got_c = m.mlx_array_new();
                    defer _ = m.mlx_array_free(got_c);
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&got_c, got, false, stream));
                    const got_ptr: [*]const u32 = @ptrCast(m.mlx_array_data_float32(got_c).?);
                    try std.testing.expectEqualSlices(u32, ref_bits, got_ptr[0..ref_bits.len]);
                }
            }
        }
    }.run;

    const all_ops = [_]OpKind{
        .astype_same,
        .stop_grad,
        .astype_then_stop_grad,
        .identity,
        .return_twice,
    };

    // 1. Sliced input (exact #1478 repro shape): y=[1,20,5,32], v=y[:, :, 1:, :] -> [1,20,4,32].
    {
        const n_base: usize = 1 * 20 * 5 * 32;
        const vals = try std.testing.allocator.alloc(f32, n_base);
        defer std.testing.allocator.free(vals);
        for (vals, 0..) |*x, i| x.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 1600)) * 0.25;
        const y = test_operands.mlxValues(vals, &[_]c_int{ 1, 20, 5, 32 }, .float32);
        defer _ = m.mlx_array_free(y);
        var v = m.mlx_array_new();
        defer _ = m.mlx_array_free(v);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&v, y, &[_]c_int{ 0, 0, 1, 0 }, 4, &[_]c_int{ 1, 20, 5, 32 }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        var ref_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(ref_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&ref_c, v, false, s));
        const ref_ptr: [*]const u32 = @ptrCast(m.mlx_array_data_float32(ref_c).?);
        const ref_bits = ref_ptr[0 .. 1 * 20 * 4 * 32];
        for (all_ops) |op| try checkCompiled(s, op, v, ref_bits);

        // Also test escaped view over compile node (`materializeSlow` path): v.astype(f32)[:, :, 1:, :].
        var esc_ref = m.mlx_array_new();
        defer _ = m.mlx_array_free(esc_ref);
        var esc_ref_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(esc_ref_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&esc_ref, ref_c, &[_]c_int{ 0, 0, 1, 0 }, 4, &[_]c_int{ 1, 20, 4, 32 }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&esc_ref_c, esc_ref, false, s));
        const esc_ptr: [*]const u32 = @ptrCast(m.mlx_array_data_float32(esc_ref_c).?);
        try checkCompiled(s, .escaped_slice_after_astype, v, esc_ptr[0 .. 1 * 20 * 3 * 32]);

        // Also test downstream consumer of compiled same-dtype astype: astype(v) * astype(v).
        var sq_ref = m.mlx_array_new();
        defer _ = m.mlx_array_free(sq_ref);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&sq_ref, ref_c, ref_c, s));
        const sq_ptr: [*]const u32 = @ptrCast(m.mlx_array_data_float32(sq_ref).?);
        try checkCompiled(s, .astype_mul_self, v, sq_ptr[0 .. 1 * 20 * 4 * 32]);
    }

    // 2. Transposed input: y=[2,5,4,16], v=swapaxes(y, 1, 2) -> [2,4,5,16].
    {
        const n_base: usize = 2 * 5 * 4 * 16;
        const vals = try std.testing.allocator.alloc(f32, n_base);
        defer std.testing.allocator.free(vals);
        for (vals, 0..) |*x, i| x.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 320)) * 0.5;
        const y = test_operands.mlxValues(vals, &[_]c_int{ 2, 5, 4, 16 }, .float32);
        defer _ = m.mlx_array_free(y);
        var v = m.mlx_array_new();
        defer _ = m.mlx_array_free(v);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&v, y, 1, 2, s));
        var ref_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(ref_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&ref_c, v, false, s));
        const ref_ptr: [*]const u32 = @ptrCast(m.mlx_array_data_float32(ref_c).?);
        for (all_ops) |op| try checkCompiled(s, op, v, ref_ptr[0..n_base]);

        var sq_ref = m.mlx_array_new();
        defer _ = m.mlx_array_free(sq_ref);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&sq_ref, ref_c, ref_c, s));
        const sq_ptr: [*]const u32 = @ptrCast(m.mlx_array_data_float32(sq_ref).?);
        try checkCompiled(s, .astype_mul_self, v, sq_ptr[0..n_base]);
    }

    // 3. Broadcast input: y=[1,4,1,16], v=broadcast_to(y, [2,4,5,16]) (stride=0, data_size < elemCount).
    {
        const n_base: usize = 1 * 4 * 1 * 16;
        const n_out: usize = 2 * 4 * 5 * 16;
        const vals = try std.testing.allocator.alloc(f32, n_base);
        defer std.testing.allocator.free(vals);
        for (vals, 0..) |*x, i| x.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 32)) * 0.75;
        const y = test_operands.mlxValues(vals, &[_]c_int{ 1, 4, 1, 16 }, .float32);
        defer _ = m.mlx_array_free(y);
        var v = m.mlx_array_new();
        defer _ = m.mlx_array_free(v);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_broadcast_to(&v, y, &[_]c_int{ 2, 4, 5, 16 }, 4, s));
        var ref_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(ref_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&ref_c, v, false, s));
        const ref_ptr: [*]const u32 = @ptrCast(m.mlx_array_data_float32(ref_c).?);
        for (all_ops) |op| try checkCompiled(s, op, v, ref_ptr[0..n_out]);
    }

    // 4. Reversed input (negative stride): y=[2,4,5,16], v=y[:, :, :, ::-1].
    {
        const n_base: usize = 2 * 4 * 5 * 16;
        const vals = try std.testing.allocator.alloc(f32, n_base);
        defer std.testing.allocator.free(vals);
        for (vals, 0..) |*x, i| x.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 320)) * 0.125;
        const y = test_operands.mlxValues(vals, &[_]c_int{ 2, 4, 5, 16 }, .float32);
        defer _ = m.mlx_array_free(y);
        var v = m.mlx_array_new();
        defer _ = m.mlx_array_free(v);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&v, y, &[_]c_int{ 0, 0, 0, 15 }, 4, &[_]c_int{ 2, 4, 5, -17 }, 4, &[_]c_int{ 1, 1, 1, -1 }, 4, s));
        var ref_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(ref_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&ref_c, v, false, s));
        const ref_ptr: [*]const u32 = @ptrCast(m.mlx_array_data_float32(ref_c).?);
        for (all_ops) |op| try checkCompiled(s, op, v, ref_ptr[0..n_base]);
    }

    // 5. 2-D column-contiguous transpose into compiled unary `abs` (catches col-contiguous unary output bound to row-contiguous compile node).
    {
        const n_base: usize = 7 * 11;
        const vals = try std.testing.allocator.alloc(f32, n_base);
        defer std.testing.allocator.free(vals);
        for (vals, 0..) |*x, i| x.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 38)) * 0.5;
        const y = test_operands.mlxValues(vals, &[_]c_int{ 7, 11 }, .float32);
        defer _ = m.mlx_array_free(y);
        var v = m.mlx_array_new();
        defer _ = m.mlx_array_free(v);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&v, y, s));
        var ref_abs = m.mlx_array_new();
        defer _ = m.mlx_array_free(ref_abs);
        var ref_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(ref_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_abs(&ref_abs, v, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&ref_c, ref_abs, false, s));
        const ref_ptr: [*]const u32 = @ptrCast(m.mlx_array_data_float32(ref_c).?);
        try checkCompiled(s, .abs_on_col_contig, v, ref_ptr[0..n_base]);
    }

    // 6. Row-contiguous slices with non-zero byte_offset (1-D x[2:5] and 2-D x[2:4, :]):
    // read host_ptr directly via mlx_array_data_float32 WITHOUT mlx_copy to catch double-added byte_offset.
    {
        const checkDirectHostRead = struct {
            fn run(stream: m.mlx_stream, kind: OpKind, v: m.mlx_array, expected: []const f32) !void {
                var payload = Payload{ .kind = kind, .stream = stream };
                const eager = m.mlx_closure_new_func_payload(closure_fn, &payload, null);
                defer _ = m.mlx_closure_free(eager);
                var compiled = m.mlx_closure{ .ctx = null };
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&compiled, eager, false));
                defer _ = m.mlx_closure_free(compiled);
                const ins = m.mlx_vector_array_new_value(v);
                defer _ = m.mlx_vector_array_free(ins);
                for (0..2) |_| {
                    var outs = m.mlx_vector_array_new();
                    defer _ = m.mlx_vector_array_free(outs);
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&outs, compiled, ins));
                    var got = m.mlx_array_new();
                    defer _ = m.mlx_array_free(got);
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&got, outs, 0));
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(got));
                    const got_ptr = m.mlx_array_data_float32(got).?;
                    try std.testing.expectEqualSlices(f32, expected, got_ptr[0..expected.len]);
                }
            }
        }.run;

        const vals1 = [_]f32{ 10, 20, 30, 40, 50, 60, 70, 80 };
        const x1 = test_operands.mlxValues(&vals1, &[_]c_int{8}, .float32);
        defer _ = m.mlx_array_free(x1);
        var v1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(v1);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&v1, x1, &[_]c_int{2}, 1, &[_]c_int{5}, 1, &[_]c_int{1}, 1, s));
        try checkDirectHostRead(s, .astype_same, v1, vals1[2..5]);
        try checkDirectHostRead(s, .stop_grad, v1, vals1[2..5]);

        var vals2: [5 * 4]f32 = undefined;
        for (&vals2, 0..) |*p, i| p.* = @floatFromInt(i + 1);
        const x2 = test_operands.mlxValues(&vals2, &[_]c_int{ 5, 4 }, .float32);
        defer _ = m.mlx_array_free(x2);
        var v2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(v2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&v2, x2, &[_]c_int{ 2, 0 }, 2, &[_]c_int{ 4, 4 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        try checkDirectHostRead(s, .astype_same, v2, vals2[2 * 4 .. 4 * 4]);
        try checkDirectHostRead(s, .stop_grad, v2, vals2[2 * 4 .. 4 * 4]);
    }

    try case.finish();
}

test "gpu: mlx_fast_rope partial rotary 0.75 and 0.5 runs out-of-place and copies only tail [dims..D)" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_0750 });
    defer case.deinit();

    const D: usize = 64;
    const no_arr = m.mlx_array_new();
    defer _ = m.mlx_array_free(no_arr);
    const rope_base: m.mlx_optional_float = .{ .value = 10000.0, .has_value = true };
    const no_base: m.mlx_optional_float = .{ .value = 0.0, .has_value = false };

    const factors = [_]struct { dims: c_int, use_freqs: bool, t_len: usize, b_len: usize, strided: bool, rev_last: bool }{
        .{ .dims = 48, .use_freqs = true, .t_len = 7, .b_len = 1, .strided = false, .rev_last = false }, // 0.75 prefill freqs
        .{ .dims = 48, .use_freqs = true, .t_len = 1, .b_len = 1, .strided = false, .rev_last = false }, // 0.75 decode single freqs
        .{ .dims = 48, .use_freqs = true, .t_len = 5, .b_len = 2, .strided = true, .rev_last = false }, // 0.75 hs_transpose
        .{ .dims = 32, .use_freqs = false, .t_len = 7, .b_len = 1, .strided = false, .rev_last = false }, // 0.50 prefill base
        .{ .dims = 32, .use_freqs = false, .t_len = 1, .b_len = 1, .strided = false, .rev_last = false }, // 0.50 decode single
        .{ .dims = 32, .use_freqs = true, .t_len = 5, .b_len = 1, .strided = true, .rev_last = false }, // 0.50 3D strided
        .{ .dims = 48, .use_freqs = false, .t_len = 3, .b_len = 1, .strided = false, .rev_last = true }, // 0.75 negative last stride
    };

    for (factors, 0..) |f, fi| {
        const B = f.b_len;
        const H: usize = 4;
        const T = f.t_len;
        const total = B * H * T * D;
        const raw_vals = try std.testing.allocator.alloc(f32, total);
        defer std.testing.allocator.free(raw_vals);
        for (raw_vals, 0..) |*v, i| {
            v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 17 + fi * 31) % 251)) - 125)) * 0.03125;
        }
        const shape_src = if (f.strided) [_]c_int{ @intCast(B), @intCast(T), @intCast(H), @intCast(D) } else [_]c_int{ @intCast(B), @intCast(H), @intCast(T), @intCast(D) };
        const x_f32 = test_operands.mlxValues(raw_vals, &shape_src, .float32);
        defer _ = m.mlx_array_free(x_f32);
        var x_src = m.mlx_array_new();
        defer _ = m.mlx_array_free(x_src);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&x_src, x_f32, .float16, s));

        var x_in = m.mlx_array_new();
        defer _ = m.mlx_array_free(x_in);
        if (f.strided) {
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&x_in, x_src, 1, 2, s));
        } else if (f.rev_last) {
            try std.testing.expectEqual(
                @as(c_int, 0),
                m.mlx_slice(&x_in, x_src, &[_]c_int{ 0, 0, 0, @intCast(D - 1) }, 4, &[_]c_int{ @intCast(B), @intCast(H), @intCast(T), -@as(c_int, @intCast(D + 1)) }, 4, &[_]c_int{ 1, 1, 1, -1 }, 4, s),
            );
        } else {
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&x_in, x_src, s));
        }

        // Snapshot contiguous input bits before calling mlx_fast_rope so we prove input is never mutated.
        var x_before = m.mlx_array_new();
        defer _ = m.mlx_array_free(x_before);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&x_before, x_in, false, s));
        const before_ptr: [*]const u16 = @ptrCast(m.mlx_array_data_float16(x_before).?);
        const before_bits = try std.testing.allocator.dupe(u16, before_ptr[0..total]);
        defer std.testing.allocator.free(before_bits);

        const half_d: usize = @intCast(@divExact(f.dims, 2));
        var freqs_arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(freqs_arr);
        if (f.use_freqs) {
            const fvals = try std.testing.allocator.alloc(f32, half_d);
            defer std.testing.allocator.free(fvals);
            for (fvals, 0..) |*fv, i| {
                const exp = std.math.pow(f64, 10000.0, @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(f.dims)));
                fv.* = @floatCast(exp * (1.0 + 0.05 * @as(f64, @floatFromInt(i))));
            }
            const f_sh = [_]c_int{@intCast(half_d)};
            _ = m.mlx_array_free(freqs_arr);
            freqs_arr = test_operands.mlxValues(fvals, &f_sh, .float32);
        }

        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);
        try std.testing.expectEqual(
            @as(c_int, 0),
            m.mlx_fast_rope(&y, x_in, f.dims, false, if (f.use_freqs) no_base else rope_base, 1.0, 19, if (f.use_freqs) freqs_arr else no_arr, s),
        );

        // Reference: full RoPE on sliced head [0..dims), exact copy on tail [dims..D).
        var x_head = m.mlx_array_new();
        defer _ = m.mlx_array_free(x_head);
        try std.testing.expectEqual(
            @as(c_int, 0),
            m.mlx_slice(&x_head, x_before, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ @intCast(B), @intCast(H), @intCast(T), f.dims }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s),
        );
        var y_head_ref = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_head_ref);
        try std.testing.expectEqual(
            @as(c_int, 0),
            m.mlx_fast_rope(&y_head_ref, x_head, f.dims, false, if (f.use_freqs) no_base else rope_base, 1.0, 19, if (f.use_freqs) freqs_arr else no_arr, s),
        );

        // Verify input x_in was NOT mutated in place.
        var x_after = m.mlx_array_new();
        defer _ = m.mlx_array_free(x_after);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&x_after, x_in, false, s));
        const after_ptr: [*]const u16 = @ptrCast(m.mlx_array_data_float16(x_after).?);
        const after_bits = after_ptr[0..total];
        try std.testing.expectEqualSlices(u16, before_bits, after_bits);

        // Verify bit-exact match on both rotated [0..dims) and unrotated tail [dims..D).
        const got_ptr: [*]const u16 = @ptrCast(m.mlx_array_data_float16(y).?);
        const got_bits = got_ptr[0..total];
        const ref_head_ptr: [*]const u16 = @ptrCast(m.mlx_array_data_float16(y_head_ref).?);
        const ref_head_bits = ref_head_ptr[0 .. B * H * T * @as(usize, @intCast(f.dims))];
        const dims_u: usize = @intCast(f.dims);
        const rows = B * H * T;
        for (0..rows) |row| {
            try std.testing.expectEqualSlices(u16, ref_head_bits[row * dims_u .. (row + 1) * dims_u], got_bits[row * D .. row * D + dims_u]);
            try std.testing.expectEqualSlices(u16, before_bits[row * D + dims_u .. (row + 1) * D], got_bits[row * D + dims_u .. (row + 1) * D]);
        }
    }

    try case.finish();
}

test "gpu: #1468 nvfp4 quantized_matmul global_scale across bf16/f16/f32, routes, and refusals" {
    const m = qs.mlx;
    const alloc = std.testing.allocator;
    const ctx = try m.getContext();
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);

    var case = try test_operands.Case.init(ctx, alloc, .{ .seed = 0x1468_0909 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .U1 = 1, .U2 = 1 }, .{ .one = &.{ .U1, .U2 }, .equal = &.{.{ .U1, .U2 }} });

    // nvfp4 global_scale encodes `inv_scale = global_scale / (448 * 6)`; 4032.0 => 1.5x scale.
    const gs_val: [1]f32 = .{4032.0};
    const gs_arr = (try case.mlxInput("gs_4032", .float32, &.{}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gs_val } })).mlx_arr.?;

    const dtypes = [_]struct { qs_dt: qs.DType, mlx_dt: m.mlx_dtype, tol: f32 }{
        .{ .qs_dt = .bfloat16, .mlx_dt = .bfloat16, .tol = 3.5e-2 },
        .{ .qs_dt = .float16, .mlx_dt = .float16, .tol = 1.5e-2 },
        .{ .qs_dt = .float32, .mlx_dt = .float32, .tol = 5e-4 },
    };
    const RouteSpec = struct {
        name: []const u8,
        batch: usize,
        m_rows: usize,
        n: usize,
        k: usize,
        transpose: bool,
    };
    const routes = [_]RouteSpec{
        // K=64 & K=128 M=1: must skip qmv_quad when global_scale is set and apply hgs_1.
        .{ .name = "m1_k64", .batch = 0, .m_rows = 1, .n = 64, .k = 64, .transpose = true },
        .{ .name = "m1_k128", .batch = 0, .m_rows = 1, .n = 64, .k = 128, .transpose = true },
        // M=4: qmv_wide hgs_1.
        .{ .name = "m4_wide", .batch = 0, .m_rows = 4, .n = 64, .k = 128, .transpose = true },
        // M=64: qmm_t_nax (NAX) / qmm_t (non-NAX) hgs_1.
        .{ .name = "m64_qmm_t", .batch = 0, .m_rows = 64, .n = 128, .k = 128, .transpose = true },
        // M=8, K=1024: qmm_t_nax_splitk / qmm_t_splitk hgs_1.
        .{ .name = "m8_splitk", .batch = 0, .m_rows = 8, .n = 128, .k = 1024, .transpose = true },
        // transpose=false: qvm (M=1) and qmm_n (M=8).
        .{ .name = "m1_qmv_fast_r2", .batch = 0, .m_rows = 1, .n = 4096, .k = 512, .transpose = true },
        .{ .name = "m1_qvm", .batch = 0, .m_rows = 1, .n = 64, .k = 64, .transpose = false },
        .{ .name = "m8_qmm_n", .batch = 0, .m_rows = 8, .n = 64, .k = 64, .transpose = false },
    };

    var name_buf: [64]u8 = undefined;
    for (routes, 0..) |rt, ri| {
        for (dtypes, 0..) |dt_info, di| {
            // Skip f32 on the large split-K / narrow-r2 cases to keep runtime fast; bf16+f16 cover them.
            if ((rt.k == 1024 or rt.n == 4096) and dt_info.qs_dt == .float32) continue;

            const b_cnt: usize = if (rt.batch == 0) 1 else rt.batch;
            const w_rows: usize = if (rt.transpose) rt.n else rt.k;
            const w_cols: usize = if (rt.transpose) rt.k else rt.n;
            const x_n = b_cnt * rt.m_rows * rt.k;
            const w_n = b_cnt * w_rows * w_cols;
            const x_host = try alloc.alloc(f32, x_n);
            defer alloc.free(x_host);
            const w_host = try alloc.alloc(f32, w_n);
            defer alloc.free(w_host);
            for (0..x_n) |i| x_host[i] = (@as(f32, @floatFromInt(@as(i32, @intCast((i * 11 + ri * 7 + di * 3) % 19)) - 9))) * 0.125;
            for (0..w_n) |i| w_host[i] = (@as(f32, @floatFromInt(@as(i32, @intCast((i * 17 + ri * 5 + di * 11 + 2) % 23)) - 11))) * 0.125;

            const x_nm = std.fmt.bufPrint(&name_buf, "nvx_{s}_{d}", .{ rt.name, di }) catch unreachable;
            const w_nm = std.fmt.bufPrint(&name_buf, "nvw_{s}_{d}", .{ rt.name, di }) catch unreachable;
            const x_f32 = if (rt.batch == 0)
                (try case.mlxInput(x_nm, .float32, &.{ @intCast(rt.m_rows), @intCast(rt.k) }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = x_host } })).mlx_arr.?
            else
                (try case.mlxInput(x_nm, .float32, &.{ @intCast(rt.batch), @intCast(rt.m_rows), @intCast(rt.k) }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = x_host } })).mlx_arr.?;
            const w_f32 = if (rt.batch == 0)
                (try case.mlxInput(w_nm, .float32, &.{ @intCast(w_rows), @intCast(w_cols) }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = w_host } })).mlx_arr.?
            else
                (try case.mlxInput(w_nm, .float32, &.{ @intCast(rt.batch), @intCast(w_rows), @intCast(w_cols) }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = w_host } })).mlx_arr.?;

            var x_arr = m.mlx_array_new();
            defer _ = m.mlx_array_free(x_arr);
            var w_arr = m.mlx_array_new();
            defer _ = m.mlx_array_free(w_arr);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&x_arr, x_f32, dt_info.mlx_dt, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&w_arr, w_f32, dt_info.mlx_dt, s));

            var qv = m.mlx_vector_array_new();
            defer _ = m.mlx_vector_array_free(qv);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&qv, w_arr, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", none, s));
            var wq = m.mlx_array_new();
            defer _ = m.mlx_array_free(wq);
            var sc = m.mlx_array_new();
            defer _ = m.mlx_array_free(sc);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq, qv, 0));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc, qv, 1));

            // Reference: dequantize(wq, sc, "nvfp4", global_scale) @ x (transposed when transpose=true).
            var w_deq = m.mlx_array_new();
            defer _ = m.mlx_array_free(w_deq);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_dequantize(&w_deq, wq, sc, none, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", gs_arr, .{ .value = dt_info.mlx_dt, .has_value = true }, s));
            var w_rhs = m.mlx_array_new();
            defer _ = m.mlx_array_free(w_rhs);
            if (rt.transpose) {
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&w_rhs, w_deq, -1, -2, s));
            } else {
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_set(&w_rhs, w_deq));
            }
            var ref = m.mlx_array_new();
            defer _ = m.mlx_array_free(ref);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&ref, x_arr, w_rhs, s));
            var ref_f32 = m.mlx_array_new();
            defer _ = m.mlx_array_free(ref_f32);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&ref_f32, ref, .float32, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ref_f32));

            // Under test: mlx_quantized_matmul_global_scale with global_scale=2.5.
            var got = m.mlx_array_new();
            defer _ = m.mlx_array_free(got);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul_global_scale(&got, x_arr, wq, sc, none, rt.transpose, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", gs_arr, s));
            var got_f32 = m.mlx_array_new();
            defer _ = m.mlx_array_free(got_f32);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&got_f32, got, .float32, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(got_f32));

            const out_n = b_cnt * rt.m_rows * rt.n;
            const ref_p = m.mlx_array_data_float32(ref_f32).?[0..out_n];
            const got_p = m.mlx_array_data_float32(got_f32).?[0..out_n];
            var max_ref_abs: f32 = 0.0;
            for (ref_p, got_p) |rv, gv| {
                try std.testing.expect(std.math.isFinite(gv));
                const scale_tol = @max(dt_info.tol, @abs(rv) * dt_info.tol);
                try std.testing.expectApproxEqAbs(rv, gv, scale_tol);
                if (@abs(rv) > max_ref_abs) max_ref_abs = @abs(rv);
            }
            try std.testing.expect(max_ref_abs > 0.1);

            // Mutant check: without global_scale (hgs_0) the result must differ materially from global_scale=2.5.
            if (ri == 0 and di == 0) {
                var no_gs = m.mlx_array_new();
                defer _ = m.mlx_array_free(no_gs);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul_global_scale(&no_gs, x_arr, wq, sc, none, rt.transpose, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", none, s));
                var no_gs_f32 = m.mlx_array_new();
                defer _ = m.mlx_array_free(no_gs_f32);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&no_gs_f32, no_gs, .float32, s));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(no_gs_f32));
                const ng_p = m.mlx_array_data_float32(no_gs_f32).?[0..out_n];
                var max_diff: f32 = 0.0;
                for (got_p, ng_p) |gv, nv| {
                    const df = @abs(gv - nv);
                    if (df > max_diff) max_diff = df;
                }
                try std.testing.expect(max_diff > 0.5);
            }
        }
    }

    // Refusals: non-nvfp4 mode, non-scalar global_scale, non-float32 global_scale.
    {
        var x_h: [64]f32 = undefined;
        var w_h: [64 * 64]f32 = undefined;
        for (0..64) |i| x_h[i] = 0.25;
        for (0..w_h.len) |i| w_h[i] = 0.25;
        const x1 = (try case.mlxInput("ref_x", .float32, &.{ 1, 64 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &x_h } })).mlx_arr.?;
        const w1 = (try case.mlxInput("ref_w", .float32, &.{ 64, 64 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &w_h } })).mlx_arr.?;
        var qv = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(qv);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&qv, w1, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", none, s));
        var wq = m.mlx_array_new();
        defer _ = m.mlx_array_free(wq);
        var sc = m.mlx_array_new();
        defer _ = m.mlx_array_free(sc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq, qv, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc, qv, 1));

        const bad_vec = (try case.mlxInput("bad_gs_vec", .float32, &.{2}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &.{ 1.0, 2.0 } } })).mlx_arr.?;
        var bad_f16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(bad_f16);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&bad_f16, gs_arr, .float16, s));

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expect(m.mlx_quantized_matmul_global_scale(&out, x1, wq, sc, none, true, m.mlx_optional_int.some(32), m.mlx_optional_int.some(4), "mxfp4", gs_arr, s) != 0);
        try std.testing.expect(m.mlx_quantized_matmul_global_scale(&out, x1, wq, sc, none, true, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", bad_vec, s) != 0);
        try std.testing.expect(m.mlx_quantized_matmul_global_scale(&out, x1, wq, sc, none, true, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", bad_f16, s) != 0);

        // 3-D batched w with global_scale succeeds via Stock MLX batched fp_quantized kernels
        // and matches per-slice 2-D quantized_matmul_global_scale bit-for-bit (transpose=true and false).
        var x3_h: [2 * 8 * 64]f32 = undefined;
        var w3_h: [2 * 64 * 64]f32 = undefined;
        @memset(&x3_h, 0.25);
        @memset(&w3_h, 0.25);
        const x3 = (try case.mlxInput("ref_x3", .float32, &.{ 2, 8, 64 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &x3_h } })).mlx_arr.?;
        const w3 = (try case.mlxInput("ref_w3", .float32, &.{ 2, 64, 64 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &w3_h } })).mlx_arr.?;
        var qv3 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(qv3);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&qv3, w3, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", none, s));
        var wq3 = m.mlx_array_new();
        defer _ = m.mlx_array_free(wq3);
        var sc3 = m.mlx_array_new();
        defer _ = m.mlx_array_free(sc3);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq3, qv3, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc3, qv3, 1));
        for ([_]bool{ true, false }) |tr| {
            var out3 = m.mlx_array_new();
            defer _ = m.mlx_array_free(out3);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul_global_scale(&out3, x3, wq3, sc3, none, tr, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", gs_arr, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out3));
            try std.testing.expectEqual(@as(usize, 3), m.mlx_array_ndim(out3));
            try std.testing.expectEqual(@as(c_int, 2), m.mlx_array_dim(out3, 0));
            try std.testing.expectEqual(@as(c_int, 8), m.mlx_array_dim(out3, 1));
            try std.testing.expectEqual(@as(c_int, 64), m.mlx_array_dim(out3, 2));
            var ref2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(ref2);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul_global_scale(&ref2, x1, wq, sc, none, tr, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", gs_arr, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ref2));
            const ref_val = m.mlx_array_data_float32(ref2).?[0];
            const got3 = m.mlx_array_data_float32(out3).?[0 .. 2 * 8 * 64];
            for (got3) |v| try std.testing.expectEqual(@as(u32, @bitCast(ref_val)), @as(u32, @bitCast(v)));
        }
    }

    try case.finish();
}

test "gpu: #1468 complex64 vecdot, sum, and flip across GPU and CPU" {
    const m = qs.mlx;
    const alloc = std.testing.allocator;
    const ctx = try m.getContext();
    const gpu_s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(gpu_s);
    const cpu_s = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu_s);

    var case = try test_operands.Case.init(ctx, alloc, .{ .seed = 0x1468_0c64 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .B = 1 }, .{ .one = &.{.B} });

    const C64 = extern struct { r: f32, i: f32 };
    const a_re_h = [_]f32{ 1.0, -2.0, 3.5, 0.5, -1.5, 2.0 };
    const a_im_h = [_]f32{ 2.0, 0.5, -1.0, 4.0, 1.0, -3.0 };
    const b_re_h = [_]f32{ -0.5, 1.5, 2.0, -1.0, 3.0, 0.25 };
    const b_im_h = [_]f32{ 1.0, -2.5, 0.5, 2.0, -0.5, 1.5 };
    var a_inter: [12]f32 = undefined;
    var b_inter: [12]f32 = undefined;
    for (0..6) |i| {
        a_inter[2 * i] = a_re_h[i];
        a_inter[2 * i + 1] = a_im_h[i];
        b_inter[2 * i] = b_re_h[i];
        b_inter[2 * i + 1] = b_im_h[i];
    }

    const b_re = (try case.mlxInput("b_re", .float32, &.{ 2, 3 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &b_re_h } })).mlx_arr.?;
    const a_c = test_operands.mlxValues(&a_inter, &[_]c_int{ 2, 3 }, .complex64);
    defer _ = m.mlx_array_free(a_c);
    const b_c = test_operands.mlxValues(&b_inter, &[_]c_int{ 2, 3 }, .complex64);
    defer _ = m.mlx_array_free(b_c);

    for ([_]m.mlx_stream{ gpu_s, cpu_s }) |st| {

        // 1. vecdot(a, b, axis=-1): sum_k conj(a[r,k]) * b[r,k].
        {
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vecdot(&out, a_c, b_c, -1, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
            try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(out));
            try std.testing.expectEqual(@as(usize, 1), m.mlx_array_ndim(out));
            try std.testing.expectEqual(@as(c_int, 2), m.mlx_array_dim(out, 0));
            const raw: [*]const C64 = @ptrCast(@alignCast(m.mlx_array_data_raw(out).?));
            for (0..2) |r| {
                var want_r: f32 = 0;
                var want_i: f32 = 0;
                for (0..3) |k| {
                    const idx = r * 3 + k;
                    // conj(ar + i*ai) * (br + i*bi) = (ar*br + ai*bi) + i*(ar*bi - ai*br)
                    want_r += a_re_h[idx] * b_re_h[idx] + a_im_h[idx] * b_im_h[idx];
                    want_i += a_re_h[idx] * b_im_h[idx] - a_im_h[idx] * b_re_h[idx];
                }
                try std.testing.expectApproxEqAbs(want_r, raw[r].r, 1e-5);
                try std.testing.expectApproxEqAbs(want_i, raw[r].i, 1e-5);
            }
        }

        // 2. vecdot mixed complex64 x float32 and float32 x complex64 along axis 0.
        {
            var out_cf = m.mlx_array_new();
            defer _ = m.mlx_array_free(out_cf);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vecdot(&out_cf, a_c, b_re, 0, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_cf));
            const raw_cf: [*]const C64 = @ptrCast(@alignCast(m.mlx_array_data_raw(out_cf).?));

            var out_fc = m.mlx_array_new();
            defer _ = m.mlx_array_free(out_fc);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vecdot(&out_fc, b_re, a_c, 0, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_fc));
            const raw_fc: [*]const C64 = @ptrCast(@alignCast(m.mlx_array_data_raw(out_fc).?));

            for (0..3) |c| {
                var wr: f32 = 0;
                var wi_cf: f32 = 0;
                for (0..2) |r| {
                    const idx = r * 3 + c;
                    wr += a_re_h[idx] * b_re_h[idx];
                    wi_cf += -a_im_h[idx] * b_re_h[idx];
                }
                try std.testing.expectApproxEqAbs(wr, raw_cf[c].r, 1e-5);
                try std.testing.expectApproxEqAbs(wi_cf, raw_cf[c].i, 1e-5);
                // float32 lhs is real, so conj(b_re) * a_c has +a_im!
                try std.testing.expectApproxEqAbs(wr, raw_fc[c].r, 1e-5);
                try std.testing.expectApproxEqAbs(-wi_cf, raw_fc[c].i, 1e-5);
            }
        }

        // 3. flip (axis 0, axis 1, all axes) + contiguous on complex64.
        {
            var fl_all = m.mlx_array_new();
            defer _ = m.mlx_array_free(fl_all);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_flip(&fl_all, a_c, st));
            var fl_c = m.mlx_array_new();
            defer _ = m.mlx_array_free(fl_c);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&fl_c, fl_all, false, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(fl_c));
            const raw: [*]const C64 = @ptrCast(@alignCast(m.mlx_array_data_raw(fl_c).?));
            for (0..6) |i| {
                try std.testing.expectEqual(a_re_h[5 - i], raw[i].r);
                try std.testing.expectEqual(a_im_h[5 - i], raw[i].i);
            }

            // Sum over flipped (negative-stride) complex64 view!
            var s_fl = m.mlx_array_new();
            defer _ = m.mlx_array_free(s_fl);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_sum(&s_fl, fl_all, false, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(s_fl));
            const sraw: [*]const C64 = @ptrCast(@alignCast(m.mlx_array_data_raw(s_fl).?));
            var tr: f32 = 0;
            var ti: f32 = 0;
            for (0..6) |i| {
                tr += a_re_h[i];
                ti += a_im_h[i];
            }
            try std.testing.expectApproxEqAbs(tr, sraw[0].r, 1e-5);
            try std.testing.expectApproxEqAbs(ti, sraw[0].i, 1e-5);
        }

        // 3b. Broadcast vecdot: [2, 1, 3] x [1, 2, 3] -> [2, 2] along axis -1.
        {
            const a_bc = test_operands.mlxValues(&a_inter, &[_]c_int{ 2, 1, 3 }, .complex64);
            defer _ = m.mlx_array_free(a_bc);
            const b_bc = test_operands.mlxValues(&b_inter, &[_]c_int{ 1, 2, 3 }, .complex64);
            defer _ = m.mlx_array_free(b_bc);
            var out_bc = m.mlx_array_new();
            defer _ = m.mlx_array_free(out_bc);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vecdot(&out_bc, a_bc, b_bc, -1, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_bc));
            try std.testing.expectEqual(@as(usize, 2), m.mlx_array_ndim(out_bc));
            try std.testing.expectEqual(@as(c_int, 2), m.mlx_array_dim(out_bc, 0));
            try std.testing.expectEqual(@as(c_int, 2), m.mlx_array_dim(out_bc, 1));
            const raw: [*]const C64 = @ptrCast(@alignCast(m.mlx_array_data_raw(out_bc).?));
            for (0..2) |i| {
                for (0..2) |j| {
                    var wr: f32 = 0;
                    var wi: f32 = 0;
                    for (0..3) |k| {
                        const ai = i * 3 + k;
                        const bj = j * 3 + k;
                        wr += a_re_h[ai] * b_re_h[bj] + a_im_h[ai] * b_im_h[bj];
                        wi += a_re_h[ai] * b_im_h[bj] - a_im_h[ai] * b_re_h[bj];
                    }
                    try std.testing.expectApproxEqAbs(wr, raw[i * 2 + j].r, 1e-5);
                    try std.testing.expectApproxEqAbs(wi, raw[i * 2 + j].i, 1e-5);
                }
            }
        }
    }

    // 4. Large complex64 2-pass GPU sum (N=4096).
    {
        var big_inter: [4096 * 2]f32 = undefined;
        var want_r: f64 = 0;
        var want_i: f64 = 0;
        for (0..4096) |i| {
            const rv = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.25;
            const iv = @as(f32, @floatFromInt(@as(i32, @intCast((i * 3) % 19)) - 9)) * 0.25;
            big_inter[2 * i] = rv;
            big_inter[2 * i + 1] = iv;
            want_r += rv;
            want_i += iv;
        }
        const cb = test_operands.mlxValues(&big_inter, &[_]c_int{4096}, .complex64);
        defer _ = m.mlx_array_free(cb);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sum(&out, cb, false, gpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        const raw: [*]const C64 = @ptrCast(@alignCast(m.mlx_array_data_raw(out).?));
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want_r)), raw[0].r, 1e-3);
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want_i)), raw[0].i, 1e-3);
    }

    // 5. Stock MLX ops.cpp:6143: mismatched ranks with negative axis ([2,3,4] vs [3,4], axis=-1) must fail.
    {
        var a3_h: [2 * 3 * 4]f32 = @splat(1.0);
        var b2_h: [3 * 4]f32 = @splat(1.0);
        const a3 = (try case.mlxInput("vd_a3", .float32, &.{ 2, 3, 4 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &a3_h } })).mlx_arr.?;
        const b2 = (try case.mlxInput("vd_b2", .float32, &.{ 3, 4 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &b2_h } })).mlx_arr.?;
        var bad = m.mlx_array_new();
        defer _ = m.mlx_array_free(bad);
        try std.testing.expect(m.mlx_vecdot(&bad, a3, b2, -1, gpu_s) != 0);
    }

    try case.finish();
}

test "gpu: #1468 mlx_pad reflect/symmetric and mlx_take_along_axis bool/float indices" {
    const m = qs.mlx;
    const alloc = std.testing.allocator;
    const ctx = try m.getContext();
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);

    var case = try test_operands.Case.init(ctx, alloc, .{ .seed = 0x1468_9a0d });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .U1 = 1, .U2 = 1 }, .{ .one = &.{ .U1, .U2 }, .equal = &.{.{ .U1, .U2 }} });

    // 1. mlx_pad reflect & symmetric (1D multi-period, 2D asymmetric, n==1, pad_symmetric, empty refusal).
    {
        const x1 = (try case.mlxInput("pad_x1", .float32, &.{3}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &.{ 10, 20, 30 } } })).mlx_arr.?;
        const pv = (try case.mlxInput("pad_pv", .float32, &.{}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &.{0} } })).mlx_arr.?;
        const ax0 = [_]c_int{0};
        const lo1 = [_]c_int{1};
        const hi1 = [_]c_int{1};
        const lo5 = [_]c_int{5};
        const hi4 = [_]c_int{4};

        // reflect (1, 1) on [10, 20, 30] -> [20, 10, 20, 30, 20]
        var r1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(r1);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad(&r1, x1, &ax0, 1, &lo1, 1, &hi1, 1, pv, "reflect", s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(r1));
        try std.testing.expectEqualSlices(f32, &.{ 20, 10, 20, 30, 20 }, m.mlx_array_data_float32(r1).?[0..5]);

        // symmetric (1, 1) on [10, 20, 30] -> [10, 10, 20, 30, 30]
        var sy1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(sy1);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad(&sy1, x1, &ax0, 1, &lo1, 1, &hi1, 1, pv, "symmetric", s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sy1));
        try std.testing.expectEqualSlices(f32, &.{ 10, 10, 20, 30, 30 }, m.mlx_array_data_float32(sy1).?[0..5]);

        // multi-period reflect (5, 4) on [10, 20, 30] (period 4: ...,20,30,20,10,20,30,20,10,20,30,20,10)
        var r5 = m.mlx_array_new();
        defer _ = m.mlx_array_free(r5);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad(&r5, x1, &ax0, 1, &lo5, 1, &hi4, 1, pv, "reflect", s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(r5));
        try std.testing.expectEqualSlices(f32, &.{ 20, 10, 20, 30, 20, 10, 20, 30, 20, 10, 20, 30 }, m.mlx_array_data_float32(r5).?[0..12]);

        // multi-period symmetric (5, 4) on [10, 20, 30] (period 6: 20,30,30,20,10, 10,20,30, 30,20,10,10)
        var sy5 = m.mlx_array_new();
        defer _ = m.mlx_array_free(sy5);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad(&sy5, x1, &ax0, 1, &lo5, 1, &hi4, 1, pv, "symmetric", s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sy5));
        try std.testing.expectEqualSlices(f32, &.{ 20, 30, 30, 20, 10, 10, 20, 30, 30, 20, 10, 10 }, m.mlx_array_data_float32(sy5).?[0..12]);

        // 2-D mlx_pad_symmetric(x2, 1, mode="reflect" / "symmetric")
        const x2 = (try case.mlxInput("pad_x2", .float32, &.{ 2, 3 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &.{ 1, 2, 3, 4, 5, 6 } } })).mlx_arr.?;
        var ps_ref = m.mlx_array_new();
        defer _ = m.mlx_array_free(ps_ref);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad_symmetric(&ps_ref, x2, 1, pv, "reflect", s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ps_ref));
        try std.testing.expectEqualSlices(f32, &.{
            5, 4, 5, 6, 5,
            2, 1, 2, 3, 2,
            5, 4, 5, 6, 5,
            2, 1, 2, 3, 2,
        }, m.mlx_array_data_float32(ps_ref).?[0..20]);

        var ps_sym = m.mlx_array_new();
        defer _ = m.mlx_array_free(ps_sym);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad_symmetric(&ps_sym, x2, 1, pv, "symmetric", s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ps_sym));
        try std.testing.expectEqualSlices(f32, &.{
            1, 1, 2, 3, 3,
            1, 1, 2, 3, 3,
            4, 4, 5, 6, 6,
            4, 4, 5, 6, 6,
        }, m.mlx_array_data_float32(ps_sym).?[0..20]);

        // n == 1 reflect repeats the single element.
        const x_one = (try case.mlxInput("pad_x_one", .float32, &.{1}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &.{42} } })).mlx_arr.?;
        var r_one = m.mlx_array_new();
        defer _ = m.mlx_array_free(r_one);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad(&r_one, x_one, &ax0, 1, &lo1, 1, &hi1, 1, pv, "reflect", s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(r_one));
        try std.testing.expectEqualSlices(f32, &.{ 42, 42, 42 }, m.mlx_array_data_float32(r_one).?[0..3]);

        // Empty axis with nonzero reflect/symmetric pad is refused.
        var empty_a = m.mlx_array_new();
        defer _ = m.mlx_array_free(empty_a);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&empty_a, &[_]c_int{ 0, 3 }, 2, .float32, s));
        var bad_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(bad_out);
        try std.testing.expect(m.mlx_pad(&bad_out, empty_a, &ax0, 1, &lo1, 1, &hi1, 1, pv, "reflect", s) != 0);
        try std.testing.expect(m.mlx_pad(&bad_out, empty_a, &ax0, 1, &lo1, 1, &hi1, 1, pv, "symmetric", s) != 0);

        // Empty pad_value handle (`mlx_array_new()`) is refused in every mode, matching mlx-c (#1484).
        for ([_][*:0]const u8{ "constant", "edge", "reflect", "symmetric" }) |pm| {
            try std.testing.expect(m.mlx_pad(&bad_out, x1, &ax0, 1, &lo1, 1, &hi1, 1, none, pm, s) != 0);
            try std.testing.expect(m.mlx_pad_symmetric(&bad_out, x1, 1, none, pm, s) != 0);
        }
    }

    // 2. mlx_take_along_axis with bool, float32, float16, and bfloat16 indices (including negative float wrap + broadcast).
    {
        const a2 = (try case.mlxInput("taa_a2", .float32, &.{ 3, 3 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &.{ 10, 11, 12, 20, 21, 22, 30, 31, 32 } } })).mlx_arr.?;

        // bool indices [1, 3] = [true, false, true] along axis 0 -> [20, 11, 22]
        const idx_b = (try case.mlxInput("taa_ib", .bool_, &.{ 1, 3 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = &.{ 1, 0, 1 } } })).mlx_arr.?;
        var out_b = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_b);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_along_axis(&out_b, a2, idx_b, 0, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_b));
        try std.testing.expectEqualSlices(f32, &.{ 20, 11, 22 }, m.mlx_array_data_float32(out_b).?[0..3]);

        // float32 indices [2, 3] including fractional truncation (1.7 -> 1) and negative wrap (-1.0 -> 2).
        const idx_f32 = (try case.mlxInput("taa_if32", .float32, &.{ 2, 3 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &.{ 0.0, 1.7, -1.0, 2.0, 0.2, 1.0 } } })).mlx_arr.?;
        var out_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_f32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_along_axis(&out_f32, a2, idx_f32, 0, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_f32));
        try std.testing.expectEqualSlices(f32, &.{ 10, 21, 32, 30, 11, 22 }, m.mlx_array_data_float32(out_f32).?[0..6]);

        // float16 & bfloat16 indices.
        var idx_f16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(idx_f16);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&idx_f16, idx_f32, .float16, s));
        var out_f16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_f16);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_along_axis(&out_f16, a2, idx_f16, 0, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_f16));
        try std.testing.expectEqualSlices(f32, &.{ 10, 21, 32, 30, 11, 22 }, m.mlx_array_data_float32(out_f16).?[0..6]);

        var idx_bf16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(idx_bf16);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&idx_bf16, idx_f32, .bfloat16, s));
        var out_bf16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_bf16);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_along_axis(&out_bf16, a2, idx_bf16, 0, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_bf16));
        try std.testing.expectEqualSlices(f32, &.{ 10, 21, 32, 30, 11, 22 }, m.mlx_array_data_float32(out_bf16).?[0..6]);
    }

    try case.finish();
}

test "gpu: #1484 signed shiftBytes reversed views, lazy/loaded/f64 slices, and compiled non-contiguous layouts" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const cpu_s = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu_s);

    const H = struct {
        fn expectBytesEqual(a: m.mlx_array, b: m.mlx_array, st: m.mlx_stream) !void {
            try std.testing.expectEqual(m.mlx_array_ndim(a), m.mlx_array_ndim(b));
            try std.testing.expectEqual(m.mlx_array_dtype(a), m.mlx_array_dtype(b));
            const nd = m.mlx_array_ndim(a);
            for (0..nd) |d| {
                try std.testing.expectEqual(m.mlx_array_dim(a, @intCast(d)), m.mlx_array_dim(b, @intCast(d)));
            }
            var ac = m.mlx_array_new();
            defer _ = m.mlx_array_free(ac);
            var bc = m.mlx_array_new();
            defer _ = m.mlx_array_free(bc);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&ac, a, false, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&bc, b, false, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ac));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(bc));
            const nb = m.mlx_array_nbytes(ac);
            try std.testing.expectEqual(nb, m.mlx_array_nbytes(bc));
            if (nb == 0) return;
            const pa: [*]const u8 = @ptrCast(m.mlx_array_data_uint8(ac).?);
            const pb: [*]const u8 = @ptrCast(m.mlx_array_data_uint8(bc).?);
            try std.testing.expectEqualSlices(u8, pa[0..nb], pb[0..nb]);
        }

        fn expectVecEqual(ref: m.mlx_vector_array, got: m.mlx_vector_array, st: m.mlx_stream) !void {
            const n = m.mlx_vector_array_size(ref);
            try std.testing.expectEqual(n, m.mlx_vector_array_size(got));
            for (0..n) |i| {
                var ra = m.mlx_array_new();
                defer _ = m.mlx_array_free(ra);
                var ga = m.mlx_array_new();
                defer _ = m.mlx_array_free(ga);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&ra, ref, i));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&ga, got, i));
                try expectBytesEqual(ra, ga, st);
            }
        }

        fn makeContigCopy(a: m.mlx_array, st: m.mlx_stream) !m.mlx_array {
            var tmp = m.mlx_array_new();
            defer _ = m.mlx_array_free(tmp);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&tmp, a, false, st));
            var out = m.mlx_array_new();
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&out, tmp, st));
            return out;
        }

        fn makeIntArray(vals: []const f32, shape: []const c_int, st: m.mlx_stream) !m.mlx_array {
            const f = test_operands.mlxValues(vals, shape, .float32);
            defer _ = m.mlx_array_free(f);
            var out = m.mlx_array_new();
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&out, f, .int32, st));
            return out;
        }
    };

    // ── Shared base tensors & reversed as_strided views ─────────────────────
    var vals32: [32]f32 = undefined;
    for (&vals32, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 15)) * 0.25 + 0.1;
    const base_2d = test_operands.mlxValues(&vals32, &[_]c_int{ 4, 8 }, .float32);
    defer _ = m.mlx_array_free(base_2d);
    const base_1d = test_operands.mlxValues(vals32[0..8], &[_]c_int{8}, .float32);
    defer _ = m.mlx_array_free(base_1d);
    const base_3d = test_operands.mlxValues(&vals32, &[_]c_int{ 2, 2, 8 }, .float32);
    defer _ = m.mlx_array_free(base_3d);

    const no_arr = m.mlx_array_new();
    defer _ = m.mlx_array_free(no_arr);

    const RevKind = enum { as_strided, neg_step_slice };
    for ([_]RevKind{ .as_strided, .neg_step_slice }) |rev_kind| {
        var rev_2d_ax0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(rev_2d_ax0);
        if (rev_kind == .as_strided) {
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&rev_2d_ax0, base_2d, &[_]c_int{ 4, 8 }, 2, &[_]i64{ -8, 1 }, 2, 24, s));
        } else {
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&rev_2d_ax0, base_2d, &[_]c_int{ 3, 0 }, 2, &[_]c_int{ -5, 8 }, 2, &[_]c_int{ -1, 1 }, 2, s));
            try std.testing.expectEqual(@as(i64, -8), m.arrayTensorForTest(rev_2d_ax0).?.strides[0]);
        }
        const ref_2d_ax0 = try H.makeContigCopy(rev_2d_ax0, s);
        defer _ = m.mlx_array_free(ref_2d_ax0);

        var rev_2d_ax1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(rev_2d_ax1);
        if (rev_kind == .as_strided) {
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&rev_2d_ax1, base_2d, &[_]c_int{ 4, 8 }, 2, &[_]i64{ 8, -1 }, 2, 7, s));
        } else {
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&rev_2d_ax1, base_2d, &[_]c_int{ 0, 7 }, 2, &[_]c_int{ 4, -9 }, 2, &[_]c_int{ 1, -1 }, 2, s));
            try std.testing.expectEqual(@as(i64, -1), m.arrayTensorForTest(rev_2d_ax1).?.strides[1]);
        }
        const ref_2d_ax1 = try H.makeContigCopy(rev_2d_ax1, s);
        defer _ = m.mlx_array_free(ref_2d_ax1);

        var rev_2d_both = m.mlx_array_new();
        defer _ = m.mlx_array_free(rev_2d_both);
        if (rev_kind == .as_strided) {
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&rev_2d_both, base_2d, &[_]c_int{ 4, 8 }, 2, &[_]i64{ -8, -1 }, 2, 31, s));
        } else {
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&rev_2d_both, base_2d, &[_]c_int{ 3, 7 }, 2, &[_]c_int{ -5, -9 }, 2, &[_]c_int{ -1, -1 }, 2, s));
            try std.testing.expectEqual(@as(i64, -8), m.arrayTensorForTest(rev_2d_both).?.strides[0]);
            try std.testing.expectEqual(@as(i64, -1), m.arrayTensorForTest(rev_2d_both).?.strides[1]);
        }
        const ref_2d_both = try H.makeContigCopy(rev_2d_both, s);
        defer _ = m.mlx_array_free(ref_2d_both);

        var rev_1d = m.mlx_array_new();
        defer _ = m.mlx_array_free(rev_1d);
        if (rev_kind == .as_strided) {
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&rev_1d, base_1d, &[_]c_int{8}, 1, &[_]i64{-1}, 1, 7, s));
        } else {
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&rev_1d, base_1d, &[_]c_int{7}, 1, &[_]c_int{-9}, 1, &[_]c_int{-1}, 1, s));
            try std.testing.expectEqual(@as(i64, -1), m.arrayTensorForTest(rev_1d).?.strides[0]);
        }
        const ref_1d = try H.makeContigCopy(rev_1d, s);
        defer _ = m.mlx_array_free(ref_1d);

        var rev_3d_ax0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(rev_3d_ax0);
        if (rev_kind == .as_strided) {
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&rev_3d_ax0, base_3d, &[_]c_int{ 2, 2, 8 }, 3, &[_]i64{ -16, 8, 1 }, 3, 16, s));
        } else {
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&rev_3d_ax0, base_3d, &[_]c_int{ 1, 0, 0 }, 3, &[_]c_int{ -3, 2, 8 }, 3, &[_]c_int{ -1, 1, 1 }, 3, s));
            try std.testing.expectEqual(@as(i64, -16), m.arrayTensorForTest(rev_3d_ax0).?.strides[0]);
        }
        const ref_3d_ax0 = try H.makeContigCopy(rev_3d_ax0, s);
        defer _ = m.mlx_array_free(ref_3d_ax0);

        // ═══════════════════════════════════════════════════════════════════════
        // 1. Reversed views into diff, fftshift/ifftshift, flip, roll, slice, split,
        //    unstack, eager linalg_cross, slice_update_inplace, and chained slices
        // ═══════════════════════════════════════════════════════════════════════
        {
            var r0 = m.mlx_array_new();
            defer _ = m.mlx_array_free(r0);
            var r1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(r1);

            try std.testing.expectEqual(@as(c_int, 0), m.mlx_diff(&r0, ref_1d, 1, 0, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_diff(&r1, rev_1d, 1, 0, s));
            try H.expectBytesEqual(r0, r1, s);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_diff(&r0, ref_2d_ax0, 1, 0, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_diff(&r1, rev_2d_ax0, 1, 0, s));
            try H.expectBytesEqual(r0, r1, s);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_diff(&r0, ref_2d_ax1, 1, 1, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_diff(&r1, rev_2d_ax1, 1, 1, s));
            try H.expectBytesEqual(r0, r1, s);

            const ax0 = [_]c_int{0};
            const ax1 = [_]c_int{1};
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fft_fftshift(&r0, ref_1d, &ax0, 1, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fft_fftshift(&r1, rev_1d, &ax0, 1, s));
            try H.expectBytesEqual(r0, r1, s);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fft_ifftshift(&r0, ref_1d, &ax0, 1, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fft_ifftshift(&r1, rev_1d, &ax0, 1, s));
            try H.expectBytesEqual(r0, r1, s);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fft_fftshift(&r0, ref_2d_ax1, &ax1, 1, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fft_fftshift(&r1, rev_2d_ax1, &ax1, 1, s));
            try H.expectBytesEqual(r0, r1, s);

            try std.testing.expectEqual(@as(c_int, 0), m.mlx_flip(&r0, ref_1d, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_flip(&r1, rev_1d, s));
            try H.expectBytesEqual(r0, r1, s);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_flip(&r0, ref_2d_ax0, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_flip(&r1, rev_2d_ax0, s));
            try H.expectBytesEqual(r0, r1, s);

            const sh2 = [_]c_int{2};
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_roll(&r0, ref_1d, &sh2, 1, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_roll(&r1, rev_1d, &sh2, 1, s));
            try H.expectBytesEqual(r0, r1, s);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_roll_axes(&r0, ref_2d_ax0, &sh2, 1, &ax0, 1, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_roll_axes(&r1, rev_2d_ax0, &sh2, 1, &ax0, 1, s));
            try H.expectBytesEqual(r0, r1, s);

            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&r0, ref_1d, &[_]c_int{2}, 1, &[_]c_int{6}, 1, &[_]c_int{1}, 1, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&r1, rev_1d, &[_]c_int{2}, 1, &[_]c_int{6}, 1, &[_]c_int{1}, 1, s));
            try H.expectBytesEqual(r0, r1, s);

            // Chained slice + elementwise op on negative-stride slice view (verifies sliceViewLayout non-contiguous flag).
            var c0 = m.mlx_array_new();
            defer _ = m.mlx_array_free(c0);
            var c1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(c1);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&c0, r0, &[_]c_int{1}, 1, &[_]c_int{4}, 1, &[_]c_int{1}, 1, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&c1, r1, &[_]c_int{1}, 1, &[_]c_int{4}, 1, &[_]c_int{1}, 1, s));
            try H.expectBytesEqual(c0, c1, s);
            var add0 = m.mlx_array_new();
            defer _ = m.mlx_array_free(add0);
            var add1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(add1);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&add0, c0, c0, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&add1, c1, c1, s));
            try H.expectBytesEqual(add0, add1, s);

            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&r0, ref_1d, &[_]c_int{6}, 1, &[_]c_int{1}, 1, &[_]c_int{-1}, 1, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&r1, rev_1d, &[_]c_int{6}, 1, &[_]c_int{1}, 1, &[_]c_int{-1}, 1, s));
            try H.expectBytesEqual(r0, r1, s);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&r0, ref_2d_ax0, &[_]c_int{ 1, 2 }, 2, &[_]c_int{ 4, 7 }, 2, &[_]c_int{ 1, 1 }, 2, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&r1, rev_2d_ax0, &[_]c_int{ 1, 2 }, 2, &[_]c_int{ 4, 7 }, 2, &[_]c_int{ 1, 1 }, 2, s));
            try H.expectBytesEqual(r0, r1, s);

            var v0 = m.mlx_vector_array_new();
            defer _ = m.mlx_vector_array_free(v0);
            var v1 = m.mlx_vector_array_new();
            defer _ = m.mlx_vector_array_free(v1);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_split(&v0, ref_1d, 2, 0, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_split(&v1, rev_1d, 2, 0, s));
            try H.expectVecEqual(v0, v1, s);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_split_sections(&v0, ref_2d_ax0, &[_]c_int{ 1, 3 }, 2, 0, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_split_sections(&v1, rev_2d_ax0, &[_]c_int{ 1, 3 }, 2, 0, s));
            try H.expectVecEqual(v0, v1, s);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_unstack(&v0, ref_2d_ax0, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_unstack(&v1, rev_2d_ax0, s));
            try H.expectVecEqual(v0, v1, s);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_unstack_axis(&v0, ref_2d_ax1, 1, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_unstack_axis(&v1, rev_2d_ax1, 1, s));
            try H.expectVecEqual(v0, v1, s);

            // mlx_slice_update_inplace on a mutable reversed view (exercises negative out_byte_off -> ot.shiftBytes).
            const mut_base = try H.makeContigCopy(base_1d, s);
            defer _ = m.mlx_array_free(mut_base);
            var mut_rev = m.mlx_array_new();
            defer _ = m.mlx_array_free(mut_rev);
            if (rev_kind == .as_strided) {
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&mut_rev, mut_base, &[_]c_int{8}, 1, &[_]i64{-1}, 1, 7, s));
            } else {
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&mut_rev, mut_base, &[_]c_int{7}, 1, &[_]c_int{-9}, 1, &[_]c_int{-1}, 1, s));
                try std.testing.expectEqual(@as(i64, -1), m.arrayTensorForTest(mut_rev).?.strides[0]);
            }
            const upd4 = test_operands.mlxValues(&[_]f32{ 10.0, 20.0, 30.0, 40.0 }, &[_]c_int{4}, .float32);
            defer _ = m.mlx_array_free(upd4);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&r0, ref_1d, upd4, &[_]c_int{2}, 1, &[_]c_int{6}, 1, &[_]c_int{1}, 1, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(mut_rev, upd4, &[_]c_int{2}, 1, &[_]c_int{6}, 1, &[_]c_int{1}, 1, s));
            try H.expectBytesEqual(r0, mut_rev, s);
            // Verify the underlying base buffer was updated at indices 5, 4, 3, 2.
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(mut_base));
            const mb = m.mlx_array_data_float32(mut_base).?;
            try std.testing.expectEqual(@as(f32, 40.0), mb[2]);
            try std.testing.expectEqual(@as(f32, 30.0), mb[3]);
            try std.testing.expectEqual(@as(f32, 20.0), mb[4]);
            try std.testing.expectEqual(@as(f32, 10.0), mb[5]);
        }

        // ═══════════════════════════════════════════════════════════════════════
        // 2. f64 reversed-view mlx_slice on CPU (.host negative shiftBytes)
        // ═══════════════════════════════════════════════════════════════════════
        {
            var f64_base = m.mlx_array_new();
            defer _ = m.mlx_array_free(f64_base);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&f64_base, base_1d, .float64, cpu_s));
            var f64_rev = m.mlx_array_new();
            defer _ = m.mlx_array_free(f64_rev);
            if (rev_kind == .as_strided) {
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&f64_rev, f64_base, &[_]c_int{8}, 1, &[_]i64{-1}, 1, 7, cpu_s));
            } else {
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&f64_rev, f64_base, &[_]c_int{7}, 1, &[_]c_int{-9}, 1, &[_]c_int{-1}, 1, cpu_s));
                try std.testing.expectEqual(@as(i64, -1), m.arrayTensorForTest(f64_rev).?.strides[0]);
            }
            const f64_ref = try H.makeContigCopy(f64_rev, cpu_s);
            defer _ = m.mlx_array_free(f64_ref);

            var sl_ref = m.mlx_array_new();
            defer _ = m.mlx_array_free(sl_ref);
            var sl_got = m.mlx_array_new();
            defer _ = m.mlx_array_free(sl_got);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&sl_ref, f64_ref, &[_]c_int{2}, 1, &[_]c_int{6}, 1, &[_]c_int{1}, 1, cpu_s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&sl_got, f64_rev, &[_]c_int{2}, 1, &[_]c_int{6}, 1, &[_]c_int{1}, 1, cpu_s));
            try H.expectBytesEqual(sl_ref, sl_got, cpu_s);

            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&sl_ref, f64_ref, &[_]c_int{6}, 1, &[_]c_int{1}, 1, &[_]c_int{-1}, 1, cpu_s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&sl_got, f64_rev, &[_]c_int{6}, 1, &[_]c_int{1}, 1, &[_]c_int{-1}, 1, cpu_s));
            try H.expectBytesEqual(sl_ref, sl_got, cpu_s);
        }

        // ═══════════════════════════════════════════════════════════════════════
        // 3. Lazy (.lazy_init) & loaded (.npy) reversed views into slice/flip/split
        // ═══════════════════════════════════════════════════════════════════════
        {
            const exp_sl = test_operands.mlxValues(&[_]f32{ 5, 4, 3, 2 }, &[_]c_int{4}, .float32);
            defer _ = m.mlx_array_free(exp_sl);
            const exp_flip = test_operands.mlxValues(&[_]f32{ 0, 1, 2, 3, 4, 5, 6, 7 }, &[_]c_int{8}, .float32);
            defer _ = m.mlx_array_free(exp_flip);
            const exp_sp0 = test_operands.mlxValues(&[_]f32{ 7, 6, 5, 4 }, &[_]c_int{4}, .float32);
            defer _ = m.mlx_array_free(exp_sp0);
            const exp_sp1 = test_operands.mlxValues(&[_]f32{ 3, 2, 1, 0 }, &[_]c_int{4}, .float32);
            defer _ = m.mlx_array_free(exp_sp1);

            // 3a. Lazy arange root (NOT eval'd before view chain: signed total_rel_offset = +28 - 8 = +20).
            var lazy_root = m.mlx_array_new();
            defer _ = m.mlx_array_free(lazy_root);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&lazy_root, 0.0, 8.0, 1.0, .float32, s));
            var lazy_rev = m.mlx_array_new();
            defer _ = m.mlx_array_free(lazy_rev);
            if (rev_kind == .as_strided) {
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&lazy_rev, lazy_root, &[_]c_int{8}, 1, &[_]i64{-1}, 1, 7, s));
            } else {
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&lazy_rev, lazy_root, &[_]c_int{7}, 1, &[_]c_int{-9}, 1, &[_]c_int{-1}, 1, s));
            }

            var lazy_sl = m.mlx_array_new();
            defer _ = m.mlx_array_free(lazy_sl);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&lazy_sl, lazy_rev, &[_]c_int{2}, 1, &[_]c_int{6}, 1, &[_]c_int{1}, 1, s));
            var lazy_flip = m.mlx_array_new();
            defer _ = m.mlx_array_free(lazy_flip);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_flip(&lazy_flip, lazy_rev, s));
            var lazy_sp = m.mlx_vector_array_new();
            defer _ = m.mlx_vector_array_free(lazy_sp);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_split(&lazy_sp, lazy_rev, 2, 0, s));

            try H.expectBytesEqual(exp_sl, lazy_sl, s);
            try H.expectBytesEqual(exp_flip, lazy_flip, s);
            const exp_sp_pair = [_]m.mlx_array{ exp_sp0, exp_sp1 };
            const exp_sp_vec = m.mlx_vector_array_new_data(&exp_sp_pair, 2);
            defer _ = m.mlx_vector_array_free(exp_sp_vec);
            try H.expectVecEqual(exp_sp_vec, lazy_sp, s);

            // 3b. Loaded .npy array (mlx_save + mlx_load) with reversed view into slice/flip/split.
            var path_buf: [128]u8 = undefined;
            const npy_slice = try std.fmt.bufPrint(&path_buf, "/tmp/qs_1484_rev_{d}.npy\x00", .{std.c.getpid()});
            const npy_path: [*:0]const u8 = @ptrCast(npy_slice.ptr);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_save(npy_path, exp_flip));
            defer _ = std.c.unlink(npy_path);
            var loaded = m.mlx_array_new();
            defer _ = m.mlx_array_free(loaded);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_load(&loaded, npy_path, s));
            var loaded_rev = m.mlx_array_new();
            defer _ = m.mlx_array_free(loaded_rev);
            if (rev_kind == .as_strided) {
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&loaded_rev, loaded, &[_]c_int{8}, 1, &[_]i64{-1}, 1, 7, s));
            } else {
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&loaded_rev, loaded, &[_]c_int{7}, 1, &[_]c_int{-9}, 1, &[_]c_int{-1}, 1, s));
            }

            var ld_sl = m.mlx_array_new();
            defer _ = m.mlx_array_free(ld_sl);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&ld_sl, loaded_rev, &[_]c_int{2}, 1, &[_]c_int{6}, 1, &[_]c_int{1}, 1, s));
            var ld_flip = m.mlx_array_new();
            defer _ = m.mlx_array_free(ld_flip);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_flip(&ld_flip, loaded_rev, s));
            var ld_sp = m.mlx_vector_array_new();
            defer _ = m.mlx_vector_array_free(ld_sp);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_split(&ld_sp, loaded_rev, 2, 0, s));
            try H.expectBytesEqual(exp_sl, ld_sl, s);
            try H.expectBytesEqual(exp_flip, ld_flip, s);
            try H.expectVecEqual(exp_sp_vec, ld_sp, s);
        }

        // ═══════════════════════════════════════════════════════════════════════
        // 4. Reversed inputs in fast_rms_norm, fast_layer_norm, random_split(_num)
        //    verified against contiguous-copy AND explicit CPU math
        // ═══════════════════════════════════════════════════════════════════════
        {
            const NormCase = struct { x_rev: m.mlx_array, x_ref: m.mlx_array, w_rev: m.mlx_array, w_ref: m.mlx_array, b_rev: m.mlx_array, b_ref: m.mlx_array };
            const norm_cases = [_]NormCase{
                .{ .x_rev = rev_2d_ax0, .x_ref = ref_2d_ax0, .w_rev = base_1d, .w_ref = base_1d, .b_rev = base_1d, .b_ref = base_1d },
                .{ .x_rev = rev_2d_ax1, .x_ref = ref_2d_ax1, .w_rev = base_1d, .w_ref = base_1d, .b_rev = base_1d, .b_ref = base_1d },
                .{ .x_rev = rev_2d_both, .x_ref = ref_2d_both, .w_rev = base_1d, .w_ref = base_1d, .b_rev = base_1d, .b_ref = base_1d },
                .{ .x_rev = base_2d, .x_ref = base_2d, .w_rev = rev_1d, .w_ref = ref_1d, .b_rev = rev_1d, .b_ref = ref_1d },
                .{ .x_rev = rev_2d_ax1, .x_ref = ref_2d_ax1, .w_rev = rev_1d, .w_ref = ref_1d, .b_rev = rev_1d, .b_ref = ref_1d },
                .{ .x_rev = rev_3d_ax0, .x_ref = ref_3d_ax0, .w_rev = base_1d, .w_ref = base_1d, .b_rev = base_1d, .b_ref = base_1d },
            };
            for (norm_cases) |nc| {
                var r_ref = m.mlx_array_new();
                defer _ = m.mlx_array_free(r_ref);
                var r_got = m.mlx_array_new();
                defer _ = m.mlx_array_free(r_got);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&r_ref, nc.x_ref, nc.w_ref, 1e-5, s));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&r_got, nc.x_rev, nc.w_rev, 1e-5, s));
                try H.expectBytesEqual(r_ref, r_got, s);

                var l_ref = m.mlx_array_new();
                defer _ = m.mlx_array_free(l_ref);
                var l_got = m.mlx_array_new();
                defer _ = m.mlx_array_free(l_got);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_layer_norm(&l_ref, nc.x_ref, nc.w_ref, nc.b_ref, 1e-5, s));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_layer_norm(&l_got, nc.x_rev, nc.w_rev, nc.b_rev, 1e-5, s));
                try H.expectBytesEqual(l_ref, l_got, s);
            }

            // Verify fast_layer_norm with reversed x, w, and b against explicit CPU f32 math.
            var l_got = m.mlx_array_new();
            defer _ = m.mlx_array_free(l_got);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_layer_norm(&l_got, rev_2d_ax1, rev_1d, rev_1d, 1e-5, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(l_got));
            const lg = m.mlx_array_data_float32(l_got).?;
            var sum: f64 = 0;
            for (0..8) |c| sum += @as(f64, vals32[7 - c]);
            const mean = sum / 8.0;
            var vsum: f64 = 0;
            for (0..8) |c| {
                const d = @as(f64, vals32[7 - c]) - mean;
                vsum += d * d;
            }
            const inv = 1.0 / @sqrt(vsum / 8.0 + 1e-5);
            for (0..8) |c| {
                const x_c = @as(f64, vals32[7 - c]);
                const exp_val: f32 = @floatCast(((x_c - mean) * inv) * x_c + x_c);
                try std.testing.expectApproxEqAbs(exp_val, lg[c], 1e-4);
            }

            // Reversed random key into random_split & random_split_num vs explicitly swapped key.
            const key_f32 = test_operands.mlxValues(&[_]f32{ @bitCast(@as(u32, 0x1234_5678)), @bitCast(@as(u32, 0x9abc_def0)) }, &[_]c_int{2}, .float32);
            defer _ = m.mlx_array_free(key_f32);
            const swap_f32 = test_operands.mlxValues(&[_]f32{ @bitCast(@as(u32, 0x9abc_def0)), @bitCast(@as(u32, 0x1234_5678)) }, &[_]c_int{2}, .float32);
            defer _ = m.mlx_array_free(swap_f32);
            var k_base = m.mlx_array_new();
            defer _ = m.mlx_array_free(k_base);
            var k_swapped = m.mlx_array_new();
            defer _ = m.mlx_array_free(k_swapped);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_view(&k_base, key_f32, .uint32, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_view(&k_swapped, swap_f32, .uint32, s));
            var k_rev = m.mlx_array_new();
            defer _ = m.mlx_array_free(k_rev);
            if (rev_kind == .as_strided) {
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&k_rev, k_base, &[_]c_int{2}, 1, &[_]i64{-1}, 1, 1, s));
            } else {
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&k_rev, k_base, &[_]c_int{1}, 1, &[_]c_int{-3}, 1, &[_]c_int{-1}, 1, s));
                try std.testing.expectEqual(@as(i64, -1), m.arrayTensorForTest(k_rev).?.strides[0]);
            }

            var sn_ref = m.mlx_array_new();
            defer _ = m.mlx_array_free(sn_ref);
            var sn_got = m.mlx_array_new();
            defer _ = m.mlx_array_free(sn_got);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_split_num(&sn_ref, k_swapped, 3, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_split_num(&sn_got, k_rev, 3, s));
            try H.expectBytesEqual(sn_ref, sn_got, s);

            var s0_ref = m.mlx_array_new();
            defer _ = m.mlx_array_free(s0_ref);
            var s1_ref = m.mlx_array_new();
            defer _ = m.mlx_array_free(s1_ref);
            var s0_got = m.mlx_array_new();
            defer _ = m.mlx_array_free(s0_got);
            var s1_got = m.mlx_array_new();
            defer _ = m.mlx_array_free(s1_got);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_split(&s0_ref, &s1_ref, k_swapped, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_split(&s0_got, &s1_got, k_rev, s));
            try H.expectBytesEqual(s0_ref, s0_got, s);
            try H.expectBytesEqual(s1_ref, s1_got, s);
        }

        // ═══════════════════════════════════════════════════════════════════════
        // 5. Compiled non-contiguous views (det, slogdet, median, cross,
        //    multivariate_normal, randint, truncated_normal) Call 1 & Call 2
        // ═══════════════════════════════════════════════════════════════════════
        const B2Op = enum {
            det_f32,
            det_bf16,
            slogdet_f32,
            slogdet_bf16,
            median,
            cross,
            multivariate_normal,
            randint,
            truncated_normal,
        };
        const B2Payload = struct {
            op: B2Op,
            st: m.mlx_stream,
            key: m.mlx_array,
            extra: m.mlx_array,
        };
        const b2_fn = struct {
            fn call(res: *m.mlx_vector_array, inp: m.mlx_vector_array, raw_p: ?*anyopaque) callconv(.c) c_int {
                const p: *const B2Payload = @ptrCast(@alignCast(raw_p.?));
                var a = m.mlx_array_new();
                defer _ = m.mlx_array_free(a);
                if (m.mlx_vector_array_get(&a, inp, 0) != 0) return -1;
                var o0 = m.mlx_array_new();
                defer _ = m.mlx_array_free(o0);
                var o1 = m.mlx_array_new();
                defer _ = m.mlx_array_free(o1);
                switch (p.op) {
                    .det_f32, .det_bf16 => {
                        if (m.mlx_linalg_det(&o0, a, p.st) != 0) return -1;
                    },
                    .slogdet_f32, .slogdet_bf16 => {
                        if (m.mlx_linalg_slogdet(&o0, &o1, a, p.st) != 0) return -1;
                        const pair = [_]m.mlx_array{ o0, o1 };
                        if (res.ctx != null) _ = m.mlx_vector_array_free(res.*);
                        res.* = m.mlx_vector_array_new_data(&pair, 2);
                        return 0;
                    },
                    .median => {
                        if (m.mlx_median_axis(&o0, a, -1, false, p.st) != 0) return -1;
                    },
                    .cross => {
                        if (m.mlx_linalg_cross(&o0, a, p.extra, -1, p.st) != 0) return -1;
                    },
                    .multivariate_normal => {
                        if (m.mlx_random_multivariate_normal(&o0, p.extra, a, &[_]c_int{2}, 1, .float32, p.key, p.st) != 0) return -1;
                    },
                    .randint => {
                        if (m.mlx_random_randint(&o0, a, p.extra, &[_]c_int{ 2, 4 }, 2, .int32, p.key, p.st) != 0) return -1;
                    },
                    .truncated_normal => {
                        if (m.mlx_random_truncated_normal(&o0, a, p.extra, &[_]c_int{ 2, 4 }, 2, .float32, p.key, p.st) != 0) return -1;
                    },
                }
                if (res.ctx != null) _ = m.mlx_vector_array_free(res.*);
                res.* = m.mlx_vector_array_new_value(o0);
                return 0;
            }
        }.call;

        const runB2 = struct {
            fn check(op: B2Op, inp_arr: m.mlx_array, extra_arr: m.mlx_array, key_arr: m.mlx_array, st: m.mlx_stream) !void {
                var payload = B2Payload{ .op = op, .st = st, .key = key_arr, .extra = extra_arr };
                const eager = m.mlx_closure_new_func_payload(b2_fn, &payload, null);
                defer _ = m.mlx_closure_free(eager);
                var compiled = m.mlx_closure{ .ctx = null };
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&compiled, eager, false));
                defer _ = m.mlx_closure_free(compiled);
                const ins = m.mlx_vector_array_new_value(inp_arr);
                defer _ = m.mlx_vector_array_free(ins);

                var ref_v = m.mlx_vector_array_new();
                defer _ = m.mlx_vector_array_free(ref_v);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&ref_v, eager, ins));

                var c1_v = m.mlx_vector_array_new();
                defer _ = m.mlx_vector_array_free(c1_v);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&c1_v, compiled, ins));
                try H.expectVecEqual(ref_v, c1_v, st);

                var c2_v = m.mlx_vector_array_new();
                defer _ = m.mlx_vector_array_free(c2_v);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&c2_v, compiled, ins));
                try H.expectVecEqual(ref_v, c2_v, st);
            }
        }.check;

        var rand_key = m.mlx_array_new();
        defer _ = m.mlx_array_free(rand_key);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_key(&rand_key, 42));

        const spd_vals = [_]f32{
            4, 1,   0.5, 1,   5, 0.2, 0.5, 0.2, 6,
            3, 0.3, 0.1, 0.3, 4, 0.4, 0.1, 0.4, 5,
        };
        const spd_f32 = test_operands.mlxValues(&spd_vals, &[_]c_int{ 2, 3, 3 }, .float32);
        defer _ = m.mlx_array_free(spd_f32);
        var spd_bf16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(spd_bf16);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&spd_bf16, spd_f32, .bfloat16, s));
        var spd_t = m.mlx_array_new();
        defer _ = m.mlx_array_free(spd_t);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&spd_t, spd_f32, 1, 2, s));
        var spd_bf16_t = m.mlx_array_new();
        defer _ = m.mlx_array_free(spd_bf16_t);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&spd_bf16_t, spd_bf16, 1, 2, s));

        var spd_big_vals: [2 * 4 * 3]f32 = undefined;
        @memset(&spd_big_vals, 0.5);
        for (0..2) |b| for (0..3) |r| for (0..3) |c| {
            spd_big_vals[b * 12 + (r + 1) * 3 + c] = spd_vals[b * 9 + r * 3 + c];
        };
        const spd_big = test_operands.mlxValues(&spd_big_vals, &[_]c_int{ 2, 4, 3 }, .float32);
        defer _ = m.mlx_array_free(spd_big);
        var spd_sl = m.mlx_array_new();
        defer _ = m.mlx_array_free(spd_sl);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&spd_sl, spd_big, &[_]c_int{ 0, 1, 0 }, 3, &[_]c_int{ 2, 4, 3 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        var spd_off = m.mlx_array_new();
        defer _ = m.mlx_array_free(spd_off);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&spd_off, spd_big, &[_]c_int{ 2, 3, 3 }, 3, &[_]i64{ 12, 3, 1 }, 3, 3, s));
        const spd_1 = test_operands.mlxValues(spd_vals[0..9], &[_]c_int{ 1, 3, 3 }, .float32);
        defer _ = m.mlx_array_free(spd_1);
        var spd_bc = m.mlx_array_new();
        defer _ = m.mlx_array_free(spd_bc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_broadcast_to(&spd_bc, spd_1, &[_]c_int{ 2, 3, 3 }, 3, s));

        try runB2(.det_f32, spd_f32, no_arr, rand_key, cpu_s);
        try runB2(.det_f32, spd_t, no_arr, rand_key, cpu_s);
        try runB2(.det_f32, spd_sl, no_arr, rand_key, cpu_s);
        try runB2(.det_f32, spd_off, no_arr, rand_key, cpu_s);
        try runB2(.det_f32, spd_bc, no_arr, rand_key, cpu_s);
        try runB2(.det_bf16, spd_bf16, no_arr, rand_key, cpu_s);
        try runB2(.det_bf16, spd_bf16_t, no_arr, rand_key, cpu_s);

        try runB2(.slogdet_f32, spd_f32, no_arr, rand_key, cpu_s);
        try runB2(.slogdet_f32, spd_t, no_arr, rand_key, cpu_s);
        try runB2(.slogdet_f32, spd_sl, no_arr, rand_key, cpu_s);
        try runB2(.slogdet_f32, spd_off, no_arr, rand_key, cpu_s);
        try runB2(.slogdet_f32, spd_bc, no_arr, rand_key, cpu_s);
        try runB2(.slogdet_bf16, spd_bf16, no_arr, rand_key, cpu_s);
        try runB2(.slogdet_bf16, spd_bf16_t, no_arr, rand_key, cpu_s);

        var base_2d_sl = m.mlx_array_new();
        defer _ = m.mlx_array_free(base_2d_sl);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&base_2d_sl, base_2d, &[_]c_int{ 1, 1 }, 2, &[_]c_int{ 4, 7 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var base_2d_tr = m.mlx_array_new();
        defer _ = m.mlx_array_free(base_2d_tr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&base_2d_tr, base_2d, s));
        try runB2(.median, base_2d, no_arr, rand_key, s);
        try runB2(.median, base_2d_sl, no_arr, rand_key, s);
        try runB2(.median, base_2d_tr, no_arr, rand_key, s);
        try runB2(.median, rev_2d_ax0, no_arr, rand_key, s);
        try runB2(.median, rev_2d_ax1, no_arr, rand_key, s);

        const cross_a = test_operands.mlxValues(vals32[0..12], &[_]c_int{ 4, 3 }, .float32);
        defer _ = m.mlx_array_free(cross_a);
        const cross_b = test_operands.mlxValues(vals32[12..24], &[_]c_int{ 4, 3 }, .float32);
        defer _ = m.mlx_array_free(cross_b);
        var cross_a_rev_ax0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(cross_a_rev_ax0);
        switch (rev_kind) {
            .as_strided => try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&cross_a_rev_ax0, cross_a, &[_]c_int{ 4, 3 }, 2, &[_]i64{ -3, 1 }, 2, 9, s)),
            .neg_step_slice => try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&cross_a_rev_ax0, cross_a, &[_]c_int{ 3, 0 }, 2, &[_]c_int{ -5, 3 }, 2, &[_]c_int{ -1, 1 }, 2, s)),
        }
        var cross_a_rev_ax1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(cross_a_rev_ax1);
        switch (rev_kind) {
            .as_strided => try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&cross_a_rev_ax1, cross_a, &[_]c_int{ 4, 3 }, 2, &[_]i64{ 3, -1 }, 2, 2, s)),
            .neg_step_slice => try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&cross_a_rev_ax1, cross_a, &[_]c_int{ 0, 2 }, 2, &[_]c_int{ 4, -4 }, 2, &[_]c_int{ 1, -1 }, 2, s)),
        }
        try runB2(.cross, cross_a, cross_b, rand_key, s);
        try runB2(.cross, cross_a_rev_ax0, cross_b, rand_key, s);
        try runB2(.cross, cross_a_rev_ax1, cross_b, rand_key, s);

        const mvn_mean = test_operands.mlxValues(&[_]f32{ 0.1, -0.2, 0.3 }, &[_]c_int{3}, .float32);
        defer _ = m.mlx_array_free(mvn_mean);
        const mvn_cov = test_operands.mlxValues(spd_vals[0..9], &[_]c_int{ 3, 3 }, .float32);
        defer _ = m.mlx_array_free(mvn_cov);
        var mvn_cov_t = m.mlx_array_new();
        defer _ = m.mlx_array_free(mvn_cov_t);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&mvn_cov_t, mvn_cov, s));
        try runB2(.multivariate_normal, mvn_cov, mvn_mean, rand_key, cpu_s);
        try runB2(.multivariate_normal, mvn_cov_t, mvn_mean, rand_key, cpu_s);

        const ri_lo = try H.makeIntArray(&[_]f32{0}, &.{}, s);
        defer _ = m.mlx_array_free(ri_lo);
        const ri_hi = try H.makeIntArray(&[_]f32{10}, &.{}, s);
        defer _ = m.mlx_array_free(ri_hi);
        const ri_lo_arr = try H.makeIntArray(&[_]f32{ 0, 1, 2, 3 }, &[_]c_int{ 1, 4 }, s);
        defer _ = m.mlx_array_free(ri_lo_arr);
        const ri_hi_arr = try H.makeIntArray(&[_]f32{ 10, 11, 12, 13 }, &[_]c_int{ 1, 4 }, s);
        defer _ = m.mlx_array_free(ri_hi_arr);
        var ri_lo_rev = m.mlx_array_new();
        defer _ = m.mlx_array_free(ri_lo_rev);
        switch (rev_kind) {
            .as_strided => try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&ri_lo_rev, ri_lo_arr, &[_]c_int{ 1, 4 }, 2, &[_]i64{ 4, -1 }, 2, 3, s)),
            .neg_step_slice => try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&ri_lo_rev, ri_lo_arr, &[_]c_int{ 0, 3 }, 2, &[_]c_int{ 1, -5 }, 2, &[_]c_int{ 1, -1 }, 2, s)),
        }
        var ri_lo_bc = m.mlx_array_new();
        defer _ = m.mlx_array_free(ri_lo_bc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_broadcast_to(&ri_lo_bc, ri_lo_arr, &[_]c_int{ 2, 4 }, 2, s));
        try runB2(.randint, ri_lo, ri_hi, rand_key, s);
        try runB2(.randint, ri_lo_arr, ri_hi_arr, rand_key, s);
        try runB2(.randint, ri_lo_rev, ri_hi_arr, rand_key, s);
        try runB2(.randint, ri_lo_bc, ri_hi_arr, rand_key, s);

        const tn_lo = test_operands.mlxValues(&[_]f32{-1.0}, &.{}, .float32);
        defer _ = m.mlx_array_free(tn_lo);
        const tn_hi = test_operands.mlxValues(&[_]f32{1.0}, &.{}, .float32);
        defer _ = m.mlx_array_free(tn_hi);
        const tn_lo_arr = test_operands.mlxValues(&[_]f32{ -1.0, -0.8, -0.6, -0.4 }, &[_]c_int{ 1, 4 }, .float32);
        defer _ = m.mlx_array_free(tn_lo_arr);
        const tn_hi_arr = test_operands.mlxValues(&[_]f32{ 1.0, 0.8, 0.6, 0.4 }, &[_]c_int{ 1, 4 }, .float32);
        defer _ = m.mlx_array_free(tn_hi_arr);
        var tn_lo_rev = m.mlx_array_new();
        defer _ = m.mlx_array_free(tn_lo_rev);
        switch (rev_kind) {
            .as_strided => try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&tn_lo_rev, tn_lo_arr, &[_]c_int{ 1, 4 }, 2, &[_]i64{ 4, -1 }, 2, 3, s)),
            .neg_step_slice => try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&tn_lo_rev, tn_lo_arr, &[_]c_int{ 0, 3 }, 2, &[_]c_int{ 1, -5 }, 2, &[_]c_int{ 1, -1 }, 2, s)),
        }
        var tn_lo_bc = m.mlx_array_new();
        defer _ = m.mlx_array_free(tn_lo_bc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_broadcast_to(&tn_lo_bc, tn_lo_arr, &[_]c_int{ 2, 4 }, 2, s));
        try runB2(.truncated_normal, tn_lo, tn_hi, rand_key, s);
        try runB2(.truncated_normal, tn_lo_arr, tn_hi_arr, rand_key, s);
        try runB2(.truncated_normal, tn_lo_rev, tn_hi_arr, rand_key, s);
        try runB2(.truncated_normal, tn_lo_bc, tn_hi_arr, rand_key, s);
    }
}

test "gpu: #1494 compiled multi-op elementwise layout matches Stock MLX compiled_check_contiguity" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1. Exact glayout.softmax.transposed.compiled case (6x4 f32 seed 11 transposed to 4x6):
    //    Stock MLX fuses subtract(x.T, max[1,1]) + exp into a row-contiguous Compiled output
    //    (because max has ndim=2 != 0 and shape [1,1] != [4,6]), so sum runs in row-major order
    //    (elem[0] == 0x3bc308ec, matching mlx_softmax on a row-contiguous copy, while direct
    //    preserves col-contiguous and gives 0x3bc308ed).
    var sm_base_vals: [24]f32 = undefined;
    for (0..24) |i| {
        const iv: i64 = @intCast(i);
        const num: i64 = @mod(iv * 11 + 13, 97) - 48;
        sm_base_vals[i] = @as(f32, @floatFromInt(num)) / 24.0;
    }
    const sm_base = test_operands.mlxValues(&sm_base_vals, &[_]c_int{ 6, 4 }, .float32);
    defer _ = m.mlx_array_free(sm_base);
    var sm_t = m.mlx_array_new();
    defer _ = m.mlx_array_free(sm_t);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&sm_t, sm_base, s));
    var sm_row = m.mlx_array_new();
    defer _ = m.mlx_array_free(sm_row);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&sm_row, sm_t, false, s));

    var y_direct = m.mlx_array_new();
    defer _ = m.mlx_array_free(y_direct);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_softmax(&y_direct, sm_t, false, s));
    var y_row = m.mlx_array_new();
    defer _ = m.mlx_array_free(y_row);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_softmax(&y_row, sm_row, false, s));

    const sm_fn = struct {
        fn call(res: *m.mlx_vector_array, inp: m.mlx_vector_array, raw_p: ?*anyopaque) callconv(.c) c_int {
            const st: *const m.mlx_stream = @ptrCast(@alignCast(raw_p.?));
            var a = m.mlx_array_new();
            defer _ = m.mlx_array_free(a);
            if (m.mlx_vector_array_get(&a, inp, 0) != 0) return -1;
            var o = m.mlx_array_new();
            defer _ = m.mlx_array_free(o);
            if (m.mlx_softmax(&o, a, false, st.*) != 0) return -1;
            if (res.ctx != null) _ = m.mlx_vector_array_free(res.*);
            res.* = m.mlx_vector_array_new_value(o);
            return 0;
        }
    }.call;
    var st_copy = s;
    const eager_sm = m.mlx_closure_new_func_payload(sm_fn, &st_copy, null);
    defer _ = m.mlx_closure_free(eager_sm);
    var comp_sm = m.mlx_closure{ .ctx = null };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp_sm, eager_sm, false));
    defer _ = m.mlx_closure_free(comp_sm);
    const ins_sm = m.mlx_vector_array_new_value(sm_t);
    defer _ = m.mlx_vector_array_free(ins_sm);

    for (0..2) |_| {
        var comp_v = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(comp_v);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&comp_v, comp_sm, ins_sm));
        var y_comp = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_comp);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&y_comp, comp_v, 0));
        var yc_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(yc_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&yc_c, y_comp, false, s));
        var yr_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(yr_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&yr_c, y_row, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(yc_c));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(yr_c));
        const gp = m.mlx_array_data_uint8(yc_c).?;
        const rp = m.mlx_array_data_uint8(yr_c).?;
        try std.testing.expectEqualSlices(u8, rp[0..96], gp[0..96]);
        try std.testing.expectEqual(@as(u32, 0x3bc308ec), @as(u32, @bitCast(m.mlx_array_data_float32(yc_c).?[0])));
    }

    // 2. Pure single-input unary chain exp(sin(x.T)) preserves col-contiguous layout (strides=[1,4])
    //    matching Stock MLX compiled_check_contiguity (non_scalar == 1 and all_contig == true),
    //    while 2-leaf chain exp(x.T - bias[1,1]) switches to row-contiguous (strides=[6,1]) on
    //    BOTH Call 1 (trace) and Call 2 (cached replay).
    const unary_chain_fn = struct {
        fn call(res: *m.mlx_vector_array, inp: m.mlx_vector_array, raw_p: ?*anyopaque) callconv(.c) c_int {
            const st: *const m.mlx_stream = @ptrCast(@alignCast(raw_p.?));
            var a = m.mlx_array_new();
            defer _ = m.mlx_array_free(a);
            if (m.mlx_vector_array_get(&a, inp, 0) != 0) return -1;
            var t0 = m.mlx_array_new();
            defer _ = m.mlx_array_free(t0);
            var t1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(t1);
            if (m.mlx_sin(&t0, a, st.*) != 0) return -1;
            if (m.mlx_exp(&t1, t0, st.*) != 0) return -1;
            if (res.ctx != null) _ = m.mlx_vector_array_free(res.*);
            res.* = m.mlx_vector_array_new_value(t1);
            return 0;
        }
    }.call;
    const eager_u = m.mlx_closure_new_func_payload(unary_chain_fn, &st_copy, null);
    defer _ = m.mlx_closure_free(eager_u);
    var comp_u = m.mlx_closure{ .ctx = null };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp_u, eager_u, false));
    defer _ = m.mlx_closure_free(comp_u);
    for (0..2) |_| {
        var uv = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(uv);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&uv, comp_u, ins_sm));
        var uo = m.mlx_array_new();
        defer _ = m.mlx_array_free(uo);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&uo, uv, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(uo));
        const st_ptr = m.mlx_array_strides(uo);
        try std.testing.expectEqual(@as(usize, 1), st_ptr[0]);
        try std.testing.expectEqual(@as(usize, 4), st_ptr[1]);
    }

    const bcast_chain_fn = struct {
        fn call(res: *m.mlx_vector_array, inp: m.mlx_vector_array, raw_p: ?*anyopaque) callconv(.c) c_int {
            const st: *const m.mlx_stream = @ptrCast(@alignCast(raw_p.?));
            var a = m.mlx_array_new();
            defer _ = m.mlx_array_free(a);
            var b = m.mlx_array_new();
            defer _ = m.mlx_array_free(b);
            if (m.mlx_vector_array_get(&a, inp, 0) != 0) return -1;
            if (m.mlx_vector_array_get(&b, inp, 1) != 0) return -1;
            var t0 = m.mlx_array_new();
            defer _ = m.mlx_array_free(t0);
            var t1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(t1);
            if (m.mlx_subtract(&t0, a, b, st.*) != 0) return -1;
            if (m.mlx_exp(&t1, t0, st.*) != 0) return -1;
            if (res.ctx != null) _ = m.mlx_vector_array_free(res.*);
            res.* = m.mlx_vector_array_new_value(t1);
            return 0;
        }
    }.call;
    const bias_1x1 = test_operands.mlxValues(&[_]f32{0.5}, &[_]c_int{ 1, 1 }, .float32);
    defer _ = m.mlx_array_free(bias_1x1);
    const eager_b = m.mlx_closure_new_func_payload(bcast_chain_fn, &st_copy, null);
    defer _ = m.mlx_closure_free(eager_b);
    var comp_b = m.mlx_closure{ .ctx = null };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp_b, eager_b, false));
    defer _ = m.mlx_closure_free(comp_b);
    const pair_in = [_]m.mlx_array{ sm_t, bias_1x1 };
    const ins_b = m.mlx_vector_array_new_data(&pair_in, 2);
    defer _ = m.mlx_vector_array_free(ins_b);
    for (0..2) |_| {
        var bv = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(bv);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&bv, comp_b, ins_b));
        var bo = m.mlx_array_new();
        defer _ = m.mlx_array_free(bo);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&bo, bv, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(bo));
        const st_ptr = m.mlx_array_strides(bo);
        try std.testing.expectEqual(@as(usize, 6), st_ptr[0]);
        try std.testing.expectEqual(@as(usize, 1), st_ptr[1]);
    }
}

test "gpu: #1441 copy, compare, logical, and reduce preserve Stock MLX layout on transposed/broadcast/reversed inputs" {
    const m = qs.mlx;
    const s = m.gpuStream();

    // 1. Transposed [4, 6] from [6, 4]: mlx_copy keeps strides [1, 4], mlx_sum matches contiguous sum.
    var raw_vals: [24]f32 = undefined;
    for (&raw_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 10)) * 0.25;
    const base = test_operands.mlxValues(&raw_vals, &[_]c_int{ 6, 4 }, .float32);
    defer _ = m.mlx_array_free(base);

    var trans = m.mlx_array_new();
    defer _ = m.mlx_array_free(trans);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&trans, base, s));

    var cp_trans = m.mlx_array_new();
    defer _ = m.mlx_array_free(cp_trans);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&cp_trans, trans, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(cp_trans));
    const ts = m.mlx_array_strides(cp_trans);
    try std.testing.expectEqual(@as(usize, 1), ts[0]);
    try std.testing.expectEqual(@as(usize, 4), ts[1]);

    // 2. Broadcast [1, 4] -> [3, 4]: mlx_copy keeps stride-0 [0, 1], mlx_sum matches 3x base sum.
    const row4 = test_operands.mlxValues(&[_]f32{ 1.0, 2.0, 3.0, 4.0 }, &[_]c_int{ 1, 4 }, .float32);
    defer _ = m.mlx_array_free(row4);
    var bcast = m.mlx_array_new();
    defer _ = m.mlx_array_free(bcast);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_broadcast_to(&bcast, row4, &[_]c_int{ 3, 4 }, 2, s));

    var cp_bcast = m.mlx_array_new();
    defer _ = m.mlx_array_free(cp_bcast);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&cp_bcast, bcast, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(cp_bcast));
    const bs = m.mlx_array_strides(cp_bcast);
    try std.testing.expectEqual(@as(usize, 0), bs[0]);
    try std.testing.expectEqual(@as(usize, 1), bs[1]);

    var sum_bcast = m.mlx_array_new();
    defer _ = m.mlx_array_free(sum_bcast);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_sum(&sum_bcast, cp_bcast, false, s));
    var sum_bcast_val: f32 = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_float32(&sum_bcast_val, sum_bcast));
    try std.testing.expectEqual(@as(f32, 30.0), sum_bcast_val);

    // 3. Reversed [6, 4]: mlx_copy produces row-contiguous [4, 1], mlx_sum matches base sum.
    var rev = m.mlx_array_new();
    defer _ = m.mlx_array_free(rev);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&rev, base, &[_]c_int{ 5, 3 }, 2, &[_]c_int{ -7, -5 }, 2, &[_]c_int{ -1, -1 }, 2, s));
    var cp_rev = m.mlx_array_new();
    defer _ = m.mlx_array_free(cp_rev);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&cp_rev, rev, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(cp_rev));
    const rs = m.mlx_array_strides(cp_rev);
    try std.testing.expectEqual(@as(usize, 4), rs[0]);
    try std.testing.expectEqual(@as(usize, 1), rs[1]);

    var sum_rev = m.mlx_array_new();
    defer _ = m.mlx_array_free(sum_rev);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_sum(&sum_rev, cp_rev, false, s));
    var sum_base = m.mlx_array_new();
    defer _ = m.mlx_array_free(sum_base);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_sum(&sum_base, base, false, s));
    var v_rev: f32 = 0;
    var v_base: f32 = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_float32(&v_rev, sum_rev));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_float32(&v_base, sum_base));
    try std.testing.expectEqual(v_base, v_rev);

    // 4. Compare & logical on broadcast input followed by sum.
    const thr = test_operands.mlxValues(&[_]f32{ 2.0, 2.0, 2.0, 2.0 }, &[_]c_int{ 1, 4 }, .float32);
    defer _ = m.mlx_array_free(thr);
    var thr_b = m.mlx_array_new();
    defer _ = m.mlx_array_free(thr_b);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_broadcast_to(&thr_b, thr, &[_]c_int{ 3, 4 }, 2, s));
    var gt = m.mlx_array_new();
    defer _ = m.mlx_array_free(gt);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_greater(&gt, bcast, thr_b, s));
    var gt_sum = m.mlx_array_new();
    defer _ = m.mlx_array_free(gt_sum);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_sum(&gt_sum, gt, false, s));
    var gt_cnt: i32 = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_int32(&gt_cnt, gt_sum));
    try std.testing.expectEqual(@as(i32, 6), gt_cnt);

    // 5. Out-of-range tril/triu and empty-axes constant pad on transposed input must return row-contiguous
    //    (matching Stock MLX where tril/triu is a General where and Pad allocates a row-contiguous output).
    const n64x96: usize = 64 * 96;
    const vals64 = try std.testing.allocator.alloc(f32, n64x96);
    defer std.testing.allocator.free(vals64);
    for (vals64, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.13 + 0.5);
    const x64 = test_operands.mlxValues(vals64, &[_]c_int{ 64, 96 }, .float32);
    defer _ = m.mlx_array_free(x64);
    var x64_t = m.mlx_array_new();
    defer _ = m.mlx_array_free(x64_t);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&x64_t, x64, s));
    var x64_tc = m.mlx_array_new();
    defer _ = m.mlx_array_free(x64_tc);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&x64_tc, x64_t, false, s));
    var sum_ref = m.mlx_array_new();
    defer _ = m.mlx_array_free(sum_ref);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_sum(&sum_ref, x64_tc, false, s));
    var ref_f: f32 = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_float32(&ref_f, sum_ref));

    var out_tril = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_tril);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_tril(&out_tril, x64_t, 1000, s));
    var out_triu = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_triu);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_triu(&out_triu, x64_t, -1000, s));
    const pad_zero = test_operands.mlxValues(&[_]f32{0.0}, &[_]c_int{}, .float32);
    defer _ = m.mlx_array_free(pad_zero);
    var out_pad = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_pad);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad(&out_pad, x64_t, null, 0, null, 0, null, 0, pad_zero, "constant", s));

    for ([_]m.mlx_array{ out_tril, out_triu, out_pad }) |arr| {
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(arr));
        const st = m.mlx_array_strides(arr);
        try std.testing.expectEqual(@as(usize, 64), st[0]);
        try std.testing.expectEqual(@as(usize, 1), st[1]);
        var arr_sum = m.mlx_array_new();
        defer _ = m.mlx_array_free(arr_sum);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sum(&arr_sum, arr, false, s));
        var got_f: f32 = 0;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_float32(&got_f, arr_sum));
        try std.testing.expectEqual(@as(u32, @bitCast(ref_f)), @as(u32, @bitCast(got_f)));
    }
}

test "gpu: complex64 sign on a CPU stream divides as stock's x / simd::abs(x) does (#1484)" {
    const m = qs.mlx;
    const cpu = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu);
    const in = [_]f32{ 0.5, -0.25, -0.4, 0.3, 0.6, 0.2, -0.25, -0.5, 1.25, -0.75, -0.75, 0.5, 0.0, 0.0 };
    const x = test_operands.mlxValues(&in, &.{7}, .complex64);
    defer _ = m.mlx_array_free(x);
    var y = m.mlx_array_new();
    defer _ = m.mlx_array_free(y);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_sign(&y, x, cpu));
    var bits = m.mlx_array_new();
    defer _ = m.mlx_array_free(bits);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_view(&bits, y, .uint32, cpu));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(bits));
    const got = m.mlx_array_data_uint32(bits) orelse return error.NullData;
    // MLX 0.33.0 on a CPU stream. A division of each part by the length gives 0x3ea1e89b for the third value.
    try std.testing.expectEqualSlices(u32, &.{ 0x3f72dce9, 0x3ea1e89c }, got[4..6]);
    try std.testing.expectEqualSlices(u32, &.{ 0, 0 }, got[12..14]);
}

test "gpu: an operation with nothing to do gives its input, with the input's strides (#1484)" {
    const m = qs.mlx;
    const gpu = m.gpuStream();
    const cpu = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu);
    const n = 7 * 33 * 40;
    var vals: [n]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 23 + 13) % 97)) - 48)) / 24.0;
    const base = test_operands.mlxValues(&vals, &.{ 7, 33, 40 }, .float32);
    defer _ = m.mlx_array_free(base);
    const zero = test_operands.mlxValues(&.{0.0}, &.{}, .float32);
    defer _ = m.mlx_array_free(zero);
    const strides = [_]usize{ 1, 40, 1320 };
    const dims = [_]c_int{ 40, 33, 7 };

    // `edge_pad` and `reflect_pad` (ops.cpp) write `a` over all of the output, and that slice_update is `a`.
    for ([_]m.mlx_dtype{ .float32, .int32, .complex64, .float64 }) |dt| {
        const s = if (dt == .float64) cpu else gpu;
        var cast = m.mlx_array_new();
        defer _ = m.mlx_array_free(cast);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&cast, base, dt, s));
        var x = m.mlx_array_new();
        defer _ = m.mlx_array_free(x);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&x, cast, s));
        for ([_][*:0]const u8{ "edge", "reflect", "symmetric" }) |mode| {
            for ([_]usize{ 0, 1, 3 }) |axes| {
                const ax = [_]c_int{ 0, 1, 2 };
                const none = [_]c_int{ 0, 0, 0 };
                var y = m.mlx_array_new();
                defer _ = m.mlx_array_free(y);
                // MLX refuses float64 on the GPU only when a primitive runs, and none does here.
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad(&y, x, &ax, axes, &none, axes, &none, axes, zero, mode, gpu));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y));
                try expectLayout(y, &dims, &strides);
                if (dt != .float32) continue;
                var sum = m.mlx_array_new();
                defer _ = m.mlx_array_free(sum);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_sum(&sum, y, false, gpu));
                var v: f32 = 0;
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_float32(&v, sum));
                // MLX 0.33.0; the sum over a row-major copy is 0x3eeaad00.
                try std.testing.expectEqual(@as(u32, 0x3eeaabac), @as(u32, @bitCast(v)));
            }
        }
        // Constant mode is always a Pad primitive, whose output is row-major.
        var c = m.mlx_array_new();
        defer _ = m.mlx_array_free(c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad(&c, x, null, 0, null, 0, null, 0, zero, "constant", s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(c));
        try expectLayout(c, &dims, &.{ 231, 7, 1 });

        // The other operations that return `a` (or `arrays[0]`) in ops.cpp.
        const Op = enum { sum, prod, min, max, softmax, nan_to_num, roll, flip, tile, repeat, concatenate, diff, reshape, broadcast_to, flatten, view, conjugate };
        for (std.enums.values(Op)) |op| {
            if (op == .conjugate and dt == .complex64) continue;
            if (op == .nan_to_num and dt != .int32) continue;
            if (op == .diff and (dt == .complex64 or dt == .float64)) continue;
            errdefer std.debug.print("{s} {s}\n", .{ @tagName(op), @tagName(dt) });
            var y = m.mlx_array_new();
            defer _ = m.mlx_array_free(y);
            const one = [_]c_int{ 1, 1, 1 };
            const rc = switch (op) {
                .sum => m.mlx_sum_axes(&y, x, null, 0, false, s),
                .prod => m.mlx_prod_axes(&y, x, null, 0, false, s),
                .min => m.mlx_min_axes(&y, x, null, 0, false, s),
                .max => m.mlx_max_axes(&y, x, null, 0, false, s),
                .softmax => m.mlx_softmax_axes(&y, x, null, 0, false, s),
                .nan_to_num => m.mlx_nan_to_num(&y, x, 0.0, .{ .value = 0, .has_value = false }, .{ .value = 0, .has_value = false }, s),
                .roll => m.mlx_roll_axes(&y, x, null, 0, null, 0, s),
                .flip => m.mlx_flip_axes(&y, x, null, 0, s),
                .tile => m.mlx_tile(&y, x, &one, 3, s),
                .repeat => m.mlx_repeat_axis(&y, x, 1, 1, s),
                .concatenate => blk: {
                    const list = m.mlx_vector_array_new_value(x);
                    defer _ = m.mlx_vector_array_free(list);
                    break :blk m.mlx_concatenate_axis(&y, list, 0, s);
                },
                .diff => m.mlx_diff(&y, x, 0, 0, s),
                .reshape => m.mlx_reshape(&y, x, &dims, 3, s),
                .broadcast_to => m.mlx_broadcast_to(&y, x, &dims, 3, s),
                .flatten => m.mlx_flatten(&y, x, 1, 1, s),
                .view => m.mlx_view(&y, x, dt, s),
                .conjugate => m.mlx_conjugate(&y, x, s),
            };
            try std.testing.expectEqual(@as(c_int, 0), rc);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y));
            try std.testing.expectEqual(dt, m.mlx_array_dtype(y));
            try expectLayout(y, &dims, &strides);
        }
    }
}

test "gpu: #1441 where keeps a transposed layout; slice_update over the whole array is the update itself (ops.cpp:910-913)" {
    const m = qs.mlx;
    const s = m.gpuStream();

    var raw_vals: [24]f32 = undefined;
    for (&raw_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 10)) * 0.25;
    const base = test_operands.mlxValues(&raw_vals, &[_]c_int{ 6, 4 }, .float32);
    defer _ = m.mlx_array_free(base);
    var trans = m.mlx_array_new();
    defer _ = m.mlx_array_free(trans);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&trans, base, s));

    // 1. where(trans > 0, trans, -trans): all three operands share the transposed strides [1, 4], so
    //    the result keeps them (set_ternary_op_output_data).
    {
        const zero = test_operands.mlxValues(&[_]f32{0.0}, &[_]c_int{1}, .float32);
        defer _ = m.mlx_array_free(zero);
        var cond = m.mlx_array_new();
        defer _ = m.mlx_array_free(cond);
        var neg_t = m.mlx_array_new();
        defer _ = m.mlx_array_free(neg_t);
        var w = m.mlx_array_new();
        defer _ = m.mlx_array_free(w);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_greater(&cond, trans, zero, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_negative(&neg_t, trans, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_where(&w, cond, trans, neg_t, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(w));
        try expectLayout(w, &[_]c_int{ 4, 6 }, &[_]usize{ 1, 4 });
    }

    // 2. slice_update over all of a pooled row-major [4, 6] source with a transposed update: the result has the
    //    update's strides and values, and assigning it back to the source handle does not write in place.
    var src_vals: [24]f32 = undefined;
    for (&src_vals, 0..) |*v, i| v.* = 100.0 + @as(f32, @floatFromInt(i));
    {
        const src_init = test_operands.mlxValues(&src_vals, &[_]c_int{ 4, 6 }, .float32);
        defer _ = m.mlx_array_free(src_init);
        var src = m.mlx_array_new();
        defer _ = m.mlx_array_free(src);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&src, src_init, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(src));
        const st = [_]c_int{ 0, 0 };
        const sp = [_]c_int{ 4, 6 };
        const sd = [_]c_int{ 1, 1 };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&src, src, trans, &st, 2, &sp, 2, &sd, 2, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(src));
        try expectLayout(src, &[_]c_int{ 4, 6 }, &[_]usize{ 1, 4 });
        var eq = m.mlx_array_new();
        defer _ = m.mlx_array_free(eq);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_equal(&eq, src, trans, false, s));
        var same = false;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_bool(&same, eq));
        try std.testing.expect(same);
    }

    // 3. A step larger than a size-1 axis still covers it (normalize_slice), so the result is the update
    //    too: [1, 4, 6] with the update's strides [_, 1, 4], not a row-major copy.
    {
        const src = test_operands.mlxValues(&src_vals, &[_]c_int{ 1, 4, 6 }, .float32);
        defer _ = m.mlx_array_free(src);
        var upd3 = m.mlx_array_new();
        defer _ = m.mlx_array_free(upd3);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_expand_dims(&upd3, trans, 0, s));
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&out, src, upd3, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, 4, 6 }, 3, &[_]c_int{ 3, 1, 1 }, 3, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        const os = m.mlx_array_strides(out);
        try std.testing.expectEqual(@as(usize, 1), os[1]);
        try std.testing.expectEqual(@as(usize, 4), os[2]);
    }

    // 4. A negative step is never "the whole array" in MLX: the result is a SliceUpdate on a copy of the
    //    row-major source, so it is row-major and holds the update reversed along axis 0.
    {
        const src = test_operands.mlxValues(&src_vals, &[_]c_int{ 4, 6 }, .float32);
        defer _ = m.mlx_array_free(src);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&out, src, trans, &[_]c_int{ -1, 0 }, 2, &[_]c_int{ -5, 6 }, 2, &[_]c_int{ -1, 1 }, 2, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try expectLayout(out, &[_]c_int{ 4, 6 }, &[_]usize{ 6, 1 });
        const got = m.mlx_array_data_float32(out) orelse return error.NullData;
        // trans[i][j] = base[j][i] = raw_vals[j * 4 + i]; out[3 - i][j] = trans[i][j].
        for (0..4) |i| for (0..6) |j| {
            try std.testing.expectEqual(raw_vals[j * 4 + i], got[(3 - i) * 6 + j]);
        };
    }

    // 5. 0-d mlx_slice_update matches Stock ops.cpp:910-913 (`broadcast_to(astype(update), {})`):
    //    accepts null/0 slice specs, casts update to src dtype, preserves aliasing safety, and
    //    refuses higher-rank updates or mismatched slice length.
    {
        const s0_init = test_operands.mlxValues(&[_]f32{1.5}, &.{}, .float32);
        defer _ = m.mlx_array_free(s0_init);
        const u0_f = test_operands.mlxValues(&[_]f32{-2.25}, &.{}, .float32);
        defer _ = m.mlx_array_free(u0_f);
        const u0_seven = test_operands.mlxValues(&[_]f32{7.0}, &.{}, .float32);
        defer _ = m.mlx_array_free(u0_seven);
        var u0_i32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(u0_i32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&u0_i32, u0_seven, .int32, s));

        // 5a. Same dtype, null/0 slice pointers.
        var out0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&out0, s0_init, u0_f, null, 0, null, 0, null, 0, s));
        try std.testing.expectEqual(@as(usize, 0), m.mlx_array_ndim(out0));
        var v0: f32 = 0;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_float32(&v0, out0));
        try std.testing.expectEqual(@as(f32, -2.25), v0);

        // 5b. Cross-dtype cast (int32 -> float32) on a pooled 0-d src assigned back to itself.
        var pooled0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(pooled0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&pooled0, s0_init, s));
        var alias0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(alias0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_set(&alias0, pooled0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&pooled0, pooled0, u0_i32, null, 0, null, 0, null, 0, s));
        try std.testing.expectEqual(@as(usize, 0), m.mlx_array_ndim(pooled0));
        try std.testing.expectEqual(m.mlx_dtype.float32, m.mlx_array_dtype(pooled0));
        var v_cast: f32 = 0;
        var v_alias: f32 = 0;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_float32(&v_cast, pooled0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_float32(&v_alias, alias0));
        try std.testing.expectEqual(@as(f32, 7.0), v_cast);
        try std.testing.expectEqual(@as(f32, 1.5), v_alias);

        // 5c. Refusals: 1-d [1] update into 0-d src, and non-zero slice index count on 0-d src.
        const upd1d = test_operands.mlxValues(&[_]f32{7.0}, &[_]c_int{1}, .float32);
        defer _ = m.mlx_array_free(upd1d);
        var bad = m.mlx_array_new();
        defer _ = m.mlx_array_free(bad);
        var err_buf: [512]u8 = undefined;
        try std.testing.expect(m.mlx_slice_update(&bad, s0_init, upd1d, null, 0, null, 0, null, 0, s) != 0);
        _ = m.takeError(&err_buf);
        const z1 = [_]c_int{0};
        const o1 = [_]c_int{1};
        try std.testing.expect(m.mlx_slice_update(&bad, s0_init, u0_f, &z1, 1, &o1, 1, &o1, 1, s) != 0);
        _ = m.takeError(&err_buf);
    }
}

test "gpu: #1369 part3 Class A compiled same-dtype astype/stop_gradient on lazy inputs and empty views" {
    const m = qs.mlx;
    const s = m.gpuStream();

    const Helpers = struct {
        fn closureAstypeLazyTake(res: *m.mlx_vector_array, args: m.mlx_vector_array, _: ?*anyopaque) callconv(.c) c_int {
            const st = m.gpuStream();
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            if (m.mlx_vector_array_get(&x, args, 0) != 0) return -1;
            // Same-dtype astype on a lazy input (e.g. mlx_ones) followed by take_axis and abs on reshape.
            var same = m.mlx_array_new();
            defer _ = m.mlx_array_free(same);
            if (m.mlx_astype(&same, x, .float32, st) != 0) return -1;
            var idx0 = m.mlx_array_new();
            defer _ = m.mlx_array_free(idx0);
            if (m.mlx_zeros(&idx0, null, 0, .int32, st) != 0) return -1;
            var taken = m.mlx_array_new();
            defer _ = m.mlx_array_free(taken);
            if (m.mlx_take_axis(&taken, same, idx0, 0, st) != 0) return -1;

            var sg = m.mlx_array_new();
            defer _ = m.mlx_array_free(sg);
            if (m.mlx_stop_gradient(&sg, x, st) != 0) return -1;
            var reshaped = m.mlx_array_new();
            defer _ = m.mlx_array_free(reshaped);
            if (m.mlx_reshape(&reshaped, sg, &[_]c_int{ 1, 3 }, 2, st) != 0) return -1;
            var ab = m.mlx_array_new();
            defer _ = m.mlx_array_free(ab);
            if (m.mlx_abs(&ab, reshaped, st) != 0) return -1;

            // Same-dtype astype followed by multiply + add + rms_norm + concat with empty slice.
            var doubled = m.mlx_array_new();
            defer _ = m.mlx_array_free(doubled);
            if (m.mlx_add(&doubled, ab, ab, st) != 0) return -1;
            var normed = m.mlx_array_new();
            defer _ = m.mlx_array_free(normed);
            if (m.mlx_fast_rms_norm(&normed, doubled, .{ .ctx = null }, 1e-5, st) != 0) return -1;

            var empty_sl = m.mlx_array_new();
            defer _ = m.mlx_array_free(empty_sl);
            if (m.mlx_slice(&empty_sl, normed, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 0, 3 }, 2, &[_]c_int{ 1, 1 }, 2, st) != 0) return -1;
            const cat_in = m.mlx_vector_array_new_data(&[_]m.mlx_array{ normed, empty_sl }, 2);
            defer _ = m.mlx_vector_array_free(cat_in);
            var catted = m.mlx_array_new();
            defer _ = m.mlx_array_free(catted);
            if (m.mlx_concatenate_axis(&catted, cat_in, 0, st) != 0) return -1;

            const outs = [_]m.mlx_array{ taken, catted };
            const vec = m.mlx_vector_array_new_data(&outs, outs.len);
            if (vec.ctx == null) return -1;
            res.* = vec;
            return 0;
        }
    };

    const raw_cls = m.mlx_closure_new_func_payload(Helpers.closureAstypeLazyTake, null, null);
    defer _ = m.mlx_closure_free(raw_cls);
    var comp_cls: m.mlx_closure = .{ .ctx = null };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp_cls, raw_cls, false));
    defer _ = m.mlx_closure_free(comp_cls);

    // Lazy input from mlx_ones (unmaterialized `.lazy_init` box).
    var lazy_ones = m.mlx_array_new();
    defer _ = m.mlx_array_free(lazy_ones);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&lazy_ones, &[_]c_int{3}, 1, .float32, s));

    const in_vec = m.mlx_vector_array_new_data(&[_]m.mlx_array{lazy_ones}, 1);
    defer _ = m.mlx_vector_array_free(in_vec);
    var out_vec = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(out_vec);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&out_vec, comp_cls, in_vec));

    var out0 = m.mlx_array_new();
    var out1 = m.mlx_array_new();
    defer _ = m.mlx_array_free(out0);
    defer _ = m.mlx_array_free(out1);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&out0, out_vec, 0));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&out1, out_vec, 1));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out0));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out1));
    try std.testing.expectEqual(@as(f32, 1.0), m.mlx_array_data_float32(out0).?[0]);
    for (m.mlx_array_data_float32(out1).?[0..3]) |v| {
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), v, 1e-4);
    }

    // 0-element array must allow 0-element views (reshape / broadcast_to).
    var empty_z = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty_z);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&empty_z, &[_]c_int{ 0, 4 }, 2, .float32, s));
    var empty_view = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty_view);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&empty_view, empty_z, &[_]c_int{0}, 1, s));
    try std.testing.expectEqual(@as(usize, 0), m.mlx_array_size(empty_view));
    var empty_bc = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty_bc);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_broadcast_to(&empty_bc, empty_z, &[_]c_int{ 2, 0, 4 }, 3, s));
    try std.testing.expectEqual(@as(usize, 0), m.mlx_array_size(empty_bc));
}

test "gpu: #1369 part3 Class B3 take_along_axis and put_along_axis zero-dim broadcast" {
    const m = qs.mlx;
    const s = m.gpuStream();

    var a_zero = m.mlx_array_new();
    defer _ = m.mlx_array_free(a_zero);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&a_zero, &[_]c_int{ 1, 0, 4 }, 3, .float32, s));

    var idx_one = m.mlx_array_new();
    defer _ = m.mlx_array_free(idx_one);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&idx_one, &[_]c_int{ 2, 1, 2 }, 3, .int32, s));

    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_along_axis(&out, a_zero, idx_one, 2, s));
    try std.testing.expectEqual(@as(usize, 3), m.mlx_array_ndim(out));
    try std.testing.expectEqual(@as(c_int, 2), m.mlx_array_dim(out, 0));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_dim(out, 1));
    try std.testing.expectEqual(@as(c_int, 2), m.mlx_array_dim(out, 2));

    // Reversed (1, 0) broadcast order
    var a_one = m.mlx_array_new();
    defer _ = m.mlx_array_free(a_one);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&a_one, &[_]c_int{ 2, 1, 4 }, 3, .float32, s));
    var idx_zero = m.mlx_array_new();
    defer _ = m.mlx_array_free(idx_zero);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&idx_zero, &[_]c_int{ 1, 0, 2 }, 3, .int32, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_along_axis(&out, a_one, idx_zero, 2, s));
    try std.testing.expectEqual(@as(c_int, 2), m.mlx_array_dim(out, 0));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_dim(out, 1));
    try std.testing.expectEqual(@as(c_int, 2), m.mlx_array_dim(out, 2));

    // put_along_axis with empty `a` (`ops.cpp:4087`) returns `a`'s unbroadcast shape [1, 0, 4]
    var val_one = m.mlx_array_new();
    defer _ = m.mlx_array_free(val_one);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&val_one, &[_]c_int{ 2, 1, 2 }, 3, .float32, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_put_along_axis(&out, a_zero, idx_one, val_one, 2, s));
    try std.testing.expectEqual(@as(c_int, 1), m.mlx_array_dim(out, 0));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_dim(out, 1));
    try std.testing.expectEqual(@as(c_int, 4), m.mlx_array_dim(out, 2));
}

test "gpu: #1484 batched qvm_splitk quantized_matmul sums each batch entry on its own" {
    const m = qs.mlx;
    const s = m.gpuStream();
    const alloc = std.testing.allocator;
    const gs = m.mlx_optional_int.some(64);
    const bits = m.mlx_optional_int.some(4);
    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);

    // K = 1024 splits into 8 partitions, K = 8256 into 32. Entry b holds the constant b + 1.
    for ([_]usize{ 1024, 8256 }) |k| {
        const host = try alloc.alloc(f32, 6 * k * 64);
        defer alloc.free(host);
        for (0..6) |b| @memset(host[b * k * 64 ..][0 .. k * 64], @floatFromInt(b + 1));
        const wf = test_operands.mlxValues(host, &[_]c_int{ 2, 3, @intCast(k), 64 }, .float32);
        defer _ = m.mlx_array_free(wf);
        for ([_]m.mlx_dtype{ .float16, .bfloat16, .float32 }) |dt| {
            var w = m.mlx_array_new();
            defer _ = m.mlx_array_free(w);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&w, wf, dt, s));
            var qv = m.mlx_vector_array_new();
            defer _ = m.mlx_vector_array_free(qv);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&qv, w, gs, bits, "affine", none, s));
            var part: [3]m.mlx_array = .{ m.mlx_array_new(), m.mlx_array_new(), m.mlx_array_new() };
            defer for (part) |p| {
                _ = m.mlx_array_free(p);
            };
            for (&part, 0..) |*p, i| try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(p, qv, i));
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&x, &[_]c_int{ 2, 3, 2, @intCast(k) }, 4, dt, s));
            var y = m.mlx_array_new();
            defer _ = m.mlx_array_free(y);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&y, x, part[0], part[1], part[2], false, gs, bits, "affine", s));
            for ([_]c_int{ 2, 3, 2, 64 }, 0..) |want, ax| try std.testing.expectEqual(want, m.mlx_array_dim(y, @intCast(ax)));
            var yf = m.mlx_array_new();
            defer _ = m.mlx_array_free(yf);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&yf, y, .float32, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(yf));
            const got = m.mlx_array_data_float32(yf).?;
            for (0..6) |b| {
                const want: f32 = @floatFromInt(k * (b + 1));
                for (got[b * 128 ..][0..128]) |v| try std.testing.expectApproxEqRel(want, v, if (dt == .bfloat16) @as(f32, 8e-3) else 1e-6);
            }
        }
    }
}

test "gpu: #1369 part3 Class B2 quantized_matmul N-D batch broadcast and 1-bit affine" {
    const m = qs.mlx;
    const s = m.gpuStream();

    // 1. 1-bit affine quantize + dequantize + quantized_matmul (`float16[1,128] x uint32[32,4]`)
    {
        const w_vals = try std.testing.allocator.alloc(f32, 32 * 128);
        defer std.testing.allocator.free(w_vals);
        for (w_vals, 0..) |*v, i| v.* = if ((i % 128) < 64) 0.5 else 1.0;
        const wf = test_operands.mlxValues(w_vals, &[_]c_int{ 32, 128 }, .float32);
        defer _ = m.mlx_array_free(wf);
        var w16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(w16);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&w16, wf, .float16, s));

        var qvec = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(qvec);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&qvec, w16, .{ .value = 64, .has_value = true }, .{ .value = 1, .has_value = true }, "affine", .{ .ctx = null }, s));
        var wq = m.mlx_array_new();
        var sc = m.mlx_array_new();
        var bi = m.mlx_array_new();
        defer _ = m.mlx_array_free(wq);
        defer _ = m.mlx_array_free(sc);
        defer _ = m.mlx_array_free(bi);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq, qvec, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc, qvec, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&bi, qvec, 2));
        try std.testing.expectEqual(@as(c_int, 4), m.mlx_array_dim(wq, 1));

        var dq = m.mlx_array_new();
        defer _ = m.mlx_array_free(dq);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_dequantize(&dq, wq, sc, bi, .{ .value = 64, .has_value = true }, .{ .value = 1, .has_value = true }, "affine", .{ .ctx = null }, .{ .value = .float16, .has_value = true }, s));

        var x16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(x16);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&x16, &[_]c_int{ 1, 128 }, 2, .float16, s));
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&y, x16, wq, sc, bi, true, .{ .value = 64, .has_value = true }, .{ .value = 1, .has_value = true }, "affine", s));
        try std.testing.expectEqual(@as(c_int, 32), m.mlx_array_dim(y, 1));
        var yf = m.mlx_array_new();
        defer _ = m.mlx_array_free(yf);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&yf, y, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(yf));
        for (m.mlx_array_data_float32(yf).?[0..32]) |v| try std.testing.expectEqual(@as(f32, 96.0), v);
    }

    // 2. Affine 4D x 3D batched broadcast with distinct per-batch values (`bfloat16[1,1,28,64] x uint32[4,32,8]`)
    //    and 5D x 5D (`float32[2,2,2,3,32] x uint32[2,2,1,15,4]`) plus batched `transpose=false`.
    {
        const w_vals = try std.testing.allocator.alloc(f32, 4 * 32 * 64);
        defer std.testing.allocator.free(w_vals);
        for (0..4) |b| {
            const val: f32 = @floatFromInt(b + 1);
            for (0..(32 * 64)) |k| w_vals[b * 32 * 64 + k] = val;
        }
        const wf = test_operands.mlxValues(w_vals, &[_]c_int{ 4, 32, 64 }, .float32);
        defer _ = m.mlx_array_free(wf);
        var w_bf = m.mlx_array_new();
        defer _ = m.mlx_array_free(w_bf);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&w_bf, wf, .bfloat16, s));
        var qvec = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(qvec);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&qvec, w_bf, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", .{ .ctx = null }, s));
        var wq = m.mlx_array_new();
        var sc = m.mlx_array_new();
        var bi = m.mlx_array_new();
        defer _ = m.mlx_array_free(wq);
        defer _ = m.mlx_array_free(sc);
        defer _ = m.mlx_array_free(bi);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq, qvec, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc, qvec, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&bi, qvec, 2));

        var x4 = m.mlx_array_new();
        defer _ = m.mlx_array_free(x4);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&x4, &[_]c_int{ 1, 1, 28, 64 }, 4, .bfloat16, s));
        var y4 = m.mlx_array_new();
        defer _ = m.mlx_array_free(y4);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&y4, x4, wq, sc, bi, true, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", s));
        try std.testing.expectEqual(@as(usize, 4), m.mlx_array_ndim(y4));
        try std.testing.expectEqual(@as(c_int, 1), m.mlx_array_dim(y4, 0));
        try std.testing.expectEqual(@as(c_int, 4), m.mlx_array_dim(y4, 1));
        try std.testing.expectEqual(@as(c_int, 28), m.mlx_array_dim(y4, 2));
        try std.testing.expectEqual(@as(c_int, 32), m.mlx_array_dim(y4, 3));
        var y4f = m.mlx_array_new();
        defer _ = m.mlx_array_free(y4f);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&y4f, y4, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y4f));
        const y4d = m.mlx_array_data_float32(y4f).?;
        for (0..4) |b| {
            const want: f32 = @floatFromInt(64 * (b + 1));
            for (0..(28 * 32)) |j| try std.testing.expectEqual(want, y4d[b * 28 * 32 + j]);
        }

        // Stock ops.cpp:5097: when x.ndim <= 2 and w.ndim > 2, do not broadcast batch dims;
        // output keeps x's shape with last dim N and computes against w[0] (`B == 1`).
        var x2d = m.mlx_array_new();
        defer _ = m.mlx_array_free(x2d);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&x2d, &[_]c_int{ 5, 64 }, 2, .bfloat16, s));
        var y2d = m.mlx_array_new();
        defer _ = m.mlx_array_free(y2d);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&y2d, x2d, wq, sc, bi, true, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", s));
        try std.testing.expectEqual(@as(usize, 2), m.mlx_array_ndim(y2d));
        try std.testing.expectEqual(@as(c_int, 5), m.mlx_array_dim(y2d, 0));
        try std.testing.expectEqual(@as(c_int, 32), m.mlx_array_dim(y2d, 1));
        var y2df = m.mlx_array_new();
        defer _ = m.mlx_array_free(y2df);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&y2df, y2d, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y2df));
        for (m.mlx_array_data_float32(y2df).?[0 .. 5 * 32]) |v| try std.testing.expectEqual(@as(f32, 64.0), v);

        var x1d = m.mlx_array_new();
        defer _ = m.mlx_array_free(x1d);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&x1d, &[_]c_int{64}, 1, .bfloat16, s));
        var y1d = m.mlx_array_new();
        defer _ = m.mlx_array_free(y1d);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&y1d, x1d, wq, sc, bi, true, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", s));
        try std.testing.expectEqual(@as(usize, 1), m.mlx_array_ndim(y1d));
        try std.testing.expectEqual(@as(c_int, 32), m.mlx_array_dim(y1d, 0));
        var y1df = m.mlx_array_new();
        defer _ = m.mlx_array_free(y1df);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&y1df, y1d, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y1df));
        for (m.mlx_array_data_float32(y1df).?[0..32]) |v| try std.testing.expectEqual(@as(f32, 64.0), v);

        // Batched `transpose=false`: `bfloat16[1,1,6,32] x uint32[4,32,8]` -> `[1,4,6,64]`
        var x4n = m.mlx_array_new();
        defer _ = m.mlx_array_free(x4n);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&x4n, &[_]c_int{ 1, 1, 6, 32 }, 4, .bfloat16, s));
        var y4n = m.mlx_array_new();
        defer _ = m.mlx_array_free(y4n);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&y4n, x4n, wq, sc, bi, false, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", s));
        try std.testing.expectEqual(@as(c_int, 4), m.mlx_array_dim(y4n, 1));
        try std.testing.expectEqual(@as(c_int, 6), m.mlx_array_dim(y4n, 2));
        try std.testing.expectEqual(@as(c_int, 64), m.mlx_array_dim(y4n, 3));
        var y4nf = m.mlx_array_new();
        defer _ = m.mlx_array_free(y4nf);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&y4nf, y4n, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y4nf));
        const y4nd = m.mlx_array_data_float32(y4nf).?;
        for (0..4) |b| {
            const want: f32 = @floatFromInt(32 * (b + 1));
            for (0..(6 * 64)) |j| try std.testing.expectEqual(want, y4nd[b * 6 * 64 + j]);
        }

        // 5D x 5D (`float32[2,2,2,3,32] x uint32[2,2,1,15,4]`)
        var w5 = m.mlx_array_new();
        defer _ = m.mlx_array_free(w5);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&w5, &[_]c_int{ 2, 2, 1, 15, 32 }, 5, .float32, s));
        var q5v = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(q5v);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&q5v, w5, .{ .value = 32, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", .{ .ctx = null }, s));
        var w5q = m.mlx_array_new();
        var s5 = m.mlx_array_new();
        var b5 = m.mlx_array_new();
        defer _ = m.mlx_array_free(w5q);
        defer _ = m.mlx_array_free(s5);
        defer _ = m.mlx_array_free(b5);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&w5q, q5v, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&s5, q5v, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&b5, q5v, 2));
        var x5 = m.mlx_array_new();
        defer _ = m.mlx_array_free(x5);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&x5, &[_]c_int{ 2, 2, 2, 3, 32 }, 5, .float32, s));
        var y5 = m.mlx_array_new();
        defer _ = m.mlx_array_free(y5);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&y5, x5, w5q, s5, b5, true, .{ .value = 32, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", s));
        try std.testing.expectEqual(@as(usize, 5), m.mlx_array_ndim(y5));
        try std.testing.expectEqual(@as(c_int, 15), m.mlx_array_dim(y5, 4));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y5));
        for (m.mlx_array_data_float32(y5).?[0..(2 * 2 * 2 * 3 * 15)]) |v| try std.testing.expectEqual(@as(f32, 32.0), v);
    }

    // 3. MXFP8 & MXFP4 4D x 3D batched broadcast with distinct per-batch values (`bfloat16[1,1,8,64] x uint32[4,32,...]`)
    for ([_]struct { mode: [*:0]const u8, bits: c_int }{
        .{ .mode = "mxfp8", .bits = 8 },
        .{ .mode = "mxfp4", .bits = 4 },
    }) |tc| {
        const w_vals = try std.testing.allocator.alloc(f32, 4 * 32 * 64);
        defer std.testing.allocator.free(w_vals);
        for (0..4) |b| {
            const val: f32 = @floatFromInt(b + 1);
            for (0..(32 * 64)) |k| w_vals[b * 32 * 64 + k] = val;
        }
        const wf = test_operands.mlxValues(w_vals, &[_]c_int{ 4, 32, 64 }, .float32);
        defer _ = m.mlx_array_free(wf);
        var w_bf = m.mlx_array_new();
        defer _ = m.mlx_array_free(w_bf);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&w_bf, wf, .bfloat16, s));
        var qvec = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(qvec);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&qvec, w_bf, .{ .value = 32, .has_value = true }, .{ .value = tc.bits, .has_value = true }, tc.mode, .{ .ctx = null }, s));
        var wq = m.mlx_array_new();
        var sc = m.mlx_array_new();
        defer _ = m.mlx_array_free(wq);
        defer _ = m.mlx_array_free(sc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq, qvec, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc, qvec, 1));

        var x4 = m.mlx_array_new();
        defer _ = m.mlx_array_free(x4);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&x4, &[_]c_int{ 1, 1, 8, 64 }, 4, .bfloat16, s));
        var y4 = m.mlx_array_new();
        defer _ = m.mlx_array_free(y4);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&y4, x4, wq, sc, .{ .ctx = null }, true, .{ .value = 32, .has_value = true }, .{ .value = tc.bits, .has_value = true }, tc.mode, s));
        try std.testing.expectEqual(@as(usize, 4), m.mlx_array_ndim(y4));
        try std.testing.expectEqual(@as(c_int, 4), m.mlx_array_dim(y4, 1));
        try std.testing.expectEqual(@as(c_int, 8), m.mlx_array_dim(y4, 2));
        try std.testing.expectEqual(@as(c_int, 32), m.mlx_array_dim(y4, 3));
        var y4f = m.mlx_array_new();
        defer _ = m.mlx_array_free(y4f);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&y4f, y4, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y4f));
        const y4d = m.mlx_array_data_float32(y4f).?;
        for (0..4) |b| {
            const want: f32 = @floatFromInt(64 * (b + 1));
            for (0..(8 * 32)) |j| try std.testing.expectEqual(want, y4d[b * 8 * 32 + j]);
        }
    }
}
test "gpu: #1468 class C mlx_compile binds lazy same-dtype astype, broadcast ones_like, and argpartition" {
    const m = qs.mlx;
    const s = m.gpuStream();

    const Closures = struct {
        fn runGdnSafe(out: *m.mlx_vector_array, in: m.mlx_vector_array, _: ?*anyopaque) callconv(.c) c_int {
            const st = m.gpuStream();
            var alog = m.mlx_array_new();
            defer _ = m.mlx_array_free(alog);
            var a = m.mlx_array_new();
            defer _ = m.mlx_array_free(a);
            var bias = m.mlx_array_new();
            defer _ = m.mlx_array_free(bias);
            if (m.mlx_vector_array_get(&alog, in, 0) != 0) return -1;
            if (m.mlx_vector_array_get(&a, in, 1) != 0) return -1;
            if (m.mlx_vector_array_get(&bias, in, 2) != 0) return -1;
            var alog_f = m.mlx_array_new();
            defer _ = m.mlx_array_free(alog_f);
            var ea = m.mlx_array_new();
            defer _ = m.mlx_array_free(ea);
            var ab = m.mlx_array_new();
            defer _ = m.mlx_array_free(ab);
            var pr = m.mlx_array_new();
            defer _ = m.mlx_array_free(pr);
            var sg = m.mlx_array_new();
            defer _ = m.mlx_array_free(sg);
            const lb = test_operands.mlxValues(&[_]f32{-5.0}, &.{}, .float32);
            defer _ = m.mlx_array_free(lb);
            var sc = m.mlx_array_new();
            defer _ = m.mlx_array_free(sc);
            var res = m.mlx_array_new();
            defer _ = m.mlx_array_free(res);
            if (m.mlx_astype(&alog_f, alog, .float32, st) != 0) return -1;
            if (m.mlx_exp(&ea, alog_f, st) != 0) return -1;
            if (m.mlx_add(&ab, a, bias, st) != 0) return -1;
            if (m.mlx_multiply(&pr, ea, ab, st) != 0) return -1;
            if (m.mlx_sigmoid(&sg, pr, st) != 0) return -1;
            if (m.mlx_multiply(&sc, lb, sg, st) != 0) return -1;
            if (m.mlx_exp(&res, sc, st) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(res);
            return 0;
        }

        fn runBcastSwiglu(out: *m.mlx_vector_array, in: m.mlx_vector_array, _: ?*anyopaque) callconv(.c) c_int {
            const st = m.gpuStream();
            var g = m.mlx_array_new();
            defer _ = m.mlx_array_free(g);
            var u = m.mlx_array_new();
            defer _ = m.mlx_array_free(u);
            if (m.mlx_vector_array_get(&g, in, 0) != 0) return -1;
            if (m.mlx_vector_array_get(&u, in, 1) != 0) return -1;
            var gf = m.mlx_array_new();
            defer _ = m.mlx_array_free(gf);
            var uf = m.mlx_array_new();
            defer _ = m.mlx_array_free(uf);
            var sg = m.mlx_array_new();
            defer _ = m.mlx_array_free(sg);
            var gl = m.mlx_array_new();
            defer _ = m.mlx_array_free(gl);
            var res = m.mlx_array_new();
            defer _ = m.mlx_array_free(res);
            if (m.mlx_astype(&gf, g, .float32, st) != 0) return -1;
            if (m.mlx_astype(&uf, u, .float32, st) != 0) return -1;
            if (m.mlx_sigmoid(&sg, gf, st) != 0) return -1;
            if (m.mlx_multiply(&gl, gf, sg, st) != 0) return -1;
            if (m.mlx_multiply(&res, gl, uf, st) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(res);
            return 0;
        }

        fn runExpertArgpart(out: *m.mlx_vector_array, in: m.mlx_vector_array, _: ?*anyopaque) callconv(.c) c_int {
            const st = m.gpuStream();
            var gates = m.mlx_array_new();
            defer _ = m.mlx_array_free(gates);
            var bias = m.mlx_array_new();
            defer _ = m.mlx_array_free(bias);
            if (m.mlx_vector_array_get(&gates, in, 0) != 0) return -1;
            if (m.mlx_vector_array_get(&bias, in, 1) != 0) return -1;
            var gf = m.mlx_array_new();
            defer _ = m.mlx_array_free(gf);
            var sc = m.mlx_array_new();
            defer _ = m.mlx_array_free(sc);
            var sc2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(sc2);
            var neg_sc = m.mlx_array_new();
            defer _ = m.mlx_array_free(neg_sc);
            var inds = m.mlx_array_new();
            defer _ = m.mlx_array_free(inds);
            if (m.mlx_astype(&gf, gates, .float32, st) != 0) return -1;
            if (m.mlx_sigmoid(&sc, gf, st) != 0) return -1;
            if (m.mlx_add(&sc2, sc, bias, st) != 0) return -1;
            if (m.mlx_negative(&neg_sc, sc2, st) != 0) return -1;
            if (m.mlx_argpartition_axis(&inds, neg_sc, 1, -1, st) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_value(inds);
            return 0;
        }
    };

    // 1. compute_g_safe with lazy zeros A_log + same-dtype astype(float32)
    {
        var alog = m.mlx_array_new();
        defer _ = m.mlx_array_free(alog);
        var bias = m.mlx_array_new();
        defer _ = m.mlx_array_free(bias);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&alog, &[_]c_int{4}, 1, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&bias, &[_]c_int{4}, 1, .float32, s));
        const a = test_operands.mlxValues(&[_]f32{ -1.5, -0.5, 0.5, 1.5, 0.25, -0.25, 2.0, -2.0 }, &[_]c_int{ 1, 2, 4 }, .float32);
        defer _ = m.mlx_array_free(a);

        const eager = m.mlx_closure_new_func_payload(&Closures.runGdnSafe, null, null);
        defer _ = m.mlx_closure_free(eager);
        var compiled = m.mlx_closure{ .ctx = null };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&compiled, eager, true));
        defer _ = m.mlx_closure_free(compiled);

        const ins = m.mlx_vector_array_new_data(&[_]m.mlx_array{ alog, a, bias }, 3);
        defer _ = m.mlx_vector_array_free(ins);
        var out_c = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(out_c);
        var out_e = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(out_e);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&out_c, compiled, ins));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&out_e, eager, ins));
        var yc = m.mlx_array_new();
        defer _ = m.mlx_array_free(yc);
        var ye = m.mlx_array_new();
        defer _ = m.mlx_array_free(ye);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&yc, out_c, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&ye, out_e, 0));
        try std.testing.expectEqualSlices(f32, m.mlx_array_data_float32(ye).?[0..8], m.mlx_array_data_float32(yc).?[0..8]);
    }

    // 2. broadcast ones_like (data_size=1, stride=0) + same-dtype astype(float32) inside compile
    {
        const g = test_operands.mlxValues(&[_]f32{ -2.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, -3.0 }, &[_]c_int{8}, .float32);
        defer _ = m.mlx_array_free(g);
        const one = test_operands.mlxValues(&[_]f32{1.0}, &.{}, .float32);
        defer _ = m.mlx_array_free(one);
        var u = m.mlx_array_new();
        defer _ = m.mlx_array_free(u);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_broadcast_to(&u, one, &[_]c_int{8}, 1, s));

        const eager = m.mlx_closure_new_func_payload(&Closures.runBcastSwiglu, null, null);
        defer _ = m.mlx_closure_free(eager);
        var compiled = m.mlx_closure{ .ctx = null };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&compiled, eager, false));
        defer _ = m.mlx_closure_free(compiled);

        const ins = m.mlx_vector_array_new_data(&[_]m.mlx_array{ g, u }, 2);
        defer _ = m.mlx_vector_array_free(ins);
        var out_c = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(out_c);
        var out_e = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(out_e);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&out_c, compiled, ins));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&out_e, eager, ins));
        var yc = m.mlx_array_new();
        defer _ = m.mlx_array_free(yc);
        var ye = m.mlx_array_new();
        defer _ = m.mlx_array_free(ye);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&yc, out_c, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&ye, out_e, 0));
        try std.testing.expectEqualSlices(f32, m.mlx_array_data_float32(ye).?[0..8], m.mlx_array_data_float32(yc).?[0..8]);
    }

    // 3. kimi_k3 _group_expert_select pattern: compiled sigmoid + lazy zeros + argpartition(-scores) on [2,32,4]
    {
        var gvals: [2 * 32 * 4]f32 = undefined;
        for (&gvals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 17) % 19)) - 9)) * 0.25;
        const gates = test_operands.mlxValues(&gvals, &[_]c_int{ 2, 32, 4 }, .float32);
        defer _ = m.mlx_array_free(gates);
        var bias = m.mlx_array_new();
        defer _ = m.mlx_array_free(bias);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&bias, &[_]c_int{4}, 1, .float32, s));

        const eager = m.mlx_closure_new_func_payload(&Closures.runExpertArgpart, null, null);
        defer _ = m.mlx_closure_free(eager);
        var compiled = m.mlx_closure{ .ctx = null };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&compiled, eager, false));
        defer _ = m.mlx_closure_free(compiled);

        const ins = m.mlx_vector_array_new_data(&[_]m.mlx_array{ gates, bias }, 2);
        defer _ = m.mlx_vector_array_free(ins);
        var out_c = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(out_c);
        var out_e = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(out_e);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&out_c, compiled, ins));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&out_e, eager, ins));
        var yc = m.mlx_array_new();
        defer _ = m.mlx_array_free(yc);
        var ye = m.mlx_array_new();
        defer _ = m.mlx_array_free(ye);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&yc, out_c, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&ye, out_e, 0));
        try std.testing.expectEqualSlices(u32, m.mlx_array_data_uint32(ye).?[0 .. 2 * 32 * 4], m.mlx_array_data_uint32(yc).?[0 .. 2 * 32 * 4]);
    }
}

test "gpu: #1468 class D1 nvfp4 quantize/dequantize global_scale and FP qmm refusals" {
    const m = qs.mlx;
    const s = m.gpuStream();
    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);

    var wvals: [16 * 32]f32 = undefined;
    for (&wvals, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14))) * 0.03;
    const w_f32 = test_operands.mlxValues(&wvals, &[_]c_int{ 16, 32 }, .float32);
    defer _ = m.mlx_array_free(w_f32);

    // 1. nvfp4 quantize + dequantize with float32 scalar global_scale; non-float32 global_scale refused (ops.cpp:5043)
    for ([_]m.mlx_dtype{ .float32, .bfloat16, .float16 }) |dt| {
        var w = m.mlx_array_new();
        defer _ = m.mlx_array_free(w);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&w, w_f32, dt, s));
        var aw = m.mlx_array_new();
        defer _ = m.mlx_array_free(aw);
        var amax = m.mlx_array_new();
        defer _ = m.mlx_array_free(amax);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_abs(&aw, w, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_max(&amax, aw, false, s));

        if (dt != .float32) {
            var q_bad = m.mlx_vector_array_new();
            defer _ = m.mlx_vector_array_free(q_bad);
            try std.testing.expect(m.mlx_quantize(&q_bad, w, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", amax, s) != 0);
        }

        var amax_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(amax_f32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&amax_f32, amax, .float32, s));

        var q_gs = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(q_gs);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&q_gs, w, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", amax_f32, s));
        var wq = m.mlx_array_new();
        defer _ = m.mlx_array_free(wq);
        var sc = m.mlx_array_new();
        defer _ = m.mlx_array_free(sc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq, q_gs, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc, q_gs, 1));

        if (dt != .float32) {
            var dq_bad = m.mlx_array_new();
            defer _ = m.mlx_array_free(dq_bad);
            try std.testing.expect(m.mlx_dequantize(&dq_bad, wq, sc, none, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", amax, m.mlx_optional_dtype.some(.float32), s) != 0);
        }

        // Round-trip dequantize with same float32 global_scale stays close to w.
        var dq = m.mlx_array_new();
        defer _ = m.mlx_array_free(dq);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_dequantize(&dq, wq, sc, none, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", amax_f32, m.mlx_optional_dtype.some(.float32), s));
        const dq_p = m.mlx_array_data_float32(dq).?[0 .. 16 * 32];
        for (dq_p, wvals) |got, want| {
            try std.testing.expect(@abs(got - want) < 0.12);
        }
    }

    // 2. Lazy nvfp4 quantize with global_scale (mlx_full lazy input)
    {
        const fill_v = test_operands.mlxValues(&[_]f32{0.25}, &.{}, .float32);
        defer _ = m.mlx_array_free(fill_v);
        var lazy_w = m.mlx_array_new();
        defer _ = m.mlx_array_free(lazy_w);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&lazy_w, &[_]c_int{ 8, 32 }, 2, fill_v, .float32, s));
        const gs = test_operands.mlxValues(&[_]f32{2.0}, &.{}, .float32);
        defer _ = m.mlx_array_free(gs);
        var qv = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(qv);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&qv, lazy_w, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", gs, s));
        var wq = m.mlx_array_new();
        defer _ = m.mlx_array_free(wq);
        var sc = m.mlx_array_new();
        defer _ = m.mlx_array_free(sc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq, qv, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc, qv, 1));
        var dq = m.mlx_array_new();
        defer _ = m.mlx_array_free(dq);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_dequantize(&dq, wq, sc, none, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", gs, m.mlx_optional_dtype.some(.float32), s));
        for (m.mlx_array_data_float32(dq).?[0 .. 8 * 32]) |v| try std.testing.expect(@abs(v - 0.25) < 0.05);
    }

    // 3. Refusal: mxfp4 rejects global_scale; non-scalar global_scale rejected on nvfp4
    {
        const gs = test_operands.mlxValues(&[_]f32{1.5}, &.{}, .float32);
        defer _ = m.mlx_array_free(gs);
        var qv = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(qv);
        try std.testing.expect(m.mlx_quantize(&qv, w_f32, m.mlx_optional_int.some(32), m.mlx_optional_int.some(4), "mxfp4", gs, s) != 0);
        const gs_vec = test_operands.mlxValues(&[_]f32{ 1.0, 2.0 }, &[_]c_int{2}, .float32);
        defer _ = m.mlx_array_free(gs_vec);
        try std.testing.expect(m.mlx_quantize(&qv, w_f32, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", gs_vec, s) != 0);
    }

    // 4. mxfp4 quantized_matmul refuses integer x (Stock ops.cpp:5076-5085)
    {
        var qv = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(qv);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&qv, w_f32, m.mlx_optional_int.some(32), m.mlx_optional_int.some(4), "mxfp4", none, s));
        var wq = m.mlx_array_new();
        defer _ = m.mlx_array_free(wq);
        var sc = m.mlx_array_new();
        defer _ = m.mlx_array_free(sc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq, qv, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc, qv, 1));
        var xfv: [32]f32 = undefined;
        for (&xfv, 0..) |*fv, i| {
            fv.* = @floatFromInt(@as(i32, @intCast(i % 5)) - 2);
        }
        const x_f32 = test_operands.mlxValues(&xfv, &[_]c_int{ 1, 32 }, .float32);
        defer _ = m.mlx_array_free(x_f32);
        var x_i32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(x_i32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&x_i32, x_f32, .int32, s));
        var yi = m.mlx_array_new();
        defer _ = m.mlx_array_free(yi);
        try std.testing.expect(m.mlx_quantized_matmul(&yi, x_i32, wq, sc, none, true, m.mlx_optional_int.some(32), m.mlx_optional_int.some(4), "mxfp4", s) != 0);
    }
}

test "gpu: #1468 class D2 complex64 binary ops and unary negative (GPU and CPU)" {
    const m = qs.mlx;
    const gpu = m.gpuStream();
    const cpu = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu);

    const a_real = test_operands.mlxValues(&[_]f32{ 1.5, -2.0, 3.0, 0.5 }, &[_]c_int{ 2, 2 }, .float32);
    defer _ = m.mlx_array_free(a_real);
    const b_c64 = test_operands.mlxValues(&[_]f32{ 0.5, 4.0, 1.0, -3.0, -1.0, 2.0, 0.5, -1.0 }, &[_]c_int{ 2, 2 }, .complex64);
    defer _ = m.mlx_array_free(b_c64);
    const a_c64 = test_operands.mlxValues(&[_]f32{ 1.5, 1.0, -2.0, -3.0, 3.0, 0.0, 0.5, -1.0 }, &[_]c_int{ 2, 2 }, .complex64);
    defer _ = m.mlx_array_free(a_c64);

    const c64Floats = struct {
        fn get(arr: m.mlx_array, count: usize) []const f32 {
            const p: [*]const f32 = @ptrCast(@alignCast(m.mlx_array_data_uint8(arr).?));
            return p[0..count];
        }
    }.get;

    for ([_]m.mlx_stream{ gpu, cpu }) |st| {
        // Mixed float32 + complex64 add (audio istft pattern)
        var sum_m = m.mlx_array_new();
        defer _ = m.mlx_array_free(sum_m);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&sum_m, a_real, b_c64, st));
        try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(sum_m));
        try std.testing.expectEqualSlices(f32, &.{ 2.0, 4.0, -1.0, -3.0, 2.0, 2.0, 1.0, -1.0 }, c64Floats(sum_m, 8));

        // Subtract
        var sub = m.mlx_array_new();
        defer _ = m.mlx_array_free(sub);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_subtract(&sub, a_c64, b_c64, st));
        try std.testing.expectEqualSlices(f32, &.{ 1.0, -3.0, -3.0, 0.0, 4.0, -2.0, 0.0, 0.0 }, c64Floats(sub, 8));

        // Divide: (1.5+1i)/(0.5+4i) = (4.75 - 5.5i) / 16.25
        var div = m.mlx_array_new();
        defer _ = m.mlx_array_free(div);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_divide(&div, a_c64, b_c64, st));
        const div_p = c64Floats(div, 8);
        try std.testing.expect(@abs(div_p[0] - (4.75 / 16.25)) < 1e-5);
        try std.testing.expect(@abs(div_p[1] - (-5.5 / 16.25)) < 1e-5);

        // Negative
        var neg_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(neg_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_negative(&neg_c, b_c64, st));
        try std.testing.expectEqualSlices(f32, &.{ -0.5, -4.0, -1.0, 3.0, 1.0, -2.0, -0.5, 1.0 }, c64Floats(neg_c, 8));

        // Comparisons + array_equal
        var eq = m.mlx_array_new();
        defer _ = m.mlx_array_free(eq);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_equal(&eq, a_c64, b_c64, st));
        try std.testing.expectEqualSlices(bool, &.{ false, false, false, true }, m.mlx_array_data_bool(eq).?[0..4]);

        var ne = m.mlx_array_new();
        defer _ = m.mlx_array_free(ne);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_not_equal(&ne, a_c64, b_c64, st));
        try std.testing.expectEqualSlices(bool, &.{ true, true, true, false }, m.mlx_array_data_bool(ne).?[0..4]);

        var gt = m.mlx_array_new();
        defer _ = m.mlx_array_free(gt);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_greater(&gt, a_c64, b_c64, st));
        try std.testing.expectEqualSlices(bool, &.{ true, false, true, false }, m.mlx_array_data_bool(gt).?[0..4]);

        var aeq = m.mlx_array_new();
        defer _ = m.mlx_array_free(aeq);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_equal(&aeq, b_c64, b_c64, true, st));
        try std.testing.expect(m.mlx_array_data_bool(aeq).?[0]);
    }
}
fn readC64F32(arr: qs.mlx.mlx_array, n_c64: usize, out_buf: []f32) !void {
    const m = qs.mlx;
    try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(arr));
    var c = m.mlx_array_new();
    defer _ = m.mlx_array_free(c);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&c, arr, false, m.gpuStream()));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(c));
    const raw = m.mlx_array_data_uint8(c).?;
    @memcpy(std.mem.sliceAsBytes(out_buf[0 .. n_c64 * 2]), raw[0 .. n_c64 * 8]);
}

test "gpu: complex64 shape, view, creation, negative, and stop_gradient ops (#1468)" {
    const m = qs.mlx;
    const gpu = m.gpuStream();
    const cpu = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu);

    const base_vals = [_]f32{ 1.0, -2.0, 3.5, 0.25, -4.0, 5.0, 0.0, -0.0, 6.25, -7.5, -1.0, 2.0 };
    const c23 = test_operands.mlxValues(&base_vals, &[_]c_int{ 2, 3 }, .complex64);
    defer _ = m.mlx_array_free(c23);

    var buf: [24]f32 = undefined;

    // 1. reshape (contiguous view + non-contiguous after transpose)
    {
        var r = m.mlx_array_new();
        defer _ = m.mlx_array_free(r);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&r, c23, &[_]c_int{ 3, -1 }, 2, gpu));
        try std.testing.expectEqual(@as(c_int, 3), m.mlx_array_dim(r, 0));
        try std.testing.expectEqual(@as(c_int, 2), m.mlx_array_dim(r, 1));
        try readC64F32(r, 6, &buf);
        try std.testing.expectEqualSlices(f32, &base_vals, buf[0..12]);

        var tr = m.mlx_array_new();
        defer _ = m.mlx_array_free(tr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&tr, c23, gpu));
        try std.testing.expectEqual(@as(c_int, 3), m.mlx_array_dim(tr, 0));
        try std.testing.expectEqual(@as(c_int, 2), m.mlx_array_dim(tr, 1));

        var flat = m.mlx_array_new();
        defer _ = m.mlx_array_free(flat);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&flat, tr, &[_]c_int{6}, 1, gpu));
        try readC64F32(flat, 6, &buf);
        const want_tr = [_]f32{ 1.0, -2.0, 0.0, -0.0, 3.5, 0.25, 6.25, -7.5, -4.0, 5.0, -1.0, 2.0 };
        try std.testing.expectEqualSlices(f32, &want_tr, buf[0..12]);
    }

    // 2. swapaxes, moveaxis, matrix_transpose, expand_dims, squeeze, flatten, unflatten
    {
        var sw = m.mlx_array_new();
        defer _ = m.mlx_array_free(sw);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&sw, c23, 0, 1, gpu));
        var mt = m.mlx_array_new();
        defer _ = m.mlx_array_free(mt);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matrix_transpose(&mt, c23, gpu));
        var b1: [12]f32 = undefined;
        var b2: [12]f32 = undefined;
        try readC64F32(sw, 6, &b1);
        try readC64F32(mt, 6, &b2);
        try std.testing.expectEqualSlices(f32, &b1, &b2);

        var ex = m.mlx_array_new();
        defer _ = m.mlx_array_free(ex);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_expand_dims_axes(&ex, c23, &[_]c_int{ 0, 3 }, 2, gpu));
        try std.testing.expectEqual(@as(usize, 4), m.mlx_array_ndim(ex));
        try std.testing.expectEqual(@as(c_int, 1), m.mlx_array_dim(ex, 0));
        try std.testing.expectEqual(@as(c_int, 1), m.mlx_array_dim(ex, 3));

        var mv = m.mlx_array_new();
        defer _ = m.mlx_array_free(mv);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_moveaxis(&mv, ex, 2, 1, gpu));
        try std.testing.expectEqual(@as(c_int, 3), m.mlx_array_dim(mv, 1));
        try std.testing.expectEqual(@as(c_int, 2), m.mlx_array_dim(mv, 2));

        var sq = m.mlx_array_new();
        defer _ = m.mlx_array_free(sq);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_squeeze(&sq, ex, gpu));
        try std.testing.expectEqual(@as(usize, 2), m.mlx_array_ndim(sq));

        var fl = m.mlx_array_new();
        defer _ = m.mlx_array_free(fl);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_flatten(&fl, c23, 0, -1, gpu));
        try std.testing.expectEqual(@as(usize, 1), m.mlx_array_ndim(fl));
        try std.testing.expectEqual(@as(c_int, 6), m.mlx_array_dim(fl, 0));

        var uf = m.mlx_array_new();
        defer _ = m.mlx_array_free(uf);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_unflatten(&uf, fl, 0, &[_]c_int{ 3, -1 }, 2, gpu));
        try std.testing.expectEqual(@as(c_int, 3), m.mlx_array_dim(uf, 0));
        try std.testing.expectEqual(@as(c_int, 2), m.mlx_array_dim(uf, 1));
    }

    // 3. broadcast_to, broadcast_arrays, meshgrid (xy dense & ij sparse)
    {
        const col_vals = [_]f32{ 2.0, -1.0, 4.0, 3.0 };
        const col = test_operands.mlxValues(&col_vals, &[_]c_int{ 2, 1 }, .complex64);
        defer _ = m.mlx_array_free(col);
        var bc = m.mlx_array_new();
        defer _ = m.mlx_array_free(bc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_broadcast_to(&bc, col, &[_]c_int{ 2, 3 }, 2, gpu));
        try readC64F32(bc, 6, &buf);
        const want_bc = [_]f32{ 2.0, -1.0, 2.0, -1.0, 2.0, -1.0, 4.0, 3.0, 4.0, 3.0, 4.0, 3.0 };
        try std.testing.expectEqualSlices(f32, &want_bc, buf[0..12]);

        const a_vals = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
        const b_vals = [_]f32{ 5.0, 6.0, 7.0, 8.0, 9.0, 10.0 };
        const ma = test_operands.mlxValues(&a_vals, &[_]c_int{2}, .complex64);
        defer _ = m.mlx_array_free(ma);
        const mb = test_operands.mlxValues(&b_vals, &[_]c_int{3}, .complex64);
        defer _ = m.mlx_array_free(mb);
        const mvec = m.mlx_vector_array_new_data(&[_]m.mlx_array{ ma, mb }, 2);
        defer _ = m.mlx_vector_array_free(mvec);
        var mg = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(mg);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_meshgrid(&mg, mvec, false, "xy", gpu));
        var mg0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(mg0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&mg0, mg, 0));
        try std.testing.expectEqual(@as(c_int, 3), m.mlx_array_dim(mg0, 0));
        try std.testing.expectEqual(@as(c_int, 2), m.mlx_array_dim(mg0, 1));
    }

    // 4. as_strided (non-zero offset & custom strides) + atleast_1d/2d/3d
    {
        const flat6 = test_operands.mlxValues(&base_vals, &[_]c_int{6}, .complex64);
        defer _ = m.mlx_array_free(flat6);
        var strd = m.mlx_array_new();
        defer _ = m.mlx_array_free(strd);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&strd, flat6, &[_]c_int{ 2, 2 }, 2, &[_]i64{ 2, 1 }, 2, 1, gpu));
        try readC64F32(strd, 4, &buf);
        const want_st = [_]f32{ 3.5, 0.25, -4.0, 5.0, 0.0, -0.0, 6.25, -7.5 };
        try std.testing.expectEqualSlices(f32, &want_st, buf[0..8]);

        const sc_val = [_]f32{ 7.0, -8.0 };
        const sc = test_operands.mlxValues(&sc_val, &[_]c_int{}, .complex64);
        defer _ = m.mlx_array_free(sc);
        var d1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(d1);
        var d2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(d2);
        var d3 = m.mlx_array_new();
        defer _ = m.mlx_array_free(d3);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_atleast_1d(&d1, sc, gpu));
        try std.testing.expectEqual(@as(usize, 1), m.mlx_array_ndim(d1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_atleast_2d(&d2, d1, gpu));
        try std.testing.expectEqual(@as(usize, 2), m.mlx_array_ndim(d2));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_atleast_3d(&d3, d2, gpu));
        try std.testing.expectEqual(@as(usize, 3), m.mlx_array_ndim(d3));
        try readC64F32(d3, 1, &buf);
        try std.testing.expectEqualSlices(f32, &sc_val, buf[0..2]);
    }

    // 5. view: f32 <-> c64, unaligned f32 slice -> c64, lazy f32 zeros -> c64, c64 <-> f64 (CPU), bad byte size refusal
    {
        const f4_vals = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
        const f24 = test_operands.mlxValues(&f4_vals, &[_]c_int{ 2, 4 }, .float32);
        defer _ = m.mlx_array_free(f24);
        var vc = m.mlx_array_new();
        defer _ = m.mlx_array_free(vc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_view(&vc, f24, .complex64, gpu));
        try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(vc));
        try std.testing.expectEqual(@as(c_int, 2), m.mlx_array_dim(vc, 0));
        try std.testing.expectEqual(@as(c_int, 2), m.mlx_array_dim(vc, 1));
        try readC64F32(vc, 4, &buf);
        try std.testing.expectEqualSlices(f32, &f4_vals, buf[0..8]);

        var vf = m.mlx_array_new();
        defer _ = m.mlx_array_free(vf);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_view(&vf, vc, .float32, gpu));
        try std.testing.expectEqual(m.mlx_dtype.float32, m.mlx_array_dtype(vf));
        try std.testing.expectEqual(@as(c_int, 4), m.mlx_array_dim(vf, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(vf));
        try std.testing.expectEqualSlices(f32, &f4_vals, m.mlx_array_data_float32(vf).?[0..8]);

        // Unaligned byte offset (4 bytes) slice viewed as complex64 (8-byte aligned).
        const f5_vals = [_]f32{ 99.0, 1.5, -2.5, 3.5, -4.5 };
        const f5 = test_operands.mlxValues(&f5_vals, &[_]c_int{5}, .float32);
        defer _ = m.mlx_array_free(f5);
        var sl = m.mlx_array_new();
        defer _ = m.mlx_array_free(sl);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&sl, f5, &[_]c_int{1}, 1, &[_]c_int{5}, 1, &[_]c_int{1}, 1, gpu));
        var unal = m.mlx_array_new();
        defer _ = m.mlx_array_free(unal);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_view(&unal, sl, .complex64, gpu));
        try readC64F32(unal, 2, &buf);
        try std.testing.expectEqualSlices(f32, f5_vals[1..5], buf[0..4]);

        // Lazy zeros -> view(complex64) must materialize before assertDTypeInvariant.
        var lz = m.mlx_array_new();
        defer _ = m.mlx_array_free(lz);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&lz, &[_]c_int{4}, 1, .float32, gpu));
        var lvc = m.mlx_array_new();
        defer _ = m.mlx_array_free(lvc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_view(&lvc, lz, .complex64, gpu));
        try readC64F32(lvc, 2, &buf);
        try std.testing.expectEqualSlices(f32, &.{ 0, 0, 0, 0 }, buf[0..4]);

        // Indivisible last dim refused.
        var bad = m.mlx_array_new();
        defer _ = m.mlx_array_free(bad);
        try std.testing.expect(m.mlx_view(&bad, f5, .complex64, gpu) != 0);
        m.dropLatchedErrorUnless(false);
    }

    // 6. flip (GPU + host-only CPU -> GPU upload safety), negative (GPU + CPU incl. -0.0), stop_gradient
    {
        var fl_gpu = m.mlx_array_new();
        defer _ = m.mlx_array_free(fl_gpu);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_flip(&fl_gpu, c23, gpu));
        try readC64F32(fl_gpu, 6, &buf);
        const want_flip = [_]f32{ -1.0, 2.0, 6.25, -7.5, 0.0, -0.0, -4.0, 5.0, 3.5, 0.25, 1.0, -2.0 };
        try std.testing.expectEqualSlices(f32, &want_flip, buf[0..12]);

        // Host-only complex64 -> flip on CPU -> negative on GPU exercises ensureGpuComplex64Box on host box.
        var host_z = m.mlx_array_new();
        defer _ = m.mlx_array_free(host_z);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&host_z, c23, cpu));
        var fl_cpu = m.mlx_array_new();
        defer _ = m.mlx_array_free(fl_cpu);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_flip_axis(&fl_cpu, host_z, 1, cpu));
        var neg_gpu = m.mlx_array_new();
        defer _ = m.mlx_array_free(neg_gpu);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_negative(&neg_gpu, fl_cpu, gpu));
        try readC64F32(neg_gpu, 6, &buf);
        const want_neg_fl = [_]f32{ 4.0, -5.0, -3.5, -0.25, -1.0, 2.0, 1.0, -2.0, -6.25, 7.5, -0.0, 0.0 };
        for (want_neg_fl, buf[0..12]) |w, got| {
            try std.testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(got)));
        }

        // Negative on CPU stream directly preserves -0.0 sign bit too.
        var neg_cpu = m.mlx_array_new();
        defer _ = m.mlx_array_free(neg_cpu);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_negative(&neg_cpu, c23, cpu));
        try readC64F32(neg_cpu, 6, &buf);
        for (base_vals, buf[0..12]) |v, got| {
            try std.testing.expectEqual(@as(u32, @bitCast(-v)), @as(u32, @bitCast(got)));
        }

        var sg = m.mlx_array_new();
        defer _ = m.mlx_array_free(sg);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_stop_gradient(&sg, c23, gpu));
        try readC64F32(sg, 6, &buf);
        try std.testing.expectEqualSlices(f32, &base_vals, buf[0..12]);
    }

    // 7. full, full_like, ones, ones_like, empty, tile, repeat, concatenate, stack, roll, split, unstack
    {
        const sc_val = [_]f32{ 1.5, -2.25 };
        const sc = test_operands.mlxValues(&sc_val, &[_]c_int{}, .complex64);
        defer _ = m.mlx_array_free(sc);
        var fu = m.mlx_array_new();
        defer _ = m.mlx_array_free(fu);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&fu, &[_]c_int{ 2, 2 }, 2, sc, .complex64, gpu));
        try readC64F32(fu, 4, &buf);
        for (0..4) |i| {
            try std.testing.expectEqual(@as(f32, 1.5), buf[i * 2]);
            try std.testing.expectEqual(@as(f32, -2.25), buf[i * 2 + 1]);
        }

        var flk = m.mlx_array_new();
        defer _ = m.mlx_array_free(flk);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_full_like(&flk, c23, sc, .complex64, gpu));
        try std.testing.expectEqual(@as(c_int, 2), m.mlx_array_dim(flk, 0));
        try std.testing.expectEqual(@as(c_int, 3), m.mlx_array_dim(flk, 1));

        var on = m.mlx_array_new();
        defer _ = m.mlx_array_free(on);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones_like(&on, fu, gpu));
        try readC64F32(on, 4, &buf);
        for (0..4) |i| {
            try std.testing.expectEqual(@as(f32, 1.0), buf[i * 2]);
            try std.testing.expectEqual(@as(f32, 0.0), buf[i * 2 + 1]);
        }

        var em = m.mlx_array_new();
        defer _ = m.mlx_array_free(em);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_empty(&em, &[_]c_int{ 2, 3 }, 2, .complex64, gpu));
        try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(em));

        // tile, repeat, concatenate (mixed c64+f32), stack, roll
        var tl = m.mlx_array_new();
        defer _ = m.mlx_array_free(tl);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_tile(&tl, on, &[_]c_int{ 1, 2 }, 2, gpu));
        try std.testing.expectEqual(@as(c_int, 4), m.mlx_array_dim(tl, 1));

        var rp = m.mlx_array_new();
        defer _ = m.mlx_array_free(rp);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_repeat_axis(&rp, fu, 2, 1, gpu));
        try std.testing.expectEqual(@as(c_int, 4), m.mlx_array_dim(rp, 1));

        const f22_vals = [_]f32{ 10.0, 20.0, 30.0, 40.0 };
        const f22 = test_operands.mlxValues(&f22_vals, &[_]c_int{ 2, 2 }, .float32);
        defer _ = m.mlx_array_free(f22);
        const cvec = m.mlx_vector_array_new_data(&[_]m.mlx_array{ fu, f22 }, 2);
        defer _ = m.mlx_vector_array_free(cvec);
        var cat = m.mlx_array_new();
        defer _ = m.mlx_array_free(cat);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&cat, cvec, 1, gpu));
        try std.testing.expectEqual(@as(c_int, 4), m.mlx_array_dim(cat, 1));
        try readC64F32(cat, 8, &buf);
        try std.testing.expectEqualSlices(f32, &.{ 1.5, -2.25, 1.5, -2.25, 10.0, 0.0, 20.0, 0.0 }, buf[0..8]);

        var rl = m.mlx_array_new();
        defer _ = m.mlx_array_free(rl);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_roll_axis(&rl, cat, &[_]c_int{1}, 1, 1, gpu));
        try readC64F32(rl, 8, &buf);
        try std.testing.expectEqualSlices(f32, &.{ 20.0, 0.0, 1.5, -2.25, 1.5, -2.25, 10.0, 0.0 }, buf[0..8]);

        var parts = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(parts);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_unstack(&parts, c23, gpu));
        try std.testing.expectEqual(@as(usize, 2), m.mlx_vector_array_size(parts));

        // fftshift, ifftshift, and pad (constant + edge) on complex64 GPU stream.
        var pbuf: [16]f32 = undefined;
        var fsh = m.mlx_array_new();
        defer _ = m.mlx_array_free(fsh);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fft_fftshift(&fsh, c23, &[_]c_int{ 0, 1 }, 2, gpu));
        try readC64F32(fsh, 6, pbuf[0..12]);
        try std.testing.expectEqualSlices(f32, &.{ -1.0, 2.0, 0.0, -0.0, 6.25, -7.5, -4.0, 5.0, 1.0, -2.0, 3.5, 0.25 }, pbuf[0..12]);

        var ifsh = m.mlx_array_new();
        defer _ = m.mlx_array_free(ifsh);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fft_ifftshift(&ifsh, fsh, &[_]c_int{ 0, 1 }, 2, gpu));
        try readC64F32(ifsh, 6, pbuf[0..12]);
        try std.testing.expectEqualSlices(f32, &base_vals, pbuf[0..12]);

        var pc = m.mlx_array_new();
        defer _ = m.mlx_array_free(pc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad(&pc, c23, &[_]c_int{1}, 1, &[_]c_int{1}, 1, &[_]c_int{0}, 1, sc, "constant", gpu));
        try std.testing.expectEqual(@as(c_int, 4), m.mlx_array_dim(pc, 1));
        try readC64F32(pc, 8, &pbuf);
        try std.testing.expectEqualSlices(f32, &.{ 1.5, -2.25, 1.0, -2.0, 3.5, 0.25, -4.0, 5.0, 1.5, -2.25, 0.0, -0.0, 6.25, -7.5, -1.0, 2.0 }, pbuf[0..16]);

        var pe = m.mlx_array_new();
        defer _ = m.mlx_array_free(pe);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad(&pe, c23, &[_]c_int{1}, 1, &[_]c_int{1}, 1, &[_]c_int{0}, 1, sc, "edge", gpu));
        try readC64F32(pe, 8, &pbuf);
        try std.testing.expectEqualSlices(f32, &.{ 1.0, -2.0, 1.0, -2.0, 3.5, 0.25, -4.0, 5.0, 0.0, -0.0, 0.0, -0.0, 6.25, -7.5, -1.0, 2.0 }, pbuf[0..16]);
    }
}

test "gpu: #1468 nvfp4 quantized_matmul odd scales byte offset declines qmv_mma/qmv_nax" {
    const m = qs.mlx;
    const alloc = std.testing.allocator;
    const ctx = try m.getContext();
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    var case = try test_operands.Case.init(ctx, alloc, .{ .seed = 0x1468_50ff });
    defer case.deinit();
    _ = try case.dims(.{ .M = 16, .N = 1056, .K = 1024 });

    const M: usize = 16;
    const N: usize = 1056;
    const K: usize = 1024;
    const sc_cols: usize = K / 16;
    const sc_elems: usize = N * sc_cols;

    const x_h = try alloc.alloc(f32, M * K);
    defer alloc.free(x_h);
    const w_h = try alloc.alloc(f32, N * K);
    defer alloc.free(w_h);
    // Exact power-of-two values varying sharply across adjacent 16-element groups so
    // consecutive uint8 scale bytes differ; any 2-byte misaligned scale load is off by >30%.
    for (0..M) |r| {
        for (0..K) |c| x_h[r * K + c] = if (((r + c) & 1) == 0) 0.125 else 0.0625;
    }
    for (0..N) |r| {
        for (0..K) |c| {
            const grp = c / 16;
            w_h[r * K + c] = if (((r + grp) & 1) == 0) 0.5 else 4.0;
        }
    }

    const x_f32 = (try case.mlxInput("off_x", .float32, &.{ @intCast(M), @intCast(K) }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = x_h } })).mlx_arr.?;
    const w_f32 = (try case.mlxInput("off_w", .float32, &.{ @intCast(N), @intCast(K) }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = w_h } })).mlx_arr.?;
    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);

    for ([_]m.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        var x_dt = m.mlx_array_new();
        defer _ = m.mlx_array_free(x_dt);
        var w_dt = m.mlx_array_new();
        defer _ = m.mlx_array_free(w_dt);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&x_dt, x_f32, dt, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&w_dt, w_f32, dt, s));

        var qv = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(qv);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&qv, w_dt, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", none, s));
        var wq = m.mlx_array_new();
        defer _ = m.mlx_array_free(wq);
        var sc0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(sc0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&wq, qv, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&sc0, qv, 1));

        // Build contiguous uint8 scales view with byteOffset == 1 (1-byte prefix slice + reshape).
        var sc_flat = m.mlx_array_new();
        defer _ = m.mlx_array_free(sc_flat);
        var pad1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(pad1);
        var cat = m.mlx_array_new();
        defer _ = m.mlx_array_free(cat);
        var sc_sl = m.mlx_array_new();
        defer _ = m.mlx_array_free(sc_sl);
        var sc1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(sc1);
        const flat_sh = [_]c_int{@intCast(sc_elems)};
        const pad_sh = [_]c_int{1};
        const sc_sh = [_]c_int{ @intCast(N), @intCast(sc_cols) };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&sc_flat, sc0, &flat_sh, 1, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&pad1, &pad_sh, 1, .uint8, s));
        const cat_in = m.mlx_vector_array_new_data(&.{ pad1, sc_flat }, 2);
        defer _ = m.mlx_vector_array_free(cat_in);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&cat, cat_in, 0, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&sc_sl, cat, &.{1}, 1, &.{@intCast(1 + sc_elems)}, 1, &.{1}, 1, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&sc1, sc_sl, &sc_sh, 2, s));

        var ref = m.mlx_array_new();
        defer _ = m.mlx_array_free(ref);
        var got = m.mlx_array_new();
        defer _ = m.mlx_array_free(got);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&ref, x_dt, wq, sc0, none, true, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&got, x_dt, wq, sc1, none, true, m.mlx_optional_int.some(16), m.mlx_optional_int.some(4), "nvfp4", s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ref));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(got));

        var ref_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(ref_f32);
        var got_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(got_f32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&ref_f32, ref, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&got_f32, got, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ref_f32));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(got_f32));
        const rp = m.mlx_array_data_float32(ref_f32).?[0 .. M * N];
        const gp = m.mlx_array_data_float32(got_f32).?[0 .. M * N];
        for (rp, gp) |rv, gv| {
            try std.testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
        }
    }

    try case.finish();
}

test "gpu: #1484 fast metal_kernel math_mode (safe vs fast with reused name)" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const in_names_raw = [_][*:0]const u8{"inp"};
    const out_names_raw = [_][*:0]const u8{"out"};
    const in_names = m.mlx_vector_string_new_data(&in_names_raw, 1);
    defer _ = m.mlx_vector_string_free(in_names);
    const out_names = m.mlx_vector_string_new_data(&out_names_raw, 1);
    defer _ = m.mlx_vector_string_free(out_names);

    const src: [*:0]const u8 =
        \\uint elem = thread_position_in_grid.x;
        \\#if defined(__FAST_MATH__) && __FAST_MATH__
        \\out[elem] = 1.0f;
        \\#else
        \\out[elem] = 0.0f;
        \\#endif
    ;

    const a = test_operands.mlxValues(&[_]f32{ 0.0, 0.0, 0.0, 0.0 }, &[_]c_int{4}, .float32);
    defer _ = m.mlx_array_free(a);
    const in_vec = m.mlx_vector_array_new_value(a);
    defer _ = m.mlx_vector_array_free(in_vec);

    const modes = [_]struct { mode: c_int, expected: f32 }{
        .{ .mode = 0, .expected = 0.0 },
        .{ .mode = 2, .expected = 1.0 },
    };
    for (modes) |tc| {
        const k = m.mlx_fast_metal_kernel_new("qs_test_math_mode_1484", in_names, out_names, src, "", true, false);
        try std.testing.expect(k.ctx != null);
        defer _ = m.mlx_fast_metal_kernel_free(k);

        // Relaxed (1) and unknown (9) must fail closed before apply.
        try std.testing.expectError(error.UnsupportedOperation, m.setFastMetalKernelMathMode(k.ctx, 1));
        try std.testing.expectError(error.UnsupportedOperation, m.setFastMetalKernelMathMode(k.ctx, 9));
        try m.setFastMetalKernelMathMode(k.ctx, tc.mode);

        const cfg = m.mlx_fast_metal_kernel_config_new();
        defer _ = m.mlx_fast_metal_kernel_config_free(cfg);
        const out_shape = [_]c_int{4};
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, 1, .float32));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(cfg, 4, 1, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_thread_group(cfg, 4, 1, 1));

        var res = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(res);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&res, k, in_vec, cfg, s));
        // Post-apply mutation must be refused.
        try std.testing.expectError(error.UnsupportedOperation, m.setFastMetalKernelMathMode(k.ctx, tc.mode));

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&out, res, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
        const got = m.mlx_array_data_float32(out).?[0..4];
        for (got) |v| try std.testing.expectEqual(tc.expected, v);
    }
}

test "gpu: #1484 fast gated_delta_update intermediate_states and state_at" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const ctx = try m.getContext();

    const Cases = [_]struct { B: i32, T: i32, Hk: i32, Hv: i32, Dk: i32, Dv: i32, c: c_int }{
        // Metal seq_gated_delta kernel path (Dk=Dv=128, Hk=Hv=16)
        .{ .B = 2, .T = 3, .Hk = 16, .Hv = 16, .Dk = 128, .Dv = 128, .c = 2 },
        // Fallback path (Dk=Dv=64, Hk=4, Hv=8)
        .{ .B = 2, .T = 4, .Hk = 4, .Hv = 8, .Dk = 64, .Dv = 64, .c = 2 },
    };

    for (Cases, 0..) |tc, ci| {
        var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x1484_0010 +% ci });
        defer case.deinit();

        const q = (try case.mlxInput("q", .float32, &.{ tc.B, tc.T, tc.Hk, tc.Dk }, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
        const k = (try case.mlxInput("k", .float32, &.{ tc.B, tc.T, tc.Hk, tc.Dk }, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
        const v = (try case.mlxInput("v", .float32, &.{ tc.B, tc.T, tc.Hv, tc.Dv }, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
        const g_raw = (try case.mlxInput("g", .float32, &.{ tc.B, tc.T, tc.Hv }, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
        const b_raw = (try case.mlxInput("b", .float32, &.{ tc.B, tc.T, tc.Hv }, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;
        const h0 = (try case.mlxInput("h0", .float32, &.{ tc.B, tc.Hv, tc.Dv, tc.Dk }, .{ .layout = .packed_no_contract, .set = .seeded })).mlx_arr.?;

        var g = m.mlx_array_new();
        var b = m.mlx_array_new();
        defer _ = m.mlx_array_free(g);
        defer _ = m.mlx_array_free(b);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sigmoid(&g, g_raw, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sigmoid(&b, b_raw, s));

        const no_mask = m.mlx_array_new();
        defer _ = m.mlx_array_free(no_mask);

        // Per-step reference via mlx_fast_gated_delta_update.
        const ys_ref = m.mlx_vector_array_new();
        const hs_ref = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(ys_ref);
        defer _ = m.mlx_vector_array_free(hs_ref);
        var h_cur = m.mlx_array_new();
        defer _ = m.mlx_array_free(h_cur);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_set(&h_cur, h0));

        var t: c_int = 0;
        while (t < tc.T) : (t += 1) {
            var qt = m.mlx_array_new();
            var kt = m.mlx_array_new();
            var vt = m.mlx_array_new();
            var gt = m.mlx_array_new();
            var bt = m.mlx_array_new();
            defer _ = m.mlx_array_free(qt);
            defer _ = m.mlx_array_free(kt);
            defer _ = m.mlx_array_free(vt);
            defer _ = m.mlx_array_free(gt);
            defer _ = m.mlx_array_free(bt);
            const ones4 = [_]c_int{ 1, 1, 1, 1 };
            const ones3 = [_]c_int{ 1, 1, 1 };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&qt, q, &[_]c_int{ 0, t, 0, 0 }, 4, &[_]c_int{ tc.B, t + 1, tc.Hk, tc.Dk }, 4, &ones4, 4, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&kt, k, &[_]c_int{ 0, t, 0, 0 }, 4, &[_]c_int{ tc.B, t + 1, tc.Hk, tc.Dk }, 4, &ones4, 4, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&vt, v, &[_]c_int{ 0, t, 0, 0 }, 4, &[_]c_int{ tc.B, t + 1, tc.Hv, tc.Dv }, 4, &ones4, 4, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&gt, g, &[_]c_int{ 0, t, 0 }, 3, &[_]c_int{ tc.B, t + 1, tc.Hv }, 3, &ones3, 3, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&bt, b, &[_]c_int{ 0, t, 0 }, 3, &[_]c_int{ tc.B, t + 1, tc.Hv }, 3, &ones3, 3, s));

            var step_out = m.mlx_vector_array_new();
            defer _ = m.mlx_vector_array_free(step_out);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_gated_delta_update(&step_out, qt, kt, vt, gt, bt, h_cur, no_mask, s));
            var yt = m.mlx_array_new();
            var ht = m.mlx_array_new();
            defer _ = m.mlx_array_free(yt);
            defer _ = m.mlx_array_free(ht);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&yt, step_out, 0));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&ht, step_out, 1));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_append_value(ys_ref, yt));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_append_value(hs_ref, ht));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_set(&h_cur, ht));
        }

        var y_ref = m.mlx_array_new();
        var h_ref = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_ref);
        defer _ = m.mlx_array_free(h_ref);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&y_ref, ys_ref, 1, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_stack_axis(&h_ref, hs_ref, 0, s));

        // 1. intermediate_states = true -> [T, B, Hv, Dv, Dk] bit-exact match.
        var res_all = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(res_all);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_gated_delta_update_states(&res_all, q, k, v, g, b, h0, no_mask, false, 0, true, s));
        var y_all = m.mlx_array_new();
        var h_all = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_all);
        defer _ = m.mlx_array_free(h_all);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&y_all, res_all, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&h_all, res_all, 1));
        try std.testing.expectEqual(@as(usize, 5), m.mlx_array_ndim(h_all));
        try std.testing.expectEqualSlices(c_int, &.{ tc.T, tc.B, tc.Hv, tc.Dv, tc.Dk }, m.mlx_array_shape(h_all)[0..5]);

        // 2. state_at = tc.c -> [2, B, Hv, Dv, Dk] bit-exact match with [c-1, T-1].
        var res_at = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(res_at);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_gated_delta_update_states(&res_at, q, k, v, g, b, h0, no_mask, true, tc.c, false, s));
        var y_at = m.mlx_array_new();
        var h_at = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_at);
        defer _ = m.mlx_array_free(h_at);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&y_at, res_at, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&h_at, res_at, 1));
        try std.testing.expectEqual(@as(usize, 5), m.mlx_array_ndim(h_at));
        try std.testing.expectEqualSlices(c_int, &.{ 2, tc.B, tc.Hv, tc.Dv, tc.Dk }, m.mlx_array_shape(h_at)[0..5]);

        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
        const y_n = m.mlx_array_size(y_ref);
        const h_n = m.mlx_array_size(h_ref);
        const state_n: usize = @intCast(tc.B * tc.Hv * tc.Dv * tc.Dk);
        const yr_f = m.mlx_array_data_float32(y_ref).?[0..y_n];
        const ya_f = m.mlx_array_data_float32(y_all).?[0..y_n];
        const yc_f = m.mlx_array_data_float32(y_at).?[0..y_n];
        const hr_f = m.mlx_array_data_float32(h_ref).?[0..h_n];
        const ha_f = m.mlx_array_data_float32(h_all).?[0..h_n];
        const hc_f = m.mlx_array_data_float32(h_at).?[0 .. 2 * state_n];
        try std.testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(yr_f)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(ya_f)));
        try std.testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(yr_f)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(yc_f)));
        try std.testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(hr_f)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(ha_f)));
        const idx0: usize = @intCast(tc.c - 1);
        const idx1: usize = @intCast(tc.T - 1);
        try std.testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(hr_f[idx0 * state_n .. (idx0 + 1) * state_n])), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(hc_f[0..state_n])));
        try std.testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(hr_f[idx1 * state_n .. (idx1 + 1) * state_n])), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(hc_f[state_n .. 2 * state_n])));

        try case.finish();
    }
}

test "gpu: #1484 complex64 unary math, predicates, where, reductions, scans, sort, random, io, indexing, matmul (GPU + CPU)" {
    const m = qs.mlx;
    const gpu = m.gpuStream();
    const cpu = m.mlx_default_cpu_stream_new();
    const C64 = extern struct { re: f32, im: f32 };
    const expectCloseC64 = struct {
        fn check(got: C64, want: C64, tol: f32) !void {
            if (std.math.isNan(want.re)) {
                try std.testing.expect(std.math.isNan(got.re));
            } else if (got.re != want.re) {
                try std.testing.expectApproxEqAbs(want.re, got.re, tol);
            }
            if (std.math.isNan(want.im)) {
                try std.testing.expect(std.math.isNan(got.im));
            } else if (got.im != want.im) {
                try std.testing.expectApproxEqAbs(want.im, got.im, tol);
            }
        }
    }.check;

    const readC64 = struct {
        fn slice(arr: m.mlx_array, n: usize) ![]const C64 {
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(arr));
            const raw: [*]const C64 = @ptrCast(@alignCast(m.mlx_array_data_uint8(arr) orelse return error.NullData));
            return raw[0..n];
        }
    }.slice;

    const makeCast = struct {
        fn build(vals: []const f32, sh: []const c_int, dt: m.mlx_dtype, st: m.mlx_stream) !m.mlx_array {
            const f = test_operands.mlxValues(vals, sh, .float32);
            defer _ = m.mlx_array_free(f);
            var out = m.mlx_array_new();
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&out, f, dt, st));
            return out;
        }
    }.build;

    // 1. Unary math + predicates + reciprocal + outer + logical_not + round (GPU vs CPU parity)
    {
        const vals = [_]f32{ 0.5, -0.25, -0.4, 0.3, 1.25, 0.75, 0.0, 0.0 };
        const a = test_operands.mlxValues(&vals, &[_]c_int{4}, .complex64);
        defer _ = m.mlx_array_free(a);

        const UnaryFn = *const fn (*m.mlx_array, m.mlx_array, m.mlx_stream) callconv(.c) c_int;
        const ops = [_]struct { name: []const u8, f: UnaryFn, tol: f32 }{
            .{ .name = "exp", .f = m.mlx_exp, .tol = 1e-5 },
            .{ .name = "log", .f = m.mlx_log, .tol = 1e-5 },
            .{ .name = "log1p", .f = m.mlx_log1p, .tol = 1e-5 },
            .{ .name = "log2", .f = m.mlx_log2, .tol = 1e-5 },
            .{ .name = "log10", .f = m.mlx_log10, .tol = 1e-5 },
            .{ .name = "tanh", .f = m.mlx_tanh, .tol = 1e-5 },
            .{ .name = "sqrt", .f = m.mlx_sqrt, .tol = 1e-5 },
            .{ .name = "rsqrt", .f = m.mlx_rsqrt, .tol = 1e-5 },
            .{ .name = "sign", .f = m.mlx_sign, .tol = 1e-5 },
            .{ .name = "cos", .f = m.mlx_cos, .tol = 1e-5 },
            .{ .name = "sin", .f = m.mlx_sin, .tol = 1e-5 },
            .{ .name = "square", .f = m.mlx_square, .tol = 1e-5 },
            .{ .name = "tan", .f = m.mlx_tan, .tol = 1e-4 },
            .{ .name = "arcsin", .f = m.mlx_arcsin, .tol = 1e-4 },
            .{ .name = "arccos", .f = m.mlx_arccos, .tol = 1e-4 },
            .{ .name = "arctan", .f = m.mlx_arctan, .tol = 1e-4 },
            .{ .name = "sinh", .f = m.mlx_sinh, .tol = 1e-5 },
            .{ .name = "cosh", .f = m.mlx_cosh, .tol = 1e-5 },
            .{ .name = "reciprocal", .f = m.mlx_reciprocal, .tol = 1e-5 },
        };
        // Use non-zero elements for log/rsqrt/reciprocal so no Inf/NaN mismatches between GPU/CPU.
        const nz_vals = [_]f32{ 0.5, -0.25, -0.4, 0.3, 0.6, 0.2, -0.25, -0.5 };
        const a_nz = test_operands.mlxValues(&nz_vals, &[_]c_int{4}, .complex64);
        defer _ = m.mlx_array_free(a_nz);
        for (ops) |op| {
            errdefer std.debug.print("unary op failed: {s}\n", .{op.name});
            var og = m.mlx_array_new();
            defer _ = m.mlx_array_free(og);
            var oc = m.mlx_array_new();
            defer _ = m.mlx_array_free(oc);
            try std.testing.expectEqual(@as(c_int, 0), op.f(&og, a_nz, gpu));
            try std.testing.expectEqual(@as(c_int, 0), op.f(&oc, a_nz, cpu));
            try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(og));
            try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(oc));
            const gs = try readC64(og, 4);
            const cs = try readC64(oc, 4);
            for (gs, cs) |g, c| try expectCloseC64(g, c, op.tol);
        }

        // round with decimals=0 and decimals=1
        for ([_]c_int{ 0, 1 }) |dec| {
            var og = m.mlx_array_new();
            defer _ = m.mlx_array_free(og);
            var oc = m.mlx_array_new();
            defer _ = m.mlx_array_free(oc);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_round(&og, a, dec, gpu));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_round(&oc, a, dec, cpu));
            const gs = try readC64(og, 4);
            const cs = try readC64(oc, 4);
            for (gs, cs) |g, c| try expectCloseC64(g, c, 1e-5);
        }

        // Exact Apple libc++ `std::complex<float>` CPU bit-parity regression checks:
        // sqrt(0.5-0.25j) = (0x3f3a48cd, 0xbe2fe732), tanh(0.5-0.25j) = (0x3ef891c9, 0xbe4acf0c),
        // exp(100+0j) = (inf, 0.0) (never (inf, nan)),
        // reciprocal(0.6+0.2j) = (0x3fbfffff, 0xbeffffff) (Apple FMA-fused divsc3; Zig divc3 gave 0x3fc00000).
        {
            const z0_v = [_]f32{ 0.5, -0.25, 100.0, 0.0, 0.6, 0.2 };
            const z0 = test_operands.mlxValues(&z0_v, &[_]c_int{3}, .complex64);
            defer _ = m.mlx_array_free(z0);
            var sq_c = m.mlx_array_new();
            defer _ = m.mlx_array_free(sq_c);
            var th_c = m.mlx_array_new();
            defer _ = m.mlx_array_free(th_c);
            var ex_c = m.mlx_array_new();
            defer _ = m.mlx_array_free(ex_c);
            var rc_c = m.mlx_array_new();
            defer _ = m.mlx_array_free(rc_c);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_sqrt(&sq_c, z0, cpu));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_tanh(&th_c, z0, cpu));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_exp(&ex_c, z0, cpu));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_reciprocal(&rc_c, z0, cpu));
            const sqs = try readC64(sq_c, 3);
            const ths = try readC64(th_c, 3);
            const exs = try readC64(ex_c, 3);
            const rcs = try readC64(rc_c, 3);
            try std.testing.expectEqual(@as(u32, 0x3f3a48cd), @as(u32, @bitCast(sqs[0].re)));
            try std.testing.expectEqual(@as(u32, 0xbe2fe732), @as(u32, @bitCast(sqs[0].im)));
            try std.testing.expectEqual(@as(u32, 0x3ef891c9), @as(u32, @bitCast(ths[0].re)));
            try std.testing.expectEqual(@as(u32, 0xbe4acf0c), @as(u32, @bitCast(ths[0].im)));
            try std.testing.expectEqual(@as(u32, 0x7f800000), @as(u32, @bitCast(exs[1].re)));
            try std.testing.expectEqual(@as(u32, 0x00000000), @as(u32, @bitCast(exs[1].im)));
            try std.testing.expectEqual(@as(u32, 0x3fbfffff), @as(u32, @bitCast(rcs[2].re)));
            try std.testing.expectEqual(@as(u32, 0xbeffffff), @as(u32, @bitCast(rcs[2].im)));
        }

        // outer, logical_not, astype(bool), predicates (isnan/isinf/isfinite/isposinf/isneginf/allclose)
        var out_o = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_o);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_outer(&out_o, a, a_nz, gpu));
        try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(out_o));
        try std.testing.expectEqual(@as(usize, 2), m.mlx_array_ndim(out_o));

        var ln = m.mlx_array_new();
        defer _ = m.mlx_array_free(ln);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_logical_not(&ln, a, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ln));
        const lnp = m.mlx_array_data_bool(ln).?[0..4];
        try std.testing.expectEqualSlices(bool, &.{ false, false, false, true }, lnp);

        const special = [_]f32{ 1.0, 2.0, std.math.nan(f32), 0.0, std.math.inf(f32), 0.0, -std.math.inf(f32), 0.0, 0.0, -std.math.inf(f32) };
        const sp = test_operands.mlxValues(&special, &[_]c_int{5}, .complex64);
        defer _ = m.mlx_array_free(sp);
        var p_nan = m.mlx_array_new();
        defer _ = m.mlx_array_free(p_nan);
        var p_inf = m.mlx_array_new();
        defer _ = m.mlx_array_free(p_inf);
        var p_fin = m.mlx_array_new();
        defer _ = m.mlx_array_free(p_fin);
        var p_pinf = m.mlx_array_new();
        defer _ = m.mlx_array_free(p_pinf);
        var p_ninf = m.mlx_array_new();
        defer _ = m.mlx_array_free(p_ninf);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_isnan(&p_nan, sp, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_isinf(&p_inf, sp, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_isfinite(&p_fin, sp, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_isposinf(&p_pinf, sp, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_isneginf(&p_ninf, sp, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(p_nan));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(p_inf));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(p_fin));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(p_pinf));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(p_ninf));
        try std.testing.expectEqualSlices(bool, &.{ false, true, false, false, false }, m.mlx_array_data_bool(p_nan).?[0..5]);
        try std.testing.expectEqualSlices(bool, &.{ false, false, true, true, true }, m.mlx_array_data_bool(p_inf).?[0..5]);
        try std.testing.expectEqualSlices(bool, &.{ true, false, false, false, false }, m.mlx_array_data_bool(p_fin).?[0..5]);
        try std.testing.expectEqualSlices(bool, &.{ false, false, true, false, false }, m.mlx_array_data_bool(p_pinf).?[0..5]);
        try std.testing.expectEqualSlices(bool, &.{ false, false, false, true, false }, m.mlx_array_data_bool(p_ninf).?[0..5]);

        var ac = m.mlx_array_new();
        defer _ = m.mlx_array_free(ac);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_allclose(&ac, a, a, 1e-5, 1e-8, false, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ac));
        try std.testing.expect(m.mlx_array_data_bool(ac).?[0]);
    }

    // 2. Exact Stock refusals on complex64
    {
        const vals = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
        const a = test_operands.mlxValues(&vals, &[_]c_int{2}, .complex64);
        defer _ = m.mlx_array_free(a);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expect(m.mlx_floor(&out, a, gpu) != 0);
        try std.testing.expect(m.mlx_ceil(&out, a, gpu) != 0);
        try std.testing.expect(m.mlx_expm1(&out, a, gpu) != 0);
        try std.testing.expect(m.mlx_sigmoid(&out, a, gpu) != 0);
        try std.testing.expect(m.mlx_erf(&out, a, gpu) != 0);
        try std.testing.expect(m.mlx_erfinv(&out, a, gpu) != 0);
        try std.testing.expect(m.mlx_arcsinh(&out, a, gpu) != 0);
        try std.testing.expect(m.mlx_arccosh(&out, a, gpu) != 0);
        try std.testing.expect(m.mlx_arctanh(&out, a, gpu) != 0);
        try std.testing.expect(m.mlx_remainder(&out, a, a, gpu) != 0);
        try std.testing.expect(m.mlx_arctan2(&out, a, a, gpu) != 0);
        try std.testing.expect(m.mlx_diag(&out, a, 0, gpu) != 0);
        m.dropLatchedErrorUnless(false);
    }

    // 3. Ternary `where` (GPU + CPU)
    {
        const cond = try makeCast(&[_]f32{ 1, 0, 1, 0 }, &[_]c_int{ 2, 2 }, .bool_, gpu);
        defer _ = m.mlx_array_free(cond);
        const xv = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
        const yv = [_]f32{ -1, -2, -3, -4 };
        const x = test_operands.mlxValues(&xv, &[_]c_int{ 2, 2 }, .complex64);
        defer _ = m.mlx_array_free(x);
        const y = test_operands.mlxValues(&yv, &[_]c_int{ 2, 2 }, .float32);
        defer _ = m.mlx_array_free(y);
        for ([_]m.mlx_stream{ gpu, cpu }) |st| {
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_where(&out, cond, x, y, st));
            try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(out));
            const got = try readC64(out, 4);
            try expectCloseC64(got[0], .{ .re = 1, .im = 2 }, 0);
            try expectCloseC64(got[1], .{ .re = -2, .im = 0 }, 0);
            try expectCloseC64(got[2], .{ .re = 5, .im = 6 }, 0);
            try expectCloseC64(got[3], .{ .re = -4, .im = 0 }, 0);
        }
    }

    // 4. Reductions & Stats: any, all, prod, min, max, sum, mean, var, std, median (GPU + CPU)
    {
        const vals = [_]f32{ 1, 2, 3, -1, 0, 0, 2, 4, -2, 1, 1, -1 };
        const a = test_operands.mlxValues(&vals, &[_]c_int{ 2, 3 }, .complex64);
        defer _ = m.mlx_array_free(a);
        for ([_]m.mlx_stream{ gpu, cpu }) |st| {
            var o_any = m.mlx_array_new();
            defer _ = m.mlx_array_free(o_any);
            var o_all = m.mlx_array_new();
            defer _ = m.mlx_array_free(o_all);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_any(&o_any, a, false, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_all(&o_all, a, false, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(o_any));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(o_all));
            try std.testing.expect(m.mlx_array_data_bool(o_any).?[0]);
            try std.testing.expect(!m.mlx_array_data_bool(o_all).?[0]);

            var o_prod = m.mlx_array_new();
            defer _ = m.mlx_array_free(o_prod);
            var o_min = m.mlx_array_new();
            defer _ = m.mlx_array_free(o_min);
            var o_max = m.mlx_array_new();
            defer _ = m.mlx_array_free(o_max);
            var o_mean = m.mlx_array_new();
            defer _ = m.mlx_array_free(o_mean);
            var o_var = m.mlx_array_new();
            defer _ = m.mlx_array_free(o_var);
            var o_std = m.mlx_array_new();
            defer _ = m.mlx_array_free(o_std);
            var o_med = m.mlx_array_new();
            defer _ = m.mlx_array_free(o_med);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_prod_axis(&o_prod, a, 1, false, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_min_axis(&o_min, a, 1, false, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_max_axis(&o_max, a, 1, false, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_mean_axis(&o_mean, a, 1, false, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_var(&o_var, a, false, 0, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_std(&o_std, a, false, 0, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_median_axis(&o_med, a, 1, false, st));
            try std.testing.expectEqual(m.mlx_dtype.float32, m.mlx_array_dtype(o_var));
            try std.testing.expectEqual(m.mlx_dtype.float32, m.mlx_array_dtype(o_std));
            const p = try readC64(o_prod, 2);
            // Row 0 has (0,0) -> prod = (0,0); Row 1: (2+4i)*(-2+1i)*(1-1i) = (-8-6i)*(1-1i) = (-14+2i)
            try expectCloseC64(p[0], .{ .re = 0, .im = 0 }, 1e-5);
            try expectCloseC64(p[1], .{ .re = -14, .im = 2 }, 1e-4);
            const mn = try readC64(o_min, 2);
            const mx = try readC64(o_max, 2);
            try expectCloseC64(mn[0], .{ .re = 0, .im = 0 }, 0);
            try expectCloseC64(mn[1], .{ .re = -2, .im = 1 }, 0);
            try expectCloseC64(mx[0], .{ .re = 3, .im = -1 }, 0);
            try expectCloseC64(mx[1], .{ .re = 2, .im = 4 }, 0);
            const med = try readC64(o_med, 2);
            try expectCloseC64(med[0], .{ .re = 1, .im = 2 }, 1e-5);
            try expectCloseC64(med[1], .{ .re = 1, .im = -1 }, 1e-5);
        }
    }

    // 5. Scans: cumsum, cumprod, cummin, cummax, logcumsumexp (GPU vs CPU parity)
    {
        const vals = [_]f32{ 1, 0.5, -0.5, 1.0, 2.0, -1.0, 0.25, 0.75, 1.5, -0.5, -1.0, 0.25 };
        const a = test_operands.mlxValues(&vals, &[_]c_int{ 2, 3 }, .complex64);
        defer _ = m.mlx_array_free(a);
        const no_dt: m.mlx_optional_dtype = .{ .value = .complex64, .has_value = false };
        for (0..5) |kind| {
            for ([_]bool{ false, true }) |rev| {
                for ([_]bool{ false, true }) |incl| {
                    var og = m.mlx_array_new();
                    defer _ = m.mlx_array_free(og);
                    var oc = m.mlx_array_new();
                    defer _ = m.mlx_array_free(oc);
                    const rc_g = switch (kind) {
                        0 => m.mlx_cumsum_axis(&og, a, 1, rev, incl, no_dt, gpu),
                        1 => m.mlx_cumprod_axis(&og, a, 1, rev, incl, no_dt, gpu),
                        2 => m.mlx_cummin_axis(&og, a, 1, rev, incl, gpu),
                        3 => m.mlx_cummax_axis(&og, a, 1, rev, incl, gpu),
                        else => m.mlx_logcumsumexp_axis(&og, a, 1, rev, incl, gpu),
                    };
                    const rc_c = switch (kind) {
                        0 => m.mlx_cumsum_axis(&oc, a, 1, rev, incl, no_dt, cpu),
                        1 => m.mlx_cumprod_axis(&oc, a, 1, rev, incl, no_dt, cpu),
                        2 => m.mlx_cummin_axis(&oc, a, 1, rev, incl, cpu),
                        3 => m.mlx_cummax_axis(&oc, a, 1, rev, incl, cpu),
                        else => m.mlx_logcumsumexp_axis(&oc, a, 1, rev, incl, cpu),
                    };
                    try std.testing.expectEqual(@as(c_int, 0), rc_g);
                    try std.testing.expectEqual(@as(c_int, 0), rc_c);
                    const gs = try readC64(og, 6);
                    const cs = try readC64(oc, 6);
                    for (gs, cs) |g, c| try expectCloseC64(g, c, 1e-4);
                }
            }
        }
    }

    // 6. Sort, Argsort, Partition, TopK, Unique (GPU vs CPU parity, incl. multi-block N=2048)
    {
        const vals = [_]f32{ 2, 1, 1, 3, 1, -2, -1, 0, 2, 1, std.math.nan(f32), 0 };
        const a = test_operands.mlxValues(&vals, &[_]c_int{6}, .complex64);
        defer _ = m.mlx_array_free(a);
        var sg = m.mlx_array_new();
        defer _ = m.mlx_array_free(sg);
        var sc = m.mlx_array_new();
        defer _ = m.mlx_array_free(sc);
        var ag = m.mlx_array_new();
        defer _ = m.mlx_array_free(ag);
        var ac = m.mlx_array_new();
        defer _ = m.mlx_array_free(ac);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sort_axis(&sg, a, 0, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sort_axis(&sc, a, 0, cpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argsort_axis(&ag, a, 0, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argsort_axis(&ac, a, 0, cpu));
        const sgs = try readC64(sg, 6);
        const scs = try readC64(sc, 6);
        for (sgs, scs) |g, c| try expectCloseC64(g, c, 0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ag));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ac));
        try std.testing.expectEqualSlices(u32, m.mlx_array_data_uint32(ac).?[0..6], m.mlx_array_data_uint32(ag).?[0..6]);

        // topk
        var tk = m.mlx_array_new();
        defer _ = m.mlx_array_free(tk);
        const no_nan = [_]f32{ 2, 1, 1, 3, 1, -2, -1, 0, 5, -1, 0, 2 };
        const a2 = test_operands.mlxValues(&no_nan, &[_]c_int{6}, .complex64);
        defer _ = m.mlx_array_free(a2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_topk_axis(&tk, a2, 2, 0, gpu));
        const tks = try readC64(tk, 2);
        try expectCloseC64(tks[0], .{ .re = 2, .im = 1 }, 0);
        try expectCloseC64(tks[1], .{ .re = 5, .im = -1 }, 0);

        // Multi-block sort (N=2048) GPU vs CPU
        const big_n: usize = 2048;
        var big_vals: [big_n * 2]f32 = undefined;
        for (0..big_n) |i| {
            big_vals[2 * i] = @floatFromInt(@as(i32, @intCast((i * 73) % 199)) - 100);
            big_vals[2 * i + 1] = @floatFromInt(@as(i32, @intCast((i * 37) % 101)) - 50);
        }
        const ab = test_operands.mlxValues(&big_vals, &[_]c_int{@intCast(big_n)}, .complex64);
        defer _ = m.mlx_array_free(ab);
        var bsg = m.mlx_array_new();
        defer _ = m.mlx_array_free(bsg);
        var bsc = m.mlx_array_new();
        defer _ = m.mlx_array_free(bsc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sort_axis(&bsg, ab, 0, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sort_axis(&bsc, ab, 0, cpu));
        const bgs = try readC64(bsg, big_n);
        const bcs = try readC64(bsc, big_n);
        for (bgs, bcs) |g, c| try expectCloseC64(g, c, 0);
    }

    // 7. Random normal (complex64)
    {
        var key = m.mlx_array_new();
        defer _ = m.mlx_array_free(key);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_key(&key, 42));
        var rn = m.mlx_array_new();
        defer _ = m.mlx_array_free(rn);
        const sh = [_]c_int{ 4, 8 };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal(&rn, &sh, 2, .complex64, 0.0, 1.0, key, gpu));
        try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(rn));
        const rns = try readC64(rn, 32);
        var nonzero_re: usize = 0;
        var nonzero_im: usize = 0;
        for (rns) |z| {
            try std.testing.expect(std.math.isFinite(z.re) and std.math.isFinite(z.im));
            if (z.re != 0) nonzero_re += 1;
            if (z.im != 0) nonzero_im += 1;
        }
        try std.testing.expect(nonzero_re > 20 and nonzero_im > 20);
    }

    // 8. Save & Load (.npy + .safetensors C64 + big-endian >c8)
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const alloc = std.testing.allocator;
        const vals = [_]f32{ 1.5, -2.25, 3.0, 4.5, -0.5, 0.25, 7.0, -8.0 };
        const a = test_operands.mlxValues(&vals, &[_]c_int{ 2, 2 }, .complex64);
        defer _ = m.mlx_array_free(a);

        // .npy round-trip
        const npy_p = try loadTmpPath(tmp, "c64_rt.npy");
        defer alloc.free(npy_p);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_save(npy_p.ptr, a));
        var loaded = m.mlx_array_new();
        defer _ = m.mlx_array_free(loaded);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_load(&loaded, npy_p.ptr, gpu));
        try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(loaded));
        const ls = try readC64(loaded, 4);
        for (0..4) |i| try expectCloseC64(ls[i], .{ .re = vals[2 * i], .im = vals[2 * i + 1] }, 0);

        // .safetensors C64 round-trip
        const st_p = try loadTmpPath(tmp, "c64_rt.safetensors");
        defer alloc.free(st_p);
        const smap = m.mlx_map_string_to_array_new();
        defer _ = m.mlx_map_string_to_array_free(smap);
        const mmeta = m.mlx_map_string_to_string_new();
        defer _ = m.mlx_map_string_to_string_free(mmeta);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(smap, "z", a));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_save_safetensors(st_p.ptr, smap, mmeta));
        var lmap = m.mlx_map_string_to_array_new();
        defer _ = m.mlx_map_string_to_array_free(lmap);
        var lmeta = m.mlx_map_string_to_string_new();
        defer _ = m.mlx_map_string_to_string_free(lmeta);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_load_safetensors(&lmap, &lmeta, st_p.ptr, gpu));
        var lz = m.mlx_array_new();
        defer _ = m.mlx_array_free(lz);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_get(&lz, lmap, "z"));
        try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(lz));
        const lzs = try readC64(lz, 4);
        for (0..4) |i| try expectCloseC64(lzs[i], .{ .re = vals[2 * i], .im = vals[2 * i + 1] }, 0);

        // Big-endian >c8 npy load (matches Stock MLX `Load::eval_cpu` `swap_endianness<8>`)
        var be_bytes: [16]u8 = undefined;
        const raw_le = std.mem.sliceAsBytes(vals[0..4]);
        @memcpy(&be_bytes, raw_le);
        std.mem.reverse(u8, be_bytes[0..8]);
        std.mem.reverse(u8, be_bytes[8..16]);
        try writeNpy(tmp, "be_c8", 1, "{'descr': '>c8', 'fortran_order': False, 'shape': (2,), }", &be_bytes);
        const be_p = try loadTmpPath(tmp, "be_c8");
        defer alloc.free(be_p);
        var be_arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(be_arr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_load(&be_arr, be_p.ptr, gpu));
        const bes = try readC64(be_arr, 2);
        try expectCloseC64(bes[0], .{ .re = 1.5, .im = -2.25 }, 0);
        try expectCloseC64(bes[1], .{ .re = 3.0, .im = 4.5 }, 0);

        // Fortran-order <c8 npy load (shape (2, 2), transposed view matching Stock)
        try writeNpy(tmp, "f_c8", 1, "{'descr': '<c8', 'fortran_order': True, 'shape': (2, 2), }", std.mem.sliceAsBytes(&vals));
        const f_p = try loadTmpPath(tmp, "f_c8");
        defer alloc.free(f_p);
        var f_arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(f_arr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_load(&f_arr, f_p.ptr, gpu));
        var f_cont = m.mlx_array_new();
        defer _ = m.mlx_array_free(f_cont);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&f_cont, f_arr, false, gpu));
        const fs = try readC64(f_cont, 4);
        // Column-major [(1.5,-2.25), (3.0,4.5), (-0.5,0.25), (7.0,-8.0)] -> row-major [[e0, e2], [e1, e3]]
        try expectCloseC64(fs[0], .{ .re = 1.5, .im = -2.25 }, 0);
        try expectCloseC64(fs[1], .{ .re = -0.5, .im = 0.25 }, 0);
        try expectCloseC64(fs[2], .{ .re = 3.0, .im = 4.5 }, 0);
        try expectCloseC64(fs[3], .{ .re = 7.0, .im = -8.0 }, 0);
    }

    // 9. Indexing: take, take_axis, take_along_axis, scatter_add, scatter_add_axis, scatter(CPU), diag
    {
        const vals = [_]f32{ 1, 10, 2, 20, 3, 30, 4, 40, 5, 50, 6, 60 };
        const a = test_operands.mlxValues(&vals, &[_]c_int{ 2, 3 }, .complex64);
        defer _ = m.mlx_array_free(a);
        const idx = try makeCast(&[_]f32{ 2, 0 }, &[_]c_int{2}, .int32, gpu);
        defer _ = m.mlx_array_free(idx);

        for ([_]m.mlx_stream{ gpu, cpu }) |st| {
            var tk = m.mlx_array_new();
            defer _ = m.mlx_array_free(tk);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_axis(&tk, a, idx, 1, st));
            var tk_c = m.mlx_array_new();
            defer _ = m.mlx_array_free(tk_c);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&tk_c, tk, false, st));
            const tks = try readC64(tk_c, 4);
            try expectCloseC64(tks[0], .{ .re = 3, .im = 30 }, 0);
            try expectCloseC64(tks[1], .{ .re = 1, .im = 10 }, 0);
            try expectCloseC64(tks[2], .{ .re = 6, .im = 60 }, 0);
            try expectCloseC64(tks[3], .{ .re = 4, .im = 40 }, 0);

            const taa_i = try makeCast(&[_]f32{ 2, 1, 0, 2 }, &[_]c_int{ 2, 2 }, .int32, gpu);
            defer _ = m.mlx_array_free(taa_i);
            var taa = m.mlx_array_new();
            defer _ = m.mlx_array_free(taa);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_along_axis(&taa, a, taa_i, 1, st));
            const taas = try readC64(taa, 4);
            try expectCloseC64(taas[0], .{ .re = 3, .im = 30 }, 0);
            try expectCloseC64(taas[1], .{ .re = 2, .im = 20 }, 0);

            // scatter_add & scatter_add_axis (work on both GPU and CPU!)
            const sc_i = try makeCast(&[_]f32{ 0, 0, 1 }, &[_]c_int{3}, .int32, gpu);
            defer _ = m.mlx_array_free(sc_i);
            const sc_u_v = [_]f32{ 1, 2, 3, 4, 5, 6 };
            const sc_u = test_operands.mlxValues(&sc_u_v, &[_]c_int{ 3, 1 }, .complex64);
            defer _ = m.mlx_array_free(sc_u);
            var z3 = m.mlx_array_new();
            defer _ = m.mlx_array_free(z3);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&z3, &[_]c_int{3}, 1, .complex64, st));
            const sc_vec = m.mlx_vector_array_new_data(&.{sc_i}, 1);
            defer _ = m.mlx_vector_array_free(sc_vec);
            var sc_out = m.mlx_array_new();
            defer _ = m.mlx_array_free(sc_out);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_scatter_add(&sc_out, z3, sc_vec, sc_u, &[_]c_int{0}, 1, st));
            const scs = try readC64(sc_out, 3);
            try expectCloseC64(scs[0], .{ .re = 4, .im = 6 }, 1e-5);
            try expectCloseC64(scs[1], .{ .re = 5, .im = 6 }, 1e-5);
            try expectCloseC64(scs[2], .{ .re = 0, .im = 0 }, 0);

            var saa_out = m.mlx_array_new();
            defer _ = m.mlx_array_free(saa_out);
            const saa_u = test_operands.mlxValues(&sc_u_v, &[_]c_int{3}, .complex64);
            defer _ = m.mlx_array_free(saa_u);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_scatter_add_axis(&saa_out, z3, sc_i, saa_u, 0, st));
            const saas = try readC64(saa_out, 3);
            try expectCloseC64(saas[0], .{ .re = 4, .im = 6 }, 1e-5);
            try expectCloseC64(saas[1], .{ .re = 5, .im = 6 }, 1e-5);
        }

        // Non-Sum scatter refused on GPU, succeeds on CPU; diag(0-size) succeeds GPU+CPU; diag(1D) succeeds CPU.
        {
            var z0 = m.mlx_array_new();
            defer _ = m.mlx_array_free(z0);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&z0, &[_]c_int{0}, 1, .complex64, gpu));
            var d0 = m.mlx_array_new();
            defer _ = m.mlx_array_free(d0);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_diag(&d0, z0, 2, gpu));
            try std.testing.expectEqual(@as(c_int, 2), m.mlx_array_dim(d0, 0));
            try std.testing.expectEqual(@as(c_int, 2), m.mlx_array_dim(d0, 1));

            const d1_v = [_]f32{ 1, 2, 3, 4 };
            const d1 = test_operands.mlxValues(&d1_v, &[_]c_int{2}, .complex64);
            defer _ = m.mlx_array_free(d1);
            var d1_cpu = m.mlx_array_new();
            defer _ = m.mlx_array_free(d1_cpu);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_diag(&d1_cpu, d1, 0, cpu));
            const d1s = try readC64(d1_cpu, 4);
            try expectCloseC64(d1s[0], .{ .re = 1, .im = 2 }, 0);
            try expectCloseC64(d1s[1], .{ .re = 0, .im = 0 }, 0);
            try expectCloseC64(d1s[2], .{ .re = 0, .im = 0 }, 0);
            try expectCloseC64(d1s[3], .{ .re = 3, .im = 4 }, 0);
        }
    }

    // 10. Matmul & addmm: GEMV, Steel fused, Steel split-K, batched, mixed float32, GPU vs CPU
    {
        const shapes = [_][3]usize{
            .{ 1, 1, 17 }, // M=1, N=1 (GEMV, never dot_product)
            .{ 1, 13, 29 }, // GEMV M=1
            .{ 13, 1, 29 }, // GEMV N=1
            .{ 17, 19, 23 }, // Steel fused
            .{ 16, 16, 512 }, // Steel split-K (complex64 partials!)
        };
        for (shapes) |sh| {
            const M = sh[0];
            const N = sh[1];
            const K = sh[2];
            const alloc = std.testing.allocator;
            const av = try alloc.alloc(f32, M * K * 2);
            defer alloc.free(av);
            const bv = try alloc.alloc(f32, K * N * 2);
            defer alloc.free(bv);
            const cv = try alloc.alloc(f32, M * N * 2);
            defer alloc.free(cv);
            for (0..M * K) |i| {
                av[2 * i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.25;
                av[2 * i + 1] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 3) % 5)) - 2)) * 0.25;
            }
            for (0..K * N) |i| {
                bv[2 * i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 5) % 7)) - 3)) * 0.25;
                bv[2 * i + 1] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 2) % 5)) - 2)) * 0.25;
            }
            for (0..M * N) |i| {
                cv[2 * i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 5)) - 2)) * 0.5;
                cv[2 * i + 1] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 3) % 5)) - 2)) * 0.5;
            }
            const a = test_operands.mlxValues(av, &[_]c_int{ @intCast(M), @intCast(K) }, .complex64);
            defer _ = m.mlx_array_free(a);
            const b = test_operands.mlxValues(bv, &[_]c_int{ @intCast(K), @intCast(N) }, .complex64);
            defer _ = m.mlx_array_free(b);
            const c = test_operands.mlxValues(cv, &[_]c_int{ @intCast(M), @intCast(N) }, .complex64);
            defer _ = m.mlx_array_free(c);

            var mg = m.mlx_array_new();
            defer _ = m.mlx_array_free(mg);
            var mc = m.mlx_array_new();
            defer _ = m.mlx_array_free(mc);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&mg, a, b, gpu));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&mc, a, b, cpu));
            const mgs = try readC64(mg, M * N);
            const mcs = try readC64(mc, M * N);
            for (mgs, mcs) |g, r| try expectCloseC64(g, r, 1e-3);

            var ag = m.mlx_array_new();
            defer _ = m.mlx_array_free(ag);
            var ac = m.mlx_array_new();
            defer _ = m.mlx_array_free(ac);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_addmm(&ag, c, a, b, 1.5, -0.5, gpu));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_addmm(&ac, c, a, b, 1.5, -0.5, cpu));
            const ags = try readC64(ag, M * N);
            const acs = try readC64(ac, M * N);
            for (ags, acs) |g, r| try expectCloseC64(g, r, 1e-3);
        }
    }
}

test "gpu: #1484 hadamard CPU f32 accumulation, put_along empty/i64, f64 CPU ops + GPU refusals" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const cpu_s = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu_s);
    const ctx = try m.getContext();

    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x1484_0001 });
    defer case.deinit();

    // 1. Hadamard CPU stream f16/bf16 accumulates in f32 (no 2048 + 1 cancellation).
    {
        var vals: [24]f32 = @splat(0.0);
        vals[0] = 2048.0;
        vals[1] = 1.0;
        vals[2] = 2048.0;
        const xf = (try case.mlxInput("had24", .float32, &.{24}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &vals } })).mlx_arr.?;
        for ([_]m.mlx_dtype{ .float16, .bfloat16 }) |dt| {
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            var out_f32 = m.mlx_array_new();
            defer _ = m.mlx_array_free(out_f32);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&x, xf, dt, cpu_s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_hadamard_transform(&out, x, .{ .value = 1.0, .has_value = true }, cpu_s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&out_f32, out, .float32, cpu_s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_f32));
            const p = m.mlx_array_data_float32(out_f32).?;
            try std.testing.expectEqualSlices(f32, &[_]f32{ 1.0, -1.0, -4096.0, -4096.0, 4096.0, 4096.0, 1.0, -1.0 }, p[0..8]);
        }
    }

    // 2. put_along_axis: empty float32 indices + int64/uint64 GPU refused & CPU succeeds.
    {
        const sh0 = [_]c_int{0};
        var a0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(a0);
        var idx0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(idx0);
        var v0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(v0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&a0, &sh0, 1, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&idx0, &sh0, 1, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&v0, &sh0, 1, .float32, s));
        var o0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(o0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_put_along_axis(&o0, a0, idx0, v0, 0, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_dim(o0, 0));

        const a32 = (try case.mlxInput("put_a", .int32, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = &.{ 10, 20, 30, 40 } } })).mlx_arr.?;
        const i32_idx = (try case.mlxInput("put_i", .int32, &.{2}, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = &.{ 2, 0 } } })).mlx_arr.?;
        const v32 = (try case.mlxInput("put_v", .int32, &.{2}, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = &.{ 99, -77 } } })).mlx_arr.?;
        var a64 = m.mlx_array_new();
        defer _ = m.mlx_array_free(a64);
        var v64 = m.mlx_array_new();
        defer _ = m.mlx_array_free(v64);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&a64, a32, .int64, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&v64, v32, .int64, s));
        var gpu_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(gpu_out);
        try std.testing.expect(m.mlx_put_along_axis(&gpu_out, a64, i32_idx, v64, 0, s) != 0);
        var cpu_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(cpu_out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_put_along_axis(&cpu_out, a64, i32_idx, v64, 0, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(cpu_out));
        const cp = m.mlx_array_data_int64(cpu_out).?;
        try std.testing.expectEqualSlices(i64, &[_]i64{ -77, 20, 99, 40 }, cp[0..4]);
    }

    // 3. float64 CPU ops: conv2d precision (1 + 2^-30), random.uniform/truncated_normal exact bits, GPU refusals.
    {
        const eps: f64 = 1.0 / 1073741824.0;
        var ones3 = m.mlx_array_new();
        defer _ = m.mlx_array_free(ones3);
        var eye3 = m.mlx_array_new();
        defer _ = m.mlx_array_free(eye3);
        var eps_eye = m.mlx_array_new();
        defer _ = m.mlx_array_free(eps_eye);
        var cx2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(cx2);
        var cx = m.mlx_array_new();
        defer _ = m.mlx_array_free(cx);
        const s_one = m.mlx_array_new_double(1.0);
        defer _ = m.mlx_array_free(s_one);
        const s_eps = m.mlx_array_new_double(eps);
        defer _ = m.mlx_array_free(s_eps);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&ones3, &[_]c_int{ 3, 3 }, 2, s_one, .float64, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_eye(&eye3, 3, 3, 0, .float64, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&eps_eye, eye3, s_eps, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&cx2, ones3, eps_eye, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&cx, cx2, &[_]c_int{ 1, 3, 3, 1 }, 4, cpu_s));

        const w32_2d = (try case.mlxInput("conv_w", .float32, &.{ 2, 2 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &.{ 1.0, -1.0, -1.0, 1.0 } } })).mlx_arr.?;
        var cw_2d = m.mlx_array_new();
        defer _ = m.mlx_array_free(cw_2d);
        var cw = m.mlx_array_new();
        defer _ = m.mlx_array_free(cw);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&cw_2d, w32_2d, .float64, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&cw, cw_2d, &[_]c_int{ 1, 2, 2, 1 }, 4, cpu_s));

        var cy = m.mlx_array_new();
        defer _ = m.mlx_array_free(cy);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_conv2d(&cy, cx, cw, 1, 1, 0, 0, 1, 1, 1, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(cy));
        const cp = m.mlx_array_data_float64(cy).?;
        try std.testing.expectEqual(2.0 * eps, cp[0]);
        try std.testing.expectEqual(-eps, cp[1]);
        try std.testing.expectEqual(-eps, cp[2]);
        try std.testing.expectEqual(2.0 * eps, cp[3]);

        // Exact Stock MLX 0.33.0 bits for key(0) uniform(0,1,(5,),f64) and truncated_normal(-1,1,(5,),f64).
        var key = m.mlx_array_new();
        defer _ = m.mlx_array_free(key);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_key(&key, 0));
        const z0 = m.mlx_array_new_double(0.0);
        defer _ = m.mlx_array_free(z0);
        const o1 = m.mlx_array_new_double(1.0);
        defer _ = m.mlx_array_free(o1);
        const m1 = m.mlx_array_new_double(-1.0);
        defer _ = m.mlx_array_free(m1);
        const sh5 = [_]c_int{5};
        var u64_arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(u64_arr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_uniform(&u64_arr, z0, o1, &sh5, 1, .float64, key, cpu_s));
        const expected_u = [_]u64{
            0x3fe2624f00000000, 0x3fb9850720000000, 0x3fd92989c0000000, 0x3fec9d1c00000000, 0x3fe31712c0000000,
        };
        const up = m.mlx_array_data_float64(u64_arr).?;
        for (expected_u, 0..) |eu, i| try std.testing.expectEqual(eu, @as(u64, @bitCast(up[i])));

        var tn64_arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(tn64_arr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_truncated_normal(&tn64_arr, m1, o1, &sh5, 1, .float64, key, cpu_s));
        const expected_tn = [_]u64{
            0x3fc05cf0cca68890, 0xbfe7fdc10d133494, 0xbfc788b94a51adbc, 0x3fe78c6b0bae51ca, 0x3fc53fc67575def4,
        };
        const tp = m.mlx_array_data_float64(tn64_arr).?;
        for (expected_tn, 0..) |et, i| try std.testing.expectEqual(et, @as(u64, @bitCast(tp[i])));

        // GPU refusal check with error handler verifying "float64" + "GPU".
        const GpuErrCheck = struct {
            var hit: bool = false;
            fn cb(msg: [*c]const u8, _: ?*anyopaque) callconv(.c) void {
                if (msg == null) return;
                const sl = std.mem.span(msg);
                if (std.mem.indexOf(u8, sl, "float64") != null and
                    (std.mem.indexOf(u8, sl, "GPU") != null or std.mem.indexOf(u8, sl, "gpu") != null))
                {
                    hit = true;
                }
            }
        };
        m.mlx_set_error_handler(GpuErrCheck.cb, null, null);
        defer m.mlx_set_error_handler(null, null, null);
        var dummy = m.mlx_array_new();
        defer _ = m.mlx_array_free(dummy);
        GpuErrCheck.hit = false;
        try std.testing.expect(m.mlx_conv2d(&dummy, cx, cw, 1, 1, 0, 0, 1, 1, 1, s) != 0);
        try std.testing.expect(GpuErrCheck.hit);
        GpuErrCheck.hit = false;
        try std.testing.expect(m.mlx_random_uniform(&dummy, z0, o1, &sh5, 1, .float64, key, s) != 0);
        try std.testing.expect(GpuErrCheck.hit);
        GpuErrCheck.hit = false;
        try std.testing.expect(m.mlx_eye(&dummy, 3, 3, 0, .float64, s) != 0);
        try std.testing.expect(GpuErrCheck.hit);
    }

    // 4. f64 isclose f32-rounded tolerance, erfinv strided & -NaN, empty take_axis float index refusal.
    {
        const z = m.mlx_array_new_double(0.0);
        defer _ = m.mlx_array_free(z);
        const eps10 = m.mlx_array_new_double(1.0000000001e-10);
        defer _ = m.mlx_array_free(eps10);
        var ic = m.mlx_array_new();
        defer _ = m.mlx_array_free(ic);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_isclose(&ic, z, eps10, 0.0, 1e-10, false, cpu_s));
        try std.testing.expect(m.mlx_array_data_bool(ic).?[0]);

        const neg_nan: f64 = @bitCast(@as(u64, 0xfff8000000000000));
        const nn_scalar = m.mlx_array_new_double(neg_nan);
        defer _ = m.mlx_array_free(nn_scalar);
        var nn1_bc = m.mlx_array_new();
        defer _ = m.mlx_array_free(nn1_bc);
        var nn1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(nn1);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_broadcast_to(&nn1_bc, nn_scalar, &[_]c_int{1}, 1, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&nn1, nn1_bc, cpu_s));
        var er1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(er1);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_erfinv(&er1, nn1, cpu_s));
        try std.testing.expectEqual(@as(u64, 0xfff8000000000000), @as(u64, @bitCast(m.mlx_array_data_float64(er1).?[0])));

        var nn9_bc = m.mlx_array_new();
        defer _ = m.mlx_array_free(nn9_bc);
        var nn9 = m.mlx_array_new();
        defer _ = m.mlx_array_free(nn9);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_broadcast_to(&nn9_bc, nn_scalar, &[_]c_int{9}, 1, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&nn9, nn9_bc, false, cpu_s));
        var er9 = m.mlx_array_new();
        defer _ = m.mlx_array_free(er9);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_erfinv(&er9, nn9, cpu_s));
        try std.testing.expectEqual(@as(u64, 0x7ff8000000000000), @as(u64, @bitCast(m.mlx_array_data_float64(er9).?[0])));
        try std.testing.expectEqual(@as(u64, 0xfff8000000000000), @as(u64, @bitCast(m.mlx_array_data_float64(er9).?[8])));

        // Empty f64 take_axis with float index must still refuse.
        var emp_tbl = m.mlx_array_new();
        defer _ = m.mlx_array_free(emp_tbl);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&emp_tbl, &[_]c_int{ 2, 3 }, 2, .float64, cpu_s));
        var fidx = m.mlx_array_new();
        defer _ = m.mlx_array_free(fidx);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&fidx, &[_]c_int{0}, 1, .float32, s));
        var take_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(take_out);
        try std.testing.expect(m.mlx_take_axis(&take_out, emp_tbl, fidx, 0, cpu_s) != 0);

        // slow_conv_1D/2D/3D FMA discriminator: (-1)*1 + (1+2^-27)*(1+2^-27) == 2^-26 + 2^-54 (0x3e50000010000000),
        // whereas unfused mul+add gives 2^-26 (0x3e50000000000000).
        const fma_a: f64 = 1.0 + 0x1p-27;
        const want_fma_bits: u64 = @bitCast(@mulAdd(f64, fma_a, fma_a, -1.0));
        const s_m1 = m.mlx_array_new_double(-1.0);
        defer _ = m.mlx_array_free(s_m1);
        const s_0 = m.mlx_array_new_double(0.0);
        defer _ = m.mlx_array_free(s_0);
        const s_1 = m.mlx_array_new_double(1.0);
        defer _ = m.mlx_array_free(s_1);
        const s_fa = m.mlx_array_new_double(fma_a);
        defer _ = m.mlx_array_free(s_fa);
        const x_vec = m.mlx_vector_array_new_data(&[_]m.mlx_array{ s_m1, s_0, s_fa }, 3);
        defer _ = m.mlx_vector_array_free(x_vec);
        const w_vec = m.mlx_vector_array_new_data(&[_]m.mlx_array{ s_1, s_fa }, 2);
        defer _ = m.mlx_vector_array_free(w_vec);
        var x_1d_raw = m.mlx_array_new();
        defer _ = m.mlx_array_free(x_1d_raw);
        var w_1d_raw = m.mlx_array_new();
        defer _ = m.mlx_array_free(w_1d_raw);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_stack_axis(&x_1d_raw, x_vec, 0, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_stack_axis(&w_1d_raw, w_vec, 0, cpu_s));

        var x1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(x1);
        var w1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(w1);
        var y1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(y1);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&x1, x_1d_raw, &[_]c_int{ 1, 3, 1 }, 3, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&w1, w_1d_raw, &[_]c_int{ 1, 2, 1 }, 3, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_conv_general(&y1, x1, w1, &[_]c_int{1}, 1, &[_]c_int{0}, 1, &[_]c_int{0}, 1, &[_]c_int{2}, 1, &[_]c_int{1}, 1, 1, false, cpu_s));
        try std.testing.expectEqual(want_fma_bits, @as(u64, @bitCast(m.mlx_array_data_float64(y1).?[0])));

        var x2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(x2);
        var w2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(w2);
        var y2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(y2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&x2, x_1d_raw, &[_]c_int{ 1, 3, 1, 1 }, 4, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&w2, w_1d_raw, &[_]c_int{ 1, 2, 1, 1 }, 4, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_conv_general(&y2, x2, w2, &[_]c_int{ 1, 1 }, 2, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 2, 1 }, 2, &[_]c_int{ 1, 1 }, 2, 1, false, cpu_s));
        try std.testing.expectEqual(want_fma_bits, @as(u64, @bitCast(m.mlx_array_data_float64(y2).?[0])));

        var x3 = m.mlx_array_new();
        defer _ = m.mlx_array_free(x3);
        var w3 = m.mlx_array_new();
        defer _ = m.mlx_array_free(w3);
        var y3 = m.mlx_array_new();
        defer _ = m.mlx_array_free(y3);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&x3, x_1d_raw, &[_]c_int{ 1, 3, 1, 1, 1 }, 5, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&w3, w_1d_raw, &[_]c_int{ 1, 2, 1, 1, 1 }, 5, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_conv_general(&y3, x3, w3, &[_]c_int{ 1, 1, 1 }, 3, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 2, 1, 1 }, 3, &[_]c_int{ 1, 1, 1 }, 3, 1, false, cpu_s));
        try std.testing.expectEqual(want_fma_bits, @as(u64, @bitCast(m.mlx_array_data_float64(y3).?[0])));
    }

    try case.finish();
}

test "gpu: #547 complex64 floor_divide, logsumexp, softmax, 27 astype pairs, and dtype refusals" {
    const m = qs.mlx;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5470_0001 });
    defer case.deinit();

    const gpu = m.mlx_default_gpu_stream_new();
    const cpu = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(gpu);
    defer _ = m.mlx_stream_free(cpu);

    const av = [_]f32{ 0.5, -0.25, -0.4, 0.3, 0.6, 0.2, -0.25, -0.5, 1.25, -0.75, -0.75, 0.5 };
    const bv = [_]f32{ -0.5, 0.75, 0.25, -0.5, 1.0, 0.25, 0.5, 0.5, -0.25, 1.0, 0.75, -0.25 };
    const a = test_operands.mlxValues(&av, &[_]c_int{ 2, 3 }, .complex64);
    const b = test_operands.mlxValues(&bv, &[_]c_int{ 2, 3 }, .complex64);
    defer _ = m.mlx_array_free(a);
    defer _ = m.mlx_array_free(b);

    // 1. mlx_floor_divide(complex64) matches mlx_divide bit-for-bit on GPU & CPU.
    for ([_]m.mlx_stream{ gpu, cpu }) |st| {
        var fd = m.mlx_array_new();
        var dv = m.mlx_array_new();
        defer _ = m.mlx_array_free(fd);
        defer _ = m.mlx_array_free(dv);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_floor_divide(&fd, a, b, st));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_divide(&dv, a, b, st));
        try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(fd));
        var fd_buf: [12]f32 = undefined;
        var dv_buf: [12]f32 = undefined;
        try readC64F32(fd, 6, &fd_buf);
        try readC64F32(dv, 6, &dv_buf);
        for (0..12) |i| try std.testing.expectEqual(@as(u32, @bitCast(dv_buf[i])), @as(u32, @bitCast(fd_buf[i])));
    }

    // 2. mlx_logsumexp_axis (keepdims false/true) and mlx_logsumexp on complex64.
    {
        var lse_ax = m.mlx_array_new();
        var lse_kd = m.mlx_array_new();
        var lse_all = m.mlx_array_new();
        defer _ = m.mlx_array_free(lse_ax);
        defer _ = m.mlx_array_free(lse_kd);
        defer _ = m.mlx_array_free(lse_all);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_logsumexp_axis(&lse_ax, a, 1, false, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_logsumexp_axis(&lse_kd, a, 1, true, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_logsumexp(&lse_all, a, false, gpu));
        try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(lse_ax));
        try std.testing.expectEqual(@as(usize, 1), m.mlx_array_ndim(lse_ax));
        try std.testing.expectEqual(@as(usize, 2), m.mlx_array_ndim(lse_kd));
        try std.testing.expectEqual(@as(usize, 0), m.mlx_array_ndim(lse_all));
        var b_ax: [4]f32 = undefined;
        var b_kd: [4]f32 = undefined;
        var b_all: [2]f32 = undefined;
        try readC64F32(lse_ax, 2, &b_ax);
        try readC64F32(lse_kd, 2, &b_kd);
        try readC64F32(lse_all, 1, &b_all);
        for (0..4) |i| try std.testing.expectEqual(@as(u32, @bitCast(b_ax[i])), @as(u32, @bitCast(b_kd[i])));
        try std.testing.expect(std.math.isFinite(b_all[0]) and std.math.isFinite(b_all[1]));
    }

    // 3. mlx_softmax_axis (precise false/true) and mlx_softmax on complex64; rows sum to 1 + 0i.
    {
        var sm0 = m.mlx_array_new();
        var sm1 = m.mlx_array_new();
        var sm_all = m.mlx_array_new();
        var sm_sum = m.mlx_array_new();
        defer _ = m.mlx_array_free(sm0);
        defer _ = m.mlx_array_free(sm1);
        defer _ = m.mlx_array_free(sm_all);
        defer _ = m.mlx_array_free(sm_sum);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_softmax_axis(&sm0, a, 1, false, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_softmax_axis(&sm1, a, 1, true, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_softmax(&sm_all, a, false, gpu));
        try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(sm0));
        var s0_buf: [12]f32 = undefined;
        var s1_buf: [12]f32 = undefined;
        try readC64F32(sm0, 6, &s0_buf);
        try readC64F32(sm1, 6, &s1_buf);
        for (0..12) |i| try std.testing.expectEqual(@as(u32, @bitCast(s0_buf[i])), @as(u32, @bitCast(s1_buf[i])));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sum_axis(&sm_sum, sm0, 1, false, gpu));
        var sum_buf: [4]f32 = undefined;
        try readC64F32(sm_sum, 2, &sum_buf);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum_buf[0], 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), sum_buf[1], 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum_buf[2], 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), sum_buf[3], 1e-5);
    }

    // 4. All 27 mlx_astype pairs involving complex64.
    {
        const cv = [_]f32{ 0.0, 1.5, 1.0, -2.5, 2.0, 0.0, 3.0, 4.0, 5.0, -0.5, 0.0, 0.0 };
        const c = test_operands.mlxValues(&cv, &[_]c_int{ 2, 3 }, .complex64);
        defer _ = m.mlx_array_free(c);
        const real_dts = [_]m.mlx_dtype{
            .bool_, .uint8, .uint16, .uint32, .uint64,
            .int8, .int16, .int32, .int64,
            .float16, .float32, .bfloat16,
        };
        for (real_dts) |dt| {
            var to_real = m.mlx_array_new();
            var back_c = m.mlx_array_new();
            defer _ = m.mlx_array_free(to_real);
            defer _ = m.mlx_array_free(back_c);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&to_real, c, dt, gpu));
            try std.testing.expectEqual(dt, m.mlx_array_dtype(to_real));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(to_real));
            if (dt == .bool_) {
                const bp = m.mlx_array_data_bool(to_real).?;
                // (0, 1.5) is truthy; (0, 0) is falsy.
                try std.testing.expect(bp[0]);
                try std.testing.expect(!bp[5]);
            }
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&back_c, to_real, .complex64, gpu));
            try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(back_c));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(back_c));
        }
        var same_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(same_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&same_c, c, .complex64, gpu));
        try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(same_c));

        var to_f64 = m.mlx_array_new();
        var from_f64 = m.mlx_array_new();
        defer _ = m.mlx_array_free(to_f64);
        defer _ = m.mlx_array_free(from_f64);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&to_f64, c, .float64, cpu));
        try std.testing.expectEqual(m.mlx_dtype.float64, m.mlx_array_dtype(to_f64));
        try std.testing.expectEqual(@as(f64, 3.0), m.mlx_array_data_float64(to_f64).?[3]);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&from_f64, to_f64, .complex64, cpu));
        try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(from_f64));
    }

    // 5. #547 refusals: mlx_negative(bool) and the 11 generic ops Stock MLX refuses on complex64 GPU.
    {
        const bv_bool = [_]f32{ 1.0, 0.0, 1.0, 0.0, 1.0, 0.0 };
        const b_f32 = test_operands.mlxValues(&bv_bool, &[_]c_int{ 2, 3 }, .float32);
        defer _ = m.mlx_array_free(b_f32);
        var b_arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(b_arr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&b_arr, b_f32, .bool_, gpu));
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expect(m.mlx_negative(&out, b_arr, gpu) != 0);
        try std.testing.expect(m.mlx_argmax_axis(&out, a, 1, false, gpu) != 0);
        try std.testing.expect(m.mlx_bitwise_and(&out, a, a, gpu) != 0);
        try std.testing.expect(m.mlx_bitwise_xor(&out, a, a, gpu) != 0);
        try std.testing.expect(m.mlx_ceil(&out, a, gpu) != 0);
        try std.testing.expect(m.mlx_erf(&out, a, gpu) != 0);
        try std.testing.expect(m.mlx_floor(&out, a, gpu) != 0);
        try std.testing.expect(m.mlx_left_shift(&out, a, a, gpu) != 0);
        try std.testing.expect(m.mlx_remainder(&out, a, a, gpu) != 0);
        try std.testing.expect(m.mlx_right_shift(&out, a, a, gpu) != 0);
        try std.testing.expect(m.mlx_sigmoid(&out, a, gpu) != 0);
        try std.testing.expect(m.mlx_to_fp8(&out, a, gpu) != 0);
    }

    try case.finish();
}

test "gpu: #1295 float64 CPU reductions, scans, sort, logsumexp, and non-last-axis softmax" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const cpu_s = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu_s);
    const ctx = try m.getContext();

    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x1295_0001 });
    defer case.deinit();

    const nan64 = std.math.nan(f64);
    const inf64 = std.math.inf(f64);
    const ninf64 = -std.math.inf(f64);
    const nzero64: f64 = @bitCast(@as(u64, 0x8000000000000000));
    const qnan_bits: u64 = 0x7ff8000000000000;
    const no_dt = m.mlx_optional_dtype{ .value = .float32, .has_value = false };

    const H = struct {
        fn makeF64(vals: []const f64, shape: []const c_int, stream: m.mlx_stream) !m.mlx_array {
            var elems: [32]m.mlx_array = undefined;
            for (vals, 0..) |v, i| elems[i] = m.mlx_array_new_double(v);
            defer for (0..vals.len) |i| {
                _ = m.mlx_array_free(elems[i]);
            };
            const vec = m.mlx_vector_array_new_data(&elems, vals.len);
            defer _ = m.mlx_vector_array_free(vec);
            var flat = m.mlx_array_new();
            defer _ = m.mlx_array_free(flat);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_stack_axis(&flat, vec, 0, stream));
            var out = m.mlx_array_new();
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&out, flat, shape.ptr, shape.len, stream));
            return out;
        }
    };

    // 1. Non-last-axis float64 softmax: row-contiguous, transposed, NaN/-inf, all-axes.
    {
        const raw = [_]f64{
            1.0 + 0x1p-30, 2.0, -3.0, 0.5, 4.0, -1.5, 2.5,
            1.0,           2.0, -1.0, 0.5, 3.0, -1.5, 2.5,
            1.0 - 0x1p-30, 2.0, 1.0,  0.5, 2.0, -1.5, 2.5,
        };
        const a = try H.makeF64(&raw, &[_]c_int{ 3, 7 }, cpu_s);
        defer _ = m.mlx_array_free(a);

        // axis=0 row-contiguous: col 0 has 1+2^-30, 1, 1-2^-30 so p[0] > p[1] > p[2] in f64!
        var sm0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(sm0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_softmax_axis(&sm0, a, 0, false, cpu_s));
        const p0 = m.mlx_array_data_float64(sm0).?;
        try std.testing.expect(p0[0] > p0[7] and p0[7] > p0[14]);
        try std.testing.expect(@abs((p0[0] + p0[7] + p0[14]) - 1.0) < 1e-15);

        // axis=0 transposed (7, 3)
        var at = m.mlx_array_new();
        defer _ = m.mlx_array_free(at);
        var sm_t = m.mlx_array_new();
        defer _ = m.mlx_array_free(sm_t);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&at, a, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_softmax_axis(&sm_t, at, 0, false, cpu_s));
        const pt = m.mlx_array_data_float64(sm_t).?;
        var col0_sum: f64 = 0.0;
        for (0..7) |r| col0_sum += pt[r * 3];
        try std.testing.expect(@abs(col0_sum - 1.0) < 1e-15);

        // all-axes softmax
        var sm_all = m.mlx_array_new();
        defer _ = m.mlx_array_free(sm_all);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_softmax(&sm_all, a, false, cpu_s));
        const pa = m.mlx_array_data_float64(sm_all).?;
        var total: f64 = 0.0;
        for (0..21) |i| total += pa[i];
        try std.testing.expect(@abs(total - 1.0) < 1e-15);

        // NaN and -inf on axis=0
        const edge = [_]f64{
            ninf64, nan64, 1.0,
            ninf64, 2.0,   1.0,
        };
        const ae = try H.makeF64(&edge, &[_]c_int{ 2, 3 }, cpu_s);
        defer _ = m.mlx_array_free(ae);
        var sme = m.mlx_array_new();
        defer _ = m.mlx_array_free(sme);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_softmax_axis(&sme, ae, 0, false, cpu_s));
        const pe = m.mlx_array_data_float64(sme).?;
        try std.testing.expect(std.math.isNan(pe[0]) and std.math.isNan(pe[3]));
        try std.testing.expect(std.math.isNan(pe[1]) and std.math.isNan(pe[4]));
        try std.testing.expectEqual(@as(f64, 0.5), pe[2]);
        try std.testing.expectEqual(@as(f64, 0.5), pe[5]);
    }

    // 2. Reductions: reversed negative-stride slice, NaN/signed-zero, all/any, empty, mean/var/std/logsumexp.
    {
        const vals = [_]f64{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
        const a = try H.makeF64(&vals, &[_]c_int{ 2, 3 }, cpu_s);
        defer _ = m.mlx_array_free(a);

        // Reversed negative-stride slice sum along axis=1
        var rev = m.mlx_array_new();
        defer _ = m.mlx_array_free(rev);
        var rsum = m.mlx_array_new();
        defer _ = m.mlx_array_free(rsum);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&rev, a, &[_]c_int{ 1, 2 }, 2, &[_]c_int{ -3, -4 }, 2, &[_]c_int{ -1, -1 }, 2, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sum_axis(&rsum, rev, 1, false, cpu_s));
        const rsp = m.mlx_array_data_float64(rsum).?;
        try std.testing.expectEqual(@as(f64, 15.0), rsp[0]);
        try std.testing.expectEqual(@as(f64, 6.0), rsp[1]);

        // NaN and signed-zero max/min + all/any
        const zvals = [_]f64{ nzero64, 0.0, nan64, nzero64, nzero64, -1.0 };
        const az = try H.makeF64(&zvals, &[_]c_int{ 2, 3 }, cpu_s);
        defer _ = m.mlx_array_free(az);
        var mx = m.mlx_array_new();
        defer _ = m.mlx_array_free(mx);
        var any_a = m.mlx_array_new();
        defer _ = m.mlx_array_free(any_a);
        var all_a = m.mlx_array_new();
        defer _ = m.mlx_array_free(all_a);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_max_axis(&mx, az, 1, false, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_any_axis(&any_a, az, 1, false, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_all_axis(&all_a, az, 1, false, cpu_s));
        try std.testing.expect(std.math.isNan(m.mlx_array_data_float64(mx).?[0]));
        try std.testing.expectEqual(@as(u64, 0x8000000000000000), @as(u64, @bitCast(m.mlx_array_data_float64(mx).?[1])));
        try std.testing.expect(m.mlx_array_data_bool(any_a).?[0]);
        try std.testing.expect(m.mlx_array_data_bool(any_a).?[1]);
        try std.testing.expect(!m.mlx_array_data_bool(all_a).?[0]);
        try std.testing.expect(!m.mlx_array_data_bool(all_a).?[1]);

        // Empty sum/prod/all/any
        var emp = m.mlx_array_new();
        defer _ = m.mlx_array_free(emp);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&emp, &[_]c_int{ 2, 0 }, 2, .float64, cpu_s));
        var es = m.mlx_array_new();
        defer _ = m.mlx_array_free(es);
        var ep = m.mlx_array_new();
        defer _ = m.mlx_array_free(ep);
        var eall = m.mlx_array_new();
        defer _ = m.mlx_array_free(eall);
        var eany = m.mlx_array_new();
        defer _ = m.mlx_array_free(eany);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sum_axis(&es, emp, 1, false, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_prod_axis(&ep, emp, 1, false, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_all_axis(&eall, emp, 1, false, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_any_axis(&eany, emp, 1, false, cpu_s));
        try std.testing.expectEqual(@as(f64, 0.0), m.mlx_array_data_float64(es).?[0]);
        try std.testing.expectEqual(@as(f64, 1.0), m.mlx_array_data_float64(ep).?[0]);
        try std.testing.expect(m.mlx_array_data_bool(eall).?[0]);
        try std.testing.expect(!m.mlx_array_data_bool(eany).?[0]);

        // mean, var, std, logsumexp
        var mn = m.mlx_array_new();
        defer _ = m.mlx_array_free(mn);
        var vr = m.mlx_array_new();
        defer _ = m.mlx_array_free(vr);
        var sd = m.mlx_array_new();
        defer _ = m.mlx_array_free(sd);
        var lse0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(lse0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_mean_axis(&mn, a, 1, false, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_var_axis(&vr, a, 1, false, 1, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_std_axis(&sd, a, 1, false, 1, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_logsumexp_axis(&lse0, a, 0, false, cpu_s));
        try std.testing.expectEqual(@as(f64, 2.0), m.mlx_array_data_float64(mn).?[0]);
        try std.testing.expectEqual(@as(f64, 1.0), m.mlx_array_data_float64(vr).?[0]);
        try std.testing.expectEqual(@as(f64, 1.0), m.mlx_array_data_float64(sd).?[0]);
        try std.testing.expect(@abs(m.mlx_array_data_float64(lse0).?[0] - (4.0 + std.math.log1p(@exp(@as(f64, -3.0))))) < 1e-15);
    }

    // 3. Argmax/argmin, scans, sort/argsort/median/topk.
    {
        const svals = [_]f64{ 3.0, nan64, 1.0, 3.0, -2.0 };
        const a = try H.makeF64(&svals, &[_]c_int{5}, cpu_s);
        defer _ = m.mlx_array_free(a);

        var amx = m.mlx_array_new();
        defer _ = m.mlx_array_free(amx);
        var amn = m.mlx_array_new();
        defer _ = m.mlx_array_free(amn);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argmax_axis(&amx, a, 0, false, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argmin_axis(&amn, a, 0, false, cpu_s));
        // Stock argmax/argmin return the first NaN index when present (index 1).
        try std.testing.expectEqual(@as(u32, 1), m.mlx_array_data_uint32(amx).?[0]);
        try std.testing.expectEqual(@as(u32, 1), m.mlx_array_data_uint32(amn).?[0]);

        const fin_ties = [_]f64{ 3.0, 1.0, 3.0, -2.0 };
        const aft = try H.makeF64(&fin_ties, &[_]c_int{4}, cpu_s);
        defer _ = m.mlx_array_free(aft);
        var fmx = m.mlx_array_new();
        defer _ = m.mlx_array_free(fmx);
        var fmn = m.mlx_array_new();
        defer _ = m.mlx_array_free(fmn);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argmax_axis(&fmx, aft, 0, false, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argmin_axis(&fmn, aft, 0, false, cpu_s));
        try std.testing.expectEqual(@as(u32, 0), m.mlx_array_data_uint32(fmx).?[0]);
        try std.testing.expectEqual(@as(u32, 3), m.mlx_array_data_uint32(fmn).?[0]);

        // Scans (cummax propagates canonical qNaN, cumsum reverse exclusive)
        var cmx = m.mlx_array_new();
        defer _ = m.mlx_array_free(cmx);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_cummax_axis(&cmx, a, 0, false, true, cpu_s));
        const cmxp = m.mlx_array_data_float64(cmx).?;
        try std.testing.expectEqual(@as(f64, 3.0), cmxp[0]);
        try std.testing.expectEqual(qnan_bits, @as(u64, @bitCast(cmxp[1])));
        try std.testing.expectEqual(qnan_bits, @as(u64, @bitCast(cmxp[4])));

        const sc = [_]f64{ 1.0, 2.0, 3.0, 4.0 };
        const asc = try H.makeF64(&sc, &[_]c_int{4}, cpu_s);
        defer _ = m.mlx_array_free(asc);
        var cs_re = m.mlx_array_new();
        defer _ = m.mlx_array_free(cs_re);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_cumsum_axis(&cs_re, asc, 0, true, false, no_dt, cpu_s));
        const csp = m.mlx_array_data_float64(cs_re).?;
        try std.testing.expectEqualSlices(f64, &[_]f64{ 9.0, 7.0, 4.0, 0.0 }, csp[0..4]);

        // Sort (NaN last) & argsort (stable ties) & median & topk
        var srt = m.mlx_array_new();
        defer _ = m.mlx_array_free(srt);
        var asrt = m.mlx_array_new();
        defer _ = m.mlx_array_free(asrt);
        var med = m.mlx_array_new();
        defer _ = m.mlx_array_free(med);
        var tk = m.mlx_array_new();
        defer _ = m.mlx_array_free(tk);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sort_axis(&srt, a, 0, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_argsort_axis(&asrt, a, 0, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_median_axis(&med, asc, 0, false, cpu_s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_topk_axis(&tk, asc, 1, 0, cpu_s));
        const sp = m.mlx_array_data_float64(srt).?;
        try std.testing.expectEqual(@as(f64, -2.0), sp[0]);
        try std.testing.expectEqual(@as(f64, 1.0), sp[1]);
        try std.testing.expectEqual(@as(f64, 3.0), sp[2]);
        try std.testing.expectEqual(@as(f64, 3.0), sp[3]);
        try std.testing.expect(std.math.isNan(sp[4]));
        try std.testing.expectEqualSlices(u32, &[_]u32{ 4, 2, 0, 3, 1 }, m.mlx_array_data_uint32(asrt).?[0..5]);
        try std.testing.expectEqual(@as(f64, 2.5), m.mlx_array_data_float64(med).?[0]);
        try std.testing.expectEqual(@as(f64, 4.0), m.mlx_array_data_float64(tk).?[0]);
    }

    // 4. GPU refusal checks for #1295 float64 ops.
    {
        const GpuErr = struct {
            var hit: bool = false;
            fn cb(msg: [*c]const u8, _: ?*anyopaque) callconv(.c) void {
                if (msg == null) return;
                const sl = std.mem.span(msg);
                if (std.mem.indexOf(u8, sl, "float64") != null and
                    (std.mem.indexOf(u8, sl, "GPU") != null or std.mem.indexOf(u8, sl, "gpu") != null))
                {
                    hit = true;
                }
            }
        };
        m.mlx_set_error_handler(GpuErr.cb, null, null);
        defer m.mlx_set_error_handler(null, null, null);

        const gvals = [_]f64{ 1.0, 2.0, 3.0, 4.0 };
        const ga = try H.makeF64(&gvals, &[_]c_int{ 2, 2 }, cpu_s);
        defer _ = m.mlx_array_free(ga);
        var dummy = m.mlx_array_new();
        defer _ = m.mlx_array_free(dummy);

        // Explicit per-call assertions so each call resets `hit`.
        GpuErr.hit = false;
        try std.testing.expect(m.mlx_softmax_axis(&dummy, ga, 0, false, s) != 0);
        try std.testing.expect(GpuErr.hit);
        GpuErr.hit = false;
        try std.testing.expect(m.mlx_sum_axis(&dummy, ga, 0, false, s) != 0);
        try std.testing.expect(GpuErr.hit);
        GpuErr.hit = false;
        try std.testing.expect(m.mlx_logsumexp_axis(&dummy, ga, 0, false, s) != 0);
        try std.testing.expect(GpuErr.hit);
        GpuErr.hit = false;
        try std.testing.expect(m.mlx_argmax_axis(&dummy, ga, 0, false, s) != 0);
        try std.testing.expect(GpuErr.hit);
        GpuErr.hit = false;
        try std.testing.expect(m.mlx_cumsum_axis(&dummy, ga, 0, false, true, no_dt, s) != 0);
        try std.testing.expect(GpuErr.hit);
        GpuErr.hit = false;
        try std.testing.expect(m.mlx_sort_axis(&dummy, ga, 0, s) != 0);
        try std.testing.expect(GpuErr.hit);
        GpuErr.hit = false;
        try std.testing.expect(m.mlx_median_axis(&dummy, ga, 0, false, s) != 0);
        try std.testing.expect(GpuErr.hit);
    }

    // 5. Exact sign-bit and NaN-bit max/min lane (vmaxnmq/vminnmq) vs scalar (Simd<double,1>) rules.
    {
        const nnan64: f64 = @bitCast(@as(u64, 0xfff8000000000000));
        const pnan2_64: f64 = @bitCast(@as(u64, 0x7ff8000000000042));
        const pzero_bits: u64 = 0x0000000000000000;
        const nzero_bits: u64 = 0x8000000000000000;

        // Scalar path: tie keeps x; NaN in acc wins.
        const a_nz_pz = try H.makeF64(&[_]f64{ nzero64, 0.0 }, &[_]c_int{2}, cpu_s);
        defer _ = m.mlx_array_free(a_nz_pz);
        const a_pz_nz = try H.makeF64(&[_]f64{ 0.0, nzero64 }, &[_]c_int{2}, cpu_s);
        defer _ = m.mlx_array_free(a_pz_nz);
        const a_nan = try H.makeF64(&[_]f64{ nan64, nnan64 }, &[_]c_int{2}, cpu_s);
        defer _ = m.mlx_array_free(a_nan);
        const a_nnan = try H.makeF64(&[_]f64{ nnan64, nan64 }, &[_]c_int{2}, cpu_s);
        defer _ = m.mlx_array_free(a_nnan);

        var r = m.mlx_array_new();
        defer _ = m.mlx_array_free(r);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_max(&r, a_nz_pz, false, cpu_s));
        try std.testing.expectEqual(pzero_bits, @as(u64, @bitCast(m.mlx_array_data_float64(r).?[0])));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_max(&r, a_pz_nz, false, cpu_s));
        try std.testing.expectEqual(nzero_bits, @as(u64, @bitCast(m.mlx_array_data_float64(r).?[0])));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_min(&r, a_nz_pz, false, cpu_s));
        try std.testing.expectEqual(pzero_bits, @as(u64, @bitCast(m.mlx_array_data_float64(r).?[0])));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_max(&r, a_nan, false, cpu_s));
        try std.testing.expectEqual(qnan_bits, @as(u64, @bitCast(m.mlx_array_data_float64(r).?[0])));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_max(&r, a_nnan, false, cpu_s));
        try std.testing.expectEqual(@as(u64, 0xfff8000000000000), @as(u64, @bitCast(m.mlx_array_data_float64(r).?[0])));

        // 4-lane SIMD path (vmaxnmq/vminnmq): max(+0,-0)=+0, min(-0,+0)=-0.
        const lane_max_in = try H.makeF64(&[_]f64{ 0.0, ninf64, ninf64, ninf64, nzero64, ninf64, ninf64, ninf64 }, &[_]c_int{8}, cpu_s);
        defer _ = m.mlx_array_free(lane_max_in);
        const lane_min_in = try H.makeF64(&[_]f64{ nzero64, inf64, inf64, inf64, 0.0, inf64, inf64, inf64 }, &[_]c_int{8}, cpu_s);
        defer _ = m.mlx_array_free(lane_min_in);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_max(&r, lane_max_in, false, cpu_s));
        try std.testing.expectEqual(pzero_bits, @as(u64, @bitCast(m.mlx_array_data_float64(r).?[0])));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_min(&r, lane_min_in, false, cpu_s));
        try std.testing.expectEqual(nzero_bits, @as(u64, @bitCast(m.mlx_array_data_float64(r).?[0])));

        // Strided [2, 5] axis=0: cols 0-3 use 4-lane vmaxnmq/vminnmq (preserving NaN payload), col 4 uses scalar.
        const s25 = try H.makeF64(&[_]f64{
            0.0,     nzero64, pnan2_64, nnan64, nzero64,
            nzero64, 0.0,     nnan64,   nan64,  0.0,
        }, &[_]c_int{ 2, 5 }, cpu_s);
        defer _ = m.mlx_array_free(s25);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_max_axis(&r, s25, 0, false, cpu_s));
        const mp = m.mlx_array_data_float64(r).?;
        try std.testing.expectEqualSlices(u64, &[_]u64{ pzero_bits, pzero_bits, 0x7ff8000000000042, 0xfff8000000000000, pzero_bits }, &[_]u64{
            @bitCast(mp[0]), @bitCast(mp[1]), @bitCast(mp[2]), @bitCast(mp[3]), @bitCast(mp[4]),
        });
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_min_axis(&r, s25, 0, false, cpu_s));
        const np = m.mlx_array_data_float64(r).?;
        try std.testing.expectEqualSlices(u64, &[_]u64{ nzero_bits, nzero_bits, 0x7ff8000000000042, 0xfff8000000000000, pzero_bits }, &[_]u64{
            @bitCast(np[0]), @bitCast(np[1]), @bitCast(np[2]), @bitCast(np[3]), @bitCast(np[4]),
        });
    }

    try case.finish();
}

test "gpu: #1457 MLX port follow-ups (copy isolation, unary bool/int, slice, slice_update, reduce, slogdet, numel)" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    const cpu = m.mlx_default_cpu_stream_new();

    // 1. #3: mlx_copy preserves broadcast strides (stride 0 kept) AND never aliases its source
    //    under writable host/numpy views (`arrayDataRaw(a, true)` / `qs_mlx_array_writable_data`)
    //    or `mlx_slice_update` (donated and non-donated) in either direction, before and after eval.
    {
        var sc = m.mlx_array_new();
        defer _ = m.mlx_array_free(sc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&sc, &.{}, 0, .float32, s));
        var bc = m.mlx_array_new();
        defer _ = m.mlx_array_free(bc);
        const bc_sh = [_]c_int{ 64, 5 };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_broadcast_to(&bc, sc, &bc_sh, 2, s));
        var cp = m.mlx_array_new();
        defer _ = m.mlx_array_free(cp);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&cp, bc, s));
        const cp_st = m.mlx_array_strides(cp);
        try std.testing.expectEqual(@as(usize, 0), cp_st[0]);
        try std.testing.expectEqual(@as(usize, 0), cp_st[1]);

        var sum2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(sum2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&sum2, cp, cp, s));
        // Because cp kept stride 0 (data_size=1), cp+cp takes ScalarScalar -> stride 0 preserved!
        const s2_st = m.mlx_array_strides(sum2);
        try std.testing.expectEqual(@as(usize, 0), s2_st[0]);
        try std.testing.expectEqual(@as(usize, 0), s2_st[1]);
        var sum2_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(sum2_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&sum2_c, sum2, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sum2_c));
        const p = m.mlx_array_data_float32(sum2_c).?;
        for (0..320) |i| try std.testing.expectEqual(@as(f32, 2.0), p[i]);

        // Writing through writable pointer of `sc` must NOT mutate `cp`, and vice versa.
        const sc_wp: [*]f32 = @ptrCast(@alignCast(m.arrayDataRaw(sc, true).?));
        sc_wp[0] = 77.0;
        var cp_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(cp_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&cp_c, cp, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(cp_c));
        try std.testing.expectEqual(@as(f32, 1.0), m.mlx_array_data_float32(cp_c).?[0]);

        const cp_wp: [*]f32 = @ptrCast(@alignCast(m.arrayDataRaw(cp, true).?));
        cp_wp[0] = 55.0;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sc));
        try std.testing.expectEqual(@as(f32, 77.0), m.mlx_array_data_float32(sc).?[0]);
    }

    // 1b. #3 full isolation matrix: write through writable host/numpy pointer (`arrayDataRaw(a, true)`),
    //     `slice_update` on source (donated & out-of-place), `slice_update` on copy (donated & out-of-place),
    //     each tested BOTH before and after `mlx_array_eval`.
    {
        const orig = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
        const patch_src = test_operands.mlxValues(&[_]f32{ 91.0, 92.0 }, &[_]c_int{2}, .float32);
        defer _ = m.mlx_array_free(patch_src);
        const patch_cp = test_operands.mlxValues(&[_]f32{ -41.0, -42.0 }, &[_]c_int{2}, .float32);
        defer _ = m.mlx_array_free(patch_cp);
        const st1 = [_]c_int{1};
        const sp1 = [_]c_int{3};
        const sr1 = [_]c_int{1};

        for ([_]bool{ false, true }) |eval_first| {
            // (a) Writable view write on source -> copy must NOT see it.
            {
                var src = m.mlx_array_new();
                defer _ = m.mlx_array_free(src);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&src, 1.0, 9.0, 1.0, .float32, s));
                var cp = m.mlx_array_new();
                defer _ = m.mlx_array_free(cp);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&cp, src, s));
                if (eval_first) {
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(src));
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(cp));
                }
                const wp: [*]f32 = @ptrCast(@alignCast(m.arrayDataRaw(src, true).?));
                wp[0] = 999.0;
                wp[7] = -999.0;
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(cp));
                try std.testing.expectEqualSlices(f32, &orig, m.mlx_array_data_float32(cp).?[0..8]);
            }
            // (b) Writable view write on copy -> source must NOT see it.
            {
                var src = m.mlx_array_new();
                defer _ = m.mlx_array_free(src);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&src, 1.0, 9.0, 1.0, .float32, s));
                var cp = m.mlx_array_new();
                defer _ = m.mlx_array_free(cp);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&cp, src, s));
                if (eval_first) {
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(src));
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(cp));
                }
                const wp: [*]f32 = @ptrCast(@alignCast(m.arrayDataRaw(cp, true).?));
                wp[2] = 777.0;
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(src));
                try std.testing.expectEqualSlices(f32, &orig, m.mlx_array_data_float32(src).?[0..8]);
            }
            // (c) Donated `src = slice_update(src, ...)` -> copy must NOT see it.
            {
                var src = m.mlx_array_new();
                defer _ = m.mlx_array_free(src);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&src, 1.0, 9.0, 1.0, .float32, s));
                var cp = m.mlx_array_new();
                defer _ = m.mlx_array_free(cp);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&cp, src, s));
                if (eval_first) {
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(src));
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(cp));
                }
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&src, src, patch_src, &st1, 1, &sp1, 1, &sr1, 1, s));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(src));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(cp));
                try std.testing.expectEqual(@as(f32, 91.0), m.mlx_array_data_float32(src).?[1]);
                try std.testing.expectEqual(@as(f32, 92.0), m.mlx_array_data_float32(src).?[2]);
                try std.testing.expectEqualSlices(f32, &orig, m.mlx_array_data_float32(cp).?[0..8]);
            }
            // (d) Donated `cp = slice_update(cp, ...)` -> source must NOT see it.
            {
                var src = m.mlx_array_new();
                defer _ = m.mlx_array_free(src);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&src, 1.0, 9.0, 1.0, .float32, s));
                var cp = m.mlx_array_new();
                defer _ = m.mlx_array_free(cp);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&cp, src, s));
                if (eval_first) {
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(src));
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(cp));
                }
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&cp, cp, patch_cp, &st1, 1, &sp1, 1, &sr1, 1, s));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(src));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(cp));
                try std.testing.expectEqual(@as(f32, -41.0), m.mlx_array_data_float32(cp).?[1]);
                try std.testing.expectEqual(@as(f32, -42.0), m.mlx_array_data_float32(cp).?[2]);
                try std.testing.expectEqualSlices(f32, &orig, m.mlx_array_data_float32(src).?[0..8]);
            }
        }

        // (e) float64 CPU copy preserves broadcast layout AND isolates writable host pointers in both directions.
        {
            const f64_in = test_operands.mlxValues(&[_]f32{ 1.5, 2.5, 3.5, 4.5 }, &[_]c_int{4}, .float32);
            defer _ = m.mlx_array_free(f64_in);
            var src64 = m.mlx_array_new();
            defer _ = m.mlx_array_free(src64);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&src64, f64_in, .float64, cpu));
            var cp64 = m.mlx_array_new();
            defer _ = m.mlx_array_free(cp64);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&cp64, src64, cpu));
            const s64_wp: [*]f64 = @ptrCast(@alignCast(m.arrayDataRaw(src64, true).?));
            s64_wp[0] = 88.0;
            try std.testing.expectEqual(@as(f64, 1.5), m.mlx_array_data_float64(cp64).?[0]);
            const c64_wp: [*]f64 = @ptrCast(@alignCast(m.arrayDataRaw(cp64, true).?));
            c64_wp[1] = -33.0;
            try std.testing.expectEqual(@as(f64, 2.5), m.mlx_array_data_float64(src64).?[1]);
        }
    }

    // 2. #3: bool abs/sign/square and int floor/ceil/round(0) dispatch through Stock unary kernels.
    {
        const bvals = [_]bool{ true, false, true, false, true };
        const bsh = [_]c_int{5};
        const ba_f = test_operands.mlxValues(&[_]f32{ 1, 0, 1, 0, 1 }, &bsh, .float32);
        defer _ = m.mlx_array_free(ba_f);
        var ba = m.mlx_array_new();
        defer _ = m.mlx_array_free(ba);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&ba, ba_f, .bool_, s));
        var o_abs = m.mlx_array_new();
        var o_sign = m.mlx_array_new();
        var o_sq = m.mlx_array_new();
        defer _ = m.mlx_array_free(o_abs);
        defer _ = m.mlx_array_free(o_sign);
        defer _ = m.mlx_array_free(o_sq);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_abs(&o_abs, ba, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sign(&o_sign, ba, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_square(&o_sq, ba, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
        try std.testing.expectEqualSlices(bool, &bvals, m.mlx_array_data_bool(o_abs).?[0..5]);
        try std.testing.expectEqualSlices(bool, &bvals, m.mlx_array_data_bool(o_sign).?[0..5]);
        try std.testing.expectEqualSlices(bool, &bvals, m.mlx_array_data_bool(o_sq).?[0..5]);

        const ivals = [_]i32{ -7, -1, 0, 3, 42 };
        const ia_f = test_operands.mlxValues(&[_]f32{ -7, -1, 0, 3, 42 }, &bsh, .float32);
        defer _ = m.mlx_array_free(ia_f);
        var ia = m.mlx_array_new();
        defer _ = m.mlx_array_free(ia);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&ia, ia_f, .int32, s));
        var o_fl = m.mlx_array_new();
        var o_ce = m.mlx_array_new();
        var o_rd = m.mlx_array_new();
        defer _ = m.mlx_array_free(o_fl);
        defer _ = m.mlx_array_free(o_ce);
        defer _ = m.mlx_array_free(o_rd);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_floor(&o_fl, ia, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ceil(&o_ce, ia, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_round(&o_rd, ia, 0, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
        try std.testing.expectEqualSlices(i32, &ivals, m.mlx_array_data_int32(o_fl).?[0..5]);
        try std.testing.expectEqualSlices(i32, &ivals, m.mlx_array_data_int32(o_ce).?[0..5]);
        try std.testing.expectEqualSlices(i32, &ivals, m.mlx_array_data_int32(o_rd).?[0..5]);
    }

    // 3. #10 & #2: negative-step mlx_slice preserves negative stride view, and sum(axis=1)
    //    reduces directly over reversed axis 0 without pre-copying.
    {
        var ar = m.mlx_array_new();
        defer _ = m.mlx_array_free(ar);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&ar, 0.0, 64.0 * 128.0, 1.0, .float32, s));
        var mat = m.mlx_array_new();
        defer _ = m.mlx_array_free(mat);
        const msh = [_]c_int{ 64, 128 };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&mat, ar, &msh, 2, s));

        var rev = m.mlx_array_new();
        defer _ = m.mlx_array_free(rev);
        const st2 = [_]c_int{ 63, 0 };
        const sp2 = [_]c_int{ -65, 128 };
        const sr2 = [_]c_int{ -1, 1 };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&rev, mat, &st2, 2, &sp2, 2, &sr2, 2, s));
        const rev_t = m.arrayTensorForTest(rev).?;
        try std.testing.expectEqual(@as(i64, -128), rev_t.strides[0]);
        try std.testing.expectEqual(@as(i64, 1), rev_t.strides[1]);

        var rsum = m.mlx_array_new();
        defer _ = m.mlx_array_free(rsum);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sum_axis(&rsum, rev, 1, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(rsum));
        const sp = m.mlx_array_data_float32(rsum).?;
        for (0..64) |row| {
            const orig_row: f32 = @floatFromInt(63 - row);
            const expected: f32 = orig_row * 16384.0 + 8128.0;
            try std.testing.expectEqual(expected, sp[row]);
        }
    }

    // 4. #9: mlx_slice_update full-overwrite returns broadcast view (zero stride preserved),
    //    and size-1 output dim simplifies step > 1 to full-overwrite.
    {
        var base = m.mlx_array_new();
        defer _ = m.mlx_array_free(base);
        const sh = [_]c_int{ 4, 5 };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&base, &sh, 2, .float32, s));
        const upd_v = [_]f32{3.5};
        const upd = test_operands.mlxValues(&upd_v, &.{}, .float32);
        defer _ = m.mlx_array_free(upd);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        const st = [_]c_int{ 0, 0 };
        const sp = [_]c_int{ 4, 5 };
        const sr = [_]c_int{ 1, 1 };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&out, base, upd, &st, 2, &sp, 2, &sr, 2, s));
        const ost = m.mlx_array_strides(out);
        try std.testing.expectEqual(@as(usize, 0), ost[0]);
        try std.testing.expectEqual(@as(usize, 0), ost[1]);

        // Size-1 axis with step=5 simplifies step to 1 -> full overwrite returns broadcast view!
        var base1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(base1);
        const sh1 = [_]c_int{ 1, 5 };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&base1, &sh1, 2, .float32, s));
        var out1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out1);
        const sp1 = [_]c_int{ 1, 5 };
        const sr1 = [_]c_int{ 5, 1 };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&out1, base1, upd, &st, 2, &sp1, 2, &sr1, 2, s));
        const o1st = m.mlx_array_strides(out1);
        try std.testing.expectEqual(@as(usize, 0), o1st[0]);
        try std.testing.expectEqual(@as(usize, 0), o1st[1]);
    }

    // 5. #18: slogdet on small 2x2 matrix with NaN returns sign == 0.0 (matching Stock sign(NaN) == 0).
    {
        const mat_nan = [_]f32{ std.math.nan(f32), 1.0, 2.0, 3.0 };
        const msh = [_]c_int{ 2, 2 };
        const a = test_operands.mlxValues(&mat_nan, &msh, .float32);
        defer _ = m.mlx_array_free(a);
        var sign = m.mlx_array_new();
        var logabsdet = m.mlx_array_new();
        defer _ = m.mlx_array_free(sign);
        defer _ = m.mlx_array_free(logabsdet);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_linalg_slogdet(&sign, &logabsdet, a, cpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sign));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(logabsdet));
        const sign_v = m.mlx_array_data_float32(sign).?[0];
        const log_v = m.mlx_array_data_float32(logabsdet).?[0];
        try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(sign_v)));
        try std.testing.expect(std.math.isNan(log_v));
    }

    // 6. #21: mlx_number_of_elements float16 inverted=true uses single f64 -> f16 rounding (0x07e9 for N=8283).
    {
        var arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(arr);
        const sh = [_]c_int{8283};
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&arr, &sh, 1, .float32, s));
        var numel = m.mlx_array_new();
        defer _ = m.mlx_array_free(numel);
        const ax = [_]c_int{0};
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_number_of_elements(&numel, arr, &ax, 1, true, .float16, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(numel));
        const raw_bits: u16 = @as([*]const u16, @ptrCast(m.mlx_array_data_float16(numel).?))[0];
        try std.testing.expectEqual(@as(u16, 0x07e9), raw_bits);
    }
}

// ── #1457 HostView: every host loop over a strided view, on reversed views ──────────────────────
//
// Each case runs one host path on a reversed view of a [3, 4] array (reversed in dim 0, in the last
// dim, and a reversed view of a reversed view) and on a contiguous array holding the same values in
// the same order, and requires bit-identical results.

const HvDt = enum { f32, f64, c64, bool_, uint8, int32, int64 };
const HvRev = enum { dim0, last, rev_of_rev };
const HvOp = enum {
    pad_constant,
    pad_reflect,
    pad_constant_gpu,
    concatenate,
    copy,
    contiguous,
    negative,
    exp,
    greater,
    where_val,
    where_cond_c64,
    where_cond_f64,
    add,
    subtract,
    add_gpu,
    add_f64_scalar,
    real,
    conjugate,
    astype_f32,
    astype_f64,
    astype_c64,
    sum_axis0,
    cumsum_axis0,
    cumsum_axis1_rev_excl,
    sort_axis1,
    argsort_axis1,
    take_axis1,
    take_axis1_f64_idx,
    gather_f64,
    gather_f64_idx,
    gather_c64,
    gather_c64_s1,
    gather_c64_idx,
    take_along_axis1,
    take_along_axis1_c64_idx,
    put_along_axis1,
    put_along_axis1_c64_idx,
    put_along_axis1_i64_idx,
    scatter_c64,
    scatter_c64_idx,
    matmul,
    random_uniform,
    to_fp8,
    from_fp8,
    fftn,
    fftn_pad,
    rfftn,
    rfftn2,
    irfftn,
    irfftn2,
    tostring,
};
const HvCase = struct { op: HvOp, dt: HvDt, site: []const u8 };

/// One row per migrated host path (`site` names the function the case reaches).
const hv_cases = [_]HvCase{
    .{ .op = .pad_constant, .dt = .f64, .site = "mlx.zig padHostF64 (constant)" },
    .{ .op = .pad_reflect, .dt = .f64, .site = "mlx.zig padHostF64 (reflect)" },
    .{ .op = .concatenate, .dt = .f64, .site = "mlx.zig concatenateHostF64" },
    .{ .op = .copy, .dt = .f64, .site = "mlx.zig copyHostF64PreserveLayout -> copyHostF64Contiguous" },
    .{ .op = .contiguous, .dt = .f64, .site = "mlx.zig mlx_contiguous f64" },
    .{ .op = .negative, .dt = .f64, .site = "mlx.zig mlx_negative f64" },
    .{ .op = .exp, .dt = .f64, .site = "mlx.zig runHostF64Unary" },
    .{ .op = .greater, .dt = .f64, .site = "mlx.zig runCompareOpHostF64" },
    .{ .op = .where_val, .dt = .f64, .site = "mlx.zig mlx_where f64 (reversed data)" },
    .{ .op = .where_cond_f64, .dt = .bool_, .site = "mlx.zig mlx_where f64 (reversed cond)" },
    .{ .op = .add, .dt = .f64, .site = "mlx.zig runBinaryOpHostF64 general" },
    .{ .op = .astype_f32, .dt = .f64, .site = "mlx.zig mlx_astype f64 -> f32" },
    .{ .op = .take_axis1, .dt = .f64, .site = "mlx.zig runHostF64TakeAxis (reversed table)" },
    .{ .op = .take_axis1_f64_idx, .dt = .int32, .site = "mlx.zig runHostF64TakeAxis (reversed indices)" },
    .{ .op = .gather_f64, .dt = .f64, .site = "mlx.zig runGatherHostF64 (reversed src)" },
    .{ .op = .gather_f64_idx, .dt = .int32, .site = "mlx.zig runGatherHostF64 (reversed indices)" },
    .{ .op = .matmul, .dt = .f64, .site = "mlx.zig runMatmulHostF64" },
    .{ .op = .random_uniform, .dt = .f64, .site = "mlx.zig mlx_random_uniform f64" },
    .{ .op = .to_fp8, .dt = .f64, .site = "mlx.zig runToFp8HostF64" },
    .{ .op = .from_fp8, .dt = .uint8, .site = "mlx.zig runFromFp8HostF64" },
    .{ .op = .tostring, .dt = .f64, .site = "mlx.zig mlx_array_tostring / array_format.zig" },
    .{ .op = .add_f64_scalar, .dt = .f32, .site = "mlx.zig ensureHostF64Box strided" },
    .{ .op = .astype_f64, .dt = .f32, .site = "mlx.zig mlx_astype -> f64 (ensureHostF64Box)" },
    .{ .op = .astype_c64, .dt = .f32, .site = "stock_fft.zig astypeComplex64Cpu f32 -> c64" },
    .{ .op = .rfftn, .dt = .f32, .site = "stock_fft.zig cpuPocketfftR2C1D" },
    .{ .op = .rfftn2, .dt = .f32, .site = "stock_fft.zig cpuPocketfftR2C1D + cpuPocketfftC2C" },
    .{ .op = .pad_constant, .dt = .c64, .site = "mlx.zig padComplex64 (constant, CPU)" },
    .{ .op = .pad_reflect, .dt = .c64, .site = "mlx.zig padComplex64 (reflect, CPU)" },
    .{ .op = .pad_constant_gpu, .dt = .c64, .site = "mlx.zig padComplex64 (constant, GPU stream)" },
    .{ .op = .concatenate, .dt = .c64, .site = "stock_fft.zig concatenateComplex64 CPU" },
    .{ .op = .copy, .dt = .c64, .site = "mlx.zig copyHostComplex64Contiguous" },
    .{ .op = .add, .dt = .c64, .site = "stock_fft.zig binaryComplex64 CPU (add)" },
    .{ .op = .subtract, .dt = .c64, .site = "stock_fft.zig binaryComplex64 CPU (subtract)" },
    .{ .op = .add_gpu, .dt = .c64, .site = "mlx.zig ensureGpuComplex64Box" },
    .{ .op = .real, .dt = .c64, .site = "stock_fft.zig unaryComplex64 CPU (real)" },
    .{ .op = .conjugate, .dt = .c64, .site = "stock_fft.zig unaryComplex64 CPU (conjugate)" },
    .{ .op = .where_val, .dt = .c64, .site = "mlx.zig runWhereComplex64 CPU (reversed data)" },
    .{ .op = .where_cond_c64, .dt = .bool_, .site = "mlx.zig runWhereComplex64 CPU (reversed cond)" },
    .{ .op = .astype_f32, .dt = .c64, .site = "stock_fft.zig astypeComplex64Cpu c64 -> f32" },
    .{ .op = .astype_f64, .dt = .c64, .site = "stock_fft.zig astypeComplex64Cpu c64 -> f64" },
    .{ .op = .sum_axis0, .dt = .c64, .site = "mlx.zig runStockReduceComplex64Axes CPU" },
    .{ .op = .cumsum_axis0, .dt = .c64, .site = "mlx.zig runScanComplex64 CPU (axis 0)" },
    .{ .op = .cumsum_axis1_rev_excl, .dt = .c64, .site = "mlx.zig runScanComplex64 CPU (axis 1 rev excl)" },
    .{ .op = .sort_axis1, .dt = .c64, .site = "mlx.zig runStockSortAxisComplex64 CPU (sort)" },
    .{ .op = .argsort_axis1, .dt = .c64, .site = "mlx.zig runStockSortAxisComplex64 CPU (argsort)" },
    .{ .op = .gather_c64, .dt = .c64, .site = "linalg.zig evalGatherComplex64Cpu (reversed src, slice>1)" },
    .{ .op = .gather_c64_s1, .dt = .c64, .site = "linalg.zig evalGatherComplex64Cpu (reversed src, slice=1)" },
    .{ .op = .gather_c64_idx, .dt = .int32, .site = "linalg.zig evalGatherComplex64Cpu (reversed indices)" },
    .{ .op = .take_along_axis1, .dt = .c64, .site = "linalg.zig evalGatherAxisComplex64Cpu (reversed src)" },
    .{ .op = .take_along_axis1_c64_idx, .dt = .int32, .site = "linalg.zig evalGatherAxisComplex64Cpu (reversed indices)" },
    .{ .op = .put_along_axis1, .dt = .c64, .site = "linalg.zig evalScatterAxisComplex64Cpu (reversed upd)" },
    .{ .op = .put_along_axis1_c64_idx, .dt = .int32, .site = "linalg.zig evalScatterAxisComplex64Cpu (reversed indices)" },
    .{ .op = .scatter_c64, .dt = .c64, .site = "linalg.zig evalScatterComplex64Cpu (reversed upd)" },
    .{ .op = .scatter_c64_idx, .dt = .int32, .site = "linalg.zig evalScatterComplex64Cpu (reversed indices)" },
    .{ .op = .put_along_axis1, .dt = .int64, .site = "mlx.zig scatterAxisCpu64 (reversed upd)" },
    .{ .op = .put_along_axis1_i64_idx, .dt = .int32, .site = "mlx.zig scatterAxisCpu64 (reversed indices)" },
    .{ .op = .matmul, .dt = .c64, .site = "mlx.zig matmulCpuComplex64" },
    .{ .op = .fftn, .dt = .c64, .site = "stock_fft.zig cpuPocketfftC2C" },
    .{ .op = .fftn_pad, .dt = .c64, .site = "stock_fft.zig fftImpl CPU zero-pad" },
    .{ .op = .irfftn, .dt = .c64, .site = "stock_fft.zig cpuPocketfftC2R1D" },
    .{ .op = .irfftn2, .dt = .c64, .site = "stock_fft.zig cpuPocketfftC2C + cpuPocketfftC2R1D" },
    .{ .op = .tostring, .dt = .c64, .site = "mlx.zig mlx_array_tostring complex64" },
};

const hv_shape = [_]c_int{ 3, 4 };

fn hvOk(rc: c_int) !void {
    try std.testing.expectEqual(@as(c_int, 0), rc);
}

/// A [3, 4] array of `dt` holding `vals` (two floats per complex64 element).
fn hvArray(dt: HvDt, vals: []const f32) !qs.mlx.mlx_array {
    const m = qs.mlx;
    const cpu = m.mlx_default_cpu_stream_new();
    return switch (dt) {
        .f32 => test_operands.mlxValues(vals, &hv_shape, .float32),
        .c64 => test_operands.mlxValues(vals, &hv_shape, .complex64),
        .f64, .bool_, .uint8, .int32, .int64 => blk: {
            const target: m.mlx_dtype = switch (dt) {
                .f64 => .float64,
                .bool_ => .bool_,
                .uint8 => .uint8,
                .int32 => .int32,
                .int64 => .int64,
                else => unreachable,
            };
            const f = test_operands.mlxValues(vals, &hv_shape, .float32);
            defer _ = m.mlx_array_free(f);
            var o = m.mlx_array_new();
            try hvOk(m.mlx_astype(&o, f, target, cpu));
            break :blk o;
        },
    };
}

/// `x` reversed along `axis` by a step -1 slice (a negative-stride view).
fn hvReverse(x: qs.mlx.mlx_array, axis: usize) !qs.mlx.mlx_array {
    const m = qs.mlx;
    var start: [2]c_int = .{ 0, 0 };
    var stop: [2]c_int = hv_shape;
    var step: [2]c_int = .{ 1, 1 };
    start[axis] = hv_shape[axis] - 1;
    stop[axis] = -(hv_shape[axis] + 1);
    step[axis] = -1;
    var out = m.mlx_array_new();
    try hvOk(m.mlx_slice(&out, x, &start, 2, &stop, 2, &step, 2, m.mlx_default_cpu_stream_new()));
    return out;
}

/// Runs `op` on `x` into `out`, or writes `x`'s text into `text` for `.tostring`.
fn hvRun(comptime op: HvOp, comptime dt: HvDt, x: qs.mlx.mlx_array, out: *qs.mlx.mlx_array, text: *std.ArrayListUnmanaged(u8)) !void {
    const m = qs.mlx;
    const cpu = m.mlx_default_cpu_stream_new();
    const gpu = m.mlx_default_gpu_stream_new();
    const both = [_]c_int{ 0, 1 };
    const last = [_]c_int{1};
    const lo = [_]c_int{ 1, 2 };
    const hi = [_]c_int{ 2, 1 };
    switch (op) {
        .pad_constant, .pad_reflect, .pad_constant_gpu => {
            const pv = test_operands.mlxValues(&[_]f32{1.5}, &.{}, .float32);
            defer _ = m.mlx_array_free(pv);
            const mode: [*:0]const u8 = if (op == .pad_reflect) "reflect" else "constant";
            try hvOk(m.mlx_pad(out, x, &both, 2, &lo, 2, &hi, 2, pv, mode, if (op == .pad_constant_gpu) gpu else cpu));
        },
        .concatenate => {
            const vec = m.mlx_vector_array_new_data(&[_]qs.mlx.mlx_array{ x, x }, 2);
            defer _ = m.mlx_vector_array_free(vec);
            try hvOk(m.mlx_concatenate_axis(out, vec, 1, cpu));
        },
        .copy => try hvOk(m.mlx_copy(out, x, cpu)),
        .contiguous => try hvOk(m.mlx_contiguous(out, x, false, cpu)),
        .negative => try hvOk(m.mlx_negative(out, x, cpu)),
        .exp => try hvOk(m.mlx_exp(out, x, cpu)),
        .greater => {
            const rhs_vals = [_]f32{ -3.0, -1.0, 0.5, 2.0, -2.5, 0.0, 1.5, 3.0, -0.5, 1.0, 2.5, 4.0 };
            const rhs = try hvArray(.f64, &rhs_vals);
            defer _ = m.mlx_array_free(rhs);
            try hvOk(m.mlx_greater(out, x, rhs, cpu));
        },
        .where_val => {
            const mask_vals = [_]f32{ 1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0 };
            const cond = try hvArray(.bool_, &mask_vals);
            defer _ = m.mlx_array_free(cond);
            const alt_raw = [_]f32{
                9, -1, 8, -2, 7, -3, 6, -4, 5,  -5, 4,  -6,
                3, -7, 2, -8, 1, -9, 0, 10, -1, 11, -2, 12,
            };
            const alt = try hvArray(dt, alt_raw[0..if (dt == .c64) 24 else 12]);
            defer _ = m.mlx_array_free(alt);
            try hvOk(m.mlx_where(out, cond, x, alt, cpu));
        },
        .where_cond_c64, .where_cond_f64 => {
            const val_dt: HvDt = if (op == .where_cond_c64) .c64 else .f64;
            const per: usize = if (val_dt == .c64) 2 else 1;
            var a_raw: [24]f32 = undefined;
            var b_raw: [24]f32 = undefined;
            for (0..24) |i| {
                a_raw[i] = @as(f32, @floatFromInt(i)) + 1.0;
                b_raw[i] = -@as(f32, @floatFromInt(i)) - 10.0;
            }
            const a_arr = try hvArray(val_dt, a_raw[0 .. 12 * per]);
            defer _ = m.mlx_array_free(a_arr);
            const b_arr = try hvArray(val_dt, b_raw[0 .. 12 * per]);
            defer _ = m.mlx_array_free(b_arr);
            try hvOk(m.mlx_where(out, x, a_arr, b_arr, cpu));
        },
        .add => try hvOk(m.mlx_add(out, x, x, cpu)),
        .subtract => {
            const quarter: [24]f32 = @splat(0.25);
            const ones = try hvArray(dt, quarter[0..if (dt == .c64) 24 else 12]);
            defer _ = m.mlx_array_free(ones);
            try hvOk(m.mlx_subtract(out, x, ones, cpu));
        },
        .add_gpu => try hvOk(m.mlx_add(out, x, x, gpu)),
        .add_f64_scalar => {
            const h = test_operands.mlxValues(&[_]f32{0.5}, &.{}, .float32);
            defer _ = m.mlx_array_free(h);
            var h64 = m.mlx_array_new();
            defer _ = m.mlx_array_free(h64);
            try hvOk(m.mlx_astype(&h64, h, .float64, cpu));
            try hvOk(m.mlx_add(out, x, h64, cpu));
        },
        .real => try hvOk(m.mlx_real(out, x, cpu)),
        .conjugate => try hvOk(m.mlx_conjugate(out, x, cpu)),
        .astype_f32 => try hvOk(m.mlx_astype(out, x, .float32, cpu)),
        .astype_f64 => try hvOk(m.mlx_astype(out, x, .float64, cpu)),
        .astype_c64 => try hvOk(m.mlx_astype(out, x, .complex64, cpu)),
        .sum_axis0 => try hvOk(m.mlx_sum_axes(out, x, &[_]c_int{0}, 1, false, cpu)),
        .cumsum_axis0 => try hvOk(m.mlx_cumsum_axis(out, x, 0, false, true, m.mlx_optional_dtype.none(), cpu)),
        .cumsum_axis1_rev_excl => try hvOk(m.mlx_cumsum_axis(out, x, 1, true, false, m.mlx_optional_dtype.none(), cpu)),
        .sort_axis1 => try hvOk(m.mlx_sort_axis(out, x, 1, cpu)),
        .argsort_axis1 => try hvOk(m.mlx_argsort_axis(out, x, 1, cpu)),
        .take_axis1 => {
            const idx_f = test_operands.mlxValues(&[_]f32{ 3, 0, 2, -1 }, &[_]c_int{ 2, 2 }, .float32);
            defer _ = m.mlx_array_free(idx_f);
            var idx_i = m.mlx_array_new();
            defer _ = m.mlx_array_free(idx_i);
            try hvOk(m.mlx_astype(&idx_i, idx_f, .int32, cpu));
            try hvOk(m.mlx_take_axis(out, x, idx_i, 1, cpu));
        },
        .take_axis1_f64_idx => {
            var tbl_raw: [12]f32 = undefined;
            for (&tbl_raw, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 1.25 - 3.0;
            const tbl = try hvArray(.f64, &tbl_raw);
            defer _ = m.mlx_array_free(tbl);
            try hvOk(m.mlx_take_axis(out, tbl, x, 1, cpu));
        },
        .gather_f64, .gather_c64, .gather_c64_s1 => {
            const idx_f = test_operands.mlxValues(&[_]f32{ 2, 0, -1 }, &[_]c_int{3}, .float32);
            defer _ = m.mlx_array_free(idx_f);
            var idx_i = m.mlx_array_new();
            defer _ = m.mlx_array_free(idx_i);
            try hvOk(m.mlx_astype(&idx_i, idx_f, .int32, cpu));
            const ivec = m.mlx_vector_array_new_value(idx_i);
            defer _ = m.mlx_vector_array_free(ivec);
            const slice_sz = if (op == .gather_c64_s1) [_]c_int{ 1, 1 } else [_]c_int{ 1, 2 };
            try hvOk(m.mlx_gather(out, x, ivec, &[_]c_int{0}, 1, &slice_sz, 2, cpu));
        },
        .gather_f64_idx, .gather_c64_idx => {
            const src_dt: HvDt = if (op == .gather_f64_idx) .f64 else .c64;
            const per: usize = if (src_dt == .c64) 2 else 1;
            var sraw: [24]f32 = undefined;
            for (0..24) |i| sraw[i] = @as(f32, @floatFromInt(i)) * 0.5 + 1.0;
            const src_arr = try hvArray(src_dt, sraw[0 .. 12 * per]);
            defer _ = m.mlx_array_free(src_arr);
            const ivec = m.mlx_vector_array_new_value(x);
            defer _ = m.mlx_vector_array_free(ivec);
            try hvOk(m.mlx_gather(out, src_arr, ivec, &[_]c_int{0}, 1, &[_]c_int{ 1, 2 }, 2, cpu));
        },
        .take_along_axis1 => {
            const idx_vals = [_]f32{ 3, 1, 0, 2, 2, 0, 3, 1, 1, 3, 2, 0 };
            const idx = try hvArray(.int32, &idx_vals);
            defer _ = m.mlx_array_free(idx);
            try hvOk(m.mlx_take_along_axis(out, x, idx, 1, cpu));
        },
        .take_along_axis1_c64_idx => {
            var sraw: [24]f32 = undefined;
            for (0..24) |i| sraw[i] = @as(f32, @floatFromInt(i)) * 0.5 - 2.0;
            const src_arr = try hvArray(.c64, &sraw);
            defer _ = m.mlx_array_free(src_arr);
            try hvOk(m.mlx_take_along_axis(out, src_arr, x, 1, cpu));
        },
        .put_along_axis1 => {
            var base_arr = m.mlx_array_new();
            defer _ = m.mlx_array_free(base_arr);
            const target_dt: m.mlx_dtype = if (dt == .c64) .complex64 else .int64;
            try hvOk(m.mlx_zeros(&base_arr, &hv_shape, 2, target_dt, cpu));
            const idx_vals = [_]f32{ 3, 1, 0, 2, 2, 0, 3, 1, 1, 3, 2, 0 };
            const idx = try hvArray(.int32, &idx_vals);
            defer _ = m.mlx_array_free(idx);
            try hvOk(m.mlx_put_along_axis(out, base_arr, idx, x, 1, cpu));
        },
        .put_along_axis1_c64_idx, .put_along_axis1_i64_idx => {
            const val_dt: HvDt = if (op == .put_along_axis1_c64_idx) .c64 else .int64;
            const target_dt: m.mlx_dtype = if (val_dt == .c64) .complex64 else .int64;
            const per: usize = if (val_dt == .c64) 2 else 1;
            var base_arr = m.mlx_array_new();
            defer _ = m.mlx_array_free(base_arr);
            try hvOk(m.mlx_zeros(&base_arr, &hv_shape, 2, target_dt, cpu));
            var uraw: [24]f32 = undefined;
            for (0..24) |i| uraw[i] = @as(f32, @floatFromInt(i)) + 2.0;
            const upd = try hvArray(val_dt, uraw[0 .. 12 * per]);
            defer _ = m.mlx_array_free(upd);
            try hvOk(m.mlx_put_along_axis(out, base_arr, x, upd, 1, cpu));
        },
        .scatter_c64 => {
            var base_arr = m.mlx_array_new();
            defer _ = m.mlx_array_free(base_arr);
            try hvOk(m.mlx_zeros(&base_arr, &[_]c_int{ 4, 4 }, 2, .complex64, cpu));
            const idx_f = test_operands.mlxValues(&[_]f32{ 3, 0, 2 }, &[_]c_int{3}, .float32);
            defer _ = m.mlx_array_free(idx_f);
            var idx_i = m.mlx_array_new();
            defer _ = m.mlx_array_free(idx_i);
            try hvOk(m.mlx_astype(&idx_i, idx_f, .int32, cpu));
            // Reshape reversed [3, 4] view to [3, 1, 4] update slices (preserves negative strides via expand_dims).
            var upd = m.mlx_array_new();
            defer _ = m.mlx_array_free(upd);
            try hvOk(m.mlx_expand_dims(&upd, x, 1, cpu));
            const ivec = m.mlx_vector_array_new_value(idx_i);
            defer _ = m.mlx_vector_array_free(ivec);
            try hvOk(m.mlx_scatter_add(out, base_arr, ivec, upd, &[_]c_int{0}, 1, cpu));
        },
        .scatter_c64_idx => {
            var base_arr = m.mlx_array_new();
            defer _ = m.mlx_array_free(base_arr);
            try hvOk(m.mlx_zeros(&base_arr, &[_]c_int{ 3, 4 }, 2, .complex64, cpu));
            var uraw: [24]f32 = undefined;
            for (0..24) |i| uraw[i] = @as(f32, @floatFromInt(i)) * 0.5 + 1.0;
            const upd2 = try hvArray(.c64, &uraw);
            defer _ = m.mlx_array_free(upd2);
            var upd4 = m.mlx_array_new();
            defer _ = m.mlx_array_free(upd4);
            try hvOk(m.mlx_reshape(&upd4, upd2, &[_]c_int{ 3, 4, 1, 1 }, 4, cpu));
            const ivec = m.mlx_vector_array_new_value(x);
            defer _ = m.mlx_vector_array_free(ivec);
            try hvOk(m.mlx_scatter_add(out, base_arr, ivec, upd4, &[_]c_int{0}, 1, cpu));
        },
        .matmul => {
            var xt = m.mlx_array_new();
            defer _ = m.mlx_array_free(xt);
            try hvOk(m.mlx_transpose(&xt, x, cpu));
            try hvOk(m.mlx_matmul(out, x, xt, cpu));
        },
        .random_uniform => {
            var key = m.mlx_array_new();
            defer _ = m.mlx_array_free(key);
            try hvOk(m.mlx_random_key(&key, 7));
            var hi_arr = m.mlx_array_new();
            defer _ = m.mlx_array_free(hi_arr);
            const ten_f = test_operands.mlxValues(&[_]f32{10.0}, &.{}, .float32);
            defer _ = m.mlx_array_free(ten_f);
            var ten64 = m.mlx_array_new();
            defer _ = m.mlx_array_free(ten64);
            try hvOk(m.mlx_astype(&ten64, ten_f, .float64, cpu));
            try hvOk(m.mlx_add(&hi_arr, x, ten64, cpu));
            try hvOk(m.mlx_random_uniform(out, x, hi_arr, &hv_shape, 2, .float64, key, cpu));
        },
        .to_fp8 => try hvOk(m.mlx_to_fp8(out, x, cpu)),
        .from_fp8 => try hvOk(m.mlx_from_fp8(out, x, .float64, cpu)),
        .fftn => try hvOk(m.mlx_fft_fftn(out, x, &hv_shape, 2, &both, 2, .backward, cpu)),
        .fftn_pad => try hvOk(m.mlx_fft_fftn(out, x, &[_]c_int{7}, 1, &last, 1, .backward, cpu)),
        .rfftn => try hvOk(m.mlx_fft_rfftn(out, x, &[_]c_int{4}, 1, &last, 1, .backward, cpu)),
        .rfftn2 => try hvOk(m.mlx_fft_rfftn(out, x, &hv_shape, 2, &both, 2, .backward, cpu)),
        .irfftn => try hvOk(m.mlx_fft_irfftn(out, x, &[_]c_int{6}, 1, &last, 1, .backward, cpu)),
        .irfftn2 => try hvOk(m.mlx_fft_irfftn(out, x, &[_]c_int{ 3, 6 }, 2, &both, 2, .backward, cpu)),
        .tostring => {
            var str = m.mlx_string_new();
            defer _ = m.mlx_string_free(str);
            try hvOk(m.mlx_array_tostring(&str, x));
            try text.appendSlice(std.testing.allocator, std.mem.span(m.mlx_string_data(str)));
        },
    }
}

/// Requires `a` and `b` to have the same dtype, shape and row-major bytes.
fn hvExpectSame(a: qs.mlx.mlx_array, b: qs.mlx.mlx_array) !void {
    const m = qs.mlx;
    const cpu = m.mlx_default_cpu_stream_new();
    try std.testing.expectEqual(m.mlx_array_dtype(b), m.mlx_array_dtype(a));
    try std.testing.expectEqualSlices(c_int, m.getShape(b), m.getShape(a));
    var ca = m.mlx_array_new();
    defer _ = m.mlx_array_free(ca);
    var cb = m.mlx_array_new();
    defer _ = m.mlx_array_free(cb);
    try hvOk(m.mlx_contiguous(&ca, a, false, cpu));
    try hvOk(m.mlx_contiguous(&cb, b, false, cpu));
    try hvOk(m.mlx_array_eval(ca));
    try hvOk(m.mlx_array_eval(cb));
    const n = m.mlx_array_nbytes(cb);
    try std.testing.expectEqual(n, m.mlx_array_nbytes(ca));
    try std.testing.expect(n > 0);
    try std.testing.expectEqualSlices(u8, m.mlx_array_data_uint8(cb).?[0..n], m.mlx_array_data_uint8(ca).?[0..n]);
}

fn hvCheck(comptime c: HvCase, comptime rev: HvRev) !void {
    const m = qs.mlx;
    const per: usize = if (c.dt == .c64) 2 else 1;
    var vals: [24]f32 = @splat(0);
    switch (c.dt) {
        .bool_ => {
            const b = [_]f32{ 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1 };
            @memcpy(vals[0..12], &b);
        },
        .int32 => {
            // Valid indices for axis len 3 or 4, including negative wrap-around, non-symmetric.
            const idx = [_]f32{ 0, 1, 2, -1, 2, -1, 0, 1, 1, 2, -1, 0 };
            @memcpy(vals[0..12], &idx);
        },
        .uint8 => {
            for (0..12) |i| vals[i] = @floatFromInt(16 + i * 8);
        },
        .int64 => {
            for (0..12) |i| vals[i] = @as(f32, @floatFromInt(i)) - 5.0;
        },
        .f32, .f64, .c64 => {
            for (0..12 * per) |i| vals[i] = @as(f32, @floatFromInt(i)) * 0.75 - 4.0;
        },
    }
    // The values in the reversed view's row-major order.
    var rvals: [24]f32 = undefined;
    for (0..3) |r| {
        for (0..4) |col| {
            const sr = if (rev == .last) r else 2 - r;
            const sc = if (rev == .dim0) col else 3 - col;
            for (0..per) |k| rvals[(r * 4 + col) * per + k] = vals[(sr * 4 + sc) * per + k];
        }
    }

    const base = try hvArray(c.dt, vals[0 .. 12 * per]);
    defer _ = m.mlx_array_free(base);
    const view = switch (rev) {
        .dim0 => try hvReverse(base, 0),
        .last => try hvReverse(base, 1),
        .rev_of_rev => blk: {
            const v0 = try hvReverse(base, 0);
            defer _ = m.mlx_array_free(v0);
            break :blk try hvReverse(v0, 1);
        },
    };
    defer _ = m.mlx_array_free(view);
    var st: [8]i64 = undefined;
    try std.testing.expectEqual(@as(usize, 2), m.arrayLogicalStridesForTest(view, &st));
    try std.testing.expectEqual(rev != .last, st[0] < 0);
    try std.testing.expectEqual(rev != .dim0, st[1] < 0);

    const ref = try hvArray(c.dt, rvals[0 .. 12 * per]);
    defer _ = m.mlx_array_free(ref);

    var got = m.mlx_array_new();
    defer _ = m.mlx_array_free(got);
    var want = m.mlx_array_new();
    defer _ = m.mlx_array_free(want);
    var got_text: std.ArrayListUnmanaged(u8) = .empty;
    defer got_text.deinit(std.testing.allocator);
    var want_text: std.ArrayListUnmanaged(u8) = .empty;
    defer want_text.deinit(std.testing.allocator);
    hvRun(c.op, c.dt, view, &got, &got_text) catch |e| {
        std.debug.print("#1457 reversed-view case failed: {s} ({s}, {s})\n", .{ c.site, @tagName(c.dt), @tagName(rev) });
        return e;
    };
    try hvRun(c.op, c.dt, ref, &want, &want_text);
    if (c.op == .tostring) {
        try std.testing.expectEqualStrings(want_text.items, got_text.items);
        return;
    }
    hvExpectSame(got, want) catch |e| {
        std.debug.print("#1457 reversed-view case differs: {s} ({s}, {s})\n", .{ c.site, @tagName(c.dt), @tagName(rev) });
        return e;
    };
}

test "gpu: #1457 HostView reversed-view matrix: every migrated host path matches a contiguous copy" {
    inline for (hv_cases) |c| {
        inline for (.{ HvRev.dim0, HvRev.last, HvRev.rev_of_rev }) |rev| try hvCheck(c, rev);
    }

    // 3-D batched matmul & addmm with reversed batch dim 0 (and rev-of-rev along dims 0 & 2)
    // for both float64 (`runMatmulHostF64`) and complex64 (`matmulCpuComplex64` incl. `c_opt`).
    const m = qs.mlx;
    const cpu = m.mlx_default_cpu_stream_new();
    const sh3 = [_]c_int{ 3, 2, 2 };
    inline for (.{ HvDt.f64, HvDt.c64 }) |dt| {
        const per: usize = if (dt == .c64) 2 else 1;
        var a_vals: [24]f32 = undefined;
        var b_vals: [24]f32 = undefined;
        var c_vals: [24]f32 = undefined;
        for (0..12 * per) |i| {
            a_vals[i] = @as(f32, @floatFromInt(i)) * 0.5 - 2.0;
            b_vals[i] = @as(f32, @floatFromInt(i)) * 0.25 + 0.5;
            c_vals[i] = @as(f32, @floatFromInt(i)) * 0.125 - 1.0;
        }
        const make3 = struct {
            fn f(d: HvDt, raw: []const f32, s: m.mlx_stream) !m.mlx_array {
                if (d == .c64) return test_operands.mlxValues(raw, &sh3, .complex64);
                const tmp = test_operands.mlxValues(raw, &sh3, .float32);
                defer _ = m.mlx_array_free(tmp);
                var o = m.mlx_array_new();
                try hvOk(m.mlx_astype(&o, tmp, .float64, s));
                return o;
            }
        }.f;
        const a3 = try make3(dt, a_vals[0 .. 12 * per], cpu);
        defer _ = m.mlx_array_free(a3);
        const b3 = try make3(dt, b_vals[0 .. 12 * per], cpu);
        defer _ = m.mlx_array_free(b3);
        const c3 = try make3(dt, c_vals[0 .. 12 * per], cpu);
        defer _ = m.mlx_array_free(c3);

        // Reverse batch axis 0 via step -1 slice; confirm negative batch stride is preserved.
        var a_rev = m.mlx_array_new();
        defer _ = m.mlx_array_free(a_rev);
        var b_rev = m.mlx_array_new();
        defer _ = m.mlx_array_free(b_rev);
        var c_rev = m.mlx_array_new();
        defer _ = m.mlx_array_free(c_rev);
        try hvOk(m.mlx_slice(&a_rev, a3, &[_]c_int{ 2, 0, 0 }, 3, &[_]c_int{ -4, 2, 2 }, 3, &[_]c_int{ -1, 1, 1 }, 3, cpu));
        try hvOk(m.mlx_slice(&b_rev, b3, &[_]c_int{ 2, 0, 0 }, 3, &[_]c_int{ -4, 2, 2 }, 3, &[_]c_int{ -1, 1, 1 }, 3, cpu));
        try hvOk(m.mlx_slice(&c_rev, c3, &[_]c_int{ 2, 0, 0 }, 3, &[_]c_int{ -4, 2, 2 }, 3, &[_]c_int{ -1, 1, 1 }, 3, cpu));
        var st: [8]i64 = undefined;
        try std.testing.expectEqual(@as(usize, 3), m.arrayLogicalStridesForTest(a_rev, &st));
        try std.testing.expect(st[0] < 0);

        var a_ref = m.mlx_array_new();
        defer _ = m.mlx_array_free(a_ref);
        var b_ref = m.mlx_array_new();
        defer _ = m.mlx_array_free(b_ref);
        var c_ref = m.mlx_array_new();
        defer _ = m.mlx_array_free(c_ref);
        try hvOk(m.mlx_contiguous(&a_ref, a_rev, false, cpu));
        try hvOk(m.mlx_contiguous(&b_ref, b_rev, false, cpu));
        try hvOk(m.mlx_contiguous(&c_ref, c_rev, false, cpu));

        var got_mm = m.mlx_array_new();
        defer _ = m.mlx_array_free(got_mm);
        var want_mm = m.mlx_array_new();
        defer _ = m.mlx_array_free(want_mm);
        try hvOk(m.mlx_matmul(&got_mm, a_rev, b_rev, cpu));
        try hvOk(m.mlx_matmul(&want_mm, a_ref, b_ref, cpu));
        try hvExpectSame(got_mm, want_mm);

        if (dt == .c64) {
            var got_am = m.mlx_array_new();
            defer _ = m.mlx_array_free(got_am);
            var want_am = m.mlx_array_new();
            defer _ = m.mlx_array_free(want_am);
            try hvOk(m.mlx_addmm(&got_am, c_rev, a_rev, b_rev, 1.5, 0.5, cpu));
            try hvOk(m.mlx_addmm(&want_am, c_ref, a_ref, b_ref, 1.5, 0.5, cpu));
            try hvExpectSame(got_am, want_am);
        }
    }
}

test "gpu: #1457 repro: f64 [1, 2, 3, 4] reversed by a step -1 slice, then mlx_pad 1 + 1" {
    const m = qs.mlx;
    const cpu = m.mlx_default_cpu_stream_new();
    const f = test_operands.mlxValues(&[_]f32{ 1, 2, 3, 4 }, &[_]c_int{4}, .float32);
    defer _ = m.mlx_array_free(f);
    var x = m.mlx_array_new();
    defer _ = m.mlx_array_free(x);
    try hvOk(m.mlx_astype(&x, f, .float64, cpu));
    var rev = m.mlx_array_new();
    defer _ = m.mlx_array_free(rev);
    try hvOk(m.mlx_slice(&rev, x, &[_]c_int{3}, 1, &[_]c_int{-5}, 1, &[_]c_int{-1}, 1, cpu));
    var st: [8]i64 = undefined;
    try std.testing.expectEqual(@as(usize, 1), m.arrayLogicalStridesForTest(rev, &st));
    try std.testing.expectEqual(@as(i64, -1), st[0]);
    const pv = test_operands.mlxValues(&[_]f32{0}, &.{}, .float32);
    defer _ = m.mlx_array_free(pv);
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try hvOk(m.mlx_pad(&out, rev, &[_]c_int{0}, 1, &[_]c_int{1}, 1, &[_]c_int{1}, 1, pv, "constant", cpu));
    try hvOk(m.mlx_array_eval(out));
    try std.testing.expectEqualSlices(f64, &.{ 0, 4, 3, 2, 1, 0 }, m.mlx_array_data_float64(out).?[0..6]);
}

test "gpu: 0-D slice_update and slice_update_add/prod/max/min return the update or src op update, as MLX" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x511c_0d00_0001 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });

    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const src = (try case.mlxScalar("src", .float32, .{ .literal_f32 = &.{2.0} })).mlx_arr.?;
    const upd = (try case.mlxScalar("upd", .float32, .{ .literal_f32 = &.{3.0} })).mlx_arr.?;
    // A valid pointer with count 0, as mlx-c builds the empty Shape for a 0-D slice.
    const none = [_]c_int{0};

    const cases = .{
        .{ m.mlx_slice_update, 3.0 },
        .{ m.mlx_slice_update_add, 5.0 },
        .{ m.mlx_slice_update_prod, 6.0 },
        .{ m.mlx_slice_update_max, 3.0 },
        .{ m.mlx_slice_update_min, 2.0 },
    };
    inline for (cases) |c| {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), c[0](&out, src, upd, &none, 0, &none, 0, &none, 0, s));
        try std.testing.expectEqual(@as(usize, 0), m.mlx_array_ndim(out));
        try std.testing.expectEqual(m.mlx_dtype.float32, m.mlx_array_dtype(out));
        var v: f32 = 0;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_float32(&v, out));
        try std.testing.expectEqual(@as(f32, c[1]), v);
    }

    // The update is cast to the source dtype; an update that is not 0-D does not broadcast to ().
    const upd_i = (try case.mlxScalar("upd_i", .int32, .{ .literal_i32 = &.{7} })).mlx_arr.?;
    {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&out, src, upd_i, &none, 0, &none, 0, &none, 0, s));
        try std.testing.expectEqual(m.mlx_dtype.float32, m.mlx_array_dtype(out));
        var v: f32 = 0;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_float32(&v, out));
        try std.testing.expectEqual(@as(f32, 7.0), v);
    }
    const upd_1d = (try case.mlxInput("upd_1d", .float32, &.{1}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = &.{4.0} },
    })).mlx_arr.?;
    {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expect(m.mlx_slice_update(&out, src, upd_1d, &none, 0, &none, 0, &none, 0, s) != 0);
        try std.testing.expect(m.mlx_slice_update_add(&out, src, upd_1d, &none, 0, &none, 0, &none, 0, s) != 0);
    }
    try case.finish();
}

test "gpu: take/put_along_axis and scatter_add_axis take float indices on the GPU stream and refuse them on the CPU stream, as MLX" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1d0f_10a7_0001 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });

    const m = qs.mlx;
    const gpu = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(gpu);
    const cpu = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu);

    const a_data = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const a = (try case.mlxInput("a", .float32, &.{ 4, 3 }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = &a_data },
    })).mlx_arr.?;
    const idx_data = [_]f32{ 1.0, 2.0, 0.0 };
    const idx = (try case.mlxInput("idx", .float32, &.{ 1, 3 }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = &idx_data },
    })).mlx_arr.?;
    const v_data = [_]f32{ 70, 80, 90 };
    const vals = (try case.mlxInput("vals", .float32, &.{ 1, 3 }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = &v_data },
    })).mlx_arr.?;

    {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_along_axis(&out, a, idx, 0, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        const got = m.mlx_array_data_float32(out).?;
        try std.testing.expectEqualSlices(f32, &.{ 4, 8, 3 }, got[0..3]);
    }
    {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_put_along_axis(&out, a, idx, vals, 0, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        const got = m.mlx_array_data_float32(out).?;
        try std.testing.expectEqualSlices(f32, &.{ 1, 2, 90, 70, 5, 6, 7, 80, 9, 10, 11, 12 }, got[0..12]);
    }
    {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_scatter_add_axis(&out, a, idx, vals, 0, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        const got = m.mlx_array_data_float32(out).?;
        try std.testing.expectEqualSlices(f32, &.{ 1, 2, 93, 74, 5, 6, 7, 88, 9, 10, 11, 12 }, got[0..12]);
    }
    // Stock's CPU kernels take integer indices only (cpu/indexing.cpp GatherAxis/ScatterAxis eval_cpu).
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expect(m.mlx_take_along_axis(&out, a, idx, 0, cpu) != 0);
    try std.testing.expect(m.mlx_put_along_axis(&out, a, idx, vals, 0, cpu) != 0);
    try std.testing.expect(m.mlx_scatter_add_axis(&out, a, idx, vals, 0, cpu) != 0);
    try case.finish();
}

test "gpu: linalg cholesky of a non positive definite matrix returns rc 0 and solve refuses rank-mismatched b, as MLX" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0xc401_501e_0001 });
    defer case.deinit();

    const m = qs.mlx;
    const cpu = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu);

    // potrf info > 0: Stock keeps what LAPACK left, with the other triangle zeroed (cpu/cholesky.cpp:50-58).
    const np_data = [_]f32{ 1, 2, 2, 1 };
    const np = (try case.mlxInput("np", .float32, &.{ 2, 2 }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = &np_data },
    })).mlx_arr.?;
    {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_linalg_cholesky(&out, np, false, cpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        const got = m.mlx_array_data_float32(out).?;
        try std.testing.expectEqual(@as(f32, 0.0), got[1]);
        try std.testing.expectEqual(@as(f32, 1.0), got[0]);
    }

    var eye2: [2 * 4 * 4]f32 = @splat(0);
    for (0..2) |bi| for (0..4) |i| {
        eye2[bi * 16 + i * 4 + i] = 1;
    };
    const a3 = (try case.mlxInput("a3", .float32, &.{ 2, 4, 4 }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = &eye2 },
    })).mlx_arr.?;
    const a2 = (try case.mlxInput("a2", .float32, &.{ 4, 4 }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = eye2[0..16] },
    })).mlx_arr.?;
    var ones: [2 * 4 * 2]f32 = @splat(1);
    const b42 = (try case.mlxInput("b42", .float32, &.{ 4, 2 }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = ones[0..8] },
    })).mlx_arr.?;
    const b242 = (try case.mlxInput("b242", .float32, &.{ 2, 4, 2 }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = &ones },
    })).mlx_arr.?;
    const b4 = (try case.mlxInput("b4", .float32, &.{4}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = ones[0..4] },
    })).mlx_arr.?;

    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    // take_along_axis(b, perm) needs perm.ndim == b.ndim (ops.cpp:4027-4031).
    try std.testing.expect(m.mlx_linalg_solve(&out, a3, b42, cpu) != 0);
    try std.testing.expect(m.mlx_linalg_solve(&out, a3, b4, cpu) != 0);
    try std.testing.expect(m.mlx_linalg_solve(&out, a2, b242, cpu) != 0);
    // Matching ranks still solve.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_linalg_solve(&out, a3, b242, cpu));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
    try std.testing.expectEqual(@as(usize, 3), m.mlx_array_ndim(out));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_linalg_solve(&out, a2, b4, cpu));
    try case.finish();
}

test "gpu: #1457 linalg solve and solve_triangular f32 a + f64 b factor in a.dtype" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1457_0019 });
    defer case.deinit();
    const m = qs.mlx;
    const cpu = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu);

    const a_full = [_]f32{ 1.1, 2.3, -0.7, 3.7, -1.9, 0.4, -0.5, 4.1, 2.9 };
    const a_low = [_]f32{ 1.1, 0.0, 0.0, 3.7, -1.9, 0.0, -0.5, 4.1, 2.9 };
    const a_up = [_]f32{ 1.1, 2.3, -0.7, 0.0, -1.9, 0.4, 0.0, 0.0, 2.9 };
    const b1_u64_lit = [_]u64{
        @bitCast(@as(f64, 1.234567890123456)),
        @bitCast(@as(f64, -2.345678901234567)),
        @bitCast(@as(f64, 0.987654321098765)),
    };
    const b2_u64_lit = [_]u64{
        @bitCast(@as(f64, 1.234567890123456)),
        @bitCast(@as(f64, -0.5)),
        @bitCast(@as(f64, -2.345678901234567)),
        @bitCast(@as(f64, 1.75)),
        @bitCast(@as(f64, 0.987654321098765)),
        @bitCast(@as(f64, -3.25)),
    };
    const b1_i32 = [_]i32{ 1, -2, 3 };
    const b1_f32 = [_]f32{ 1.2345679, -2.3456789, 0.9876543 };

    const arr_a = (try case.mlxInput("a_full", .float32, &.{ 3, 3 }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = &a_full },
    })).mlx_arr.?;
    const arr_l = (try case.mlxInput("a_low", .float32, &.{ 3, 3 }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = &a_low },
    })).mlx_arr.?;
    const arr_u = (try case.mlxInput("a_up", .float32, &.{ 3, 3 }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = &a_up },
    })).mlx_arr.?;
    const arr_b1_u64 = (try case.mlxInput("b1_u64", .uint64, &.{3}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u64 = &b1_u64_lit },
    })).mlx_arr.?;
    const arr_b2_u64 = (try case.mlxInput("b2_u64", .uint64, &.{ 3, 2 }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u64 = &b2_u64_lit },
    })).mlx_arr.?;
    const arr_bi32 = (try case.mlxInput("b1_i32", .int32, &.{3}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_i32 = &b1_i32 },
    })).mlx_arr.?;
    const arr_bf32 = (try case.mlxInput("b1_f32", .float32, &.{3}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = &b1_f32 },
    })).mlx_arr.?;

    var arr_b1 = m.mlx_array_new();
    defer _ = m.mlx_array_free(arr_b1);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_view(&arr_b1, arr_b1_u64, .float64, cpu));

    var arr_b2 = m.mlx_array_new();
    defer _ = m.mlx_array_free(arr_b2);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_view(&arr_b2, arr_b2_u64, .float64, cpu));

    var arr_a16 = m.mlx_array_new();
    defer _ = m.mlx_array_free(arr_a16);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&arr_a16, arr_a, .float16, cpu));

    var arr_a64 = m.mlx_array_new();
    defer _ = m.mlx_array_free(arr_a64);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&arr_a64, arr_a, .float64, cpu));

    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);

    // 1. solve(f32 a, f64 b 1D) -> exact Stock MLX 0.33.0 bits (LU & tri_inv in f32, matmul in f64).
    const want_solve_1d = [_]u64{ 0xbfd395b4a526c8e2, 0x3fe13e4d9c8fd49c, 0xbfde5658da19457f };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_linalg_solve(&out, arr_a, arr_b1, cpu));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
    try std.testing.expectEqual(m.mlx_dtype.float64, m.mlx_array_dtype(out));
    const p_s1 = m.mlx_array_data_float64(out).?;
    for (want_solve_1d, 0..) |w, i| try std.testing.expectEqual(w, @as(u64, @bitCast(p_s1[i])));

    // 2. solve(f32 a, f64 b 2D) -> exact Stock MLX 0.33.0 bits.
    const want_solve_2d = [_]u64{
        0xbfd395b4a526c8e2, 0x3fd18fb3fd1a4baa,
        0x3fe13e4d9c8fd49c, 0xbfde37a8d7766650,
        0xbfde5658da19457f, 0xbfd9f9a2e77b9578,
    };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_linalg_solve(&out, arr_a, arr_b2, cpu));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
    try std.testing.expectEqual(m.mlx_dtype.float64, m.mlx_array_dtype(out));
    const p_s2 = m.mlx_array_data_float64(out).?;
    for (want_solve_2d, 0..) |w, i| try std.testing.expectEqual(w, @as(u64, @bitCast(p_s2[i])));

    // 3. solve_triangular lower (f32 L, f64 b 1D) -> exact Stock MLX 0.33.0 bits (tri_inv in f32, matmul in f64).
    const want_tri_l = [_]u64{ 0x3ff1f514ebe7e377, 0x400b5c804c0787a0, 0xc01134902b770bb7 };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_linalg_solve_triangular(&out, arr_l, arr_b1, false, cpu));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
    try std.testing.expectEqual(m.mlx_dtype.float64, m.mlx_array_dtype(out));
    const p_tl = m.mlx_array_data_float64(out).?;
    for (want_tri_l, 0..) |w, i| try std.testing.expectEqual(w, @as(u64, @bitCast(p_tl[i])));

    // 4. solve_triangular upper (f32 U, f64 b 1D) -> exact Stock MLX 0.33.0 bits.
    const want_tri_u = [_]u64{ 0xbff6468cd080f1b8, 0x3ff4e678279ce235, 0x3fd5cbe7ed14035f };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_linalg_solve_triangular(&out, arr_u, arr_b1, true, cpu));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
    try std.testing.expectEqual(m.mlx_dtype.float64, m.mlx_array_dtype(out));
    const p_tu = m.mlx_array_data_float64(out).?;
    for (want_tri_u, 0..) |w, i| try std.testing.expectEqual(w, @as(u64, @bitCast(p_tu[i])));

    // 5. Non-f32/f64 `a` (e.g. f16 a with f32/f64 b) is refused, matching Stock MLX 0.33.0.
    try std.testing.expect(m.mlx_linalg_solve(&out, arr_a16, arr_bf32, cpu) != 0);
    try std.testing.expect(m.mlx_linalg_solve(&out, arr_a16, arr_b1, cpu) != 0);
    try std.testing.expect(m.mlx_linalg_solve_triangular(&out, arr_a16, arr_bf32, false, cpu) != 0);
    try std.testing.expect(m.mlx_linalg_solve_triangular(&out, arr_a16, arr_b1, false, cpu) != 0);

    // 6. Positive controls: f32 a + i32 b -> f32; f64 a + f32 b -> f64.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_linalg_solve(&out, arr_a, arr_bi32, cpu));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
    try std.testing.expectEqual(m.mlx_dtype.float32, m.mlx_array_dtype(out));

    try std.testing.expectEqual(@as(c_int, 0), m.mlx_linalg_solve(&out, arr_a64, arr_bf32, cpu));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
    try std.testing.expectEqual(m.mlx_dtype.float64, m.mlx_array_dtype(out));
    try case.finish();
}

test "gpu: #1295 float64 Bucket A ops and #1263 view/full probes" {
    const m = qs.mlx;
    const cpu = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu);
    const gpu = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(gpu);

    const makeF64 = struct {
        fn build(vals: []const f64, shape: []const c_int, s_cpu: m.mlx_stream) !m.mlx_array {
            var elems: [64]m.mlx_array = undefined;
            for (vals, 0..) |v, i| elems[i] = m.mlx_array_new_double(v);
            defer for (0..vals.len) |i| {
                _ = m.mlx_array_free(elems[i]);
            };
            const vec = m.mlx_vector_array_new_data(&elems, vals.len);
            defer _ = m.mlx_vector_array_free(vec);
            var flat = m.mlx_array_new();
            defer _ = m.mlx_array_free(flat);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_stack_axis(&flat, vec, 0, s_cpu));
            var shaped = m.mlx_array_new();
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&shaped, flat, shape.ptr, shape.len, s_cpu));
            return shaped;
        }
    }.build;

    // 1. #1263 Probe 1: mlx_view shares buffer on f64 -> u64 AND u64 -> f64, and f64->u64 promotes for GPU ops.
    {
        const a = try makeF64(&.{ 1.0, 2.0 }, &.{2}, cpu);
        defer _ = m.mlx_array_free(a);
        var v = m.mlx_array_new();
        defer _ = m.mlx_array_free(v);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_view(&v, a, .uint64, cpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(v));
        const vp = m.mlx_array_data_uint64(v).?;
        try std.testing.expectEqual(@as(u64, @bitCast(@as(f64, 1.0))), vp[0]);
        const ap: [*]f64 = @constCast(m.mlx_array_data_float64(a).?);
        ap[0] = 3.5;
        try std.testing.expectEqual(@as(u64, @bitCast(@as(f64, 3.5))), vp[0]);
        // Passing the uint64 view of a host f64 buffer to a GPU op promotes cleanly.
        var one_u64 = m.mlx_array_new();
        defer _ = m.mlx_array_free(one_u64);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&one_u64, &[_]c_int{2}, 1, .uint64, gpu));
        var gpu_sum = m.mlx_array_new();
        defer _ = m.mlx_array_free(gpu_sum);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&gpu_sum, v, one_u64, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(gpu_sum));
        try std.testing.expectEqual(@as(u64, @bitCast(@as(f64, 3.5))) + 1, m.mlx_array_data_uint64(gpu_sum).?[0]);
    }

    // 1b. #1263 lifetime & shared-buffer regressions (must be red at 59080c35):
    // Seq 1: y = view(x, u64); y2 = y; add(y, y, gpu); slice_update(y) must not clobber y2; free(y) then read/free(y2).
    {
        var x = m.mlx_array_new();
        defer _ = m.mlx_array_free(x);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&x, &[_]c_int{4}, 1, .float64, cpu));
        var y = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_view(&y, x, .uint64, cpu));
        var y2 = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_set(&y2, y));
        var sum = m.mlx_array_new();
        defer _ = m.mlx_array_free(sum);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&sum, y, y, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sum));
        const one_bits: u64 = @bitCast(@as(f64, 1.0));
        try std.testing.expectEqual(one_bits *% 2, m.mlx_array_data_uint64(sum).?[0]);

        // Releasing y must leave y2 alive and valid (no refcount reset / double-free).
        _ = m.mlx_array_free(y);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y2));
        try std.testing.expectEqual(one_bits, m.mlx_array_data_uint64(y2).?[0]);
        _ = m.mlx_array_free(y2);

        // Donated slice_update on a shared uint32 view must NOT overwrite sibling handle y32_2.
        var y32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(y32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_view(&y32, x, .uint32, cpu));
        var y32_2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(y32_2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_set(&y32_2, y32));
        const before_hi = m.mlx_array_data_uint32(y32_2).?[1];
        var upd32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(upd32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&upd32, &[_]c_int{2}, 1, .uint32, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&y32, y32, upd32, &[_]c_int{0}, 1, &[_]c_int{2}, 1, &[_]c_int{1}, 1, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y32));
        try std.testing.expectEqual(@as(u32, 0), m.mlx_array_data_uint32(y32).?[1]);
        try std.testing.expectEqual(before_hi, m.mlx_array_data_uint32(y32_2).?[1]);
    }

    // Seq 2: y = view(x, u64); z = slice(y); free(x); add(y, y, gpu); z stays live and shares one buffer.
    {
        var x = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&x, &[_]c_int{4}, 1, .float64, cpu));
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_view(&y, x, .uint64, cpu));
        var z = m.mlx_array_new();
        defer _ = m.mlx_array_free(z);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&z, y, &[_]c_int{1}, 1, &[_]c_int{3}, 1, &[_]c_int{1}, 1, cpu));
        // Verify x, y, and z share one underlying buffer before freeing x.
        const xp: [*]f64 = @constCast(m.mlx_array_data_float64(x).?);
        xp[1] = 7.25;
        const seven_bits: u64 = @bitCast(@as(f64, 7.25));
        const one_bits: u64 = @bitCast(@as(f64, 1.0));
        try std.testing.expectEqual(seven_bits, m.mlx_array_data_uint64(y).?[1]);
        try std.testing.expectEqual(seven_bits, m.mlx_array_data_uint64(z).?[0]);

        _ = m.mlx_array_free(x);
        var sum = m.mlx_array_new();
        defer _ = m.mlx_array_free(sum);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&sum, y, y, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sum));
        try std.testing.expectEqual(seven_bits *% 2, m.mlx_array_data_uint64(sum).?[1]);
        // z must still read the live shared buffer cleanly on both CPU and GPU.
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(z));
        try std.testing.expectEqual(seven_bits, m.mlx_array_data_uint64(z).?[0]);
        try std.testing.expectEqual(one_bits, m.mlx_array_data_uint64(z).?[1]);
        var zsum = m.mlx_array_new();
        defer _ = m.mlx_array_free(zsum);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&zsum, z, z, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(zsum));
        try std.testing.expectEqual(seven_bits *% 2, m.mlx_array_data_uint64(zsum).?[0]);
    }

    // Seq 3 (verdict 1798136969449-0, red at 3129c7b3 / 02c11ef5): host-only complex64 CPU array ->
    // mlx_view through float64/float32 -> GPU add must materialize a real MTLBuffer (no null buffer).
    {
        const raw_c64 = [_]f32{ 1.5, -2.5, 3.0, 4.0 };
        const c_cpu = try m.makeHostComplex64Array(&.{2}, false, @ptrCast(&raw_c64));
        defer _ = m.mlx_array_free(c_cpu);

        // Direct complex64 (host-only) -> float32 -> GPU add
        var vf_direct = m.mlx_array_new();
        defer _ = m.mlx_array_free(vf_direct);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_view(&vf_direct, c_cpu, .float32, cpu));
        var sum_direct = m.mlx_array_new();
        defer _ = m.mlx_array_free(sum_direct);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&sum_direct, vf_direct, vf_direct, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sum_direct));
        try std.testing.expectEqualSlices(f32, &.{ 3.0, -5.0, 6.0, 8.0 }, m.mlx_array_data_float32(sum_direct).?[0..4]);

        // Host-only complex64 -> float64 -> float32 -> GPU add (hit the float64 isHostOnlyBuf branch at 3129c7b3)
        var v64 = m.mlx_array_new();
        defer _ = m.mlx_array_free(v64);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_view(&v64, c_cpu, .float64, cpu));
        var vf_via64 = m.mlx_array_new();
        defer _ = m.mlx_array_free(vf_via64);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_view(&vf_via64, v64, .float32, cpu));
        var sum_via64 = m.mlx_array_new();
        defer _ = m.mlx_array_free(sum_via64);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&sum_via64, vf_via64, vf_via64, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sum_via64));
        try std.testing.expectEqualSlices(f32, &.{ 3.0, -5.0, 6.0, 8.0 }, m.mlx_array_data_float32(sum_via64).?[0..4]);
    }

    // 2. #1263 Probe 2: mlx_full with f64 scalar into f32 target refuses GPU and succeeds on CPU.
    {
        const sc = m.mlx_array_new_double(2.5);
        defer _ = m.mlx_array_free(sc);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expect(m.mlx_full(&out, &[_]c_int{4}, 1, sc, .float32, gpu) != 0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&out, &[_]c_int{4}, 1, sc, .float32, cpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try std.testing.expectEqual(@as(f32, 2.5), m.mlx_array_data_float32(out).?[0]);
    }

    // 3. Bucket A: arange, ones, tri, unary (contig + reversed), binary (remainder/divmod/arctan2/logaddexp),
    //    logical ops, addmm, searchsorted, repeat/tile/diff/take/take_along_axis, and GPU refusals.
    {
        var ar = m.mlx_array_new();
        defer _ = m.mlx_array_free(ar);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&ar, 0.3, 1.0, 0.1, .float64, cpu));
        try std.testing.expectEqual(@as(c_int, 7), m.mlx_array_dim(ar, 0));
        try std.testing.expectEqual(@as(f64, 0.3), m.mlx_array_data_float64(ar).?[0]);
        try std.testing.expect(m.mlx_arange(&ar, 0.0, 4.0, 1.0, .float64, gpu) != 0);

        const a = try makeF64(&.{ -0.0, 7.0, -7.0, 6.0, -6.0 }, &.{5}, cpu);
        defer _ = m.mlx_array_free(a);
        const b = try makeF64(&.{ 1.0, 2.5, 2.5, 3.0, 3.0 }, &.{5}, cpu);
        defer _ = m.mlx_array_free(b);
        var ra = m.mlx_array_new();
        defer _ = m.mlx_array_free(ra);
        var rb = m.mlx_array_new();
        defer _ = m.mlx_array_free(rb);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&ra, a, &[_]c_int{4}, 1, &[_]c_int{-6}, 1, &[_]c_int{-1}, 1, cpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&rb, b, &[_]c_int{4}, 1, &[_]c_int{-6}, 1, &[_]c_int{-1}, 1, cpu));
        var rem_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(rem_c);
        var rem_s = m.mlx_array_new();
        defer _ = m.mlx_array_free(rem_s);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_remainder(&rem_c, a, b, cpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_remainder(&rem_s, ra, rb, cpu));
        // Contiguous SIMD remainder(-0.0, 1.0) == +0.0, scalar reversed remainder(-0.0, 1.0) == -0.0.
        try std.testing.expectEqual(@as(u64, 0x0000000000000000), @as(u64, @bitCast(m.mlx_array_data_float64(rem_c).?[0])));
        try std.testing.expectEqual(@as(u64, 0x8000000000000000), @as(u64, @bitCast(m.mlx_array_data_float64(rem_s).?[4])));

        // addmm 2D + K=0 NaN*0 = NaN, beta=0 K>0 ignores NaN in c.
        const c_nan = try makeF64(&.{ std.math.nan(f64), 1.0, 2.0, 3.0 }, &.{ 2, 2 }, cpu);
        defer _ = m.mlx_array_free(c_nan);
        const m1 = try makeF64(&.{ 1.0, 2.0, 3.0, 4.0 }, &.{ 2, 2 }, cpu);
        defer _ = m.mlx_array_free(m1);
        var mm = m.mlx_array_new();
        defer _ = m.mlx_array_free(mm);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_addmm(&mm, c_nan, m1, m1, 1.0, 0.0, cpu));
        try std.testing.expect(!std.math.isNan(m.mlx_array_data_float64(mm).?[0]));
        try std.testing.expectEqual(@as(f64, 7.0), m.mlx_array_data_float64(mm).?[0]);
        try std.testing.expect(m.mlx_addmm(&mm, c_nan, m1, m1, 1.0, 0.0, gpu) != 0);

        // searchsorted left & right with NaN.
        const seq = try makeF64(&.{ -1.0, 0.0, 2.0, 2.0, 5.0, std.math.nan(f64) }, &.{6}, cpu);
        defer _ = m.mlx_array_free(seq);
        const qv = try makeF64(&.{ -2.0, -0.0, 0.0, 2.0, 3.0, 6.0, std.math.nan(f64) }, &.{7}, cpu);
        defer _ = m.mlx_array_free(qv);
        var sl = m.mlx_array_new();
        defer _ = m.mlx_array_free(sl);
        var sr = m.mlx_array_new();
        defer _ = m.mlx_array_free(sr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_searchsorted(&sl, seq, qv, "left", cpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_searchsorted(&sr, seq, qv, "right", cpu));
        try std.testing.expectEqualSlices(u32, &.{ 0, 1, 1, 2, 4, 5, 5 }, m.mlx_array_data_uint32(sl).?[0..7]);
        try std.testing.expectEqualSlices(u32, &.{ 0, 2, 2, 4, 4, 5, 6 }, m.mlx_array_data_uint32(sr).?[0..7]);
        try std.testing.expect(m.mlx_searchsorted(&sl, seq, qv, "left", gpu) != 0);
    }
}

test "gpu: #547 remaining f64 mlx_empty and complex64 ops (diff, tri, searchsorted, slice_update*, dynamic slice, CPU inverse hyp/arange/argreduce)" {
    const m = qs.mlx;
    const gpu = m.mlx_default_gpu_stream_new();
    const cpu = m.mlx_default_cpu_stream_new();
    const noop = struct {
        fn h(_: [*:0]const u8, _: ?*anyopaque) callconv(.c) void {}
    }.h;
    m.mlx_set_error_handler(noop, null, null);
    defer m.mlx_set_error_handler(null, null, null);

    const makeC64 = struct {
        fn make(pairs: []const [2]f32, shape: []const c_int) m.mlx_array {
            var inter: [32]f32 = undefined;
            for (pairs, 0..) |pr, i| {
                inter[2 * i] = pr[0];
                inter[2 * i + 1] = pr[1];
            }
            return test_operands.mlxValues(inter[0 .. pairs.len * 2], shape, .complex64);
        }
    }.make;

    // 1. mlx_empty(float64): CPU succeeds, GPU refuses.
    {
        var e_cpu = m.mlx_array_new();
        defer _ = m.mlx_array_free(e_cpu);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_empty(&e_cpu, &[_]c_int{ 2, 3 }, 2, .float64, cpu));
        try std.testing.expectEqual(m.mlx_dtype.float64, m.mlx_array_dtype(e_cpu));
        try std.testing.expectEqual(@as(usize, 6), m.mlx_array_size(e_cpu));
        var e_gpu = m.mlx_array_new();
        defer _ = m.mlx_array_free(e_gpu);
        try std.testing.expect(m.mlx_empty(&e_gpu, &[_]c_int{ 2, 3 }, 2, .float64, gpu) != 0);
    }

    // 2. mlx_diff, mlx_tril, mlx_triu on complex64 (GPU + CPU).
    {
        const a = makeC64(&.{ .{ 1, 2 }, .{ 4, -1 }, .{ 9, 3 }, .{ 2, 0 }, .{ 5, 5 }, .{ -1, 2 } }, &.{ 2, 3 });
        defer _ = m.mlx_array_free(a);
        for ([_]m.mlx_stream{ gpu, cpu }) |st| {
            var d = m.mlx_array_new();
            defer _ = m.mlx_array_free(d);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_diff(&d, a, 1, 1, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(d));
            const dp = @as([*]const f32, @ptrCast(@alignCast(m.mlx_array_data_raw(d).?)));
            try std.testing.expectApproxEqAbs(@as(f32, 3.0), dp[0], 1e-6);
            try std.testing.expectApproxEqAbs(@as(f32, -3.0), dp[1], 1e-6);
            try std.testing.expectApproxEqAbs(@as(f32, 5.0), dp[2], 1e-6);
            try std.testing.expectApproxEqAbs(@as(f32, 4.0), dp[3], 1e-6);
        }
        const sq = makeC64(&.{ .{ 1, 1 }, .{ 2, 2 }, .{ 3, 3 }, .{ 4, 4 } }, &.{ 2, 2 });
        defer _ = m.mlx_array_free(sq);
        for ([_]m.mlx_stream{ gpu, cpu }) |st| {
            var lo = m.mlx_array_new();
            defer _ = m.mlx_array_free(lo);
            var hi = m.mlx_array_new();
            defer _ = m.mlx_array_free(hi);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_tril(&lo, sq, 0, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_triu(&hi, sq, 1, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(lo));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(hi));
            const lp = @as([*]const f32, @ptrCast(@alignCast(m.mlx_array_data_raw(lo).?)));
            const hp = @as([*]const f32, @ptrCast(@alignCast(m.mlx_array_data_raw(hi).?)));
            try std.testing.expectEqual(@as(f32, 0.0), lp[2]);
            try std.testing.expectEqual(@as(f32, 0.0), lp[3]);
            try std.testing.expectEqual(@as(f32, 3.0), lp[4]);
            try std.testing.expectEqual(@as(f32, 2.0), hp[2]);
            try std.testing.expectEqual(@as(f32, 0.0), hp[0]);
            try std.testing.expectEqual(@as(f32, 0.0), hp[6]);
        }
    }

    // 3. mlx_searchsorted on complex64 (GPU + CPU, left/right + NaN sorts last).
    {
        const nan32 = std.math.nan(f32);
        const seq = makeC64(&.{ .{ -1, 0 }, .{ 1, -2 }, .{ 1, 3 }, .{ 4, 0 }, .{ nan32, 0 } }, &.{5});
        defer _ = m.mlx_array_free(seq);
        const q = makeC64(&.{ .{ -2, 0 }, .{ 1, -2 }, .{ 1, 0 }, .{ 5, 0 }, .{ nan32, 1 } }, &.{5});
        defer _ = m.mlx_array_free(q);
        for ([_]m.mlx_stream{ gpu, cpu }) |st| {
            var sl = m.mlx_array_new();
            defer _ = m.mlx_array_free(sl);
            var sr = m.mlx_array_new();
            defer _ = m.mlx_array_free(sr);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_searchsorted(&sl, seq, q, "left", st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_searchsorted(&sr, seq, q, "right", st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sl));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sr));
            try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 4, 4 }, m.mlx_array_data_uint32(sl).?[0..5]);
            try std.testing.expectEqualSlices(u32, &.{ 0, 2, 2, 4, 5 }, m.mlx_array_data_uint32(sr).?[0..5]);
        }
    }

    // 4. mlx_slice_update, mlx_slice_update_{add,prod,max,min}, mlx_slice_dynamic, mlx_slice_update_dynamic (GPU + CPU).
    {
        const a = makeC64(&.{ .{ 1, 1 }, .{ 2, 2 }, .{ 3, 3 }, .{ 4, 4 }, .{ 5, 5 }, .{ 6, 6 } }, &.{ 2, 3 });
        defer _ = m.mlx_array_free(a);
        const u = makeC64(&.{ .{ 10, -1 }, .{ 20, -2 }, .{ 30, -3 }, .{ 40, -4 } }, &.{ 2, 2 });
        defer _ = m.mlx_array_free(u);
        const st_i = test_operands.mlxElements(i32, &.{1}, &.{1}, .int32);
        defer _ = m.mlx_array_free(st_i);
        for ([_]m.mlx_stream{ gpu, cpu }) |st| {
            var su = m.mlx_array_new();
            defer _ = m.mlx_array_free(su);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&su, a, u, &[_]c_int{ 0, 1 }, 2, &[_]c_int{ 2, 3 }, 2, &[_]c_int{ 1, 1 }, 2, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(su));
            const sup = @as([*]const f32, @ptrCast(@alignCast(m.mlx_array_data_raw(su).?)));
            try std.testing.expectEqual(@as(f32, 1.0), sup[0]);
            try std.testing.expectEqual(@as(f32, 10.0), sup[2]);
            try std.testing.expectEqual(@as(f32, -1.0), sup[3]);

            var sa = m.mlx_array_new();
            defer _ = m.mlx_array_free(sa);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_add(&sa, a, u, &[_]c_int{ 0, 1 }, 2, &[_]c_int{ 2, 3 }, 2, &[_]c_int{ 1, 1 }, 2, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sa));
            const sap = @as([*]const f32, @ptrCast(@alignCast(m.mlx_array_data_raw(sa).?)));
            try std.testing.expectEqual(@as(f32, 12.0), sap[2]);
            try std.testing.expectEqual(@as(f32, 1.0), sap[3]);

            var sp = m.mlx_array_new();
            defer _ = m.mlx_array_free(sp);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_prod(&sp, a, u, &[_]c_int{ 0, 1 }, 2, &[_]c_int{ 2, 3 }, 2, &[_]c_int{ 1, 1 }, 2, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sp));
            const spp = @as([*]const f32, @ptrCast(@alignCast(m.mlx_array_data_raw(sp).?)));
            // (2+2i)*(10-1i) = (20+2) + (-2+20)i = 22 + 18i
            try std.testing.expectApproxEqAbs(@as(f32, 22.0), spp[2], 1e-5);
            try std.testing.expectApproxEqAbs(@as(f32, 18.0), spp[3], 1e-5);

            var smx = m.mlx_array_new();
            defer _ = m.mlx_array_free(smx);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_max(&smx, a, u, &[_]c_int{ 0, 1 }, 2, &[_]c_int{ 2, 3 }, 2, &[_]c_int{ 1, 1 }, 2, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(smx));
            try std.testing.expectEqual(@as(f32, 10.0), @as([*]const f32, @ptrCast(@alignCast(m.mlx_array_data_raw(smx).?)))[2]);

            var smn = m.mlx_array_new();
            defer _ = m.mlx_array_free(smn);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_min(&smn, a, u, &[_]c_int{ 0, 1 }, 2, &[_]c_int{ 2, 3 }, 2, &[_]c_int{ 1, 1 }, 2, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(smn));
            try std.testing.expectEqual(@as(f32, 2.0), @as([*]const f32, @ptrCast(@alignCast(m.mlx_array_data_raw(smn).?)))[2]);

            var sd = m.mlx_array_new();
            defer _ = m.mlx_array_free(sd);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_dynamic(&sd, a, st_i, &[_]c_int{1}, 1, &[_]c_int{ 2, 2 }, 2, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sd));
            const sdp = @as([*]const f32, @ptrCast(@alignCast(m.mlx_array_data_raw(sd).?)));
            try std.testing.expectEqual(@as(f32, 2.0), sdp[0]);
            try std.testing.expectEqual(@as(f32, 6.0), sdp[6]);

            var sud = m.mlx_array_new();
            defer _ = m.mlx_array_free(sud);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_dynamic(&sud, a, u, st_i, &[_]c_int{1}, 1, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sud));
            const sudp = @as([*]const f32, @ptrCast(@alignCast(m.mlx_array_data_raw(sud).?)));
            try std.testing.expectEqual(@as(f32, 1.0), sudp[0]);
            try std.testing.expectEqual(@as(f32, 10.0), sudp[2]);
            try std.testing.expectEqual(@as(f32, 40.0), sudp[10]);
        }

        // 4b. Blocking #1 regression: host-only column-major complex64 passed to GPU slice_dynamic,
        // slice_update, and slice_update_dynamic (ensureGpuComplex64Box converts host box to row-major,
        // so strides/offsets must come from the returned GPU box).
        {
            var h6 = m.mlx_array_new();
            defer _ = m.mlx_array_free(h6);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&h6, 0.0, 6.0, 1.0, .complex64, cpu));
            var h32 = m.mlx_array_new();
            defer _ = m.mlx_array_free(h32);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&h32, h6, &[_]c_int{ 3, 2 }, 2, cpu));
            var h_colmaj = m.mlx_array_new();
            defer _ = m.mlx_array_free(h_colmaj);
            // Logical [2, 3]: [[0, 2, 4], [1, 3, 5]], host-only with strides [1, 2].
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&h_colmaj, h32, cpu));

            var sd_cm = m.mlx_array_new();
            defer _ = m.mlx_array_free(sd_cm);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_dynamic(&sd_cm, h_colmaj, st_i, &[_]c_int{1}, 1, &[_]c_int{ 2, 2 }, 2, gpu));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sd_cm));
            const sdp = @as([*]const f32, @ptrCast(@alignCast(m.mlx_array_data_raw(sd_cm).?)));
            try std.testing.expectEqual(@as(f32, 2.0), sdp[0]);
            try std.testing.expectEqual(@as(f32, 4.0), sdp[2]);
            try std.testing.expectEqual(@as(f32, 3.0), sdp[4]);
            try std.testing.expectEqual(@as(f32, 5.0), sdp[6]);

            var h4 = m.mlx_array_new();
            defer _ = m.mlx_array_free(h4);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&h4, 10.0, 14.0, 1.0, .complex64, cpu));
            var h22 = m.mlx_array_new();
            defer _ = m.mlx_array_free(h22);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&h22, h4, &[_]c_int{ 2, 2 }, 2, cpu));
            var u_colmaj = m.mlx_array_new();
            defer _ = m.mlx_array_free(u_colmaj);
            // Logical [2, 2]: [[10, 12], [11, 13]], host-only with strides [1, 2].
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&u_colmaj, h22, cpu));

            var su_cm = m.mlx_array_new();
            defer _ = m.mlx_array_free(su_cm);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&su_cm, a, u_colmaj, &[_]c_int{ 0, 1 }, 2, &[_]c_int{ 2, 3 }, 2, &[_]c_int{ 1, 1 }, 2, gpu));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(su_cm));
            const sup = @as([*]const f32, @ptrCast(@alignCast(m.mlx_array_data_raw(su_cm).?)));
            try std.testing.expectEqual(@as(f32, 10.0), sup[2]);
            try std.testing.expectEqual(@as(f32, 12.0), sup[4]);
            try std.testing.expectEqual(@as(f32, 11.0), sup[8]);
            try std.testing.expectEqual(@as(f32, 13.0), sup[10]);

            var sud_cm = m.mlx_array_new();
            defer _ = m.mlx_array_free(sud_cm);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_dynamic(&sud_cm, a, u_colmaj, st_i, &[_]c_int{1}, 1, gpu));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(sud_cm));
            const sudp = @as([*]const f32, @ptrCast(@alignCast(m.mlx_array_data_raw(sud_cm).?)));
            try std.testing.expectEqual(@as(f32, 10.0), sudp[2]);
            try std.testing.expectEqual(@as(f32, 12.0), sudp[4]);
            try std.testing.expectEqual(@as(f32, 11.0), sudp[8]);
            try std.testing.expectEqual(@as(f32, 13.0), sudp[10]);
        }

        // 4c. Item #5 regression: CPU slice_update_max / min NaN semantics match Stock CPU simd::maximum / minimum.
        {
            const nan32 = std.math.nan(f32);
            const s5 = makeC64(&.{ .{ 0, 0 }, .{ 1, 2 }, .{ nan32, 2 }, .{ 1, nan32 }, .{ 3, 4 } }, &.{5});
            defer _ = m.mlx_array_free(s5);
            const upd4 = makeC64(&.{ .{ nan32, 5 }, .{ 2, 5 }, .{ 2, 5 }, .{ 2, nan32 } }, &.{4});
            defer _ = m.mlx_array_free(upd4);
            var pmx = m.mlx_array_new();
            defer _ = m.mlx_array_free(pmx);
            var pmn = m.mlx_array_new();
            defer _ = m.mlx_array_free(pmn);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_max(&pmx, s5, upd4, &[_]c_int{1}, 1, &[_]c_int{5}, 1, &[_]c_int{1}, 1, cpu));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_min(&pmn, s5, upd4, &[_]c_int{1}, 1, &[_]c_int{5}, 1, &[_]c_int{1}, 1, cpu));
            const mxp = @as([*]const f32, @ptrCast(@alignCast(m.mlx_array_data_raw(pmx).?)));
            const mnp = @as([*]const f32, @ptrCast(@alignCast(m.mlx_array_data_raw(pmn).?)));
            // max[1..5] = [(nan, 5), (nan, 2), (1, nan), (3, 4)]
            try std.testing.expect(std.math.isNan(mxp[2]) and mxp[3] == 5.0);
            try std.testing.expect(std.math.isNan(mxp[4]) and mxp[5] == 2.0);
            try std.testing.expect(mxp[6] == 1.0 and std.math.isNan(mxp[7]));
            try std.testing.expect(mxp[8] == 3.0 and mxp[9] == 4.0);
            // min[1..5] = [(nan, 5), (nan, 2), (1, nan), (2, nan)]
            try std.testing.expect(std.math.isNan(mnp[2]) and mnp[3] == 5.0);
            try std.testing.expect(std.math.isNan(mnp[4]) and mnp[5] == 2.0);
            try std.testing.expect(mnp[6] == 1.0 and std.math.isNan(mnp[7]));
            try std.testing.expect(mnp[8] == 2.0 and std.math.isNan(mnp[9]));
        }
    }

    // 5. CPU-only complex64 ops: arcsinh, arccosh, arctanh, arange, argmax/argmin (GPU refuses as in Stock).
    {
        const z = makeC64(&.{ .{ 0.5, -0.25 }, .{ 2.0, -3.0 } }, &.{2});
        defer _ = m.mlx_array_free(z);
        var o1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(o1);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arcsinh(&o1, z, cpu));
        try std.testing.expectApproxEqAbs(@as(f32, 0.4926757), @as([*]const f32, @ptrCast(@alignCast(m.mlx_array_data_raw(o1).?)))[0], 1e-5);
        try std.testing.expect(m.mlx_arcsinh(&o1, z, gpu) != 0);

        var o2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(o2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arccosh(&o2, z, cpu));
        try std.testing.expectApproxEqAbs(@as(f32, 0.2813961), @as([*]const f32, @ptrCast(@alignCast(m.mlx_array_data_raw(o2).?)))[0], 1e-5);
        try std.testing.expect(m.mlx_arccosh(&o2, z, gpu) != 0);

        var o3 = m.mlx_array_new();
        defer _ = m.mlx_array_free(o3);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arctanh(&o3, z, cpu));
        try std.testing.expectApproxEqAbs(@as(f32, 0.5003700), @as([*]const f32, @ptrCast(@alignCast(m.mlx_array_data_raw(o3).?)))[0], 1e-5);
        try std.testing.expect(m.mlx_arctanh(&o3, z, gpu) != 0);

        var ar = m.mlx_array_new();
        defer _ = m.mlx_array_free(ar);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&ar, 1.5, 4.5, 0.5, .complex64, cpu));
        try std.testing.expectEqual(@as(usize, 6), m.mlx_array_size(ar));
        const arp = @as([*]const f32, @ptrCast(@alignCast(m.mlx_array_data_raw(ar).?)));
        try std.testing.expectEqual(@as(f32, 1.5), arp[0]);
        try std.testing.expectEqual(@as(f32, 0.0), arp[1]);
        try std.testing.expectEqual(@as(f32, 4.0), arp[10]);
        try std.testing.expect(m.mlx_arange(&ar, 0.0, 4.0, 1.0, .complex64, gpu) != 0);

        // Blocking #2 regression: f64-computed next before f32 cast (arangeScalars(.float32)).
        var ar_big = m.mlx_array_new();
        defer _ = m.mlx_array_free(ar_big);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&ar_big, 16777217.0, 16777221.0, 1.0, .complex64, cpu));
        try std.testing.expectEqual(@as(usize, 4), m.mlx_array_size(ar_big));
        const abp = @as([*]const f32, @ptrCast(@alignCast(m.mlx_array_data_raw(ar_big).?)));
        try std.testing.expectEqual(@as(f32, 16777216.0), abp[0]);
        try std.testing.expectEqual(@as(f32, 16777218.0), abp[2]);
        try std.testing.expectEqual(@as(f32, 16777220.0), abp[4]);
        try std.testing.expectEqual(@as(f32, 16777222.0), abp[6]);

        // Item #4: Stock MLX CPU arg_reduce rule `(!std::isnan(cur) && std::isnan(x)) || op(x, cur)`
        // with lexicographic (re, im) compare (verified against Stock MLX 0.33.0 CPU).
        const nan32 = std.math.nan(f32);
        const am_cases = [_]struct { vals: []const [2]f32, max: u32, min: u32 }{
            .{ .vals = &.{ .{ 5.0, 0.0 }, .{ 1.0, nan32 }, .{ 2.0, 0.0 } }, .max = 2, .min = 1 },
            .{ .vals = &.{ .{ 1.0, nan32 }, .{ 2.0, nan32 } }, .max = 1, .min = 0 },
            .{ .vals = &.{ .{ 2.0, nan32 }, .{ 1.0, nan32 } }, .max = 0, .min = 1 },
            .{ .vals = &.{ .{ nan32, 1.0 }, .{ nan32, 2.0 } }, .max = 0, .min = 0 },
        };
        for (am_cases) |tc| {
            const am_in = makeC64(tc.vals, &.{@intCast(tc.vals.len)});
            defer _ = m.mlx_array_free(am_in);
            var amx = m.mlx_array_new();
            defer _ = m.mlx_array_free(amx);
            var amn = m.mlx_array_new();
            defer _ = m.mlx_array_free(amn);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_argmax(&amx, am_in, false, cpu));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_argmin(&amn, am_in, false, cpu));
            try std.testing.expectEqual(tc.max, m.mlx_array_data_uint32(amx).?[0]);
            try std.testing.expectEqual(tc.min, m.mlx_array_data_uint32(amn).?[0]);
            try std.testing.expect(m.mlx_argmax(&amx, am_in, false, gpu) != 0);
            try std.testing.expect(m.mlx_argmin_axis(&amn, am_in, 0, false, gpu) != 0);
        }
    }
}

test "gpu: #1263 host readers sync in-flight GPU writes on shared views" {
    const m = qs.mlx;
    defer m.shutdown();
    const cpu = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu);
    const gpu = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(gpu);

    const N: c_int = 512;
    const half_cols: c_int = @divExact(N, 2);
    const shape2 = [_]c_int{ N, N };
    const shape_f64 = [_]c_int{ N, half_cols };
    const total_f32: c_int = N * N;
    const half_n: usize = @intCast(N * half_cols);

    // Two adjacent f32 = 2.0000002f (0x40000001_40000001) form a finite f64 whose low byte is 1
    // (non-zero for item_bool) and differs from the 7.0f/7.0 poison value in every byte.
    const want_f32_bits: u32 = 0x4000_0001;
    const want_f32: f32 = @bitCast(want_f32_bits);
    const want_f64_bits: u64 = (@as(u64, want_f32_bits) << 32) | @as(u64, want_f32_bits);
    const want_f64: f64 = @bitCast(want_f64_bits);

    // Pre-build operands on GPU and synchronize them once before the race loop.
    var a_ones = m.mlx_array_new();
    defer _ = m.mlx_array_free(a_ones);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&a_ones, &shape2, 2, .float32, gpu));

    const b_val = test_operands.mlxElements(f32, &.{1.0 / 256.0}, &.{}, .float32);
    defer _ = m.mlx_array_free(b_val);
    var b_mat = m.mlx_array_new();
    defer _ = m.mlx_array_free(b_mat);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&b_mat, &shape2, 2, b_val, .float32, gpu));

    const b_id_val = test_operands.mlxElements(f32, &.{1.0 / 512.0}, &.{}, .float32);
    defer _ = m.mlx_array_free(b_id_val);
    var b_id = m.mlx_array_new();
    defer _ = m.mlx_array_free(b_id);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&b_id, &shape2, 2, b_id_val, .float32, gpu));

    const eps_val = test_operands.mlxElements(f32, &.{want_f32 - 2.0}, &.{}, .float32);
    defer _ = m.mlx_array_free(eps_val);
    const poison_f64_s = test_operands.mlxElements(f64, &.{7.0}, &.{}, .float64);
    defer _ = m.mlx_array_free(poison_f64_s);
    const mm_rhs_s = test_operands.mlxElements(f64, &.{1.0}, &.{}, .float64);
    defer _ = m.mlx_array_free(mm_rhs_s);
    var mm_rhs = m.mlx_array_new();
    defer _ = m.mlx_array_free(mm_rhs);
    const rhs_shape = [_]c_int{ half_cols, 1 };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&mm_rhs, &rhs_shape, 2, mm_rhs_s, .float64, cpu));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(a_ones));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(b_mat));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(b_id));

    // In-place GPU copy kernel (`dst[i] = src[i]`) that writes into a shared `mlx_view` buffer.
    const in_names = m.mlx_vector_string_new_data(&.{ "dst", "src" }, 2);
    defer _ = m.mlx_vector_string_free(in_names);
    const out_names = m.mlx_vector_string_new_data(&.{"dummy"}, 1);
    defer _ = m.mlx_vector_string_free(out_names);
    const copy_kern = m.mlx_fast_metal_kernel_new("sync_probe_copy_in_place", in_names, out_names,
        \\uint i = thread_position_in_grid.x;
        \\((device float*)dst)[i] = src[i];
        \\if (i == 0) dummy[0] = 1.0f;
    , "", true, false);
    defer _ = m.mlx_fast_metal_kernel_free(copy_kern);
    try m.setFastMetalKernelWriteMask(copy_kern.ctx, 0b1);
    const kcfg = m.mlx_fast_metal_kernel_config_new();
    defer _ = m.mlx_fast_metal_kernel_config_free(kcfg);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &[_]c_int{1}, 1, .float32));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(kcfg, total_f32, 1, 1));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_thread_group(kcfg, 256, 1, 1));

    // Poison a pooled [512, 512] f32 buffer with 7.0f so recycled GPU output buffers hold stale bits.
    {
        const poison_s = test_operands.mlxElements(f32, &.{7.0}, &.{}, .float32);
        defer _ = m.mlx_array_free(poison_s);
        var poison = m.mlx_array_new();
        defer _ = m.mlx_array_free(poison);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&poison, &shape2, 2, poison_s, .float32, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(poison));
    }

    // Exercise each host reader class directly after an unflushed GPU write without calling eval():
    // 0: runHostF64Unary (mlx_tanh), 1: mlx_negative, 2: runBinaryOpHostF64 (mlx_add),
    // 3: mlx_copy, 4: mlx_astype(f64->f32), 5: mlx_matmul (ensureHostF64Box + direct hostPtr),
    // 6: mlx_array_item_{float32,int32,bool}, 7: complex64 CPU hostViewOf/hostViewWithLayout
    // (mlx_imag + mlx_add), 8: 0-D view_of readyScalarBits (hasWriteEpochInActiveRuntime on root).
    for (0..9) |mode| {
        // Pre-allocate the f64 buffer with stale 7.0 and create its zero-copy f32 view BEFORE GPU work.
        var x_f64 = m.mlx_array_new();
        defer _ = m.mlx_array_free(x_f64);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&x_f64, &shape_f64, 2, poison_f64_s, .float64, cpu));
        var v_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(v_f32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_view(&v_f32, x_f64, .float32, cpu));

        var c0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(c0);
        var c1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(c1);
        var c2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(c2);
        var c3 = m.mlx_array_new();
        defer _ = m.mlx_array_free(c3);
        var c4 = m.mlx_array_new();
        defer _ = m.mlx_array_free(c4);
        var c5 = m.mlx_array_new();
        defer _ = m.mlx_array_free(c5);
        var c_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(c_out);

        // 6 chained 512x512 GPU matmuls + add (all elements = want_f32 = 0x40000001), NOT evaluated yet.
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&c0, a_ones, b_mat, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&c1, c0, b_id, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&c2, c1, b_id, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&c3, c2, b_id, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&c4, c3, b_id, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&c5, c4, b_id, gpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&c_out, c5, eps_val, gpu));

        if (mode <= 6) {
            // Write c_out into v_f32 (sharing x_f64's MTLBuffer) IN PLACE on GPU without eval.
            const kin = m.mlx_vector_array_new_data(&.{ v_f32, c_out }, 2);
            defer _ = m.mlx_vector_array_free(kin);
            var kout = m.mlx_vector_array_new();
            defer _ = m.mlx_vector_array_free(kout);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&kout, copy_kern, kin, kcfg, gpu));
        }

        switch (mode) {
            0 => {
                var r = m.mlx_array_new();
                defer _ = m.mlx_array_free(r);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_tanh(&r, x_f64, cpu));
                const got = m.mlx_array_data_float64(r).?;
                const want_tanh = std.math.tanh(want_f64);
                try std.testing.expect(@abs(got[0] - want_tanh) < 1e-12);
                try std.testing.expect(@abs(got[half_n - 1] - want_tanh) < 1e-12);
            },
            1 => {
                var r = m.mlx_array_new();
                defer _ = m.mlx_array_free(r);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_negative(&r, x_f64, cpu));
                const got = m.mlx_array_data_float64(r).?;
                try std.testing.expectEqual(-want_f64, got[0]);
                try std.testing.expectEqual(-want_f64, got[half_n - 1]);
            },
            2 => {
                var r = m.mlx_array_new();
                defer _ = m.mlx_array_free(r);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&r, x_f64, x_f64, cpu));
                const got = m.mlx_array_data_float64(r).?;
                try std.testing.expectEqual(want_f64 + want_f64, got[0]);
                try std.testing.expectEqual(want_f64 + want_f64, got[half_n - 1]);
            },
            3 => {
                var r = m.mlx_array_new();
                defer _ = m.mlx_array_free(r);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&r, x_f64, cpu));
                const got = m.mlx_array_data_float64(r).?;
                try std.testing.expectEqual(want_f64, got[0]);
                try std.testing.expectEqual(want_f64, got[half_n - 1]);
            },
            4 => {
                var r = m.mlx_array_new();
                defer _ = m.mlx_array_free(r);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&r, x_f64, .float32, cpu));
                const got = m.mlx_array_data_float32(r).?;
                try std.testing.expectEqual(@as(f32, @floatCast(want_f64)), got[0]);
                try std.testing.expectEqual(@as(f32, @floatCast(want_f64)), got[half_n - 1]);
            },
            5 => {
                var r = m.mlx_array_new();
                defer _ = m.mlx_array_free(r);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&r, x_f64, mm_rhs, cpu));
                const got = m.mlx_array_data_float64(r).?;
                const want_dot = want_f64 * @as(f64, @floatFromInt(half_cols));
                try std.testing.expectEqual(want_dot, got[0]);
                try std.testing.expectEqual(want_dot, got[@intCast(N - 1)]);
            },
            6 => {
                const st = [_]c_int{ N - 1, half_cols - 1 };
                const sp = [_]c_int{ N, half_cols };
                const sr = [_]c_int{ 1, 1 };
                var tail1 = m.mlx_array_new();
                defer _ = m.mlx_array_free(tail1);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&tail1, x_f64, &st, 2, &sp, 2, &sr, 2, cpu));
                var got_f32: f32 = 0;
                var got_i32: i32 = 0;
                var got_b: bool = false;
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_float32(&got_f32, tail1));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_int32(&got_i32, tail1));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_bool(&got_b, tail1));
                try std.testing.expectEqual(want_f32_bits, @as(u32, @bitCast(got_f32)));
                try std.testing.expectEqual(@as(i32, @bitCast(want_f32_bits)), got_i32);
                try std.testing.expectEqual(true, got_b);
            },
            7 => {
                // Non-float64: zero-copy complex64 view of in-flight GPU output read on CPU stream.
                var x_c64 = m.mlx_array_new();
                defer _ = m.mlx_array_free(x_c64);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_view(&x_c64, c_out, .complex64, gpu));
                var im = m.mlx_array_new();
                defer _ = m.mlx_array_free(im);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_imag(&im, x_c64, cpu));
                const got_im = m.mlx_array_data_float32(im).?;
                try std.testing.expectEqual(want_f32_bits, @as(u32, @bitCast(got_im[0])));
                try std.testing.expectEqual(want_f32_bits, @as(u32, @bitCast(got_im[half_n - 1])));

                var csum = m.mlx_array_new();
                defer _ = m.mlx_array_free(csum);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&csum, x_c64, x_c64, cpu));
                var im2 = m.mlx_array_new();
                defer _ = m.mlx_array_free(im2);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_imag(&im2, csum, cpu));
                const got_im2 = m.mlx_array_data_float32(im2).?;
                try std.testing.expectEqual(want_f32 + want_f32, got_im2[0]);
                try std.testing.expectEqual(want_f32 + want_f32, got_im2[half_n - 1]);
            },
            8 => {
                // Non-float64: 0-D view_of an unflushed GPU buffer must NOT look ready to compile_trace.
                const st = [_]c_int{ N - 1, N - 1 };
                const sp = [_]c_int{ N, N };
                const sr = [_]c_int{ 1, 1 };
                var tail1 = m.mlx_array_new();
                defer _ = m.mlx_array_free(tail1);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&tail1, c_out, &st, 2, &sp, 2, &sr, 2, gpu));
                var s0 = m.mlx_array_new();
                defer _ = m.mlx_array_free(s0);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_squeeze(&s0, tail1, gpu));

                const AddCap = struct {
                    cap: m.mlx_array,
                    fn call(res: *m.mlx_vector_array, in: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
                        const self: *@This() = @ptrCast(@alignCast(payload.?));
                        var x = m.mlx_array_new();
                        defer _ = m.mlx_array_free(x);
                        if (m.mlx_vector_array_get(&x, in, 0) != 0) return 1;
                        var y = m.mlx_array_new();
                        defer _ = m.mlx_array_free(y);
                        const gs = m.mlx_default_gpu_stream_new();
                        defer _ = m.mlx_stream_free(gs);
                        if (m.mlx_add(&y, x, self.cap, gs) != 0) return 1;
                        res.* = m.mlx_vector_array_new_value(y);
                        return 0;
                    }
                };
                var state: AddCap = .{ .cap = s0 };
                const plain = m.mlx_closure_new_func_payload(AddCap.call, &state, null);
                defer _ = m.mlx_closure_free(plain);
                var compiled: m.mlx_closure = .{};
                defer _ = m.mlx_closure_free(compiled);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&compiled, plain, false));
                const arg = test_operands.mlxElements(f32, &.{ 1.0, 2.0, 3.0, 4.0 }, &.{4}, .float32);
                defer _ = m.mlx_array_free(arg);
                const args_v = m.mlx_vector_array_new_value(arg);
                defer _ = m.mlx_vector_array_free(args_v);
                var out_v = m.mlx_vector_array_new();
                defer _ = m.mlx_vector_array_free(out_v);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&out_v, compiled, args_v));
                var out0 = m.mlx_array_new();
                defer _ = m.mlx_array_free(out0);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&out0, out_v, 0));
                const got = m.mlx_array_data_float32(out0).?;
                try std.testing.expectEqual(1.0 + want_f32, got[0]);
                try std.testing.expectEqual(4.0 + want_f32, got[3]);
            },
            else => unreachable,
        }
    }
}

test "gpu: #1506 shapeless compile scan, unflatten, reduce, reshape" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const Ctx = struct {
        calls: usize = 0,
        s: m.mlx_stream,
        fn scanFn(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const self: *@This() = @ptrCast(@alignCast(payload.?));
            self.calls += 1;
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            var y = m.mlx_array_new();
            defer _ = m.mlx_array_free(y);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            if (m.mlx_cumsum_axis(&y, x, 1, false, true, .{ .value = .float32, .has_value = false }, self.s) != 0) return -1;
            out.* = m.mlx_vector_array_new_value(y);
            return 0;
        }
        fn unflatFn(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const self: *@This() = @ptrCast(@alignCast(payload.?));
            self.calls += 1;
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            var y = m.mlx_array_new();
            defer _ = m.mlx_array_free(y);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            const sh = [_]c_int{ 2, -1 };
            if (m.mlx_unflatten(&y, x, -1, &sh, 2, self.s) != 0) return -1;
            out.* = m.mlx_vector_array_new_value(y);
            return 0;
        }
        fn reduceFn(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const self: *@This() = @ptrCast(@alignCast(payload.?));
            self.calls += 1;
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            var y = m.mlx_array_new();
            defer _ = m.mlx_array_free(y);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            if (m.mlx_sum_axis(&y, x, 1, false, self.s) != 0) return -1;
            out.* = m.mlx_vector_array_new_value(y);
            return 0;
        }
        fn reshapeFn(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const self: *@This() = @ptrCast(@alignCast(payload.?));
            self.calls += 1;
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            var y = m.mlx_array_new();
            defer _ = m.mlx_array_free(y);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            const sh = [_]c_int{ 6, -1 };
            if (m.mlx_reshape(&y, x, &sh, 2, self.s) != 0) return -1;
            out.* = m.mlx_vector_array_new_value(y);
            return 0;
        }
    };

    // 1. Scan shapeless: trace once for (2,3) and (3,4).
    {
        var ctx_s = Ctx{ .s = s };
        const eager = m.mlx_closure_new_func_payload(Ctx.scanFn, &ctx_s, null);
        defer _ = m.mlx_closure_free(eager);
        var comp: m.mlx_closure = .{};
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, true));
        defer _ = m.mlx_closure_free(comp);
        var a1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(a1);
        var a2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(a2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&a1, &[_]c_int{ 2, 3 }, 2, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&a2, &[_]c_int{ 3, 4 }, 2, .float32, s));
        const in1 = m.mlx_vector_array_new_value(a1);
        defer _ = m.mlx_vector_array_free(in1);
        const in2 = m.mlx_vector_array_new_value(a2);
        defer _ = m.mlx_vector_array_free(in2);
        var o1 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(o1);
        var o2 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(o2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&o1, comp, in1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&o2, comp, in2));
        try std.testing.expectEqual(@as(usize, 1), ctx_s.calls);
        var r2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(r2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&r2, o2, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(r2));
        try std.testing.expectEqual(@as(f32, 4.0), m.mlx_array_data_float32(r2).?[3]);
    }

    // 2. Unflatten shapeless: trace once for (2,6) and (3,8), refuse (2,5).
    {
        var ctx_u = Ctx{ .s = s };
        const eager = m.mlx_closure_new_func_payload(Ctx.unflatFn, &ctx_u, null);
        defer _ = m.mlx_closure_free(eager);
        var comp: m.mlx_closure = .{};
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, true));
        defer _ = m.mlx_closure_free(comp);
        var a1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(a1);
        var a2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(a2);
        var ab = m.mlx_array_new();
        defer _ = m.mlx_array_free(ab);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&a1, &[_]c_int{ 2, 6 }, 2, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&a2, &[_]c_int{ 3, 8 }, 2, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&ab, &[_]c_int{ 2, 5 }, 2, .float32, s));
        const in1 = m.mlx_vector_array_new_value(a1);
        defer _ = m.mlx_vector_array_free(in1);
        const in2 = m.mlx_vector_array_new_value(a2);
        defer _ = m.mlx_vector_array_free(in2);
        const inb = m.mlx_vector_array_new_value(ab);
        defer _ = m.mlx_vector_array_free(inb);
        var o1 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(o1);
        var o2 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(o2);
        var ob = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(ob);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&o1, comp, in1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&o2, comp, in2));
        try std.testing.expectEqual(@as(usize, 1), ctx_u.calls);
        try std.testing.expect(m.mlx_closure_apply(&ob, comp, inb) != 0);
    }

    // 3. Reduce shapeless: trace once for (2,3) and (4,1).
    {
        var ctx_r = Ctx{ .s = s };
        const eager = m.mlx_closure_new_func_payload(Ctx.reduceFn, &ctx_r, null);
        defer _ = m.mlx_closure_free(eager);
        var comp: m.mlx_closure = .{};
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, true));
        defer _ = m.mlx_closure_free(comp);
        var a1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(a1);
        var a2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(a2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&a1, &[_]c_int{ 2, 3 }, 2, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&a2, &[_]c_int{ 4, 1 }, 2, .float32, s));
        const in1 = m.mlx_vector_array_new_value(a1);
        defer _ = m.mlx_vector_array_free(in1);
        const in2 = m.mlx_vector_array_new_value(a2);
        defer _ = m.mlx_vector_array_free(in2);
        var o1 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(o1);
        var o2 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(o2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&o1, comp, in1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&o2, comp, in2));
        try std.testing.expectEqual(@as(usize, 1), ctx_r.calls);
    }

    // 4. Reshape(6, -1) shapeless: trace once for (2,3,4) and (3,4,2), refuse (5,5).
    {
        var ctx_rs = Ctx{ .s = s };
        const eager = m.mlx_closure_new_func_payload(Ctx.reshapeFn, &ctx_rs, null);
        defer _ = m.mlx_closure_free(eager);
        var comp: m.mlx_closure = .{};
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, true));
        defer _ = m.mlx_closure_free(comp);
        var a1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(a1);
        var a2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(a2);
        var ab = m.mlx_array_new();
        defer _ = m.mlx_array_free(ab);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&a1, &[_]c_int{ 2, 3, 4 }, 3, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&a2, &[_]c_int{ 3, 4, 2 }, 3, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&ab, &[_]c_int{ 5, 5 }, 2, .float32, s));
        const in1 = m.mlx_vector_array_new_value(a1);
        defer _ = m.mlx_vector_array_free(in1);
        const in2 = m.mlx_vector_array_new_value(a2);
        defer _ = m.mlx_vector_array_free(in2);
        const inb = m.mlx_vector_array_new_value(ab);
        defer _ = m.mlx_vector_array_free(inb);
        var o1 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(o1);
        var o2 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(o2);
        var ob = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(ob);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&o1, comp, in1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&o2, comp, in2));
        try std.testing.expectEqual(@as(usize, 1), ctx_rs.calls);
        try std.testing.expect(m.mlx_closure_apply(&ob, comp, inb) != 0);
    }
}

test "gpu: #1506 compile uncaptured unevaluated refusal and transitive eval detach" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const Uncap = struct {
        cap: m.mlx_array,
        s: m.mlx_stream,
        fn run(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const self: *@This() = @ptrCast(@alignCast(payload.?));
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            var y = m.mlx_array_new();
            defer _ = m.mlx_array_free(y);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            if (m.mlx_add(&y, x, self.cap, self.s) != 0) return -1;
            out.* = m.mlx_vector_array_new_value(y);
            return 0;
        }
    };
    var base = m.mlx_array_new();
    defer _ = m.mlx_array_free(base);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&base, &[_]c_int{4}, 1, .float32, s));
    var one = m.mlx_array_new();
    defer _ = m.mlx_array_free(one);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&one, &[_]c_int{4}, 1, .float32, s));
    var uneval = m.mlx_array_new();
    defer _ = m.mlx_array_free(uneval);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&uneval, base, one, s));
    var uctx = Uncap{ .cap = uneval, .s = s };
    const eager = m.mlx_closure_new_func_payload(Uncap.run, &uctx, null);
    defer _ = m.mlx_closure_free(eager);
    var comp: m.mlx_closure = .{};
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, false));
    defer _ = m.mlx_closure_free(comp);
    const ins = m.mlx_vector_array_new_value(base);
    defer _ = m.mlx_vector_array_free(ins);
    var outs = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(outs);
    try std.testing.expect(m.mlx_closure_apply(&outs, comp, ins) != 0);

    // Transitive eval detachment: evaluating `leaf = uneval + one` detaches `uneval`, so
    // capturing `uneval` in compile now succeeds (matching Stock `eval()` graph detach).
    var leaf = m.mlx_array_new();
    defer _ = m.mlx_array_free(leaf);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&leaf, uneval, one, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(leaf));
    var outs2 = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(outs2);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&outs2, comp, ins));
}

test "gpu: #1506 shapeless compile mean, var, flatten+cumsum, same-shape reshape, double_const" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const cpu_s = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu_s);

    const ExtraCtx = struct {
        calls: usize = 0,
        s: m.mlx_stream,
        fn meanFn(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const self: *@This() = @ptrCast(@alignCast(payload.?));
            self.calls += 1;
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            var y = m.mlx_array_new();
            defer _ = m.mlx_array_free(y);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            if (m.mlx_mean_axis(&y, x, -1, false, self.s) != 0) return -1;
            out.* = m.mlx_vector_array_new_value(y);
            return 0;
        }
        fn varFn(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const self: *@This() = @ptrCast(@alignCast(payload.?));
            self.calls += 1;
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            var y = m.mlx_array_new();
            defer _ = m.mlx_array_free(y);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            if (m.mlx_var_axis(&y, x, -1, false, 1, self.s) != 0) return -1;
            out.* = m.mlx_vector_array_new_value(y);
            return 0;
        }
        fn flatCumsumFn(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const self: *@This() = @ptrCast(@alignCast(payload.?));
            self.calls += 1;
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            var y = m.mlx_array_new();
            defer _ = m.mlx_array_free(y);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            if (m.mlx_cumsum(&y, x, false, true, .{ .value = .float32, .has_value = false }, self.s) != 0) return -1;
            out.* = m.mlx_vector_array_new_value(y);
            return 0;
        }
        fn sameReshapeFn(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const self: *@This() = @ptrCast(@alignCast(payload.?));
            self.calls += 1;
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            var y = m.mlx_array_new();
            defer _ = m.mlx_array_free(y);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            if (m.mlx_reshape(&y, x, &[_]c_int{ 2, 3 }, 2, self.s) != 0) return -1;
            out.* = m.mlx_vector_array_new_value(y);
            return 0;
        }
        fn doubleConstFn(out: *m.mlx_vector_array, inp: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const self: *@This() = @ptrCast(@alignCast(payload.?));
            self.calls += 1;
            var x = m.mlx_array_new();
            defer _ = m.mlx_array_free(x);
            var sq = m.mlx_array_new();
            defer _ = m.mlx_array_free(sq);
            var res = m.mlx_array_new();
            defer _ = m.mlx_array_free(res);
            const c = m.mlx_array_new_double(1.0 + 2.220446049250313e-16);
            defer _ = m.mlx_array_free(c);
            if (m.mlx_vector_array_get(&x, inp, 0) != 0) return -1;
            if (m.mlx_multiply(&sq, x, x, self.s) != 0) return -1;
            if (m.mlx_multiply(&res, sq, c, self.s) != 0) return -1;
            out.* = m.mlx_vector_array_new_value(res);
            return 0;
        }
    };

    // 1. Shapeless mean: traced on ones(2,4), replayed on ones(2,8) -> 1.0 (not 2.0).
    {
        var ctx_m = ExtraCtx{ .s = s };
        const eager = m.mlx_closure_new_func_payload(ExtraCtx.meanFn, &ctx_m, null);
        defer _ = m.mlx_closure_free(eager);
        var comp: m.mlx_closure = .{};
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, true));
        defer _ = m.mlx_closure_free(comp);
        var a1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(a1);
        var a2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(a2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&a1, &[_]c_int{ 2, 4 }, 2, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&a2, &[_]c_int{ 2, 8 }, 2, .float32, s));
        const in1 = m.mlx_vector_array_new_value(a1);
        defer _ = m.mlx_vector_array_free(in1);
        const in2 = m.mlx_vector_array_new_value(a2);
        defer _ = m.mlx_vector_array_free(in2);
        var o1 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(o1);
        var o2 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(o2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&o1, comp, in1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&o2, comp, in2));
        try std.testing.expectEqual(@as(usize, 1), ctx_m.calls);
        var r2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(r2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&r2, o2, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(r2));
        try std.testing.expectEqual(@as(f32, 1.0), m.mlx_array_data_float32(r2).?[0]);
        try std.testing.expectEqual(@as(f32, 1.0), m.mlx_array_data_float32(r2).?[1]);
    }

    // 2. Shapeless var(ddof=1): traced on arange(8).reshape(2,4), replayed on arange(16).reshape(2,8).
    {
        var ctx_v = ExtraCtx{ .s = s };
        const eager = m.mlx_closure_new_func_payload(ExtraCtx.varFn, &ctx_v, null);
        defer _ = m.mlx_closure_free(eager);
        var comp: m.mlx_closure = .{};
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, true));
        defer _ = m.mlx_closure_free(comp);
        var r1_raw = m.mlx_array_new();
        defer _ = m.mlx_array_free(r1_raw);
        var r2_raw = m.mlx_array_new();
        defer _ = m.mlx_array_free(r2_raw);
        var a1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(a1);
        var a2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(a2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&r1_raw, 0.0, 8.0, 1.0, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&r2_raw, 0.0, 16.0, 1.0, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&a1, r1_raw, &[_]c_int{ 2, 4 }, 2, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&a2, r2_raw, &[_]c_int{ 2, 8 }, 2, s));
        const in1 = m.mlx_vector_array_new_value(a1);
        defer _ = m.mlx_vector_array_free(in1);
        const in2 = m.mlx_vector_array_new_value(a2);
        defer _ = m.mlx_vector_array_free(in2);
        var o1 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(o1);
        var o2 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(o2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&o1, comp, in1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&o2, comp, in2));
        try std.testing.expectEqual(@as(usize, 1), ctx_v.calls);
        var res2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(res2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&res2, o2, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(res2));
        // var(0..7, ddof=1) = 42 / 7 = 6.0.
        try std.testing.expectEqual(@as(f32, 6.0), m.mlx_array_data_float32(res2).?[0]);
    }

    // 3. Shapeless axis-less cumsum (uses flatten): traced on (2,3), replayed on (4,4) -> shape (16,).
    {
        var ctx_fc = ExtraCtx{ .s = s };
        const eager = m.mlx_closure_new_func_payload(ExtraCtx.flatCumsumFn, &ctx_fc, null);
        defer _ = m.mlx_closure_free(eager);
        var comp: m.mlx_closure = .{};
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, true));
        defer _ = m.mlx_closure_free(comp);
        var a1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(a1);
        var a2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(a2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&a1, &[_]c_int{ 2, 3 }, 2, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&a2, &[_]c_int{ 4, 4 }, 2, .float32, s));
        const in1 = m.mlx_vector_array_new_value(a1);
        defer _ = m.mlx_vector_array_free(in1);
        const in2 = m.mlx_vector_array_new_value(a2);
        defer _ = m.mlx_vector_array_free(in2);
        var o1 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(o1);
        var o2 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(o2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&o1, comp, in1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&o2, comp, in2));
        try std.testing.expectEqual(@as(usize, 1), ctx_fc.calls);
        var r2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(r2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&r2, o2, 0));
        try std.testing.expectEqual(@as(usize, 1), m.mlx_array_ndim(r2));
        try std.testing.expectEqual(@as(c_int, 16), m.mlx_array_dim(r2, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(r2));
        try std.testing.expectEqual(@as(f32, 16.0), m.mlx_array_data_float32(r2).?[15]);
    }

    // 4. Shapeless same-shape reshape(2,3): traced on (2,3), replayed on (3,2) -> (3,2).
    {
        var ctx_sr = ExtraCtx{ .s = s };
        const eager = m.mlx_closure_new_func_payload(ExtraCtx.sameReshapeFn, &ctx_sr, null);
        defer _ = m.mlx_closure_free(eager);
        var comp: m.mlx_closure = .{};
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, true));
        defer _ = m.mlx_closure_free(comp);
        var a1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(a1);
        var a2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(a2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&a1, &[_]c_int{ 2, 3 }, 2, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&a2, &[_]c_int{ 3, 2 }, 2, .float32, s));
        const in1 = m.mlx_vector_array_new_value(a1);
        defer _ = m.mlx_vector_array_free(in1);
        const in2 = m.mlx_vector_array_new_value(a2);
        defer _ = m.mlx_vector_array_free(in2);
        var o1 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(o1);
        var o2 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(o2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&o1, comp, in1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&o2, comp, in2));
        try std.testing.expectEqual(@as(usize, 1), ctx_sr.calls);
        var r2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(r2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&r2, o2, 0));
        try std.testing.expectEqual(@as(c_int, 3), m.mlx_array_dim(r2, 0));
        try std.testing.expectEqual(@as(c_int, 2), m.mlx_array_dim(r2, 1));
    }

    // 5. Compiled float64 double constant preserves full 53-bit significand (1 + 2^-52).
    {
        var ctx_dc = ExtraCtx{ .s = cpu_s };
        const eager = m.mlx_closure_new_func_payload(ExtraCtx.doubleConstFn, &ctx_dc, null);
        defer _ = m.mlx_closure_free(eager);
        var comp: m.mlx_closure = .{};
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, false));
        defer _ = m.mlx_closure_free(comp);
        const xv = [_]f64{1.0};
        const x = test_operands.mlxValuesF64(&xv, &.{1});
        defer _ = m.mlx_array_free(x);
        const ins = m.mlx_vector_array_new_value(x);
        defer _ = m.mlx_vector_array_free(ins);
        var outs = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(outs);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&outs, comp, ins));
        var r = m.mlx_array_new();
        defer _ = m.mlx_array_free(r);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&r, outs, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(r));
        const want: f64 = 1.0 + 2.220446049250313e-16;
        try std.testing.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(m.mlx_array_data_float64(r).?[0])));
    }
}

test "gpu: #1295 float64 Bucket B ops (scatter, slice updates, conv_transpose, segmented_mm, random, fast, dequantize)" {
    const m = qs.mlx;
    const cpu = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu);
    const gpu = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(gpu);

    const makeF64 = struct {
        fn build(vals: []const f64, shape: []const c_int, s_cpu: m.mlx_stream) !m.mlx_array {
            var elems: [64]m.mlx_array = undefined;
            for (vals, 0..) |v, i| elems[i] = m.mlx_array_new_double(v);
            defer for (0..vals.len) |i| {
                _ = m.mlx_array_free(elems[i]);
            };
            const vec = m.mlx_vector_array_new_data(&elems, vals.len);
            defer _ = m.mlx_vector_array_free(vec);
            var flat = m.mlx_array_new();
            defer _ = m.mlx_array_free(flat);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_stack_axis(&flat, vec, 0, s_cpu));
            var shaped = m.mlx_array_new();
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&shaped, flat, shape.ptr, shape.len, s_cpu));
            return shaped;
        }
    }.build;

    const makeI32 = struct {
        fn build(vals: []const f64, shape: []const c_int, s_cpu: m.mlx_stream) !m.mlx_array {
            var elems: [32]m.mlx_array = undefined;
            for (vals, 0..) |v, i| elems[i] = m.mlx_array_new_double(v);
            defer for (0..vals.len) |i| {
                _ = m.mlx_array_free(elems[i]);
            };
            const vec = m.mlx_vector_array_new_data(&elems, vals.len);
            defer _ = m.mlx_vector_array_free(vec);
            var flat = m.mlx_array_new();
            defer _ = m.mlx_array_free(flat);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_stack_axis(&flat, vec, 0, s_cpu));
            var shaped = m.mlx_array_new();
            defer _ = m.mlx_array_free(shaped);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&shaped, flat, shape.ptr, shape.len, s_cpu));
            var out_i32 = m.mlx_array_new();
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&out_i32, shaped, .int32, s_cpu));
            return out_i32;
        }
    }.build;

    // 1. Slice update & scatter max/min NaN/-0 semantics + GPU refusal.
    {
        const neg0: f64 = @bitCast(@as(u64, 0x8000_0000_0000_0000));
        const a = try makeF64(&.{ 0.0, neg0, 1.0, std.math.nan(f64) }, &.{4}, cpu);
        defer _ = m.mlx_array_free(a);
        const u = try makeF64(&.{ neg0, 0.0, std.math.nan(f64), 1.5 }, &.{4}, cpu);
        defer _ = m.mlx_array_free(u);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        // Partial slice update [0:3]: Stock SliceUpdate (suffix < 32) uses scalar detail::Maximum
        // which preserves NaN in dst and returns rhs (-0.0 / +0.0) on signed-zero ties.
        const u_part = try makeF64(&.{ neg0, 0.0, std.math.nan(f64) }, &.{3}, cpu);
        defer _ = m.mlx_array_free(u_part);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_max(&out, a, u_part, &[_]c_int{0}, 1, &[_]c_int{3}, 1, &[_]c_int{1}, 1, cpu));
        var got: []const f64 = m.mlx_array_data_float64(out).?[0..4];
        try std.testing.expectEqual(@as(u64, 0x8000_0000_0000_0000), @as(u64, @bitCast(got[0])));
        try std.testing.expectEqual(@as(u64, 0x0000_0000_0000_0000), @as(u64, @bitCast(got[1])));
        try std.testing.expect(std.math.isNan(got[2]));
        try std.testing.expect(std.math.isNan(got[3]));

        // Full slice update [0:4]: delegates to mlx_maximum (4-wide SIMD -> @max(+0.0,-0.0)=+0.0, NaN preserved).
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_max(&out, a, u, &[_]c_int{0}, 1, &[_]c_int{4}, 1, &[_]c_int{1}, 1, cpu));
        got = m.mlx_array_data_float64(out).?[0..4];
        try std.testing.expectEqual(@as(u64, 0x0000_0000_0000_0000), @as(u64, @bitCast(got[0])));
        try std.testing.expectEqual(@as(u64, 0x0000_0000_0000_0000), @as(u64, @bitCast(got[1])));
        try std.testing.expect(std.math.isNan(got[2]));
        try std.testing.expect(std.math.isNan(got[3]));

        // Non-full slice update (goes through runSliceUpdateHostF64 loop, not full-slice fast path).
        const u_sub = try makeF64(&.{ 1.5, std.math.nan(f64) }, &.{2}, cpu);
        defer _ = m.mlx_array_free(u_sub);
        const a_sub = try makeF64(&.{ std.math.nan(f64), 2.0, -3.0 }, &.{3}, cpu);
        defer _ = m.mlx_array_free(a_sub);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_max(&out, a_sub, u_sub, &[_]c_int{0}, 1, &[_]c_int{2}, 1, &[_]c_int{1}, 1, cpu));
        got = m.mlx_array_data_float64(out).?[0..3];
        try std.testing.expect(std.math.isNan(got[0])); // dst=NaN preserved in SliceUpdate::Max
        try std.testing.expect(std.math.isNan(got[1])); // upd=NaN wins
        try std.testing.expectEqual(@as(f64, -3.0), got[2]);

        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_min(&out, a_sub, u_sub, &[_]c_int{0}, 1, &[_]c_int{2}, 1, &[_]c_int{1}, 1, cpu));
        got = m.mlx_array_data_float64(out).?[0..3];
        try std.testing.expect(std.math.isNan(got[0])); // dst=NaN preserved in SliceUpdate::Min
        try std.testing.expect(std.math.isNan(got[1]));

        // Scatter::Max/Min uses strict ternary (*y > x ? *y : x) so upd=1.5 overwrites dst=NaN.
        const sc_idx = try makeI32(&.{0}, &.{1}, cpu);
        defer _ = m.mlx_array_free(sc_idx);
        const sc_ivec = m.mlx_vector_array_new_data(&[_]m.mlx_array{sc_idx}, 1);
        defer _ = m.mlx_vector_array_free(sc_ivec);
        const sc_upd = try makeF64(&.{1.5}, &.{ 1, 1 }, cpu);
        defer _ = m.mlx_array_free(sc_upd);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_scatter_max(&out, a_sub, sc_ivec, sc_upd, &[_]c_int{0}, 1, cpu));
        try std.testing.expectEqual(@as(f64, 1.5), m.mlx_array_data_float64(out).?[0]);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_scatter_min(&out, a_sub, sc_ivec, sc_upd, &[_]c_int{0}, 1, cpu));
        try std.testing.expectEqual(@as(f64, 1.5), m.mlx_array_data_float64(out).?[0]);

        try std.testing.expect(m.mlx_slice_update_max(&out, a, u, &[_]c_int{0}, 1, &[_]c_int{4}, 1, &[_]c_int{1}, 1, gpu) != 0);

        const st = try makeI32(&.{1}, &.{1}, cpu);
        defer _ = m.mlx_array_free(st);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_dynamic(&out, a, st, &[_]c_int{0}, 1, &[_]c_int{2}, 1, cpu));
        try std.testing.expectEqual(@as(f64, 1.0), m.mlx_array_data_float64(out).?[1]);
        try std.testing.expect(m.mlx_slice_dynamic(&out, a, st, &[_]c_int{0}, 1, &[_]c_int{2}, 1, gpu) != 0);
    }

    // 2. segmented_mm (non-transposed & transposed with s0 > 0) & conv_transpose1d + GPU refusals.
    {
        const a = try makeF64(&.{ 1, 2, 3, 4, 5, 6, 7, 8 }, &.{ 2, 4 }, cpu);
        defer _ = m.mlx_array_free(a);
        const b = try makeF64(&.{ 1, 0, 0, 1, 1, 1, 2, 0 }, &.{ 4, 2 }, cpu);
        defer _ = m.mlx_array_free(b);
        const segs = try makeI32(&.{ 0, 2, 2, 4, 2, 2 }, &.{ 3, 2 }, cpu);
        defer _ = m.mlx_array_free(segs);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_segmented_mm(&out, a, b, segs, cpu));
        const got = m.mlx_array_data_float64(out).?[0..12];
        // seg 0 [0,2): [[1,2],[5,6]] @ [[1,0],[0,1]] = [[1,2],[5,6]]
        // seg 1 [2,4): [[3,4],[7,8]] @ [[1,1],[2,0]] = [[11,3],[23,7]]
        // seg 2 [2,2): zeros
        try std.testing.expectEqualSlices(f64, &.{ 1, 2, 5, 6, 11, 3, 23, 7, 0, 0, 0, 0 }, got);
        try std.testing.expect(m.mlx_segmented_mm(&out, a, b, segs, gpu) != 0);

        // Transposed operands with s0 > 0 (exercises exact slice bounds).
        var at = m.mlx_array_new();
        defer _ = m.mlx_array_free(at);
        var bt = m.mlx_array_new();
        defer _ = m.mlx_array_free(bt);
        const a_t_src = try makeF64(&.{ 1, 5, 2, 6, 3, 7, 4, 8 }, &.{ 4, 2 }, cpu);
        defer _ = m.mlx_array_free(a_t_src);
        const b_t_src = try makeF64(&.{ 1, 0, 1, 2, 0, 1, 1, 0 }, &.{ 2, 4 }, cpu);
        defer _ = m.mlx_array_free(b_t_src);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&at, a_t_src, cpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&bt, b_t_src, cpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_segmented_mm(&out, at, bt, segs, cpu));
        try std.testing.expectEqualSlices(f64, &.{ 1, 2, 5, 6, 11, 3, 23, 7, 0, 0, 0, 0 }, m.mlx_array_data_float64(out).?[0..12]);
    }

    // 3. Random normal (including f32 with f64 loc/scale) / laplace / gumbel / bernoulli / categorical
    //    + fast rms_norm / layer_norm / rope (incl. 1-D [1] dynamic offset) / dequantize (nvfp4 f64 global_scale).
    {
        var key = m.mlx_array_new();
        defer _ = m.mlx_array_free(key);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_key(&key, 42));
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        var out2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal(&out, &[_]c_int{10}, 1, .float64, 0.0, 1.0, key, cpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal(&out2, &[_]c_int{10}, 1, .float64, 0.0, 1.0, key, cpu));
        try std.testing.expectEqual(m.mlx_dtype.float64, m.mlx_array_dtype(out));
        try std.testing.expectEqualSlices(f64, m.mlx_array_data_float64(out).?[0..10], m.mlx_array_data_float64(out2).?[0..10]);
        try std.testing.expect(m.mlx_random_normal(&out, &[_]c_int{4}, 1, .float64, 0.0, 1.0, key, gpu) != 0);

        // Mixed-dtype normal_broadcast: dtype=f32 with f64 loc/scale succeeds on CPU, refused on GPU.
        const loc64 = m.mlx_array_new_double(2.0);
        defer _ = m.mlx_array_free(loc64);
        const sc64 = m.mlx_array_new_double(0.5);
        defer _ = m.mlx_array_free(sc64);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_normal_broadcast(&out, &[_]c_int{4}, 1, .float32, loc64, sc64, key, cpu));
        try std.testing.expectEqual(m.mlx_dtype.float32, m.mlx_array_dtype(out));
        try std.testing.expect(m.mlx_random_normal_broadcast(&out, &[_]c_int{4}, 1, .float32, loc64, sc64, key, gpu) != 0);

        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_laplace(&out, &[_]c_int{4}, 1, .float64, 0.0, 1.0, key, cpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_random_gumbel(&out, &[_]c_int{4}, 1, .float64, key, cpu));

        const x = try makeF64(&.{ 1, 2, 3, 4, 5, 6, 7, 8 }, &.{ 2, 4 }, cpu);
        defer _ = m.mlx_array_free(x);
        const w = try makeF64(&.{ 1, 1, 1, 1 }, &.{4}, cpu);
        defer _ = m.mlx_array_free(w);
        const b = try makeF64(&.{ 0, 0, 0, 0 }, &.{4}, cpu);
        defer _ = m.mlx_array_free(b);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&out, x, w, 1e-5, cpu));
        try std.testing.expectEqual(m.mlx_dtype.float64, m.mlx_array_dtype(out));
        try std.testing.expect(m.mlx_fast_rms_norm(&out, x, w, 1e-5, gpu) != 0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_layer_norm(&out, x, w, b, 1e-5, cpu));
        try std.testing.expectEqual(m.mlx_dtype.float64, m.mlx_array_dtype(out));
        try std.testing.expect(m.mlx_fast_layer_norm(&out, x, w, b, 1e-5, gpu) != 0);

        const rq = try makeF64(&.{ 1, 2, 3, 4, 5, 6, 7, 8 }, &.{ 1, 1, 2, 4 }, cpu);
        defer _ = m.mlx_array_free(rq);
        const none = m.mlx_array_new();
        defer _ = m.mlx_array_free(none);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rope(&out, rq, 4, false, m.mlx_optional_float.some(10000.0), 1.0, 0, none, cpu));
        try std.testing.expectEqual(m.mlx_dtype.float64, m.mlx_array_dtype(out));
        try std.testing.expectEqual(@as(f64, 1.0), m.mlx_array_data_float64(out).?[0]);
        try std.testing.expect(m.mlx_fast_rope(&out, rq, 4, false, m.mlx_optional_float.some(10000.0), 1.0, 0, none, gpu) != 0);

        // 1-D [1] dynamic offset must not panic in HostView.bytesAt; base+freqs mutual exclusion enforced.
        const off1 = try makeI32(&.{0}, &.{1}, cpu);
        defer _ = m.mlx_array_free(off1);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rope_dynamic(&out, rq, 4, false, m.mlx_optional_float.some(10000.0), 1.0, off1, none, cpu));
        try std.testing.expectEqual(@as(f64, 1.0), m.mlx_array_data_float64(out).?[0]);
        const no_base: m.mlx_optional_float = .{ .value = 0.0, .has_value = false };
        try std.testing.expect(m.mlx_fast_rope(&out, rq, 4, false, no_base, 1.0, 0, none, cpu) != 0);

        // nvfp4 dequantize: global_scale must be float32 (Stock ops.cpp:5043); float64 global_scale refused,
        // float32 global_scale succeeds and promotes to float64 (exact 1.0 * 1.0 * (3.5 / 2688.0)).
        const nw_i = try makeI32(&.{ 0x2222_2222, 0x2222_2222 }, &.{ 1, 2 }, cpu); // 16 nibbles of 2 -> LUT[2] = 1.0
        defer _ = m.mlx_array_free(nw_i);
        var nw = m.mlx_array_new();
        defer _ = m.mlx_array_free(nw);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&nw, nw_i, .uint32, cpu));
        const ns_i = try makeI32(&.{0x38}, &.{ 1, 1 }, cpu); // E4M3FN 1.0
        defer _ = m.mlx_array_free(ns_i);
        var ns = m.mlx_array_new();
        defer _ = m.mlx_array_free(ns);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&ns, ns_i, .uint8, cpu));
        const ngs_bad = m.mlx_array_new_double(3.5);
        defer _ = m.mlx_array_free(ngs_bad);
        try std.testing.expect(m.mlx_dequantize(
            &out,
            nw,
            ns,
            none,
            .{ .value = 16, .has_value = true },
            .{ .value = 4, .has_value = true },
            "nvfp4",
            ngs_bad,
            .{ .value = .float64, .has_value = true },
            cpu,
        ) != 0);
        var ngs = m.mlx_array_new();
        defer _ = m.mlx_array_free(ngs);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&ngs, ngs_bad, .float32, cpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_dequantize(
            &out,
            nw,
            ns,
            none,
            .{ .value = 16, .has_value = true },
            .{ .value = 4, .has_value = true },
            "nvfp4",
            ngs,
            .{ .value = .float64, .has_value = true },
            cpu,
        ));
        try std.testing.expectEqual(@as(f64, 3.5 / (448.0 * 6.0)), m.mlx_array_data_float64(out).?[0]);

        // Review items 1..6 checks:
        // (1) slice_update_max with suffix == 35 >= 32: SIMD lanes 0..31 give +0.0, scalar tail 32..34 gives -0.0.
        var z35 = m.mlx_array_new();
        defer _ = m.mlx_array_free(z35);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&z35, &[_]c_int{ 2, 35 }, 2, .float64, cpu));
        const u_neg0 = m.mlx_array_new_double(@as(f64, @bitCast(@as(u64, 0x8000_0000_0000_0000))));
        defer _ = m.mlx_array_free(u_neg0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_max(&out, z35, u_neg0, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, 35 }, 2, &[_]c_int{ 1, 1 }, 2, cpu));
        const s35 = m.mlx_array_data_float64(out).?[0..35];
        try std.testing.expectEqual(@as(u64, 0x0000_0000_0000_0000), @as(u64, @bitCast(s35[0])));
        try std.testing.expectEqual(@as(u64, 0x0000_0000_0000_0000), @as(u64, @bitCast(s35[31])));
        try std.testing.expectEqual(@as(u64, 0x8000_0000_0000_0000), @as(u64, @bitCast(s35[32])));
        try std.testing.expectEqual(@as(u64, 0x8000_0000_0000_0000), @as(u64, @bitCast(s35[34])));

        // (5) block_masked_mm with f32 a,b and f64 mask succeeds on CPU (returns f32) and refuses GPU.
        var a32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(a32);
        var b32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(b32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&a32, &[_]c_int{ 32, 32 }, 2, .float32, cpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&b32, &[_]c_int{ 32, 32 }, 2, .float32, cpu));
        const m64 = try makeF64(&.{0.5}, &.{ 1, 1 }, cpu);
        defer _ = m.mlx_array_free(m64);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_block_masked_mm(&out, a32, b32, 32, m64, none, none, cpu));
        try std.testing.expectEqual(m.mlx_dtype.float32, m.mlx_array_dtype(out));
        try std.testing.expectEqual(@as(f32, 16.0), m.mlx_array_data_float32(out).?[0]);
        try std.testing.expect(m.mlx_block_masked_mm(&out, a32, b32, 32, m64, none, none, gpu) != 0);

        // (6) slice_dynamic / slice_update_dynamic int8(-1) -> u8(255) & segmented_mm [-1, 3] zero-fill.
        var ar300 = m.mlx_array_new();
        defer _ = m.mlx_array_free(ar300);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&ar300, 0.0, 300.0, 1.0, .float64, cpu));
        const neg1_i32 = try makeI32(&.{-1}, &.{1}, cpu);
        defer _ = m.mlx_array_free(neg1_i32);
        var neg1_i8 = m.mlx_array_new();
        defer _ = m.mlx_array_free(neg1_i8);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&neg1_i8, neg1_i32, .int8, cpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_dynamic(&out, ar300, neg1_i8, &[_]c_int{0}, 1, &[_]c_int{1}, 1, cpu));
        try std.testing.expectEqual(@as(f64, 255.0), m.mlx_array_data_float64(out).?[0]);
        const upd999 = try makeF64(&.{999.0}, &.{1}, cpu);
        defer _ = m.mlx_array_free(upd999);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_dynamic(&out, ar300, upd999, neg1_i8, &[_]c_int{0}, 1, cpu));
        try std.testing.expectEqual(@as(f64, 999.0), m.mlx_array_data_float64(out).?[255]);
        try std.testing.expectEqual(@as(f64, 299.0), m.mlx_array_data_float64(out).?[299]);

        var am_o = m.mlx_array_new();
        defer _ = m.mlx_array_free(am_o);
        var bm_o = m.mlx_array_new();
        defer _ = m.mlx_array_free(bm_o);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&am_o, &[_]c_int{ 2, 4 }, 2, .float64, cpu));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&bm_o, &[_]c_int{ 4, 2 }, 2, .float64, cpu));
        const neg_segs = try makeI32(&.{ -1, 3, 0, 2 }, &.{ 2, 2 }, cpu);
        defer _ = m.mlx_array_free(neg_segs);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_segmented_mm(&out, am_o, bm_o, neg_segs, cpu));
        try std.testing.expectEqualSlices(f64, &.{ 0, 0, 0, 0, 2, 2, 2, 2 }, m.mlx_array_data_float64(out).?[0..8]);
    }

    // 4. The 3 Stock-refused CPU float64 ops must fail with Stock's exact error text;
    //    maskless block_masked_mm delegates to matmul on CPU float64.
    {
        const ErrCap = struct {
            var buf: [256]u8 = undefined;
            var len: usize = 0;
            fn reset() void {
                len = 0;
            }
            fn slice() []const u8 {
                return buf[0..len];
            }
            fn handler(msg: ?[*:0]const u8, _: ?*anyopaque) callconv(.c) void {
                const s = std.mem.span(msg orelse return);
                const n = @min(s.len, buf.len);
                @memcpy(buf[0..n], s[0..n]);
                len = n;
            }
        };
        m.mlx_set_error_handler(ErrCap.handler, null, null);
        defer m.mlx_set_error_handler(null, null, null);

        const a2 = try makeF64(&.{ 1, 2, 3, 4 }, &.{ 2, 2 }, cpu);
        defer _ = m.mlx_array_free(a2);
        const b2 = try makeF64(&.{ 5, 6, 7, 8 }, &.{ 2, 2 }, cpu);
        defer _ = m.mlx_array_free(b2);
        const none = m.mlx_array_new();
        defer _ = m.mlx_array_free(none);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);

        // Maskless block_masked_mm delegates to matmul on CPU float64.
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_block_masked_mm(&out, a2, b2, 32, none, none, none, cpu));
        try std.testing.expectEqualSlices(f64, &.{ 19, 22, 43, 50 }, m.mlx_array_data_float64(out).?[0..4]);

        // Masked block_masked_mm on CPU float64 fails with Stock's exact text.
        const om_i = try makeI32(&.{1}, &.{ 1, 1 }, cpu);
        defer _ = m.mlx_array_free(om_i);
        var om = m.mlx_array_new();
        defer _ = m.mlx_array_free(om);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&om, om_i, .bool_, cpu));
        ErrCap.reset();
        try std.testing.expect(m.mlx_block_masked_mm(&out, a2, b2, 32, om, none, none, cpu) != 0);
        try std.testing.expect(std.mem.indexOf(u8, ErrCap.slice(), "[BlockMaskedMM::eval] Currently only supports float32.") != null);

        // gather_mm with index on CPU float64 fails with Stock's exact text.
        const a3 = try makeF64(&.{ 1, 2, 3, 4 }, &.{ 1, 2, 2 }, cpu);
        defer _ = m.mlx_array_free(a3);
        const gidx = try makeI32(&.{0}, &.{1}, cpu);
        defer _ = m.mlx_array_free(gidx);
        ErrCap.reset();
        try std.testing.expect(m.mlx_gather_mm(&out, a3, a3, gidx, none, false, cpu) != 0);
        try std.testing.expect(std.mem.indexOf(u8, ErrCap.slice(), "[GatherMM::eval] Currently only supports float32.") != null);

        // save_safetensors with float64 fails with Stock's exact text.
        const pmap = m.mlx_map_string_to_array_new();
        defer _ = m.mlx_map_string_to_array_free(pmap);
        const mmap = m.mlx_map_string_to_string_new();
        defer _ = m.mlx_map_string_to_string_free(mmap);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(pmap, "w", a2));
        ErrCap.reset();
        try std.testing.expect(m.mlx_save_safetensors("/tmp/qs_f64_refuse_unused.safetensors", pmap, mmap) != 0);
        try std.testing.expect(std.mem.indexOf(u8, ErrCap.slice(), "[save_safetensors] received invalid dtype.") != null);

        // 5. Stock slice_update check order on GPU float64 (ops.cpp:887-1020):
        //    - whole-array same-dtype same-shape (2-D, 0-D, empty) returns upd directly -> succeeds on GPU.
        //    - whole-array with f32 update or broadcast update -> refused by astype / broadcast_to on GPU.
        //    - partial slice, negative step, non-full empty slice -> refused by SliceUpdate on GPU.
        //    - slice_update_{add,max,min,prod} whole-array -> refused by binary op on GPU.
        //    - slice_update_dynamic whole-array & empty -> refused by DynamicSliceUpdate on GPU.
        const upd2 = try makeF64(&.{ 9, 10, 11, 12 }, &.{ 2, 2 }, cpu);
        defer _ = m.mlx_array_free(upd2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&out, a2, upd2, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 2, 2 }, 2, &[_]c_int{ 1, 1 }, 2, gpu));
        try std.testing.expectEqualSlices(f64, &.{ 9, 10, 11, 12 }, m.mlx_array_data_float64(out).?[0..4]);

        const s0 = m.mlx_array_new_double(1.5);
        defer _ = m.mlx_array_free(s0);
        const upd0 = m.mlx_array_new_double(7.25);
        defer _ = m.mlx_array_free(upd0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&out, s0, upd0, null, 0, null, 0, null, 0, gpu));
        try std.testing.expectEqual(@as(f64, 7.25), m.mlx_array_data_float64(out).?[0]);

        var u_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(u_f32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&u_f32, &[_]c_int{ 2, 2 }, 2, .float32, cpu));
        ErrCap.reset();
        try std.testing.expect(m.mlx_slice_update(&out, a2, u_f32, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 2, 2 }, 2, &[_]c_int{ 1, 1 }, 2, gpu) != 0);
        try std.testing.expect(std.mem.indexOf(u8, ErrCap.slice(), "float64") != null);

        const u_row = try makeF64(&.{ 9, 10 }, &.{ 1, 2 }, cpu);
        defer _ = m.mlx_array_free(u_row);
        ErrCap.reset();
        try std.testing.expect(m.mlx_slice_update(&out, a2, u_row, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 2, 2 }, 2, &[_]c_int{ 1, 1 }, 2, gpu) != 0);
        try std.testing.expect(std.mem.indexOf(u8, ErrCap.slice(), "float64") != null);

        // Partial slice, negative step, and empty non-full slice refuse on GPU.
        try std.testing.expect(m.mlx_slice_update(&out, a2, u_row, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, 2 }, 2, &[_]c_int{ 1, 1 }, 2, gpu) != 0);
        try std.testing.expect(m.mlx_slice_update(&out, a2, upd2, &[_]c_int{ 1, 1 }, 2, &[_]c_int{ -3, -3 }, 2, &[_]c_int{ -1, -1 }, 2, gpu) != 0);
        var emp02 = m.mlx_array_new();
        defer _ = m.mlx_array_free(emp02);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&emp02, &[_]c_int{ 0, 2 }, 2, .float64, cpu));
        try std.testing.expect(m.mlx_slice_update(&out, a2, emp02, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 0, 2 }, 2, &[_]c_int{ 1, 1 }, 2, gpu) != 0);
        // Empty whole-array same-dtype same-shape succeeds on GPU.
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&out, emp02, emp02, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 0, 2 }, 2, &[_]c_int{ 1, 1 }, 2, gpu));

        // Reduction slice_update_{add,max,min,prod} whole-array refuse on GPU.
        try std.testing.expect(m.mlx_slice_update_add(&out, a2, upd2, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 2, 2 }, 2, &[_]c_int{ 1, 1 }, 2, gpu) != 0);
        try std.testing.expect(m.mlx_slice_update_max(&out, a2, upd2, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 2, 2 }, 2, &[_]c_int{ 1, 1 }, 2, gpu) != 0);
        try std.testing.expect(m.mlx_slice_update_min(&out, a2, upd2, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 2, 2 }, 2, &[_]c_int{ 1, 1 }, 2, gpu) != 0);
        try std.testing.expect(m.mlx_slice_update_prod(&out, a2, upd2, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 2, 2 }, 2, &[_]c_int{ 1, 1 }, 2, gpu) != 0);

        // slice_update_dynamic whole-array and empty refuse on GPU.
        const st0 = try makeI32(&.{0}, &.{1}, cpu);
        defer _ = m.mlx_array_free(st0);
        try std.testing.expect(m.mlx_slice_update_dynamic(&out, a2, upd2, st0, &[_]c_int{0}, 1, gpu) != 0);
        try std.testing.expect(m.mlx_slice_update_dynamic(&out, emp02, emp02, st0, &[_]c_int{0}, 1, gpu) != 0);
    }
}

test "gpu: #1501 MLX_ENABLE_INT8_QMM dispatches stock qmm_int_nax (split_k=1 and split_k>1) off by default" {
    const m = qs.mlx;
    const sr = m.stock_route;
    defer {
        m.setEnableInt8QmmOverride(null);
        m.shutdown();
    }

    const ctx = try m.getContext();
    const s = m.gpuStream();
    const has_nax = ctx.dev.info.supportsNax();
    const cores: u32 = ctx.dev.info.gpuCoreCount();
    const eff_cores: u32 = if (cores > 0) cores else 16;

    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x1501_0001 });
    defer case.deinit();

    // Pick N (multiple of 64) with M=256 (4 M-tiles) so 1.5*cores <= tiles <= 2*cores:
    // tiles = (N/64)*4. Choosing n_tiles = ceil(3*eff_cores / 8) makes:
    //   2 * tiles >= 3 * eff_cores (enters use_qmm_int_nax)
    //   tiles * 2 <= 4 * eff_cores (enters split_k == 2 when K == 1024 and split_k == 1 when K == 256).
    const m_rows: usize = 256;
    const n_tiles: u32 = @max(@as(u32, 4), (3 * eff_cores + 7) / 8);
    const n_cols: usize = @as(usize, n_tiles) * 64;

    const CaseSpec = struct {
        x_name: []const u8,
        w_name: []const u8,
        k: usize,
        gs: u32,
        bits: u32,
        want_split_k: u32,
    };
    const specs = [_]CaseSpec{
        .{ .x_name = "s1_b4_g64_x", .w_name = "s1_b4_g64_w", .k = 256, .gs = 64, .bits = 4, .want_split_k = 1 },
        .{ .x_name = "s2_b4_g64_x", .w_name = "s2_b4_g64_w", .k = 1024, .gs = 64, .bits = 4, .want_split_k = 2 },
        .{ .x_name = "s2_b8_g128_x", .w_name = "s2_b8_g128_w", .k = 1024, .gs = 128, .bits = 8, .want_split_k = 2 },
        .{ .x_name = "s1_b6_g128_x", .w_name = "s1_b6_g128_w", .k = 384, .gs = 128, .bits = 6, .want_split_k = 1 },
    };

    const empty_gs = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty_gs);

    for (specs) |sp| {
        if (has_nax) {
            const call: sr.QmmCall = .{
                .mode = .affine,
                .dtype = .bfloat16,
                .bits = sp.bits,
                .group_size = sp.gs,
                .transpose = true,
                .m = m_rows,
                .n = @intCast(n_cols),
                .k = @intCast(sp.k),
                .x_offset = 0,
                .w_offset = 0,
                .supports_nax = true,
                .enable_int8_qmm = true,
                .arch_gen = qs.capability.archGen(ctx.dev.info.observation),
                .arch_size = qs.capability.archSuffix(ctx.dev.info.observation),
                .gpu_cores = cores,
            };
            const ch = sr.chooseQmm(call);
            try std.testing.expectEqual(sr.MlxQmmChoice{ .qmm_int_nax = .{ .split_k = sp.want_split_k } }, ch);
        }

        const x = (try case.mlxInput(sp.x_name, .bfloat16, &.{ @intCast(m_rows), @intCast(sp.k) }, .{
            .layout = .packed_no_contract,
            .set = .seeded,
        })).mlx_arr.?;
        const wf = (try case.mlxInput(sp.w_name, .bfloat16, &.{ @intCast(n_cols), @intCast(sp.k) }, .{
            .layout = .packed_no_contract,
            .set = .seeded,
        })).mlx_arr.?;

        var q_out = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(q_out);
        const gs_opt: m.mlx_optional_int = .{ .value = @intCast(sp.gs), .has_value = true };
        const bits_opt: m.mlx_optional_int = .{ .value = @intCast(sp.bits), .has_value = true };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&q_out, wf, gs_opt, bits_opt, "affine", empty_gs, s));
        var qw = m.mlx_array_new();
        var qs_arr = m.mlx_array_new();
        var qb_arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(qw);
        defer _ = m.mlx_array_free(qs_arr);
        defer _ = m.mlx_array_free(qb_arr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&qw, q_out, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&qs_arr, q_out, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&qb_arr, q_out, 2));

        // Default (off): BF16 NAX path.
        m.setEnableInt8QmmOverride(null);
        var out_bf16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_bf16);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&out_bf16, x, qw, qs_arr, qb_arr, true, gs_opt, bits_opt, "affine", s));

        // Opt-in (on): stock affine_qmm_t_int_nax[_splitk] on NAX; unchanged on non-NAX.
        m.setEnableInt8QmmOverride(true);
        var out_int8 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_int8);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&out_int8, x, qw, qs_arr, qb_arr, true, gs_opt, bits_opt, "affine", s));

        var out_bf16_f32 = m.mlx_array_new();
        var out_int8_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_bf16_f32);
        defer _ = m.mlx_array_free(out_int8_f32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&out_bf16_f32, out_bf16, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&out_int8_f32, out_int8, .float32, s));

        const n_elems = m_rows * n_cols;
        const ref_vals = m.mlx_array_data_float32(out_bf16_f32).?[0..n_elems];
        const got_vals = m.mlx_array_data_float32(out_int8_f32).?[0..n_elems];
        var max_diff: f32 = 0.0;
        var max_abs: f32 = 0.0;
        var n_diff: usize = 0;
        for (ref_vals, got_vals) |rv, gv| {
            try std.testing.expect(std.math.isFinite(gv));
            const a = @abs(rv);
            if (a > max_abs) max_abs = a;
            const d = @abs(rv - gv);
            if (d > max_diff) max_diff = d;
            if (rv != gv) n_diff += 1;
        }
        if (has_nax) {
            // int8 activation quantization introduces small (~1% of output scale) rounding vs bf16,
            // proving the int8 NAX kernel ran while staying close to the bf16 result.
            try std.testing.expect(n_diff > 0);
            try std.testing.expect(max_diff <= 0.1 * max_abs + 1.0);
        } else {
            try std.testing.expectEqual(@as(usize, 0), n_diff);
        }
    }

    try case.finish();
}

test "gpu: slice write owner (1) deferred update on row-contiguous view of transposed parent" {
    const m = qs.mlx;
    const s = m.gpuStream();
    const ok = std.testing.expectEqual;

    const a_vals = [_]f32{
        0,  1,  2,  3,
        4,  5,  6,  7,
        8,  9,  10, 11,
        12, 13, 14, 15,
    };
    const sh = [_]c_int{ 4, 4 };
    const a = test_operands.mlxValues(&a_vals, &sh, .float32);
    defer _ = m.mlx_array_free(a);

    var at = m.mlx_array_new();
    defer _ = m.mlx_array_free(at);
    try ok(@as(c_int, 0), m.mlx_transpose(&at, a, s));

    // `p` is a col-contiguous `.pooled_buf` with shape (4, 4) and strides (1, 4).
    var p = m.mlx_array_new();
    var p_alive = true;
    defer if (p_alive) {
        _ = m.mlx_array_free(p);
    };
    try ok(@as(c_int, 0), m.mlx_copy(&p, at, s));
    try ok(@as(usize, 1), m.mlx_array_strides(p)[0]);
    try ok(@as(usize, 4), m.mlx_array_strides(p)[1]);

    // `b = p.T` is a row-contiguous `.view_of(p)` with strides (4, 1) while `p` still holds ref #2.
    var b = m.mlx_array_new();
    defer _ = m.mlx_array_free(b);
    try ok(@as(c_int, 0), m.mlx_transpose(&b, p, s));
    try ok(@as(usize, 4), m.mlx_array_strides(b)[0]);
    try ok(@as(usize, 1), m.mlx_array_strides(b)[1]);

    const r0_vals = [_]f32{ 100, 101, 102, 103 };
    const rsh = [_]c_int{ 1, 4 };
    const r0 = test_operands.mlxValues(&r0_vals, &rsh, .float32);
    defer _ = m.mlx_array_free(r0);

    // 1 queued deferred update while `p` is alive, then drop `p` before eval so `materializeSliceUpdate` donates.
    try ok(@as(c_int, 0), m.mlx_slice_update(&b, b, r0, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, 4 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    _ = m.mlx_array_free(p);
    p_alive = false;

    try ok(@as(c_int, 0), m.mlx_array_eval(b));
    const got = m.mlx_array_data_float32(b) orelse return error.NoData;
    const want = [_]f32{
        100, 101, 102, 103,
        4,   5,   6,   7,
        8,   9,   10,  11,
        12,  13,  14,  15,
    };
    try std.testing.expectEqualSlices(f32, &want, got[0..16]);
}

test "gpu: slice write owner (2) several deferred updates on row-contiguous view of transposed parent" {
    const m = qs.mlx;
    const s = m.gpuStream();
    const ok = std.testing.expectEqual;

    const a_vals = [_]f32{
        0,  1,  2,  3,
        4,  5,  6,  7,
        8,  9,  10, 11,
        12, 13, 14, 15,
    };
    const sh = [_]c_int{ 4, 4 };
    const a = test_operands.mlxValues(&a_vals, &sh, .float32);
    defer _ = m.mlx_array_free(a);

    var at = m.mlx_array_new();
    defer _ = m.mlx_array_free(at);
    try ok(@as(c_int, 0), m.mlx_transpose(&at, a, s));

    var p = m.mlx_array_new();
    var p_alive = true;
    defer if (p_alive) {
        _ = m.mlx_array_free(p);
    };
    try ok(@as(c_int, 0), m.mlx_copy(&p, at, s));

    var b = m.mlx_array_new();
    defer _ = m.mlx_array_free(b);
    try ok(@as(c_int, 0), m.mlx_transpose(&b, p, s));

    const r0_vals = [_]f32{ 100, 101, 102, 103 };
    const r2_vals = [_]f32{ 200, 201, 202, 203 };
    const rsh = [_]c_int{ 1, 4 };
    const r0 = test_operands.mlxValues(&r0_vals, &rsh, .float32);
    defer _ = m.mlx_array_free(r0);
    const r2 = test_operands.mlxValues(&r2_vals, &rsh, .float32);
    defer _ = m.mlx_array_free(r2);

    // 2 queued deferred updates while `p` is alive, then drop `p` before eval.
    try ok(@as(c_int, 0), m.mlx_slice_update(&b, b, r0, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, 4 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    try ok(@as(c_int, 0), m.mlx_slice_update(&b, b, r2, &[_]c_int{ 2, 0 }, 2, &[_]c_int{ 3, 4 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    _ = m.mlx_array_free(p);
    p_alive = false;

    try ok(@as(c_int, 0), m.mlx_array_eval(b));
    const got = m.mlx_array_data_float32(b) orelse return error.NoData;
    const want = [_]f32{
        100, 101, 102, 103,
        4,   5,   6,   7,
        200, 201, 202, 203,
        12,  13,  14,  15,
    };
    try std.testing.expectEqualSlices(f32, &want, got[0..16]);
}

test "gpu: slice write owner (3) qsSliceUpdateDonate full overwrite with broadcast update preserves broadcast layout" {
    const m = qs.mlx;
    const s = m.gpuStream();
    const ok = std.testing.expectEqual;

    const a_vals = [_]f32{
        0,  1,  2,  3,
        4,  5,  6,  7,
        8,  9,  10, 11,
        12, 13, 14, 15,
    };
    const sh = [_]c_int{ 4, 4 };
    const a = test_operands.mlxValues(&a_vals, &sh, .float32);
    defer _ = m.mlx_array_free(a);

    // Copy to a sole-owner `.pooled_buf` so donation is otherwise eligible.
    var src = m.mlx_array_new();
    defer _ = m.mlx_array_free(src);
    try ok(@as(c_int, 0), m.mlx_copy(&src, a, s));
    try ok(@as(c_int, 0), m.mlx_array_eval(src));
    const src_buf = m.arrayTensorForTest(src).?.mtlBuf().?;

    const row_vals = [_]f32{ 10, 20, 30, 40 };
    const row_sh = [_]c_int{ 1, 4 };
    const upd = test_operands.mlxValues(&row_vals, &row_sh, .float32);
    defer _ = m.mlx_array_free(upd);

    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try ok(@as(c_int, 0), m.qsSliceUpdateDonate(&out, src, upd, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 4, 4 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    // Must match Stock `ops.cpp:910-913`: return broadcast view (stride 0 on broadcast axis), not overwrite `src`.
    try ok(@as(usize, 0), m.mlx_array_strides(out)[0]);
    try ok(@as(usize, 1), m.mlx_array_strides(out)[1]);
    try std.testing.expect(src_buf != m.arrayTensorForTest(out).?.mtlBuf().?);

    var out_contig = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_contig);
    try ok(@as(c_int, 0), m.mlx_contiguous(&out_contig, out, false, s));
    try ok(@as(c_int, 0), m.mlx_array_eval(out_contig));
    try ok(@as(c_int, 0), m.mlx_array_eval(src));
    const want_out = [_]f32{
        10, 20, 30, 40,
        10, 20, 30, 40,
        10, 20, 30, 40,
        10, 20, 30, 40,
    };
    try std.testing.expectEqualSlices(f32, &want_out, m.mlx_array_data_float32(out_contig).?[0..16]);
    try std.testing.expectEqualSlices(f32, &a_vals, m.mlx_array_data_float32(src).?[0..16]);
}

test "gpu: slice write owner (4) lazy 1 MiB mlx_zeros via qsSliceUpdateDonate and mx.compile stays page-exact" {
    const m = qs.mlx;
    const s = m.gpuStream();
    const ok = std.testing.expectEqual;

    // 1 * 8 * 512 * 128 * 2 bytes = 1,048,576 bytes (exactly 1 MiB = kv_alloc.MIN_BYTES).
    const chunk = [_]c_int{ 1, 8, 512, 128 };
    const from = [_]c_int{ 0, 0, 0, 0 };
    const to = [_]c_int{ 1, 8, 2, 128 };
    const step = [_]c_int{ 1, 1, 1, 1 };

    const three = test_operands.mlxValues(&[_]f32{3.0}, &.{}, .float32);
    defer _ = m.mlx_array_free(three);
    var patch = m.mlx_array_new();
    defer _ = m.mlx_array_free(patch);
    try ok(@as(c_int, 0), m.mlx_full(&patch, &[_]c_int{ 1, 8, 2, 128 }, 4, three, .float16, s));

    // (a) Direct `qsSliceUpdateDonate` on a lazy 1 MiB `mlx_zeros` must enter `KvPolicy.forWrite` (.born).
    {
        var z = m.mlx_array_new();
        defer _ = m.mlx_array_free(z);
        try ok(@as(c_int, 0), m.mlx_zeros(&z, &chunk, 4, .float16, s));
        const before = m.kvAllocStats();
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try ok(@as(c_int, 0), m.qsSliceUpdateDonate(&out, z, patch, &from, 4, &to, 4, &step, 4, s));
        try ok(@as(c_int, 0), m.mlx_array_eval(out));
        try std.testing.expect(m.arrayIsExact(out));
        try ok(before.n_born + 1, m.kvAllocStats().n_born);

        var head = m.mlx_array_new();
        defer _ = m.mlx_array_free(head);
        try ok(@as(c_int, 0), m.mlx_slice(&head, out, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, 1, 3, 128 }, 4, &step, 4, s));
        var head32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(head32);
        try ok(@as(c_int, 0), m.mlx_astype(&head32, head, .float32, s));
        try ok(@as(c_int, 0), m.mlx_array_eval(head32));
        const got = m.mlx_array_data_float32(head32) orelse return error.NoData;
        try ok(@as(f32, 3.0), got[0]);
        try ok(@as(f32, 0.0), got[2 * 128]);
    }

    // (b) Inside a compiled function (`mx.compile`), both `qsSliceUpdateDonate` and `mlx_slice_update`
    //     on a lazy 1 MiB `mlx_zeros` must stay page-exact (`.born`).
    const f = struct {
        fn call(res: *m.mlx_vector_array, inp: m.mlx_vector_array, _: ?*anyopaque) callconv(.c) c_int {
            const st = m.gpuStream();
            var a: [5]m.mlx_array = undefined;
            for (&a) |*v| v.* = m.mlx_array_new();
            defer for (a) |v| {
                _ = m.mlx_array_free(v);
            };
            const lo = [_]c_int{ 0, 0, 0, 0 };
            const hi = [_]c_int{ 1, 8, 2, 128 };
            const sr = [_]c_int{ 1, 1, 1, 1 };
            const sh1m = [_]c_int{ 1, 8, 512, 128 };
            if (m.mlx_vector_array_get(&a[0], inp, 0) != 0) return -1;
            if (m.mlx_zeros(&a[1], &sh1m, 4, .float16, st) != 0) return -1;
            if (m.qsSliceUpdateDonate(&a[2], a[1], a[0], &lo, 4, &hi, 4, &sr, 4, st) != 0) return -1;
            if (m.mlx_zeros(&a[3], &sh1m, 4, .float16, st) != 0) return -1;
            if (m.mlx_slice_update(&a[4], a[3], a[0], &lo, 4, &hi, 4, &sr, 4, st) != 0) return -1;
            if (res.ctx != null) _ = m.mlx_vector_array_free(res.*);
            res.* = m.mlx_vector_array_new_data(&[_]m.mlx_array{ a[2], a[4] }, 2);
            return 0;
        }
    }.call;
    const eager = m.mlx_closure_new_func_payload(f, null, null);
    defer _ = m.mlx_closure_free(eager);
    var fun = m.mlx_closure{ .ctx = null };
    try ok(@as(c_int, 0), m.mlx_compile(&fun, eager, false));
    defer _ = m.mlx_closure_free(fun);

    const ins = m.mlx_vector_array_new_value(patch);
    defer _ = m.mlx_vector_array_free(ins);
    const before = m.kvAllocStats();
    var outs = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(outs);
    try ok(@as(c_int, 0), m.mlx_closure_apply(&outs, fun, ins));
    try ok(@as(c_int, 0), m.mlx_eval(outs));
    try ok(before.n_born + 2, m.kvAllocStats().n_born);
    for (0..2) |i| {
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);
        try ok(@as(c_int, 0), m.mlx_vector_array_get(&y, outs, i));
        try std.testing.expect(m.arrayIsExact(y));
        var head = m.mlx_array_new();
        defer _ = m.mlx_array_free(head);
        try ok(@as(c_int, 0), m.mlx_slice(&head, y, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, 1, 3, 128 }, 4, &step, 4, s));
        var head32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(head32);
        try ok(@as(c_int, 0), m.mlx_astype(&head32, head, .float32, s));
        try ok(@as(c_int, 0), m.mlx_array_eval(head32));
        const got = m.mlx_array_data_float32(head32) orelse return error.NoData;
        try ok(@as(f32, 3.0), got[0]);
        try ok(@as(f32, 0.0), got[2 * 128]);
    }
    try ok(@as(c_int, 0), m.mlx_synchronize(s));
}
