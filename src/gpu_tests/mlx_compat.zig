//! quicksilver.mlx drop-in ABI parity (eval/async_eval, reshape views, remainder/bitwise, gather_mm/gather_qmm, result dtypes).
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_operands");
const common = @import("common.zig");
const lcgNext = common.lcgNext;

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
    var graph_hold = ext.Hold.init(NoopHold.drop, ctx.hold_ctx.?);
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

test "gpu: concatenate's result dtype is stock's promote_types on every pair of stored dtypes" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const zeros: [8]u8 = @splat(0);
    const shape = [_]c_int{1};
    for (std.enums.values(qs.ext.DType)) |a| for (std.enums.values(qs.ext.DType)) |b| {
        const parts = [_]m.mlx_array{
            m.mlx_array_new_data(@ptrCast(&zeros), &shape, 1, m.fromQsDType(a)),
            m.mlx_array_new_data(@ptrCast(&zeros), &shape, 1, m.fromQsDType(b)),
        };
        defer for (parts) |p| {
            _ = m.mlx_array_free(p);
        };
        const vec = m.mlx_vector_array_new_data(&parts, parts.len);
        defer _ = m.mlx_vector_array_free(vec);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&out, vec, 0, s));
        try std.testing.expectEqual(m.fromQsDType(m.dtype_rules.promote(a, b)), m.mlx_array_dtype(out));
    };
}

test "gpu: rms_norm returns result_type(x, weight), as stock's fast.cpp does" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    var x_bits: [2 * 8]u16 = undefined;
    for (&x_bits, 0..) |*v, i| v.* = qs.ext.f32ToBf16(@as(f32, @floatFromInt(i % 5)) * 0.5 - 1.0);
    const w_vals = [_]f32{ 0.5, 1.0, 1.5, 2.0, 0.25, 0.75, 1.25, 1.75 };
    const x = m.mlx_array_new_data(@ptrCast(&x_bits), &[_]c_int{ 2, 8 }, 2, .bfloat16);
    defer _ = m.mlx_array_free(x);
    const w = m.mlx_array_new_data(@ptrCast(&w_vals), &[_]c_int{8}, 1, .float32);
    defer _ = m.mlx_array_free(w);
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&out, x, w, 1e-6, s));
    try std.testing.expectEqual(m.mlx_dtype.float32, m.mlx_array_dtype(out));
}

test "gpu: binary ops' result dtype is stock's rule on every pair of stored dtypes" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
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
    const ones: [8]u8 = .{ 1, 0, 0, 0, 0, 0, 0, 0 };
    const shape = [_]c_int{1};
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
        const x = m.mlx_array_new_data(@ptrCast(&ones), &shape, 1, m.fromQsDType(a));
        defer _ = m.mlx_array_free(x);
        const y = m.mlx_array_new_data(@ptrCast(&ones), &shape, 1, m.fromQsDType(b));
        defer _ = m.mlx_array_free(y);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        const rc = op.f(&out, x, y, s);
        _ = m.takeError(&err_buf);
        const got: ?qs.ext.DType = if (rc == 0) m.toQsDType(m.mlx_array_dtype(out)) catch unreachable else null;
        if (got != want) {
            const name = struct {
                fn of(dt: ?qs.ext.DType) []const u8 {
                    return if (dt) |d| @tagName(d) else "refused";
                }
            }.of;
            if (wrong < 40) std.debug.print("{s}({s}, {s}): want {s}, got {s}\n", .{ op.name, @tagName(a), @tagName(b), name(want), name(got) });
            wrong += 1;
        }
    };
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

test "gpu: #579 quantized_matmul refuses x whose last dim is not w.shape[-1] * 32 / bits" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    var err_buf: [512]u8 = undefined;
    defer _ = m.takeError(&err_buf);

    const K: c_int = 128;
    const N: c_int = 8;
    const x_host: [2 * 129]u16 = @splat(qs.f32ToBf16(0.5));
    const xf_host: [2 * 129]f32 = @splat(0.5);
    const w_host: [8 * 32]u32 = @splat(0x1357_9bdf);
    const sb_host: [8 * 4]u16 = @splat(qs.f32ToBf16(0.25));
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);

    // (bits, group_size): the gs64 fast path for 2 and 4 bits, the generic path otherwise.
    for ([_][2]c_int{ .{ 4, 64 }, .{ 2, 64 }, .{ 8, 64 }, .{ 4, 32 } }) |c| {
        const words = @divExact(K * c[0], 32);
        const ng = @divExact(K, c[1]);
        const w_sh = [_]c_int{ N, words };
        const sb_sh = [_]c_int{ N, ng };
        const w = m.mlx_array_new_data(@ptrCast(&w_host), &w_sh, 2, .uint32);
        defer _ = m.mlx_array_free(w);
        const sb = m.mlx_array_new_data(@ptrCast(&sb_host), &sb_sh, 2, .bfloat16);
        defer _ = m.mlx_array_free(sb);
        const gs = m.mlx_optional_int.some(c[1]);
        const b = m.mlx_optional_int.some(c[0]);

        for ([_]c_int{ K - 1, K + 1 }) |cols| {
            const x_sh = [_]c_int{ 2, cols };
            const x = m.mlx_array_new_data(@ptrCast(&x_host), &x_sh, 2, .bfloat16);
            defer _ = m.mlx_array_free(x);
            const xf = m.mlx_array_new_data(@ptrCast(&xf_host), &x_sh, 2, .float32);
            defer _ = m.mlx_array_free(xf);
            try expectQuantRefused(&err_buf, m.mlx_quantized_matmul, .{ &out, x, w, sb, sb, true, gs, b, "affine", s });
            try expectQuantRefused(&err_buf, m.mlx_quantized_matmul, .{ &out, xf, w, sb, sb, true, gs, b, "affine", s });
        }
    }
}

test "gpu: #579 quantized_matmul 2/4/8-bit known answers on the gs64 fast path and the generic path" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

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
        var rng: u64 = 0x579b_0000 + bits * 1000 + group;
        var x_host: [M * K]u16 = undefined;
        var x_f: [M * K]f32 = undefined;
        for (&x_host, &x_f) |*h, *f| {
            f.* = (@as(f32, @floatFromInt(lcgNext(&rng) % 5)) - 2.0) * 0.5;
            h.* = qs.f32ToBf16(f.*);
        }
        var codes: [N * K]u32 = undefined;
        for (&codes) |*q| q.* = lcgNext(&rng) % (@as(u32, 1) << @intCast(bits));
        var w_host: [N * K / 4]u32 = @splat(0);
        for (codes, 0..) |q, i| w_host[i / pack] |= q << @intCast((i % pack) * bits);
        var sc_f: [N * 4]f32 = undefined;
        var sc_host: [N * 4]u16 = undefined;
        var bi_host: [N * 4]u16 = undefined;
        const mid: f32 = @floatFromInt(@as(u32, 1) << @intCast(bits - 1));
        for (0..N * ng) |i| {
            sc_f[i] = ([_]f32{ 1.0, 0.5, 0.25 })[lcgNext(&rng) % 3];
            sc_host[i] = qs.f32ToBf16(sc_f[i]);
            bi_host[i] = qs.f32ToBf16(-mid * sc_f[i]);
        }

        const x_sh = [_]c_int{ M, K };
        const w_sh = [_]c_int{ N, @intCast(K / pack) };
        const sb_sh = [_]c_int{ N, @intCast(ng) };
        const x = m.mlx_array_new_data(@ptrCast(&x_host), &x_sh, 2, .bfloat16);
        defer _ = m.mlx_array_free(x);
        const w = m.mlx_array_new_data(@ptrCast(&w_host), &w_sh, 2, .uint32);
        defer _ = m.mlx_array_free(w);
        const sc = m.mlx_array_new_data(@ptrCast(&sc_host), &sb_sh, 2, .bfloat16);
        defer _ = m.mlx_array_free(sc);
        const bi = m.mlx_array_new_data(@ptrCast(&bi_host), &sb_sh, 2, .bfloat16);
        defer _ = m.mlx_array_free(bi);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(
            &out,
            x,
            w,
            sc,
            bi,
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
}

test "gpu: mlx_async_eval coalescing preserves exact host readback flush semantics" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    const sh = [_]c_int{ 4, 64 };
    var a_host: [4 * 64]u16 = undefined;
    for (&a_host, 0..) |*v, idx| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((idx % 13) + 1)) * 0.25);
    const a_arr = m.mlx_array_new_data(@ptrCast(&a_host), &sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(a_arr);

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
    for (0 .. 4 * 64) |idx| {
        const expected = qs.bf16ToF32(a_host[idx]) * 7.0;
        try std.testing.expectApproxEqAbs(expected, qs.bf16ToF32(got[idx]), 0.05);
    }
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
    for (0 .. 4 * 32) |idx| {
        try std.testing.expectEqual(@as(u16, 0), zb_ptr[idx]);
        try std.testing.expectEqual(qs.f32ToBf16(1.0), ob_ptr[idx]);
    }

    // 3. Strided `mlx_concatenate_axis` batched single-encodeOp path (non-contiguous transposed views).
    var t_a = m.mlx_array_new();
    defer _ = m.mlx_array_free(t_a);
    var t_b = m.mlx_array_new();
    defer _ = m.mlx_array_free(t_b);
    var h_a: [4 * 8]u16 = undefined;
    var h_b: [4 * 8]u16 = undefined;
    for (0 .. 4 * 8) |idx| {
        h_a[idx] = qs.f32ToBf16(@as(f32, @floatFromInt(idx + 1)) * 0.25);
        h_b[idx] = qs.f32ToBf16(@as(f32, @floatFromInt(idx + 100)) * 0.25);
    }
    const sh_ab = [_]c_int{ 4, 8 };
    const a_raw = m.mlx_array_new_data(@ptrCast(&h_a), &sh_ab, 2, .bfloat16);
    defer _ = m.mlx_array_free(a_raw);
    const b_raw = m.mlx_array_new_data(@ptrCast(&h_b), &sh_ab, 2, .bfloat16);
    defer _ = m.mlx_array_free(b_raw);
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
    try std.testing.expectEqualSlices(u16, &h_b, m.mlx_array_data_bfloat16(full_upd).?[0 .. 4 * 8]);

    // 4D padded KV cache `[B=1, H=3, CAP=7, D=16]` (`dst_ss > D`, non-zero offset) updated in-place
    // by 3D `[H=3, S_new=2, D=16]` (leading size-1 dim promoted) at non-zero step offset.
    {
        var ctx = try qs.Context.init(std.testing.allocator);
        defer ctx.deinit();
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_1001 });
        defer case.deinit();

        const d = try case.dimsAllow(.{ .B = 1, .H = 5, .CAP = 7, .S_new = 2, .D = 16 }, .{ .one = &.{.B} });
        const step: i32 = try case.offset("kv3d_step", 1, d.CAP - d.S_new);
        const kv_op = try case.mlxInput("kv3d", .bfloat16, &.{ d.B, d.H, d.CAP, d.D }, .{});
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

    // Base tensor [1, 8, 24] bf16 (simulates joined_qkvi); slice [1, 8, 16] has stride [192, 24, 1].
    var host_base: [1 * 8 * 24]u16 = undefined;
    for (0..host_base.len) |i| host_base[i] = qs.f32ToBf16(@as(f32, @floatFromInt(i % 97)) * 0.25 - 12.0);
    const base_arr = m.mlx_array_new_data(&host_base, &[_]c_int{ 1, 8, 24 }, 3, .bfloat16);
    defer _ = m.mlx_array_free(base_arr);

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
    //    (non-contiguous `a` pins `oa += int64_t(idx) * p.a_strides[d]` in `qs_elem_unary_binary.qk.hpp:410`).
    {
        const d3 = try case.dims(.{ .R = 3, .C = 5 });
        const a_i64 = [_]i64{
            7,   -7,   11,  -11, 25,
            -19, 31,   -37, 43,  -53,
            61,  -67,  71,  -73, 89,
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
            17, 29, 41, 53, 67,
            71, 83, 97, 109, 127,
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

    var err_buf: [512]u8 = undefined;
    _ = m.takeError(&err_buf);
    defer _ = m.takeError(&err_buf);

    const shape2 = [_]c_int{2};
    const f32_a_vals = [_]f32{ 3.0, 5.0 };
    const f32_b_vals = [_]f32{ 2.0, 1.0 };
    const f32_a = m.mlx_array_new_data(@ptrCast(&f32_a_vals), &shape2, 1, .float32);
    defer _ = m.mlx_array_free(f32_a);
    const f32_b = m.mlx_array_new_data(@ptrCast(&f32_b_vals), &shape2, 1, .float32);
    defer _ = m.mlx_array_free(f32_b);

    const f16_a_vals = [_]f16{ 3.0, 5.0 };
    const f16_b_vals = [_]f16{ 2.0, 1.0 };
    const f16_a = m.mlx_array_new_data(@ptrCast(&f16_a_vals), &shape2, 1, .float16);
    defer _ = m.mlx_array_free(f16_a);
    const f16_b = m.mlx_array_new_data(@ptrCast(&f16_b_vals), &shape2, 1, .float16);
    defer _ = m.mlx_array_free(f16_b);

    const bf16_a_vals = [_]u16{ ext.f32ToBf16(3.0), ext.f32ToBf16(5.0) };
    const bf16_b_vals = [_]u16{ ext.f32ToBf16(2.0), ext.f32ToBf16(1.0) };
    const bf16_a = m.mlx_array_new_data(@ptrCast(&bf16_a_vals), &shape2, 1, .bfloat16);
    defer _ = m.mlx_array_free(bf16_a);
    const bf16_b = m.mlx_array_new_data(@ptrCast(&bf16_b_vals), &shape2, 1, .bfloat16);
    defer _ = m.mlx_array_free(bf16_b);

    const i32_a_vals = [_]i32{ 0b1100, 0b1010 };
    const i32_b_vals = [_]i32{ 0b1010, 0b0011 };
    const i32_a = m.mlx_array_new_data(@ptrCast(&i32_a_vals), &shape2, 1, .int32);
    defer _ = m.mlx_array_free(i32_a);
    const i32_b = m.mlx_array_new_data(@ptrCast(&i32_b_vals), &shape2, 1, .int32);
    defer _ = m.mlx_array_free(i32_b);

    const u64_vals = [_]u64{ 4, 8 };
    const u64_a = m.mlx_array_new_data(@ptrCast(&u64_vals), &shape2, 1, .uint64);
    defer _ = m.mlx_array_free(u64_a);

    const shape0 = [_]c_int{0};
    const f32_empty = m.mlx_array_new_data(@ptrCast(&f32_a_vals), &shape0, 1, .float32);
    defer _ = m.mlx_array_free(f32_empty);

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

        const sh_vals = [_]i32{ 1, 2 };
        const sh = m.mlx_array_new_data(@ptrCast(&sh_vals), &shape2, 1, .int32);
        defer _ = m.mlx_array_free(sh);

        var out_lsh = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_lsh);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_left_shift(&out_lsh, i32_a, sh, s));
        try std.testing.expectEqualSlices(i32, &[_]i32{ 0b11000, 0b101000 }, m.mlx_array_data_int32(out_lsh).?[0..2]);

        var out_rsh = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_rsh);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_right_shift(&out_rsh, i32_a, sh, s));
        try std.testing.expectEqualSlices(i32, &[_]i32{ 0b0110, 0b0010 }, m.mlx_array_data_int32(out_rsh).?[0..2]);
    }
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
    // gather_qmm hands this call to mlx_quantized_matmul, which has no bf16 path for a 3-D w and refuses it.
    qmm_refused: bool = false,
};

/// The bit pattern of the int32 index -v, for the u32 case tables.
fn neg(comptime v: i32) u32 {
    return @bitCast(-v);
}

/// An index array of dtype `dt` holding `vals`: each entry is a u32 bit pattern, read as i32
/// for signed dtypes (sign-extended to 64 bits) and as u32 otherwise.
fn gatherIndexArray(vals: ?[]const u32, shape: []const c_int, dt: qs.mlx.mlx_dtype) qs.mlx.mlx_array {
    const v = vals orelse return qs.mlx.mlx_array_new();
    var buf: [16 * 8]u8 align(8) = undefined;
    for (v, 0..) |bits, i| {
        const sv: i32 = @bitCast(bits);
        switch (dt) {
            .int8 => std.mem.writeInt(i8, buf[i..][0..1], @intCast(sv), .little),
            .uint8 => std.mem.writeInt(u8, buf[i..][0..1], @intCast(bits), .little),
            .int16 => std.mem.writeInt(i16, buf[i * 2 ..][0..2], @intCast(sv), .little),
            .uint16 => std.mem.writeInt(u16, buf[i * 2 ..][0..2], @intCast(bits), .little),
            .int64 => std.mem.writeInt(i64, buf[i * 8 ..][0..8], sv, .little),
            .uint64 => std.mem.writeInt(u64, buf[i * 8 ..][0..8], bits, .little),
            .float32 => std.mem.writeInt(u32, buf[i * 4 ..][0..4], @bitCast(@as(f32, @floatFromInt(sv))), .little),
            else => std.mem.writeInt(u32, buf[i * 4 ..][0..4], bits, .little),
        }
    }
    return qs.mlx.mlx_array_new_data(@ptrCast(&buf), shape.ptr, @intCast(shape.len), dt);
}

test "gpu: mlx gather_mm and gather_qmm broadcast lhs and rhs indices as stock does" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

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
    const w_dense_sh = [_]c_int{ E, K, N };
    const wq_sh = [_]c_int{ E, N, K / 8 };
    const sb_sh = [_]c_int{ E, N, NG };
    const b_arr = m.mlx_array_new_data(@ptrCast(&w_dense), &w_dense_sh, 3, .bfloat16);
    defer _ = m.mlx_array_free(b_arr);
    // Batch-strided view of `w_dense`: slice `[0..E, 0..K, 0..N]` from `[E, K + 8, N]` with poisoned
    // tail rows so `mat_batch_stride = (K + 8) * N != K * N` (pins `tid.z * p.mat_batch_stride`).
    const K_PAD = K + 8;
    var w_dense_pad: [E * K_PAD * N]u16 = @splat(qs.f32ToBf16(47.0));
    for (0..E) |e| for (0..K) |k| for (0..N) |n| {
        w_dense_pad[(e * K_PAD + k) * N + n] = w_dense[(e * K + k) * N + n];
    };
    const w_pad_sh = [_]c_int{ E, K_PAD, N };
    const b_pad_arr = m.mlx_array_new_data(@ptrCast(&w_dense_pad), &w_pad_sh, 3, .bfloat16);
    defer _ = m.mlx_array_free(b_pad_arr);
    var b_strided = m.mlx_array_new();
    defer _ = m.mlx_array_free(b_strided);
    try std.testing.expectEqual(
        @as(c_int, 0),
        m.mlx_slice(&b_strided, b_pad_arr, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ E, K, N }, 3, &[_]c_int{ 1, 1, 1 }, 3, s),
    );
    const wq = m.mlx_array_new_data(@ptrCast(&wq_host), &wq_sh, 3, .uint32);
    defer _ = m.mlx_array_free(wq);
    const sc = m.mlx_array_new_data(@ptrCast(&sc_host), &sb_sh, 3, .bfloat16);
    defer _ = m.mlx_array_free(sc);
    const bi = m.mlx_array_new_data(@ptrCast(&bi_host), &sb_sh, 3, .bfloat16);
    defer _ = m.mlx_array_free(bi);
    const no_scale = m.mlx_array_new();
    defer _ = m.mlx_array_free(no_scale);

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
        // No indices: stock returns matmul / quantized_matmul instead of gathering.
        .{ .name = "a [3,1,K], no indices", .a_shape = &.{ E, 1, K }, .want_lhs = &.{ 0, 1, 2 }, .want_rhs = &.{ 0, 1, 2 }, .want_shape = &.{ E, 1, N } },
        .{ .name = "a [3,2,K], no indices", .a_shape = &.{ E, 2, K }, .want_lhs = &.{ 0, 1, 2, 3, 4, 5 }, .want_rhs = &.{ 0, 0, 1, 1, 2, 2 }, .want_shape = &.{ E, 2, N }, .qmm_refused = true },
        .{ .name = "a [2,K], no indices", .a_shape = &.{ 2, K }, .want_lhs = &.{ 0, 1, 0, 1, 0, 1 }, .want_rhs = &.{ 0, 0, 1, 1, 2, 2 }, .want_shape = &.{ E, 2, N }, .qmm_refused = true },
    };

    var failed: usize = 0;
    inline for (.{ false, true }) |quantized| {
        cases: for (cases) |c| {
            const a_arr = m.mlx_array_new_data(@ptrCast(&x_host), c.a_shape.ptr, @intCast(c.a_shape.len), .bfloat16);
            defer _ = m.mlx_array_free(a_arr);
            const lhs = gatherIndexArray(c.lhs, c.lhs_shape, c.lhs_dtype);
            defer _ = m.mlx_array_free(lhs);
            const rhs = gatherIndexArray(c.rhs, c.rhs_shape, c.rhs_dtype);
            defer _ = m.mlx_array_free(rhs);
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            const rc = if (quantized)
                m.mlx_gather_qmm(&out, a_arr, wq, sc, bi, lhs, rhs, true, m.mlx_optional_int.some(GS), m.mlx_optional_int.some(4), "affine", no_scale, false, s)
            else
                m.mlx_gather_mm(&out, a_arr, if (c.lhs == null and c.rhs == null) b_strided else b_arr, lhs, rhs, false, s);
            const expected = if (quantized and c.qmm_refused) null else c.want_lhs;
            const want_lhs = expected orelse {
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
            if (!std.mem.eql(c_int, c.want_shape, got_shape)) {
                std.debug.print("[quicksilver] gather quantized={} '{s}': shape {any}, want {any}\n", .{ quantized, c.name, got_shape, c.want_shape });
                failed += 1;
                continue;
            }
            const got = m.mlx_array_data_bfloat16(out).?[0 .. want_lhs.len * N];
            for (want_lhs, c.want_rhs, 0..) |xr, e, p| for (0..N) |n| {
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
}

test "gpu: #579 gather_mm and quantized_matmul compute in stock's result dtype, not bf16" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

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

    const x_sh = [_]c_int{ R, 1, K };
    const b_sh = [_]c_int{ E, K, N };
    const rhs_sh = [_]c_int{R};
    const xa_f32 = m.mlx_array_new_data(@ptrCast(&x_f32), &x_sh, 3, .float32);
    defer _ = m.mlx_array_free(xa_f32);
    const xa_f16 = m.mlx_array_new_data(@ptrCast(&x_f16), &x_sh, 3, .float16);
    defer _ = m.mlx_array_free(xa_f16);
    const xa_bf16 = m.mlx_array_new_data(@ptrCast(&x_bf16), &x_sh, 3, .bfloat16);
    defer _ = m.mlx_array_free(xa_bf16);
    const wq0_sh = [_]c_int{ N, K / 8 };
    const sb0_sh = [_]c_int{ N, 1 };
    const wq0 = m.mlx_array_new_data(@ptrCast(&wq_host), &wq0_sh, 2, .uint32);
    defer _ = m.mlx_array_free(wq0);
    const sc0_f32 = m.mlx_array_new_data(@ptrCast(&sc_f32), &sb0_sh, 2, .float32);
    defer _ = m.mlx_array_free(sc0_f32);
    const bi0_f32 = m.mlx_array_new_data(@ptrCast(&bi_f32), &sb0_sh, 2, .float32);
    defer _ = m.mlx_array_free(bi0_f32);
    const sc0_bf16 = m.mlx_array_new_data(@ptrCast(&sc_bf16), &sb0_sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(sc0_bf16);
    const bi0_bf16 = m.mlx_array_new_data(@ptrCast(&bi_bf16), &sb0_sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(bi0_bf16);
    const ba_f32 = m.mlx_array_new_data(@ptrCast(&b_f32), &b_sh, 3, .float32);
    defer _ = m.mlx_array_free(ba_f32);
    const ba_f16 = m.mlx_array_new_data(@ptrCast(&b_f16), &b_sh, 3, .float16);
    defer _ = m.mlx_array_free(ba_f16);
    const ba_bf16 = m.mlx_array_new_data(@ptrCast(&b_bf16), &b_sh, 3, .bfloat16);
    defer _ = m.mlx_array_free(ba_bf16);
    const rhs = m.mlx_array_new_data(@ptrCast(&rhs_host), &rhs_sh, 1, .int32);
    defer _ = m.mlx_array_free(rhs);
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
        const a2_sh = [_]c_int{ B, 1, K };
        const lhs2_sh = [_]c_int{ B, 1 };
        const rhs2_sh = [_]c_int{ B, 2 };
        const a2 = m.mlx_array_new_data(@ptrCast(&a2_host), &a2_sh, 3, .bfloat16);
        defer _ = m.mlx_array_free(a2);
        const b2 = m.mlx_array_new_data(@ptrCast(&b2_host), &b_sh, 3, .float32);
        defer _ = m.mlx_array_free(b2);
        const lhs2 = m.mlx_array_new_data(@ptrCast(&lhs2_host), &lhs2_sh, 2, .int32);
        defer _ = m.mlx_array_free(lhs2);
        const rhs2 = m.mlx_array_new_data(@ptrCast(&rhs2_host), &rhs2_sh, 2, .int32);
        defer _ = m.mlx_array_free(rhs2);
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
}

// ============================================================================
// #667 quickgroup-elem Slice 4a: 14 previously untested indexing/scatter
// kernels (qs_take_axis_{u8,u16,u32,u64}, qs_take_along_{u8,u16,u32,u64},
// qs_put_along_{u8,u16,u32}, qs_scatter_add_{f32,bf16,i32})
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
    return if (v >= 0 and v < al) @intCast(v) else 0;
}

fn elemSlice4aRefIdxU32(raw: u32, axis_len: usize) usize {
    return if (raw < @as(u32, @intCast(axis_len))) @intCast(raw) else 0;
}

test "gpu: #667 qs_elem_slice4a take_axis (u8, u16, u32, u64) i32/u32 wrap + OOB exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 3D table [2, 5, 3] gathered along middle axis=1 (bypasses axis-0 bf16 vec16 fast path)
    // with 2D indices [2, 3] -> output shape [2, 2, 3, 3] (ndim=4).
    const O: usize = 2;
    const A: usize = 5;
    const I: usize = 3;
    const tbl_sh = [_]c_int{ O, A, I };
    const id_sh = [_]c_int{ 2, 3 };
    const ids_i32 = [_]i32{ 4, -1, 0, -5, 99, -99 }; // 4, 4, 0, 0, 0(OOB), 0(OOB)
    const ids_u32 = [_]u32{ 3, 1, 0xFFFF_FFFF, 4, 5, 2 }; // 3, 1, 0(OOB, NOT -1!), 4, 0(OOB), 2
    const id_i32_arr = m.mlx_array_new_data(@ptrCast(&ids_i32), &id_sh, 2, .int32);
    defer _ = m.mlx_array_free(id_i32_arr);
    const id_u32_arr = m.mlx_array_new_data(@ptrCast(&ids_u32), &id_sh, 2, .uint32);
    defer _ = m.mlx_array_free(id_u32_arr);

    const Helper = struct {
        fn run(comptime T: type, dt: m.mlx_dtype, seed: u64, id_i: m.mlx_array, id_u: m.mlx_array, stream: m.mlx_stream) !void {
            var tbl_h: [O * A * I]T = undefined;
            for (&tbl_h, 0..) |*v, idx| {
                const raw = seed +% @as(u64, @intCast(idx * 17 + 3));
                v.* = if (T == u64) (raw << 32) | (raw ^ 0xA55A_1234) else @truncate(raw);
            }
            const tbl = m.mlx_array_new_data(@ptrCast(&tbl_h), &tbl_sh, 3, dt);
            defer _ = m.mlx_array_free(tbl);

            // i32 indices (negative wrap + signed OOB)
            {
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_axis(&out, tbl, id_i, 1, stream));
                try elemSlice4aExpectShape(out, &.{ O, 2, 3, I });
                const got = try elemSlice4aEvalAndRead(T, out, O * 6 * I);
                for (0..O) |o| for (0..6) |p| for (0..I) |inn| {
                    const ax = elemSlice4aRefIdxI32(ids_i32[p], A);
                    try std.testing.expectEqual(tbl_h[(o * A + ax) * I + inn], got[(o * 6 + p) * I + inn]);
                };
            }
            // u32 indices (0xFFFF_FFFF must clamp to 0, NOT wrap to A-1)
            {
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_axis(&out, tbl, id_u, 1, stream));
                try elemSlice4aExpectShape(out, &.{ O, 2, 3, I });
                const got = try elemSlice4aEvalAndRead(T, out, O * 6 * I);
                for (0..O) |o| for (0..6) |p| for (0..I) |inn| {
                    const ax = elemSlice4aRefIdxU32(ids_u32[p], A);
                    try std.testing.expectEqual(tbl_h[(o * A + ax) * I + inn], got[(o * 6 + p) * I + inn]);
                };
            }
        }
    };

    try Helper.run(u8, .uint8, 0x10, id_i32_arr, id_u32_arr, s);
    try Helper.run(u16, .uint16, 0x2200, id_i32_arr, id_u32_arr, s);
    try Helper.run(u32, .uint32, 0x3000_1000, id_i32_arr, id_u32_arr, s);
    try Helper.run(u64, .uint64, 0x7000_0001, id_i32_arr, id_u32_arr, s);
}

test "gpu: #667 qs_elem_slice4a take_along_axis (u8, u16, u32, u64) i32/u32 wrap + OOB exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const O: usize = 2;
    const A: usize = 5;
    const K: usize = 4;
    const I: usize = 3;
    const src_sh = [_]c_int{ O, A, I };
    const idx_sh = [_]c_int{ O, K, I };

    // Distinct per-lane i32 and u32 index tensors covering in-range, neg-wrap, and OOB.
    const idx_i32 = [_]i32{
        // o=0, k=0..3, i=0..2
        0,  -1, 4,
        3,  -5, 99,
        -2, 2,  -99,
        1,  0,  -3,
        // o=1, k=0..3, i=0..2
        4,  1,  -1,
        -4, 99, 2,
        2,  -2, 0,
        -99, 3,  1,
    };
    const idx_u32 = [_]u32{
        4,           0xFFFF_FFFF, 2,
        1,           5,           3,
        0,           2,           0x8000_0000,
        3,           4,           1,
        2,           3,           0xFFFF_FFFF,
        0,           1,           4,
        5,           0,           2,
        1,           4,           3,
    };
    const idx_i_arr = m.mlx_array_new_data(@ptrCast(&idx_i32), &idx_sh, 3, .int32);
    defer _ = m.mlx_array_free(idx_i_arr);
    const idx_u_arr = m.mlx_array_new_data(@ptrCast(&idx_u32), &idx_sh, 3, .uint32);
    defer _ = m.mlx_array_free(idx_u_arr);

    const Helper = struct {
        fn run(comptime T: type, dt: m.mlx_dtype, seed: u64, ii: m.mlx_array, iu: m.mlx_array, stream: m.mlx_stream) !void {
            var src_h: [O * A * I]T = undefined;
            for (&src_h, 0..) |*v, idx| {
                const raw = seed +% @as(u64, @intCast(idx * 23 + 5));
                v.* = if (T == u64) (raw << 32) | (raw ^ 0x55AA_6789) else @truncate(raw);
            }
            const src = m.mlx_array_new_data(@ptrCast(&src_h), &src_sh, 3, dt);
            defer _ = m.mlx_array_free(src);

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
                    const ax = elemSlice4aRefIdxU32(idx_u32[pos], A);
                    try std.testing.expectEqual(src_h[(o * A + ax) * I + inn], got[pos]);
                };
            }
        }
    };

    try Helper.run(u8, .uint8, 0x15, idx_i_arr, idx_u_arr, s);
    try Helper.run(u16, .uint16, 0x3100, idx_i_arr, idx_u_arr, s);
    try Helper.run(u32, .uint32, 0x4000_2000, idx_i_arr, idx_u_arr, s);
    try Helper.run(u64, .uint64, 0x9000_0003, idx_i_arr, idx_u_arr, s);
}

test "gpu: #667 qs_elem_slice4a put_along_axis (u8, u16, u32) duplicate-order + scalar + wrap exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const O: usize = 2;
    const A: usize = 5;
    const K: usize = 4;
    const I: usize = 3;
    const dst_sh = [_]c_int{ O, A, I };
    const idx_sh = [_]c_int{ O, K, I };

    // Colliding indices in the same lane (e.g. o=0,i=0 writes ax=2 at k=0 and ax=2 again at k=2 -> k=2 wins;
    // ax=4 via -1 at k=1; ax=0 via OOB 99 at k=3). Untouched slots (e.g. ax=1,3) must stay preserved.
    const idx_i32 = [_]i32{
        2,  1,  4,
        -1, 3,  0,
        2,  1,  -1,
        99, 0,  3,
        0,  -2, 1,
        4,  2,  1,
        0,  3,  -99,
        1,  2,  4,
    };
    const idx_u32 = [_]u32{
        2,           3,           1,
        0xFFFF_FFFF, 3,           4,
        2,           1,           1,
        4,           5,           0,
        1,           2,           3,
        1,           0xFFFF_FFFF, 3,
        4,           2,           0,
        0,           4,           2,
    };
    const idx_i_arr = m.mlx_array_new_data(@ptrCast(&idx_i32), &idx_sh, 3, .int32);
    defer _ = m.mlx_array_free(idx_i_arr);
    const idx_u_arr = m.mlx_array_new_data(@ptrCast(&idx_u32), &idx_sh, 3, .uint32);
    defer _ = m.mlx_array_free(idx_u_arr);

    const Helper = struct {
        fn run(comptime T: type, dt: m.mlx_dtype, base_seed: u64, val_seed: u64, sc_val: T, ii: m.mlx_array, iu: m.mlx_array, stream: m.mlx_stream) !void {
            var dst_h: [O * A * I]T = undefined;
            for (&dst_h, 0..) |*v, idx| v.* = @truncate(base_seed +% @as(u64, @intCast(idx * 7 + 1)));
            var vals_h: [O * K * I]T = undefined;
            for (&vals_h, 0..) |*v, idx| v.* = @truncate(val_seed +% @as(u64, @intCast(idx * 13 + 3)));

            const dst = m.mlx_array_new_data(@ptrCast(&dst_h), &dst_sh, 3, dt);
            defer _ = m.mlx_array_free(dst);
            const vals = m.mlx_array_new_data(@ptrCast(&vals_h), &idx_sh, 3, dt);
            defer _ = m.mlx_array_free(vals);
            const scalar = m.mlx_array_new_data(@ptrCast(&sc_val), null, 0, dt);
            defer _ = m.mlx_array_free(scalar);

            // 1. Tensor values + i32 indices (exercises ascending duplicate-k overwrite order)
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
            // 2. Scalar value (val_is_scalar = 1) + u32 indices (0xFFFF_FFFF -> 0)
            {
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_put_along_axis(&out, dst, iu, scalar, 1, stream));
                try elemSlice4aExpectShape(out, &.{ O, A, I });
                var ref = dst_h;
                for (0..O) |o| for (0..I) |inn| for (0..K) |k| {
                    const i_off = (o * K + k) * I + inn;
                    const ax = elemSlice4aRefIdxU32(idx_u32[i_off], A);
                    ref[(o * A + ax) * I + inn] = sc_val;
                };
                try std.testing.expectEqualSlices(T, &ref, try elemSlice4aEvalAndRead(T, out, O * A * I));
            }
        }
    };

    try Helper.run(u8, .uint8, 0x10, 0x80, 0xFE, idx_i_arr, idx_u_arr, s);
    try Helper.run(u16, .uint16, 0x1000, 0x8000, 0xBEEF, idx_i_arr, idx_u_arr, s);
    try Helper.run(u32, .uint32, 0x1000_0000, 0x8000_0000, 0xCAFE_BABE, idx_i_arr, idx_u_arr, s);
}

test "gpu: #667 qs_elem_slice4a scatter_add_axis (f32, bf16, i32) colliding + scalar + order exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const O: usize = 2;
    const A: usize = 5;
    const K: usize = 4;
    const I: usize = 3;
    const dst_sh = [_]c_int{ O, A, I };
    const idx_sh = [_]c_int{ O, K, I };

    // Multiple colliding indices per lane (o=0,i=0 collides on ax=2 at k=0,1,2 -> tests ascending
    // sequential accumulation and bf16 per-step rounding; ax=4 via -1; ax=0 via OOB 99).
    const idx_i32 = [_]i32{
        2,  1,  -1,
        2,  1,  4,
        2,  3,  -1,
        99, 0,  2,
        1,  2,  0,
        1,  -5, 0,
        3,  2,  -99,
        1,  4,  0,
    };
    const idx_u32 = [_]u32{
        2,           0xFFFF_FFFF, 3,
        2,           1,           3,
        4,           1,           5,
        0,           4,           2,
        3,           2,           1,
        3,           2,           0xFFFF_FFFF,
        0,           4,           1,
        3,           0,           4,
    };
    const idx_i_arr = m.mlx_array_new_data(@ptrCast(&idx_i32), &idx_sh, 3, .int32);
    defer _ = m.mlx_array_free(idx_i_arr);
    const idx_u_arr = m.mlx_array_new_data(@ptrCast(&idx_u32), &idx_sh, 3, .uint32);
    defer _ = m.mlx_array_free(idx_u_arr);

    // 1. qs_scatter_add_f32 (tensor values + scalar value)
    {
        var dst_h: [O * A * I]f32 = undefined;
        for (&dst_h, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(idx)) - 12)) * 0.5;
        var vals_h: [O * K * I]f32 = undefined;
        for (&vals_h, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((idx * 7 + 3) % 19)) - 9)) * 0.25;
        const sc: f32 = 1.75;

        const dst = m.mlx_array_new_data(@ptrCast(&dst_h), &dst_sh, 3, .float32);
        defer _ = m.mlx_array_free(dst);
        const vals = m.mlx_array_new_data(@ptrCast(&vals_h), &idx_sh, 3, .float32);
        defer _ = m.mlx_array_free(vals);
        const scalar = m.mlx_array_new_data(@ptrCast(&sc), null, 0, .float32);
        defer _ = m.mlx_array_free(scalar);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_scatter_add_axis(&out, dst, idx_i_arr, vals, 1, s));
        try elemSlice4aExpectShape(out, &.{ O, A, I });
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
        try elemSlice4aExpectShape(out_sc, &.{ O, A, I });
        var ref_sc = dst_h;
        for (0..O) |o| for (0..I) |inn| for (0..K) |k| {
            const i_off = (o * K + k) * I + inn;
            const ax = elemSlice4aRefIdxU32(idx_u32[i_off], A);
            ref_sc[(o * A + ax) * I + inn] += sc;
        };
        try std.testing.expectEqualSlices(f32, &ref_sc, try elemSlice4aEvalAndRead(f32, out_sc, O * A * I));
    }

    // 2. qs_scatter_add_bf16: lane (0,0) collides 3x on ax=2 starting at 256.0 with updates
    //    (0.75, 0.75, -1.5) -> forward per-step bf16 gives 256+0.75->256, 256+0.75->256,
    //    256-1.5->254.0, whereas reverse gives 256-1.5->254, 254+0.75->255, 255+0.75->256.0
    //    (kills reverse-order and f32-defer-round mutants).
    {
        var dst_h: [O * A * I]u16 = undefined;
        for (&dst_h, 0..) |*v, idx| v.* = qs.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(idx)) - 10)) * 0.5);
        dst_h[(0 * A + 2) * I + 0] = qs.f32ToBf16(256.0);
        var vals_h: [O * K * I]u16 = undefined;
        for (&vals_h, 0..) |*v, idx| v.* = qs.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((idx * 5 + 1) % 13)) - 6)) * 0.25);
        vals_h[(0 * K + 0) * I + 0] = qs.f32ToBf16(0.75);
        vals_h[(0 * K + 1) * I + 0] = qs.f32ToBf16(0.75);
        vals_h[(0 * K + 2) * I + 0] = qs.f32ToBf16(-1.5);
        const sc_bf: u16 = qs.f32ToBf16(1.375);

        const dst = m.mlx_array_new_data(@ptrCast(&dst_h), &dst_sh, 3, .bfloat16);
        defer _ = m.mlx_array_free(dst);
        const vals = m.mlx_array_new_data(@ptrCast(&vals_h), &idx_sh, 3, .bfloat16);
        defer _ = m.mlx_array_free(vals);
        const scalar = m.mlx_array_new_data(@ptrCast(&sc_bf), null, 0, .bfloat16);
        defer _ = m.mlx_array_free(scalar);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_scatter_add_axis(&out, dst, idx_i_arr, vals, 1, s));
        try elemSlice4aExpectShape(out, &.{ O, A, I });
        var ref = dst_h;
        for (0..O) |o| for (0..I) |inn| for (0..K) |k| {
            const i_off = (o * K + k) * I + inn;
            const ax = elemSlice4aRefIdxI32(idx_i32[i_off], A);
            const o_off = (o * A + ax) * I + inn;
            ref[o_off] = qs.f32ToBf16(qs.bf16ToF32(ref[o_off]) + qs.bf16ToF32(vals_h[i_off]));
        };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try std.testing.expectEqual(O * A * I, m.mlx_array_size(out));
        try std.testing.expectEqualSlices(u16, &ref, m.mlx_array_data_bfloat16(out).?[0 .. O * A * I]);

        var out_sc = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_sc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_scatter_add_axis(&out_sc, dst, idx_u_arr, scalar, 1, s));
        try elemSlice4aExpectShape(out_sc, &.{ O, A, I });
        var ref_sc = dst_h;
        for (0..O) |o| for (0..I) |inn| for (0..K) |k| {
            const i_off = (o * K + k) * I + inn;
            const ax = elemSlice4aRefIdxU32(idx_u32[i_off], A);
            const o_off = (o * A + ax) * I + inn;
            ref_sc[o_off] = qs.f32ToBf16(qs.bf16ToF32(ref_sc[o_off]) + qs.bf16ToF32(sc_bf));
        };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_sc));
        try std.testing.expectEqual(O * A * I, m.mlx_array_size(out_sc));
        try std.testing.expectEqualSlices(u16, &ref_sc, m.mlx_array_data_bfloat16(out_sc).?[0 .. O * A * I]);
    }

    // 3. qs_scatter_add_i32 (signed negative + positive collisions, tensor + scalar)
    {
        var dst_h: [O * A * I]i32 = undefined;
        for (&dst_h, 0..) |*v, idx| v.* = -500 + @as(i32, @intCast(idx * 37));
        var vals_h: [O * K * I]i32 = undefined;
        for (&vals_h, 0..) |*v, idx| v.* = -90 + @as(i32, @intCast((idx * 29 + 5) % 181));
        const sc: i32 = -13;

        const dst = m.mlx_array_new_data(@ptrCast(&dst_h), &dst_sh, 3, .int32);
        defer _ = m.mlx_array_free(dst);
        const vals = m.mlx_array_new_data(@ptrCast(&vals_h), &idx_sh, 3, .int32);
        defer _ = m.mlx_array_free(vals);
        const scalar = m.mlx_array_new_data(@ptrCast(&sc), null, 0, .int32);
        defer _ = m.mlx_array_free(scalar);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_scatter_add_axis(&out, dst, idx_i_arr, vals, 1, s));
        try elemSlice4aExpectShape(out, &.{ O, A, I });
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
        try elemSlice4aExpectShape(out_sc, &.{ O, A, I });
        var ref_sc = dst_h;
        for (0..O) |o| for (0..I) |inn| for (0..K) |k| {
            const i_off = (o * K + k) * I + inn;
            const ax = elemSlice4aRefIdxU32(idx_u32[i_off], A);
            ref_sc[(o * A + ax) * I + inn] +%= sc;
        };
        try std.testing.expectEqualSlices(i32, &ref_sc, try elemSlice4aEvalAndRead(i32, out_sc, O * A * I));
    }
}

test "gpu: qsWideReserve, qsSliceUpdateDonate, and qsArrayFromHostMmap axis-0 stack (small + >=1 MiB exact)" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    // 1. Wide reserve: arm 2x 2 MiB slabs, survive mlx_clear_cache, observe hits, unified active
    // bytes across arm / free while armed / disarm / live-across-disarm-and-rearm, and in-flight
    // GPU reuse safety.
    var act_pre_arm: usize = 0;
    _ = m.mlx_get_active_memory(&act_pre_arm);

    const sizes = [_]usize{ 2 * 1024 * 1024, 2 * 1024 * 1024 };
    try std.testing.expectEqual(@as(c_int, 0), m.qsWideReserve(1024 * 1024, &sizes, sizes.len));
    defer _ = m.qsWideReserve(0, null, 0);

    _ = m.mlx_clear_cache();
    var stats: [7]usize = @splat(0);
    m.qsWideReserveStats(&stats, stats.len);
    try std.testing.expectEqual(@as(usize, 1024 * 1024), stats[0]);
    try std.testing.expectEqual(@as(usize, 2), stats[1]);
    try std.testing.expect(stats[2] >= 4 * 1024 * 1024);
    try std.testing.expectEqual(stats[2], stats[3]);

    const big_sh = [_]c_int{ 512 * 1024 }; // 2 MiB f32
    var act_armed: usize = 0;
    _ = m.mlx_get_active_memory(&act_armed);
    try std.testing.expectEqual(act_pre_arm + stats[2], act_armed);
    var u_arr = m.mlx_array_new();
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&u_arr, &big_sh, 1, .float32, gs));
    var act_during: usize = 0;
    _ = m.mlx_get_active_memory(&act_during);
    try std.testing.expectEqual(act_armed, act_during);
    m.qsWideReserveStats(&stats, stats.len);
    try std.testing.expectEqual(@as(usize, 1), stats[4]); // hits == 1
    _ = m.mlx_array_free(u_arr);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    m.qsWideReserveStats(&stats, stats.len);
    try std.testing.expectEqual(stats[2], stats[3]);
    // M1: freeing a wide array while armed must keep active memory unchanged (not double-free).
    var act_after_free: usize = 0;
    _ = m.mlx_get_active_memory(&act_after_free);
    try std.testing.expectEqual(act_armed, act_after_free);

    // M3: disarming releases all idle wide slabs from active memory back to pre-arm value.
    try std.testing.expectEqual(@as(c_int, 0), m.qsWideReserve(0, null, 0));
    var act_after_disarm: usize = 0;
    _ = m.mlx_get_active_memory(&act_after_disarm);
    try std.testing.expectEqual(act_pre_arm, act_after_disarm);

    // M2: wide array kept live across disarm and re-arm must still free its bytes when dropped.
    try std.testing.expectEqual(@as(c_int, 0), m.qsWideReserve(1024 * 1024, &sizes, sizes.len));
    var u_live = m.mlx_array_new();
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&u_live, &big_sh, 1, .float32, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    try std.testing.expectEqual(@as(c_int, 0), m.qsWideReserve(0, null, 0));
    var act_disarm_live: usize = 0;
    _ = m.mlx_get_active_memory(&act_disarm_live);
    try std.testing.expectEqual(act_pre_arm + 2 * 1024 * 1024, act_disarm_live);
    try std.testing.expectEqual(@as(c_int, 0), m.qsWideReserve(1024 * 1024, &sizes, sizes.len));
    m.qsWideReserveStats(&stats, stats.len);
    _ = m.mlx_array_free(u_live);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    var act_after_stale_free: usize = 0;
    _ = m.mlx_get_active_memory(&act_after_stale_free);
    try std.testing.expectEqual(act_pre_arm + stats[2], act_after_stale_free);
    try std.testing.expectEqual(@as(c_int, 0), m.qsWideReserve(0, null, 0));

    // M8: wide slab with an in-flight GPU write must NOT be reused by a host-idle acquisition.
    const small_wide = [_]usize{32 * 1024};
    try std.testing.expectEqual(@as(c_int, 0), m.qsWideReserve(16 * 1024, &small_wide, small_wide.len));
    const sw_sh = [_]c_int{8192}; // 32 KiB f32
    var w_busy = m.mlx_array_new();
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&w_busy, &sw_sh, 1, .float32, gs));
    const busy_ptr = m.arrayTensorForTest(w_busy).?.mtl_buf.?;
    // Free while GPU zero-fill is still open/in-flight (no synchronize yet).
    _ = m.mlx_array_free(w_busy);
    const host_fill = try std.testing.allocator.alloc(f32, 8192);
    defer std.testing.allocator.free(host_fill);
    @memset(host_fill, 42.0);
    // 32 KiB < 64 KiB routes through allocHostBox -> acquireIdle -> tryAcquireWideLocked(.idle).
    const w_host = m.mlx_array_new_data(host_fill.ptr, &sw_sh, 1, .float32);
    defer _ = m.mlx_array_free(w_host);
    try std.testing.expect(busy_ptr != m.arrayTensorForTest(w_host).?.mtl_buf.?);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const wh_ptr = m.mlx_array_data_float32(w_host).?;
    try std.testing.expectApproxEqAbs(@as(f32, 42.0), wh_ptr[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 42.0), wh_ptr[8191], 1e-5);
    try std.testing.expectEqual(@as(c_int, 0), m.qsWideReserve(0, null, 0));

    // 2. qsSliceUpdateDonate: sole-owner donates in place; aliased clone or aliased update falls back to COW.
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

    const orig_ptr = m.arrayTensorForTest(dst).?.mtl_buf.?;
    var donated = m.mlx_array_new();
    defer _ = m.mlx_array_free(donated);
    try std.testing.expectEqual(@as(c_int, 0), m.qsSliceUpdateDonate(&donated, dst, patch, &st0, 1, &sp4, 1, &str1, 1, gs));
    try std.testing.expectEqual(orig_ptr, m.arrayTensorForTest(donated).?.mtl_buf.?);

    const patch2_vals = [_]f32{ 7.0, 7.0, 7.0, 7.0 };
    const patch2 = m.mlx_array_new_data(&patch2_vals, &patch_sh, 1, .float32);
    defer _ = m.mlx_array_free(patch2);
    var cow_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(cow_out);
    try std.testing.expectEqual(@as(c_int, 0), m.qsSliceUpdateDonate(&cow_out, dst, patch2, &st0, 1, &sp4, 1, &str1, 1, gs));
    try std.testing.expect(orig_ptr != m.arrayTensorForTest(cow_out).?.mtl_buf.?);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    try std.testing.expectApproxEqAbs(@as(f32, 9.0), m.mlx_array_data_float32(donated).?[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 7.0), m.mlx_array_data_float32(cow_out).?[0], 1e-5);

    // M6: alias check in qsSliceUpdateDonate on a PROVEN `.pooled_buf` source (2048 f32 = 8 KiB,
    // above tiny_const and below 64 KiB exact-alloc). First verify a non-aliasing sole-owner donate
    // reuses `alias_orig_ptr` in place (proving the source reaches the donate path), drop that
    // handle to restore `refCount == 1`, then verify both self-alias (`update == src`) and
    // slice-view alias (`update = mlx_slice(src, ...)`) COW to a fresh buffer matching `mlx_slice_update`.
    var alias_vals: [N]f32 = undefined;
    for (&alias_vals, 0..) |*v, i| v.* = @floatFromInt(i);
    const alias_src = m.mlx_array_new_data(&alias_vals, &sh, 1, .float32);
    defer _ = m.mlx_array_free(alias_src);
    const alias_orig_ptr = m.arrayTensorForTest(alias_src).?.mtl_buf.?;
    {
        var probe_donated = m.mlx_array_new();
        defer _ = m.mlx_array_free(probe_donated);
        try std.testing.expectEqual(@as(c_int, 0), m.qsSliceUpdateDonate(&probe_donated, alias_src, patch, &st0, 1, &sp4, 1, &str1, 1, gs));
        // Proves `alias_src` is `.pooled_buf` and passes every donate gate when not aliased.
        try std.testing.expectEqual(alias_orig_ptr, m.arrayTensorForTest(probe_donated).?.mtl_buf.?);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    }
    const st_all = [_]c_int{0};
    const sp_all = [_]c_int{@intCast(N)};
    var self_alias_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(self_alias_out);
    try std.testing.expectEqual(@as(c_int, 0), m.qsSliceUpdateDonate(&self_alias_out, alias_src, alias_src, &st_all, 1, &sp_all, 1, &str1, 1, gs));
    try std.testing.expect(alias_orig_ptr != m.arrayTensorForTest(self_alias_out).?.mtl_buf.?);
    var ref_self_alias = m.mlx_array_new();
    defer _ = m.mlx_array_free(ref_self_alias);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&ref_self_alias, alias_src, alias_src, &st_all, 1, &sp_all, 1, &str1, 1, gs));

    const sp8 = [_]c_int{8};
    const st4 = [_]c_int{4};
    const sp12 = [_]c_int{12};
    var alias_view = m.mlx_array_new();
    defer _ = m.mlx_array_free(alias_view);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&alias_view, alias_src, &st0, 1, &sp8, 1, &str1, 1, gs));
    var view_alias_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(view_alias_out);
    try std.testing.expectEqual(@as(c_int, 0), m.qsSliceUpdateDonate(&view_alias_out, alias_src, alias_view, &st4, 1, &sp12, 1, &str1, 1, gs));
    try std.testing.expect(alias_orig_ptr != m.arrayTensorForTest(view_alias_out).?.mtl_buf.?);
    var ref_view_alias = m.mlx_array_new();
    defer _ = m.mlx_array_free(ref_view_alias);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&ref_view_alias, alias_src, alias_view, &st4, 1, &sp12, 1, &str1, 1, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    try std.testing.expectEqualSlices(f32, m.mlx_array_data_float32(ref_self_alias).?[0..N], m.mlx_array_data_float32(self_alias_out).?[0..N]);
    try std.testing.expectEqualSlices(f32, m.mlx_array_data_float32(ref_view_alias).?[0..N], m.mlx_array_data_float32(view_alias_out).?[0..N]);

    // 3a. Small `qsArrayFromHostMmap` + `mlx_stack_axis(axis=0)`.
    var h0 = [_]f32{ 1, 2, 3, 4 };
    var h1 = [_]f32{ 5, 6, 7, 8 };
    const hsh = [_]c_int{4};
    const hm0 = m.qsArrayFromHostMmap(&h0, &hsh, 1, .float32, null, null);
    defer _ = m.mlx_array_free(hm0);
    const hm1 = m.qsArrayFromHostMmap(&h1, &hsh, 1, .float32, null, null);
    defer _ = m.mlx_array_free(hm1);
    const hv = m.mlx_vector_array_new_data(&[_]m.mlx_array{ hm0, hm1 }, 2);
    defer _ = m.mlx_vector_array_free(hv);
    var stacked = m.mlx_array_new();
    defer _ = m.mlx_array_free(stacked);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_stack_axis(&stacked, hv, 0, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(stacked));
    const sp = m.mlx_array_data_float32(stacked).?;
    for ([_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 }, 0..) |want, i| {
        try std.testing.expectEqual(want, sp[i]);
    }

    // 3b. Large (>= 2 MiB) `qsArrayFromHostMmap` + `mlx_stack_axis(axis=0)` exercises `allocExactHostBox`.
    const part_n: usize = 256 * 1024; // 1 MiB per part -> 2 MiB total
    const big0 = try std.testing.allocator.alloc(f32, part_n);
    defer std.testing.allocator.free(big0);
    const big1 = try std.testing.allocator.alloc(f32, part_n);
    defer std.testing.allocator.free(big1);
    for (big0, 0..) |*v, i| v.* = @floatFromInt(i & 1023);
    for (big1, 0..) |*v, i| v.* = @floatFromInt((i & 1023) + 2000);
    const bsh = [_]c_int{@intCast(part_n)};
    const bhm0 = m.qsArrayFromHostMmap(big0.ptr, &bsh, 1, .float32, null, null);
    defer _ = m.mlx_array_free(bhm0);
    const bhm1 = m.qsArrayFromHostMmap(big1.ptr, &bsh, 1, .float32, null, null);
    defer _ = m.mlx_array_free(bhm1);
    const bhv = m.mlx_vector_array_new_data(&[_]m.mlx_array{ bhm0, bhm1 }, 2);
    defer _ = m.mlx_vector_array_free(bhv);
    var bstacked = m.mlx_array_new();
    defer _ = m.mlx_array_free(bstacked);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_stack_axis(&bstacked, bhv, 0, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(bstacked));
    const bsp = m.mlx_array_data_float32(bstacked).?;
    try std.testing.expectEqual(big0[0], bsp[0]);
    try std.testing.expectEqual(big0[part_n - 1], bsp[part_n - 1]);
    try std.testing.expectEqual(big1[0], bsp[part_n]);
    try std.testing.expectEqual(big1[part_n - 1], bsp[2 * part_n - 1]);

    // 3c. Static weight fusion via `mlx_concatenate_axis`: two 135 KiB exact/unpooled arrays
    // concatenate into an exact 270 KiB buffer (not rounded up to the 384 KiB SlabPool class).
    const w_part_bytes: usize = 135 * 1024;
    const w0_host = try std.testing.allocator.alloc(u8, w_part_bytes);
    defer std.testing.allocator.free(w0_host);
    const w1_host = try std.testing.allocator.alloc(u8, w_part_bytes);
    defer std.testing.allocator.free(w1_host);
    @memset(w0_host, 0x11);
    @memset(w1_host, 0x22);
    const wsh = [_]c_int{ 135, 1024 };
    const w0 = m.mlx_array_new_data(w0_host.ptr, &wsh, 2, .uint8);
    defer _ = m.mlx_array_free(w0);
    const w1 = m.mlx_array_new_data(w1_host.ptr, &wsh, 2, .uint8);
    defer _ = m.mlx_array_free(w1);
    var active_before: usize = 0;
    _ = m.mlx_get_active_memory(&active_before);
    const wvec = m.mlx_vector_array_new_data(&[_]m.mlx_array{ w0, w1 }, 2);
    defer _ = m.mlx_vector_array_free(wvec);
    var wcat = m.mlx_array_new();
    defer _ = m.mlx_array_free(wcat);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&wcat, wvec, 0, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(wcat));
    var active_after: usize = 0;
    _ = m.mlx_get_active_memory(&active_after);
    // Exact unpooled allocation adds 270 KiB (276,480 B), strictly below the 384 KiB SlabPool class.
    try std.testing.expectEqual(@as(usize, 2 * w_part_bytes), active_after - active_before);
    const cp = m.mlx_array_data_uint8(wcat).?;
    try std.testing.expectEqual(@as(u8, 0x11), cp[0]);
    try std.testing.expectEqual(@as(u8, 0x11), cp[w_part_bytes - 1]);
    try std.testing.expectEqual(@as(u8, 0x22), cp[w_part_bytes]);
    try std.testing.expectEqual(@as(u8, 0x22), cp[2 * w_part_bytes - 1]);

    // 3c-guards: verify all guards on exact-alloc routing:
    // (i) Inside an arena-backed session (`tls_session != null`), BOTH `mlx_array_new_data >= 64 KiB`
    // and `mlx_concatenate_axis` on exact inputs must allocate from the session arena, not exact buffers.
    {
        const ctx = try m.getContext();
        var arena = try ctx.createArena(1024 * 1024);
        defer arena.deinit();
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var rec_enc: qs.Encoder = .{ .vt = ctx.dev.vt, .raw = null };
        try rec_enc.attachRecorder(&graph);
        var sess: m.ActiveSession = .{ .ctx = ctx, .arena = &arena, .enc = &rec_enc, .record_only = true };
        const prev = m.beginSession(&sess);
        var wcat_sess = m.mlx_array_new();
        defer _ = m.mlx_array_free(wcat_sess);
        {
            defer m.endSession(prev);
            const w_in_sess = m.mlx_array_new_data(w0_host.ptr, &wsh, 2, .uint8);
            defer _ = m.mlx_array_free(w_in_sess);
            try std.testing.expectEqual(arena.buf.raw, m.arrayTensorForTest(w_in_sess).?.mtl_buf.?);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&wcat_sess, wvec, 0, gs));
            try std.testing.expectEqual(arena.buf.raw, m.arrayTensorForTest(wcat_sess).?.mtl_buf.?);
        }
        rec_enc.end();
    }
    // (ii) Pooled GPU-op inputs (2x 50 KiB -> 100 KiB >= 64 KiB) must NOT take the exact path;
    // their concat output must allocate from the 128 KiB SlabPool class, not exact 100 KiB.
    {
        const psh = [_]c_int{ 50, 1024 }; // 50 KiB uint8 -> 64 KiB pooled class
        var p0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(p0);
        var p1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(p1);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&p0, &psh, 2, .uint8, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&p1, &psh, 2, .uint8, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        var p_act_before: usize = 0;
        _ = m.mlx_get_active_memory(&p_act_before);
        const pvec = m.mlx_vector_array_new_data(&[_]m.mlx_array{ p0, p1 }, 2);
        defer _ = m.mlx_vector_array_free(pvec);
        var pcat = m.mlx_array_new();
        defer _ = m.mlx_array_free(pcat);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&pcat, pvec, 0, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(pcat));
        var p_act_after: usize = 0;
        _ = m.mlx_get_active_memory(&p_act_after);
        // 100 KiB rounds up to the 128 KiB SlabPool class (strictly != exact 100 KiB).
        try std.testing.expectEqual(@as(usize, 128 * 1024), p_act_after - p_act_before);
    }
    // (iii) Mixed exact + `.tiny_const` input (135 KiB + 16 B -> 138,256 B) must NOT take the
    // exact path (kills `else => true` on non-exact storage kinds); allocates from 192 KiB class.
    {
        const w1d_sh = [_]c_int{@intCast(w_part_bytes)};
        const w0_1d = m.mlx_array_new_data(w0_host.ptr, &w1d_sh, 1, .uint8);
        defer _ = m.mlx_array_free(w0_1d);
        const tiny_bytes: [16]u8 = @splat(0x33);
        const tiny_sh = [_]c_int{16};
        const tiny_1d = m.mlx_array_new_data(&tiny_bytes, &tiny_sh, 1, .uint8);
        defer _ = m.mlx_array_free(tiny_1d);
        var t_act_before: usize = 0;
        _ = m.mlx_get_active_memory(&t_act_before);
        const tvec = m.mlx_vector_array_new_data(&[_]m.mlx_array{ w0_1d, tiny_1d }, 2);
        defer _ = m.mlx_vector_array_free(tvec);
        var tcat = m.mlx_array_new();
        defer _ = m.mlx_array_free(tcat);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&tcat, tvec, 0, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(tcat));
        var t_act_after: usize = 0;
        _ = m.mlx_get_active_memory(&t_act_after);
        try std.testing.expectEqual(@as(usize, 192 * 1024), t_act_after - t_act_before);
    }

    // 3d. M7: `mlx_stack_axis` fast-path guard must NOT trigger for GPU-resident arrays written by
    // an unflushed GPU op, nor for mixed host-mmap + GPU inputs (host-mmap fails cleanly on GPU path).
    const g_a = m.mlx_array_new_data(&[_]f32{ 1, 2, 3, 4 }, &hsh, 1, .float32);
    defer _ = m.mlx_array_free(g_a);
    const g_b = m.mlx_array_new_data(&[_]f32{ 10, 20, 30, 40 }, &hsh, 1, .float32);
    defer _ = m.mlx_array_free(g_b);
    var g_sum0 = m.mlx_array_new();
    defer _ = m.mlx_array_free(g_sum0);
    var g_sum1 = m.mlx_array_new();
    defer _ = m.mlx_array_free(g_sum1);
    // Encode GPU adds without synchronizing before stacking: CPU fast-path memcpy would read stale bytes.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&g_sum0, g_a, g_b, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&g_sum1, g_sum0, g_a, gs));
    const gv = m.mlx_vector_array_new_data(&[_]m.mlx_array{ g_sum0, g_sum1 }, 2);
    defer _ = m.mlx_vector_array_free(gv);
    var g_stacked = m.mlx_array_new();
    defer _ = m.mlx_array_free(g_stacked);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_stack_axis(&g_stacked, gv, 0, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(g_stacked));
    try std.testing.expectEqualSlices(f32, &[_]f32{ 11, 22, 33, 44, 12, 24, 36, 48 }, m.mlx_array_data_float32(g_stacked).?[0..8]);

    // Mixed host-mmap + GPU-resident input must bypass the fast path and reject host-mmap on the GPU path.
    const mix_v = m.mlx_vector_array_new_data(&[_]m.mlx_array{ hm0, g_sum0 }, 2);
    defer _ = m.mlx_vector_array_free(mix_v);
    var mix_stacked = m.mlx_array_new();
    defer _ = m.mlx_array_free(mix_stacked);
    try std.testing.expect(m.mlx_stack_axis(&mix_stacked, mix_v, 0, gs) != 0);
}

test "gpu: Option 0 host-writable staging (mlx_empty + mlx_array_data_raw parallel scatter, warm reuse, R1 active memory)" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    const N: usize = 16384; // 64 KiB f32 tensor
    const sh = [_]c_int{@intCast(N)};

    // Keep an in-flight Metal workload touching a same-size pooled tensor.
    const ones_data = try std.testing.allocator.alloc(f32, N);
    defer std.testing.allocator.free(ones_data);
    @memset(ones_data, 2.0);
    const a = m.mlx_array_new_data(ones_data.ptr, &sh, 1, .float32);
    defer _ = m.mlx_array_free(a);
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
    const host = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const x = m.mlx_array_new_data(&host, &[_]c_int{ 2, 3 }, 2, .float32);
    defer _ = m.mlx_array_free(x);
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

    const y = m.mlx_array_new_data(&host, &[_]c_int{ 1, 2, 1, 3 }, 4, .float32);
    defer _ = m.mlx_array_free(y);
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
    const scalar = m.mlx_array_new_data(&host, null, 0, .float32);
    defer _ = m.mlx_array_free(scalar);
    try std.testing.expect(m.mlx_squeeze_axis(&out, scalar, 0, s) != 0);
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
    const host = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const col = m.mlx_array_new_data(&host, &[_]c_int{ 2, 1 }, 2, .float32);
    defer _ = m.mlx_array_free(col);
    const row = m.mlx_array_new_data(&host, &[_]c_int{ 1, 3 }, 2, .float32);
    defer _ = m.mlx_array_free(row);
    const wide = m.mlx_array_new_data(&host, &[_]c_int{ 2, 3 }, 2, .float32);
    defer _ = m.mlx_array_free(wide);
    const four = m.mlx_array_new_data(&host, &[_]c_int{4}, 1, .float32);
    defer _ = m.mlx_array_free(four);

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
}

test "gpu: mlx_array_tostring prints as stock's formatter does and refuses an empty handle" {
    const m = qs.mlx;
    var text = m.mlx_string_new();
    defer _ = m.mlx_string_free(text);
    const ints = [_]i32{ 1, -2, 30, 4 };
    const x = m.mlx_array_new_data(&ints, &[_]c_int{ 2, 2 }, 2, .int32);
    defer _ = m.mlx_array_free(x);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_tostring(&text, x));
    try std.testing.expectEqualStrings("array([[1, -2],\n       [30, 4]], dtype=int32)", std.mem.span(m.mlx_string_data(text)));
    const flag = [_]bool{true};
    const b = m.mlx_array_new_data(&flag, null, 0, .bool_);
    defer _ = m.mlx_array_free(b);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_tostring(&text, b));
    try std.testing.expectEqualStrings("array(true, dtype=bool)", std.mem.span(m.mlx_string_data(text)));
    const empty = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty);
    try std.testing.expect(m.mlx_array_tostring(&text, empty) != 0);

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

    const a_vals = [_]i32{42};
    const a_sh = [_]c_int{1};
    const a_arr = m.mlx_array_new_data(&a_vals, &a_sh, 1, .int32);
    defer _ = m.mlx_array_free(a_arr);

    const b_vals = [_]i32{ 10, -20 };
    const b_sh = [_]c_int{2};
    const b_arr = m.mlx_array_new_data(&b_vals, &b_sh, 1, .int32);
    defer _ = m.mlx_array_free(b_arr);

    const m_vals = [_]f32{9.5};
    const m_sh = [_]c_int{1};
    const m_arr = m.mlx_array_new_data(&m_vals, &m_sh, 1, .float32);
    defer _ = m.mlx_array_free(m_arr);

    const z_vals = [_]f32{ 1.25, -2.5, 3.75, 4.0, 5.5, -6.25 };
    const z_sh_arr = [_]c_int{ 2, 3 };
    const z_arr_data = m.mlx_array_new_data(&z_vals, &z_sh_arr, 2, .float32);
    defer _ = m.mlx_array_free(z_arr_data);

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
        const c_arr = m.mlx_array_new_data(&c_vals, &[_]c_int{2}, 1, .float32);
        defer _ = m.mlx_array_free(c_arr);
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
}

test "gpu: #1059 PR A managed_payload active memory matches safetensors bytes and releases on drop" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // Build a multi-tensor .safetensors shard with:
    //   - `a`: 64 KiB (4 OS pages) — interior pages exist regardless of header offset
    //   - `b`: 48 KiB (3 OS pages) — adjacent multi-page sibling in the same shard
    //   - `c`: 128 B — small sibling sharing a boundary page with `a`/`b`
    const a_bytes: usize = 64 * 1024;
    const b_bytes: usize = 48 * 1024;
    const c_bytes: usize = 128;

    const a_host = try std.testing.allocator.alloc(u8, a_bytes);
    defer std.testing.allocator.free(a_host);
    const b_host = try std.testing.allocator.alloc(u8, b_bytes);
    defer std.testing.allocator.free(b_host);
    var c_host: [c_bytes]u8 = undefined;
    for (a_host, 0..) |*v, i| v.* = @truncate((i *% 31) +% 7);
    for (b_host, 0..) |*v, i| v.* = @truncate((i *% 17) +% 53);
    for (&c_host, 0..) |*v, i| v.* = @truncate((i *% 13) +% 97);

    const a_src = m.mlx_array_new_data(a_host.ptr, &[_]c_int{@intCast(a_bytes)}, 1, .uint8);
    defer _ = m.mlx_array_free(a_src);
    const b_src = m.mlx_array_new_data(b_host.ptr, &[_]c_int{@intCast(b_bytes)}, 1, .uint8);
    defer _ = m.mlx_array_free(b_src);
    const c_src = m.mlx_array_new_data(&c_host, &[_]c_int{@intCast(c_bytes)}, 1, .uint8);
    defer _ = m.mlx_array_free(c_src);

    const smap = m.mlx_map_string_to_array_new();
    defer _ = m.mlx_map_string_to_array_free(smap);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(smap, "a", a_src));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(smap, "b", b_src));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(smap, "c", c_src));
    const meta = m.mlx_map_string_to_string_new();
    defer _ = m.mlx_map_string_to_string_free(meta);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_string_insert(meta, "format", "pt"));

    const path_z = try std.fmt.allocPrintSentinel(std.testing.allocator, ".zig-cache/tmp/{s}/shard.safetensors", .{&tmp.sub_path}, 0);
    defer std.testing.allocator.free(path_z);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_save_safetensors(path_z.ptr, smap, meta));

    // Map the saved safetensors shard read-only (`mmap(PROT_READ, MAP_PRIVATE)`) under a
    // refcounted owner mirroring `LoadMapping` (one ref per live managed array).
    const ShardOwner = struct {
        sf: qs.weights.SafetensorsFile,
        refs: std.atomic.Value(usize) = .init(1),
        unmapped: std.atomic.Value(bool) = .init(false),

        fn retain(self: *@This()) void {
            _ = self.refs.fetchAdd(1, .monotonic);
        }
        fn release(self: *@This()) void {
            if (self.refs.fetchSub(1, .acq_rel) != 1) return;
            self.sf.deinit(null);
            self.unmapped.store(true, .release);
        }
        fn dtor(ctx: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(ctx orelse return));
            self.release();
        }
    };

    var owner: ShardOwner = .{
        .sf = try qs.weights.SafetensorsFile.openHostReadOnly(std.testing.allocator, path_z),
    };
    defer if (!owner.unmapped.load(.acquire)) owner.sf.deinit(null);

    const a_slice = owner.sf.getBytes("a") orelse return error.TestUnexpectedResult;
    const b_slice = owner.sf.getBytes("b") orelse return error.TestUnexpectedResult;
    const c_slice = owner.sf.getBytes("c") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(a_bytes, a_slice.len);
    try std.testing.expectEqual(b_bytes, b_slice.len);
    try std.testing.expectEqual(c_bytes, c_slice.len);

    var active_before: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&active_before));

    owner.retain();
    const arr_a = m.mlx_array_new_data_managed_payload(@ptrCast(@constCast(a_slice.ptr)), &[_]c_int{@intCast(a_bytes)}, 1, .uint8, &owner, ShardOwner.dtor);
    try std.testing.expect(arr_a.ctx != null);
    owner.retain();
    const arr_b = m.mlx_array_new_data_managed_payload(@ptrCast(@constCast(b_slice.ptr)), &[_]c_int{@intCast(b_bytes)}, 1, .uint8, &owner, ShardOwner.dtor);
    try std.testing.expect(arr_b.ctx != null);
    owner.retain();
    const arr_c = m.mlx_array_new_data_managed_payload(@ptrCast(@constCast(c_slice.ptr)), &[_]c_int{@intCast(c_bytes)}, 1, .uint8, &owner, ShardOwner.dtor);
    try std.testing.expect(arr_c.ctx != null);
    // Drop loader's initial ref: 3 managed arrays now own the mapping.
    owner.release();
    try std.testing.expectEqual(@as(usize, 3), owner.refs.load(.acquire));

    // 1. Active memory after loading all 3 safetensors arrays must equal the exact tensor byte
    //    sum (matching stock MLX 0.33.0's active_memory accounting for loaded weights).
    const total_bytes = a_bytes + b_bytes + c_bytes;
    var active_loaded: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&active_loaded));
    try std.testing.expectEqual(active_before + total_bytes, active_loaded);

    // 2. Creating a `.view_of` slice of `arr_a` must NOT double-count active memory, and freeing
    //    `arr_a` while the view is still alive must keep both the mapping ref and active bytes live.
    var view_a = m.mlx_array_new();
    const starts = [_]c_int{16};
    const stops = [_]c_int{272};
    const strides = [_]c_int{1};
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&view_a, arr_a, &starts, 1, &stops, 1, &strides, 1, gs));
    var active_with_view: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&active_with_view));
    try std.testing.expectEqual(active_loaded, active_with_view);

    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_free(arr_a));
    try std.testing.expectEqual(@as(usize, 3), owner.refs.load(.acquire));
    var active_after_root_drop: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&active_after_root_drop));
    try std.testing.expectEqual(active_loaded, active_after_root_drop);
    try std.testing.expectEqualSlices(u8, a_host[16..272], m.mlx_array_data_uint8(view_a).?[0..256]);

    // 3. Dropping the last view of `arr_a` runs `ArrayBox.dropHold`: decrements active memory by
    //    exactly `a_bytes`, drops `owner.refs` to 2 (shard stays mapped), and leaves sibling
    //    tensors `b` and `c` readable with identical bits on CPU + GPU.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_free(view_a));
    try std.testing.expectEqual(@as(usize, 2), owner.refs.load(.acquire));
    try std.testing.expect(!owner.unmapped.load(.acquire));
    var active_after_a: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&active_after_a));
    try std.testing.expectEqual(active_before + b_bytes + c_bytes, active_after_a);

    try std.testing.expectEqualSlices(u8, b_host, m.mlx_array_data_uint8(arr_b).?[0..b_bytes]);
    try std.testing.expectEqualSlices(u8, &c_host, m.mlx_array_data_uint8(arr_c).?[0..c_bytes]);

    // Verify GPU reads of siblings `b` and `c` remain bit-exact after `a`'s interior madvise.
    {
        var b_copy = m.mlx_array_new();
        defer _ = m.mlx_array_free(b_copy);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&b_copy, arr_b, gs));
        var c_copy = m.mlx_array_new();
        defer _ = m.mlx_array_free(c_copy);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&c_copy, arr_c, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        try std.testing.expectEqualSlices(u8, b_host, m.mlx_array_data_uint8(b_copy).?[0..b_bytes]);
        try std.testing.expectEqualSlices(u8, &c_host, m.mlx_array_data_uint8(c_copy).?[0..c_bytes]);
    }

    // 4. Drop small sibling `c`: active memory drops by `c_bytes` and `b` stays intact.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_free(arr_c));
    try std.testing.expectEqual(@as(usize, 1), owner.refs.load(.acquire));
    var active_after_c: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&active_after_c));
    try std.testing.expectEqual(active_before + b_bytes, active_after_c);
    try std.testing.expectEqualSlices(u8, b_host, m.mlx_array_data_uint8(arr_b).?[0..b_bytes]);

    // 5. Free `arr_b` while a GPU copy from `arr_b` is in flight: active memory and mapping ref
    //    drop cleanly on completion and `b_inflight` gets bit-exact bytes.
    var b_inflight = m.mlx_array_new();
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&b_inflight, arr_b, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_free(arr_b));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    try std.testing.expectEqual(@as(usize, 0), owner.refs.load(.acquire));
    try std.testing.expect(owner.unmapped.load(.acquire));
    try std.testing.expectEqualSlices(u8, b_host, m.mlx_array_data_uint8(b_inflight).?[0..b_bytes]);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_free(b_inflight));
    var active_after_all: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&active_after_all));
    try std.testing.expectEqual(active_before, active_after_all);

    // 6. Borrowed `.managed_payload` (`dtor == null`): counts active memory on create/free
    //    and leaves caller buffer untouched.
    const borrowed = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(16384), 32768);
    defer std.testing.allocator.free(borrowed);
    for (borrowed, 0..) |*v, i| v.* = @truncate(i ^ 0x5A);
    const borrow_arr = m.mlx_array_new_data_managed_payload(borrowed.ptr, &[_]c_int{32768}, 1, .uint8, null, null);
    try std.testing.expect(borrow_arr.ctx != null);
    var active_borrowed: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&active_borrowed));
    try std.testing.expectEqual(active_before + 32768, active_borrowed);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_free(borrow_arr));
    var active_post_borrow: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_active_memory(&active_post_borrow));
    try std.testing.expectEqual(active_before, active_post_borrow);
    for (borrowed, 0..) |v, i| try std.testing.expectEqual(@as(u8, @truncate(i ^ 0x5A)), v);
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
    const sd = try case.dimsAllow(.{ .B = 2, .HQ = 6, .HKV = 3, .SQ = 4, .SK = 5, .D = 32, .U = 1 }, .{ .one = &.{.U} });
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
