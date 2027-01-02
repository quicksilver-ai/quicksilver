// SPDX-License-Identifier: Apache-2.0
//! A call on weights that nobody has read yet waits until someone needs its result (#2465): memory, writes in place, failures
//! and threads. mlx_compile.zig has the test of every operation, beside its lists of them.

const std = @import("std");
const qs = @import("quicksilver");
const m = @import("quickmlx").mlx;
const support = @import("qs_test_support");

const Array = m.mlx_array;
const Vector = m.mlx_vector_array;
const WeightFiles = support.weight_files.WeightFiles;
const free = support.weight_files.free;
const mlxValues = support.test_operands.mlxValues;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const MIB = 1 << 20;
const G32: m.mlx_optional_int = .{ .value = 32, .has_value = true };
const B4: m.mlx_optional_int = .{ .value = 4, .has_value = true };

fn ok(rc: c_int) !void {
    if (rc != 0) return error.MlxCallFailed;
}

fn gpu() m.mlx_stream {
    return m.mlx_default_gpu_stream_new();
}

fn eval(a: Array) !void {
    try ok(m.mlx_array_eval(a));
}

fn activeMemory() usize {
    var n: usize = 0;
    _ = m.mlx_get_active_memory(&n);
    return n;
}

fn peakMemory() usize {
    var n: usize = 0;
    _ = m.mlx_get_peak_memory(&n);
    return n;
}

fn isUnread(a: Array) bool {
    return m.isPendingFileLoadForTest(a);
}

fn stackOf(arrays: []const Array) !Array {
    const v = m.mlx_vector_array_new_data(arrays.ptr, arrays.len);
    defer _ = m.mlx_vector_array_free(v);
    var out: Array = .{};
    try ok(m.mlx_stack_axis(&out, v, 0, gpu()));
    return out;
}

/// The element at `i` of a dense f32 array.
fn at(a: Array, i: usize) !f32 {
    try eval(a);
    return (m.mlx_array_data_float32(a) orelse return error.NoData)[i];
}

// ── What waits, and what does not ────────────────────────────────────────────

test "gpu: #2465 a stack of unread experts takes no memory until it is read, and then each expert once" {
    defer m.shutdown();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const files: WeightFiles = .{ .folder = &tmp.sub_path };
    const N = 8;
    try files.saveNumbers("f32", N, &.{ 256, 1024 }, .float32);
    try files.saveNumbers("u8", N, &.{ 256, 4096 }, .uint8);
    for ([_][]const u8{ "f32", "u8" }) |name| {
        const as_words = std.mem.eql(u8, name, "u8");
        const before = activeMemory();
        var experts: [N]Array = undefined;
        try files.load(name, &experts);
        defer free(&experts);
        if (as_words) for (&experts) |*e| {
            // As loaders for packed experts do. Where the bytes will be is known only after the read.
            var words: Array = .{};
            try ok(m.mlx_view(&words, e.*, .uint32, gpu()));
            _ = m.mlx_array_free(e.*);
            e.* = words;
        };
        const dropped = try stackOf(&experts);
        try expect(isUnread(dropped));
        _ = m.mlx_array_free(dropped);
        const stack = try stackOf(&experts);
        defer _ = m.mlx_array_free(stack);
        for (experts) |e| try expect(isUnread(e));
        try expectEqual(before, activeMemory());

        free(&experts);
        _ = m.mlx_reset_peak_memory();
        try eval(stack);
        try expectEqual(before + N * MIB, activeMemory());
        try expect(peakMemory() <= before + 2 * N * MIB);
        if (!as_words) for (0..N) |i| try expectEqual(@as(f32, @floatFromInt(i * 256 * 1024 + 7)), try at(stack, i * 256 * 1024 + 7));
    }
}

test "gpu: #2465 a zero bank takes 512 unread experts in one buffer, and can then be written in place" {
    defer m.shutdown();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const files: WeightFiles = .{ .folder = &tmp.sub_path };
    const N = 512;
    const W = 4096;
    try files.saveNumbers("rows", N, &.{ 1, W }, .float32);
    const before = activeMemory();
    var rows: [N]Array = undefined;
    try files.load("rows", &rows);
    defer free(&rows);
    var bank: Array = .{};
    defer _ = m.mlx_array_free(bank);
    try ok(m.mlx_zeros(&bank, &[_]c_int{ N, W }, 2, .float32, gpu()));
    for (rows, 0..) |row, i| {
        const r: c_int = @intCast(i);
        try ok(m.mlx_slice_update(&bank, bank, row, &[_]c_int{ r, 0 }, 2, &[_]c_int{ r + 1, W }, 2, &[_]c_int{ 1, 1 }, 2, gpu()));
    }
    try expect(isUnread(bank));
    try expectEqual(before, activeMemory());
    free(&rows);
    _ = m.mlx_reset_peak_memory();
    try eval(bank);
    const bank_bytes = N * W * 4;
    try expect(peakMemory() < before + bank_bytes + bank_bytes / 8);
    for (0..N) |i| try expectEqual(@as(f32, @floatFromInt(i * W + 3)), try at(bank, i * W + 3));
    try writeZero(bank, 2);
    try expectEqual(@as(f32, 0), try at(bank, 0));
}

test "gpu: #2465 the first forward pass on unread weights and a KV write make no waiting array" {
    defer m.shutdown();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const files: WeightFiles = .{ .folder = &tmp.sub_path };
    try files.saveNumbers("w", 2, &.{ 16, 16 }, .float32);
    try files.saveNumbers("scale", 1, &.{16}, .float32);
    var ids: [2]Array = .{ mlxValues(&.{ 3, 1, 4 }, &.{3}, .int32), mlxValues(&.{5}, &.{1}, .int32) };
    defer free(&ids);
    var made: [2]Array = @splat(.{});
    defer free(&made);
    try ok(m.mlx_zeros(&made[0], &[_]c_int{ 3, 16 }, 2, .float32, gpu()));
    try ok(m.mlx_random_normal(&made[1], &[_]c_int{ 3, 16 }, 2, .float32, 0, 1, .{}, gpu()));
    for (0..4) |kind| {
        var w: [2]Array = undefined;
        try files.load("w", &w);
        defer free(&w);
        var scale: [1]Array = undefined;
        try files.load("scale", &scale);
        defer free(&scale);
        var h: [3]Array = @splat(.{});
        defer free(&h);
        // Three token numbers, one token number, zeros, random numbers.
        try ok(if (kind < 2) m.mlx_take_axis(&h[0], w[0], ids[kind], 0, gpu()) else m.mlx_array_set(&h[0], made[kind - 2]));
        try ok(m.mlx_fast_rms_norm(&h[1], h[0], scale[0], 1e-5, gpu()));
        try expect(!isUnread(h[1]));
        try ok(m.mlx_matmul(&h[2], h[1], w[1], gpu()));
        try expect(!isUnread(h[2]));

        // A KV cache: a fill, a value that was computed, and growth by another fill.
        var cache: [3]Array = @splat(.{});
        defer free(&cache);
        try ok(m.mlx_zeros(&cache[0], &[_]c_int{ 8, 16 }, 2, .float32, gpu()));
        const rows = m.mlx_array_dim(h[2], 0);
        try ok(m.mlx_slice_update(&cache[0], cache[0], h[2], &[_]c_int{ 0, 0 }, 2, &[_]c_int{ rows, 16 }, 2, &[_]c_int{ 1, 1 }, 2, gpu()));
        try expect(!isUnread(cache[0]));
        try ok(m.mlx_zeros(&cache[1], &[_]c_int{ 8, 16 }, 2, .float32, gpu()));
        const both = m.mlx_vector_array_new_data(&cache, 2);
        defer _ = m.mlx_vector_array_free(both);
        try ok(m.mlx_concatenate_axis(&cache[2], both, 0, gpu()));
        try expect(!isUnread(cache[2]));
    }
}

test "gpu: #2465 eval of 32 stacked layers never holds all weights twice" {
    defer m.shutdown();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const files: WeightFiles = .{ .folder = &tmp.sub_path };
    const LAYERS = 32;
    const EXPERTS = 4;
    try files.saveNumbers("all", LAYERS * EXPERTS, &.{ 64, 1024 }, .float32);
    const before = activeMemory();
    var experts: [LAYERS * EXPERTS]Array = undefined;
    try files.load("all", &experts);
    defer free(&experts);
    var layers: [LAYERS]Array = @splat(.{});
    defer free(&layers);
    for (&layers, 0..) |*l, i| l.* = try stackOf(experts[i * EXPERTS ..][0..EXPERTS]);
    free(&experts);
    const v = m.mlx_vector_array_new_data(&layers, LAYERS);
    defer _ = m.mlx_vector_array_free(v);
    _ = m.mlx_reset_peak_memory();
    try ok(m.mlx_eval(v));
    const all: usize = LAYERS * EXPERTS * MIB / 4;
    try expectEqual(before + all, activeMemory());
    try expect(peakMemory() <= before + all + all / 8);
}

test "gpu: #2465 a chain of 20000 calls is dropped and made without recursion" {
    defer m.shutdown();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const files: WeightFiles = .{ .folder = &tmp.sub_path };
    try files.saveNumbers("w", 1, &.{4}, .float32);
    const one = mlxValues(&.{1}, &.{}, .float32);
    defer _ = m.mlx_array_free(one);
    for ([_]usize{ 20_000, 2_000 }, [_]bool{ false, true }) |n, read| {
        var x: [1]Array = undefined;
        try files.load("w", &x);
        defer free(&x);
        for (0..n) |_| {
            var next: Array = .{};
            try ok(m.mlx_add(&next, x[0], one, gpu()));
            _ = m.mlx_array_free(x[0]);
            x[0] = next;
        }
        try expect(isUnread(x[0]));
        if (read) {
            try expectEqual(@as(f32, @floatFromInt(n + 3)), try at(x[0], 3));
        } else std.debug.print("#2465: {d} bytes for a call that waits\n", .{m.waiting.bytesForTest(x[0])});
    }
}

test "gpu: #2465 a call on the CPU stream reads at once, except casts and quantize" {
    defer m.shutdown();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const files: WeightFiles = .{ .folder = &tmp.sub_path };
    try files.saveNumbers("w", 2, &.{ 4, 4 }, .float32);
    var w: [2]Array = undefined;
    try files.load("w", &w);
    defer free(&w);
    const cpu = m.mlx_default_cpu_stream_new();
    var out: [2]Array = @splat(.{});
    defer free(&out);
    try ok(m.mlx_negative(&out[0], w[0], cpu));
    try expect(!isUnread(w[0]) and !isUnread(out[0]));
    try expectEqual(@as(f32, -5), try at(out[0], 5));
    try ok(m.mlx_astype(&out[1], w[1], .float16, cpu));
    try expect(isUnread(w[1]) and isUnread(out[1]));
}

/// A kernel that gives its input plus 1 and, if `writes`, leaves 9 in the input.
fn runKernel(comptime writes: bool, w: Array) !Array {
    const in_names = m.mlx_vector_string_new_data(&.{"w"}, 1);
    defer _ = m.mlx_vector_string_free(in_names);
    const out_names = m.mlx_vector_string_new_data(&.{"y"}, 1);
    defer _ = m.mlx_vector_string_free(out_names);
    const k = m.mlx_fast_metal_kernel_new(if (writes) "unread_writes" else "unread_reads", in_names, out_names, "uint i = thread_position_in_grid.x; y[i] = w[i] + 1.0f;" ++
        (if (writes) " ((device float*)w)[i] = 9.0f;" else ""), "", true, false);
    // The call keeps the kernel and its settings.
    defer _ = m.mlx_fast_metal_kernel_free(k);
    if (writes) try m.setFastMetalKernelWriteMask(k.ctx, 0b1);
    const config = m.mlx_fast_metal_kernel_config_new();
    defer _ = m.mlx_fast_metal_kernel_config_free(config);
    try ok(m.mlx_fast_metal_kernel_config_add_output_arg(config, &[_]c_int{256}, 1, .float32));
    try ok(m.mlx_fast_metal_kernel_config_set_grid(config, 256, 1, 1));
    try ok(m.mlx_fast_metal_kernel_config_set_thread_group(config, 64, 1, 1));
    const in = m.mlx_vector_array_new_value(w);
    defer _ = m.mlx_vector_array_free(in);
    var res: Vector = .{};
    defer if (res.ctx != null) {
        _ = m.mlx_vector_array_free(res);
    };
    try ok(m.mlx_fast_metal_kernel_apply(&res, k, in, config, gpu()));
    var out: Array = .{};
    try ok(m.mlx_vector_array_get(&out, res, 0));
    return out;
}

test "gpu: #2465 a custom kernel waits for an unread weight, and one that writes into it runs now" {
    defer m.shutdown();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const files: WeightFiles = .{ .folder = &tmp.sub_path };
    try files.saveNumbers("w", 1, &.{256}, .float32);
    inline for (.{ false, true }) |writes| {
        var w: [1]Array = undefined;
        try files.load("w", &w);
        defer free(&w);
        const y = try runKernel(writes, w[0]);
        defer _ = m.mlx_array_free(y);
        try expectEqual(!writes, isUnread(y));
        try expectEqual(@as(f32, 201), try at(y, 200));
        try expectEqual(@as(f32, if (writes) 9 else 200), try at(w[0], 200));
    }
}

// ── Writes in place ──────────────────────────────────────────────────────────

/// Writes 0 into the first element, in place.
fn writeZero(a: Array, comptime nd: usize) !void {
    const zero = mlxValues(&.{0}, &.{}, .float32);
    defer _ = m.mlx_array_free(zero);
    var cast: Array = .{};
    defer _ = m.mlx_array_free(cast);
    try ok(m.mlx_astype(&cast, zero, m.mlx_array_dtype(a), gpu()));
    const start: [nd]c_int = @splat(0);
    const ones: [nd]c_int = @splat(1);
    try ok(m.mlx_slice_update_inplace(a, cast, &start, nd, &ones, nd, &ones, nd, gpu()));
}

fn expectRefused(a: Array, comptime nd: usize) !void {
    var buf: [512]u8 = undefined;
    m.installErrorHandler();
    _ = m.takeError(&buf);
    try std.testing.expectError(error.MlxCallFailed, writeZero(a, nd));
    const text = m.takeError(&buf) orelse return error.NoText;
    try expect(std.mem.indexOf(u8, text, "nobody has read yet still needs the values of this array") != null);
    // The same question of a custom kernel, which asks before it reads the array.
    const was_unread = isUnread(a);
    try std.testing.expectError(qs.Error.SharedBufferAlias, m.validateCustomWriteInputsForTest(&.{a}, 0b0001, false));
    try expectEqual(was_unread, isUnread(a));
}

test "gpu: #2465 a write in place into a weight is refused while a result waits for it" {
    defer m.shutdown();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const files: WeightFiles = .{ .folder = &tmp.sub_path };
    try files.saveNumbers("w", 2, &.{ 4, 64 }, .float32);

    for (0..3) |kind| for ([_]bool{ false, true }) |read_first| {
        var w: [2]Array = undefined;
        try files.load("w", &w);
        defer free(&w);
        var waits: Array = .{};
        defer _ = m.mlx_array_free(waits);
        switch (kind) {
            0 => try ok(m.mlx_astype(&waits, w[0], .float16, gpu())),
            1 => {
                var parts: Vector = .{};
                defer if (parts.ctx != null) {
                    _ = m.mlx_vector_array_free(parts);
                };
                try ok(m.mlx_quantize(&parts, w[0], G32, B4, "affine", .{}, gpu()));
                try ok(m.mlx_vector_array_get(&waits, parts, 1));
            },
            else => waits = try stackOf(&w),
        }
        try expect(isUnread(waits));
        // Something else reads the weight. The result still waits for its values.
        if (read_first) try eval(w[0]);
        try expectRefused(w[0], 2);
        try eval(waits);
        try writeZero(w[0], 2);
        try expectEqual(@as(f32, 0), try at(w[0], 0));
        if (kind == 2) try expectEqual(@as(f32, 1), try at(waits, 1));
    };
}

test "gpu: #2465 a write in place is refused for a waiting input, and for memory that a waiting result shares" {
    defer m.shutdown();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const files: WeightFiles = .{ .folder = &tmp.sub_path };
    try files.saveNumbers("w", 2, &.{ 4, 64 }, .float32);
    try files.saveNumbers("bytes", 2, &.{ 4, 64 }, .uint8);
    {
        var w: [2]Array = undefined;
        try files.load("w", &w);
        defer free(&w);
        const stack = try stackOf(&w);
        defer _ = m.mlx_array_free(stack);
        var minus: Array = .{};
        defer _ = m.mlx_array_free(minus);
        try ok(m.mlx_negative(&minus, stack, gpu()));
        try expectRefused(stack, 3);
        try eval(minus);
        try writeZero(stack, 3);
        try expectEqual(@as(f32, -1), try at(minus, 1));
    }
    var bytes: [2]Array = undefined;
    try files.load("bytes", &bytes);
    defer free(&bytes);
    var words: [2]Array = @splat(.{});
    defer free(&words);
    for (bytes, &words) |b, *x| try ok(m.mlx_view(x, b, .uint32, gpu()));
    var stack: [1]Array = .{try stackOf(&words)};
    defer free(&stack);
    try expect(isUnread(words[0]));
    try eval(words[0]);
    try expect(isUnread(stack[0]));
    // The view is read and shares the weight's memory, and the stack still waits for the view.
    try expectRefused(bytes[0], 2);
    free(&stack);
    try expectRefused(bytes[0], 2); // the view itself is still there
    free(&words);
    try writeZero(bytes[0], 2);

    // A view that is the only holder of its memory can be written.
    var alone: [2]Array = undefined;
    try files.load("bytes", &alone);
    defer free(&alone);
    var view: Array = .{};
    defer _ = m.mlx_array_free(view);
    try ok(m.mlx_view(&view, alone[0], .uint32, gpu()));
    free(alone[0..1]);
    try eval(view);
    try writeZero(view, 2);
}

// ── Failure and threads ──────────────────────────────────────────────────────

test "gpu: #2465 a waiting call whose file was cut gives the read error, and works when the bytes are back" {
    defer m.shutdown();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const files: WeightFiles = .{ .folder = &tmp.sub_path };
    try files.saveNumbers("w", 2, &.{ 4, 64 }, .float32);
    var w: [2]Array = undefined;
    try files.load("w", &w);
    defer free(&w);
    const stack = try stackOf(&w);
    defer _ = m.mlx_array_free(stack);
    var minus: Array = .{};
    defer _ = m.mlx_array_free(minus);
    try ok(m.mlx_negative(&minus, stack, gpu()));

    const fd = try std.posix.openatZ(tmp.dir.handle, "w.safetensors", .{ .ACCMODE = .RDWR }, 0);
    defer _ = std.c.close(fd);
    var bytes: [4096]u8 = undefined;
    const size: usize = @intCast(std.c.pread(fd, &bytes, bytes.len, 0));
    try expect(size > 2048 and size < bytes.len);
    try expectEqual(@as(c_int, 0), std.c.ftruncate(fd, 64));
    var text: [512]u8 = undefined;
    m.installErrorHandler();
    for (0..2) |_| {
        _ = m.takeError(&text);
        try expect(m.mlx_array_eval(minus) != 0);
        try std.testing.expectEqualStrings("[read] Unable to read from file.", m.takeError(&text) orelse "");
        try expect(isUnread(minus) and isUnread(stack));
    }
    try expectRefused(w[0], 2); // the call that failed still waits for the weight
    try expectEqual(@as(isize, @intCast(size)), std.c.pwrite(fd, &bytes, size, 0));
    try expectEqual(@as(f32, -300), try at(minus, 300));
}

test "gpu: #2465 two threads read results that wait for the same calls" {
    defer m.shutdown();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const files: WeightFiles = .{ .folder = &tmp.sub_path };
    try files.saveNumbers("w", 2, &.{ 4, 64 }, .float32);
    const Reader = struct {
        fn run(a: Array, rc: *c_int) void {
            rc.* = m.mlx_array_eval(a);
        }
    };
    for (0..50) |_| {
        var w: [2]Array = undefined;
        try files.load("w", &w);
        defer free(&w);
        var x: [4]Array = @splat(.{});
        defer free(&x);
        try ok(m.mlx_negative(&x[0], w[0], gpu()));
        try ok(m.mlx_square(&x[1], w[1], gpu()));
        try ok(m.mlx_add(&x[2], x[0], x[1], gpu()));
        try ok(m.mlx_subtract(&x[3], x[1], x[0], gpu()));
        var rc: [2]c_int = @splat(-1);
        const other = try std.Thread.spawn(.{}, Reader.run, .{ x[3], &rc[1] });
        Reader.run(x[2], &rc[0]);
        other.join();
        try expectEqual([2]c_int{ 0, 0 }, rc);
        // Element 2 of the two weights is 2 and 258.
        try expectEqual(@as(f32, 258 * 258 - 2), try at(x[2], 2));
        try expectEqual(@as(f32, 258 * 258 + 2), try at(x[3], 2));
    }
}
