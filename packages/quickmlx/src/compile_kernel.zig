// SPDX-License-Identifier: Apache-2.0
//! The Metal kernel of a group of operations that `mx.compile` fuses (#1351): text, pipelines and dispatch.
//!
//! The text is that of `build_kernel` in MLX 0.33.0 (`mlx/backend/metal/compiled.cpp`) over MLX's own operator headers, and
//! `plan` and `encode` follow `Compiled::eval_gpu` and `compiled_collapse_contiguous_dims`. As in MLX the kernels are built
//! with safe math and fast functions (`.mlx_safe`), while a single operation has a precise kernel: the bits can differ.

const std = @import("std");
const root = @import("quicksilver");
const metal_units = @import("metal_units");
const stock_kernel = @import("stock_kernel.zig");
const stock_binary = @import("stock_binary.zig");
const groups = @import("compile_groups.zig");
const m = @import("mlx.zig");
const h = m.compile_host;

const ext = root.ext;
const Dtype = m.mlx_dtype;
const MAX_DIMS = ext.types.MAX_DIMS;

pub const Input = struct {
    dtype: Dtype,
    /// 0-D: the same value for every element.
    scalar: bool,
    /// The bytes of a value that is written into the text.
    constant: ?u64 = null,
};

/// One operation. `args` count the inputs first and then the operations.
pub const Op = struct { dtype: Dtype, name: []const u8, cast: bool, args: []const u16 };

/// What a call does when a kernel it needs is not built. A kernel for several operations rounds differently from separate
/// ones, so a call waits for it, as in MLX: the first call then gives the same bits as every later one.
pub const WhenMissing = enum {
    wait,
    /// Run the operations one by one, always. Only for tests.
    separate,
};
var g_when_missing: WhenMissing = .wait;
/// Kernels that were built, for tests.
pub var builds_total: std.atomic.Value(u64) = .init(0);

pub fn setWhenMissingForTest(w: ?WhenMissing) void {
    g_when_missing = w orelse .wait;
}

const Variant = struct {
    contiguous: bool,
    /// Dimensions after neighbours were joined; 0 if contiguous.
    ndim: usize = 0,
    large: bool = false,
    /// Elements a thread handles.
    per_thread: usize = 1,

    pub fn dynamic(self: Variant) bool {
        return self.ndim >= 8;
    }
    fn index(self: Variant) usize {
        if (self.contiguous) return if (self.large) 2 else @intFromBool(self.per_thread > 1);
        return 3 + 2 * (@as(usize, @min(self.ndim, 8)) - 1) + @intFromBool(self.large);
    }
    const COUNT = 3 + 2 * 8;
};

pub const Kernel = struct {
    inputs: []const Input,
    ops: []const Op,
    outputs: []const u16,
    slots: [Variant.COUNT]Slot = @splat(.{}),
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,

    const Slot = struct {
        /// `ctx.id` of the runtime that the pipeline belongs to; 0 while there is none.
        ctx_id: std.atomic.Value(u64) = .init(0),
        pipe: root.Pipeline = undefined,
        /// The kernel's key in the pipeline cache; 0 while its text has not been written.
        key: u64 = 0,
        /// The runtime for which it could not be built, so that nobody tries it again.
        failed: u64 = 0,
    };

    pub fn supports(dt: Dtype) bool {
        return dt != .float64; // MLX has none on the GPU
    }

    fn write(self: *const Kernel, w: *std.Io.Writer, name: []const u8, v: Variant) !void {
        const index_type: []const u8 = if (v.large) "int64_t" else "uint";
        try w.print("[[host_name(\"{0s}\")]]\n[[kernel]] void {0s}(\n", .{name});
        var slot: usize = 0;
        var strided: usize = 0;
        for (self.inputs, 0..) |x, i| {
            if (x.constant != null) continue;
            if (!x.scalar and !v.contiguous) strided += 1;
            try w.print("    device const {s}* v{d} [[buffer({d})]],\n", .{ typeName(x.dtype), i, slot });
            slot += 1;
        }
        if (strided > 0) {
            try w.print("    constant const int64_t* in_strides [[buffer({d})]],\n", .{slot});
            slot += 1;
        }
        for (self.outputs) |o| {
            try w.print("    device {s}* v{d} [[buffer({d})]],\n", .{ typeName(self.ops[o].dtype), self.inputs.len + o, slot });
            slot += 1;
        }
        if (v.contiguous) {
            try w.print("    constant const {s}& size [[buffer({d})]],\n", .{ index_type, slot });
        } else try w.print("    constant const int* output_shape [[buffer({d})]],\n", .{slot});
        slot += 1;
        if (v.dynamic()) {
            try w.print("    constant const int& ndim [[buffer({d})]],\n", .{slot});
            slot += 1;
        }
        if (slot > 31) return error.TooManyBuffers;
        try w.print("    uint3 pos [[thread_position_in_grid]],\n    uint3 grid [[threads_per_grid]]) {{\n  constexpr int N_ = {d};\n", .{v.per_thread});
        const many = v.per_thread > 1;
        if (v.contiguous) {
            try w.writeAll(if (v.large) "  int64_t index = N_ * (pos.x + grid.x * int64_t(pos.y));\n" else "  uint index = N_ * pos.x;\n");
            if (many) try w.writeAll("  for (int i = 0; i < N_ && index < size; ++i) {\n");
        } else if (many) {
            try w.writeAll("  int xshape = output_shape[");
            if (v.dynamic()) try w.writeAll("ndim - 1") else try w.print("{d}", .{v.ndim - 1});
            try w.print("];\n  {0s} index = N_ * pos.x + xshape * (pos.y + {0s}(grid.y) * pos.z);\n", .{index_type});
        } else try w.print("  {0s} index = pos.x + grid.x * (pos.y + {0s}(grid.y) * pos.z);\n", .{index_type});

        for (self.inputs, 0..) |x, i| {
            const t = typeName(x.dtype);
            if (x.constant) |bits| {
                try w.print("  auto tmp_{d} = static_cast<{s}>(", .{ i, t });
                try writeConstant(w, x.dtype, bits);
                try w.writeAll(");\n");
            } else if (x.scalar) {
                try w.print("  {s} tmp_{d} = v{d}[0];\n", .{ t, i, i });
            } else if (v.contiguous) try w.print("  {s} tmp_{d} = v{d}[index];\n", .{ t, i, i });
        }
        if (strided > 0) try self.writeIndices(w, v, index_type);
        if (many and !v.contiguous) try w.writeAll("  for (int i = 0; i < N_ && (int(N_ * pos.x) + i) < xshape; ++i) {\n");
        if (!v.contiguous) for (self.inputs, 0..) |x, i| if (x.constant == null and !x.scalar) {
            try w.print("  {s} tmp_{d} = v{d}[index_{d}];\n", .{ typeName(x.dtype), i, i, i });
        };
        for (self.ops, self.inputs.len..) |op, id| {
            try w.print("  {s} tmp_{d} = ", .{ typeName(op.dtype), id });
            if (op.cast) {
                try w.print("cast_to<{s}>(tmp_{d});\n", .{ typeName(op.dtype), op.args[0] });
                continue;
            }
            try w.print("{s}()(", .{op.name});
            for (op.args, 0..) |a, k| try w.print("{s}tmp_{d}", .{ if (k > 0) ", " else "", a });
            try w.writeAll(");\n");
        }
        for (self.outputs) |o| try w.print("  v{0d}[index] = tmp_{0d};\n", .{self.inputs.len + o});
        if (many) {
            if (!v.contiguous) {
                var k: usize = 0;
                for (self.inputs, 0..) |x, i| if (x.constant == null and !x.scalar) {
                    if (v.dynamic()) {
                        try w.print("  index_{d} += in_strides[{d} * ndim + ndim - 1];\n", .{ i, k });
                    } else try w.print("  index_{d} += in_strides[{d}];\n", .{ i, k * v.ndim + v.ndim - 1 });
                    k += 1;
                };
            }
            try w.writeAll("  index++;\n  }\n");
        }
        try w.writeAll("}\n");
    }

    /// Where each input that is not laid out like the result starts for this thread.
    fn writeIndices(self: *const Kernel, w: *std.Io.Writer, v: Variant, t: []const u8) !void {
        var k: usize = 0;
        for (self.inputs, 0..) |x, i| {
            if (x.constant != null or x.scalar) continue;
            try w.print("  {s} index_{d} = ", .{ t, i });
            if (v.dynamic()) {
                try w.print("N_ * pos.x * {0s}(in_strides[ndim * {1d} + ndim - 1]) + pos.y * {0s}(in_strides[ndim * {1d} + ndim - 2]);\n", .{ t, k });
            } else switch (v.ndim) {
                1 => try w.print("elem_to_loc_1<{s}>(pos.x, in_strides[{d}]);\n", .{ t, k }),
                2 => try w.print("elem_to_loc_2<{s}>({{pos.x, pos.y}}, in_strides + {d});\n", .{ t, k * 2 }),
                3 => try w.print("elem_to_loc_3<{s}>(pos, in_strides + {d});\n", .{ t, k * 3 }),
                else => |n| try w.print("N_ * pos.x * {0s}(in_strides[{1d}]) + pos.y * {0s}(in_strides[{2d}]);\n", .{ t, (k + 1) * n - 1, (k + 1) * n - 2 }),
            }
            k += 1;
        }
        if (v.ndim <= 3) return;
        try w.writeAll("  uint zpos = pos.z;\n");
        if (v.dynamic()) try w.writeAll("  for (int d = ndim - 3; d >= 0; --d) {\n") else try w.print("  for (int d = {d}; d >= 0; --d) {{\n", .{v.ndim - 3});
        try w.writeAll("    uint l = zpos % output_shape[d];\n");
        k = 0;
        for (self.inputs, 0..) |x, i| {
            if (x.constant != null or x.scalar) continue;
            if (v.dynamic()) {
                try w.print("    index_{d} += l * {s}(in_strides[{d} * ndim + d]);\n", .{ i, t, k });
            } else try w.print("    index_{d} += l * {s}(in_strides[{d} + d]);\n", .{ i, t, k * v.ndim });
            k += 1;
        }
        try w.writeAll("    zpos /= output_shape[d];\n  }\n");
    }

    const NAME = "compiled";

    fn source(self: *const Kernel, v: Variant) ![]u8 {
        var out: std.Io.Writer.Allocating = .init(std.heap.c_allocator);
        errdefer out.deinit();
        try out.writer.writeAll(metal_units.COMPILED_JIT_PREAMBLE_MSL);
        try self.write(&out.writer, NAME, v);
        return out.toOwnedSlice();
    }

    /// The pipeline, or null if it could not be built. Kernels with the same text share it, and it is built once: a function is
    /// traced again for each shape, and a model compiles the same function for each layer.
    fn pipeline(self: *Kernel, ctx: *root.Context, v: Variant) ?root.Pipeline {
        const slot = &self.slots[v.index()];
        if (slot.ctx_id.load(.acquire) == ctx.id) return slot.pipe;
        if (g_when_missing == .separate) return null;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (slot.ctx_id.load(.acquire) == ctx.id) return slot.pipe;
        var text: ?[]u8 = null;
        defer if (text) |t| std.heap.c_allocator.free(t);
        if (slot.key == 0) {
            text = self.source(v) catch return null;
            slot.key = root.PipelineCache.hashKey(ctx.dev.vt.kind, .msl, text.?, NAME, .mlx_safe);
        }
        const pipe = ctx.pipelines.find(slot.key) orelse blk: {
            if (slot.failed == ctx.id) return null;
            if (text == null) text = self.source(v) catch return null;
            break :blk compile(ctx, text.?) orelse {
                slot.failed = ctx.id;
                return null;
            };
        };
        slot.ctx_id.store(0, .release);
        slot.pipe = pipe;
        slot.ctx_id.store(ctx.id, .release);
        return pipe;
    }

    fn compile(ctx: *root.Context, text: []const u8) ?root.Pipeline {
        var built = false;
        const pipe = ctx.pipelines.getOrCompileTracked(ctx.dev, text, NAME, .mlx_safe, &built) catch null;
        if (built) _ = builds_total.fetchAdd(1, .monotonic);
        return pipe;
    }

    /// Arrays of a kernel, the result's strides included.
    pub const N = groups.MAX_ARRAYS + 1;
    /// How the kernel runs on given inputs.
    pub const Dispatch = struct {
        pipe: root.Pipeline,
        v: Variant,
        /// Strides of the result, then of each input that is neither constant nor 0-D.
        dims: stock_kernel.Collapsed(N),
        n_strided: usize,
        size: u64,
        data_size: u64,
        grid_2d: [2]u32,
        /// Layout of the results; null if row contiguous.
        layout: ?m.TensorLayout,
    };

    /// Null if there is no pipeline for these inputs.
    pub fn plan(self: *Kernel, ctx: *root.Context, in: []const *m.ArrayBox, shape: []const i32) ?Dispatch {
        var size: u64 = 1;
        for (shape) |d| size *= @intCast(d);
        if (size == 0) return null;
        const c = h.contiguity(in, shape);
        const contiguous = c.contiguous and !c.negative_strides;
        const layout = if (contiguous) c.layout else null;
        var d: Dispatch = .{
            .pipe = undefined,
            .v = .{ .contiguous = contiguous },
            .dims = .{},
            .n_strided = 0,
            .size = size,
            .data_size = if (layout) |l| l.data_size else size,
            .grid_2d = .{ 1, 1 },
            .layout = layout,
        };
        const wide: usize = @max(1, 8 / itemSize(self.ops[self.outputs[0]].dtype));
        if (d.v.contiguous) {
            var most: u64 = 0;
            for (in) |x| most = @max(most, x.toLogical().meta().data_size);
            d.v.large = most > std.math.maxInt(u32);
            d.v.per_thread = if (d.v.large or d.data_size >= 1 << 16) wide else 1;
            if (d.v.large) {
                const l = c.layout orelse return null;
                d.grid_2d = stock_kernel.get_2d_grid_dims_divisor(shape, l.strides[0..shape.len], wide) catch return null;
            }
        } else {
            var out_strides: stock_kernel.Strides = @splat(0);
            var st: i64 = 1;
            for (0..shape.len) |k| {
                const i = shape.len - 1 - k;
                out_strides[i] = st;
                st *= shape[i];
            }
            // Slots without an input repeat the result's strides, which changes nothing.
            var strides: [N]stock_kernel.Strides = @splat(out_strides);
            for (in, self.inputs) |x, spec| {
                if (spec.constant != null or spec.scalar) continue;
                const l = x.toLogical().layout();
                d.n_strided += 1;
                const to = &strides[d.n_strided];
                const lead = shape.len - l.ndim;
                for (0..shape.len) |i| {
                    const one = i < lead or l.shape[i - lead] == 1;
                    to[i] = if (!one) l.strides[i - lead] else if (shape[i] == 1) out_strides[i] else 0;
                }
            }
            d.dims = stock_kernel.collapse_contiguous_dims(N, shape, strides);
            if (shape.len == 0) d.dims.ndim = 1;
            d.v.ndim = d.dims.ndim;
            // The farthest element from the start of an array: a view of few elements can pass 2^32 (#1681).
            var reach: u64 = 0;
            for (d.dims.strides[0 .. d.n_strided + 1]) |s| {
                var far: u64 = 0;
                for (d.dims.shape[0..d.dims.ndim], s[0..d.dims.ndim]) |n, stride| far +|= @as(u64, @intCast(n - 1)) *| @abs(stride);
                reach = @max(reach, far);
            }
            d.v.large = c.negative_strides or @max(size, reach) > std.math.maxInt(u32);
            d.v.per_thread = if (d.v.ndim > 3) (if (d.v.large) 4 else 2) else 1;
        }
        d.pipe = self.pipeline(ctx, d.v) orelse return null;
        return d;
    }

};

fn itemSize(dt: Dtype) usize {
    return switch (dt) {
        .bool_, .int8, .uint8 => 1,
        .int16, .uint16, .float16, .bfloat16 => 2,
        .int32, .uint32, .float32 => 4,
        else => 8,
    };
}

/// `get_type_string`.
fn typeName(dt: Dtype) []const u8 {
    return switch (dt) {
        .bool_ => "bool",
        .uint8 => "uint8_t",
        .uint16 => "uint16_t",
        .uint32 => "uint32_t",
        .uint64 => "uint64_t",
        .int8 => "int8_t",
        .int16 => "int16_t",
        .int32 => "int32_t",
        .int64 => "int64_t",
        .float16 => "float16_t",
        .bfloat16 => "bfloat16_t",
        .float32 => "float",
        .float64 => "double",
        .complex64 => "complex64_t",
    };
}

/// A float as Metal reads it. What is not finite has a name there.
fn writeFloat(w: *std.Io.Writer, v: f32, comptime digits: []const u8) !void {
    if (std.math.isNan(v)) return w.writeAll("NAN");
    if (std.math.isInf(v)) return w.writeAll(if (v < 0) "-INFINITY" else "INFINITY");
    try w.print(digits, .{v});
}

/// `print_constant`. MLX prints enough digits of a float to get the same value back, and so does this.
fn writeConstant(w: *std.Io.Writer, dt: Dtype, bits: u64) !void {
    switch (dt) {
        .bool_ => try w.writeAll(if (@as(u8, @truncate(bits)) != 0) "true" else "false"),
        .uint8, .uint16, .uint32, .uint64 => try w.print("{d}", .{bits}),
        .int8 => try w.print("{d}", .{@as(i8, @bitCast(@as(u8, @truncate(bits))))}),
        .int16 => try w.print("{d}", .{@as(i16, @bitCast(@as(u16, @truncate(bits))))}),
        .int32 => try w.print("{d}", .{@as(i32, @bitCast(@as(u32, @truncate(bits))))}),
        .int64 => try w.print("{d}", .{@as(i64, @bitCast(bits))}),
        .float16, .bfloat16, .float32 => {
            const v: f32 = switch (dt) {
                .float16 => @as(f16, @bitCast(@as(u16, @truncate(bits)))),
                .bfloat16 => @bitCast(@as(u32, @truncate(bits)) << 16),
                else => @bitCast(@as(u32, @truncate(bits))),
            };
            try writeFloat(w, v, "{e}");
        },
        .complex64 => { // with 7 digits, unlike a float
            const parts: [2]f32 = @bitCast(bits);
            try w.writeAll("complex64_t(");
            try writeFloat(w, parts[0], "{e:.6}");
            try w.writeAll(", ");
            try writeFloat(w, parts[1], "{e:.6}");
            try w.writeAll(")");
        },
        .float64 => return error.NoConstant,
    }
}

test "Variant.index covers contiguous and 1..10D strided variants without overflow" {
    var seen: [Variant.COUNT]bool = @splat(false);
    const cases = [_]struct { v: Variant, want: usize }{
        .{ .v = .{ .contiguous = true, .per_thread = 1, .large = false }, .want = 0 },
        .{ .v = .{ .contiguous = true, .per_thread = 2, .large = false }, .want = 1 },
        .{ .v = .{ .contiguous = true, .per_thread = 2, .large = true }, .want = 2 },
    };
    for (cases) |c| {
        const idx = c.v.index();
        try std.testing.expectEqual(c.want, idx);
        seen[idx] = true;
    }
    for (1..11) |ndim| {
        for ([_]bool{ false, true }) |large| {
            const v: Variant = .{ .contiguous = false, .ndim = ndim, .large = large };
            const idx = v.index();
            const want: usize = 3 + 2 * (@as(usize, @min(ndim, 8)) - 1) + @intFromBool(large);
            try std.testing.expectEqual(want, idx);
            try std.testing.expect(idx < Variant.COUNT);
            seen[idx] = true;
        }
    }
    for (seen) |used| try std.testing.expect(used);
}
