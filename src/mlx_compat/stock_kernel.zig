// SPDX-License-Identifier: Apache-2.0
//! Shared by the `stock_<family>.zig` routes: one validated dispatch of one of MLX 0.33.0's own
//! kernels, and the layout helpers of `mlx/backend/common/utils.cpp` those routes use.

const std = @import("std");
const metal_units = @import("metal_units");
const op_contract = @import("op_contract");
const ext = @import("../ext/root.zig");
const root = @import("../root.zig");
const stock_reduce = @import("stock_reduce.zig");

const MAX_DIMS = ext.types.MAX_DIMS;

/// Calls for which MLX chose a kernel this library could not run. The call fails and names the
/// kernel; it never runs another one.
pub var unavailable: std.atomic.Value(u64) = .init(0);

pub const KernelName = struct {
    buf: [64]u8 = undefined,
    len: usize = 0,

    pub fn print(comptime fmt: []const u8, args: anytype) KernelName {
        var k: KernelName = .{};
        k.len = (std.fmt.bufPrintSentinel(&k.buf, fmt, args, 0) catch unreachable).len;
        return k;
    }

    pub fn sliceZ(self: *const KernelName) [:0]const u8 {
        return self.buf[0..self.len :0];
    }
};

/// One operand's strides over the shared (broadcast) shape.
pub const Strides = [MAX_DIMS]i64;

/// `collapse_contiguous_dims(xs, INT32_MAX)` (mlx/backend/common/utils.cpp:24-88) for `N` arrays of
/// one shape.
pub fn Collapsed(comptime N: usize) type {
    return struct {
        ndim: usize = 0,
        shape: [MAX_DIMS]i32 = @splat(1),
        strides: [N]Strides = @splat(@splat(0)),
    };
}

pub fn collapse_contiguous_dims(comptime N: usize, shape: []const i32, strides: [N]Strides) Collapsed(N) {
    var out: Collapsed(N) = .{};
    if (shape.len == 0) return out;
    const size_cap: i64 = std.math.maxInt(i32);
    // `last` is the last axis of the open group; a group ends where stock pushes -1.
    var size: i64 = shape[0];
    var last: ?usize = if (shape[0] != 1) 0 else null;
    var group: i32 = shape[0];
    const close = struct {
        fn go(o: *Collapsed(N), st: *const [N]Strides, axis: usize, dim: i32) void {
            o.shape[o.ndim] = dim;
            for (0..N) |j| o.strides[j][o.ndim] = st[j][axis];
            o.ndim += 1;
        }
    }.go;
    for (1..shape.len) |i| {
        size *= shape[i];
        var contiguous = true;
        for (strides) |st| {
            if (st[i] * shape[i] != st[i - 1] or size > size_cap) {
                contiguous = false;
                size = shape[i];
                break;
            }
        }
        if (!contiguous) {
            if (last) |axis| close(&out, &strides, axis, group);
            last = null;
            group = 1;
        }
        if (shape[i] != 1) {
            group = if (last == null) shape[i] else group * shape[i];
            last = i;
        }
    }
    if (last) |axis| close(&out, &strides, axis, group);
    if (out.ndim == 0) out.ndim = 1; // every dim is 1: shape {1}, strides {0}
    return out;
}

/// Single-array `collapse_contiguous_dims(shape, strides, size_cap)` (`mlx/backend/common/utils.cpp:84-117`).
pub const collapse_contiguous_dims_1 = stock_reduce.collapse_contiguous_dims_1;

/// `get_2d_grid_dims_common(shape, strides, divisor)` (mlx/backend/common/utils.cpp:185-247).
pub fn get_2d_grid_dims_divisor(shape: []const i32, strides: []const i64, divisor_in: u64) ext.Error![2]u32 {
    if (divisor_in == 0 or shape.len != strides.len or shape.len > MAX_DIMS) return ext.Error.InvalidShape;
    var divided: [MAX_DIMS]i32 = @splat(1);
    var remaining = divisor_in;
    for (shape, strides, 0..) |dim, st, i| {
        if (dim <= 0) return ext.Error.InvalidShape;
        divided[i] = dim;
        if (st == 0) continue;
        const factor = std.math.gcd(@as(u64, @intCast(dim)), remaining);
        divided[i] = @intCast(@as(u64, @intCast(dim)) / factor);
        remaining /= factor;
    }
    if (remaining == 1) return get_2d_grid_dims(divided[0..shape.len], strides);

    const uint_max = std.math.maxInt(u32);
    var divisor = divisor_in;
    var x: u64 = 1;
    var y: u64 = 1;
    for (shape, strides) |dim_i, st| {
        if (st == 0) continue;
        const dim: u64 = @intCast(dim_i);
        if (divisor % dim == 0) {
            divisor /= dim;
            continue;
        }
        const prod_x = std.math.mul(u64, x, dim) catch null;
        if (prod_x != null and prod_x.? < uint_max) {
            x = prod_x.?;
        } else {
            y = std.math.mul(u64, y, dim) catch return ext.Error.InvalidShape;
        }
        if (divisor > 1) {
            if (x % divisor == 0) {
                x /= divisor;
                divisor = 1;
            } else if (y % divisor == 0) {
                y /= divisor;
                divisor = 1;
            }
        }
    }
    if (x > uint_max or y > uint_max) return ext.Error.InvalidShape;
    if (y > x) std.mem.swap(u64, &x, &y);
    if (divisor > 1) {
        const rounded = std.math.mul(u64, (x + divisor - 1) / divisor, divisor) catch return ext.Error.InvalidShape;
        x = rounded;
    }
    return .{ std.math.cast(u32, x) orelse return ext.Error.InvalidShape, @intCast(y) };
}

/// `get_2d_grid_dims_common(shape, strides)` (mlx/backend/common/utils.cpp:158-183).
pub fn get_2d_grid_dims(shape: []const i32, strides: []const i64) ext.Error![2]u32 {
    const g = stock_reduce.get_2d_grid_dims_common(shape, strides) catch return ext.Error.InvalidShape;
    return .{ g[0], g[1] };
}

// One argument enum covers every kernel here: a kernel takes the first `ins.len` inputs and the
// first `outs.len` outputs, and the rest are absent.
const Arg = enum { in0, in1, in2, out0, out1 };
const Route = enum { stock };
const Elems = struct { out: u64 };

fn needs(_: *const op_contract.Facts(Arg), n: Elems) op_contract.Error!op_contract.Need(Arg, Elems) {
    if (n.out == 0) return op_contract.Error.InvalidShape;
    return .{ .dims = n, .elems = .init(.{ .in0 = 1, .in1 = 1, .in2 = 1, .out0 = n.out, .out1 = n.out }) };
}

fn argContract(comptime dt: ?ext.DType, comptime written: bool) op_contract.ArgContract(Route) {
    return .{
        .role = if (written) .buffer_wo else .buffer_ro,
        .required = dt != null,
        .rank = op_contract.Rank.any,
        .dtypes = if (dt) |d| op_contract.DTypeSet.only(d) else op_contract.DTypeSet.any,
        .dtype_as = null,
        .layout = .init(.{ .stock = .strided }),
        .extent = .at_least, // an output can be broadcast: fewer elements in memory than its shape has
        .in_place_with = null,
    };
}

/// The kernels of `unit` named in `names`, which read `ins` and write `outs`.
pub fn Kernels(
    comptime unit: metal_units.UnitId,
    comptime ins: []const ext.DType,
    comptime outs: []const ext.DType,
    comptime names: []const [:0]const u8,
) type {
    return struct {
        const contract: op_contract.OpContract(Arg, Route, Elems, Elems) = .{
            .args = .init(.{
                .in0 = argContract(if (ins.len > 0) ins[0] else null, false),
                .in1 = argContract(if (ins.len > 1) ins[1] else null, false),
                .in2 = argContract(if (ins.len > 2) ins[2] else null, false),
                .out0 = argContract(outs[0], true),
                .out1 = argContract(if (outs.len > 1) outs[1] else null, true),
            }),
            .index = .initFill(.unread),
            .kernels = .init(.{ .stock = names }),
            .dims = needs,
        };

        /// Validate the operands, bind the pipeline of `name`, and return what the launch needs.
        /// `out_elems` is the number of elements the kernel writes to each output.
        pub fn bind(
            ctx: *root.Context,
            enc: *ext.Encoder,
            name: [:0]const u8,
            in_t: [ins.len]ext.Tensor,
            out_t: [outs.len]ext.Tensor,
            out_elems: u64,
        ) ext.Error!Bound {
            var facts: op_contract.Facts(Arg) = .initFill(null);
            inline for (.{ .in0, .in1, .in2 }, 0..) |arg, i| if (i < ins.len) facts.set(arg, in_t[i].facts());
            inline for (.{ .out0, .out1 }, 0..) |arg, i| if (i < outs.len) facts.set(arg, out_t[i].facts());
            const v = try op_contract.validate(&contract, .stock, &facts, .{ .out = out_elems });
            const pso = try ctx.pipelines.getOrCompileStaticFc(ctx.dev, .msl, metal_units.get(unit).source, name, .mlx_stock, &.none);
            try enc.bindPipeline(v.ticket(), pso);
            return .{ .v = v, .max_threads = pso.maxTotalThreadsPerThreadgroup() };
        }
    };
}

pub const Bound = struct {
    v: op_contract.Validated(Route, Elems),
    /// `kernel->maxTotalThreadsPerThreadgroup()`.
    max_threads: u32,
};

/// `prefixes[i] ++ suffix`, as sentinel-terminated names.
pub fn namesWithSuffix(comptime prefixes: []const []const u8, comptime suffix: []const u8) []const [:0]const u8 {
    comptime {
        var list: [prefixes.len][:0]const u8 = undefined;
        for (prefixes, 0..) |p, i| {
            var name: [p.len + suffix.len:0]u8 = undefined;
            @memcpy(name[0..p.len], p);
            @memcpy(name[p.len..], suffix);
            const z = name;
            list[i] = &z;
        }
        const final = list;
        return &final;
    }
}

/// `dispatch_threadgroups_in_slices` (mlx/backend/metal/utils.h:33-52) over rows: Metal truncates a
/// grid past UINT32_MAX threads, so stock launches at most this many threadgroups at a time and
/// moves the buffer offsets.
pub const RowSlices = struct {
    n_rows: u64,
    group_size: u32,
    start: u64 = 0,

    pub const Slice = struct { start: u64, rows: u32 };

    pub fn next(self: *RowSlices) ?Slice {
        if (self.start >= self.n_rows) return null;
        const max_groups: u64 = (std.math.maxInt(u32) / self.group_size) & ~@as(u32, 15);
        const n = @min(max_groups, self.n_rows - self.start);
        defer self.start += n;
        return .{ .start = self.start, .rows = @intCast(n) };
    }
};
