// SPDX-License-Identifier: Apache-2.0
//! Stock MLX 0.33.0 `Scan` on Metal: `mlx/backend/metal/scan.cpp`.
//!
//! 1. `decideScan`: stock's kernel choice, name and grids.
//! 2. `encodeScan`: runs that kernel from MLX's own `scan.metal` (unit `kg_ops_mlx_scan`).

const std = @import("std");
const ext = @import("../ext/root.zig");
const root = @import("../root.zig");
const stock_reduce = @import("stock_reduce.zig");
const stock_contract = @import("stock_contract.zig");
const KernelName = @import("stock_route.zig").KernelName;

/// `Scan::ReduceType` (mlx/primitives.h).
pub const ReduceType = enum {
    sum,
    prod,
    max,
    min,
    logaddexp,
};

/// `type_to_name` (mlx/backend/metal/utils.cpp).
pub fn typeToName(dt: ext.DType) []const u8 {
    return switch (dt) {
        .bool_ => "bool_",
        .uint8 => "uint8",
        .uint16 => "uint16",
        .uint32 => "uint32",
        .uint64 => "uint64",
        .int8 => "int8",
        .int16 => "int16",
        .int32 => "int32",
        .int64 => "int64",
        .float16 => "float16",
        .bfloat16 => "bfloat16",
        .float32 => "float32",
    };
}

/// `get_2d_grid_dims_common(shape, strides, divisor)` (mlx/backend/common/utils.cpp:180-243).
pub fn get_2d_grid_dims_common_divisor(shape: []const i32, strides: []const i64, divisor_in: u64) ext.Error![2]u32 {
    var divided: [ext.types.MAX_DIMS]i32 = @splat(0);
    var remaining = divisor_in;
    for (shape, strides, 0..) |dim, st, i| {
        divided[i] = dim;
        if (st == 0) continue;
        const factor = std.math.gcd(@as(u64, @intCast(dim)), remaining);
        divided[i] = @intCast(@as(u64, @intCast(dim)) / factor);
        remaining /= factor;
    }
    if (remaining == 1) {
        const g = stock_reduce.get_2d_grid_dims_common(divided[0..shape.len], strides) catch return ext.Error.InvalidShape;
        return .{ g[0], g[1] };
    }

    const uint_max = std.math.maxInt(u32);
    var divisor = divisor_in;
    var grid_x: u64 = 1;
    var grid_y: u64 = 1;
    for (shape, strides) |dim_i, st| {
        if (st == 0) continue;
        const dim: u64 = @intCast(dim_i);
        if (divisor % dim == 0) {
            divisor /= dim;
            continue;
        }
        if (grid_x * dim < uint_max) grid_x *= dim else grid_y *= dim;
        if (divisor > 1) {
            if (grid_x % divisor == 0) {
                grid_x /= divisor;
                divisor = 1;
            } else if (grid_y % divisor == 0) {
                grid_y /= divisor;
                divisor = 1;
            }
        }
    }
    if (grid_y > uint_max or grid_x > uint_max) return ext.Error.InvalidShape;
    if (grid_y > grid_x) std.mem.swap(u64, &grid_x, &grid_y);
    if (divisor > 1) grid_x = ((grid_x + divisor - 1) / divisor) * divisor;
    return .{ @intCast(grid_x), @intCast(grid_y) };
}

pub const ScanDecision = struct {
    op: ReduceType,
    contiguous: bool,
    kernel_name: KernelName,
    in_type: ext.DType,
    out_type: ext.DType,
    size: u64,
    stride: i64,
    stride_blocks: i64,
    data_size: i64,
    /// The dispatch grid without stock's thread_group_size, which is grid[0].
    grid: [2]u32,
    is_complex64: bool,

    /// scan.cpp:71-85 (contiguous) and :103-105 (strided). `max_total` is the pipeline's
    /// maxTotalThreadsPerThreadgroup.
    pub fn threadGroupSize(self: *const ScanDecision, max_total: u32) u32 {
        const n_reads: u64 = if (self.in_type.byteSize() <= 4) 4 else 2;
        if (!self.contiguous) return @intCast((32 / n_reads) * 32);
        const elements_per_simd = n_reads * 32;
        var tg: u64 = max_total;
        if (self.size <= n_reads * 1024) {
            tg = ((self.size + elements_per_simd - 1) / elements_per_simd) * 32;
        } else if (self.size <= n_reads * 2048) {
            tg = ((self.size / 2 + elements_per_simd - 1) / elements_per_simd) * 32;
        }
        return @intCast(@min(tg, max_total));
    }
};

/// `scan_gpu_inplace` (scan.cpp:15-120) up to the dispatch. `strides[axis]` is never 0:
/// `Scan::eval_gpu` copies such an input first.
pub fn decideScan(
    op: ReduceType,
    in_type: ext.DType,
    out_type: ext.DType,
    shape: []const i32,
    strides: []const i64,
    data_size: usize,
    axis: usize,
    reverse: bool,
    inclusive: bool,
) ext.Error!ScanDecision {
    const contiguous = strides[axis] == 1;
    var d: ScanDecision = .{
        .op = op,
        .contiguous = contiguous,
        .kernel_name = KernelName.print("{s}scan_{s}{s}{s}_{s}_{s}", .{
            if (contiguous) "contig_" else "strided_",
            if (reverse) "reverse_" else "",
            if (inclusive) "inclusive_" else "exclusive_",
            @tagName(op),
            typeToName(in_type),
            typeToName(out_type),
        }),
        .in_type = in_type,
        .out_type = out_type,
        .size = @intCast(shape[axis]),
        .stride = strides[axis],
        .stride_blocks = @divFloor(strides[axis] + 31, 32),
        .data_size = @intCast(data_size),
        .grid = .{ 0, 0 },
        .is_complex64 = false,
    };
    if (d.contiguous) {
        d.grid = try get_2d_grid_dims_common_divisor(shape, strides, d.size);
    } else {
        d.grid = try get_2d_grid_dims_common_divisor(shape, strides, d.size * @as(u64, @intCast(d.stride)));
        const blocks: u64 = @intCast(d.stride_blocks);
        const slot: usize = if (d.grid[0] * blocks <= std.math.maxInt(u32)) 0 else 1;
        // Stock multiplies the height in 64 bits too; Metal takes at most 32 here.
        d.grid[slot] = std.math.cast(u32, d.grid[slot] * blocks) orelse return ext.Error.InvalidShape;
    }
    return d;
}

/// Complex64 variant of `decideScan` (8-byte `.uint64` carrier, `"complex64"` kernel).
pub fn decideComplex64Scan(
    op: ReduceType,
    shape: []const i32,
    strides: []const i64,
    data_size: usize,
    axis: usize,
    reverse: bool,
    inclusive: bool,
) ext.Error!ScanDecision {
    var d = try decideScan(op, .uint64, .uint64, shape, strides, data_size, axis, reverse, inclusive);
    d.is_complex64 = true;
    d.kernel_name = KernelName.print("{s}scan_{s}{s}{s}_complex64_complex64", .{
        if (d.contiguous) "contig_" else "strided_",
        if (reverse) "reverse_" else "",
        if (inclusive) "inclusive_" else "exclusive_",
        @tagName(op),
    });
    return d;
}

/// The eight kernels of one reduction and type pair.
fn kernelNamesStr(comptime op: ReduceType, comptime in_name: []const u8, comptime out_name: []const u8) []const [:0]const u8 {
    comptime {
        @setEvalBranchQuota(10_000);
        var names: []const [:0]const u8 = &.{};
        for (.{ "contig_scan_", "strided_scan_" }) |layout| {
            for (.{ "", "reverse_" }) |direction| {
                for (.{ "inclusive_", "exclusive_" }) |mode| {
                    names = names ++ &[_][:0]const u8{layout ++ direction ++ mode ++ @tagName(op) ++ "_" ++ in_name ++ "_" ++ out_name};
                }
            }
        }
        return names;
    }
}

fn kernelNames(comptime op: ReduceType, comptime in_type: ext.DType, comptime out_type: ext.DType) []const [:0]const u8 {
    return kernelNamesStr(op, typeToName(in_type), typeToName(out_type));
}

var g_last_scan_kernel_buf_for_test: [64]u8 = @splat(0);
var g_last_scan_kernel_len_for_test: usize = 0;

pub fn lastScanKernelNameForTest() []const u8 {
    comptime {
        if (!@import("builtin").is_test) @compileError("lastScanKernelNameForTest is test-only");
    }
    return g_last_scan_kernel_buf_for_test[0..g_last_scan_kernel_len_for_test];
}

pub fn resetLastScanKernelNameForTest() void {
    comptime {
        if (!@import("builtin").is_test) @compileError("resetLastScanKernelNameForTest is test-only");
    }
    g_last_scan_kernel_len_for_test = 0;
}

fn dispatchScanTyped(
    comptime op: ReduceType,
    comptime in_type: ext.DType,
    comptime out_type: ext.DType,
    ctx: *root.Context,
    enc: *ext.Encoder,
    d: *const ScanDecision,
    in: ext.Tensor,
    out: ext.Tensor,
) ext.Error!void {
    if (comptime @import("builtin").is_test) {
        const s = d.kernel_name.slice();
        @memcpy(g_last_scan_kernel_buf_for_test[0..s.len], s);
        g_last_scan_kernel_len_for_test = s.len;
    }
    const n: u64 = @intCast(d.data_size);
    const b = try stock_contract.bindInOut(in_type, out_type, comptime kernelNames(op, in_type, out_type), ctx, enc, .{
        .unit = .kg_ops_mlx_scan,
        .name = d.kernel_name.sliceZ(),
    }, in, out, .{ .in = n, .out = n });
    try enc.setValue(u64, &d.size, 2);
    if (!d.contiguous) {
        try enc.setValue(i64, &d.stride, 3);
        try enc.setValue(i64, &d.stride_blocks, 4);
        try enc.setValue(i64, &d.data_size, 5);
    }
    const tg = d.threadGroupSize(b.max_total_threads);
    try enc.launchThreads(b.v.ticket(), .{ tg, d.grid[0], d.grid[1] }, .{ tg, 1, 1 });
}

fn dispatchScanComplex64(
    comptime op: ReduceType,
    ctx: *root.Context,
    enc: *ext.Encoder,
    d: *const ScanDecision,
    in: ext.Tensor,
    out: ext.Tensor,
) ext.Error!void {
    if (comptime @import("builtin").is_test) {
        const s = d.kernel_name.slice();
        @memcpy(g_last_scan_kernel_buf_for_test[0..s.len], s);
        g_last_scan_kernel_len_for_test = s.len;
    }
    const n: u64 = @intCast(d.data_size);
    const b = try stock_contract.bindInOut(.uint64, .uint64, comptime kernelNamesStr(op, "complex64", "complex64"), ctx, enc, .{
        .unit = .kg_ops_mlx_scan,
        .name = d.kernel_name.sliceZ(),
    }, in, out, .{ .in = n, .out = n });
    try enc.setValue(u64, &d.size, 2);
    if (!d.contiguous) {
        try enc.setValue(i64, &d.stride, 3);
        try enc.setValue(i64, &d.stride_blocks, 4);
        try enc.setValue(i64, &d.data_size, 5);
    }
    const tg = d.threadGroupSize(b.max_total_threads);
    try enc.launchThreads(b.v.ticket(), .{ tg, d.grid[0], d.grid[1] }, .{ tg, 1, 1 });
}

pub fn encodeScan(ctx: *root.Context, enc: *ext.Encoder, d: *const ScanDecision, in: ext.Tensor, out: ext.Tensor) ext.Error!void {
    if (d.is_complex64) {
        switch (d.op) {
            inline else => |op| return dispatchScanComplex64(op, ctx, enc, d, in, out),
        }
    }
    if (d.op == .sum and d.in_type == .bool_) {
        return switch (d.out_type) {
            .int32 => dispatchScanTyped(.sum, .bool_, .int32, ctx, enc, d, in, out),
            .uint32 => dispatchScanTyped(.sum, .bool_, .uint32, ctx, enc, d, in, out),
            else => ext.Error.InvalidDType,
        };
    }
    if (d.out_type != d.in_type) return ext.Error.InvalidDType;
    switch (d.op) {
        inline else => |op| switch (d.in_type) {
            inline else => |in_type| {
                if (op == .logaddexp and in_type != .float16 and in_type != .bfloat16 and in_type != .float32) return ext.Error.InvalidDType;
                if (op == .sum and in_type == .bool_) unreachable;
                return dispatchScanTyped(op, in_type, in_type, ctx, enc, d, in, out);
            },
        },
    }
}
