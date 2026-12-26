// SPDX-License-Identifier: Apache-2.0
//! Stock MLX 0.33.0 `Select` on Metal: `mlx/backend/metal/ternary.cpp`.
//!
//! 1. `decideSelect`: stock's choice of kernel, output layout and grid.
//! 2. `encodeSelect`: runs that kernel from MLX's own `ternary.metal` (unit `kg_ops_mlx_ternary`).

const std = @import("std");
const ext = @import("quicksilver").ext;
const root = @import("quicksilver");
const stock_binary = @import("stock_binary.zig");
const sk = @import("stock_kernel.zig");

/// `TernaryOpType` (mlx/backend/common/ternary.h:12-18).
pub const TernaryOpType = enum {
    ScalarScalarScalar,
    VectorVectorVector,
    VectorVectorScalar,
    VectorScalarVector,
    General,
};

pub const Operand = struct {
    strides: sk.Strides,
    layout: stock_binary.ArrayLayout,
};

/// `get_ternary_op_type` (mlx/backend/common/ternary.h:20-46).
pub fn get_ternary_op_type(a: stock_binary.ArrayLayout, b: stock_binary.ArrayLayout, c: stock_binary.ArrayLayout) TernaryOpType {
    if (a.data_size == 1 and b.data_size == 1 and c.data_size == 1) return .ScalarScalarScalar;
    if ((a.row_contiguous and b.row_contiguous and c.row_contiguous) or
        (a.col_contiguous and b.col_contiguous and c.col_contiguous)) return .VectorVectorVector;
    if (b.data_size == 1 and a.row_contiguous and c.row_contiguous) return .VectorScalarVector;
    if (c.data_size == 1 and a.row_contiguous and b.row_contiguous) return .VectorVectorScalar;
    return .General;
}

pub const Decision = struct {
    topt: TernaryOpType,
    large: bool,
    work_per_thread: u32,
    name: sk.KernelName,
    /// Elements the output buffer holds. `set_ternary_op_output_data` (ternary.h:48-91) gives the
    /// output `b`'s layout for the first two types and a row-major one otherwise.
    out_data_size: u64,
    out_like_b: bool,
    collapsed: sk.Collapsed(4) = .{},
    is_complex64: bool = false,
};

/// `ternary_op_gpu_inplace` (mlx/backend/metal/ternary.cpp:11-74), up to the kernel name. `a`, `b`
/// and `c` are broadcast to `shape`; `dt` is the dtype of `b` and `c`.
pub fn decideSelect(dt: ext.DType, shape: []const i32, a: Operand, b: Operand, c: Operand) Decision {
    return decideSelectWithName(dt, false, shape, a, b, c);
}

/// Complex64 variant of `decideSelect` (8-byte `.uint64` GPU carrier, Stock `"complex64"` kernel).
pub fn decideSelectComplex64(shape: []const i32, a: Operand, b: Operand, c: Operand) Decision {
    return decideSelectWithName(.uint64, true, shape, a, b, c);
}

fn decideSelectWithName(dt: ext.DType, is_complex64: bool, shape: []const i32, a: Operand, b: Operand, c: Operand) Decision {
    const int32_max = std.math.maxInt(i32);
    var size: u64 = 1;
    for (shape) |d| size *= @intCast(d);

    const topt = get_ternary_op_type(a.layout, b.layout, c.layout);
    var d: Decision = .{
        .topt = topt,
        .large = false,
        .work_per_thread = 1,
        .name = undefined,
        .out_data_size = switch (topt) {
            .ScalarScalarScalar => 1,
            .VectorVectorVector => b.layout.data_size,
            else => size,
        },
        .out_like_b = topt == .ScalarScalarScalar or topt == .VectorVectorVector,
        .is_complex64 = is_complex64,
    };

    const tn = if (is_complex64) "complex64" else stock_binary.type_to_name(dt);
    if (topt == .General) {
        var out_strides: sk.Strides = @splat(0);
        var st: i64 = 1;
        var i = shape.len;
        while (i > 0) {
            i -= 1;
            out_strides[i] = st;
            st *= shape[i];
        }
        d.collapsed = sk.collapse_contiguous_dims(4, shape, .{ a.strides, b.strides, c.strides, out_strides });
        d.large = a.layout.data_size > int32_max or b.layout.data_size > int32_max or
            c.layout.data_size > int32_max or size > int32_max;
        d.work_per_thread = if (d.large) 4 else 2;
        const large = if (d.large) "large" else "";
        d.name = if (d.collapsed.ndim <= 3)
            .print("g{d}{s}_Select{s}", .{ d.collapsed.ndim, large, tn })
        else
            .print("gn{d}{s}_Select{s}", .{ d.work_per_thread, large, tn });
        return d;
    }

    d.large = d.out_data_size > int32_max;
    d.work_per_thread = stock_binary.get_work_per_thread(dt, d.out_data_size);
    const prefix = switch (topt) {
        .VectorScalarVector => "sv",
        .VectorVectorScalar => "vs",
        else => "v",
    };
    const suffix = if (d.large) "2" else if (d.work_per_thread > 1) "n" else "";
    d.name = .print("{s}{s}_Select{s}", .{ prefix, suffix, tn });
    return d;
}

const name_prefixes = [_][]const u8{
    "v_",        "v2_",       "vs_",       "vs2_",      "sv_", "sv2_", "g1_", "g2_", "g3_", "gn2_",
    "g1large_",  "g2large_",  "g3large_",  "gn4large_",
};
// `instantiate_ternary_all` adds these for every type below 8 bytes (kernels/ternary.metal:28-31).
const narrow_prefixes = [_][]const u8{ "vn_", "vsn_", "svn_" };

fn KernelsFor(comptime dt: ext.DType) type {
    const prefixes: []const []const u8 = if (dt.byteSize() < 8) &(name_prefixes ++ narrow_prefixes) else &name_prefixes;
    return sk.Kernels(.kg_ops_mlx_ternary, &.{ .bool_, dt, dt }, &.{dt}, sk.namesWithSuffix(prefixes, "Select" ++ stock_binary.type_to_name(dt)));
}

const KernelsForComplex64 = sk.Kernels(.kg_ops_mlx_ternary, &.{ .bool_, .uint64, .uint64 }, &.{.uint64}, sk.namesWithSuffix(&name_prefixes, "Selectcomplex64"));

/// `ternary_op_gpu_inplace` (mlx/backend/metal/ternary.cpp:76-136). `out` has the
/// output's stock layout: `b`'s, or row-major.
pub fn encodeSelect(
    ctx: *root.Context,
    enc: *ext.Encoder,
    d: Decision,
    a: ext.Tensor,
    b: ext.Tensor,
    c: ext.Tensor,
    out: ext.Tensor,
) ext.Error!void {
    const bound = if (d.is_complex64)
        try KernelsForComplex64.bind(ctx, enc, d.name.sliceZ(), .{ a, b, c }, .{out}, d.out_data_size)
    else switch (out.dtype) {
        inline else => |dt| try KernelsFor(dt).bind(ctx, enc, d.name.sliceZ(), .{ a, b, c }, .{out}, d.out_data_size),
    };
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(b, 1);
    try enc.setTensorReadOnly(c, 2);
    try enc.setTensor(out, 3);

    if (d.topt == .General) {
        const nd = d.collapsed.ndim;
        const shape = d.collapsed.shape;
        var dim0: u64 = if (nd > 0) @intCast(shape[nd - 1]) else 1;
        const dim1: u64 = if (nd > 1) @intCast(shape[nd - 2]) else 1;
        const rest = d.out_data_size / (dim0 * dim1);
        if (nd > 3) {
            const ndim: i32 = @intCast(nd);
            try enc.setValue([ext.types.MAX_DIMS]i32, &shape, 4);
            for (0..3) |i| try enc.setValue(sk.Strides, &d.collapsed.strides[i], @intCast(5 + i));
            try enc.setValue(i32, &ndim, 8);
            dim0 = (dim0 + d.work_per_thread - 1) / d.work_per_thread;
        } else {
            for (0..3) |i| try enc.setValue(sk.Strides, &d.collapsed.strides[i], @intCast(4 + i));
        }
        if (bound.max_threads != 1024) return ext.Error.ThreadgroupSizeExceeded; // "[Metal::ternary] Must use 1024 sized block"
        const grid: [3]u32 = .{ @intCast(dim0), @intCast(dim1), @intCast(rest) };
        return enc.launchThreads(bound.v.ticket(), grid, stock_binary.get_block_dims_common(grid[0], grid[1], grid[2], 10));
    }

    const nthreads = (d.out_data_size + d.work_per_thread - 1) / d.work_per_thread;
    const group: u32 = @intCast(@min(bound.max_threads, nthreads));
    if (d.large) {
        const size: i64 = @intCast(d.out_data_size);
        try enc.setValue(i64, &size, 4);
        const grid = try sk.get_2d_grid_dims_divisor(out.shapeSlice(), out.stridesSlice(), d.work_per_thread);
        return enc.launchThreads(bound.v.ticket(), .{ grid[0], grid[1], 1 }, .{ group, 1, 1 });
    }
    const size: i32 = @intCast(d.out_data_size);
    try enc.setValue(i32, &size, 4);
    return enc.launchThreads(bound.v.ticket(), .{ @intCast(nthreads), 1, 1 }, .{ group, 1, 1 });
}
