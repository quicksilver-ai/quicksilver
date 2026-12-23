// SPDX-License-Identifier: Apache-2.0
//! Stock MLX 0.33.0 `DivMod` on Metal: the two-output side of `mlx/backend/metal/binary.cpp`, run
//! from MLX's own `binary_two.metal` (unit `kg_ops_mlx_binary_two`). The choice of kernel is the
//! one-output ops' (`stock_binary.zig`), made from the operands' real layouts.

const std = @import("std");
const ext = @import("../ext/root.zig");
const root = @import("../root.zig");
const sb = @import("stock_binary.zig");
const sk = @import("stock_kernel.zig");

pub const Operand = struct {
    strides: sk.Strides,
    layout: sb.ArrayLayout,
};

/// Whose layout both outputs take (`set_binary_op_output_data`, mlx/backend/common/binary.h:37-97).
pub const OutLayout = enum { a, b, row_major };

pub const Decision = struct {
    bopt: sb.BinaryOpType,
    large: bool,
    work_per_thread: u32,
    name: sk.KernelName,
    out: OutLayout,
    out_data_size: u64,
    collapsed: sk.Collapsed(3) = .{},
};

/// `binary_op_gpu_inplace` (mlx/backend/metal/binary.cpp:66-105), up to the kernel name.
pub fn decideDivMod(dt: ext.DType, shape: []const i32, a: Operand, b: Operand) Decision {
    const int32_max = std.math.maxInt(i32);
    var size: u64 = 1;
    for (shape) |dim| size *= @intCast(dim);
    const bopt = sb.get_binary_op_type(a.layout, b.layout);
    var d: Decision = .{
        .bopt = bopt,
        .large = false,
        .work_per_thread = 1,
        .name = undefined,
        .out = switch (bopt) {
            .ScalarScalar, .VectorScalar, .VectorVector => .a,
            .ScalarVector => .b,
            .General => .row_major,
        },
        .out_data_size = switch (bopt) {
            .ScalarScalar => 1,
            .VectorScalar, .VectorVector => a.layout.data_size,
            .ScalarVector => b.layout.data_size,
            .General => size,
        },
    };
    if (bopt == .General) {
        var out_strides: sk.Strides = @splat(0);
        var st: i64 = 1;
        var i = shape.len;
        while (i > 0) {
            i -= 1;
            out_strides[i] = st;
            st *= shape[i];
        }
        d.collapsed = sk.collapse_contiguous_dims(3, shape, .{ a.strides, b.strides, out_strides });
        d.large = a.layout.data_size > int32_max or b.layout.data_size > int32_max or size > int32_max;
        d.work_per_thread = if (d.large) 4 else 2;
    } else {
        d.large = d.out_data_size > std.math.maxInt(u32);
        d.work_per_thread = sb.get_work_per_thread(dt, d.out_data_size);
    }
    const name = sb.get_kernel_name(&d.name.buf, bopt, .divmod, dt, d.large, d.collapsed.ndim, d.work_per_thread);
    d.name.len = name.len;
    return d;
}

const name_prefixes = [_][]const u8{
    "ss_", "sv_", "vs_", "vv_", "sv2_",     "vs2_",     "vv2_",      "gn2_",
    "g1_", "g2_", "g3_", "g1large_", "g2large_", "g3large_", "gn4large_",
};
// `instantiate_binary_all` adds these for every type below 8 bytes (kernels/binary_two.metal:12-15).
const narrow_prefixes = [_][]const u8{ "svn_", "vsn_", "vvn_" };

fn KernelsFor(comptime dt: ext.DType) type {
    const prefixes: []const []const u8 = if (dt.byteSize() < 8) &(name_prefixes ++ narrow_prefixes) else &name_prefixes;
    return sk.Kernels(.kg_ops_mlx_binary_two, &.{ dt, dt }, &.{ dt, dt }, sk.namesWithSuffix(prefixes, "DivMod" ++ sb.type_to_name(dt)));
}

/// `binary_op_gpu_inplace` (mlx/backend/metal/binary.cpp:107-166). Each output holds
/// `d.out_data_size` elements; `out_shape` and `out_strides` are the output arrays'.
pub fn encodeDivMod(
    ctx: *root.Context,
    enc: *ext.Encoder,
    d: Decision,
    a: ext.Tensor,
    b: ext.Tensor,
    outs: [2]ext.Tensor,
    out_shape: []const i32,
    out_strides: []const i64,
) ext.Error!void {
    const bound = switch (a.dtype) {
        inline else => |dt| try KernelsFor(dt).bind(ctx, enc, d.name.sliceZ(), .{ a, b }, outs, d.out_data_size),
    };
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(b, 1);
    try enc.setTensor(outs[0], 2);
    try enc.setTensor(outs[1], 3);

    if (d.bopt == .General) {
        const nd = d.collapsed.ndim;
        const shape = d.collapsed.shape;
        var dim0: u64 = if (nd > 0) @intCast(shape[nd - 1]) else 1;
        const dim1: u64 = if (nd > 1) @intCast(shape[nd - 2]) else 1;
        const rest = d.out_data_size / (dim0 * dim1);
        if (nd > 3) {
            const ndim: i32 = @intCast(nd);
            try enc.setValue([ext.types.MAX_DIMS]i32, &shape, 4);
            try enc.setValue(sk.Strides, &d.collapsed.strides[0], 5);
            try enc.setValue(sk.Strides, &d.collapsed.strides[1], 6);
            try enc.setValue(i32, &ndim, 7);
            dim0 = (dim0 + d.work_per_thread - 1) / d.work_per_thread;
        } else {
            try enc.setValue(sk.Strides, &d.collapsed.strides[0], 4);
            try enc.setValue(sk.Strides, &d.collapsed.strides[1], 5);
        }
        if (bound.max_threads != 1024) return ext.Error.ThreadgroupSizeExceeded; // "[Metal::binary] Must use 1024 sized block"
        const grid: [3]u32 = .{ @intCast(dim0), @intCast(dim1), @intCast(rest) };
        return enc.launchThreads(bound.v.ticket(), grid, sb.get_block_dims_common(grid[0], grid[1], grid[2], 10));
    }

    const nthreads = (d.out_data_size + d.work_per_thread - 1) / d.work_per_thread;
    const group: u32 = @intCast(@min(bound.max_threads, nthreads));
    if (d.large) {
        const size: i64 = @intCast(d.out_data_size);
        try enc.setValue(i64, &size, 4);
        const grid = try sk.get_2d_grid_dims_divisor(out_shape, out_strides, d.work_per_thread);
        return enc.launchThreads(bound.v.ticket(), .{ grid[0], grid[1], 1 }, .{ group, 1, 1 });
    }
    const size: u32 = @intCast(d.out_data_size);
    try enc.setValue(u32, &size, 4);
    return enc.launchThreads(bound.v.ticket(), .{ @intCast(nthreads), 1, 1 }, .{ group, 1, 1 });
}
