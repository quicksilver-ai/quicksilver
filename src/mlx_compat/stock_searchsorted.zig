// SPDX-License-Identifier: Apache-2.0
//! Stock MLX 0.33.0 `SearchSorted` on Metal: `mlx/backend/metal/sort.cpp:391-441`, run from MLX's
//! own `searchsorted.metal` (unit `kg_ops_mlx_searchsorted`).

const std = @import("std");
const ext = @import("../ext/root.zig");
const root = @import("../root.zig");
const stock_binary = @import("stock_binary.zig");
const sk = @import("stock_kernel.zig");

/// The kernel of sort.cpp:422-423.
pub fn kernelName(dt: ext.DType, right: bool) sk.KernelName {
    return .print("searchsorted_{s}_{s}", .{ stock_binary.type_to_name(dt), if (right) "right" else "left" });
}

pub fn kernelNameComplex64(right: bool) sk.KernelName {
    return .print("searchsorted_complex64_{s}", .{if (right) "right" else "left"});
}

/// Stock MLX `searchsorted_complex64_{left,right}` (`searchsorted.metal:28`).
/// `a` and `v` are `complex64` GPU storage tensors (8-byte `.uint64` carrier); runs MLX's complex64 kernel.
pub fn encodeSearchSortedComplex64(ctx: *root.Context, enc: *ext.Encoder, a: ext.Tensor, v: ext.Tensor, out: ext.Tensor, right: bool) ext.Error!void {
    const name = kernelNameComplex64(right);
    const K = sk.Kernels(.kg_ops_mlx_searchsorted, &.{ .uint64, .uint64 }, &.{.uint32}, &.{
        "searchsorted_complex64_left",
        "searchsorted_complex64_right",
    });
    const bound = try K.bind(ctx, enc, name.sliceZ(), .{ a, v }, .{out}, out.elemCount());
    const n: u32 = std.math.cast(u32, a.elemCount()) orelse return ext.Error.InvalidShape;
    const a_stride: i64 = a.strides[0];
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(v, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(u32, &n, 3);
    try enc.setValue(i64, &a_stride, 4);
    const grid = try sk.get_2d_grid_dims(out.shapeSlice(), out.stridesSlice());
    const group: u32 = @intCast(@min(bound.max_threads, out.elemCount()));
    try enc.launchThreads(bound.v.ticket(), .{ grid[0], grid[1], 1 }, .{ group, 1, 1 });
}

/// `a` is the 1-D sequence, with any stride; `v` and `out` are row-contiguous and not empty.
pub fn encodeSearchSorted(ctx: *root.Context, enc: *ext.Encoder, a: ext.Tensor, v: ext.Tensor, out: ext.Tensor, right: bool) ext.Error!void {
    const name = kernelName(a.dtype, right);
    switch (a.dtype) {
        inline else => |dt| {
            const tn = comptime stock_binary.type_to_name(dt);
            const K = sk.Kernels(.kg_ops_mlx_searchsorted, &.{ dt, dt }, &.{.uint32}, &.{
                "searchsorted_" ++ tn ++ "_left",
                "searchsorted_" ++ tn ++ "_right",
            });
            const bound = try K.bind(ctx, enc, name.sliceZ(), .{ a, v }, .{out}, out.elemCount());
            const n: u32 = std.math.cast(u32, a.elemCount()) orelse return ext.Error.InvalidShape;
            const a_stride: i64 = a.strides[0];
            try enc.setTensorReadOnly(a, 0);
            try enc.setTensorReadOnly(v, 1);
            try enc.setTensor(out, 2);
            try enc.setValue(u32, &n, 3);
            try enc.setValue(i64, &a_stride, 4);
            const grid = try sk.get_2d_grid_dims(out.shapeSlice(), out.stridesSlice());
            const group: u32 = @intCast(@min(bound.max_threads, out.elemCount()));
            try enc.launchThreads(bound.v.ticket(), .{ grid[0], grid[1], 1 }, .{ group, 1, 1 });
        },
    }
}
