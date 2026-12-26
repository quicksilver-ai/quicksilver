// SPDX-License-Identifier: Apache-2.0
//! Stock MLX 0.33.0 `fast::CrossEntropy` on Metal: `mlx/backend/metal/cross_entropy.cpp:46-86`, run
//! from MLX's own `cross_entropy.metal` (unit `kg_ops_mlx_cross_entropy`).

const std = @import("std");
const ext = @import("quicksilver").ext;
const root = @import("quicksilver");
const stock_binary = @import("stock_binary.zig");
const sk = @import("stock_kernel.zig");

/// mlx/backend/metal/kernels/defines.h:17.
const CROSS_ENTROPY_N_READS = 4;

pub fn kernelName(dt: ext.DType) sk.KernelName {
    return .print("cross_entropy_{s}", .{stock_binary.type_to_name(dt)});
}

/// `cross_entropy_threadgroup_size` (cross_entropy.cpp:16-27).
fn threadgroupSize(max_threads: u32, axis_size: u32) u32 {
    const simd_size = 32;
    const tg_max = (max_threads / simd_size) * simd_size;
    const needed = (axis_size + CROSS_ENTROPY_N_READS - 1) / CROSS_ENTROPY_N_READS;
    return std.math.clamp(((needed + simd_size - 1) / simd_size) * simd_size, simd_size, tg_max);
}

/// `in` (rows of `axis_size` logits) and `targets` (int32) are row-contiguous; `out` is float32.
pub fn encodeCrossEntropy(ctx: *root.Context, enc: *ext.Encoder, in: ext.Tensor, targets: ext.Tensor, out: ext.Tensor) ext.Error!void {
    const axis_size: u32 = @intCast(in.shape[in.ndim - 1]);
    const n_rows = out.elemCount();
    const name = kernelName(in.dtype);
    switch (in.dtype) {
        inline .float32, .float16, .bfloat16 => |dt| {
            const K = sk.Kernels(.kg_ops_mlx_cross_entropy, &.{ dt, .int32 }, &.{.float32}, &.{"cross_entropy_" ++ comptime stock_binary.type_to_name(dt)});
            const bound = try K.bind(ctx, enc, name.sliceZ(), .{ in, targets }, .{out}, n_rows);
            const group = threadgroupSize(bound.max_threads, axis_size);
            const axis: i32 = @intCast(axis_size);
            var slices: sk.RowSlices = .{ .n_rows = n_rows, .group_size = group };
            while (slices.next()) |s| {
                try enc.setValue(i32, &axis, 3);
                try enc.setTensorReadOnly(try in.advanceBytes(s.start * axis_size * dt.byteSize()), 0);
                try enc.setTensorReadOnly(try targets.advanceBytes(s.start * 4), 1);
                try enc.setTensor(try out.advanceBytes(s.start * 4), 2);
                try enc.launchThreads(bound.v.ticket(), .{ s.rows * group, 1, 1 }, .{ group, 1, 1 });
            }
        },
        else => return ext.Error.InvalidDType,
    }
}
