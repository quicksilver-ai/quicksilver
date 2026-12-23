// SPDX-License-Identifier: Apache-2.0
//! Stock MLX 0.33.0 `LogSumExp` on Metal: `mlx/backend/metal/logsumexp.cpp`, run from MLX's own
//! `logsumexp.metal` (unit `kg_ops_mlx_logsumexp`).

const ext = @import("../ext/root.zig");
const root = @import("../root.zig");
const stock_binary = @import("stock_binary.zig");
const sk = @import("stock_kernel.zig");

/// logsumexp.cpp:13.
pub const LOGSUMEXP_LOOPED_LIMIT = 4096;

/// The kernel of logsumexp.cpp:77-79.
pub fn kernelName(dt: ext.DType, axis_size: u32) sk.KernelName {
    const kind = if (axis_size > LOGSUMEXP_LOOPED_LIMIT) "looped" else "block";
    return .print("{s}_logsumexp_{s}", .{ kind, stock_binary.type_to_name(dt) });
}

/// logsumexp.cpp:81-107. `in` is the first element of a contiguous input whose last axis has
/// stride 1; `out` holds one element per row of its `out.elemCount() * axis_size` elements.
pub fn encodeLogSumExp(ctx: *root.Context, enc: *ext.Encoder, in: ext.Tensor, out: ext.Tensor, axis_size: u32) ext.Error!void {
    const name = kernelName(out.dtype, axis_size);
    switch (out.dtype) {
        inline .float32, .float16, .bfloat16 => |dt| {
            const K = sk.Kernels(.kg_ops_mlx_logsumexp, &.{dt}, &.{dt}, sk.namesWithSuffix(
                &.{ "block_logsumexp_", "looped_logsumexp_" },
                stock_binary.type_to_name(dt),
            ));
            const n_rows = out.elemCount();
            const bound = try K.bind(ctx, enc, name.sliceZ(), .{in}, .{out}, n_rows);
            const simd_size = 32;
            const n_reads = 4;
            const group: u32 = if (axis_size <= LOGSUMEXP_LOOPED_LIMIT) blk: {
                const needed = (axis_size + n_reads - 1) / n_reads;
                break :blk simd_size * ((needed + simd_size - 1) / simd_size);
            } else bound.max_threads;
            const axis: i32 = @intCast(axis_size);
            var slices: sk.RowSlices = .{ .n_rows = n_rows, .group_size = group };
            while (slices.next()) |s| {
                try enc.setValue(i32, &axis, 2);
                try enc.setTensorReadOnly(try in.advanceBytes(s.start * axis_size * dt.byteSize()), 0);
                try enc.setTensor(try out.advanceBytes(s.start * dt.byteSize()), 1);
                try enc.launchThreads(bound.v.ticket(), .{ s.rows * group, 1, 1 }, .{ group, 1, 1 });
            }
        },
        else => return ext.Error.InvalidDType, // "[logsumexp] Does not support non-floating point types."
    }
}
