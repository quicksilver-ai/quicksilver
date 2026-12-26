// SPDX-License-Identifier: Apache-2.0
//! Stock MLX 0.33.0 `Arange` on Metal: `mlx/backend/metal/primitives.cpp:22-62`, run from MLX's own
//! `arange.metal` (unit `kg_ops_mlx_arange`).

const ext = @import("quicksilver").ext;
const root = @import("quicksilver");
const stock_binary = @import("stock_binary.zig");
const sk = @import("stock_kernel.zig");

/// `"arange" + type_to_name(out)`. Stock has one kernel per dtype and no other choice.
pub fn kernelName(dt: ext.DType) sk.KernelName {
    return .print("arange{s}", .{stock_binary.type_to_name(dt)});
}

/// `scalars` are the bits of `start` and `(start + step) - start` in the output dtype
/// (`arange_set_scalars`), in the low bytes.
pub fn encodeArange(ctx: *root.Context, enc: *ext.Encoder, out: ext.Tensor, scalars: [2]u64) ext.Error!void {
    const n: u32 = @intCast(out.elemCount());
    switch (out.dtype) {
        .bool_ => return ext.Error.InvalidDType, // "[Arange::eval_gpu] Does not support bool"
        inline else => |dt| {
            const K = sk.Kernels(.kg_ops_mlx_arange, &.{}, &.{dt}, &.{"arange" ++ comptime stock_binary.type_to_name(dt)});
            const name = kernelName(dt);
            const bound = try K.bind(ctx, enc, name.sliceZ(), .{}, .{out}, n);
            for (scalars, 0..) |bits, slot| try enc.setBytes(&bits, dt.byteSize(), @intCast(slot));
            try enc.setTensor(out, 2);
            try enc.launchThreads(bound.v.ticket(), .{ n, 1, 1 }, .{ @min(n, bound.max_threads), 1, 1 });
        },
    }
}
