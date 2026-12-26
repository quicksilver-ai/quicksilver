// SPDX-License-Identifier: Apache-2.0
//! Stock MLX 0.33.0 `RandomBits` on Metal: `mlx/backend/metal/primitives.cpp:137-179`, run from
//! MLX's own `random.metal` (unit `kg_ops_mlx_random`). Every other random op is a composition of
//! it (mlx/random.cpp).

const ext = @import("quicksilver").ext;
const root = @import("quicksilver");
const stock_binary = @import("stock_binary.zig");
const sk = @import("stock_kernel.zig");

/// The kernel of primitives.cpp:158.
pub fn kernelName(keys_row_contiguous: bool) [:0]const u8 {
    return if (keys_row_contiguous) "rbitsc" else "rbits";
}

pub fn encodeRandomBits(ctx: *root.Context, enc: *ext.Encoder, keys: ext.Tensor, keys_row_contiguous: bool, out: ext.Tensor) ext.Error!void {
    const num_keys = keys.elemCount() / 2;
    const bytes_per_key: u64 = out.nbytes() / num_keys;
    const out_per_key = (bytes_per_key + 4 - 1) / 4;
    const odd = out_per_key % 2 == 1;
    const rows = out_per_key / 2 + @intFromBool(odd);
    switch (out.dtype) {
        inline .uint8, .uint16, .uint32 => |dt| {
            const K = sk.Kernels(.kg_ops_mlx_random, &.{.uint32}, &.{dt}, &.{ "rbitsc", "rbits" });
            const bound = try K.bind(ctx, enc, kernelName(keys_row_contiguous), .{keys}, .{out}, out.elemCount());
            try enc.setTensorReadOnly(keys, 0);
            try enc.setTensor(out, 1);
            try enc.setValue(bool, &odd, 2);
            try enc.setValue(u64, &bytes_per_key, 3);
            if (!keys_row_contiguous) {
                const ndim: i32 = keys.ndim;
                try enc.setValue(i32, &ndim, 4);
                try enc.setValue([ext.types.MAX_DIMS]i32, &keys.shape, 5);
                try enc.setValue([ext.types.MAX_DIMS]i64, &keys.strides, 6);
            }
            const grid: [3]u32 = .{ @intCast(num_keys), @intCast(rows), 1 };
            try enc.launchThreads(bound.v.ticket(), grid, stock_binary.get_block_dims_common(grid[0], grid[1], 1, 10));
        },
        else => return ext.Error.InvalidDType, // widths are 1, 2 and 4 bytes
    }
}
