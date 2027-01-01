// SPDX-License-Identifier: Apache-2.0
//! Single route & encoder owner for Stock MLX v0.33.0 `DynamicSlice` and `DynamicSliceUpdate`
//! (`mlx/ops.cpp:766-886,938-966`, `mlx/backend/gpu/primitives.cpp:93-157`,
//! `mlx/backend/metal/slicing.cpp:40-98`, #1369).
//!
//! All 8 integer index instantiations of `compute_dynamic_offset_<dtype>` are precompiled in
//! `packages/quickgroup-ops/kernels/qs_mlx_slicing.metal` (`.kg_ops_mlx_slicing`), and the dynamic
//! copy dispatches through `stock_copy.encodeCopyDynamicInplace` (`.kg_ops_mlx_copy`).

const std = @import("std");
const ext = @import("quicksilver").ext;
const root = @import("quicksilver");
const stock_binary = @import("stock_binary.zig");
const stock_contract = @import("stock_contract.zig");

/// Stock MLX `issubdtype(dtype, integer)` (`mlx/dtype.h`): signed and unsigned integers (not bool).
pub fn isIntegerDType(dt: ext.DType) bool {
    return switch (dt) {
        .uint8, .uint16, .uint32, .uint64, .int8, .int16, .int32, .int64 => true,
        .bool_, .float16, .bfloat16, .float32 => false,
    };
}

pub const NormalizedDynamicSlice = struct {
    axes: [ext.types.MAX_DIMS]i32 = @splat(0),
    n_axes: usize = 0,

    pub fn axesSlice(self: *const NormalizedDynamicSlice) []const i32 {
        return self.axes[0..self.n_axes];
    }
};

/// Stock MLX v0.33.0 `normalize_dynamic_slice_inputs` (`mlx/ops.cpp:766-813`).
pub fn normalizeDynamicSliceInputs(
    a_ndim: usize,
    start_ndim: usize,
    start_size: u64,
    start_dt: ext.DType,
    axes_raw: []const c_int,
) ext.Error!NormalizedDynamicSlice {
    if (a_ndim > ext.types.MAX_DIMS) return ext.Error.InvalidShape;
    if (start_size > a_ndim) return ext.Error.InvalidShape;
    if (start_ndim > 1) return ext.Error.InvalidShape;
    if (start_size != axes_raw.len) return ext.Error.InvalidShape;
    if (!isIntegerDType(start_dt)) return ext.Error.InvalidDType;

    var out: NormalizedDynamicSlice = .{ .n_axes = axes_raw.len };
    var seen_mask: u16 = 0;
    const nd_i64: i64 = @intCast(a_ndim);
    for (axes_raw, 0..) |ax, i| {
        const ax64: i64 = ax;
        const new_ax = if (ax64 < 0) ax64 + nd_i64 else ax64;
        if (new_ax < 0 or new_ax >= nd_i64) return ext.Error.InvalidShape;
        const bit: u16 = @as(u16, 1) << @intCast(new_ax);
        if ((seen_mask & bit) != 0) return ext.Error.InvalidShape;
        seen_mask |= bit;
        out.axes[i] = @intCast(new_ax);
    }
    return out;
}

/// Stock MLX v0.33.0 `slice` dynamic `slice_size` check (`mlx/ops.cpp:862-876`).
pub fn validateDynamicSliceSize(
    a_shape: []const i32,
    slice_size: []const c_int,
) ext.Error![ext.types.MAX_DIMS]i32 {
    if (slice_size.len != a_shape.len) return ext.Error.InvalidShape;
    var out: [ext.types.MAX_DIMS]i32 = @splat(0);
    for (a_shape, 0..) |dim, i| {
        const sz: i64 = slice_size[i];
        if (sz < 0 or sz > dim) return ext.Error.InvalidShape;
        out[i] = @intCast(sz);
    }
    return out;
}

/// Stock MLX v0.33.0 `slice_update` dynamic broadcast shape (`mlx/ops.cpp:946-959`).
pub fn computeDynamicSliceUpdateShape(
    src_shape: []const i32,
    upd_shape: []const i32,
    norm_axes: []const i32,
) ext.Error![ext.types.MAX_DIMS]i32 {
    const nd = src_shape.len;
    if (nd > ext.types.MAX_DIMS or upd_shape.len > nd) return ext.Error.InvalidShape;
    const dim_diff = nd - upd_shape.len;
    var out: [ext.types.MAX_DIMS]i32 = @splat(0);
    for (0..dim_diff) |d| {
        out[d] = src_shape[d];
    }
    for (dim_diff..nd) |d| {
        out[d] = @min(upd_shape[d - dim_diff], src_shape[d]);
    }
    for (norm_axes) |ax| {
        if (ax < 0 or @as(usize, @intCast(ax)) >= nd) return ext.Error.InvalidShape;
        const ax_u: usize = @intCast(ax);
        if (ax_u < dim_diff) {
            out[ax_u] = 1;
        }
    }
    return out;
}

/// Stock MLX v0.33.0 `compute_dynamic_offset` (`mlx/backend/metal/slicing.cpp:66-98`).
/// Caller guarantees `indices_t` is row-contiguous, `axes.len > 0`, `strides.len > 0`, and
/// `offset_t` is a 1-element `int64` output tensor.
pub fn encodeComputeDynamicOffset(
    ctx: *root.Context,
    enc: *ext.Encoder,
    indices_t: ext.Tensor,
    offset_t: ext.Tensor,
    strides: []const i64,
    axes: []const i32,
) ext.Error!void {
    if (axes.len == 0 or strides.len == 0) return ext.Error.InvalidShape;
    switch (indices_t.dtype) {
        inline .uint8, .uint16, .uint32, .uint64, .int8, .int16, .int32, .int64 => |dt| {
            const kname = comptime std.fmt.comptimePrint("compute_dynamic_offset_{s}", .{stock_binary.type_to_name(dt)});
            const b = try stock_contract.bindInOut(
                dt,
                .int64,
                &.{kname},
                ctx,
                enc,
                .{ .unit = .kg_ops_mlx_slicing, .name = kname },
                indices_t,
                offset_t,
                .{ .in = axes.len, .out = 1 },
            );
            var n_axes: i32 = @intCast(axes.len);
            try enc.setBytes(@ptrCast(strides.ptr), strides.len * @sizeOf(i64), 2);
            try enc.setBytes(@ptrCast(axes.ptr), axes.len * @sizeOf(i32), 3);
            try enc.setValue(i32, &n_axes, 4);
            try enc.launchThreads(b.v.ticket(), .{ 1, 1, 1 }, .{ 1, 1, 1 });
        },
        else => return ext.Error.InvalidDType,
    }
}
