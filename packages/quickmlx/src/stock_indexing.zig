// SPDX-License-Identifier: Apache-2.0
//! Single route & encoder owner for Stock MLX v0.33.0 indexing Metal kernels
//! (`mlx/backend/metal/indexing.cpp` + `mlx/backend/metal/kernels/indexing/*.h`, #1369).
//!
//! Structure follows the two-stage Stock MLX routing contract:
//! 1. Stage 1 — Stock MLX v0.33.0 decision functions ported 1-to-1 with original names,
//!    inputs, branch order, and exact `indexing.cpp` file:line references:
//!    - `exceeds_int32` (`indexing.cpp:41-43`)
//!    - `decideGather` (`Gather::eval_gpu`, `indexing.cpp:62-237`: `gather_front` vs `gather`)
//!    - `decideScatter` (`Scatter::eval_gpu`, `indexing.cpp:239-425`: `nwork`, `upd_contig`, `large`)
//!    - `decideGatherAxis` (`GatherAxis::eval_gpu`, `indexing.cpp:427-504`)
//!    - `decideScatterAxis` (`ScatterAxis::eval_gpu`, `indexing.cpp:506-629`)
//!    - `decideMaskedScatter` (`MaskedScatter::eval_gpu`, `indexing.cpp:631-715`)
//!    - `decideSliceUpdateOp` (`SliceUpdate::eval_gpu` with a reduce type, `indexing.cpp:749-860`)
//! 2. Stage 2 — Separate mapping & encoding step that maps Stock's chosen kernel onto the
//!    precompiled AOT Metal units (`kg_ops_mlx_indexing_*`, `.mlx_stock`, `.metal3_2`) validated
//!    through `op_contract`, or compiles the verbatim Stock `jit_indexing.h` template at runtime
//!    on the rare tail outside the precompiled set and counts every tail dispatch via
//!    `jitDispatchCount()`.

const std = @import("std");
const metal_units = @import("metal_units");
const op_contract = @import("op_contract");
const ext = @import("quicksilver").ext;
const root = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const stock_binary = @import("stock_binary.zig");
const stock_kernel = @import("stock_kernel.zig");
const stock_reduce = @import("stock_reduce.zig");

pub const MAX_DIMS: usize = ext.types.MAX_DIMS;
pub const METAL_MAX_INDEX_ARRAYS: usize = 20; // indexing.cpp:22

/// Atomic counter of indexing dispatches that fell outside the precompiled AOT closed set and
/// compiled Stock's verbatim template at runtime. Always 0 for the precompiled hot set.
var g_jit_tail_dispatches: std.atomic.Value(u64) = std.atomic.Value(u64).init(0);

pub fn jitDispatchCount() u64 {
    return g_jit_tail_dispatches.load(.monotonic);
}

pub fn resetJitDispatchCount() void {
    g_jit_tail_dispatches.store(0, .monotonic);
}

/// Names already logged, by hash. A full table stops logging; the counter never stops.
var g_jit_tail_logged: [64]std.atomic.Value(u64) = @splat(std.atomic.Value(u64).init(0));

pub fn firstJitTail(kernel_name: []const u8) bool {
    const h = std.hash.Wyhash.hash(0, kernel_name) | 1;
    for (&g_jit_tail_logged) |*slot| {
        const seen = slot.cmpxchgStrong(0, h, .monotonic, .monotonic) orelse return true;
        if (seen == h) return false;
    }
    return false;
}

/// Counts every dispatch and logs each kernel name once.
fn recordJitTail(kernel_name: []const u8) void {
    _ = g_jit_tail_dispatches.fetchAdd(1, .monotonic);
    if (firstJitTail(kernel_name)) std.debug.print("[stock_indexing] kernel compiled at run time: {s}\n", .{kernel_name});
}

pub const KernelName = struct {
    buf: [96]u8 = @splat(0),
    len: usize = 0,
    pub fn slice(self: *const KernelName) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn sliceZ(self: *const KernelName) [:0]const u8 {
        return self.buf[0..self.len :0];
    }

    pub fn print(comptime fmt: []const u8, args: anytype) KernelName {
        var k: KernelName = .{};
        const s = std.fmt.bufPrint(k.buf[0 .. k.buf.len - 1], fmt, args) catch unreachable;
        k.len = s.len;
        k.buf[k.len] = 0;
        return k;
    }
};

/// Stock MLX v0.33.0 `type_to_name` (`mlx/backend/metal/utils.cpp:8-51`).
pub const type_to_name = stock_reduce.type_to_name;

/// Stock MLX v0.33.0 `get_type_string` (`mlx/backend/metal/utils.cpp:53-89`).
pub fn get_type_string(dt: ext.DType) []const u8 {
    return switch (dt) {
        .bool_ => "bool",
        .uint8 => "uint8_t",
        .uint16 => "uint16_t",
        .uint32 => "uint32_t",
        .uint64 => "uint64_t",
        .int8 => "int8_t",
        .int16 => "int16_t",
        .int32 => "int32_t",
        .int64 => "int64_t",
        .float16 => "half",
        .float32 => "float",
        .bfloat16 => "bfloat16_t",
    };
}

pub fn isIntegralIndexDType(dt: ext.DType) bool {
    return switch (dt) {
        .uint8, .uint16, .uint32, .uint64, .int8, .int16, .int32, .int64 => true,
        .bool_, .float16, .float32, .bfloat16 => false,
    };
}

/// Minimal array metadata read by Stock MLX `indexing.cpp` decision functions.
pub const ArrayMeta = struct {
    ndim: usize,
    shape: [MAX_DIMS]i32,
    strides: [MAX_DIMS]i64,
    size: u64,
    data_size: u64,
    dtype: ext.DType,
    row_contiguous: bool,
    pub fn fromTensor(t: ext.Tensor, data_size: u64) ArrayMeta {
        var shape: [MAX_DIMS]i32 = @splat(0);
        var strides: [MAX_DIMS]i64 = @splat(0);
        for (0..t.ndim) |d| {
            shape[d] = t.shape[d];
            strides[d] = t.strides[d];
        }
        return .{
            .ndim = t.ndim,
            .shape = shape,
            .strides = strides,
            .size = t.elemCount(),
            .data_size = data_size,
            .dtype = t.dtype,
            .row_contiguous = t.isRowContiguous(),
        };
    }
};

/// Stock MLX v0.33.0 `exceeds_int32` (`mlx/backend/metal/indexing.cpp:41-43`).
pub fn exceeds_int32(a: ArrayMeta) bool {
    return a.size > std.math.maxInt(i32) or a.data_size > std.math.maxInt(i32);
}

/// Stock MLX v0.33.0 `Scatter::ReduceType` / `ScatterAxis::ReduceType` (`indexing.cpp:46-59`).
pub const ScatterOp = enum {
    none,
    sum,
    prod,
    max,
    min,
    pub fn opName(self: ScatterOp) []const u8 {
        return switch (self) {
            .none => "none",
            .sum => "sum",
            .prod => "prod",
            .max => "max",
            .min => "min",
        };
    }

    /// Stock `make_op` (`indexing.cpp:46-59`).
    pub fn makeOpType(self: ScatterOp, buf: *[32]u8, dt_str: []const u8) []const u8 {
        return switch (self) {
            .none => "None",
            .sum => std.fmt.bufPrint(buf, "Sum<{s}>", .{dt_str}) catch unreachable,
            .prod => std.fmt.bufPrint(buf, "Prod<{s}>", .{dt_str}) catch unreachable,
            .max => std.fmt.bufPrint(buf, "Max<{s}>", .{dt_str}) catch unreachable,
            .min => std.fmt.bufPrint(buf, "Min<{s}>", .{dt_str}) catch unreachable,
        };
    }
};

pub const KernelBacking = union(enum) {
    precompiled: metal_units.UnitId,
    jit_tail: void,
};

// ============================================================================
// Stage 1: Stock MLX v0.33.0 Decision Functions (1:1 with indexing.cpp)
// ============================================================================

pub const GatherKind = enum {
    gather_front,
    gather_general,
};

pub const GatherPlan = struct {
    kind: GatherKind,
    out_dtype: ext.DType,
    idx_dtype: ?ext.DType,
    nidx: usize,
    idx_ndim: i32,
    large: bool,
    work_per_thread: u32,
    slice_size: u64,
    grid_dims: [3]u32,
    group_dims: [3]u32,
    /// Exact Stock MLX v0.33.0 kernel name (`indexing.cpp:99-104`, `150-156`).
    stock_kernel_name: KernelName,
    /// Precompiled kernel name (identical to `stock_kernel_name` except `gather_general`
    /// clamps `IDX_NDIM` to `min(idx_ndim, 2)` because `gather.h` only tests `==0`, `==1`, `>=2`).
    dispatch_kernel_name: KernelName,
    backing: KernelBacking,
};

fn isGatherMultiIdxPrecompiled(idx_dt: ext.DType) bool {
    return switch (idx_dt) {
        .int16, .int32, .uint32, .int64, .uint64 => true,
        else => false,
    };
}

/// Stock MLX v0.33.0 `Gather::eval_gpu` (`mlx/backend/metal/indexing.cpp:62-237`).
pub fn decideGather(
    src: ArrayMeta,
    indices: []const ArrayMeta,
    axes: []const i32,
    slice_sizes: []const i32,
    out_size: u64,
) ext.Error!GatherPlan {
    const nidx = indices.len;
    if (nidx > METAL_MAX_INDEX_ARRAYS) return ext.Error.UnsupportedOperation;
    if (axes.len != nidx or slice_sizes.len != src.ndim) return ext.Error.InvalidShape;

    var slice_size: u64 = 1;
    for (slice_sizes) |sz| {
        if (sz < 0) return ext.Error.InvalidShape;
        slice_size *= @intCast(sz);
    }

    var large_index = false;
    for (indices) |idx| {
        if (!isIntegralIndexDType(idx.dtype)) return ext.Error.UnsupportedOperation;
        large_index = large_index or exceeds_int32(idx);
    }
    const large_src = exceeds_int32(src);
    const large_out = out_size > std.math.maxInt(i32);
    const large = large_index or large_src or large_out;
    const loc_str: []const u8 = if (large) "int64_t" else "int";
    const idx_dt: ?ext.DType = if (nidx > 0) indices[0].dtype else null;
    const idx_type_name: []const u8 = if (idx_dt) |dt| type_to_name(dt) else "";

    // indexing.cpp:95-145: gather_front fast path.
    if (src.row_contiguous and nidx == 1 and axes[0] == 0 and
        src.ndim > 0 and slice_sizes[0] == 1 and indices[0].row_contiguous and
        src.strides[0] >= 0 and slice_size == @as(u64, @intCast(src.strides[0])))
    {
        const wpt: u32 = if (slice_size > 8 and src.dtype.byteSize() < 4) 2 else 1;
        const kname = KernelName.print("gather_front{s}_{s}_{s}_{d}", .{
            type_to_name(src.dtype),
            idx_type_name,
            loc_str,
            wpt,
        });
        const dim_x_u64 = (slice_size + wpt - 1) / wpt;
        const dim_x = std.math.cast(u32, dim_x_u64) orelse return ext.Error.InvalidShape;
        const dim_y = std.math.cast(u32, indices[0].size) orelse return ext.Error.InvalidShape;
        const group_dims = stock_binary.get_block_dims_common(dim_x, dim_y, 1, 10);
        return .{
            .kind = .gather_front,
            .out_dtype = src.dtype,
            .idx_dtype = idx_dt,
            .nidx = 1,
            .idx_ndim = @intCast(indices[0].ndim),
            .large = large,
            .work_per_thread = wpt,
            .slice_size = slice_size,
            .grid_dims = .{ dim_x, dim_y, 1 },
            .group_dims = group_dims,
            .stock_kernel_name = kname,
            .dispatch_kernel_name = kname,
            .backing = if (!large) .{ .precompiled = .kg_ops_mlx_indexing_gather_front } else .jit_tail,
        };
    }

    // indexing.cpp:147-237: general gather.
    const idx_ndim: i32 = if (nidx > 0) @intCast(indices[0].ndim) else 0;
    const stock_name = KernelName.print("gather{s}{s}_{d}_{d}_{s}", .{
        type_to_name(src.dtype),
        idx_type_name,
        nidx,
        idx_ndim,
        loc_str,
    });

    const in_precompiled = !large and switch (nidx) {
        0 => true,
        1 => true,
        2, 3 => isGatherMultiIdxPrecompiled(idx_dt.?),
        else => false,
    };
    const dispatch_name = if (in_precompiled)
        KernelName.print("gather{s}{s}_{d}_{d}_int", .{
            type_to_name(src.dtype),
            idx_type_name,
            nidx,
            @min(idx_ndim, 2),
        })
    else
        stock_name;

    var dim0_u64: u64 = 1;
    var dim1_u64: u64 = 1;
    if (nidx > 0) {
        if (indices[0].ndim >= 1) {
            dim0_u64 = @intCast(indices[0].shape[0]);
        }
        if (indices[0].ndim >= 2) {
            dim1_u64 = if (dim0_u64 > 0) indices[0].size / dim0_u64 else 0;
        }
    }
    const dim0 = std.math.cast(u32, dim0_u64) orelse return ext.Error.InvalidShape;
    const dim1 = std.math.cast(u32, dim1_u64) orelse return ext.Error.InvalidShape;
    const dim2 = std.math.cast(u32, slice_size) orelse return ext.Error.InvalidShape;
    const group_dims = stock_binary.get_block_dims_common(dim0, dim1, dim2, 10);

    return .{
        .kind = .gather_general,
        .out_dtype = src.dtype,
        .idx_dtype = idx_dt,
        .nidx = nidx,
        .idx_ndim = idx_ndim,
        .large = large,
        .work_per_thread = 1,
        .slice_size = slice_size,
        .grid_dims = .{ dim0, dim1, dim2 },
        .group_dims = group_dims,
        .stock_kernel_name = stock_name,
        .dispatch_kernel_name = dispatch_name,
        .backing = if (in_precompiled) .{ .precompiled = .kg_ops_mlx_indexing_gather } else .jit_tail,
    };
}

pub const GatherAxisPlan = struct {
    out_dtype: ext.DType,
    idx_dtype: ext.DType,
    axis: usize,
    large: bool,
    src_contiguous: bool,
    idx_contiguous: bool,
    grid_dims: [3]u32,
    group_dims: [3]u32,
    kernel_name: KernelName,
    backing: KernelBacking,
};

/// Stock MLX v0.33.0 `GatherAxis::eval_gpu` (`mlx/backend/metal/indexing.cpp:427-504`).
/// Accepts any device index dtype (including `bool` and floats) as Stock MLX does (`ops.cpp:4019-4050`);
/// integer index dtypes hit the precompiled unit while non-integer index dtypes compile via `.jit_tail`.
pub fn decideGatherAxis(src: ArrayMeta, idx: ArrayMeta, axis: usize) ext.Error!GatherAxisPlan {
    if (src.ndim == 0 or axis >= src.ndim or idx.ndim != src.ndim) return ext.Error.InvalidShape;

    const large = exceeds_int32(idx) or exceeds_int32(src);
    const loc_str: []const u8 = if (large) "int64_t" else "int";
    const sc: []const u8 = if (src.row_contiguous) "c" else "nc";
    const ic: []const u8 = if (idx.row_contiguous) "c" else "nc";
    const kname = KernelName.print("gather_axis{s}{s}_{s}{s}{s}", .{
        type_to_name(src.dtype),
        type_to_name(idx.dtype),
        loc_str,
        sc,
        ic,
    });

    var size_pre: u64 = 1;
    var size_post: u64 = 1;
    for (0..axis) |i| size_pre *= @intCast(idx.shape[i]);
    for (axis + 1..idx.ndim) |i| size_post *= @intCast(idx.shape[i]);
    const idx_ax_size = std.math.cast(u32, idx.shape[axis]) orelse return ext.Error.InvalidShape;
    const gx = std.math.cast(u32, size_post) orelse return ext.Error.InvalidShape;
    const gz = std.math.cast(u32, size_pre) orelse return ext.Error.InvalidShape;
    const group_dims = stock_binary.get_block_dims_common(gx, idx_ax_size, gz, 10);

    return .{
        .out_dtype = src.dtype,
        .idx_dtype = idx.dtype,
        .axis = axis,
        .large = large,
        .src_contiguous = src.row_contiguous,
        .idx_contiguous = idx.row_contiguous,
        .grid_dims = .{ gx, idx_ax_size, gz },
        .group_dims = group_dims,
        .kernel_name = kname,
        .backing = if (!large and isIntegralIndexDType(idx.dtype)) .{ .precompiled = .kg_ops_mlx_indexing_gather_axis } else .jit_tail,
    };
}

pub const ScatterAxisPlan = struct {
    out_dtype: ext.DType,
    idx_dtype: ext.DType,
    op: ScatterOp,
    axis: usize,
    large: bool,
    upd_contiguous: bool,
    idx_contiguous: bool,
    is_complex64: bool = false,
    grid_dims: [3]u32,
    group_dims: [3]u32,
    kernel_name: KernelName,
    backing: KernelBacking,
};

/// Stock MLX v0.33.0 `ScatterAxis::eval_gpu` (`mlx/backend/metal/indexing.cpp:506-629`) for
/// `complex64` (`Sum` only; `None`/`Prod`/`Max`/`Min` are refused on GPU as in Stock).
pub fn decideScatterAxisComplex64(
    src: ArrayMeta,
    idx: ArrayMeta,
    upd: ArrayMeta,
    axis: usize,
    op: ScatterOp,
) ext.Error!ScatterAxisPlan {
    if (src.dtype != .uint64 or op != .sum) return ext.Error.UnsupportedOperation;
    if (src.ndim == 0 or axis >= src.ndim or idx.ndim != src.ndim or upd.ndim != src.ndim)
        return ext.Error.InvalidShape;

    const large = exceeds_int32(idx) or src.size > std.math.maxInt(i32) or exceeds_int32(upd);
    const loc_str: []const u8 = if (large) "int64_t" else "int";
    const uc: []const u8 = if (upd.row_contiguous) "c" else "nc";
    const ic: []const u8 = if (idx.row_contiguous) "c" else "nc";
    const kname = KernelName.print("scatter_axiscomplex64{s}_{s}_{s}{s}{s}", .{
        type_to_name(idx.dtype),
        op.opName(),
        loc_str,
        uc,
        ic,
    });

    var size_pre: u64 = 1;
    var size_post: u64 = 1;
    for (0..axis) |i| size_pre *= @intCast(idx.shape[i]);
    for (axis + 1..idx.ndim) |i| size_post *= @intCast(idx.shape[i]);
    const idx_ax_size = std.math.cast(u32, idx.shape[axis]) orelse return ext.Error.InvalidShape;
    const gx = std.math.cast(u32, size_post) orelse return ext.Error.InvalidShape;
    const gz = std.math.cast(u32, size_pre) orelse return ext.Error.InvalidShape;
    const group_dims = stock_binary.get_block_dims_common(gx, idx_ax_size, gz, 10);

    return .{
        .out_dtype = .uint64,
        .idx_dtype = idx.dtype,
        .op = op,
        .axis = axis,
        .large = large,
        .upd_contiguous = upd.row_contiguous,
        .idx_contiguous = idx.row_contiguous,
        .is_complex64 = true,
        .grid_dims = .{ gx, idx_ax_size, gz },
        .group_dims = group_dims,
        .kernel_name = kname,
        .backing = if (!large and isIntegralIndexDType(idx.dtype)) .{ .precompiled = .kg_ops_mlx_indexing_scatter_axis_sum } else .jit_tail,
    };
}

/// Stock MLX v0.33.0 `ScatterAxis::eval_gpu` (`mlx/backend/metal/indexing.cpp:506-629`).
pub fn decideScatterAxis(
    src: ArrayMeta,
    idx: ArrayMeta,
    upd: ArrayMeta,
    axis: usize,
    op: ScatterOp,
) ext.Error!ScatterAxisPlan {
    // indexing.cpp:507-513: 8-byte output types not supported on GPU.
    if (src.dtype.byteSize() == 8) return ext.Error.UnsupportedOperation;
    if (op != .none and op != .sum) return ext.Error.UnsupportedOperation;
    if (src.ndim == 0 or axis >= src.ndim or idx.ndim != src.ndim or upd.ndim != src.ndim)
        return ext.Error.InvalidShape;

    const large = exceeds_int32(idx) or src.size > std.math.maxInt(i32) or exceeds_int32(upd);
    const loc_str: []const u8 = if (large) "int64_t" else "int";
    const uc: []const u8 = if (upd.row_contiguous) "c" else "nc";
    const ic: []const u8 = if (idx.row_contiguous) "c" else "nc";
    const kname = KernelName.print("scatter_axis{s}{s}_{s}_{s}{s}{s}", .{
        type_to_name(src.dtype),
        type_to_name(idx.dtype),
        op.opName(),
        loc_str,
        uc,
        ic,
    });

    var size_pre: u64 = 1;
    var size_post: u64 = 1;
    for (0..axis) |i| size_pre *= @intCast(idx.shape[i]);
    for (axis + 1..idx.ndim) |i| size_post *= @intCast(idx.shape[i]);
    const idx_ax_size = std.math.cast(u32, idx.shape[axis]) orelse return ext.Error.InvalidShape;
    const gx = std.math.cast(u32, size_post) orelse return ext.Error.InvalidShape;
    const gz = std.math.cast(u32, size_pre) orelse return ext.Error.InvalidShape;
    const group_dims = stock_binary.get_block_dims_common(gx, idx_ax_size, gz, 10);

    const unit: metal_units.UnitId = if (op == .none)
        .kg_ops_mlx_indexing_scatter_axis_none
    else
        .kg_ops_mlx_indexing_scatter_axis_sum;

    return .{
        .out_dtype = src.dtype,
        .idx_dtype = idx.dtype,
        .op = op,
        .axis = axis,
        .large = large,
        .upd_contiguous = upd.row_contiguous,
        .idx_contiguous = idx.row_contiguous,
        .grid_dims = .{ gx, idx_ax_size, gz },
        .group_dims = group_dims,
        .kernel_name = kname,
        // Stock instantiates any index type (indexing.cpp:509-639); the precompiled unit has the
        // integer ones, so other index types (float, bool) go through the JIT, as gather_axis does.
        .backing = if (!large and isIntegralIndexDType(idx.dtype)) .{ .precompiled = unit } else .jit_tail,
    };
}

pub const ScatterPlan = struct {
    out_dtype: ext.DType,
    idx_dtype: ?ext.DType,
    op: ScatterOp,
    nidx: usize,
    idx_ndim: i32,
    idx_size: u64,
    upd_size: u64,
    upd_contiguous: bool,
    nwork: u32,
    large: bool,
    is_complex64: bool = false,
    grid_dims: [3]u32,
    group_dims: [3]u32,
    kernel_name: KernelName,
    backing: KernelBacking,
};

/// `scatter_impl` (kernels/indexing/scatter.h:31) counts the index entries in `uint`, also in its
/// `int64_t` kernels. Past this it starts again at entry 0 and leaves the last ones out (#1666).
const SCATTER_MAX_INDEX_ENTRIES: u64 = 1 << 32;

/// Stock MLX v0.33.0 `Scatter::eval_gpu` (`mlx/backend/metal/indexing.cpp:239-425`) for
/// `complex64` (`Sum` only; `None`/`Prod`/`Max`/`Min` are refused on GPU as in Stock).
pub fn decideScatterComplex64(
    out: ArrayMeta,
    indices: []const ArrayMeta,
    upd: ArrayMeta,
    axes: []const i32,
    op: ScatterOp,
) ext.Error!ScatterPlan {
    if (out.dtype != .uint64 or op != .sum) return ext.Error.UnsupportedOperation;
    const nidx = axes.len;
    if (nidx > METAL_MAX_INDEX_ARRAYS) return ext.Error.UnsupportedOperation;
    if (indices.len != nidx) return ext.Error.InvalidShape;

    var large_idx = false;
    for (indices) |idx| {
        if (!isIntegralIndexDType(idx.dtype)) return ext.Error.UnsupportedOperation;
        large_idx = large_idx or exceeds_int32(idx);
    }

    const idx_ndim: i32 = if (nidx > 0) @intCast(indices[0].ndim) else 0;
    const idx_size: u64 = if (nidx > 0) indices[0].size else 1;
    try op_contract.checkCount(idx_size, SCATTER_MAX_INDEX_ENTRIES);
    const idx_ndim_u: usize = @intCast(idx_ndim);
    if (upd.ndim < idx_ndim_u) return ext.Error.InvalidShape;

    const idx_to_out: u64 = if (out.size > 0) idx_size / out.size else 0;
    const nwork: u32 = if (idx_ndim <= 1 or idx_to_out < 1)
        1
    else if (idx_to_out <= 4)
        4
    else if (idx_to_out < 16)
        8
    else if (idx_to_out < 32)
        16
    else
        32;

    const large = out.size > std.math.maxInt(i32) or large_idx or exceeds_int32(upd);
    const idx_dt: ?ext.DType = if (nidx > 0) indices[0].dtype else null;
    const idx_type_name: []const u8 = if (idx_dt) |dt| type_to_name(dt) else "";
    const kname = KernelName.print("scattercomplex64{s}_{s}_{d}_{s}_nwork{d}_{s}", .{
        idx_type_name,
        op.opName(),
        nidx,
        if (upd.row_contiguous) "updc_true" else "updc_false",
        nwork,
        if (large) "int64_t" else "int",
    });

    var upd_size: u64 = 1;
    for (idx_ndim_u..upd.ndim) |i| upd_size *= @intCast(upd.shape[i]);
    const grid_x = std.math.cast(u32, upd_size) orelse return ext.Error.InvalidShape;
    const grid_y_u64 = if (upd_size > 0) ((upd.size / upd_size) + nwork - 1) / nwork else 0;
    const grid_y = std.math.cast(u32, grid_y_u64) orelse return ext.Error.InvalidShape;
    const group_dims = stock_binary.get_block_dims_common(grid_x, grid_y, 1, 10);

    return .{
        .out_dtype = .uint64,
        .idx_dtype = idx_dt,
        .op = op,
        .nidx = nidx,
        .idx_ndim = idx_ndim,
        .idx_size = idx_size,
        .upd_size = upd_size,
        .upd_contiguous = upd.row_contiguous,
        .nwork = nwork,
        .large = large,
        .is_complex64 = true,
        .grid_dims = .{ grid_x, grid_y, 1 },
        .group_dims = group_dims,
        .kernel_name = kname,
        .backing = if (isScatterPrecompiled(nidx, idx_dt, nwork, large))
            .{ .precompiled = .kg_ops_mlx_indexing_scatter_reduce }
        else
            .jit_tail,
    };
}

fn isScatterPrecompiled(nidx: usize, idx_dt: ?ext.DType, nwork: u32, large: bool) bool {
    if (large) return false;
    return switch (nidx) {
        0 => nwork == 1,
        1 => (idx_dt == .int32 or idx_dt == .uint32 or idx_dt == .int64) and (nwork == 1 or nwork == 4),
        2 => (idx_dt == .int32 or idx_dt == .uint32 or idx_dt == .int64) and nwork == 1,
        else => false,
    };
}

/// Stock MLX v0.33.0 `Scatter::eval_gpu` (`mlx/backend/metal/indexing.cpp:239-425`).
pub fn decideScatter(
    out: ArrayMeta,
    indices: []const ArrayMeta,
    upd: ArrayMeta,
    axes: []const i32,
    op: ScatterOp,
) ext.Error!ScatterPlan {
    // indexing.cpp:240-253
    if (out.dtype.byteSize() == 8) return ext.Error.UnsupportedOperation;
    const nidx = axes.len;
    if (nidx > METAL_MAX_INDEX_ARRAYS) return ext.Error.UnsupportedOperation;
    if (indices.len != nidx) return ext.Error.InvalidShape;

    var large_idx = false;
    for (indices) |idx| {
        if (!isIntegralIndexDType(idx.dtype)) return ext.Error.UnsupportedOperation;
        large_idx = large_idx or exceeds_int32(idx);
    }

    const idx_ndim: i32 = if (nidx > 0) @intCast(indices[0].ndim) else 0;
    const idx_size: u64 = if (nidx > 0) indices[0].size else 1;
    try op_contract.checkCount(idx_size, SCATTER_MAX_INDEX_ENTRIES);
    const idx_ndim_u: usize = @intCast(idx_ndim);
    if (upd.ndim < idx_ndim_u) return ext.Error.InvalidShape;

    // indexing.cpp:277-289: nwork heuristic.
    const idx_to_out: u64 = if (out.size > 0) idx_size / out.size else 0;
    const nwork: u32 = if (idx_ndim <= 1 or idx_to_out < 1)
        1
    else if (idx_to_out <= 4)
        4
    else if (idx_to_out < 16)
        8
    else if (idx_to_out < 32)
        16
    else
        32;

    const large = out.size > std.math.maxInt(i32) or large_idx or exceeds_int32(upd);
    const idx_dt: ?ext.DType = if (nidx > 0) indices[0].dtype else null;
    const idx_type_name: []const u8 = if (idx_dt) |dt| type_to_name(dt) else "";
    const kname = KernelName.print("scatter{s}{s}_{s}_{d}_{s}_nwork{d}_{s}", .{
        type_to_name(out.dtype),
        idx_type_name,
        op.opName(),
        nidx,
        if (upd.row_contiguous) "updc_true" else "updc_false",
        nwork,
        if (large) "int64_t" else "int",
    });

    var upd_size: u64 = 1;
    for (idx_ndim_u..upd.ndim) |i| upd_size *= @intCast(upd.shape[i]);
    const grid_x = std.math.cast(u32, upd_size) orelse return ext.Error.InvalidShape;
    const grid_y_u64 = if (upd_size > 0) ((upd.size / upd_size) + nwork - 1) / nwork else 0;
    const grid_y = std.math.cast(u32, grid_y_u64) orelse return ext.Error.InvalidShape;
    const group_dims = stock_binary.get_block_dims_common(grid_x, grid_y, 1, 10);

    const unit: metal_units.UnitId = if (op == .none)
        .kg_ops_mlx_indexing_scatter_none
    else
        .kg_ops_mlx_indexing_scatter_reduce;

    return .{
        .out_dtype = out.dtype,
        .idx_dtype = idx_dt,
        .op = op,
        .nidx = nidx,
        .idx_ndim = idx_ndim,
        .idx_size = idx_size,
        .upd_size = upd_size,
        .upd_contiguous = upd.row_contiguous,
        .nwork = nwork,
        .large = large,
        .grid_dims = .{ grid_x, grid_y, 1 },
        .group_dims = group_dims,
        .kernel_name = kname,
        .backing = if (isScatterPrecompiled(nidx, idx_dt, nwork, large))
            .{ .precompiled = unit }
        else
            .jit_tail,
    };
}

pub const MaskedScatterPlan = struct {
    out_dtype: ext.DType,
    src_contiguous: bool,
    total: u32,
    src_batch_size: i64,
    mask_batch_size: i64,
    group_dims: [3]u32,
    kernel_name: KernelName,
    unit: metal_units.UnitId,
};

/// Stock MLX v0.33.0 `MaskedScatter::eval_gpu` (`mlx/backend/metal/indexing.cpp:631-715`).
pub fn decideMaskedScatter(
    out_dtype: ext.DType,
    mask_total: u64,
    mask_dim0: i32,
    src: ArrayMeta,
) ext.Error!MaskedScatterPlan {
    if (mask_dim0 <= 0 or src.ndim == 0 or src.shape[0] <= 0) return ext.Error.InvalidShape;
    const total = std.math.cast(u32, mask_total) orelse return ext.Error.InvalidShape;
    const kname = KernelName.print("masked_assign_{s}_{s}", .{
        type_to_name(out_dtype),
        if (src.row_contiguous) "true" else "false",
    });
    const src_batch_size: i64 = @intCast(src.size / @as(u64, @intCast(src.shape[0])));
    const mask_batch_size: i64 = @intCast(mask_total / @as(u64, @intCast(mask_dim0)));
    const group_dims = stock_binary.get_block_dims_common(total, 1, 1, 10);
    return .{
        .out_dtype = out_dtype,
        .src_contiguous = src.row_contiguous,
        .total = total,
        .src_batch_size = src_batch_size,
        .mask_batch_size = mask_batch_size,
        .group_dims = group_dims,
        .kernel_name = kname,
        .unit = .kg_ops_mlx_indexing_masked_scatter,
    };
}

pub const SliceUpdateOpPlan = struct {
    dtype: ext.DType,
    is_complex64: bool = false,
    op: ScatterOp,
    large: bool,
    out_contiguous: bool,
    upd_contiguous: bool,
    upd_scalar: bool,
    nwork: u32,
    ndim_constant: usize,
    dims: stock_kernel.Collapsed(2),
    size: i64,
    grid_dims: [3]u32,
    group_dims: [3]u32,
    kernel_name: KernelName,
    backing: KernelBacking,
};

/// Stock MLX v0.33.0 `SliceUpdate::eval_gpu` past the copy, reduce type set (`indexing.cpp:749-860`). `shape` is the
/// slice; `upd_strides` are the update's over it (0 where broadcast), `out_strides` the output's times the steps.
pub fn decideSliceUpdateOp(
    dtype: ext.DType,
    op: ScatterOp,
    shape: []const i32,
    upd_strides: stock_kernel.Strides,
    out_strides: stock_kernel.Strides,
    upd_row_contiguous: bool,
    upd_data_size: u64,
    out_data_size: u64,
    out_size: u64,
) ext.Error!SliceUpdateOpPlan {
    if (op == .none) return ext.Error.UnsupportedOperation;
    const upd_scalar = upd_data_size == 1;
    const dims = stock_kernel.collapse_contiguous_dims(2, shape, .{ if (upd_scalar) out_strides else upd_strides, out_strides });
    const nd = dims.ndim;
    const ndim_constant: usize = if (nd > 3) 0 else nd;
    const last = dims.shape[nd - 1];
    const nwork: u32 = if (@rem(last, 4) == 0) 4 else if (@rem(last, 2) == 0) 2 else 1;

    // check_contiguity(shape, strides[1]).second (common/utils.h:197-214)
    var out_contiguous = true;
    var expect: i64 = 1;
    var i = nd;
    while (i > 0) {
        i -= 1;
        if (dims.shape[i] != 1 and dims.strides[1][i] != expect) out_contiguous = false;
        expect *= dims.shape[i];
    }

    var size: u64 = 1;
    for (shape) |d| size *= @intCast(d);
    const int_max = std.math.maxInt(i32);
    const large = size > int_max or upd_data_size > int_max or out_size > int_max or out_data_size > int_max;
    const kname = KernelName.print("slice_update_{s}_{s}{s}_{s}_{s}_{s}_nw{d}_nd{d}", .{
        op.opName(),
        type_to_name(dtype),
        if (large) "int64_t" else "int",
        if (out_contiguous) "oc_true" else "oc_false",
        if (upd_row_contiguous) "updc_true" else "updc_false",
        if (upd_scalar) "upds_true" else "upds_false",
        nwork,
        ndim_constant,
    });

    const dim0: u64 = @intCast(last);
    const dim1: u64 = if (nd > 1) @intCast(dims.shape[nd - 2]) else 1;
    const grid: [3]u32 = .{
        @intCast(dim0 / nwork),
        @intCast(dim1),
        std.math.cast(u32, size / (dim0 * dim1)) orelse return ext.Error.InvalidShape,
    };
    const precompiled = !large and (op == .sum or op == .prod) and
        (dtype == .float32 or dtype == .float16 or dtype == .bfloat16) and
        !(upd_row_contiguous and upd_scalar) and
        (!out_contiguous or (nd == 1 and (upd_row_contiguous or upd_scalar)));
    return .{
        .dtype = dtype,
        .op = op,
        .large = large,
        .out_contiguous = out_contiguous,
        .upd_contiguous = upd_row_contiguous,
        .upd_scalar = upd_scalar,
        .nwork = nwork,
        .ndim_constant = ndim_constant,
        .dims = dims,
        .size = @intCast(size),
        .grid_dims = grid,
        .group_dims = stock_binary.get_block_dims_common(grid[0], grid[1], grid[2], 10),
        .kernel_name = kname,
        .backing = if (precompiled) .{ .precompiled = .kg_ops_mlx_indexing_scatter_reduce } else .jit_tail,
    };
}

/// Stock MLX v0.33.0 `SliceUpdate::eval_gpu` for `complex64` (all four reduce ops: `sum`, `prod`,
/// `max`, `min`, compiled via Stock's `slice_update_op_impl<complex64_t, ...>`).
pub fn decideSliceUpdateOpComplex64(
    op: ScatterOp,
    shape: []const i32,
    upd_strides: stock_kernel.Strides,
    out_strides: stock_kernel.Strides,
    upd_row_contiguous: bool,
    upd_data_size: u64,
    out_data_size: u64,
    out_size: u64,
) ext.Error!SliceUpdateOpPlan {
    if (op == .none) return ext.Error.UnsupportedOperation;
    var plan = try decideSliceUpdateOp(.uint64, op, shape, upd_strides, out_strides, upd_row_contiguous, upd_data_size, out_data_size, out_size);
    plan.is_complex64 = true;
    plan.backing = .jit_tail;
    plan.kernel_name = KernelName.print("slice_update_{s}_complex64{s}_{s}_{s}_{s}_nw{d}_nd{d}", .{
        op.opName(),
        if (plan.large) "int64_t" else "int",
        if (plan.out_contiguous) "oc_true" else "oc_false",
        if (plan.upd_contiguous) "updc_true" else "updc_false",
        if (plan.upd_scalar) "upds_true" else "upds_false",
        plan.nwork,
        plan.ndim_constant,
    });
    return plan;
}

// ============================================================================
// Stage 2: Verbatim Stock JIT-Tail Template Builders (indexing.cpp + jit_indexing.h)
// ============================================================================

fn buildGatherFrontJitSource(alloc: std.mem.Allocator, plan: *const GatherPlan) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(alloc);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll(metal_units.INDEXING_JIT_PREAMBLE_MSL);
    const loc_str: []const u8 = if (plan.large) "int64_t" else "int";
    try w.print(
        \\template [[host_name("{s}")]] [[kernel]] decltype(gather_front<{s}, {s}, {s}, {d}>) gather_front<{s}, {s}, {s}, {d}>;
        \\
    , .{
        plan.dispatch_kernel_name.slice(),
        get_type_string(plan.out_dtype),
        get_type_string(plan.idx_dtype.?),
        loc_str,
        plan.work_per_thread,
        get_type_string(plan.out_dtype),
        get_type_string(plan.idx_dtype.?),
        loc_str,
        plan.work_per_thread,
    });
    return aw.toOwnedSlice();
}

fn buildGatherJitSource(alloc: std.mem.Allocator, plan: *const GatherPlan) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(alloc);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll(metal_units.INDEXING_JIT_PREAMBLE_MSL);
    const out_t = get_type_string(plan.out_dtype);
    const idx_t = if (plan.idx_dtype) |dt| get_type_string(dt) else "bool";
    const loc_str: []const u8 = if (plan.large) "int64_t" else "int";
    try w.print(
        \\[[kernel]] void {s}(
        \\    const device {s}* src [[buffer(0)]],
        \\    device {s}* out [[buffer(1)]],
        \\    const constant int* src_shape [[buffer(2)]],
        \\    const constant int64_t* src_strides [[buffer(3)]],
        \\    const constant size_t& src_ndim [[buffer(4)]],
        \\    const constant int* slice_sizes [[buffer(5)]],
        \\    const constant int* axes [[buffer(6)]],
        \\    const constant int* idx_shapes [[buffer(7)]],
        \\    const constant int64_t* idx_strides [[buffer(8)]],
        \\    const constant bool* idx_contigs [[buffer(9)]],
        \\    const constant int& idx_ndim [[buffer(10)]],
        \\
    , .{ plan.dispatch_kernel_name.slice(), out_t, out_t });
    for (0..plan.nidx) |i| {
        try w.print("    const device {s}* idx{d} [[buffer({d})]],\n", .{ idx_t, i, 20 + i });
    }
    try w.print(
        \\    uint3 index [[thread_position_in_grid]],
        \\    uint3 grid_dim [[threads_per_grid]]) {{
        \\  Indices<{s}, {d}> idxs{{ {{
    , .{ idx_t, plan.nidx });
    for (0..plan.nidx) |i| {
        if (i > 0) try w.writeAll(", ");
        try w.print("idx{d}", .{i});
    }
    try w.print(
        \\ }}, idx_shapes, idx_strides, idx_contigs, idx_ndim }};
        \\  return gather_impl<{s}, {s}, {d}, {d}, {s}>(
        \\      src, out, src_shape, src_strides, src_ndim, slice_sizes, axes, idxs, index, grid_dim);
        \\}}
        \\
    , .{ out_t, idx_t, plan.nidx, plan.idx_ndim, loc_str });
    return aw.toOwnedSlice();
}

fn buildGatherAxisJitSource(alloc: std.mem.Allocator, plan: *const GatherAxisPlan) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(alloc);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll(metal_units.INDEXING_JIT_PREAMBLE_MSL);
    const out_t = get_type_string(plan.out_dtype);
    const idx_t = get_type_string(plan.idx_dtype);
    const loc_str: []const u8 = if (plan.large) "int64_t" else "int";
    const sc: []const u8 = if (plan.src_contiguous) "true" else "false";
    const ic: []const u8 = if (plan.idx_contiguous) "true" else "false";
    try w.print(
        \\template [[host_name("{s}")]] [[kernel]] decltype(gather_axis<{s}, {s}, {s}, {s}, {s}>) gather_axis<{s}, {s}, {s}, {s}, {s}>;
        \\
    , .{ plan.kernel_name.slice(), out_t, idx_t, loc_str, sc, ic, out_t, idx_t, loc_str, sc, ic });
    return aw.toOwnedSlice();
}

fn buildScatterAxisJitSource(alloc: std.mem.Allocator, plan: *const ScatterAxisPlan) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(alloc);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll(metal_units.INDEXING_JIT_PREAMBLE_MSL);
    const out_t: []const u8 = if (plan.is_complex64) "complex64_t" else get_type_string(plan.out_dtype);
    const idx_t = get_type_string(plan.idx_dtype);
    const loc_str: []const u8 = if (plan.large) "int64_t" else "int";
    var op_buf: [32]u8 = undefined;
    const op_t = plan.op.makeOpType(&op_buf, out_t);
    const uc: []const u8 = if (plan.upd_contiguous) "true" else "false";
    const ic: []const u8 = if (plan.idx_contiguous) "true" else "false";
    try w.print(
        \\template [[host_name("{s}")]] [[kernel]] decltype(scatter_axis<{s}, {s}, {s}, {s}, {s}, {s}>) scatter_axis<{s}, {s}, {s}, {s}, {s}, {s}>;
        \\
    , .{ plan.kernel_name.slice(), out_t, idx_t, loc_str, op_t, uc, ic, out_t, idx_t, loc_str, op_t, uc, ic });
    return aw.toOwnedSlice();
}

fn buildScatterJitSource(alloc: std.mem.Allocator, plan: *const ScatterPlan) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(alloc);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll(metal_units.INDEXING_JIT_PREAMBLE_MSL);
    const out_t: []const u8 = if (plan.is_complex64) "complex64_t" else get_type_string(plan.out_dtype);
    const idx_t = if (plan.idx_dtype) |dt| get_type_string(dt) else "bool";
    var op_buf: [32]u8 = undefined;
    const op_t = plan.op.makeOpType(&op_buf, out_t);
    const loc_str: []const u8 = if (plan.large) "int64_t" else "int";
    const updc_str: []const u8 = if (plan.upd_contiguous) "true" else "false";
    try w.print(
        \\[[kernel]] void {s}(
        \\    const device {s}* updates [[buffer(1)]],
        \\    device mlx_atomic<{s}>* out [[buffer(2)]],
        \\    const constant int* upd_shape [[buffer(3)]],
        \\    const constant int64_t* upd_strides [[buffer(4)]],
        \\    const constant size_t& upd_ndim [[buffer(5)]],
        \\    const constant size_t& upd_size [[buffer(6)]],
        \\    const constant int* out_shape [[buffer(7)]],
        \\    const constant int64_t* out_strides [[buffer(8)]],
        \\    const constant size_t& out_ndim [[buffer(9)]],
        \\    const constant int* axes [[buffer(10)]],
        \\    const constant int* idx_shapes [[buffer(11)]],
        \\    const constant int64_t* idx_strides [[buffer(12)]],
        \\    const constant bool* idx_contigs [[buffer(13)]],
        \\    const constant int& idx_ndim [[buffer(14)]],
        \\    const constant size_t& idx_size [[buffer(15)]],
        \\
    , .{ plan.kernel_name.slice(), out_t, out_t });
    for (0..plan.nidx) |i| {
        try w.print("    const device {s}* idx{d} [[buffer({d})]],\n", .{ idx_t, i, 20 + i });
    }
    try w.print(
        \\    uint2 gid [[thread_position_in_grid]]) {{
        \\  Indices<{s}, {d}> idxs{{ {{
    , .{ idx_t, plan.nidx });
    for (0..plan.nidx) |i| {
        if (i > 0) try w.writeAll(", ");
        try w.print("idx{d}", .{i});
    }
    try w.print(
        \\ }}, idx_shapes, idx_strides, idx_contigs, idx_ndim }};
        \\  return scatter_impl<{s}, {s}, {s}, {d}, {s}, {d}, {s}>(
        \\      updates, out, upd_shape, upd_strides, upd_ndim, upd_size, out_shape, out_strides, out_ndim, axes, idx_size, idxs, gid);
        \\}}
        \\
    , .{ out_t, idx_t, op_t, plan.nidx, updc_str, plan.nwork, loc_str });
    return aw.toOwnedSlice();
}

fn buildSliceUpdateOpJitSource(alloc: std.mem.Allocator, plan: *const SliceUpdateOpPlan) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(alloc);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll(metal_units.INDEXING_JIT_PREAMBLE_MSL);
    const t: []const u8 = if (plan.is_complex64) "complex64_t" else get_type_string(plan.dtype);
    var op_buf: [32]u8 = undefined;
    const op_t = plan.op.makeOpType(&op_buf, t);
    var args_buf: [160]u8 = undefined;
    const args = try std.fmt.bufPrint(&args_buf, "{s}, {s}, {s}, {}, {}, {}, {d}, {d}", .{
        t,                   if (plan.large) "int64_t" else "int", op_t,       plan.out_contiguous,
        plan.upd_contiguous, plan.upd_scalar,                      plan.nwork, plan.ndim_constant,
    });
    try w.print(
        \\template [[host_name("{s}")]] [[kernel]] decltype(slice_update_op_impl<{s}>) slice_update_op_impl<{s}>;
        \\
    , .{ plan.kernel_name.slice(), args, args });
    return aw.toOwnedSlice();
}

// ============================================================================
// Stage 2: OpContract Definitions & Encoders (zero OA-V1 exemptions)
// ============================================================================

const SingleRoute = enum { stock };

const SrcOutArg = enum { src, out };
const SrcOutScalars = struct { out_elems: u64 };
const SrcOutDims = struct { out_elems: u64 };

fn srcOutDims(_: *const op_contract.Facts(SrcOutArg), s: SrcOutScalars) op_contract.Error!op_contract.Need(SrcOutArg, SrcOutDims) {
    if (s.out_elems == 0) return op_contract.Error.InvalidShape;
    return .{
        .elems = .init(.{ .src = 1, .out = s.out_elems }),
        .dims = .{ .out_elems = s.out_elems },
    };
}

const ALL_IDX_DTYPES = [_]ext.DType{ .uint8, .uint16, .uint32, .uint64, .int8, .int16, .int32, .int64 };
const GATHER_MULTI_IDX_DTYPES = [_]ext.DType{ .int16, .int32, .uint32, .int64, .uint64 };
const SCATTER_1_IDX_DTYPES = [_]ext.DType{ .int32, .uint32, .int64 };
const SCATTER_2_IDX_DTYPES = [_]ext.DType{ .int32, .uint32, .int64 };

fn comptimeGatherFrontKernelList(comptime dt: ext.DType) []const [:0]const u8 {
    comptime {
        @setEvalBranchQuota(100_000);
        const tname = type_to_name(dt);
        const has_wpt2 = dt.byteSize() < 4;
        const n = ALL_IDX_DTYPES.len * (if (has_wpt2) 2 else 1);
        var list: [n][:0]const u8 = undefined;
        var i: usize = 0;
        for (ALL_IDX_DTYPES) |idt| {
            const iname = type_to_name(idt);
            list[i] = "gather_front" ++ tname ++ "_" ++ iname ++ "_int_1";
            i += 1;
            if (has_wpt2) {
                list[i] = "gather_front" ++ tname ++ "_" ++ iname ++ "_int_2";
                i += 1;
            }
        }
        const final = list;
        return &final;
    }
}

fn comptimeGatherAxisKernelList(comptime dt: ext.DType) []const [:0]const u8 {
    comptime {
        @setEvalBranchQuota(100_000);
        const tname = type_to_name(dt);
        const tags = [_][:0]const u8{ "cc", "cnc", "ncc", "ncnc" };
        var list: [ALL_IDX_DTYPES.len * 4][:0]const u8 = undefined;
        var i: usize = 0;
        for (ALL_IDX_DTYPES) |idt| {
            const iname = type_to_name(idt);
            for (tags) |tag| {
                list[i] = "gather_axis" ++ tname ++ iname ++ "_int" ++ tag;
                i += 1;
            }
        }
        const final = list;
        return &final;
    }
}

fn comptimeGatherGeneralKernelList(comptime dt: ext.DType) []const [:0]const u8 {
    comptime {
        @setEvalBranchQuota(100_000);
        const tname = type_to_name(dt);
        const nds = [_][:0]const u8{ "0", "1", "2" };
        const total = 1 + ALL_IDX_DTYPES.len * 3 + GATHER_MULTI_IDX_DTYPES.len * 3 * 2;
        var list: [total][:0]const u8 = undefined;
        var i: usize = 0;
        list[i] = "gather" ++ tname ++ "_0_0_int";
        i += 1;
        for (ALL_IDX_DTYPES) |idt| {
            const iname = type_to_name(idt);
            for (nds) |nd| {
                list[i] = "gather" ++ tname ++ iname ++ "_1_" ++ nd ++ "_int";
                i += 1;
            }
        }
        for ([_][:0]const u8{ "2", "3" }) |nidx| {
            for (GATHER_MULTI_IDX_DTYPES) |idt| {
                const iname = type_to_name(idt);
                for (nds) |nd| {
                    list[i] = "gather" ++ tname ++ iname ++ "_" ++ nidx ++ "_" ++ nd ++ "_int";
                    i += 1;
                }
            }
        }
        const final = list;
        return &final;
    }
}

fn comptimeScatterAxisNamedKernelList(comptime op: ScatterOp, comptime tname: []const u8) []const [:0]const u8 {
    comptime {
        @setEvalBranchQuota(100_000);
        const opname = op.opName();
        const tags = [_][:0]const u8{ "cc", "cnc", "ncc", "ncnc" };
        var list: [ALL_IDX_DTYPES.len * 4][:0]const u8 = undefined;
        var i: usize = 0;
        for (ALL_IDX_DTYPES) |idt| {
            const iname = type_to_name(idt);
            for (tags) |tag| {
                list[i] = "scatter_axis" ++ tname ++ iname ++ "_" ++ opname ++ "_int" ++ tag;
                i += 1;
            }
        }
        const final = list;
        return &final;
    }
}

fn comptimeScatterAxisKernelList(comptime op: ScatterOp, comptime dt: ext.DType) []const [:0]const u8 {
    return comptimeScatterAxisNamedKernelList(op, type_to_name(dt));
}

fn comptimeScatterNamedKernelList(comptime op: ScatterOp, comptime tname: []const u8) []const [:0]const u8 {
    comptime {
        @setEvalBranchQuota(100_000);
        const opname = op.opName();
        const updcs = [_][:0]const u8{ "true", "false" };
        const nws = [_][:0]const u8{ "1", "4" };
        const total = 2 + SCATTER_1_IDX_DTYPES.len * 4 + SCATTER_2_IDX_DTYPES.len * 2;
        var list: [total][:0]const u8 = undefined;
        var i: usize = 0;
        for (updcs) |uc| {
            list[i] = "scatter" ++ tname ++ "_" ++ opname ++ "_0_updc_" ++ uc ++ "_nwork1_int";
            i += 1;
        }
        for (SCATTER_1_IDX_DTYPES) |idt| {
            const iname = type_to_name(idt);
            for (updcs) |uc| {
                for (nws) |nw| {
                    list[i] = "scatter" ++ tname ++ iname ++ "_" ++ opname ++ "_1_updc_" ++ uc ++ "_nwork" ++ nw ++ "_int";
                    i += 1;
                }
            }
        }
        for (SCATTER_2_IDX_DTYPES) |idt| {
            const iname = type_to_name(idt);
            for (updcs) |uc| {
                list[i] = "scatter" ++ tname ++ iname ++ "_" ++ opname ++ "_2_updc_" ++ uc ++ "_nwork1_int";
                i += 1;
            }
        }
        const final = list;
        return &final;
    }
}

fn comptimeScatterKernelList(comptime op: ScatterOp, comptime dt: ext.DType) []const [:0]const u8 {
    return comptimeScatterNamedKernelList(op, type_to_name(dt));
}

fn comptimeMaskedScatterKernelList(comptime dt: ext.DType) []const [:0]const u8 {
    comptime {
        const tname = type_to_name(dt);
        const list = [_][:0]const u8{
            "masked_assign_" ++ tname ++ "_true",
            "masked_assign_" ++ tname ++ "_false",
        };
        return &list;
    }
}

fn comptimeSliceUpdateOpKernelList(comptime op: ScatterOp, comptime dt: ext.DType) []const [:0]const u8 {
    comptime {
        @setEvalBranchQuota(100_000);
        const pre = "slice_update_" ++ op.opName() ++ "_" ++ type_to_name(dt) ++ "int_";
        const upd = [_][:0]const u8{ "updc_true_upds_false", "updc_false_upds_true", "updc_false_upds_false" };
        var list: [42][:0]const u8 = undefined;
        var i: usize = 0;
        for ([_][:0]const u8{ "1", "2", "4" }) |nw| {
            for (upd[0..2]) |u| {
                list[i] = pre ++ "oc_true_" ++ u ++ "_nw" ++ nw ++ "_nd1";
                i += 1;
            }
            for (upd) |u| for ([_][:0]const u8{ "0", "1", "2", "3" }) |nd| {
                list[i] = pre ++ "oc_false_" ++ u ++ "_nw" ++ nw ++ "_nd" ++ nd;
                i += 1;
            };
        }
        const final = list;
        return &final;
    }
}

fn srcOutContract(comptime dt: ext.DType, comptime kernels: []const [:0]const u8, comptime src_layout: op_contract.Layout) op_contract.OpContract(
    SrcOutArg,
    SingleRoute,
    SrcOutScalars,
    SrcOutDims,
) {
    return srcOutContractRole(dt, kernels, src_layout, .buffer_wo, .row_contiguous);
}

fn srcOutContractRole(
    comptime dt: ext.DType,
    comptime kernels: []const [:0]const u8,
    comptime src_layout: op_contract.Layout,
    comptime out_role: op_contract.OperandRole,
    comptime out_layout: op_contract.Layout,
) op_contract.OpContract(SrcOutArg, SingleRoute, SrcOutScalars, SrcOutDims) {
    @setEvalBranchQuota(1_000_000);
    return .{
        .args = .init(.{
            .src = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = src_layout }),
                .extent = .at_least,
                .in_place_with = null,
            },
            .out = .{
                .role = out_role,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = out_layout }),
                .extent = .exact,
                .in_place_with = null,
            },
        }),
        .kernels = .init(.{ .stock = kernels }),
        .dims = srcOutDims,
    };
}

fn bindAndLaunchGatherFrontWithTicket(
    enc: *ext.Encoder,
    ticket: anytype,
    pso: root.Pipeline,
    src_t: ext.Tensor,
    idx_t: ext.Tensor,
    out_t: ext.Tensor,
    plan: *const GatherPlan,
    src_dim0: i32,
) ext.Error!void {
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(src_t, 0);
    try enc.setTensorReadOnly(idx_t, 1);
    try enc.setTensor(out_t, 2);
    var stride_i64: i64 = @intCast(plan.slice_size);
    var size_i32: i32 = src_dim0;
    try enc.setValue(i64, &stride_i64, 3);
    try enc.setValue(i32, &size_i32, 4);
    try enc.launchThreads(ticket, plan.grid_dims, plan.group_dims);
}

fn bindAndLaunchGatherGeneralWithTicket(
    enc: *ext.Encoder,
    ticket: anytype,
    pso: root.Pipeline,
    src_t: ext.Tensor,
    idx_tensors: []const ext.Tensor,
    out_t: ext.Tensor,
    src_meta: ArrayMeta,
    idx_metas: []const ArrayMeta,
    axes: []const i32,
    slice_sizes: []const i32,
    plan: *const GatherPlan,
) ext.Error!void {
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(src_t, 0);
    try enc.setTensor(out_t, 1);

    var src_shape_buf: [MAX_DIMS]i32 = @splat(0);
    var src_strides_buf: [MAX_DIMS]i64 = @splat(0);
    var slice_buf: [MAX_DIMS]i32 = @splat(0);
    for (0..src_meta.ndim) |d| {
        src_shape_buf[d] = src_meta.shape[d];
        src_strides_buf[d] = src_meta.strides[d];
        slice_buf[d] = slice_sizes[d];
    }
    const src_nd_len = @max(src_meta.ndim, 1);
    var src_ndim_sz: usize = src_meta.ndim;

    var axes_buf: [METAL_MAX_INDEX_ARRAYS]i32 = @splat(0);
    for (axes, 0..) |a, i| axes_buf[i] = a;
    const axes_len = @max(axes.len, 1);

    var idx_shapes_buf: [METAL_MAX_INDEX_ARRAYS * MAX_DIMS]i32 = @splat(0);
    var idx_strides_buf: [METAL_MAX_INDEX_ARRAYS * MAX_DIMS]i64 = @splat(0);
    var idx_contigs_buf: [METAL_MAX_INDEX_ARRAYS]u8 = @splat(0);
    var idx_flat: usize = 0;
    for (idx_metas, 0..) |im, i| {
        for (0..im.ndim) |d| {
            idx_shapes_buf[idx_flat] = im.shape[d];
            idx_strides_buf[idx_flat] = im.strides[d];
            idx_flat += 1;
        }
        idx_contigs_buf[i] = if (im.row_contiguous) 1 else 0;
    }
    const idx_flat_len = @max(idx_flat, 1);
    const idx_contigs_len = @max(idx_metas.len, 1);
    var idx_ndim_i32: i32 = plan.idx_ndim;

    try enc.setBytes(@ptrCast(&src_shape_buf), src_nd_len * @sizeOf(i32), 2);
    try enc.setBytes(@ptrCast(&src_strides_buf), src_nd_len * @sizeOf(i64), 3);
    try enc.setValue(usize, &src_ndim_sz, 4);
    try enc.setBytes(@ptrCast(&slice_buf), src_nd_len * @sizeOf(i32), 5);
    try enc.setBytes(@ptrCast(&axes_buf), axes_len * @sizeOf(i32), 6);
    try enc.setBytes(@ptrCast(&idx_shapes_buf), idx_flat_len * @sizeOf(i32), 7);
    try enc.setBytes(@ptrCast(&idx_strides_buf), idx_flat_len * @sizeOf(i64), 8);
    try enc.setBytes(@ptrCast(&idx_contigs_buf), idx_contigs_len, 9);
    try enc.setValue(i32, &idx_ndim_i32, 10);
    for (idx_tensors, 0..) |it, i| {
        try enc.setTensorReadOnly(it, @intCast(20 + i));
    }
    try enc.launchThreads(ticket, plan.grid_dims, plan.group_dims);
}

/// Encode `Gather::eval_gpu` (`gather_front` or general `gather`).
pub fn encodeGather(
    ctx: *root.Context,
    enc: *ext.Encoder,
    jit_ticket: anytype,
    src_t: ext.Tensor,
    idx_tensors: []const ext.Tensor,
    out_t: ext.Tensor,
    src_meta: ArrayMeta,
    idx_metas: []const ArrayMeta,
    axes: []const i32,
    slice_sizes: []const i32,
    plan: *const GatherPlan,
) ext.Error!void {
    if (plan.backing == .jit_tail) {
        recordJitTail(plan.dispatch_kernel_name.slice());
        const src_msl = switch (plan.kind) {
            .gather_front => buildGatherFrontJitSource(ctx.allocator, plan) catch return ext.Error.OutOfMemory,
            .gather_general => buildGatherJitSource(ctx.allocator, plan) catch return ext.Error.OutOfMemory,
        };
        defer ctx.allocator.free(src_msl);
        const pso = try ctx.pipelines.getOrCompileLang(ctx.dev, .msl, src_msl, plan.dispatch_kernel_name.sliceZ(), .mlx_stock);
        switch (plan.kind) {
            .gather_front => return bindAndLaunchGatherFrontWithTicket(enc, jit_ticket, pso, src_t, idx_tensors[0], out_t, plan, src_meta.shape[0]),
            .gather_general => return bindAndLaunchGatherGeneralWithTicket(enc, jit_ticket, pso, src_t, idx_tensors, out_t, src_meta, idx_metas, axes, slice_sizes, plan),
        }
    }

    const unit_id = plan.backing.precompiled;
    const pso = try catalog.precompiled_catalog.compileUnit(&ctx.pipelines,
        ctx.dev,
        .msl,
        metal_units.get(unit_id).source,
        plan.dispatch_kernel_name.sliceZ(),
        .mlx_stock,
    );
    const facts: op_contract.Facts(SrcOutArg) = .init(.{ .src = src_t.facts(), .out = out_t.facts() });
    const out_elems = out_t.elemCount();
    switch (plan.out_dtype) {
        inline else => |dt| {
            switch (plan.kind) {
                .gather_front => {
                    const contract = comptime srcOutContract(dt, comptimeGatherFrontKernelList(dt), .row_contiguous);
                    const v = try op_contract.validate(&contract, .stock, &facts, .{ .out_elems = out_elems });
                    return bindAndLaunchGatherFrontWithTicket(enc, v.ticket(), pso, src_t, idx_tensors[0], out_t, plan, src_meta.shape[0]);
                },
                .gather_general => {
                    const contract = comptime srcOutContract(dt, comptimeGatherGeneralKernelList(dt), .strided);
                    const v = try op_contract.validate(&contract, .stock, &facts, .{ .out_elems = out_elems });
                    return bindAndLaunchGatherGeneralWithTicket(enc, v.ticket(), pso, src_t, idx_tensors, out_t, src_meta, idx_metas, axes, slice_sizes, plan);
                },
            }
        },
    }
}

fn bindAndLaunchGatherAxisWithTicket(
    enc: *ext.Encoder,
    ticket: anytype,
    pso: root.Pipeline,
    src_t: ext.Tensor,
    idx_t: ext.Tensor,
    out_t: ext.Tensor,
    src_meta: ArrayMeta,
    idx_meta: ArrayMeta,
    plan: *const GatherAxisPlan,
) ext.Error!void {
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(src_t, 0);
    try enc.setTensorReadOnly(idx_t, 1);
    try enc.setTensor(out_t, 2);

    var shape_rm: [MAX_DIMS]i32 = @splat(0);
    var src_str_rm: [MAX_DIMS]i64 = @splat(0);
    var idx_str_rm: [MAX_DIMS]i64 = @splat(0);
    const nd = src_meta.ndim;
    if (nd > 1) {
        var j: usize = 0;
        for (0..nd) |d| {
            if (d == plan.axis) continue;
            shape_rm[j] = idx_meta.shape[d];
            src_str_rm[j] = src_meta.strides[d];
            idx_str_rm[j] = idx_meta.strides[d];
            j += 1;
        }
    } else {
        shape_rm[0] = idx_meta.shape[0];
        src_str_rm[0] = src_meta.strides[0];
        idx_str_rm[0] = idx_meta.strides[0];
    }
    const rm_len = @max(nd - 1, 1);
    var ndim_m1: usize = nd - 1;
    var axis_i32: i32 = @intCast(plan.axis);
    var src_ax_sz: i32 = src_meta.shape[plan.axis];
    var src_ax_str: u64 = @bitCast(src_meta.strides[plan.axis]);
    var idx_ax_str: u64 = @bitCast(idx_meta.strides[plan.axis]);

    try enc.setBytes(@ptrCast(&shape_rm), rm_len * @sizeOf(i32), 3);
    try enc.setBytes(@ptrCast(&src_str_rm), rm_len * @sizeOf(i64), 4);
    try enc.setBytes(@ptrCast(&idx_str_rm), rm_len * @sizeOf(i64), 5);
    try enc.setValue(usize, &ndim_m1, 6);
    try enc.setValue(i32, &axis_i32, 7);
    try enc.setValue(i32, &src_ax_sz, 8);
    try enc.setValue(u64, &src_ax_str, 9);
    try enc.setValue(u64, &idx_ax_str, 10);
    try enc.launchThreads(ticket, plan.grid_dims, plan.group_dims);
}

/// Encode `GatherAxis::eval_gpu` (`mlx_take_along_axis`).
pub fn encodeGatherAxis(
    ctx: *root.Context,
    enc: *ext.Encoder,
    jit_ticket: anytype,
    src_t: ext.Tensor,
    idx_t: ext.Tensor,
    out_t: ext.Tensor,
    src_meta: ArrayMeta,
    idx_meta: ArrayMeta,
    plan: *const GatherAxisPlan,
) ext.Error!void {
    if (plan.backing == .jit_tail) {
        recordJitTail(plan.kernel_name.slice());
        const src_msl = buildGatherAxisJitSource(ctx.allocator, plan) catch return ext.Error.OutOfMemory;
        defer ctx.allocator.free(src_msl);
        const pso = try ctx.pipelines.getOrCompileLang(ctx.dev, .msl, src_msl, plan.kernel_name.sliceZ(), .mlx_stock);
        return bindAndLaunchGatherAxisWithTicket(enc, jit_ticket, pso, src_t, idx_t, out_t, src_meta, idx_meta, plan);
    }

    const pso = try catalog.precompiled_catalog.compileUnit(&ctx.pipelines,
        ctx.dev,
        .msl,
        metal_units.get(plan.backing.precompiled).source,
        plan.kernel_name.sliceZ(),
        .mlx_stock,
    );
    const facts: op_contract.Facts(SrcOutArg) = .init(.{ .src = src_t.facts(), .out = out_t.facts() });
    const out_elems = out_t.elemCount();
    switch (plan.out_dtype) {
        inline else => |dt| {
            const contract = comptime srcOutContract(dt, comptimeGatherAxisKernelList(dt), .strided);
            const v = try op_contract.validate(&contract, .stock, &facts, .{ .out_elems = out_elems });
            return bindAndLaunchGatherAxisWithTicket(enc, v.ticket(), pso, src_t, idx_t, out_t, src_meta, idx_meta, plan);
        },
    }
}

fn bindAndLaunchScatterAxisWithTicket(
    enc: *ext.Encoder,
    ticket: anytype,
    pso: root.Pipeline,
    upd_t: ext.Tensor,
    idx_t: ext.Tensor,
    out_t: ext.Tensor,
    upd_meta: ArrayMeta,
    idx_meta: ArrayMeta,
    out_axis_size: i32,
    plan: *const ScatterAxisPlan,
) ext.Error!void {
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(upd_t, 0);
    try enc.setTensorReadOnly(idx_t, 1);
    try enc.setTensor(out_t, 2);

    var shape_rm: [MAX_DIMS]i32 = @splat(0);
    var upd_str_rm: [MAX_DIMS]i64 = @splat(0);
    var idx_str_rm: [MAX_DIMS]i64 = @splat(0);
    const nd = upd_meta.ndim;
    if (nd > 1) {
        var j: usize = 0;
        for (0..nd) |d| {
            if (d == plan.axis) continue;
            shape_rm[j] = idx_meta.shape[d];
            upd_str_rm[j] = upd_meta.strides[d];
            idx_str_rm[j] = idx_meta.strides[d];
            j += 1;
        }
    } else {
        shape_rm[0] = idx_meta.shape[0];
        upd_str_rm[0] = upd_meta.strides[0];
        idx_str_rm[0] = idx_meta.strides[0];
    }
    const rm_len = @max(nd - 1, 1);
    var ndim_m1: usize = nd - 1;
    var axis_i32: i32 = @intCast(plan.axis);
    var out_ax_sz: i32 = out_axis_size;
    var upd_ax_str: u64 = @bitCast(upd_meta.strides[plan.axis]);
    var idx_ax_str: u64 = @bitCast(idx_meta.strides[plan.axis]);

    try enc.setBytes(@ptrCast(&shape_rm), rm_len * @sizeOf(i32), 3);
    try enc.setBytes(@ptrCast(&upd_str_rm), rm_len * @sizeOf(i64), 4);
    try enc.setBytes(@ptrCast(&idx_str_rm), rm_len * @sizeOf(i64), 5);
    try enc.setValue(usize, &ndim_m1, 6);
    try enc.setValue(i32, &axis_i32, 7);
    try enc.setValue(i32, &out_ax_sz, 8);
    try enc.setValue(u64, &upd_ax_str, 9);
    try enc.setValue(u64, &idx_ax_str, 10);
    try enc.launchThreads(ticket, plan.grid_dims, plan.group_dims);
}

/// Encode `ScatterAxis::eval_gpu` (`mlx_put_along_axis` / `mlx_scatter_add_axis`).
/// Caller must have already copied `src` into `out_t`.
var g_scatter_dispatches_for_test: std.atomic.Value(u64) = .init(0);
var g_scatter_axis_dispatches_for_test: std.atomic.Value(u64) = .init(0);

pub fn scatterDispatchCountForTest() u64 {
    comptime {
        if (!@import("builtin").is_test) @compileError("scatterDispatchCountForTest is test-only");
    }
    return g_scatter_dispatches_for_test.load(.monotonic);
}

pub fn scatterAxisDispatchCountForTest() u64 {
    comptime {
        if (!@import("builtin").is_test) @compileError("scatterAxisDispatchCountForTest is test-only");
    }
    return g_scatter_axis_dispatches_for_test.load(.monotonic);
}

pub fn encodeScatterAxis(
    ctx: *root.Context,
    enc: *ext.Encoder,
    jit_ticket: anytype,
    upd_t: ext.Tensor,
    idx_t: ext.Tensor,
    out_t: ext.Tensor,
    upd_meta: ArrayMeta,
    idx_meta: ArrayMeta,
    out_axis_size: i32,
    plan: *const ScatterAxisPlan,
) ext.Error!void {
    if (comptime @import("builtin").is_test) {
        _ = g_scatter_axis_dispatches_for_test.fetchAdd(1, .monotonic);
    }
    if (plan.backing == .jit_tail) {
        recordJitTail(plan.kernel_name.slice());
        const src_msl = buildScatterAxisJitSource(ctx.allocator, plan) catch return ext.Error.OutOfMemory;
        defer ctx.allocator.free(src_msl);
        const pso = try ctx.pipelines.getOrCompileLang(ctx.dev, .msl, src_msl, plan.kernel_name.sliceZ(), .mlx_stock);
        return bindAndLaunchScatterAxisWithTicket(enc, jit_ticket, pso, upd_t, idx_t, out_t, upd_meta, idx_meta, out_axis_size, plan);
    }

    const pso = try catalog.precompiled_catalog.compileUnit(&ctx.pipelines,
        ctx.dev,
        .msl,
        metal_units.get(plan.backing.precompiled).source,
        plan.kernel_name.sliceZ(),
        .mlx_stock,
    );
    const facts: op_contract.Facts(SrcOutArg) = .init(.{ .src = upd_t.facts(), .out = out_t.facts() });
    const out_elems = out_t.elemCount();
    if (plan.is_complex64) {
        if (plan.op != .sum or plan.out_dtype != .uint64) return ext.Error.UnsupportedOperation;
        const contract = comptime srcOutContract(.uint64, comptimeScatterAxisNamedKernelList(.sum, "complex64"), .strided);
        const v = try op_contract.validate(&contract, .stock, &facts, .{ .out_elems = out_elems });
        return bindAndLaunchScatterAxisWithTicket(enc, v.ticket(), pso, upd_t, idx_t, out_t, upd_meta, idx_meta, out_axis_size, plan);
    }
    switch (plan.op) {
        .none => switch (plan.out_dtype) {
            .int64, .uint64 => return ext.Error.UnsupportedOperation,
            inline else => |dt| {
                const contract = comptime srcOutContract(dt, comptimeScatterAxisKernelList(.none, dt), .strided);
                const v = try op_contract.validate(&contract, .stock, &facts, .{ .out_elems = out_elems });
                return bindAndLaunchScatterAxisWithTicket(enc, v.ticket(), pso, upd_t, idx_t, out_t, upd_meta, idx_meta, out_axis_size, plan);
            },
        },
        .sum => switch (plan.out_dtype) {
            .int64, .uint64 => return ext.Error.UnsupportedOperation,
            inline else => |dt| {
                const contract = comptime srcOutContract(dt, comptimeScatterAxisKernelList(.sum, dt), .strided);
                const v = try op_contract.validate(&contract, .stock, &facts, .{ .out_elems = out_elems });
                return bindAndLaunchScatterAxisWithTicket(enc, v.ticket(), pso, upd_t, idx_t, out_t, upd_meta, idx_meta, out_axis_size, plan);
            },
        },
        else => return ext.Error.UnsupportedOperation,
    }
}

fn bindAndLaunchScatterWithTicket(
    enc: *ext.Encoder,
    ticket: anytype,
    pso: root.Pipeline,
    upd_t: ext.Tensor,
    idx_tensors: []const ext.Tensor,
    out_t: ext.Tensor,
    upd_meta: ArrayMeta,
    out_meta: ArrayMeta,
    idx_metas: []const ArrayMeta,
    axes: []const i32,
    plan: *const ScatterPlan,
) ext.Error!void {
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(upd_t, 1);
    try enc.setTensor(out_t, 2);

    var upd_shape_buf: [MAX_DIMS]i32 = @splat(0);
    var upd_strides_buf: [MAX_DIMS]i64 = @splat(0);
    for (0..upd_meta.ndim) |d| {
        upd_shape_buf[d] = upd_meta.shape[d];
        upd_strides_buf[d] = upd_meta.strides[d];
    }
    const upd_nd_len = @max(upd_meta.ndim, 1);
    var upd_ndim_sz: usize = upd_meta.ndim;
    var upd_size_sz: usize = @intCast(plan.upd_size);

    var out_shape_buf: [MAX_DIMS]i32 = @splat(0);
    var out_strides_buf: [MAX_DIMS]i64 = @splat(0);
    for (0..out_meta.ndim) |d| {
        out_shape_buf[d] = out_meta.shape[d];
        out_strides_buf[d] = out_meta.strides[d];
    }
    const out_nd_len = @max(out_meta.ndim, 1);
    var out_ndim_sz: usize = out_meta.ndim;

    var axes_buf: [METAL_MAX_INDEX_ARRAYS]i32 = @splat(0);
    for (axes, 0..) |a, i| axes_buf[i] = a;
    const axes_len = @max(axes.len, 1);

    var idx_shapes_buf: [METAL_MAX_INDEX_ARRAYS * MAX_DIMS]i32 = @splat(0);
    var idx_strides_buf: [METAL_MAX_INDEX_ARRAYS * MAX_DIMS]i64 = @splat(0);
    var idx_contigs_buf: [METAL_MAX_INDEX_ARRAYS]u8 = @splat(0);
    var idx_flat: usize = 0;
    for (idx_metas, 0..) |im, i| {
        for (0..im.ndim) |d| {
            idx_shapes_buf[idx_flat] = im.shape[d];
            idx_strides_buf[idx_flat] = im.strides[d];
            idx_flat += 1;
        }
        idx_contigs_buf[i] = if (im.row_contiguous) 1 else 0;
    }
    const idx_flat_len = @max(idx_flat, 1);
    const idx_contigs_len = @max(idx_metas.len, 1);
    var idx_ndim_i32: i32 = plan.idx_ndim;
    var idx_size_sz: usize = @intCast(plan.idx_size);

    try enc.setBytes(@ptrCast(&upd_shape_buf), upd_nd_len * @sizeOf(i32), 3);
    try enc.setBytes(@ptrCast(&upd_strides_buf), upd_nd_len * @sizeOf(i64), 4);
    try enc.setValue(usize, &upd_ndim_sz, 5);
    try enc.setValue(usize, &upd_size_sz, 6);
    try enc.setBytes(@ptrCast(&out_shape_buf), out_nd_len * @sizeOf(i32), 7);
    try enc.setBytes(@ptrCast(&out_strides_buf), out_nd_len * @sizeOf(i64), 8);
    try enc.setValue(usize, &out_ndim_sz, 9);
    try enc.setBytes(@ptrCast(&axes_buf), axes_len * @sizeOf(i32), 10);
    try enc.setBytes(@ptrCast(&idx_shapes_buf), idx_flat_len * @sizeOf(i32), 11);
    try enc.setBytes(@ptrCast(&idx_strides_buf), idx_flat_len * @sizeOf(i64), 12);
    try enc.setBytes(@ptrCast(&idx_contigs_buf), idx_contigs_len, 13);
    try enc.setValue(i32, &idx_ndim_i32, 14);
    try enc.setValue(usize, &idx_size_sz, 15);
    for (idx_tensors, 0..) |it, i| {
        try enc.setTensorReadOnly(it, @intCast(20 + i));
    }
    try enc.launchThreads(ticket, plan.grid_dims, plan.group_dims);
}

/// Encode `Scatter::eval_gpu` (`mlx_scatter{,_add,_prod,_max,_min}`).
/// Caller must have already copied `src` into `out_t`.
pub fn encodeScatter(
    ctx: *root.Context,
    enc: *ext.Encoder,
    jit_ticket: anytype,
    upd_t: ext.Tensor,
    idx_tensors: []const ext.Tensor,
    out_t: ext.Tensor,
    upd_meta: ArrayMeta,
    out_meta: ArrayMeta,
    idx_metas: []const ArrayMeta,
    axes: []const i32,
    plan: *const ScatterPlan,
) ext.Error!void {
    if (comptime @import("builtin").is_test) {
        _ = g_scatter_dispatches_for_test.fetchAdd(1, .monotonic);
    }
    if (plan.backing == .jit_tail) {
        recordJitTail(plan.kernel_name.slice());
        const src_msl = buildScatterJitSource(ctx.allocator, plan) catch return ext.Error.OutOfMemory;
        defer ctx.allocator.free(src_msl);
        const pso = try ctx.pipelines.getOrCompileLang(ctx.dev, .msl, src_msl, plan.kernel_name.sliceZ(), .mlx_stock);
        return bindAndLaunchScatterWithTicket(enc, jit_ticket, pso, upd_t, idx_tensors, out_t, upd_meta, out_meta, idx_metas, axes, plan);
    }

    const pso = try catalog.precompiled_catalog.compileUnit(&ctx.pipelines,
        ctx.dev,
        .msl,
        metal_units.get(plan.backing.precompiled).source,
        plan.kernel_name.sliceZ(),
        .mlx_stock,
    );
    const facts: op_contract.Facts(SrcOutArg) = .init(.{ .src = upd_t.facts(), .out = out_t.facts() });
    const out_elems = out_t.elemCount();
    if (plan.is_complex64) {
        if (plan.op != .sum or plan.out_dtype != .uint64) return ext.Error.UnsupportedOperation;
        const contract = comptime srcOutContract(.uint64, comptimeScatterNamedKernelList(.sum, "complex64"), .strided);
        const v = try op_contract.validate(&contract, .stock, &facts, .{ .out_elems = out_elems });
        return bindAndLaunchScatterWithTicket(enc, v.ticket(), pso, upd_t, idx_tensors, out_t, upd_meta, out_meta, idx_metas, axes, plan);
    }
    switch (plan.op) {
        inline else => |op| switch (plan.out_dtype) {
            .int64, .uint64 => return ext.Error.UnsupportedOperation,
            inline else => |dt| {
                const contract = comptime srcOutContract(dt, comptimeScatterKernelList(op, dt), .strided);
                const v = try op_contract.validate(&contract, .stock, &facts, .{ .out_elems = out_elems });
                return bindAndLaunchScatterWithTicket(enc, v.ticket(), pso, upd_t, idx_tensors, out_t, upd_meta, out_meta, idx_metas, axes, plan);
            },
        },
    }
}

/// Encode `MaskedScatter::eval_gpu` (`mlx_masked_scatter`).
/// Caller must have already copied `dst` into `out_t` and computed `scatter_offsets` via
/// exclusive `uint32` cumsum of `mask_flat` along axis 1.
pub fn encodeMaskedScatter(
    ctx: *root.Context,
    enc: *ext.Encoder,
    mask_flat_t: ext.Tensor,
    offsets_t: ext.Tensor,
    src_t: ext.Tensor,
    out_t: ext.Tensor,
    src_meta: ArrayMeta,
    plan: *const MaskedScatterPlan,
) ext.Error!void {
    const pso = try catalog.precompiled_catalog.compileUnit(&ctx.pipelines,
        ctx.dev,
        .msl,
        metal_units.get(plan.unit).source,
        plan.kernel_name.sliceZ(),
        .mlx_stock,
    );
    const facts: op_contract.Facts(SrcOutArg) = .init(.{ .src = src_t.facts(), .out = out_t.facts() });
    const out_elems = out_t.elemCount();
    switch (plan.out_dtype) {
        inline else => |dt| {
            const contract = comptime srcOutContract(dt, comptimeMaskedScatterKernelList(dt), .strided);
            const v = try op_contract.validate(&contract, .stock, &facts, .{ .out_elems = out_elems });
            const ticket = v.ticket();
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(mask_flat_t, 0);
            try enc.setTensorReadOnly(offsets_t, 1);
            try enc.setTensorReadOnly(src_t, 2);
            try enc.setTensor(out_t, 3);
            var src_shape_buf: [MAX_DIMS]i32 = @splat(0);
            var src_strides_buf: [MAX_DIMS]i64 = @splat(0);
            for (0..src_meta.ndim) |d| {
                src_shape_buf[d] = src_meta.shape[d];
                src_strides_buf[d] = src_meta.strides[d];
            }
            const nd_len = @max(src_meta.ndim, 1);
            var src_ndim_i32: i32 = @intCast(src_meta.ndim);
            var src_batch_sz: i64 = plan.src_batch_size;
            var mask_batch_sz: i64 = plan.mask_batch_size;
            try enc.setBytes(@ptrCast(&src_shape_buf), nd_len * @sizeOf(i32), 4);
            try enc.setBytes(@ptrCast(&src_strides_buf), nd_len * @sizeOf(i64), 5);
            try enc.setValue(i32, &src_ndim_i32, 6);
            try enc.setValue(i64, &src_batch_sz, 7);
            try enc.setValue(i64, &mask_batch_sz, 8);
            try enc.launchThreads(ticket, .{ plan.total, 1, 1 }, plan.group_dims);
        },
    }
}

fn bindAndLaunchSliceUpdateOp(
    enc: *ext.Encoder,
    ticket: anytype,
    pso: root.Pipeline,
    upd_t: ext.Tensor,
    out_t: ext.Tensor,
    out_offset: i64,
    plan: *const SliceUpdateOpPlan,
) ext.Error!void {
    const nd = plan.dims.ndim;
    var ndim_i32: i32 = @intCast(nd);
    var size = plan.size;
    var off = out_offset;
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(upd_t, 0);
    try enc.setTensor(out_t, 1);
    try enc.setBytes(@ptrCast(&plan.dims.shape), nd * @sizeOf(i32), 2);
    try enc.setBytes(@ptrCast(&plan.dims.strides[0]), nd * @sizeOf(i64), 3);
    try enc.setValue(i32, &ndim_i32, 4);
    try enc.setValue(i64, &size, 5);
    try enc.setBytes(@ptrCast(&plan.dims.strides[1]), nd * @sizeOf(i64), 6);
    try enc.setValue(i64, &off, 7);
    try enc.launchThreads(ticket, plan.grid_dims, plan.group_dims);
}

/// Encode the reducing `SliceUpdate::eval_gpu` (`mlx_slice_update_{add,prod,max,min}`).
/// Caller must have already copied `src` into `out_t`; `out_offset` is the slice's first element in it.
pub fn encodeSliceUpdateOp(
    ctx: *root.Context,
    enc: *ext.Encoder,
    jit_ticket: anytype,
    upd_t: ext.Tensor,
    out_t: ext.Tensor,
    out_offset: i64,
    plan: *const SliceUpdateOpPlan,
) ext.Error!void {
    if (plan.backing == .jit_tail) {
        recordJitTail(plan.kernel_name.slice());
        const src_msl = buildSliceUpdateOpJitSource(ctx.allocator, plan) catch return ext.Error.OutOfMemory;
        defer ctx.allocator.free(src_msl);
        const pso = try ctx.pipelines.getOrCompileLang(ctx.dev, .msl, src_msl, plan.kernel_name.sliceZ(), .mlx_stock);
        return bindAndLaunchSliceUpdateOp(enc, jit_ticket, pso, upd_t, out_t, out_offset, plan);
    }
    const pso = try catalog.precompiled_catalog.compileUnit(&ctx.pipelines,
        ctx.dev,
        .msl,
        metal_units.get(plan.backing.precompiled).source,
        plan.kernel_name.sliceZ(),
        .mlx_stock,
    );
    const facts: op_contract.Facts(SrcOutArg) = .init(.{ .src = upd_t.facts(), .out = out_t.facts() });
    switch (plan.op) {
        inline .sum, .prod => |op| switch (plan.dtype) {
            inline .float32, .float16, .bfloat16 => |dt| {
                const contract = comptime srcOutContractRole(dt, comptimeSliceUpdateOpKernelList(op, dt), .strided, .buffer_rw, .strided);
                const v = try op_contract.validate(&contract, .stock, &facts, .{ .out_elems = out_t.elemCount() });
                return bindAndLaunchSliceUpdateOp(enc, v.ticket(), pso, upd_t, out_t, out_offset, plan);
            },
            else => return ext.Error.UnsupportedOperation,
        },
        else => return ext.Error.UnsupportedOperation,
    }
}
