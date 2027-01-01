// SPDX-License-Identifier: Apache-2.0
//! Single route & encoder owner for Stock MLX v0.33.0 reduction Metal kernels
//! (`packages/quickgroup-elem/kernels/qs_mlx_reduce_{sum_prod,minmax,bool}.metal`, #1362 / #1369).
//!
//! Structure follows the two-stage Stock MLX routing contract:
//! 1. Stock MLX v0.33.0 decision functions ported 1-to-1 with original names, inputs, order, and
//!    exact file:line references:
//!    - `ReductionPlanType`, `shapes_without_reduction_axes`, `get_reduction_plan`
//!      (`mlx/backend/common/reduce.h:14-21`, `mlx/backend/common/reduce.cpp:8-154`)
//!    - `collapse_contiguous_dims` (`mlx/backend/common/utils.cpp:20-82`)
//!    - `get_2d_grid_dims_common` (`mlx/backend/common/utils.cpp:156-179`)
//!    - `get_kernel_reduce_ndim`, `threadgroup_size_from_row_size`, `remap_reduce_types`,
//!      `RowReduceArgs`, `ColReduceArgs`, `output_grid_for_col_reduce`,
//!      `all_reduce_dispatch`, `row_reduce_general_dispatch`, `strided_reduce_general_dispatch`
//!      (`mlx/backend/metal/reduce.cpp:20-965`)
//! 2. Separate kernel-mapping & encoding step (`encodeInitReduce`,
//!    `encodeReduce`) that maps Stock's chosen kernel name to its vendored Metal unit and
//!    validates every dispatch via `op_contract`.

const std = @import("std");
const metal_units = @import("metal_units");
const op_contract = @import("op_contract");
const ext = @import("quicksilver").ext;
const root = @import("quicksilver");
const catalog = @import("quickgroup_catalog");

pub const MAX_DIMS: usize = ext.types.MAX_DIMS;
pub const REDUCE_N_READS: usize = 4; // mlx/backend/metal/kernels/defines.h:15
pub const REDUCE_N_WRITES: usize = 4; // mlx/backend/metal/kernels/defines.h:16

pub const ReduceOp = enum {
    sum,
    prod,
    min,
    max,
    and_,
    or_,
    pub fn opName(self: ReduceOp) []const u8 {
        return switch (self) {
            .sum => "sum",
            .prod => "prod",
            .min => "min",
            .max => "max",
            .and_ => "and",
            .or_ => "or",
        };
    }

    /// Stock `Reduce::eval_gpu` (`mlx/backend/metal/reduce.cpp:980-999`):
    /// `Min` on `bool_` becomes `"and"`, `Max` on `bool_` becomes `"or"`.
    pub fn effectiveOp(self: ReduceOp, out_dt: ext.DType) ReduceOp {
        if (out_dt == .bool_) {
            if (self == .min) return .and_;
            if (self == .max) return .or_;
        }
        return self;
    }

    /// Stock `mlx/ops.cpp` output dtype rule for `sum`/`prod`/`min`/`max`/`all`/`any`.
    pub fn outputDType(self: ReduceOp, in_dt: ext.DType) ext.DType {
        return switch (self) {
            .and_, .or_ => .bool_,
            .min, .max => in_dt,
            .sum, .prod => switch (in_dt) {
                .bool_, .int8, .int16, .int32 => .int32,
                .int64 => .int64,
                .uint8, .uint16, .uint32 => .uint32,
                .uint64 => .uint64,
                .float16, .bfloat16, .float32 => in_dt,
            },
        };
    }
};

/// Stock MLX v0.33.0 `type_to_name` (`mlx/backend/metal/utils.cpp:8-51`).
pub fn type_to_name(dt: ext.DType) []const u8 {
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
        .float32 => "float32",
        .bfloat16 => "bfloat16",
    };
}

/// Stock MLX v0.33.0 `ReductionPlanType` (`mlx/backend/common/reduce.h:14-21`).
pub const ReductionPlanType = enum {
    ContiguousAllReduce,
    ContiguousReduce,
    GeneralContiguousReduce,
    ContiguousStridedReduce,
    GeneralStridedReduce,
    GeneralReduce,
};

pub const ShapeVec = struct {
    len: usize = 0,
    shape: [MAX_DIMS]i32 = @splat(0),
    strides: [MAX_DIMS]i64 = @splat(0),
    pub fn push(self: *ShapeVec, s: i32, st: i64) void {
        self.shape[self.len] = s;
        self.strides[self.len] = st;
        self.len += 1;
    }

    pub fn pop(self: *ShapeVec) void {
        self.len -= 1;
    }

    pub fn erase(self: *ShapeVec, idx: usize) void {
        var i = idx;
        while (i + 1 < self.len) : (i += 1) {
            self.shape[i] = self.shape[i + 1];
            self.strides[i] = self.strides[i + 1];
        }
        self.len -= 1;
    }
};

pub const ReductionPlan = struct {
    plan_type: ReductionPlanType,
    dims: ShapeVec = .{},
};

/// Minimal array metadata read by Stock MLX `get_reduction_plan` and `Reduce::eval_gpu`.
pub const ArrayMeta = struct {
    ndim: usize,
    shape: [MAX_DIMS]i32,
    strides: [MAX_DIMS]i64,
    size: u64,
    data_size: u64,
    nbytes: u64,
    dtype: ext.DType,
    contiguous: bool,
    row_contiguous: bool,
};

/// Stock MLX v0.33.0 `shapes_without_reduction_axes` (`mlx/backend/common/reduce.cpp:8-18`).
/// `axes` must be sorted ascending without duplicates.
pub fn shapes_without_reduction_axes(in: ArrayMeta, axes: []const usize) ShapeVec {
    var out: ShapeVec = .{ .len = in.ndim, .shape = in.shape, .strides = in.strides };
    var i: usize = axes.len;
    while (i > 0) {
        i -= 1;
        out.erase(axes[i]);
    }
    return out;
}

/// Stock MLX v0.33.0 single-array `collapse_contiguous_dims(shape, strides, size_cap)`
/// (`mlx/backend/common/utils.cpp:84-117`).
/// Skips size-1 axes first, merges adjacent dimensions whenever `strides[i] * shape[i] == last_stride`
/// and the product stays `<= size_cap`, and returns `shape = {1}, strides = {1}` when every axis
/// of a non-empty shape has size 1.
pub fn collapse_contiguous_dims_1(shape: []const i32, strides: []const i64, size_cap: i64) ShapeVec {
    var out: ShapeVec = .{};
    if (shape.len == 0) return out;
    for (shape, strides) |s, st| {
        if (s == 1) continue;
        if (out.len == 0) {
            out.push(s, st);
            continue;
        }
        const prev_idx = out.len - 1;
        const prod: i64 = @as(i64, out.shape[prev_idx]) * @as(i64, s);
        if (st * @as(i64, s) != out.strides[prev_idx] or prod > size_cap) {
            out.push(s, st);
        } else {
            out.shape[prev_idx] = @intCast(prod);
            out.strides[prev_idx] = st;
        }
    }
    if (out.len == 0) {
        out.push(1, 1);
    }
    return out;
}

/// Stock MLX v0.33.0 single-array `collapse_contiguous_dims` (`mlx/backend/common/utils.cpp:84-117`).
pub fn collapse_contiguous_dims(in: ShapeVec, size_cap: i64) ShapeVec {
    return collapse_contiguous_dims_1(in.shape[0..in.len], in.strides[0..in.len], size_cap);
}

/// Stock MLX v0.33.0 `get_reduction_plan(x, axes)` (`mlx/backend/common/reduce.cpp:29-154`).
/// Pure decision function: knows nothing about which kernels are vendored.
/// `axes` must be sorted ascending without duplicates, and at least one axis has `shape > 1`.
pub fn get_reduction_plan(x: ArrayMeta, axes: []const usize) ReductionPlan {
    // The data is all there and we are reducing over everything.
    if (x.size == x.data_size and axes.len == x.ndim and x.contiguous) {
        return .{ .plan_type = .ContiguousAllReduce };
    }

    // Row contiguous input so the output is row contiguous.
    if (x.row_contiguous) {
        var dims: ShapeVec = .{};
        dims.push(x.shape[axes[0]], x.strides[axes[0]]);
        for (1..axes.len) |i| {
            const ax = axes[i];
            const prev_ax = axes[i - 1];
            const prod: i64 = @as(i64, dims.shape[dims.len - 1]) * @as(i64, x.shape[ax]);
            if (ax == prev_ax + 1 and x.shape[ax] > 1 and prod <= std.math.maxInt(i32)) {
                dims.shape[dims.len - 1] = @intCast(prod);
                dims.strides[dims.len - 1] = x.strides[ax];
            } else {
                dims.push(x.shape[ax], x.strides[ax]);
            }
        }

        // Remove singleton axes from the plan.
        var i: usize = dims.len;
        while (i > 0) {
            i -= 1;
            if (dims.shape[i] == 1) dims.erase(i);
        }

        if (dims.len > 0) {
            if (dims.strides[dims.len - 1] == 1) {
                return .{ .plan_type = .ContiguousReduce, .dims = dims };
            } else if (dims.strides[dims.len - 1] > 1) {
                return .{ .plan_type = .ContiguousStridedReduce, .dims = dims };
            }
        }
    }

    // Sort reduction axes by stride to merge them and detect contiguous / strided patterns.
    const Pair = struct { shape: i32, stride: i64 };
    var reds: [MAX_DIMS]Pair = undefined;
    var rlen: usize = 0;
    for (axes) |a| {
        if (x.shape[a] > 1) {
            reds[rlen] = .{ .shape = x.shape[a], .stride = x.strides[a] };
            rlen += 1;
        }
    }
    std.sort.insertion(Pair, reds[0..rlen], {}, struct {
        fn lessThan(_: void, a: Pair, b: Pair) bool {
            const a_is_zero = a.stride == 0;
            const b_is_zero = b.stride == 0;
            return if (a_is_zero != b_is_zero) a.stride < b.stride else a.stride > b.stride;
        }
    }.lessThan);

    var i: usize = rlen;
    while (i > 1) {
        i -= 1;
        const a = reds[i];
        const b = reds[i - 1];
        const prod: i64 = @as(i64, a.shape) * @as(i64, b.shape);
        if (b.stride == @as(i64, a.shape) * a.stride and prod <= std.math.maxInt(i32)) {
            reds[i - 1] = .{ .shape = @intCast(prod), .stride = a.stride };
            var j = i;
            while (j + 1 < rlen) : (j += 1) reds[j] = reds[j + 1];
            rlen -= 1;
        }
    }

    var dims: ShapeVec = .{};
    for (0..rlen) |idx| dims.push(reds[idx].shape, reds[idx].stride);

    if (dims.len > 0 and dims.strides[dims.len - 1] == 1) {
        return .{ .plan_type = .GeneralContiguousReduce, .dims = dims };
    }

    if (dims.len > 0 and dims.strides[dims.len - 1] > 1) {
        var size: i64 = 1;
        var have_expand = false;
        var d: usize = x.ndim;
        while (d > 0) {
            d -= 1;
            if (axes[axes.len - 1] == d) continue;
            const stride_i = x.strides[d];
            const shape_i = x.shape[d];
            if (stride_i == 0) {
                if (shape_i == 1) continue;
                have_expand = true;
                break;
            }
            if (stride_i != size and shape_i != 1) break;
            size *= shape_i;
        }
        const last_stride = dims.strides[dims.len - 1];
        if (size > last_stride or (size == last_stride and !have_expand)) {
            return .{ .plan_type = .GeneralStridedReduce, .dims = dims };
        }
    }

    return .{ .plan_type = .GeneralReduce, .dims = dims };
}

/// Stock MLX v0.33.0 `get_kernel_reduce_ndim` (`mlx/backend/metal/reduce.cpp:212-220`).
pub fn get_kernel_reduce_ndim(reduce_ndim: usize) u32 {
    if (reduce_ndim <= 1) return 1;
    if (reduce_ndim == 2) return 2;
    return 5;
}

/// Stock MLX v0.33.0 `threadgroup_size_from_row_size` (`mlx/backend/metal/reduce.cpp:222-238`).
pub fn threadgroup_size_from_row_size(row_size: u64) u32 {
    if (row_size <= 512) return 32;
    if (row_size <= 1024) return 128;
    const reads = (row_size + REDUCE_N_READS - 1) / REDUCE_N_READS;
    const rounded = ((reads + 31) / 32) * 32;
    return @intCast(@min(@as(u64, 1024), rounded));
}

pub const RemappedTypes = struct {
    in_type: ext.DType,
    out_type: ext.DType,
};

/// Stock MLX v0.33.0 `remap_reduce_types` (`mlx/backend/metal/reduce.cpp:248-302`).
pub fn remap_reduce_types(in_dt: ext.DType, op: ReduceOp) RemappedTypes {
    switch (op) {
        .sum, .prod => return switch (in_dt) {
            .uint8 => .{ .in_type = .uint8, .out_type = .uint32 },
            .uint16 => .{ .in_type = .uint16, .out_type = .uint32 },
            .uint32 => .{ .in_type = .uint32, .out_type = .uint32 },
            .uint64 => .{ .in_type = .uint64, .out_type = .uint64 },
            .int8 => .{ .in_type = .int8, .out_type = .int32 },
            .int16 => .{ .in_type = .int16, .out_type = .int32 },
            .int32 => .{ .in_type = .int32, .out_type = .int32 },
            .int64 => .{ .in_type = .int64, .out_type = .int64 },
            .bool_ => .{ .in_type = .int8, .out_type = .int32 },
            .float16, .bfloat16, .float32 => .{ .in_type = in_dt, .out_type = in_dt },
        },
        .and_, .or_ => return switch (in_dt) {
            .float16 => .{ .in_type = .float16, .out_type = .bool_ },
            .bfloat16 => .{ .in_type = .bfloat16, .out_type = .bool_ },
            .float32 => .{ .in_type = .float32, .out_type = .bool_ },
            .bool_ => .{ .in_type = .bool_, .out_type = .bool_ },
            .int8, .uint8 => .{ .in_type = .int8, .out_type = .bool_ },
            .int16, .uint16 => .{ .in_type = .int16, .out_type = .bool_ },
            .int32, .uint32 => .{ .in_type = .int32, .out_type = .bool_ },
            .int64, .uint64 => .{ .in_type = .int64, .out_type = .bool_ },
        },
        .min, .max => return .{ .in_type = in_dt, .out_type = in_dt },
    }
}

/// Stock MLX v0.33.0 `get_2d_grid_dims_common` (`mlx/backend/common/utils.cpp:156-179`).
pub fn get_2d_grid_dims_common(shape: []const i32, strides: []const i64) ![3]u32 {
    if (shape.len != strides.len) return ext.Error.InvalidShape;
    var grid_x: u64 = 1;
    var grid_y: u64 = 1;
    for (0..shape.len) |i| {
        if (shape[i] <= 0) return ext.Error.InvalidShape;
        if (strides[i] == 0) continue;
        const dim: u64 = @intCast(shape[i]);
        const prod_x = std.math.mul(u64, grid_x, dim) catch null;
        if (prod_x != null and prod_x.? < std.math.maxInt(u32)) {
            grid_x = prod_x.?;
        } else {
            grid_y = std.math.mul(u64, grid_y, dim) catch return ext.Error.InvalidShape;
        }
    }
    if (grid_y > std.math.maxInt(u32) or grid_x > std.math.maxInt(u32)) {
        return ext.Error.InvalidShape;
    }
    if (grid_y > grid_x) {
        std.mem.swap(u64, &grid_x, &grid_y);
    }
    return .{ @intCast(grid_x), @intCast(grid_y), 1 };
}

/// Stock MLX v0.33.0 `RowReduceArgs` (`mlx/backend/metal/reduce.cpp:20-85`).
pub const RowReduceArgs = struct {
    non_red: ShapeVec = .{},
    red: ShapeVec = .{},
    non_row_reductions: u64 = 1,
    row_size: u64 = 1,
    pub fn init(in: ArrayMeta, plan: ReductionPlan, axes: []const usize) RowReduceArgs {
        var args: RowReduceArgs = .{};
        args.row_size = @intCast(plan.dims.shape[plan.dims.len - 1]);
        args.red = plan.dims;
        args.red.pop();
        var nr: u64 = 1;
        for (0..args.red.len) |i| nr *= @intCast(args.red.shape[i]);
        args.non_row_reductions = nr;

        const without = shapes_without_reduction_axes(in, axes);
        args.non_red = collapse_contiguous_dims(without, std.math.maxInt(i32));
        return args;
    }
};

/// Stock MLX v0.33.0 `ColReduceArgs` (`mlx/backend/metal/reduce.cpp:87-186`).
pub const ColReduceArgs = struct {
    non_red: ShapeVec = .{},
    red: ShapeVec = .{},
    non_col_reductions: u64 = 1,
    reduction_size: u64 = 1,
    reduction_stride: i64 = 1,
    pub fn init(in: ArrayMeta, plan: ReductionPlan, axes: []const usize) ColReduceArgs {
        var args: ColReduceArgs = .{};
        args.reduction_size = @intCast(plan.dims.shape[plan.dims.len - 1]);
        args.reduction_stride = plan.dims.strides[plan.dims.len - 1];
        args.red = plan.dims;
        args.red.pop();
        var nc: u64 = 1;
        for (0..args.red.len) |i| nc *= @intCast(args.red.shape[i]);
        args.non_col_reductions = nc;

        var stride_back: i64 = 1;
        var without = shapes_without_reduction_axes(in, axes);
        while (without.len > 0 and stride_back < args.reduction_stride) {
            stride_back *= without.shape[without.len - 1];
            without.pop();
        }
        args.non_red = collapse_contiguous_dims(without, std.math.maxInt(i32));
        return args;
    }

    pub fn initIntermediate(outer_blocks: u64, out_size: u64) ColReduceArgs {
        var args: ColReduceArgs = .{};
        args.reduction_size = outer_blocks;
        args.reduction_stride = @intCast(out_size);
        args.non_col_reductions = 1;
        args.red.push(@intCast(outer_blocks), @intCast(out_size));
        return args;
    }
};

/// Stock MLX v0.33.0 `output_grid_for_col_reduce` (`mlx/backend/metal/reduce.cpp:240-247`).
pub fn output_grid_for_col_reduce(out_shape: []const i32, out_strides: []const i64, reduction_stride: i64) ![3]u32 {
    var len = out_shape.len;
    while (len > 0 and out_strides[len - 1] < reduction_stride) {
        len -= 1;
    }
    return get_2d_grid_dims_common(out_shape[0..len], out_strides[0..len]);
}

pub const ReduceStrategy = enum {
    init_only,
    all_1pass,
    all_2pass,
    row_small,
    row_simple,
    row_looped,
    col_small,
    col_longcolumn,
    col_2pass,
    col_looped,
};

pub const ReduceDecision = struct {
    op: ReduceOp,
    in_type: ext.DType,
    out_type: ext.DType,
    plan: ReductionPlan,
    strategy: ReduceStrategy,
    large: bool = false,
    kernel_ndim: u32 = 1,
    /// Pass-1 intermediate element count (`out_type`); 0 for single-pass strategies.
    scratch_elems: u64 = 0,
    outer_blocks: u64 = 0,
    all_2pass_tg2: u32 = 0,
    row_args: RowReduceArgs = .{},
    col_args: ColReduceArgs = .{},
    is_complex64: bool = false,
};

/// Complex64 variant of `decideReduce`: complex64 GPU buffers use a `.uint64` carrier (same
/// 8-byte element size as `complex64_t`), so every Stock MLX reduction threshold matches verbatim.
pub fn decideComplex64Reduce(
    op_raw: ReduceOp,
    in: ArrayMeta,
    out_size: u64,
    axes: []const usize,
    plan: ReductionPlan,
) ReduceDecision {
    var m = in;
    m.dtype = .uint64;
    var dec = decideReduce(op_raw, m, out_size, axes, plan);
    dec.in_type = .uint64;
    dec.is_complex64 = true;
    return dec;
}

/// Stock MLX v0.33.0 dispatch decision (`Reduce::eval_gpu` + `all_reduce_dispatch` +
/// `row_reduce_general_dispatch` + `strided_reduce_general_dispatch`, `reduce.cpp:329-1055`).
/// Pure decision function (Stage 1): caller handles `GeneralReduce` contiguous copy before calling
/// again, and handles `in.size == 0` via `.init_only`.
pub fn decideReduce(
    op_raw: ReduceOp,
    in: ArrayMeta,
    out_size: u64,
    axes: []const usize,
    plan: ReductionPlan,
) ReduceDecision {
    const out_dt = op_raw.outputDType(in.dtype);
    const eff_op = op_raw.effectiveOp(out_dt);
    const remapped = remap_reduce_types(in.dtype, eff_op);

    if (in.size == 0) {
        return .{
            .op = eff_op,
            .in_type = remapped.in_type,
            .out_type = remapped.out_type,
            .plan = plan,
            .strategy = .init_only,
        };
    }

    const large = in.size > std.math.maxInt(i32) or in.data_size > std.math.maxInt(i32);

    switch (plan.plan_type) {
        .ContiguousAllReduce => {
            if (in.size <= REDUCE_N_READS * 1024) {
                return .{
                    .op = eff_op,
                    .in_type = remapped.in_type,
                    .out_type = remapped.out_type,
                    .plan = plan,
                    .strategy = .all_1pass,
                    .large = large,
                };
            }
            const small_nbytes = in.nbytes <= (@as(u64, 1) << 26);
            const n_rows: u64 = if (small_nbytes) 32 * REDUCE_N_READS else 1024 * REDUCE_N_READS;
            const pass2_width: u32 = @intCast(n_rows / REDUCE_N_READS);
            return .{
                .op = eff_op,
                .in_type = remapped.in_type,
                .out_type = remapped.out_type,
                .plan = plan,
                .strategy = .all_2pass,
                .large = large,
                .scratch_elems = n_rows,
                .outer_blocks = n_rows,
                .all_2pass_tg2 = pass2_width,
            };
        },
        .ContiguousReduce, .GeneralContiguousReduce => {
            const rargs = RowReduceArgs.init(in, plan, axes);
            const knd = get_kernel_reduce_ndim(rargs.red.len);
            if (rargs.row_size <= 64 and rargs.non_row_reductions <= std.math.maxInt(u32) - 31) {
                return .{
                    .op = eff_op,
                    .in_type = remapped.in_type,
                    .out_type = remapped.out_type,
                    .plan = plan,
                    .strategy = .row_small,
                    .large = large,
                    .kernel_ndim = knd,
                    .row_args = rargs,
                };
            }
            if (plan.plan_type == .ContiguousReduce and rargs.red.len == 0 and
                in.size / rargs.row_size >= 32)
            {
                return .{
                    .op = eff_op,
                    .in_type = remapped.in_type,
                    .out_type = remapped.out_type,
                    .plan = plan,
                    .strategy = .row_simple,
                    .large = large,
                    .kernel_ndim = knd,
                    .row_args = rargs,
                };
            }
            return .{
                .op = eff_op,
                .in_type = remapped.in_type,
                .out_type = remapped.out_type,
                .plan = plan,
                .strategy = .row_looped,
                .large = large,
                .kernel_ndim = knd,
                .row_args = rargs,
            };
        },
        .ContiguousStridedReduce, .GeneralStridedReduce => {
            var cargs = ColReduceArgs.init(in, plan, axes);
            const total = cargs.reduction_size * cargs.non_col_reductions;
            // All col_reduce_* kernels append (reduction_size, reduction_stride) to reduce_shape/strides.
            cargs.red.push(@intCast(cargs.reduction_size), cargs.reduction_stride);
            const knd = get_kernel_reduce_ndim(cargs.red.len);

            if (total < 32) {
                return .{
                    .op = eff_op,
                    .in_type = remapped.in_type,
                    .out_type = remapped.out_type,
                    .plan = plan,
                    .strategy = .col_small,
                    .large = large,
                    .kernel_ndim = knd,
                    .col_args = cargs,
                };
            }
            if (cargs.reduction_stride < 32 and total >= 1024) {
                const outer_blocks: u64 = if (total >= 32768) 128 else 32;
                return .{
                    .op = eff_op,
                    .in_type = remapped.in_type,
                    .out_type = remapped.out_type,
                    .plan = plan,
                    .strategy = .col_longcolumn,
                    .large = large,
                    .kernel_ndim = knd,
                    .scratch_elems = outer_blocks * out_size,
                    .outer_blocks = outer_blocks,
                    .col_args = cargs,
                };
            }
            if (total > 256 and out_size / 32 < 1024) {
                const outer_blocks: u64 = 32;
                return .{
                    .op = eff_op,
                    .in_type = remapped.in_type,
                    .out_type = remapped.out_type,
                    .plan = plan,
                    .strategy = .col_2pass,
                    .large = large,
                    .kernel_ndim = knd,
                    .scratch_elems = outer_blocks * out_size,
                    .outer_blocks = outer_blocks,
                    .col_args = cargs,
                };
            }
            return .{
                .op = eff_op,
                .in_type = remapped.in_type,
                .out_type = remapped.out_type,
                .plan = plan,
                .strategy = .col_looped,
                .large = large,
                .kernel_ndim = knd,
                .col_args = cargs,
            };
        },
        .GeneralReduce => unreachable, // caller materializes contiguous copy & re-plans first
    }
}

fn formatKernelNameStr(
    buf: *[96]u8,
    strategy: ReduceStrategy,
    op: ReduceOp,
    tn: []const u8,
    large: bool,
    knd: u32,
) [:0]const u8 {
    const op_s = op.opName();
    const lg: []const u8 = if (large) "_large" else "";
    const s = switch (strategy) {
        .init_only => std.fmt.bufPrint(buf[0 .. buf.len - 1], "init_reduce_{s}{s}", .{ op_s, tn }),
        .all_1pass, .all_2pass => std.fmt.bufPrint(buf[0 .. buf.len - 1], "all_reduce_{s}{s}", .{ op_s, tn }),
        .row_small => std.fmt.bufPrint(buf[0 .. buf.len - 1], "row_reduce_small{s}_{d}_reduce_{s}{s}", .{ lg, knd, op_s, tn }),
        .row_simple => std.fmt.bufPrint(buf[0 .. buf.len - 1], "row_reduce_simple_{s}{s}", .{ op_s, tn }),
        .row_looped => std.fmt.bufPrint(buf[0 .. buf.len - 1], "row_reduce_looped{s}_{d}_reduce_{s}{s}", .{ lg, knd, op_s, tn }),
        .col_small => std.fmt.bufPrint(buf[0 .. buf.len - 1], "col_reduce_small{s}_{d}_reduce_{s}{s}", .{ lg, knd, op_s, tn }),
        .col_longcolumn => std.fmt.bufPrint(buf[0 .. buf.len - 1], "col_reduce_longcolumn{s}_{d}_reduce_{s}{s}", .{ lg, knd, op_s, tn }),
        .col_2pass => std.fmt.bufPrint(buf[0 .. buf.len - 1], "col_reduce_2pass{s}_{d}_32_32_reduce_{s}{s}", .{ lg, knd, op_s, tn }),
        .col_looped => std.fmt.bufPrint(buf[0 .. buf.len - 1], "col_reduce_looped{s}_{d}_32_32_reduce_{s}{s}", .{ lg, knd, op_s, tn }),
    } catch unreachable;
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

/// Format exact Stock MLX kernel name for a single pass.
pub fn formatKernelName(
    buf: *[96]u8,
    strategy: ReduceStrategy,
    op: ReduceOp,
    dt: ext.DType,
    large: bool,
    knd: u32,
) [:0]const u8 {
    return formatKernelNameStr(buf, strategy, op, type_to_name(dt), large, knd);
}

fn formatDecisionKernelName(
    buf: *[96]u8,
    strategy: ReduceStrategy,
    dec: ReduceDecision,
    dt: ext.DType,
    large: bool,
    knd: u32,
) [:0]const u8 {
    return if (dec.is_complex64 and dt == .uint64)
        formatKernelNameStr(buf, strategy, dec.op, "complex64", large, knd)
    else
        formatKernelName(buf, strategy, dec.op, dt, large, knd);
}

fn isValidKernelInDType(op: ReduceOp, in_dt: ext.DType) bool {
    return switch (op) {
        .sum, .prod, .min, .max => in_dt != .bool_,
        .and_, .or_ => switch (in_dt) {
            .bool_, .int8, .int16, .int32, .int64, .float16, .bfloat16, .float32 => true,
            else => false,
        },
    };
}

fn isValidInitOutDType(op: ReduceOp, out_dt: ext.DType) bool {
    return switch (op) {
        .and_, .or_ => out_dt == .bool_,
        .sum, .prod => switch (out_dt) {
            .int32, .int64, .uint32, .uint64, .float16, .bfloat16, .float32 => true,
            else => false,
        },
        .min, .max => true,
    };
}

// ---------------------------------------------------------------------------
// OpContract authorization for Stock reduction kernels (zero OA-V1 exemptions)
// ---------------------------------------------------------------------------

fn comptimeConcatZ(comptime parts: []const []const u8) [:0]const u8 {
    comptime {
        var total: usize = 0;
        for (parts) |p| total += p.len;
        var buf: [total:0]u8 = undefined;
        var pos: usize = 0;
        for (parts) |p| {
            @memcpy(buf[pos .. pos + p.len], p);
            pos += p.len;
        }
        buf[total] = 0;
        const final = buf;
        return &final;
    }
}

const InitArg = enum { out };
const ReduceArg = enum { in, out };
const SingleRoute = enum { stock };
const OutElems = struct { out_elems: u64 };

fn initDims(
    facts: *const op_contract.Facts(InitArg),
    d: OutElems,
) op_contract.Error!op_contract.Need(InitArg, OutElems) {
    _ = facts;
    if (d.out_elems == 0) return op_contract.Error.InvalidShape;
    return .{
        .dims = d,
        .elems = .init(.{ .out = d.out_elems }),
    };
}

fn reduceDims(
    facts: *const op_contract.Facts(ReduceArg),
    d: OutElems,
) op_contract.Error!op_contract.Need(ReduceArg, OutElems) {
    _ = facts;
    if (d.out_elems == 0) return op_contract.Error.InvalidShape;
    return .{
        .dims = d,
        .elems = .init(.{ .in = 1, .out = d.out_elems }),
    };
}

fn allowedInDTypes(comptime op: ReduceOp, comptime in_dt: ext.DType) op_contract.DTypeSet {
    return switch (op) {
        .sum, .prod => if (in_dt == .int8)
            op_contract.DTypeSet.fromSlice(&.{ .int8, .bool_ })
        else
            op_contract.DTypeSet.only(in_dt),
        .and_, .or_ => switch (in_dt) {
            .int8 => op_contract.DTypeSet.fromSlice(&.{ .int8, .uint8 }),
            .int16 => op_contract.DTypeSet.fromSlice(&.{ .int16, .uint16 }),
            .int32 => op_contract.DTypeSet.fromSlice(&.{ .int32, .uint32 }),
            .int64 => op_contract.DTypeSet.fromSlice(&.{ .int64, .uint64 }),
            else => op_contract.DTypeSet.only(in_dt),
        },
        .min, .max => op_contract.DTypeSet.only(in_dt),
    };
}

/// `init_reduce_*`, `all_reduce_*`, `row_reduce_simple_*` and every `*_large_*` index with 64 bits, the others with `int`
/// (`reduce.metal:50-122`, `reduction/reduce_init.h`).
fn indexRule(comptime large: bool) op_contract.IndexRule {
    return .{ .width = if (large) .i64 else .i32, .counts = .elements };
}

fn comptimeReduceKernelListForType(comptime op: ReduceOp, comptime tn: []const u8, comptime large_only: bool) []const [:0]const u8 {
    comptime {
        @setEvalBranchQuota(100_000);
        const op_s = op.opName();
        const prefixes = if (large_only) [_][]const u8{
            "all_reduce_",
            "row_reduce_simple_",
            "row_reduce_small_large_1_reduce_",
            "row_reduce_small_large_2_reduce_",
            "row_reduce_small_large_5_reduce_",
            "row_reduce_looped_large_1_reduce_",
            "row_reduce_looped_large_2_reduce_",
            "row_reduce_looped_large_5_reduce_",
            "col_reduce_small_large_1_reduce_",
            "col_reduce_small_large_2_reduce_",
            "col_reduce_small_large_5_reduce_",
            "col_reduce_longcolumn_large_1_reduce_",
            "col_reduce_longcolumn_large_2_reduce_",
            "col_reduce_longcolumn_large_5_reduce_",
            "col_reduce_looped_large_1_32_32_reduce_",
            "col_reduce_looped_large_2_32_32_reduce_",
            "col_reduce_looped_large_5_32_32_reduce_",
            "col_reduce_2pass_large_1_32_32_reduce_",
            "col_reduce_2pass_large_2_32_32_reduce_",
            "col_reduce_2pass_large_5_32_32_reduce_",
        } else [_][]const u8{
            "row_reduce_small_1_reduce_",
            "row_reduce_small_2_reduce_",
            "row_reduce_small_5_reduce_",
            "row_reduce_looped_1_reduce_",
            "row_reduce_looped_2_reduce_",
            "row_reduce_looped_5_reduce_",
            "col_reduce_small_1_reduce_",
            "col_reduce_small_2_reduce_",
            "col_reduce_small_5_reduce_",
            "col_reduce_longcolumn_1_reduce_",
            "col_reduce_longcolumn_2_reduce_",
            "col_reduce_longcolumn_5_reduce_",
            "col_reduce_looped_1_32_32_reduce_",
            "col_reduce_looped_2_32_32_reduce_",
            "col_reduce_looped_5_32_32_reduce_",
            "col_reduce_2pass_1_32_32_reduce_",
            "col_reduce_2pass_2_32_32_reduce_",
            "col_reduce_2pass_5_32_32_reduce_",
        };
        var list: []const [:0]const u8 = &.{};
        for (prefixes) |pfx| {
            list = list ++ &[_][:0]const u8{comptimeConcatZ(&.{ pfx, op_s, tn })};
        }
        return list;
    }
}

test "stock_reduce: each contract has the index type that reduce.metal gives its kernels (#1666)" {
    const source = metal_units.get(.kg_ops_mlx_all_reduce).source;
    inline for (.{ false, true }) |large| for (comptime comptimeReduceKernelListForType(.sum, "int32", large)) |name| {
        errdefer std.debug.print("{s} is in the list of large={}\n", .{ name, large });
        // These have no index parameter: `size_t` and `int64_t` in the kernel.
        if (std.mem.startsWith(u8, name, "all_reduce_") or std.mem.startsWith(u8, name, "row_reduce_simple_")) {
            try std.testing.expect(large);
            continue;
        }
        // "col_reduce_looped_large_1_32_32_reduce_sumint32" is made from "col_reduce_looped_large_" #dim.
        const base = for ([_][]const u8{ "_1_", "_2_", "_5_" }) |dim| {
            if (std.mem.indexOf(u8, name, dim)) |i| break name[0 .. i + 1];
        } else return error.NoDimension;
        var base_buf: [64]u8 = undefined;
        const at = std.mem.indexOf(u8, source, try std.fmt.bufPrint(&base_buf, "\"{s}\" #dim", .{base})) orelse return error.KernelNotFound;
        const args = std.mem.indexOfPos(u8, source, at, "otype, op, ").? + "otype, op, ".len;
        const index_type = source[args..std.mem.indexOfScalarPos(u8, source, args, ',').?];
        try std.testing.expectEqualStrings(if (large) "int64_t" else "int", index_type);
    };
    // The contracts state these types too: without `.index` they would say `unread`.
    const small: op_contract.IndexRule = .{ .width = .i32, .counts = .elements };
    const large: op_contract.IndexRule = .{ .width = .i64, .counts = .elements };
    try std.testing.expectEqual(small, (comptime stockReduceContract(.sum, .int32, false)).index.get(.stock));
    try std.testing.expectEqual(large, (comptime stockReduceContract(.sum, .int32, true)).index.get(.stock));
    try std.testing.expectEqual(small, (comptime stockComplexReduceContract(.sum, false)).index.get(.stock));
    try std.testing.expectEqual(large, (comptime stockComplexReduceContract(.sum, true)).index.get(.stock));
    // `init_reduce` computes its index with `int64_t`.
    try std.testing.expect(std.mem.indexOf(u8, source, "out[index.x + grid_dim.x * int64_t(index.y)] = Op::init;") != null);
    try std.testing.expectEqual(large, (comptime stockInitContract(.sum, .int32)).index.get(.stock));
    try std.testing.expectEqual(large, (comptime stockComplexInitContract(.sum)).index.get(.stock));
}

fn comptimeReduceKernelList(comptime op: ReduceOp, comptime in_dt: ext.DType, comptime large_only: bool) []const [:0]const u8 {
    return comptimeReduceKernelListForType(op, type_to_name(in_dt), large_only);
}

fn stockComplexInitContract(comptime op: ReduceOp) op_contract.OpContract(
    InitArg,
    SingleRoute,
    OutElems,
    OutElems,
) {
    const kn = comptimeConcatZ(&.{ "init_reduce_", op.opName(), "complex64" });
    return .{
        .args = .init(.{
            .out = .{
                .role = .buffer_wo,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(.uint64),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
        }),
        .index = .initFill(indexRule(true)),
        .kernels = .init(.{ .stock = &.{kn} }),
        .dims = initDims,
    };
}

fn stockComplexReduceContract(comptime op: ReduceOp, comptime large_only: bool) op_contract.OpContract(
    ReduceArg,
    SingleRoute,
    OutElems,
    OutElems,
) {
    const out_dt: ext.DType = if (op == .and_ or op == .or_) .bool_ else .uint64;
    return .{
        .args = .init(.{
            .in = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(.uint64),
                .dtype_as = null,
                .layout = .init(.{ .stock = .strided }),
                .extent = .at_least,
                .in_place_with = null,
            },
            .out = .{
                .role = .buffer_wo,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(out_dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
        }),
        .index = .initFill(indexRule(large_only)),
        .kernels = .init(.{ .stock = comptimeReduceKernelListForType(op, "complex64", large_only) }),
        .dims = reduceDims,
    };
}

fn stockInitContract(comptime op: ReduceOp, comptime out_dt: ext.DType) op_contract.OpContract(
    InitArg,
    SingleRoute,
    OutElems,
    OutElems,
) {
    const kn = comptimeConcatZ(&.{ "init_reduce_", op.opName(), type_to_name(out_dt) });
    return .{
        .args = .init(.{
            .out = .{
                .role = .buffer_wo,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(out_dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
        }),
        .index = .initFill(indexRule(true)),
        .kernels = .init(.{ .stock = &.{kn} }),
        .dims = initDims,
    };
}

fn stockReduceContract(comptime op: ReduceOp, comptime in_dt: ext.DType, comptime large_only: bool) op_contract.OpContract(
    ReduceArg,
    SingleRoute,
    OutElems,
    OutElems,
) {
    const out_dt = remap_reduce_types(in_dt, op).out_type;
    return .{
        .args = .init(.{
            .in = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = allowedInDTypes(op, in_dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .strided }),
                .extent = .at_least,
                .in_place_with = null,
            },
            .out = .{
                .role = .buffer_wo,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(out_dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
        }),
        .index = .initFill(indexRule(large_only)),
        .kernels = .init(.{ .stock = comptimeReduceKernelList(op, in_dt, large_only) }),
        .dims = reduceDims,
    };
}

fn encodeRowArgs(enc: *ext.Encoder, args: *const RowReduceArgs) ext.Error!void {
    var row_sz: u64 = args.row_size;
    var non_row: u64 = args.non_row_reductions;
    var shp: [MAX_DIMS]i32 = args.non_red.shape;
    var str: [MAX_DIMS]i64 = args.non_red.strides;
    var nd: i32 = @intCast(args.non_red.len);
    if (nd == 0) {
        shp[0] = 0;
        str[0] = 0;
    }
    var rshp: [MAX_DIMS]i32 = args.red.shape;
    var rstr: [MAX_DIMS]i64 = args.red.strides;
    var rnd: i32 = @intCast(args.red.len);
    if (rnd == 0) {
        rshp[0] = 0;
        rstr[0] = 0;
    }
    try enc.setValue(u64, &row_sz, 2);
    try enc.setValue(u64, &non_row, 3);
    try enc.setValue([MAX_DIMS]i32, &shp, 4);
    try enc.setValue([MAX_DIMS]i64, &str, 5);
    try enc.setValue(i32, &nd, 6);
    try enc.setValue([MAX_DIMS]i32, &rshp, 7);
    try enc.setValue([MAX_DIMS]i64, &rstr, 8);
    try enc.setValue(i32, &rnd, 9);
}

fn encodeColArgs(enc: *ext.Encoder, args: *const ColReduceArgs) ext.Error!void {
    var red_sz: u64 = args.reduction_size;
    var red_str: i64 = args.reduction_stride;
    var shp: [MAX_DIMS]i32 = args.non_red.shape;
    var str: [MAX_DIMS]i64 = args.non_red.strides;
    var nd: i32 = @intCast(args.non_red.len);
    if (nd == 0) {
        shp[0] = 0;
        str[0] = 0;
    }
    var rshp: [MAX_DIMS]i32 = args.red.shape;
    var rstr: [MAX_DIMS]i64 = args.red.strides;
    var rnd: i32 = @intCast(args.red.len);
    if (rnd == 0) {
        rshp[0] = 0;
        rstr[0] = 0;
    }
    var non_col: u64 = args.non_col_reductions;
    try enc.setValue(u64, &red_sz, 2);
    try enc.setValue(i64, &red_str, 3);
    try enc.setValue([MAX_DIMS]i32, &shp, 4);
    try enc.setValue([MAX_DIMS]i64, &str, 5);
    try enc.setValue(i32, &nd, 6);
    try enc.setValue([MAX_DIMS]i32, &rshp, 7);
    try enc.setValue([MAX_DIMS]i64, &rstr, 8);
    try enc.setValue(i32, &rnd, 9);
    try enc.setValue(u64, &non_col, 10);
}

fn dispatchThreadgroupsInSlices(
    enc: *ext.Encoder,
    ticket: anytype,
    n_groups: u64,
    group_size: u32,
    bn: i64,
    grid_y: u32,
    grid_z: u32,
) ext.Error!void {
    const max_groups: u64 = ((@as(u64, std.math.maxInt(u32)) / group_size) / 16) * 16;
    var block: u64 = 0;
    while (block < n_groups) {
        const n: u64 = @min(max_groups, n_groups - block);
        var col_off: i64 = @as(i64, @intCast(block)) * bn;
        try enc.setValue(i64, &col_off, 11);
        try enc.launchThreadgroups(ticket, .{ @intCast(n), grid_y, grid_z }, .{ group_size, 1, 1 });
        block += n;
    }
}

fn encodeInitWithContract(
    comptime op: ReduceOp,
    comptime out_dt: ext.DType,
    ctx: *root.Context,
    enc: *ext.Encoder,
    out_t: ext.Tensor,
    out_shape: []const i32,
    out_strides: []const i64,
    out_size: u64,
) ext.Error!void {
    const contract = comptime stockInitContract(op, out_dt);
    const facts: op_contract.Facts(InitArg) = .init(.{ .out = out_t.facts() });
    const v = try op_contract.validate(&contract, .stock, &facts, .{ .out_elems = out_size });
    const ticket = v.ticket();

    var name_buf: [96]u8 = undefined;
    const kn = formatKernelName(&name_buf, .init_only, op, out_dt, false, 1);
    const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
        ctx.dev,
        .msl,
        metal_units.get(.kg_ops_mlx_all_reduce).source,
        kn,
        .mlx_stock,
        &.none,
    );
    try enc.bindPipeline(ticket, pso);
    try enc.setTensor(out_t, 0);
    const grid = try get_2d_grid_dims_common(out_shape, out_strides);
    const tg: u32 = @min(grid[0], pso.maxTotalThreadsPerThreadgroup());
    try enc.launchThreads(ticket, .{ grid[0], grid[1], 1 }, .{ tg, 1, 1 });
}

pub fn encodeInitReduce(
    ctx: *root.Context,
    enc: *ext.Encoder,
    op_raw: ReduceOp,
    out_t: ext.Tensor,
    out_shape: []const i32,
    out_strides: []const i64,
    out_size: u64,
) ext.Error!void {
    if (out_size == 0) return;
    const eff_op = op_raw.effectiveOp(out_t.dtype);
    const remapped = remap_reduce_types(out_t.dtype, eff_op);
    switch (eff_op) {
        inline else => |comptime_op| switch (remapped.out_type) {
            inline else => |comptime_dt| {
                if (comptime isValidInitOutDType(comptime_op, comptime_dt)) {
                    return encodeInitWithContract(comptime_op, comptime_dt, ctx, enc, out_t, out_shape, out_strides, out_size);
                }
                return ext.Error.UnsupportedOperation;
            },
        },
    }
}

const BoundPass = struct {
    v: op_contract.Validated(SingleRoute, OutElems),
    max_tg: u32,
};

fn encodePassWithContract(
    comptime op: ReduceOp,
    comptime in_dt: ext.DType,
    large_idx: bool,
    ctx: *root.Context,
    enc: *ext.Encoder,
    in_t: ext.Tensor,
    out_t: ext.Tensor,
    out_elems: u64,
    kn: [:0]const u8,
) ext.Error!BoundPass {
    const facts: op_contract.Facts(ReduceArg) = .init(.{
        .in = in_t.facts(),
        .out = out_t.facts(),
    });
    const v = if (large_idx) blk_l: {
        const contract = comptime stockReduceContract(op, in_dt, true);
        break :blk_l try op_contract.validate(&contract, .stock, &facts, .{ .out_elems = out_elems });
    } else blk_s: {
        const contract = comptime stockReduceContract(op, in_dt, false);
        break :blk_s try op_contract.validate(&contract, .stock, &facts, .{ .out_elems = out_elems });
    };
    const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
        ctx.dev,
        .msl,
        metal_units.get(.kg_ops_mlx_all_reduce).source,
        kn,
        .mlx_stock,
        &.none,
    );
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(in_t, 0);
    try enc.setTensor(out_t, 1);
    return .{ .v = v, .max_tg = pso.maxTotalThreadsPerThreadgroup() };
}

pub fn encodeInitComplex64Reduce(
    ctx: *root.Context,
    enc: *ext.Encoder,
    op_raw: ReduceOp,
    out_t: ext.Tensor,
    out_shape: []const i32,
    out_strides: []const i64,
    out_size: u64,
) ext.Error!void {
    if (out_size == 0) return;
    if (op_raw == .and_ or op_raw == .or_) {
        return encodeInitReduce(ctx, enc, op_raw, out_t, out_shape, out_strides, out_size);
    }
    switch (op_raw) {
        inline .sum, .prod, .min, .max => |comptime_op| {
            const contract = comptime stockComplexInitContract(comptime_op);
            const facts: op_contract.Facts(InitArg) = .init(.{ .out = out_t.facts() });
            const v = try op_contract.validate(&contract, .stock, &facts, .{ .out_elems = out_size });
            const ticket = v.ticket();

            var name_buf: [96]u8 = undefined;
            const kn = formatKernelNameStr(&name_buf, .init_only, comptime_op, "complex64", false, 1);
            const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
                ctx.dev,
                .msl,
                metal_units.get(.kg_ops_mlx_all_reduce).source,
                kn,
                .mlx_stock,
                &.none,
            );
            try enc.bindPipeline(ticket, pso);
            try enc.setTensor(out_t, 0);
            const grid = try get_2d_grid_dims_common(out_shape, out_strides);
            const tg: u32 = @min(grid[0], pso.maxTotalThreadsPerThreadgroup());
            try enc.launchThreads(ticket, .{ grid[0], grid[1], 1 }, .{ tg, 1, 1 });
        },
        .and_, .or_ => unreachable,
    }
}

fn bindAndPrepare(
    ctx: *root.Context,
    enc: *ext.Encoder,
    op: ReduceOp,
    in_dt: ext.DType,
    is_complex64: bool,
    large_idx: bool,
    in_t: ext.Tensor,
    out_t: ext.Tensor,
    out_elems: u64,
    kn: [:0]const u8,
) ext.Error!BoundPass {
    if (is_complex64) {
        switch (op) {
            inline else => |comptime_op| {
                const facts: op_contract.Facts(ReduceArg) = .init(.{
                    .in = in_t.facts(),
                    .out = out_t.facts(),
                });
                const v = if (large_idx) blk_l: {
                    const contract = comptime stockComplexReduceContract(comptime_op, true);
                    break :blk_l try op_contract.validate(&contract, .stock, &facts, .{ .out_elems = out_elems });
                } else blk_s: {
                    const contract = comptime stockComplexReduceContract(comptime_op, false);
                    break :blk_s try op_contract.validate(&contract, .stock, &facts, .{ .out_elems = out_elems });
                };
                const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
                    ctx.dev,
                    .msl,
                    metal_units.get(.kg_ops_mlx_all_reduce).source,
                    kn,
                    .mlx_stock,
                    &.none,
                );
                try enc.bindPipeline(v.ticket(), pso);
                try enc.setTensorReadOnly(in_t, 0);
                try enc.setTensor(out_t, 1);
                return .{ .v = v, .max_tg = pso.maxTotalThreadsPerThreadgroup() };
            },
        }
    }
    switch (op) {
        inline else => |comptime_op| switch (in_dt) {
            inline else => |comptime_dt| {
                if (comptime isValidKernelInDType(comptime_op, comptime_dt)) {
                    return encodePassWithContract(comptime_op, comptime_dt, large_idx, ctx, enc, in_t, out_t, out_elems, kn);
                }
                return ext.Error.UnsupportedOperation;
            },
        },
    }
}

pub fn encodeReduce(
    ctx: *root.Context,
    enc: *ext.Encoder,
    dec: ReduceDecision,
    in_t: ext.Tensor,
    out_t: ext.Tensor,
    scratch_opt: ?ext.Tensor,
    in_size: u64,
    out_shape: []const i32,
    out_strides: []const i64,
    out_size: u64,
) ext.Error!void {
    if (dec.strategy == .init_only) {
        if (dec.is_complex64) {
            return encodeInitComplex64Reduce(ctx, enc, dec.op, out_t, out_shape, out_strides, out_size);
        }
        return encodeInitReduce(ctx, enc, dec.op, out_t, out_shape, out_strides, out_size);
    }

    var name_buf: [96]u8 = undefined;
    switch (dec.strategy) {
        .init_only => unreachable,
        .all_1pass => {
            const kn = formatDecisionKernelName(&name_buf, .all_1pass, dec, dec.in_type, false, 1);
            const prep = try bindAndPrepare(ctx, enc, dec.op, dec.in_type, dec.is_complex64, true, in_t, out_t, out_size, kn);
            var sz: u64 = in_size;
            var rsz: u64 = in_size;
            try enc.setValue(u64, &sz, 2);
            try enc.setValue(u64, &rsz, 3);
            const reads = (in_size + REDUCE_N_READS - 1) / REDUCE_N_READS;
            const tg: u32 = @intCast(((reads + 31) / 32) * 32);
            try enc.launchThreads(prep.v.ticket(), .{ tg, 1, 1 }, .{ tg, 1, 1 });
        },
        .all_2pass => {
            const inter = scratch_opt orelse return ext.Error.InvalidShape;
            const n_rows = dec.outer_blocks;
            const kn1 = formatDecisionKernelName(&name_buf, .all_2pass, dec, dec.in_type, false, 1);
            const prep1 = try bindAndPrepare(ctx, enc, dec.op, dec.in_type, dec.is_complex64, true, in_t, inter, n_rows, kn1);
            var sz: u64 = in_size;
            var row_sz: u64 = (in_size + n_rows - 1) / n_rows;
            const reads = @min((row_sz + REDUCE_N_READS - 1) / REDUCE_N_READS, @as(u64, 1024));
            const tg1: u32 = @intCast(((reads + 31) / 32) * 32);
            try enc.setValue(u64, &sz, 2);
            try enc.setValue(u64, &row_sz, 3);
            try enc.launchThreads(prep1.v.ticket(), .{ tg1, @intCast(n_rows), 1 }, .{ tg1, 1, 1 });

            if (enc.recorder == null) enc.memoryBarrierBuffers();

            const kn2 = formatDecisionKernelName(&name_buf, .all_2pass, dec, dec.out_type, false, 1);
            const prep2 = try bindAndPrepare(ctx, enc, dec.op, dec.out_type, dec.is_complex64 and dec.out_type == .uint64, true, inter, out_t, out_size, kn2);
            var inter_sz: u64 = n_rows;
            try enc.setValue(u64, &inter_sz, 2);
            try enc.setValue(u64, &inter_sz, 3);
            try enc.launchThreads(prep2.v.ticket(), .{ dec.all_2pass_tg2, 1, 1 }, .{ dec.all_2pass_tg2, 1, 1 });
        },
        .row_small => {
            const kn = formatDecisionKernelName(&name_buf, .row_small, dec, dec.in_type, dec.large, dec.kernel_ndim);
            const prep = try bindAndPrepare(ctx, enc, dec.op, dec.in_type, dec.is_complex64, dec.large, in_t, out_t, out_size, kn);
            try encodeRowArgs(enc, &dec.row_args);
            const out_grid = try get_2d_grid_dims_common(out_shape, out_strides);
            if ((dec.row_args.non_row_reductions < 32 and dec.row_args.row_size <= 8) or
                dec.row_args.non_row_reductions <= 8)
            {
                const tg: u32 = @min(out_grid[0], 1024);
                try enc.launchThreads(prep.v.ticket(), .{ out_grid[0], out_grid[1], 1 }, .{ tg, 1, 1 });
            } else {
                try enc.launchThreads(prep.v.ticket(), .{ 32, out_grid[0], out_grid[1] }, .{ 32, 1, 1 });
            }
        },
        .row_simple => {
            const kn = formatDecisionKernelName(&name_buf, .row_simple, dec, dec.in_type, false, 1);
            const prep = try bindAndPrepare(ctx, enc, dec.op, dec.in_type, dec.is_complex64, true, in_t, out_t, out_size, kn);
            var row_sz: u64 = dec.row_args.row_size;
            var out_sz: u64 = out_size;
            try enc.setValue(u64, &row_sz, 2);
            try enc.setValue(u64, &out_sz, 3);
            var out_grid = try get_2d_grid_dims_common(out_shape, out_strides);
            out_grid[0] = @intCast((@as(u64, out_grid[0]) + REDUCE_N_WRITES - 1) / REDUCE_N_WRITES);
            var tg = threadgroup_size_from_row_size(dec.row_args.row_size);
            if (in_t.dtype.byteSize() == 8) tg = @min(tg, 512);
            try enc.launchThreads(prep.v.ticket(), .{ tg, out_grid[0], out_grid[1] }, .{ tg, 1, 1 });
        },
        .row_looped => {
            const kn = formatDecisionKernelName(&name_buf, .row_looped, dec, dec.in_type, dec.large, dec.kernel_ndim);
            const prep = try bindAndPrepare(ctx, enc, dec.op, dec.in_type, dec.is_complex64, dec.large, in_t, out_t, out_size, kn);
            try encodeRowArgs(enc, &dec.row_args);
            const out_grid = try get_2d_grid_dims_common(out_shape, out_strides);
            const tg = threadgroup_size_from_row_size(dec.row_args.row_size);
            try enc.launchThreads(prep.v.ticket(), .{ tg, out_grid[0], out_grid[1] }, .{ tg, 1, 1 });
        },
        .col_small => {
            const kn = formatDecisionKernelName(&name_buf, .col_small, dec, dec.in_type, dec.large, dec.kernel_ndim);
            const prep = try bindAndPrepare(ctx, enc, dec.op, dec.in_type, dec.is_complex64, dec.large, in_t, out_t, out_size, kn);
            try encodeColArgs(enc, &dec.col_args);
            const n_reads: u64 = 4;
            const stride_u: u64 = @intCast(dec.col_args.reduction_stride);
            const blocks = (stride_u + n_reads - 1) / n_reads;
            const total = dec.col_args.reduction_size * dec.col_args.non_col_reductions;
            const tg_x: u32 = @intCast(@min(blocks, 32));
            const tg_y: u32 = @intCast(@min(@as(u64, 8), @min(@as(u64, prep.max_tg) / tg_x, total)));
            const out_grid = try output_grid_for_col_reduce(out_shape, out_strides, dec.col_args.reduction_stride);
            const gx: u32 = @intCast((blocks + tg_x - 1) / tg_x);
            try enc.launchThreadgroups(prep.v.ticket(), .{ gx, out_grid[0], out_grid[1] }, .{ tg_x, tg_y, 1 });
        },
        .col_longcolumn => {
            const inter = scratch_opt orelse return ext.Error.InvalidShape;
            const outer_blocks = dec.outer_blocks;
            const inter_elems = outer_blocks * out_size;
            const kn1 = formatDecisionKernelName(&name_buf, .col_longcolumn, dec, dec.in_type, dec.large, dec.kernel_ndim);
            const prep1 = try bindAndPrepare(ctx, enc, dec.op, dec.in_type, dec.is_complex64, dec.large, in_t, inter, inter_elems, kn1);
            try encodeColArgs(enc, &dec.col_args);
            var out_sz: u64 = out_size;
            try enc.setValue(u64, &out_sz, 11);
            const total = dec.col_args.reduction_size * dec.col_args.non_col_reductions;
            const tg_x: u32 = @intCast(dec.col_args.reduction_stride);
            const tg_y: u32 = @intCast(@min(@as(u64, 32), (total + outer_blocks - 1) / outer_blocks));
            const out_grid = try output_grid_for_col_reduce(out_shape, out_strides, dec.col_args.reduction_stride);
            try enc.launchThreadgroups(prep1.v.ticket(), .{ out_grid[0], out_grid[1], @intCast(outer_blocks) }, .{ tg_x, tg_y, 1 });

            if (enc.recorder == null) enc.memoryBarrierBuffers();

            const large2 = inter_elems > std.math.maxInt(i32);
            const kn2 = formatDecisionKernelName(&name_buf, .col_looped, dec, dec.out_type, large2, 1);
            const prep2 = try bindAndPrepare(ctx, enc, dec.op, dec.out_type, dec.is_complex64 and dec.out_type == .uint64, large2, inter, out_t, out_size, kn2);
            const args2 = ColReduceArgs.initIntermediate(outer_blocks, out_size);
            try encodeColArgs(enc, &args2);
            try dispatchThreadgroupsInSlices(enc, prep2.v.ticket(), (out_size + 31) / 32, 256, 32, 1, 1);
        },
        .col_2pass => {
            const inter = scratch_opt orelse return ext.Error.InvalidShape;
            const outer_blocks: u64 = 32;
            const inter_elems = outer_blocks * out_size;
            const kn1 = formatDecisionKernelName(&name_buf, .col_2pass, dec, dec.in_type, dec.large, dec.kernel_ndim);
            const prep1 = try bindAndPrepare(ctx, enc, dec.op, dec.in_type, dec.is_complex64, dec.large, in_t, inter, inter_elems, kn1);
            try encodeColArgs(enc, &dec.col_args);
            const stride_u: u64 = @intCast(dec.col_args.reduction_stride);
            var outer_out_sz: u64 = out_size / stride_u;
            try enc.setValue(u64, &outer_out_sz, 12);
            const out_grid = try output_grid_for_col_reduce(out_shape, out_strides, dec.col_args.reduction_stride);
            try dispatchThreadgroupsInSlices(
                enc,
                prep1.v.ticket(),
                (stride_u + 31) / 32,
                256,
                32,
                @intCast(@as(u64, out_grid[0]) * outer_blocks),
                out_grid[1],
            );

            if (enc.recorder == null) enc.memoryBarrierBuffers();

            const large2 = inter_elems > std.math.maxInt(i32);
            const kn2 = formatDecisionKernelName(&name_buf, .col_looped, dec, dec.out_type, large2, 1);
            const prep2 = try bindAndPrepare(ctx, enc, dec.op, dec.out_type, dec.is_complex64 and dec.out_type == .uint64, large2, inter, out_t, out_size, kn2);
            const args2 = ColReduceArgs.initIntermediate(outer_blocks, out_size);
            try encodeColArgs(enc, &args2);
            try dispatchThreadgroupsInSlices(enc, prep2.v.ticket(), (out_size + 31) / 32, 256, 32, 1, 1);
        },
        .col_looped => {
            const kn = formatDecisionKernelName(&name_buf, .col_looped, dec, dec.in_type, dec.large, dec.kernel_ndim);
            const prep = try bindAndPrepare(ctx, enc, dec.op, dec.in_type, dec.is_complex64, dec.large, in_t, out_t, out_size, kn);
            try encodeColArgs(enc, &dec.col_args);
            const stride_u: u64 = @intCast(dec.col_args.reduction_stride);
            const out_grid = try output_grid_for_col_reduce(out_shape, out_strides, dec.col_args.reduction_stride);
            try dispatchThreadgroupsInSlices(enc, prep.v.ticket(), (stride_u + 31) / 32, 256, 32, out_grid[0], out_grid[1]);
        },
    }
}
