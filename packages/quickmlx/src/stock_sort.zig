// SPDX-License-Identifier: Apache-2.0
//! Single route & encoder owner for Stock MLX v0.33.0 sort / argsort / partition / argpartition
//! Metal kernels (`packages/quickgroup-elem/kernels/qs_mlx_sort.metal`, #1369).
//!
//! Structure follows the two-stage Stock MLX routing contract:
//! 1. Stock MLX v0.33.0 decision function ported 1-to-1 with exact file:line references:
//!    - `planSort` (`mlx/backend/metal/sort.cpp:15-60, 290-335`)
//!    - `collapse_contiguous_dims` (`mlx/backend/common/utils.cpp:20-82`, shared via `stock_binary`)
//! 2. Kernel-mapping & encoding helpers (`encodeSingleBlockSort`, `encodeMultiBlockSort`)
//!    compiling/dispatching in `.mlx_stock` (`-fno-fast-math`) with `&.none` and full
//!    `op_contract` authorization (zero `OA-V1` exemptions).

const std = @import("std");
const metal_units = @import("metal_units");
const op_contract = @import("op_contract");
const ext = @import("quicksilver").ext;
const root = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const stock_binary = @import("stock_binary.zig");
const stock_kernel = @import("stock_kernel.zig");

pub const TN: u32 = 4;

pub const SortPlan = struct {
    in_dt: ext.DType,
    out_dt: ext.DType,
    is_complex64: bool = false,
    argsort: bool,
    multi_block: bool,
    contiguous: bool,
    bn: u32,
    tn: u32 = TN,
    n_blocks: u32,
    n_rows: u32,
    size_sorted_axis: i32,
    in_stride_sorted_axis: i32,
    out_stride_sorted_axis: i32,
    in_stride_segment_axis: i32 = 0,
    out_stride_segment_axis: i32 = 0,
    nc_dim: i32 = 0,
    nc_shape: [ext.types.MAX_DIMS]i32 = @splat(0),
    in_nc_strides: [ext.types.MAX_DIMS]i64 = @splat(0),
    out_nc_strides: [ext.types.MAX_DIMS]i64 = @splat(0),
    merge_iters: u32 = 0,
    fn_buf: [64]u8 = @splat(0),
    fn_len: u8 = 0,
    part_buf: [64]u8 = @splat(0),
    part_len: u8 = 0,
    merge_buf: [64]u8 = @splat(0),
    merge_len: u8 = 0,
    pub fn fnNameZ(self: *const SortPlan) [:0]const u8 {
        return self.fn_buf[0..self.fn_len :0];
    }

    pub fn partNameZ(self: *const SortPlan) [:0]const u8 {
        return self.part_buf[0..self.part_len :0];
    }

    pub fn mergeNameZ(self: *const SortPlan) [:0]const u8 {
        return self.merge_buf[0..self.merge_len :0];
    }

    /// True if the final multi-block merge writes into ping-pong buffer 1 (`dev_*_1`),
    /// false if it writes into ping-pong buffer 0 (`dev_*_0`).
    pub fn finalMultiBlockIsBuf1(self: *const SortPlan) bool {
        return (self.merge_iters & 1) == 1;
    }
};

/// Stock MLX v0.33.0 `single_dim` helper (`mlx/backend/metal/sort.cpp:45-54`).
fn singleDimStride(nc_shape: []const i32, nc_str: []const i64) ?i32 {
    if (nc_shape.len == 0) return 0;
    const c = stock_kernel.collapse_contiguous_dims_1(
        nc_shape,
        nc_str,
        std.math.maxInt(i32),
    );
    if (c.len > 1) return null;
    if (c.len == 0) return 0;
    return std.math.cast(i32, c.strides[0]);
}

/// Stock MLX v0.33.0 `gpu_merge_sort` + `single_block_sort` + `multi_block_sort` planning
/// (`mlx/backend/metal/sort.cpp:15-60, 290-335`).
pub fn planSort(
    in_dt: ext.DType,
    shape: []const i32,
    in_strides: []const i64,
    out_strides: []const i64,
    in_contiguous: bool,
    axis: usize,
    argsort: bool,
) ext.Error!SortPlan {
    return planSortImpl(in_dt, false, shape, in_strides, out_strides, in_contiguous, axis, argsort);
}

/// Complex64 variant of `planSort` (8-byte `.uint64` carrier, `"complex64"` kernel).
pub fn planSortComplex64(
    shape: []const i32,
    in_strides: []const i64,
    out_strides: []const i64,
    in_contiguous: bool,
    axis: usize,
    argsort: bool,
) ext.Error!SortPlan {
    return planSortImpl(.uint64, true, shape, in_strides, out_strides, in_contiguous, axis, argsort);
}

fn planSortImpl(
    in_dt: ext.DType,
    is_complex64: bool,
    shape: []const i32,
    in_strides: []const i64,
    out_strides: []const i64,
    in_contiguous: bool,
    axis: usize,
    argsort: bool,
) ext.Error!SortPlan {
    if (shape.len == 0 or shape.len > ext.types.MAX_DIMS or axis >= shape.len) {
        return ext.Error.InvalidShape;
    }
    if (in_strides.len != shape.len or out_strides.len != shape.len) {
        return ext.Error.InvalidShape;
    }
    const size_sorted_i32 = shape[axis];
    if (size_sorted_i32 < 0) return ext.Error.InvalidShape;
    const size_sorted_u64: u64 = @intCast(size_sorted_i32);

    var n_rows_u64: u64 = 1;
    var nc_shape: [ext.types.MAX_DIMS]i32 = @splat(0);
    var in_nc_str: [ext.types.MAX_DIMS]i64 = @splat(0);
    var out_nc_str: [ext.types.MAX_DIMS]i64 = @splat(0);
    var nc_dim: usize = 0;
    for (0..shape.len) |d| {
        if (d == axis) continue;
        if (shape[d] < 0) return ext.Error.InvalidShape;
        n_rows_u64 = std.math.mul(u64, n_rows_u64, @intCast(shape[d])) catch return ext.Error.InvalidShape;
        nc_shape[nc_dim] = shape[d];
        in_nc_str[nc_dim] = in_strides[d];
        out_nc_str[nc_dim] = out_strides[d];
        nc_dim += 1;
    }
    const n_rows = std.math.cast(u32, n_rows_u64) orelse return ext.Error.InvalidShape;
    const in_str_ax = std.math.cast(i32, in_strides[axis]) orelse return ext.Error.InvalidShape;
    const out_str_ax = std.math.cast(i32, out_strides[axis]) orelse return ext.Error.InvalidShape;

    // Stock `sort.cpp:302-322`: block threads and block count selection.
    const potential_bn: u64 = (size_sorted_u64 + TN - 1) / TN;
    var bn: u32 = if (potential_bn > 256)
        512
    else if (potential_bn > 128)
        256
    else if (potential_bn > 64)
        128
    else if (potential_bn > 32)
        64
    else
        32;
    if (bn == 512 and in_dt.byteSize() > 4) {
        bn = 256;
    }

    const n_per_block: u64 = @as(u64, bn) * TN;
    const n_blocks_u64: u64 = if (size_sorted_u64 == 0) 0 else (size_sorted_u64 + n_per_block - 1) / n_per_block;
    const n_blocks = std.math.cast(u32, n_blocks_u64) orelse return ext.Error.InvalidShape;
    const multi_block = n_blocks > 1;
    const out_dt: ext.DType = if (argsort) .uint32 else in_dt;

    var plan: SortPlan = .{
        .in_dt = in_dt,
        .out_dt = out_dt,
        .is_complex64 = is_complex64,
        .argsort = argsort,
        .multi_block = multi_block,
        .contiguous = false,
        .bn = bn,
        .n_blocks = n_blocks,
        .n_rows = n_rows,
        .size_sorted_axis = size_sorted_i32,
        .in_stride_sorted_axis = in_str_ax,
        .out_stride_sorted_axis = out_str_ax,
        .nc_dim = @intCast(nc_dim),
        .nc_shape = nc_shape,
        .in_nc_strides = in_nc_str,
        .out_nc_strides = out_nc_str,
    };

    const in_name = if (is_complex64) "complex64" else stock_binary.type_to_name(in_dt);
    const out_name = if (argsort) "uint32" else in_name;

    if (multi_block) {
        // Count merge loop iterations (`sort.cpp:200`: for merge_tiles = 2; merge_tiles/2 < n_blocks; merge_tiles *= 2).
        var iters: u32 = 0;
        var merge_tiles: u64 = 2;
        while ((merge_tiles / 2) < n_blocks) : (merge_tiles *= 2) {
            iters += 1;
        }
        plan.merge_iters = iters;

        const w_sort = std.fmt.bufPrint(&plan.fn_buf, "sort_mbsort_{s}_uint32_bn{d}_tn{d}", .{ in_name, bn, TN }) catch return ext.Error.InvalidShape;
        plan.fn_buf[w_sort.len] = 0;
        plan.fn_len = @intCast(w_sort.len);

        const w_part = std.fmt.bufPrint(&plan.part_buf, "partition_mbsort_{s}_uint32_bn{d}_tn{d}", .{ in_name, bn, TN }) catch return ext.Error.InvalidShape;
        plan.part_buf[w_part.len] = 0;
        plan.part_len = @intCast(w_part.len);

        const w_merge = std.fmt.bufPrint(&plan.merge_buf, "merge_mbsort_{s}_uint32_bn{d}_tn{d}", .{ in_name, bn, TN }) catch return ext.Error.InvalidShape;
        plan.merge_buf[w_merge.len] = 0;
        plan.merge_len = @intCast(w_merge.len);
    } else {
        // Stock `sort.cpp:55-60`: contiguous single-block fast path vs non-contiguous nc path.
        if (in_contiguous) {
            if (singleDimStride(nc_shape[0..nc_dim], in_nc_str[0..nc_dim])) |in_seg| {
                if (singleDimStride(nc_shape[0..nc_dim], out_nc_str[0..nc_dim])) |out_seg| {
                    plan.contiguous = true;
                    plan.in_stride_segment_axis = in_seg;
                    plan.out_stride_segment_axis = out_seg;
                }
            }
        }
        const c_pfx: []const u8 = if (plan.contiguous) "c" else "nc";
        const a_pfx: []const u8 = if (argsort) "arg" else "";
        const written = std.fmt.bufPrint(&plan.fn_buf, "{s}{s}_block_sort_{s}_{s}_bn{d}_tn{d}", .{
            c_pfx,
            a_pfx,
            in_name,
            out_name,
            bn,
            TN,
        }) catch return ext.Error.InvalidShape;
        plan.fn_buf[written.len] = 0;
        plan.fn_len = @intCast(written.len);
    }

    return plan;
}

// ---------------------------------------------------------------------------
// OpContract authorization for Stock sort kernels (zero OA-V1 exemptions)
// ---------------------------------------------------------------------------

const SingleSortArg = enum { src, dst };
const SortRoute = enum { stock };
const SortDims = struct { n_rows: u32, size_sorted_axis: u32 };

fn sortDimsCheck(
    facts: *const op_contract.Facts(SingleSortArg),
    d: SortDims,
) op_contract.Error!op_contract.Need(SingleSortArg, SortDims) {
    _ = facts;
    if (d.n_rows == 0 or d.size_sorted_axis == 0) return op_contract.Error.InvalidShape;
    return .{
        .dims = d,
        .elems = .init(.{ .src = 1, .dst = 1 }),
    };
}

fn comptimeConcatZ(comptime parts: []const []const u8) [:0]const u8 {
    comptime {
        var total: usize = 0;
        for (parts) |p| total += p.len;
        var buf: [total:0]u8 = undefined;
        var off: usize = 0;
        for (parts) |p| {
            @memcpy(buf[off .. off + p.len], p);
            off += p.len;
        }
        buf[total] = 0;
        const final = buf;
        return &final;
    }
}

fn comptimeSingleSortKernelsNamed(comptime in_dt: ext.DType, comptime in_s: []const u8, comptime argsort: bool) []const [:0]const u8 {
    comptime {
        @setEvalBranchQuota(100_000);
        const out_s = if (argsort) "uint32" else in_s;
        const a_pfx: []const u8 = if (argsort) "arg" else "";
        const bns = if (in_dt.byteSize() > 4)
            &[_][]const u8{ "32", "64", "128", "256" }
        else
            &[_][]const u8{ "32", "64", "128", "256", "512" };
        var list: []const [:0]const u8 = &.{};
        for (bns) |bn_s| {
            list = list ++ &[_][:0]const u8{
                comptimeConcatZ(&.{ "c", a_pfx, "_block_sort_", in_s, "_", out_s, "_bn", bn_s, "_tn4" }),
                comptimeConcatZ(&.{ "nc", a_pfx, "_block_sort_", in_s, "_", out_s, "_bn", bn_s, "_tn4" }),
            };
        }
        return list;
    }
}

fn singleBlockSortContractNamed(comptime in_dt: ext.DType, comptime in_s: []const u8, comptime argsort: bool) op_contract.OpContract(
    SingleSortArg,
    SortRoute,
    SortDims,
    SortDims,
) {
    @setEvalBranchQuota(100_000);
    const out_dt: ext.DType = if (argsort) .uint32 else in_dt;
    return .{
        .args = .init(.{
            .src = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(in_dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .strided }),
                .extent = .at_least,
                .in_place_with = null,
            },
            .dst = .{
                .role = .buffer_wo,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(out_dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .strided }),
                .extent = .at_least,
                .in_place_with = null,
            },
        }),
        .kernels = .init(.{ .stock = comptimeSingleSortKernelsNamed(in_dt, in_s, argsort) }),
        .dims = sortDimsCheck,
    };
}

fn singleBlockSortContract(comptime in_dt: ext.DType, comptime argsort: bool) op_contract.OpContract(
    SingleSortArg,
    SortRoute,
    SortDims,
    SortDims,
) {
    return singleBlockSortContractNamed(in_dt, stock_binary.type_to_name(in_dt), argsort);
}

const MultiSortArg = enum { src, vals0, vals1, idxs0, idxs1, parts };
const MultiSortDims = struct { n_rows: u32, size_sorted_axis: u32, n_blocks: u32 };

fn multiSortDimsCheck(
    facts: *const op_contract.Facts(MultiSortArg),
    d: MultiSortDims,
) op_contract.Error!op_contract.Need(MultiSortArg, MultiSortDims) {
    _ = facts;
    if (d.n_rows == 0 or d.size_sorted_axis == 0 or d.n_blocks < 2) return op_contract.Error.InvalidShape;
    const total: usize = std.math.mul(usize, d.n_rows, d.size_sorted_axis) catch return op_contract.Error.InvalidShape;
    const part_elems: usize = std.math.mul(usize, d.n_rows, @as(usize, d.n_blocks) + 1) catch return op_contract.Error.InvalidShape;
    return .{
        .dims = d,
        .elems = .init(.{
            .src = 1,
            .vals0 = total,
            .vals1 = total,
            .idxs0 = total,
            .idxs1 = total,
            .parts = part_elems,
        }),
    };
}

fn comptimeMultiSortKernelsNamed(comptime in_dt: ext.DType, comptime in_s: []const u8) []const [:0]const u8 {
    comptime {
        const bn_s: []const u8 = if (in_dt.byteSize() > 4) "256" else "512";
        return &[_][:0]const u8{
            comptimeConcatZ(&.{ "sort_mbsort_", in_s, "_uint32_bn", bn_s, "_tn4" }),
            comptimeConcatZ(&.{ "partition_mbsort_", in_s, "_uint32_bn", bn_s, "_tn4" }),
            comptimeConcatZ(&.{ "merge_mbsort_", in_s, "_uint32_bn", bn_s, "_tn4" }),
        };
    }
}

fn multiBlockSortContractNamed(comptime in_dt: ext.DType, comptime in_s: []const u8) op_contract.OpContract(
    MultiSortArg,
    SortRoute,
    MultiSortDims,
    MultiSortDims,
) {
    @setEvalBranchQuota(100_000);
    return .{
        .args = .init(.{
            .src = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(in_dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .strided }),
                .extent = .at_least,
                .in_place_with = null,
            },
            .vals0 = .{
                .role = .buffer_rw,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(in_dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .at_least,
                .in_place_with = null,
            },
            .vals1 = .{
                .role = .buffer_rw,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(in_dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .at_least,
                .in_place_with = null,
            },
            .idxs0 = .{
                .role = .buffer_rw,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(.uint32),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .at_least,
                .in_place_with = null,
            },
            .idxs1 = .{
                .role = .buffer_rw,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(.uint32),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .at_least,
                .in_place_with = null,
            },
            .parts = .{
                .role = .buffer_rw,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(.uint32),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .at_least,
                .in_place_with = null,
            },
        }),
        .kernels = .init(.{ .stock = comptimeMultiSortKernelsNamed(in_dt, in_s) }),
        .dims = multiSortDimsCheck,
    };
}

fn multiBlockSortContract(comptime in_dt: ext.DType) op_contract.OpContract(
    MultiSortArg,
    SortRoute,
    MultiSortDims,
    MultiSortDims,
) {
    return multiBlockSortContractNamed(in_dt, stock_binary.type_to_name(in_dt));
}

/// Encodes Stock MLX `single_block_sort` (`mlx/backend/metal/sort.cpp:15-109`).
pub fn encodeSingleBlockSort(
    ctx: *root.Context,
    enc: *ext.Encoder,
    src_t: ext.Tensor,
    dst_t: ext.Tensor,
    plan: *const SortPlan,
) ext.Error!void {
    if (plan.n_rows == 0 or plan.size_sorted_axis == 0) return;
    const facts: op_contract.Facts(SingleSortArg) = .init(.{
        .src = src_t.facts(),
        .dst = dst_t.facts(),
    });
    const d: SortDims = .{ .n_rows = plan.n_rows, .size_sorted_axis = @intCast(plan.size_sorted_axis) };
    if (plan.is_complex64) {
        if (plan.argsort) {
            const contract = comptime singleBlockSortContractNamed(.uint64, "complex64", true);
            const v = try op_contract.validate(&contract, .stock, &facts, d);
            return dispatchSingleBlockAuthorized(ctx, enc, src_t, dst_t, plan, v.ticket());
        } else {
            const contract = comptime singleBlockSortContractNamed(.uint64, "complex64", false);
            const v = try op_contract.validate(&contract, .stock, &facts, d);
            return dispatchSingleBlockAuthorized(ctx, enc, src_t, dst_t, plan, v.ticket());
        }
    }
    switch (plan.in_dt) {
        inline else => |c_in| {
            if (plan.argsort) {
                const contract = comptime singleBlockSortContract(c_in, true);
                const v = try op_contract.validate(&contract, .stock, &facts, d);
                return dispatchSingleBlockAuthorized(ctx, enc, src_t, dst_t, plan, v.ticket());
            } else {
                const contract = comptime singleBlockSortContract(c_in, false);
                const v = try op_contract.validate(&contract, .stock, &facts, d);
                return dispatchSingleBlockAuthorized(ctx, enc, src_t, dst_t, plan, v.ticket());
            }
        },
    }
}

fn dispatchSingleBlockAuthorized(
    ctx: *root.Context,
    enc: *ext.Encoder,
    src_t: ext.Tensor,
    dst_t: ext.Tensor,
    plan: *const SortPlan,
    ticket: anytype,
) ext.Error!void {
    const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
        ctx.dev,
        .msl,
        metal_units.get(.kg_ops_mlx_sort).source,
        plan.fnNameZ(),
        .mlx_stock,
        &.none,
    );
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(src_t, 0);
    try enc.setTensor(dst_t, 1);

    var sz_ax: i32 = plan.size_sorted_axis;
    var in_st: i32 = plan.in_stride_sorted_axis;
    var out_st: i32 = plan.out_stride_sorted_axis;
    try enc.setValue(i32, &sz_ax, 2);
    try enc.setValue(i32, &in_st, 3);
    try enc.setValue(i32, &out_st, 4);

    if (plan.contiguous) {
        var in_seg: i32 = plan.in_stride_segment_axis;
        var out_seg: i32 = plan.out_stride_segment_axis;
        try enc.setValue(i32, &in_seg, 5);
        try enc.setValue(i32, &out_seg, 6);
    } else {
        var nc_d: i32 = plan.nc_dim;
        try enc.setValue(i32, &nc_d, 5);
        if (plan.nc_dim == 0) {
            var z_shape: i32 = 0;
            var z_stride: i64 = 0;
            try enc.setValue(i32, &z_shape, 6);
            try enc.setValue(i64, &z_stride, 7);
            try enc.setValue(i64, &z_stride, 8);
        } else {
            const nd: usize = @intCast(plan.nc_dim);
            try enc.setBytes(@ptrCast(&plan.nc_shape), nd * @sizeOf(i32), 6);
            try enc.setBytes(@ptrCast(&plan.in_nc_strides), nd * @sizeOf(i64), 7);
            try enc.setBytes(@ptrCast(&plan.out_nc_strides), nd * @sizeOf(i64), 8);
        }
    }

    try enc.launchThreadgroups(ticket, .{ 1, plan.n_rows, 1 }, .{ plan.bn, 1, 1 });
}

/// Encodes Stock MLX `multi_block_sort` (`mlx/backend/metal/sort.cpp:111-265`) with
/// concurrent-encoder buffer barriers between block sort, partition, and merge passes.
pub fn encodeMultiBlockSort(
    ctx: *root.Context,
    enc: *ext.Encoder,
    src_t: ext.Tensor,
    vals0_t: ext.Tensor,
    vals1_t: ext.Tensor,
    idxs0_t: ext.Tensor,
    idxs1_t: ext.Tensor,
    parts_t: ext.Tensor,
    plan: *const SortPlan,
) ext.Error!void {
    if (plan.n_rows == 0 or plan.size_sorted_axis == 0) return;
    const facts: op_contract.Facts(MultiSortArg) = .init(.{
        .src = src_t.facts(),
        .vals0 = vals0_t.facts(),
        .vals1 = vals1_t.facts(),
        .idxs0 = idxs0_t.facts(),
        .idxs1 = idxs1_t.facts(),
        .parts = parts_t.facts(),
    });
    const d: MultiSortDims = .{
        .n_rows = plan.n_rows,
        .size_sorted_axis = @intCast(plan.size_sorted_axis),
        .n_blocks = plan.n_blocks,
    };
    if (plan.is_complex64) {
        const contract = comptime multiBlockSortContractNamed(.uint64, "complex64");
        const v = try op_contract.validate(&contract, .stock, &facts, d);
        return dispatchMultiBlockAuthorized(
            ctx,
            enc,
            src_t,
            vals0_t,
            vals1_t,
            idxs0_t,
            idxs1_t,
            parts_t,
            plan,
            v.ticket(),
        );
    }
    switch (plan.in_dt) {
        inline else => |c_in| {
            const contract = comptime multiBlockSortContract(c_in);
            const v = try op_contract.validate(&contract, .stock, &facts, d);
            return dispatchMultiBlockAuthorized(
                ctx,
                enc,
                src_t,
                vals0_t,
                vals1_t,
                idxs0_t,
                idxs1_t,
                parts_t,
                plan,
                v.ticket(),
            );
        },
    }
}

fn dispatchMultiBlockAuthorized(
    ctx: *root.Context,
    enc: *ext.Encoder,
    src_t: ext.Tensor,
    vals0_t: ext.Tensor,
    vals1_t: ext.Tensor,
    idxs0_t: ext.Tensor,
    idxs1_t: ext.Tensor,
    parts_t: ext.Tensor,
    plan: *const SortPlan,
    ticket: anytype,
) ext.Error!void {
    const unit_src = metal_units.get(.kg_ops_mlx_sort).source;
    const pso_sort = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, unit_src, plan.fnNameZ(), .mlx_stock, &.none);
    const pso_part = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, unit_src, plan.partNameZ(), .mlx_stock, &.none);
    const pso_merge = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, unit_src, plan.mergeNameZ(), .mlx_stock, &.none);

    var sz_ax: i32 = plan.size_sorted_axis;
    var in_st: i32 = plan.in_stride_sorted_axis;
    var nc_d: i32 = plan.nc_dim;
    var n_blocks_i32: i32 = @intCast(plan.n_blocks);

    // 1. Blockwise sort (`sort_mbsort_*`)
    try enc.bindPipeline(ticket, pso_sort);
    try enc.setTensorReadOnly(src_t, 0);
    try enc.setTensor(vals0_t, 1);
    try enc.setTensor(idxs0_t, 2);
    try enc.setValue(i32, &sz_ax, 3);
    try enc.setValue(i32, &in_st, 4);
    try enc.setValue(i32, &nc_d, 5);
    if (plan.nc_dim == 0) {
        var z_shape: i32 = 0;
        var one_stride: i64 = 1;
        try enc.setValue(i32, &z_shape, 6);
        try enc.setValue(i64, &one_stride, 7);
    } else {
        const nd: usize = @intCast(plan.nc_dim);
        try enc.setBytes(@ptrCast(&plan.nc_shape), nd * @sizeOf(i32), 6);
        try enc.setBytes(@ptrCast(&plan.in_nc_strides), nd * @sizeOf(i64), 7);
    }
    try enc.launchThreadgroups(ticket, .{ plan.n_blocks, plan.n_rows, 1 }, .{ plan.bn, 1, 1 });
    enc.memoryBarrierBuffers();

    // 2. Iterative merge passes (`partition_mbsort_*` + `merge_mbsort_*`)
    const n_thr_part: u32 = @min(@min(plan.n_blocks + 1, 1024), pso_part.max_tg_threads);
    var ping: bool = false;
    var merge_tiles: u64 = 2;
    while ((merge_tiles / 2) < plan.n_blocks) : (merge_tiles *= 2) {
        const vals_in = if (ping) vals1_t else vals0_t;
        const idxs_in = if (ping) idxs1_t else idxs0_t;
        const vals_out = if (ping) vals0_t else vals1_t;
        const idxs_out = if (ping) idxs0_t else idxs1_t;
        ping = !ping;

        var mt_i32: i32 = std.math.cast(i32, merge_tiles) orelse return ext.Error.InvalidShape;

        // Partition
        try enc.bindPipeline(ticket, pso_part);
        try enc.setTensor(parts_t, 0);
        try enc.setTensorReadOnly(vals_in, 1);
        try enc.setTensorReadOnly(idxs_in, 2);
        try enc.setValue(i32, &sz_ax, 3);
        try enc.setValue(i32, &mt_i32, 4);
        try enc.setValue(i32, &n_blocks_i32, 5);
        try enc.launchThreadgroups(ticket, .{ 1, plan.n_rows, 1 }, .{ n_thr_part, 1, 1 });
        enc.memoryBarrierBuffers();

        // Merge
        try enc.bindPipeline(ticket, pso_merge);
        try enc.setTensorReadOnly(parts_t, 0);
        try enc.setTensorReadOnly(vals_in, 1);
        try enc.setTensorReadOnly(idxs_in, 2);
        try enc.setTensor(vals_out, 3);
        try enc.setTensor(idxs_out, 4);
        try enc.setValue(i32, &sz_ax, 5);
        try enc.setValue(i32, &mt_i32, 6);
        try enc.setValue(i32, &n_blocks_i32, 7);
        try enc.launchThreadgroups(ticket, .{ plan.n_blocks, plan.n_rows, 1 }, .{ plan.bn, 1, 1 });
        if (merge_tiles < plan.n_blocks) {
            enc.memoryBarrierBuffers();
        }
    }
}
