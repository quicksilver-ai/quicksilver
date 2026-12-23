// SPDX-License-Identifier: Apache-2.0
//! Single route & encoder owner for Stock MLX v0.33.0 copy, cast, fill, slice-update, and
//! concatenate Metal kernels (`packages/groups/elem/kernels/qs_mlx_copy_*.metal`, #1369).
//!
//! Structure follows the two-stage Stock MLX routing contract:
//! 1. Stock MLX v0.33.0 decision functions ported 1-to-1 with original names, inputs, order, and
//!    exact file:line references:
//!    - `CopyType` (`mlx/backend/gpu/copy.h`)
//!    - `get_work_per_thread` (`mlx/backend/metal/utils.h:102-109`)
//!    - `collapse_contiguous_dims` (`mlx/backend/common/utils.cpp:20-82`, shared via `stock_binary`)
//!    - `planCopy` (`mlx/backend/metal/copy.cpp:36-109`)
//!    - `get_block_dims_common` (`mlx/backend/common/utils.cpp:126-153`, shared via `stock_binary`)
//! 2. Kernel-mapping & encoding helpers (`mapStockCopyUnit`, `encodeCopyInplace`,
//!    `encodeFillScalar`) compiling/dispatching in `.mlx_stock` (`-fno-fast-math`) with `&.none`.

const std = @import("std");
const metal_units = @import("metal_units");
const op_contract = @import("op_contract");
const ext = @import("../ext/root.zig");
const root = @import("../root.zig");
const stock_binary = @import("stock_binary.zig");

/// Stock MLX v0.33.0 `CopyType` (`mlx/backend/gpu/copy.h`).
pub const CopyType = enum {
    Scalar,
    Vector,
    General,
    GeneralGeneral,
};

pub const CopyPlan = struct {
    in_dt: ext.DType,
    out_dt: ext.DType,
    ctype: CopyType,
    unit: metal_units.UnitId,
    large: bool,
    dynamic: bool,
    wpt: u32,
    total: u64,
    collapsed: stock_binary.CollapsedBinary = .{},
    fn_buf: [64]u8 = @splat(0),
    fn_len: u8 = 0,

    pub fn fnNameZ(self: *const CopyPlan) [:0]const u8 {
        return self.fn_buf[0..self.fn_len :0];
    }
};

/// Maps `(in_dt, out_dt)` to the vendored Stock MLX 0.33.0 copy Metal unit.
pub fn mapStockCopyUnit(in_dt: ext.DType, out_dt: ext.DType) metal_units.UnitId {
    if (in_dt == out_dt) return .kg_elem_mlx_copy_same;
    return switch (out_dt) {
        .bfloat16 => .kg_elem_mlx_copy_cast_to_bf16,
        .float16, .float32 => .kg_elem_mlx_copy_cast_to_float,
        .bool_, .uint8, .int8 => .kg_elem_mlx_copy_cast_to_i8,
        .uint16, .int16 => .kg_elem_mlx_copy_cast_to_i16,
        .uint32, .int32 => .kg_elem_mlx_copy_cast_to_i32,
        .uint64, .int64 => .kg_elem_mlx_copy_cast_to_i64,
    };
}

/// Stock MLX v0.33.0 `get_work_per_thread(dtype, size)` (`mlx/backend/metal/utils.h:102-109`).
pub fn get_work_per_thread(out_dt: ext.DType, size: u64) u32 {
    const wpt_threshold: u64 = 1 << 16;
    if (size < wpt_threshold) return 1;
    const bs: u32 = @intCast(out_dt.byteSize());
    return @max(@as(u32, 1), 8 / bs);
}

/// Stock MLX v0.33.0 `copy_gpu_inplace` kernel selection (`mlx/backend/metal/copy.cpp:36-109`).
pub fn planCopy(
    in_dt: ext.DType,
    out_dt: ext.DType,
    data_shape: []const i32,
    strides_in: []const i64,
    strides_out: []const i64,
    in_data_size: u64,
    out_data_size: u64,
    ctype: CopyType,
    dynamic: bool,
) ext.Error!CopyPlan {
    if (ctype == .GeneralGeneral and in_dt != out_dt) return ext.Error.InvalidDType;
    if (dynamic and ctype != .GeneralGeneral) return ext.Error.UnsupportedOperation;
    if (data_shape.len > ext.types.MAX_DIMS) return ext.Error.InvalidShape;

    var plan: CopyPlan = .{
        .in_dt = in_dt,
        .out_dt = out_dt,
        .ctype = ctype,
        .unit = mapStockCopyUnit(in_dt, out_dt),
        .large = false,
        .dynamic = dynamic,
        .wpt = 1,
        .total = out_data_size,
    };

    var pfx_buf: [24]u8 = undefined;
    var pfx_len: usize = 0;

    if (ctype == .General or ctype == .GeneralGeneral) {
        if (data_shape.len == 0) {
            plan.collapsed = .{
                .ndim = 1,
                .shape = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
                .a_strides = @splat(0),
                .b_strides = @splat(0),
            };
            plan.total = 1;
        } else {
            plan.collapsed = stock_binary.collapse_contiguous_dims(
                data_shape,
                strides_in,
                strides_out,
                strides_out,
                std.math.maxInt(i32),
            );
            var tot: u64 = 1;
            for (0..plan.collapsed.ndim) |i| {
                const d: i32 = plan.collapsed.shape[i];
                if (d < 0) return ext.Error.InvalidShape;
                tot = std.math.mul(u64, tot, @intCast(d)) catch return ext.Error.InvalidShape;
            }
            plan.total = tot;
        }

        // Match copy.cpp:62-63 plus checked i128 span so negative/large strides never overflow int32.
        var max_in: i128 = 0;
        var max_out: i128 = 0;
        for (0..plan.collapsed.ndim) |i| {
            const span: i128 = @as(i128, @max(plan.collapsed.shape[i] - 1, 0));
            max_in += span * @as(i128, @intCast(@abs(plan.collapsed.a_strides[i])));
            max_out += span * @as(i128, @intCast(@abs(plan.collapsed.b_strides[i])));
        }
        plan.large = (in_data_size > std.math.maxInt(i32)) or
            (out_data_size > std.math.maxInt(i32)) or
            (max_in > std.math.maxInt(i32)) or
            (max_out > std.math.maxInt(i32));

        const base = if (ctype == .General) "g" else "gg";
        @memcpy(pfx_buf[pfx_len .. pfx_len + base.len], base);
        pfx_len += base.len;

        if (plan.collapsed.ndim <= 3) {
            pfx_buf[pfx_len] = @as(u8, '0') + @as(u8, @intCast(plan.collapsed.ndim));
            pfx_len += 1;
            plan.wpt = 1;
        } else {
            plan.wpt = if (plan.large) 4 else 2;
            const np = if (plan.large) "n4" else "n2";
            @memcpy(pfx_buf[pfx_len .. pfx_len + np.len], np);
            pfx_len += np.len;
        }
        if (plan.large) {
            const lg = "large";
            @memcpy(pfx_buf[pfx_len .. pfx_len + lg.len], lg);
            pfx_len += lg.len;
        }
        if (dynamic) {
            const dyn = "_dynamic";
            @memcpy(pfx_buf[pfx_len .. pfx_len + dyn.len], dyn);
            pfx_len += dyn.len;
        }
    } else {
        plan.large = out_data_size > std.math.maxInt(u32);
        plan.wpt = if (plan.large)
            @max(@as(u32, 1), 8 / @as(u32, @intCast(out_dt.byteSize())))
        else
            get_work_per_thread(out_dt, out_data_size);
        const s_pfx: []const u8 = switch (ctype) {
            .Scalar => if (plan.large) "s2" else if (plan.wpt > 1) "sn" else "s",
            .Vector => if (plan.large) "v2" else if (plan.wpt > 1) "vn" else "v",
            else => unreachable,
        };
        @memcpy(pfx_buf[pfx_len .. pfx_len + s_pfx.len], s_pfx);
        pfx_len += s_pfx.len;
    }

    const in_name = stock_binary.type_to_name(in_dt);
    const out_name = stock_binary.type_to_name(out_dt);
    const written = std.fmt.bufPrint(&plan.fn_buf, "{s}_copy{s}{s}", .{
        pfx_buf[0..pfx_len],
        in_name,
        out_name,
    }) catch return ext.Error.InvalidShape;
    plan.fn_buf[written.len] = 0;
    plan.fn_len = @intCast(written.len);
    return plan;
}

/// Computes an exact 2D grid `(gx, gy)` for `copy_s2`/`copy_v2` (Stock `get_2d_grid_dims_common`).
fn computeCopyV2Grid(total_elems: u64, wpt: u32) ?[2]u32 {
    const nthreads: u64 = (total_elems + wpt - 1) / wpt;
    if (nthreads == 0) return .{ 0, 0 };
    if (nthreads <= std.math.maxInt(u32)) return .{ @intCast(nthreads), 1 };
    if (wpt == 1) {
        // Exact factorization required when N == 1 (copy_v2/copy_s2 skips tail guard).
        var d: u64 = std.math.sqrt(nthreads);
        while (d >= 2) : (d -= 1) {
            if ((nthreads % d) == 0) {
                const q = nthreads / d;
                if (q <= std.math.maxInt(u32) and d <= std.math.maxInt(u32)) {
                    return .{ @intCast(q), @intCast(d) };
                }
                return null;
            }
        }
        return null;
    }
    const gx: u64 = 65536;
    const gy: u64 = (nthreads + gx - 1) / gx;
    if (gy > std.math.maxInt(u32)) return null;
    return .{ @intCast(gx), @intCast(gy) };
}

// ---------------------------------------------------------------------------
// OpContract authorization for Stock copy kernels (zero OA-V1 exemptions)
// ---------------------------------------------------------------------------

const StockCopyArg = enum { src, dst };
const StockCopyRoute = enum { stock };
const StockCopyDims = struct { total: u64 };

fn stockCopyDims(
    facts: *const op_contract.Facts(StockCopyArg),
    d: StockCopyDims,
) op_contract.Error!op_contract.Need(StockCopyArg, StockCopyDims) {
    _ = facts;
    if (d.total == 0) return op_contract.Error.InvalidShape;
    return .{
        .dims = d,
        .elems = .init(.{ .src = 1, .dst = 1 }),
    };
}

fn comptimeCopyKernelList(comptime in_dt: ext.DType, comptime out_dt: ext.DType) []const [:0]const u8 {
    comptime {
        @setEvalBranchQuota(100_000);
        const base_prefixes = [_][]const u8{
            "s_copy", "v_copy", "s2_copy", "v2_copy",
            "g1_copy", "g2_copy", "g3_copy", "gn2_copy",
            "g1large_copy", "g2large_copy", "g3large_copy", "gn4large_copy",
        };
        const wpt_prefixes = [_][]const u8{ "sn_copy", "vn_copy" };
        const gg_prefixes = [_][]const u8{
            "gg1_copy", "gg2_copy", "gg3_copy", "ggn2_copy",
            "gg1large_copy", "gg2large_copy", "gg3large_copy", "ggn4large_copy",
            "gg1_dynamic_copy", "gg2_dynamic_copy", "gg3_dynamic_copy", "ggn2_dynamic_copy",
            "gg1large_dynamic_copy", "gg2large_dynamic_copy", "gg3large_dynamic_copy", "ggn4large_dynamic_copy",
        };
        const in_s = stock_binary.type_to_name(in_dt);
        const out_s = stock_binary.type_to_name(out_dt);
        var list: []const [:0]const u8 = &.{};
        for (base_prefixes) |pfx| {
            list = list ++ &[_][:0]const u8{comptimeConcat3Z(pfx, in_s, out_s)};
        }
        if (out_dt.byteSize() < 8) {
            for (wpt_prefixes) |pfx| {
                list = list ++ &[_][:0]const u8{comptimeConcat3Z(pfx, in_s, out_s)};
            }
        }
        if (in_dt == out_dt) {
            for (gg_prefixes) |pfx| {
                list = list ++ &[_][:0]const u8{comptimeConcat3Z(pfx, in_s, out_s)};
            }
        }
        return list;
    }
}

fn comptimeConcat3Z(comptime a: []const u8, comptime b: []const u8, comptime c: []const u8) [:0]const u8 {
    comptime {
        var buf: [a.len + b.len + c.len :0]u8 = undefined;
        @memcpy(buf[0..a.len], a);
        @memcpy(buf[a.len .. a.len + b.len], b);
        @memcpy(buf[a.len + b.len .. a.len + b.len + c.len], c);
        buf[a.len + b.len + c.len] = 0;
        const final = buf;
        return &final;
    }
}

fn stockCopyContract(comptime in_dt: ext.DType, comptime out_dt: ext.DType) op_contract.OpContract(
    StockCopyArg,
    StockCopyRoute,
    StockCopyDims,
    StockCopyDims,
) {
    return .{
        .args = .init(.{
            .src = .{
                .role = .buffer_ro,
                .required = false,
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
        .kernels = .init(.{ .stock = comptimeCopyKernelList(in_dt, out_dt) }),
        .dims = stockCopyDims,
    };
}

const CopySource = union(enum) {
    tensor: ext.Tensor,
    scalar_u64: u64,
};

fn dispatchCopyBody(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: *const CopyPlan,
    src: CopySource,
    dst_t: ext.Tensor,
    dynamic_i_off: ?ext.Tensor,
    dynamic_o_off: ?ext.Tensor,
) ext.Error!void {
    if (plan.total == 0) return;
    const src_opt: ?ext.Tensor = switch (src) {
        .tensor => |st| st,
        .scalar_u64 => null,
    };
    const facts: op_contract.Facts(StockCopyArg) = .init(.{
        .src = if (src_opt) |st| st.facts() else null,
        .dst = dst_t.facts(),
    });
    switch (plan.in_dt) {
        inline else => |c_in| switch (plan.out_dt) {
            inline else => |c_out| {
                const contract = comptime stockCopyContract(c_in, c_out);
                const v = try op_contract.validate(&contract, .stock, &facts, .{ .total = plan.total });
                return dispatchCopyAuthorized(ctx, enc, plan, src, dst_t, dynamic_i_off, dynamic_o_off, v.ticket());
            },
        },
    }
}

fn dispatchCopyAuthorized(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: *const CopyPlan,
    src: CopySource,
    dst_t: ext.Tensor,
    dynamic_i_off: ?ext.Tensor,
    dynamic_o_off: ?ext.Tensor,
    ticket: anytype,
) ext.Error!void {
    const pso = try ctx.pipelines.getOrCompileStaticFc(
        ctx.dev,
        .msl,
        metal_units.get(plan.unit).source,
        plan.fnNameZ(),
        .mlx_stock,
        &.none,
    );
    try enc.bindPipeline(ticket, pso);
    switch (src) {
        .tensor => |st| try enc.setTensorReadOnly(st, 0),
        .scalar_u64 => |val| {
            var v = val;
            try enc.setValue(u64, &v, 0);
        },
    }
    try enc.setTensor(dst_t, 1);

    if (plan.ctype == .General or plan.ctype == .GeneralGeneral) {
        const nd = plan.collapsed.ndim;
        if (nd > 3) {
            try enc.setBytes(@ptrCast(&plan.collapsed.shape), nd * @sizeOf(i32), 2);
        }
        try enc.setBytes(@ptrCast(&plan.collapsed.a_strides), nd * @sizeOf(i64), 3);
        if (plan.ctype == .GeneralGeneral) {
            try enc.setBytes(@ptrCast(&plan.collapsed.b_strides), nd * @sizeOf(i64), 4);
        }
        if (nd > 3) {
            var nd_i: i32 = @intCast(nd);
            try enc.setValue(i32, &nd_i, 5);
        }
        if (plan.dynamic) {
            if (dynamic_i_off) |io| {
                try enc.setTensorReadOnly(io, 6);
            } else {
                var zero_off: i64 = 0;
                try enc.setValue(i64, &zero_off, 6);
            }
            if (dynamic_o_off) |oo| {
                try enc.setTensorReadOnly(oo, 7);
            } else {
                var zero_off: i64 = 0;
                try enc.setValue(i64, &zero_off, 7);
            }
        }

        const raw_dim0: u64 = if (nd > 0) @intCast(plan.collapsed.shape[nd - 1]) else 1;
        const dim1_u64: u64 = if (nd > 1) @intCast(plan.collapsed.shape[nd - 2]) else 1;
        const rest_u64: u64 = plan.total / (raw_dim0 * dim1_u64);
        const dim0_u64: u64 = if (nd > 3) (raw_dim0 + plan.wpt - 1) / plan.wpt else raw_dim0;
        const dim0 = std.math.cast(u32, dim0_u64) orelse return ext.Error.InvalidShape;
        const dim1 = std.math.cast(u32, dim1_u64) orelse return ext.Error.InvalidShape;
        const rest = std.math.cast(u32, rest_u64) orelse return ext.Error.InvalidShape;

        const max_pow2: u5 = if (pso.max_tg_threads >= 1024) 10 else @intCast(std.math.log2_int(u32, pso.max_tg_threads));
        const tg = stock_binary.get_block_dims_common(dim0, dim1, rest, max_pow2);
        try enc.launchThreads(ticket, .{ dim0, dim1, rest }, .{ tg[0], tg[1], tg[2] });
        return;
    }

    if (plan.large) {
        const grid = computeCopyV2Grid(plan.total, plan.wpt) orelse return ext.Error.InvalidShape;
        var sz64: i64 = std.math.cast(i64, plan.total) orelse return ext.Error.InvalidShape;
        try enc.setValue(i64, &sz64, 2);
        const tg_x: u32 = @min(grid[0], pso.max_tg_threads);
        try enc.launchThreads(ticket, .{ grid[0], grid[1], 1 }, .{ tg_x, 1, 1 });
    } else {
        var sz32: u32 = @intCast(plan.total);
        try enc.setValue(u32, &sz32, 2);
        const nthreads: u32 = @intCast((plan.total + plan.wpt - 1) / plan.wpt);
        const tg: u32 = @min(nthreads, pso.max_tg_threads);
        try enc.launchThreads(ticket, .{ nthreads, 1, 1 }, .{ tg, 1, 1 });
    }
}

/// Encodes a Stock MLX `copy_gpu_inplace` dispatch from `src_t` into `dst_t`.
pub fn encodeCopyInplace(
    ctx: *root.Context,
    enc: *ext.Encoder,
    src_t: ext.Tensor,
    dst_t: ext.Tensor,
    plan: *const CopyPlan,
) ext.Error!void {
    return dispatchCopyBody(ctx, enc, plan, .{ .tensor = src_t }, dst_t, null, null);
}

/// Encodes a Stock MLX `fill_gpu` dispatch using inline 8-byte aligned scalar bytes at `buffer(0)`.
pub fn encodeFillScalar(
    ctx: *root.Context,
    enc: *ext.Encoder,
    scalar_bits_le: u64,
    dst_t: ext.Tensor,
    plan: *const CopyPlan,
) ext.Error!void {
    return dispatchCopyBody(ctx, enc, plan, .{ .scalar_u64 = scalar_bits_le }, dst_t, null, null);
}
