// SPDX-License-Identifier: Apache-2.0
//! Single route & encoder owner for Stock MLX v0.33.0 `sdpa_blocked` Metal helper kernels
//! (`sdpa_blocked_scale_copy_{bfloat16,float16}` and `sdpa_blocked_causal_mask_{bfloat16,float16}`,
//! compiled in `.kg_ops_mlx_scaled_dot_product_attention`, #1369).
//!
//! 1-to-1 transliteration of `sdpa_full_self_attention_blocked`
//! (`mlx/backend/metal/scaled_dot_product_attention.cpp:134-194`, `sdpa_blocked.h:1-45`).

const std = @import("std");
const metal_units = @import("metal_units");
const op_contract = @import("op_contract");
const ext = @import("quicksilver").ext;
const root = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const stock_binary = @import("stock_binary.zig");

pub const BlockedDType = enum {
    bfloat16,
    float16,
    pub fn fromDType(dt: ext.DType) ?BlockedDType {
        return switch (dt) {
            .bfloat16 => .bfloat16,
            .float16 => .float16,
            else => null,
        };
    }

    pub fn toDType(self: BlockedDType) ext.DType {
        return switch (self) {
            .bfloat16 => .bfloat16,
            .float16 => .float16,
        };
    }

    pub fn scaleCopyKernelName(self: BlockedDType) [:0]const u8 {
        return switch (self) {
            .bfloat16 => "sdpa_blocked_scale_copy_bfloat16",
            .float16 => "sdpa_blocked_scale_copy_float16",
        };
    }

    pub fn causalMaskKernelName(self: BlockedDType) [:0]const u8 {
        return switch (self) {
            .bfloat16 => "sdpa_blocked_causal_mask_bfloat16",
            .float16 => "sdpa_blocked_causal_mask_float16",
        };
    }
};

const ScaleCopyArg = enum { q, q_block };
const CausalMaskArg = enum { scores };
const StockBlockedRoute = enum { stock };

const ScaleCopyExtra = struct {
    B: u32,
    H: u32,
    rows: u32,
    D: u32,
    q_offset: u32,
};

const StockBlockedDims = struct {
    elems: u64,
};

fn scaleCopyDims(
    facts: *const op_contract.Facts(ScaleCopyArg),
    extra: ScaleCopyExtra,
) op_contract.Error!op_contract.Need(ScaleCopyArg, StockBlockedDims) {
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const ob = facts.get(.q_block) orelse return error.InvalidShape;
    if (qf.ndim != 4 or ob.ndim != 4) return error.InvalidShape;
    if (qf.shape[0] != extra.B or qf.shape[1] != extra.H or qf.shape[3] != extra.D) return error.InvalidShape;
    if (qf.shape[2] <= 0 or extra.q_offset + extra.rows > @as(u32, @intCast(qf.shape[2]))) return error.InvalidShape;
    if (qf.strides[3] != 1 or qf.strides[0] < 0 or qf.strides[1] < 0 or qf.strides[2] < 0) return error.InvalidShape;
    if (ob.shape[0] != extra.B or ob.shape[1] != extra.H or ob.shape[2] != extra.rows or ob.shape[3] != extra.D) {
        return error.InvalidShape;
    }
    const q_elems = @as(u64, extra.B) * extra.H * @as(u64, @intCast(qf.shape[2])) * extra.D;
    const ob_elems = @as(u64, extra.B) * extra.H * extra.rows * extra.D;
    return .{
        .dims = .{ .elems = ob_elems },
        .elems = .init(.{ .q = q_elems, .q_block = ob_elems }),
    };
}

fn scaleCopyContract(comptime bdt: BlockedDType) op_contract.OpContract(ScaleCopyArg, StockBlockedRoute, ScaleCopyExtra, StockBlockedDims) {
    const dt = bdt.toDType();
    return .{
        .args = .init(.{
            .q = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.exact(4),
                .dtypes = op_contract.DTypeSet.only(dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .strided }),
                .extent = .exact,
                .in_place_with = null,
            },
            .q_block = .{
                .role = .buffer_wo,
                .required = true,
                .rank = op_contract.Rank.exact(4),
                .dtypes = op_contract.DTypeSet.only(dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
        }),
        .kernels = .init(.{ .stock = &.{bdt.scaleCopyKernelName()} }),
        .dims = scaleCopyDims,
    };
}

/// Dispatches Stock MLX `sdpa_blocked_scale_copy_{bfloat16,float16}`
/// (`scaled_dot_product_attention.cpp:150-163`).
pub fn encodeScaleCopy(
    ctx: *root.Context,
    enc: *ext.Encoder,
    bdt: BlockedDType,
    qt: ext.Tensor,
    q_block_t: ext.Tensor,
    scale: f32,
    q_strides: [4]i64,
    B: u32,
    H: u32,
    rows: u32,
    D: u32,
    q_offset: u32,
) ext.Error!void {
    switch (bdt) {
        inline else => |comptime_bdt| {
            const contract = comptime scaleCopyContract(comptime_bdt);
            const facts: op_contract.Facts(ScaleCopyArg) = .init(.{
                .q = qt.facts(),
                .q_block = q_block_t.facts(),
            });
            const v = try op_contract.validate(&contract, .stock, &facts, .{
                .B = B,
                .H = H,
                .rows = rows,
                .D = D,
                .q_offset = q_offset,
            });
            const ticket = v.ticket();
            const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
                ctx.dev,
                .msl,
                metal_units.get(.kg_ops_mlx_scaled_dot_product_attention).source,
                comptime_bdt.scaleCopyKernelName(),
                .mlx_stock,
                &.none,
            );
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(qt, 0);
            try enc.setTensor(q_block_t, 1);
            var scale_v: f32 = scale;
            var strides_v: [4]i64 = q_strides;
            var h_i32: i32 = @intCast(H);
            var rows_i32: i32 = @intCast(rows);
            var d_i32: i32 = @intCast(D);
            var off_i32: i32 = @intCast(q_offset);
            try enc.setValue(f32, &scale_v, 2);
            try enc.setValue([4]i64, &strides_v, 3);
            try enc.setValue(i32, &h_i32, 4);
            try enc.setValue(i32, &rows_i32, 5);
            try enc.setValue(i32, &d_i32, 6);
            try enc.setValue(i32, &off_i32, 7);
            const bh: u32 = B * H;
            const tg = stock_binary.get_block_dims_common(D, rows, bh, 10);
            try enc.launchThreads(ticket, .{ D, rows, bh }, tg);
        },
    }
}

const CausalMaskExtra = struct {
    rows: u32,
    columns: u32,
};

fn causalMaskDims(
    facts: *const op_contract.Facts(CausalMaskArg),
    extra: CausalMaskExtra,
) op_contract.Error!op_contract.Need(CausalMaskArg, StockBlockedDims) {
    const sf = facts.get(.scores) orelse return error.InvalidShape;
    if (sf.ndim != 4 or sf.shape[0] <= 0 or sf.shape[1] <= 0) return error.InvalidShape;
    if (sf.shape[2] != extra.rows or sf.shape[3] != extra.columns) return error.InvalidShape;
    if (extra.rows > extra.columns) return error.InvalidShape;
    const elems = @as(u64, @intCast(sf.shape[0])) * @as(u64, @intCast(sf.shape[1])) * extra.rows * extra.columns;
    return .{
        .dims = .{ .elems = elems },
        .elems = .init(.{ .scores = elems }),
    };
}

fn causalMaskContract(comptime bdt: BlockedDType) op_contract.OpContract(CausalMaskArg, StockBlockedRoute, CausalMaskExtra, StockBlockedDims) {
    const dt = bdt.toDType();
    return .{
        .args = .init(.{
            .scores = .{
                .role = .buffer_rw,
                .required = true,
                .rank = op_contract.Rank.exact(4),
                .dtypes = op_contract.DTypeSet.only(dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
        }),
        .kernels = .init(.{ .stock = &.{bdt.causalMaskKernelName()} }),
        .dims = causalMaskDims,
    };
}

/// Dispatches Stock MLX `sdpa_blocked_causal_mask_{bfloat16,float16}` in-place on `scores`
/// (`scaled_dot_product_attention.cpp:186-194`).
pub fn encodeCausalMask(
    ctx: *root.Context,
    enc: *ext.Encoder,
    bdt: BlockedDType,
    scores_t: ext.Tensor,
    B: u32,
    H: u32,
    rows: u32,
    columns: u32,
) ext.Error!void {
    switch (bdt) {
        inline else => |comptime_bdt| {
            const contract = comptime causalMaskContract(comptime_bdt);
            const facts: op_contract.Facts(CausalMaskArg) = .init(.{
                .scores = scores_t.facts(),
            });
            const v = try op_contract.validate(&contract, .stock, &facts, .{
                .rows = rows,
                .columns = columns,
            });
            const ticket = v.ticket();
            const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
                ctx.dev,
                .msl,
                metal_units.get(.kg_ops_mlx_scaled_dot_product_attention).source,
                comptime_bdt.causalMaskKernelName(),
                .mlx_stock,
                &.none,
            );
            try enc.bindPipeline(ticket, pso);
            try enc.setTensor(scores_t, 0);
            var rows_i32: i32 = @intCast(rows);
            var cols_i32: i32 = @intCast(columns);
            try enc.setValue(i32, &rows_i32, 1);
            try enc.setValue(i32, &cols_i32, 2);
            const total_rows: u32 = B * H * rows;
            const tg = stock_binary.get_block_dims_common(rows, total_rows, 1, 10);
            try enc.launchThreads(ticket, .{ rows, total_rows, 1 }, tg);
        },
    }
}
