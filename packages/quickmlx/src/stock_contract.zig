// SPDX-License-Identifier: Apache-2.0
//! `op_contract` for the plain shape most stock MLX kernels have: one input (and a weight) read,
//! one output written, element counts decided by the route.

const std = @import("std");
const metal_units = @import("metal_units");
const op_contract = @import("op_contract");
const ext = @import("quicksilver").ext;
const root = @import("quicksilver");
const catalog = @import("quickgroup_catalog");

const Route = enum { stock };

pub const Kernel = struct {
    unit: metal_units.UnitId,
    name: [:0]const u8,
    fc: *const root.FnConstants = &.none,
};

/// The kernel is bound and its dispatch authorized; the caller sets the other arguments and launches.
pub fn Bound(comptime Elems: type) type {
    return struct {
        v: op_contract.Validated(Route, Elems),
        max_total_threads: u32,
    };
}

fn arg(comptime role: op_contract.OperandRole, comptime dt: ext.DType, comptime extent: op_contract.Extent, comptime in_place_with: ?u8) op_contract.ArgContract(Route) {
    return .{
        .role = role,
        .required = true,
        .rank = op_contract.Rank.any,
        .dtypes = op_contract.DTypeSet.only(dt),
        .dtype_as = null,
        .layout = .init(.{ .stock = .strided }),
        .extent = extent,
        .in_place_with = in_place_with,
    };
}

fn bind(comptime Elems: type, ctx: *root.Context, enc: *ext.Encoder, k: Kernel, v: op_contract.Validated(Route, Elems)) ext.Error!Bound(Elems) {
    const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, metal_units.get(k.unit).source, k.name, .mlx_stock, k.fc);
    try enc.bindSpecializedPipeline(v.ticket(), pso, k.fc);
    return .{ .v = v, .max_total_threads = pso.maxTotalThreadsPerThreadgroup() };
}

const InOutArg = enum { in, out };
pub const InOutElems = struct { in: u64, out: u64 };

fn inOutDims(_: *const op_contract.Facts(InOutArg), e: InOutElems) op_contract.Error!op_contract.Need(InOutArg, InOutElems) {
    return .{ .dims = e, .elems = .init(.{ .in = e.in, .out = e.out }) };
}

/// Input at buffer 0, output at buffer 1. The output may be the input itself.
pub fn bindInOut(
    comptime in_dt: ext.DType,
    comptime out_dt: ext.DType,
    comptime names: []const [:0]const u8,
    ctx: *root.Context,
    enc: *ext.Encoder,
    k: Kernel,
    in: ext.Tensor,
    out: ext.Tensor,
    elems: InOutElems,
) ext.Error!Bound(InOutElems) {
    const contract: op_contract.OpContract(InOutArg, Route, InOutElems, InOutElems) = comptime .{
        .args = .init(.{
            .in = arg(.buffer_ro, in_dt, .at_least, null),
            .out = arg(.buffer_rw, out_dt, .at_least, @intFromEnum(InOutArg.in)),
        }),
        .kernels = .init(.{ .stock = names }),
        .dims = inOutDims,
    };
    const facts: op_contract.Facts(InOutArg) = .init(.{ .in = in.facts(), .out = out.facts() });
    const v = try op_contract.validate(&contract, .stock, &facts, elems);
    const b = try bind(InOutElems, ctx, enc, k, v);
    try enc.setTensorReadOnly(in, 0);
    try enc.setTensor(out, 1);
    return b;
}

const InWtOutArg = enum { in, wt, out };
pub const InWtOutElems = struct { in: u64, wt: u64, out: u64 };

fn inWtOutDims(_: *const op_contract.Facts(InWtOutArg), e: InWtOutElems) op_contract.Error!op_contract.Need(InWtOutArg, InWtOutElems) {
    return .{ .dims = e, .elems = .init(.{ .in = e.in, .wt = e.wt, .out = e.out }) };
}

/// Input at buffer 0, weight at 1, output at 2, all of one dtype.
pub fn bindInWtOut(
    comptime dt: ext.DType,
    comptime names: []const [:0]const u8,
    ctx: *root.Context,
    enc: *ext.Encoder,
    k: Kernel,
    in: ext.Tensor,
    wt: ext.Tensor,
    out: ext.Tensor,
    elems: InWtOutElems,
) ext.Error!Bound(InWtOutElems) {
    const contract: op_contract.OpContract(InWtOutArg, Route, InWtOutElems, InWtOutElems) = comptime .{
        .args = .init(.{
            .in = arg(.buffer_ro, dt, .at_least, null),
            .wt = arg(.buffer_ro, dt, .at_least, null),
            .out = arg(.buffer_wo, dt, .at_least, null),
        }),
        .kernels = .init(.{ .stock = names }),
        .dims = inWtOutDims,
    };
    const facts: op_contract.Facts(InWtOutArg) = .init(.{ .in = in.facts(), .wt = wt.facts(), .out = out.facts() });
    const v = try op_contract.validate(&contract, .stock, &facts, elems);
    const b = try bind(InWtOutElems, ctx, enc, k, v);
    try enc.setTensorReadOnly(in, 0);
    try enc.setTensorReadOnly(wt, 1);
    try enc.setTensor(out, 2);
    return b;
}
