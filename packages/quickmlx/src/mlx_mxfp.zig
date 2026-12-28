// SPDX-License-Identifier: Apache-2.0
//! Microscaling FP (MXFP8 / MXFP4 / NVFP4) metadata helpers and Stock MLX
//! `quant` / `dequant` dispatchers (`kg_ops_fp_quantize_mlx`, `kg_ops_fp_dequantize_mlx`).

const std = @import("std");
const types = @import("quicksilver").types;
const device = @import("quicksilver").device;
const precompiled_catalog = @import("quickgroup_catalog").precompiled_catalog;
const encoder = @import("quicksilver").encoder;
const op_contract = @import("op_contract");

const Error = types.Error;
const DType = types.DType;
const Tensor = types.Tensor;
const Device = device.Device;
const MathOrder = types.MathOrder;
const MathCaller = types.MathCaller;
const Pipeline = device.Pipeline;
const PipelineCache = device.PipelineCache;
const Encoder = encoder.Encoder;
const KernelBundle = device.KernelBundle;
const metal_units = @import("metal_units");

pub const Mode = enum {
    mxfp8,
    mxfp4,
    nvfp4,
    pub fn parse(name: []const u8) ?Mode {
        if (std.mem.eql(u8, name, "mxfp8")) return .mxfp8;
        if (std.mem.eql(u8, name, "mxfp4")) return .mxfp4;
        if (std.mem.eql(u8, name, "nvfp4")) return .nvfp4;
        return null;
    }

    pub fn groupSize(self: Mode) u32 {
        return switch (self) {
            .mxfp8, .mxfp4 => 32,
            .nvfp4 => 16,
        };
    }

    pub fn bits(self: Mode) u32 {
        return switch (self) {
            .mxfp8 => 8,
            .mxfp4, .nvfp4 => 4,
        };
    }
};

/// Compute unpacked inner dimension `K` from packed `uint32` weight dtype and last dimension,
/// verifying divisibility by the format's group size (matching Stock MLX 0.33.0 `validate_quantized_input`).
pub fn computeWeightK(mode: Mode, w_dtype: DType, last_dim: i32) Error!u32 {
    if (last_dim <= 0) return Error.InvalidShape;
    if (w_dtype != .uint32) return Error.InvalidDType;
    const last_u: u32 = @intCast(last_dim);
    const mult: u32 = switch (mode) {
        .mxfp8 => 4,
        .mxfp4, .nvfp4 => 8,
    };
    const k = std.math.mul(u32, last_u, mult) catch return Error.InvalidShape;
    if (k == 0 or k > std.math.maxInt(i32) or (k % mode.groupSize()) != 0) return Error.InvalidShape;
    return k;
}

fn fpDequantBundle(fn_name_z: [:0]const u8) KernelBundle {
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = metal_units.get(.kg_ops_fp_dequantize_mlx).source,
        .math_mode = .mlx_stock,
    };
}

fn getFpDequantPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    return precompiled_catalog.compileUnitBundle(cache, dev, fpDequantBundle(fn_name_z));
}

fn fpQuantBundle(fn_name_z: [:0]const u8) KernelBundle {
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = metal_units.get(.kg_ops_fp_quantize_mlx).source,
        .math_mode = .mlx_stock,
    };
}

fn getFpQuantPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    return precompiled_catalog.compileUnitBundle(cache, dev, fpQuantBundle(fn_name_z));
}

/// Stage 1 decision function matching Stock MLX 0.33.0 `get_quantize_kernel_dims`
/// (`mlx/backend/metal/quantized.cpp:203-233`, `dequantize = false`):
/// `per_thread = max(group_size / 32, 1)`, `nthreads = (rows * K) / per_thread`,
/// `use_2d = nthreads > UINT_MAX`, `gx_2d = K / per_thread`.
pub const StockQuantizeDims = struct {
    per_thread: u32,
    nthreads: u64,
    use_2d: bool,
    gx_2d: u32,
};

pub fn stockQuantizeDims(rows: u32, K: u32, group_size: u32) StockQuantizeDims {
    const per_thread: u32 = @max(group_size / 32, 1);
    const nthreads: u64 = (@as(u64, rows) * @as(u64, K)) / per_thread;
    return .{
        .per_thread = per_thread,
        .nthreads = nthreads,
        .use_2d = nthreads > std.math.maxInt(u32),
        .gx_2d = K / per_thread,
    };
}

pub fn stockDequantizeDims(rows: u32, K: u32, bits: u32) StockQuantizeDims {
    const pack_factor: u32 = if (bits == 3 or bits == 5) 8 else if (bits == 6) 4 else 8 / bits;
    const nthreads: u64 = (@as(u64, rows) * @as(u64, K)) / pack_factor;
    return .{
        .per_thread = pack_factor,
        .nthreads = nthreads,
        .use_2d = nthreads > std.math.maxInt(u32),
        .gx_2d = K / pack_factor,
    };
}

pub fn stockFpQuantKernelName(mode: Mode, in_dt: DType, has_global_scale: bool) Error![:0]const u8 {
    return switch (mode) {
        .mxfp8 => switch (in_dt) {
            .float32 => "mxfp8_quantize_float_gs_32_b_8_hgs_0",
            .float16 => "mxfp8_quantize_half_gs_32_b_8_hgs_0",
            .bfloat16 => "mxfp8_quantize_bfloat16_t_gs_32_b_8_hgs_0",
            else => Error.InvalidDType,
        },
        .mxfp4 => switch (in_dt) {
            .float32 => "mxfp4_quantize_float_gs_32_b_4_hgs_0",
            .float16 => "mxfp4_quantize_half_gs_32_b_4_hgs_0",
            .bfloat16 => "mxfp4_quantize_bfloat16_t_gs_32_b_4_hgs_0",
            else => Error.InvalidDType,
        },
        .nvfp4 => if (has_global_scale) switch (in_dt) {
            .float32 => "nvfp4_quantize_float_gs_16_b_4_hgs_1",
            .float16 => "nvfp4_quantize_half_gs_16_b_4_hgs_1",
            .bfloat16 => "nvfp4_quantize_bfloat16_t_gs_16_b_4_hgs_1",
            else => Error.InvalidDType,
        } else switch (in_dt) {
            .float32 => "nvfp4_quantize_float_gs_16_b_4_hgs_0",
            .float16 => "nvfp4_quantize_half_gs_16_b_4_hgs_0",
            .bfloat16 => "nvfp4_quantize_bfloat16_t_gs_16_b_4_hgs_0",
            else => Error.InvalidDType,
        },
    };
}

fn stockFpDequantKernelName(mode: Mode, out_dt: DType, has_global_scale: bool) Error![:0]const u8 {
    return switch (mode) {
        .mxfp8 => switch (out_dt) {
            .float32 => "mxfp8_dequantize_float_gs_32_b_8_hgs_0",
            .float16 => "mxfp8_dequantize_half_gs_32_b_8_hgs_0",
            .bfloat16 => "mxfp8_dequantize_bfloat16_t_gs_32_b_8_hgs_0",
            else => Error.InvalidDType,
        },
        .mxfp4 => switch (out_dt) {
            .float32 => "mxfp4_dequantize_float_gs_32_b_4_hgs_0",
            .float16 => "mxfp4_dequantize_half_gs_32_b_4_hgs_0",
            .bfloat16 => "mxfp4_dequantize_bfloat16_t_gs_32_b_4_hgs_0",
            else => Error.InvalidDType,
        },
        .nvfp4 => if (has_global_scale) switch (out_dt) {
            .float32 => "nvfp4_dequantize_float_gs_16_b_4_hgs_1",
            .float16 => "nvfp4_dequantize_half_gs_16_b_4_hgs_1",
            .bfloat16 => "nvfp4_dequantize_bfloat16_t_gs_16_b_4_hgs_1",
            else => Error.InvalidDType,
        } else switch (out_dt) {
            .float32 => "nvfp4_dequantize_float_gs_16_b_4_hgs_0",
            .float16 => "nvfp4_dequantize_half_gs_16_b_4_hgs_0",
            .bfloat16 => "nvfp4_dequantize_bfloat16_t_gs_16_b_4_hgs_0",
            else => Error.InvalidDType,
        },
    };
}

fn layoutAll(comptime Route: type, comptime cap: op_contract.Layout) op_contract.LayoutCap(Route) {
    return comptime op_contract.LayoutCap(Route).initFill(cap);
}

const DEQUANT_ARG = enum { w, scales, global_scale, out };
const QuantDequantScalars = struct { rows: u32, K: u32, mode: Mode };
pub const dequant_contract = op_contract.OpContract(DEQUANT_ARG, Mode, QuantDequantScalars, void){
    .args = .init(.{
        .w = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.fromSlice(&.{ .uint32, .uint8 }), .dtype_as = null, .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .scales = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .global_scale = .{ .role = .buffer_ro, .required = false, .rank = .any, .dtypes = op_contract.DTypeSet.all_floats, .dtype_as = null, .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.all_floats, .dtype_as = null, .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{
        .mxfp8 = &.{
            "mxfp8_dequantize_float_gs_32_b_8_hgs_0",
            "mxfp8_dequantize_half_gs_32_b_8_hgs_0",
            "mxfp8_dequantize_bfloat16_t_gs_32_b_8_hgs_0",
        },
        .mxfp4 = &.{
            "mxfp4_dequantize_float_gs_32_b_4_hgs_0",
            "mxfp4_dequantize_half_gs_32_b_4_hgs_0",
            "mxfp4_dequantize_bfloat16_t_gs_32_b_4_hgs_0",
        },
        .nvfp4 = &.{
            "nvfp4_dequantize_float_gs_16_b_4_hgs_0",
            "nvfp4_dequantize_half_gs_16_b_4_hgs_0",
            "nvfp4_dequantize_bfloat16_t_gs_16_b_4_hgs_0",
            "nvfp4_dequantize_float_gs_16_b_4_hgs_1",
            "nvfp4_dequantize_half_gs_16_b_4_hgs_1",
            "nvfp4_dequantize_bfloat16_t_gs_16_b_4_hgs_1",
        },
    }),
    .dims = struct {
        fn check(facts: *const op_contract.Facts(DEQUANT_ARG), s: QuantDequantScalars) op_contract.Error!op_contract.Need(DEQUANT_ARG, void) {
            if (s.K == 0 or (s.K % s.mode.groupSize()) != 0) return op_contract.Error.InvalidShape;
            const out_elems = try op_contract.checkedMulU64(s.rows, s.K);
            const wf = facts.get(.w).?;
            const pack_div: u32 = if (wf.dtype == .uint8) (8 / s.mode.bits()) else (32 / s.mode.bits());
            const w_elems = try op_contract.checkedMulU64(s.rows, s.K / pack_div);
            const s_elems = try op_contract.checkedMulU64(s.rows, s.K / s.mode.groupSize());
            return .{
                .dims = {},
                .elems = .init(.{ .w = w_elems, .scales = s_elems, .global_scale = 1, .out = out_elems }),
            };
        }
    }.check,
};

const QUANT_ARG = enum { x, w_q, scales, global_scale };
pub const quant_contract = op_contract.OpContract(QUANT_ARG, Mode, QuantDequantScalars, void){
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.all_floats, .dtype_as = null, .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .w_q = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.fromSlice(&.{ .uint32, .uint8 }), .dtype_as = null, .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .scales = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .global_scale = .{ .role = .buffer_ro, .required = false, .rank = .any, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{
        .mxfp8 = &.{
            "mxfp8_quantize_float_gs_32_b_8_hgs_0",
            "mxfp8_quantize_half_gs_32_b_8_hgs_0",
            "mxfp8_quantize_bfloat16_t_gs_32_b_8_hgs_0",
        },
        .mxfp4 = &.{
            "mxfp4_quantize_float_gs_32_b_4_hgs_0",
            "mxfp4_quantize_half_gs_32_b_4_hgs_0",
            "mxfp4_quantize_bfloat16_t_gs_32_b_4_hgs_0",
        },
        .nvfp4 = &.{
            "nvfp4_quantize_float_gs_16_b_4_hgs_0",
            "nvfp4_quantize_half_gs_16_b_4_hgs_0",
            "nvfp4_quantize_bfloat16_t_gs_16_b_4_hgs_0",
            "nvfp4_quantize_float_gs_16_b_4_hgs_1",
            "nvfp4_quantize_half_gs_16_b_4_hgs_1",
            "nvfp4_quantize_bfloat16_t_gs_16_b_4_hgs_1",
        },
    }),
    .dims = struct {
        fn check(facts: *const op_contract.Facts(QUANT_ARG), s: QuantDequantScalars) op_contract.Error!op_contract.Need(QUANT_ARG, void) {
            if (s.K == 0 or (s.K % s.mode.groupSize()) != 0) return op_contract.Error.InvalidShape;
            const x_elems = try op_contract.checkedMulU64(s.rows, s.K);
            const wf = facts.get(.w_q).?;
            const pack_div: u32 = if (wf.dtype == .uint8) (8 / s.mode.bits()) else (32 / s.mode.bits());
            const w_elems = try op_contract.checkedMulU64(s.rows, s.K / pack_div);
            const s_elems = try op_contract.checkedMulU64(s.rows, s.K / s.mode.groupSize());
            return .{
                .dims = {},
                .elems = .init(.{ .x = x_elems, .w_q = w_elems, .scales = s_elems, .global_scale = 1 }),
            };
        }
    }.check,
};

/// Dequantize `[..., rows, K_packed]` (`uint32` or `uint8`) + `scales` (`uint8`) -> `[..., rows, K]` (`bf16`/`f16`/`f32`).
pub fn dequant(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    mode: Mode,
    w: Tensor,
    scales: Tensor,
    global_scale: ?Tensor,
    out: Tensor,
    rows: u32,
    K: u32,
    order: MathOrder,
) Error!void {
    return dequantWithCaller(dev, cache, enc, mode, w, scales, global_scale, out, rows, K, order, .native);
}

fn dequantWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    mode: Mode,
    w: Tensor,
    scales: Tensor,
    global_scale: ?Tensor,
    out: Tensor,
    rows: u32,
    K: u32,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    _ = order;
    _ = caller;
    if (K == 0 or (K % mode.groupSize()) != 0) return Error.InvalidShape;
    if (rows == 0) return;
    const facts: op_contract.Facts(DEQUANT_ARG) = .init(.{
        .w = w.facts(),
        .scales = scales.facts(),
        .global_scale = if (global_scale) |g| g.facts() else null,
        .out = out.facts(),
    });
    const v = try op_contract.validate(&dequant_contract, mode, &facts, .{ .rows = rows, .K = K, .mode = mode });
    const ticket = v.ticket();
    const has_gs: bool = (mode == .nvfp4 and global_scale != null);
    const fn_name = try stockFpDequantKernelName(v.route, out.dtype, has_gs);
    const pso = try getFpDequantPso(dev, cache, fn_name);
    // Verbatim Stock MLX `fp_dequantize` (`quantized.cpp:203-232`):
    // `pack_factor = 1` for 8-bit (`mxfp8`), `2` for 4-bit (`mxfp4`/`nvfp4`).
    const pack_factor: u64 = if (mode == .mxfp8) 1 else 2;
    const nthreads: u64 = (@as(u64, rows) * @as(u64, K)) / pack_factor;
    const gs_t = global_scale orelse w;
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(w, 0);
    try enc.setTensorReadOnly(scales, 1);
    try enc.setTensorReadOnly(gs_t, 2);
    try enc.setTensor(out, 3);
    if (nthreads <= std.math.maxInt(u32)) {
        const nt: u32 = @intCast(nthreads);
        const tg_x: u32 = @min(pso.maxTotalThreadsPerThreadgroup(), nt);
        try enc.launchThreads(ticket, .{ nt, 1, 1 }, .{ tg_x, 1, 1 });
    } else {
        const gx: u32 = @intCast(@as(u64, K) / pack_factor);
        const tg_x: u32 = @min(pso.maxTotalThreadsPerThreadgroup(), gx);
        try enc.launchThreads(ticket, .{ gx, rows, 1 }, .{ tg_x, 1, 1 });
    }
}

/// Quantize `[..., rows, K]` (`bf16`/`f16`/`f32`) -> `(w_u32, scales_u8)`.
pub fn quant(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    mode: Mode,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    global_scale: ?Tensor,
    rows: u32,
    K: u32,
    order: MathOrder,
) Error!void {
    return quantWithCaller(dev, cache, enc, mode, x, w_q, scales, global_scale, rows, K, order, .native);
}

fn quantWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    mode: Mode,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    global_scale: ?Tensor,
    rows: u32,
    K: u32,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    _ = order;
    _ = caller;
    if (K == 0 or (K % mode.groupSize()) != 0) return Error.InvalidShape;
    if (rows == 0) return;
    const facts: op_contract.Facts(QUANT_ARG) = .init(.{
        .x = x.facts(),
        .w_q = w_q.facts(),
        .scales = scales.facts(),
        .global_scale = if (global_scale) |g| g.facts() else null,
    });
    const v = try op_contract.validate(&quant_contract, mode, &facts, .{ .rows = rows, .K = K, .mode = mode });
    const ticket = v.ticket();
    const has_gs: bool = (mode == .nvfp4 and global_scale != null);
    const fn_name = try stockFpQuantKernelName(v.route, x.dtype, has_gs);
    const pso = try getFpQuantPso(dev, cache, fn_name);
    const dims = stockQuantizeDims(rows, K, mode.groupSize());
    const gs_t = global_scale orelse x;
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensor(w_q, 1);
    try enc.setTensor(scales, 2);
    try enc.setTensorReadOnly(gs_t, 3);
    if (!dims.use_2d) {
        const nt: u32 = @intCast(dims.nthreads);
        const tg_x: u32 = @min(pso.maxTotalThreadsPerThreadgroup(), nt);
        try enc.launchThreads(ticket, .{ nt, 1, 1 }, .{ tg_x, 1, 1 });
    } else {
        const tg_x: u32 = @min(pso.maxTotalThreadsPerThreadgroup(), dims.gx_2d);
        try enc.launchThreads(ticket, .{ dims.gx_2d, rows, 1 }, .{ tg_x, 1, 1 });
    }
}

/// `mlx_*` C-ABI entrypoints selecting `.mlx_stock` via `MathCaller.mlx_abi` (`#562` D1 / `#919`).
pub const mlx_abi = struct {
    pub fn dequant(dev: Device, cache: *PipelineCache, enc: *Encoder, mode: Mode, w: Tensor, scales: Tensor, global_scale: ?Tensor, out: Tensor, rows: u32, K: u32, order: MathOrder) Error!void {
        return dequantWithCaller(dev, cache, enc, mode, w, scales, global_scale, out, rows, K, order, .mlx_abi);
    }
    pub fn quant(dev: Device, cache: *PipelineCache, enc: *Encoder, mode: Mode, x: Tensor, w_q: Tensor, scales: Tensor, global_scale: ?Tensor, rows: u32, K: u32, order: MathOrder) Error!void {
        return quantWithCaller(dev, cache, enc, mode, x, w_q, scales, global_scale, rows, K, order, .mlx_abi);
    }
};
