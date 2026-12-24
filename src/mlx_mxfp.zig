// SPDX-License-Identifier: Apache-2.0
//! Hand-written Metal 3.2 / Metal 4.0 NAX Microscaling FP (MXFP8 / MXFP4 / NVFP4),
//! Row-Invariant Affine-8 QMV, and Widening NT GEMM Dispatchers for Quicksilver.
//!
//! Zero dependency on MLX or vendored MLX `steel/` headers. All kernels live in
//! `packages/groups/nax/kernels/qs_mxfp.metal` (single-owner `quickgroup-nax` unit,
//! AOT-precompiled via `precompiled_metallibs` when Metal 4 is available, with transparent
//! runtime compilation fallback) with pipeline math mode owned by `math_mode.resolveOrderMode`
//! (`.native` follows `fromOrder(.fast_lossless)` / `metal_units.primaryMode(.qs_mxfp)`; `.mlx_abi` compiles `.mlx_stock`).

const std = @import("std");
const types = @import("types.zig");
const device = @import("device.zig");
const encoder = @import("encoder.zig");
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

pub const SOURCE: []const u8 = @import("quickgroup_nax").MXFP_MSL;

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

pub fn dtypeCode(dt: DType) Error!u32 {
    return switch (dt) {
        .float32 => 0,
        .bfloat16 => 1,
        .float16 => 2,
        else => Error.InvalidDType,
    };
}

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

pub const QsMxfpQmvParams = extern struct {
    B: u32,
    M: u32,
    N: u32,
    K: u32,
    io_dtype: u32,
    group_size: u32,
    has_global_scale: u32 = 0,
    _pad0: u32 = 0,
    x_batch_stride: u32 = 0,
    x_row_stride: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const QsMxfpQmmNaxParams = extern struct {
    B: u32,
    M: u32,
    N: u32,
    K: u32,
    swizzle_log: u32 = 0,
    has_global_scale: u32 = 0,
    x_batch_stride: u32 = 0,
    x_row_stride: u32 = 0,
};

pub const QsMxfpGatherQmmParams = extern struct {
    M_batch: u32,
    R: u32,
    N: u32,
    K: u32,
    E: u32,
    lhs_batches: u32,
    has_lhs_idx: u32,
    has_rhs_idx: u32,
    lhs_is_u32: u32,
    rhs_is_u32: u32,
    io_dtype: u32,
    has_global_scale: u32 = 0,
};

pub const QsGemmNtWidenParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    kblk: u32 = 0,
    a_dtype: u32,
    b_dtype: u32,
    swizzle_log: u32 = 0,
    _pad0: u32 = 0,
};

comptime {
    if (@sizeOf(QsMxfpQmvParams) != 48) @compileError("QsMxfpQmvParams ABI size mismatch");
    if (@sizeOf(QsMxfpQmmNaxParams) != 32) @compileError("QsMxfpQmmNaxParams ABI size mismatch");
    if (@sizeOf(QsMxfpGatherQmmParams) != 48) @compileError("QsMxfpGatherQmmParams ABI size mismatch");
    if (@sizeOf(QsGemmNtWidenParams) != 32) @compileError("QsGemmNtWidenParams ABI size mismatch");
}

inline fn ceilDiv(a: u32, b: u32) u32 {
    return if (a == 0) 0 else (a - 1) / b + 1;
}

/// Site 3 (#520 D5 exception): native `fast_lossless` stays `.fast` because Apple M5 Ultra
/// two-process 12-round ABBA confirms `.mlx_safe` regresses QMV/QMM in both processes (0 diffs):
/// `mxfp8_qmv_m8_4k` 14.20/14.17us -> 15.62/15.63us (+10.00% / +10.28%),
/// `mxfp8_qmv_m1_4k` 10.30/6.91us -> 10.96/7.31us (+6.38% / +5.77%),
/// `mxfp4_qmv_m1_4k` 5.98/6.01us -> 6.15/6.17us (+2.89% / +2.77%),
/// `mxfp4_qmm_m32_4k` 58.62/58.47us -> 59.63/59.48us (+1.73% / +1.72%).
/// `mlx_abi` compiles `.mlx_stock` per `#562` D1 / `#919`.
pub fn bundle(fn_name_z: [:0]const u8, order: MathOrder, caller: MathCaller) KernelBundle {
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = SOURCE,
        .math_mode = types.resolveOrderMode(caller, order, metal_units.primaryMode(.qs_mxfp)),
    };
}

fn getPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, order: MathOrder, caller: MathCaller) Error!Pipeline {
    return cache.getOrCompileBundle(dev, bundle(fn_name_z, order, caller));
}

fn fpDequantBundle(fn_name_z: [:0]const u8) KernelBundle {
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = metal_units.get(.kg_ops_fp_dequantize_mlx).source,
        .math_mode = .mlx_stock,
    };
}

fn getFpDequantPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    return cache.getOrCompileBundle(dev, fpDequantBundle(fn_name_z));
}

fn fpQuantBundle(fn_name_z: [:0]const u8) KernelBundle {
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = metal_units.get(.kg_ops_fp_quantize_mlx).source,
        .math_mode = .mlx_stock,
    };
}

fn getFpQuantPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    return cache.getOrCompileBundle(dev, fpQuantBundle(fn_name_z));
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

fn resolveSwizzleLog(tiles_m: u32, tiles_n: u32) u32 {
    if (tiles_m < 2 or tiles_n < 2) return 0;
    if (tiles_m >= 8 and tiles_n >= 8) return 3;
    if (tiles_m >= 4 and tiles_n >= 4) return 2;
    return 1;
}

fn layoutAll(comptime Route: type, comptime cap: op_contract.Layout) op_contract.LayoutCap(Route) {
    return comptime op_contract.LayoutCap(Route).initFill(cap);
}

const DEQUANT_ARG = enum { w, scales, global_scale, out };
const QuantDequantScalars = struct { rows: u32, K: u32, mode: Mode };
const dequant_contract = op_contract.OpContract(DEQUANT_ARG, Mode, QuantDequantScalars, void){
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
const quant_contract = op_contract.OpContract(QUANT_ARG, Mode, QuantDequantScalars, void){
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

const QMV_ARG = enum { x, w, scales, global_scale, y };
const QmmScalars = struct { B: u32, M: u32, N: u32, K: u32, mode: Mode };

fn checkQmmDims(
    comptime Arg: type,
    facts: *const op_contract.Facts(Arg),
    s: QmmScalars,
) op_contract.Error!op_contract.Need(Arg, void) {
    if (s.K == 0 or (s.K % s.mode.groupSize()) != 0) return op_contract.Error.InvalidShape;
    const bm = try op_contract.checkedMulU64(s.B, s.M);
    const x_elems = try op_contract.checkedMulU64(bm, s.K);
    const y_elems = try op_contract.checkedMulU64(bm, s.N);
    const wf = facts.get(.w).?;
    const pack_div: u32 = if (wf.dtype == .uint8) (8 / s.mode.bits()) else (32 / s.mode.bits());
    const w_elems = try op_contract.checkedMulU64(s.N, s.K / pack_div);
    const s_elems = try op_contract.checkedMulU64(s.N, s.K / s.mode.groupSize());
    return .{
        .dims = {},
        .elems = .init(.{ .x = x_elems, .w = w_elems, .scales = s_elems, .global_scale = 1, .y = y_elems }),
    };
}

const qmv_contract = op_contract.OpContract(QMV_ARG, Mode, QmmScalars, void){
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.all_floats, .dtype_as = null, .layout = layoutAll(Mode, .inner_unit), .extent = .at_least, .in_place_with = null },
        .w = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.fromSlice(&.{ .uint32, .uint8 }), .dtype_as = null, .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .scales = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .global_scale = .{ .role = .buffer_ro, .required = false, .rank = .any, .dtypes = op_contract.DTypeSet.all_floats, .dtype_as = null, .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.all_floats, .dtype_as = @intFromEnum(QMV_ARG.x), .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{
        .mxfp8 = &.{
            "qs_mxfp8_qmv",
            "qs_mxfp8_qmv_multi_2",
            "qs_mxfp8_qmv_multi_3",
            "qs_mxfp8_qmv_multi_4",
            "qs_mxfp8_qmv_multi_5",
            "qs_mxfp8_qmv_multi_6",
            "qs_mxfp8_qmv_multi_7",
            "qs_mxfp8_qmv_multi_8",
            "qs_mxfp8_qmv_multi_9",
            "qs_mxfp8_qmv_multi_10",
        },
        .mxfp4 = &.{
            "qs_mxfp4_qmv",
            "qs_mxfp4_qmv_multi_2",
            "qs_mxfp4_qmv_multi_3",
            "qs_mxfp4_qmv_multi_4",
            "qs_mxfp4_qmv_multi_5",
            "qs_mxfp4_qmv_multi_6",
            "qs_mxfp4_qmv_multi_7",
            "qs_mxfp4_qmv_multi_8",
        },
        .nvfp4 = &.{"qs_nvfp4_qmv"},
    }),
    .dims = struct {
        fn check(facts: *const op_contract.Facts(QMV_ARG), s: QmmScalars) op_contract.Error!op_contract.Need(QMV_ARG, void) {
            return checkQmmDims(QMV_ARG, facts, s);
        }
    }.check,
};

const qmm_nax_contract = op_contract.OpContract(QMV_ARG, Mode, QmmScalars, void){
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(Mode, .inner_unit), .extent = .at_least, .in_place_with = null },
        .w = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.fromSlice(&.{ .uint32, .uint8 }), .dtype_as = null, .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .scales = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .global_scale = .{ .role = .buffer_ro, .required = false, .rank = .any, .dtypes = op_contract.DTypeSet.all_floats, .dtype_as = null, .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = @intFromEnum(QMV_ARG.x), .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{
        .mxfp8 = &.{ "qs_mxfp8_qmm_nax", "qs_mxfp8_qmm_nax_128x64_bk64_8sg", "qs_mxfp8_qmm_nax_64x128" },
        .mxfp4 = &.{"qs_mxfp4_qmm_nax"},
        .nvfp4 = &.{"qs_nvfp4_qmm_nax"},
    }),
    .dims = struct {
        fn check(facts: *const op_contract.Facts(QMV_ARG), s: QmmScalars) op_contract.Error!op_contract.Need(QMV_ARG, void) {
            return checkQmmDims(QMV_ARG, facts, s);
        }
    }.check,
};

const GATHER_QMM_ARG = enum { x, w, scales, lhs_idx, rhs_idx, global_scale, y };
const GatherQmmScalars = struct { p: QsMxfpGatherQmmParams, mode: Mode };
const gather_qmm_contract = op_contract.OpContract(GATHER_QMM_ARG, Mode, GatherQmmScalars, void){
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.all_floats, .dtype_as = null, .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .w = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.fromSlice(&.{ .uint32, .uint8 }), .dtype_as = null, .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .scales = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .lhs_idx = .{ .role = .buffer_ro, .required = false, .rank = .any, .dtypes = op_contract.DTypeSet.fromSlice(&.{ .uint32, .int32 }), .dtype_as = null, .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .rhs_idx = .{ .role = .buffer_ro, .required = false, .rank = .any, .dtypes = op_contract.DTypeSet.fromSlice(&.{ .uint32, .int32 }), .dtype_as = null, .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .global_scale = .{ .role = .buffer_ro, .required = false, .rank = .any, .dtypes = op_contract.DTypeSet.all_floats, .dtype_as = null, .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.all_floats, .dtype_as = @intFromEnum(GATHER_QMM_ARG.x), .layout = layoutAll(Mode, .row_contiguous), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{
        .mxfp8 = &.{"qs_gather_qmm_mxfp8"},
        .mxfp4 = &.{"qs_gather_qmm_mxfp4"},
        .nvfp4 = &.{"qs_gather_qmm_nvfp4"},
    }),
    .dims = struct {
        fn check(facts: *const op_contract.Facts(GATHER_QMM_ARG), s: GatherQmmScalars) op_contract.Error!op_contract.Need(GATHER_QMM_ARG, void) {
            if (s.p.K == 0 or (s.p.K % s.mode.groupSize()) != 0) return op_contract.Error.InvalidShape;
            if (s.p.E == 0 or s.p.lhs_batches == 0) return op_contract.Error.InvalidShape;
            const total_m = try op_contract.checkedMulU64(s.p.M_batch, s.p.R);
            const y_elems = try op_contract.checkedMulU64(total_m, s.p.N);
            const x_rows = try op_contract.checkedMulU64(s.p.lhs_batches, s.p.R);
            const x_elems = try op_contract.checkedMulU64(x_rows, s.p.K);
            const wf = facts.get(.w).?;
            const pack_div: u32 = if (wf.dtype == .uint8) (8 / s.mode.bits()) else (32 / s.mode.bits());
            const en = try op_contract.checkedMulU64(s.p.E, s.p.N);
            const w_elems = try op_contract.checkedMulU64(en, s.p.K / pack_div);
            const s_elems = try op_contract.checkedMulU64(en, s.p.K / s.mode.groupSize());
            return .{
                .dims = {},
                .elems = .init(.{
                    .x = x_elems,
                    .w = w_elems,
                    .scales = s_elems,
                    .lhs_idx = s.p.M_batch,
                    .rhs_idx = s.p.M_batch,
                    .global_scale = 1,
                    .y = y_elems,
                }),
            };
        }
    }.check,
};

const AFFINE_QMV_ARG = enum { x, w_q, scales, biases, y };
const SingleMetalRoute = enum { metal };
const AffineQmvScalars = struct { B: u32, M: u32, N: u32, K: u32, group_size: u32 };
const affine_qmv_contract = op_contract.OpContract(AFFINE_QMV_ARG, SingleMetalRoute, AffineQmvScalars, void){
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleMetalRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .w_q = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = layoutAll(SingleMetalRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .scales = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleMetalRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .biases = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleMetalRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleMetalRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{"qs_affine_qmv_row_inv"},
    }),
    .dims = struct {
        fn check(_: *const op_contract.Facts(AFFINE_QMV_ARG), s: AffineQmvScalars) op_contract.Error!op_contract.Need(AFFINE_QMV_ARG, void) {
            if (s.group_size < 8 or (s.group_size % 8) != 0 or (s.K % s.group_size) != 0) return op_contract.Error.InvalidShape;
            const bm = try op_contract.checkedMulU64(s.B, s.M);
            const x_elems = try op_contract.checkedMulU64(bm, s.K);
            const y_elems = try op_contract.checkedMulU64(bm, s.N);
            const w_elems = try op_contract.checkedMulU64(s.N, s.K / 4);
            const sb_elems = try op_contract.checkedMulU64(s.N, s.K / s.group_size);
            return .{
                .dims = {},
                .elems = .init(.{ .x = x_elems, .w_q = w_elems, .scales = sb_elems, .biases = sb_elems, .y = y_elems }),
            };
        }
    }.check,
};

const GEMM_WIDEN_ARG = enum { a, b, y };
const GemmWidenRoute = enum { nax, fallback };
const GemmWidenScalars = struct { M: u32, N: u32, K: u32 };
const gemm_nt_widen_contract = op_contract.OpContract(GEMM_WIDEN_ARG, GemmWidenRoute, GemmWidenScalars, void){
    .args = .init(.{
        .a = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.all_floats, .dtype_as = null, .layout = layoutAll(GemmWidenRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .b = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.all_floats, .dtype_as = null, .layout = layoutAll(GemmWidenRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(GemmWidenRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{
        .nax = &.{ "qs_gemm_nt_widen", "qs_gemm_nt_widen_f16", "qs_gemm_nt_widen_f32", "qs_gemm_nt_widen_mixed" },
        .fallback = &.{"qs_gemm_nt_widen_fallback"},
    }),
    .dims = struct {
        fn check(_: *const op_contract.Facts(GEMM_WIDEN_ARG), s: GemmWidenScalars) op_contract.Error!op_contract.Need(GEMM_WIDEN_ARG, void) {
            const a_elems = try op_contract.checkedMulU64(s.M, s.K);
            const b_elems = try op_contract.checkedMulU64(s.N, s.K);
            const y_elems = try op_contract.checkedMulU64(s.M, s.N);
            return .{
                .dims = {},
                .elems = .init(.{ .a = a_elems, .b = b_elems, .y = y_elems }),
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

fn resolveXStrides(x: Tensor, B: u32) Error!struct { bs: u32, rs: u32 } {
    if (x.isRowContiguous()) return .{ .bs = 0, .rs = 0 };
    if (x.ndim == 0 or x.strides[x.ndim - 1] != 1) return Error.InvalidShape;
    if (x.ndim == 3 and B >= 1) {
        const s0 = x.strides[0];
        const s1 = x.strides[1];
        if (s0 > 0 and s1 > 0 and s0 <= std.math.maxInt(i32) and s1 <= std.math.maxInt(i32)) {
            return .{ .bs = @intCast(s0), .rs = @intCast(s1) };
        }
        return Error.InvalidShape;
    } else if (x.ndim == 2 and B == 1) {
        const s0 = x.strides[0];
        if (s0 > 0 and s0 <= std.math.maxInt(i32)) {
            return .{ .bs = 0, .rs = @intCast(s0) };
        }
        return Error.InvalidShape;
    }
    return Error.InvalidShape;
}

/// Row-invariant SIMD-parallel GEMV (`M <= 10` or general fallback) for 2D `[M, K]` and 3D `[B, M, K]`.
/// For `M == 2..10` (MXFP8) and `M == 2..8` (MXFP4), uses register-blocked multi-row QMV reading `w` and
/// `scales` once per 8 output columns with exact 0-ULP bit-identical reduction order to `M == 1`.
pub fn qmv(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    mode: Mode,
    x: Tensor,
    w: Tensor,
    scales: Tensor,
    global_scale: ?Tensor,
    y: Tensor,
    B: u32,
    M: u32,
    N: u32,
    K: u32,
    order: MathOrder,
) Error!void {
    return qmvWithCaller(dev, cache, enc, mode, x, w, scales, global_scale, y, B, M, N, K, order, .native);
}

fn qmvWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    mode: Mode,
    x: Tensor,
    w: Tensor,
    scales: Tensor,
    global_scale: ?Tensor,
    y: Tensor,
    B: u32,
    M: u32,
    N: u32,
    K: u32,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    if (K == 0 or (K % mode.groupSize()) != 0) return Error.InvalidShape;
    if (B == 0 or M == 0 or N == 0) return;
    if (x.dtype != y.dtype) return Error.InvalidDType;
    const io_dt = try dtypeCode(x.dtype);
    const facts: op_contract.Facts(QMV_ARG) = .init(.{
        .x = x.facts(),
        .w = w.facts(),
        .scales = scales.facts(),
        .global_scale = if (global_scale) |g| g.facts() else null,
        .y = y.facts(),
    });
    const v = try op_contract.validate(&qmv_contract, mode, &facts, .{ .B = B, .M = M, .N = N, .K = K, .mode = mode });
    const ticket = v.ticket();
    var grid_m: u32 = M;
    const fn_name: [:0]const u8 = switch (v.route) {
        .mxfp8 => switch (M) {
            2 => blk: {
                grid_m = 1;
                break :blk "qs_mxfp8_qmv_multi_2";
            },
            3 => blk: {
                grid_m = 1;
                break :blk "qs_mxfp8_qmv_multi_3";
            },
            4 => blk: {
                grid_m = 1;
                break :blk "qs_mxfp8_qmv_multi_4";
            },
            5 => blk: {
                grid_m = 1;
                break :blk "qs_mxfp8_qmv_multi_5";
            },
            6 => blk: {
                grid_m = 1;
                break :blk "qs_mxfp8_qmv_multi_6";
            },
            7 => blk: {
                grid_m = 1;
                break :blk "qs_mxfp8_qmv_multi_7";
            },
            8 => blk: {
                grid_m = 1;
                break :blk "qs_mxfp8_qmv_multi_8";
            },
            9 => blk: {
                grid_m = 1;
                break :blk "qs_mxfp8_qmv_multi_9";
            },
            10 => blk: {
                grid_m = 1;
                break :blk "qs_mxfp8_qmv_multi_10";
            },
            else => "qs_mxfp8_qmv",
        },
        .mxfp4 => switch (M) {
            2 => blk: {
                grid_m = 1;
                break :blk "qs_mxfp4_qmv_multi_2";
            },
            3 => blk: {
                grid_m = 1;
                break :blk "qs_mxfp4_qmv_multi_3";
            },
            4 => blk: {
                grid_m = 1;
                break :blk "qs_mxfp4_qmv_multi_4";
            },
            5 => blk: {
                grid_m = 1;
                break :blk "qs_mxfp4_qmv_multi_5";
            },
            6 => blk: {
                grid_m = 1;
                break :blk "qs_mxfp4_qmv_multi_6";
            },
            7 => blk: {
                grid_m = 1;
                break :blk "qs_mxfp4_qmv_multi_7";
            },
            8 => blk: {
                grid_m = 1;
                break :blk "qs_mxfp4_qmv_multi_8";
            },
            else => "qs_mxfp4_qmv",
        },
        .nvfp4 => "qs_nvfp4_qmv",
    };
    const pso = try getPso(dev, cache, fn_name, order, caller);
    const xs = try resolveXStrides(x, B);
    const params: QsMxfpQmvParams = .{
        .B = B,
        .M = M,
        .N = N,
        .K = K,
        .io_dtype = io_dt,
        .group_size = mode.groupSize(),
        .has_global_scale = if (mode == .nvfp4 and global_scale != null) 1 else 0,
        .x_batch_stride = xs.bs,
        .x_row_stride = xs.rs,
    };
    const gs_t = global_scale orelse w;
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(gs_t, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsMxfpQmvParams, &params, 5);
    try enc.launchThreadgroups(ticket, .{ grid_m, ceilDiv(N, 8), B }, .{ 64, 1, 1 });
}

/// Metal 4.0 NAX tiled QMM (`M > 16`, `bfloat16`, `K % gs == 0`).
pub fn qmmNax(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    mode: Mode,
    x: Tensor,
    w: Tensor,
    scales: Tensor,
    global_scale: ?Tensor,
    y: Tensor,
    B: u32,
    M: u32,
    N: u32,
    K: u32,
    order: MathOrder,
) Error!void {
    return qmmNaxWithCaller(dev, cache, enc, mode, x, w, scales, global_scale, y, B, M, N, K, order, .native);
}

fn qmmNaxWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    mode: Mode,
    x: Tensor,
    w: Tensor,
    scales: Tensor,
    global_scale: ?Tensor,
    y: Tensor,
    B: u32,
    M: u32,
    N: u32,
    K: u32,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    if (K == 0 or (K % mode.groupSize()) != 0) return Error.InvalidShape;
    if (B == 0 or M == 0 or N == 0) return;
    if (!dev.info.supportsNax() or x.dtype != .bfloat16 or y.dtype != .bfloat16) {
        return qmvWithCaller(dev, cache, enc, mode, x, w, scales, global_scale, y, B, M, N, K, order, caller);
    }
    const facts: op_contract.Facts(QMV_ARG) = .init(.{
        .x = x.facts(),
        .w = w.facts(),
        .scales = scales.facts(),
        .global_scale = if (global_scale) |g| g.facts() else null,
        .y = y.facts(),
    });
    const v = try op_contract.validate(&qmm_nax_contract, mode, &facts, .{ .B = B, .M = M, .N = N, .K = K, .mode = mode });
    const ticket = v.ticket();
    var bm: u32 = 64;
    var bn: u32 = 64;
    var tg_threads: u32 = 128;
    const fn_name: [:0]const u8 = switch (v.route) {
        .mxfp8 => blk: {
            if (M >= 128 and N >= 64 and (K % 64) == 0) {
                const t128x64 = @as(u64, B) * @as(u64, ceilDiv(M, 128)) * @as(u64, ceilDiv(N, 64));
                if (t128x64 >= 240) {
                    bm = 128;
                    bn = 64;
                    tg_threads = 256;
                    break :blk "qs_mxfp8_qmm_nax_128x64_bk64_8sg";
                }
            }
            if (M >= 64 and N >= 128) {
                const t64x128 = @as(u64, B) * @as(u64, ceilDiv(M, 64)) * @as(u64, ceilDiv(N, 128));
                if (t64x128 >= 160) {
                    bm = 64;
                    bn = 128;
                    tg_threads = 256;
                    break :blk "qs_mxfp8_qmm_nax_64x128";
                }
            }
            break :blk "qs_mxfp8_qmm_nax";
        },
        .mxfp4 => "qs_mxfp4_qmm_nax",
        .nvfp4 => "qs_nvfp4_qmm_nax",
    };
    const pso = try getPso(dev, cache, fn_name, order, caller);
    const tiles_m = ceilDiv(M, bm);
    const tiles_n = ceilDiv(N, bn);
    const swz = resolveSwizzleLog(tiles_m, tiles_n);
    const tile: u32 = @as(u32, 1) << @intCast(swz);
    const gx = if (swz > 0) (std.math.mul(u32, tiles_n, tile) catch return Error.InvalidShape) else tiles_m;
    const gy = if (swz > 0) ceilDiv(tiles_m, tile) else tiles_n;
    const xs = try resolveXStrides(x, B);
    const params: QsMxfpQmmNaxParams = .{
        .B = B,
        .M = M,
        .N = N,
        .K = K,
        .swizzle_log = swz,
        .has_global_scale = if (mode == .nvfp4 and global_scale != null) 1 else 0,
        .x_batch_stride = xs.bs,
        .x_row_stride = xs.rs,
    };
    const gs_t = global_scale orelse w;
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(gs_t, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsMxfpQmmNaxParams, &params, 5);
    try enc.launchThreadgroups(ticket, .{ gx, gy, B }, .{ tg_threads, 1, 1 });
}

/// Auto-dispatched MXFP8 / MXFP4 / NVFP4 quantized matmul:
/// - `M <= 10`: row-invariant `qs_mxfp*_qmv`
/// - `M > 10` + NAX + `bfloat16`: shape-dispatched `qs_mxfp*_qmm_nax*` (64x64, 128x64, or 64x128)
/// - Otherwise (`f16`/`f32` or non-NAX): `qs_mxfp*_qmv`
pub fn qmm(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    mode: Mode,
    x: Tensor,
    w: Tensor,
    scales: Tensor,
    global_scale: ?Tensor,
    y: Tensor,
    B: u32,
    M: u32,
    N: u32,
    K: u32,
    order: MathOrder,
) Error!void {
    return qmmWithCaller(dev, cache, enc, mode, x, w, scales, global_scale, y, B, M, N, K, order, .native);
}

fn qmmWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    mode: Mode,
    x: Tensor,
    w: Tensor,
    scales: Tensor,
    global_scale: ?Tensor,
    y: Tensor,
    B: u32,
    M: u32,
    N: u32,
    K: u32,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    if (M > 10 and dev.info.supportsNax() and x.dtype == .bfloat16 and y.dtype == .bfloat16) {
        return qmmNaxWithCaller(dev, cache, enc, mode, x, w, scales, global_scale, y, B, M, N, K, order, caller);
    }
    return qmvWithCaller(dev, cache, enc, mode, x, w, scales, global_scale, y, B, M, N, K, order, caller);
}

/// Deterministic indexed/batched gather quantized matmul for MXFP4 / MXFP8 / NVFP4.
pub fn gatherQmm(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    mode: Mode,
    x: Tensor,
    w: Tensor,
    scales: Tensor,
    lhs_idx: ?Tensor,
    rhs_idx: ?Tensor,
    global_scale: ?Tensor,
    y: Tensor,
    params: QsMxfpGatherQmmParams,
    order: MathOrder,
) Error!void {
    return gatherQmmWithCaller(dev, cache, enc, mode, x, w, scales, lhs_idx, rhs_idx, global_scale, y, params, order, .native);
}

fn gatherQmmWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    mode: Mode,
    x: Tensor,
    w: Tensor,
    scales: Tensor,
    lhs_idx: ?Tensor,
    rhs_idx: ?Tensor,
    global_scale: ?Tensor,
    y: Tensor,
    params: QsMxfpGatherQmmParams,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    if (params.K == 0 or (params.K % mode.groupSize()) != 0) return Error.InvalidShape;
    if (params.E == 0 or params.lhs_batches == 0) return Error.InvalidShape;
    const total_m = std.math.mul(u32, params.M_batch, params.R) catch return Error.InvalidShape;
    if (total_m == 0 or params.N == 0) return;
    const facts: op_contract.Facts(GATHER_QMM_ARG) = .init(.{
        .x = x.facts(),
        .w = w.facts(),
        .scales = scales.facts(),
        .lhs_idx = if (lhs_idx) |t| t.facts() else null,
        .rhs_idx = if (rhs_idx) |t| t.facts() else null,
        .global_scale = if (global_scale) |g| g.facts() else null,
        .y = y.facts(),
    });
    const v = try op_contract.validate(&gather_qmm_contract, mode, &facts, .{ .p = params, .mode = mode });
    const ticket = v.ticket();
    const fn_name: [:0]const u8 = switch (v.route) {
        .mxfp4 => "qs_gather_qmm_mxfp4",
        .mxfp8 => "qs_gather_qmm_mxfp8",
        .nvfp4 => "qs_gather_qmm_nvfp4",
    };
    const pso = try getPso(dev, cache, fn_name, order, caller);
    const lt = lhs_idx orelse x;
    const rt = rhs_idx orelse x;
    const gs_t = global_scale orelse w;
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(lt, 3);
    try enc.setTensorReadOnly(rt, 4);
    try enc.setTensorReadOnly(gs_t, 5);
    try enc.setTensor(y, 6);
    try enc.setValue(QsMxfpGatherQmmParams, &params, 7);
    try enc.launchThreadgroups(ticket, .{ total_m, ceilDiv(params.N, 8), 1 }, .{ 64, 1, 1 });
}

/// Row-invariant bits=8 affine QMV for 2D `[M, K]` and 3D `[B, M, K]` (`bf16` x/scales/biases, `uint32` w).
pub fn affineQmvRowInv(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    B: u32,
    M: u32,
    N: u32,
    K: u32,
    group_size: u32,
    order: MathOrder,
) Error!void {
    return affineQmvRowInvWithCaller(dev, cache, enc, x, w_q, scales, biases, y, B, M, N, K, group_size, order, .native);
}

fn affineQmvRowInvWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    B: u32,
    M: u32,
    N: u32,
    K: u32,
    group_size: u32,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    if (B == 0 or M == 0 or N == 0 or K == 0) return;
    if (group_size < 8 or (group_size % 8) != 0 or (K % group_size) != 0) return Error.InvalidShape;
    const facts: op_contract.Facts(AFFINE_QMV_ARG) = .init(.{
        .x = x.facts(),
        .w_q = w_q.facts(),
        .scales = scales.facts(),
        .biases = biases.facts(),
        .y = y.facts(),
    });
    const v = try op_contract.validate(&affine_qmv_contract, .metal, &facts, .{ .B = B, .M = M, .N = N, .K = K, .group_size = group_size });
    const ticket = v.ticket();
    const pso = try getPso(dev, cache, "qs_affine_qmv_row_inv", order, caller);
    const params: QsMxfpQmvParams = .{
        .B = B,
        .M = M,
        .N = N,
        .K = K,
        .io_dtype = 1,
        .group_size = group_size,
        .has_global_scale = 0,
    };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w_q, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(biases, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsMxfpQmvParams, &params, 5);
    try enc.launchThreadgroups(ticket, .{ M, ceilDiv(N, 8), B }, .{ 64, 1, 1 });
}

/// Hand-written Metal 4.0 NAX widening NT GEMM (`y f32 [M, N] = a [M, K] @ b [N, K]^T`)
/// supporting `bf16`/`f16`/`f32` inputs (same or mixed dtypes) and optional `kblk` blocked K-reduction.
pub fn gemmNtWiden(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    y: Tensor,
    M: u32,
    N: u32,
    K: u32,
    kblk: u32,
    order: MathOrder,
) Error!void {
    return gemmNtWidenWithCaller(dev, cache, enc, a, b, y, M, N, K, kblk, order, .native);
}

pub fn gemmNtWidenFallbackForTest(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    y: Tensor,
    M: u32,
    N: u32,
    K: u32,
    kblk: u32,
    order: MathOrder,
) Error!void {
    if (comptime !@import("builtin").is_test) @compileError("gemmNtWidenFallbackForTest is test-only");
    if (M == 0 or N == 0) return;
    if (y.dtype != .float32) return Error.InvalidDType;
    const a_dt = try dtypeCode(a.dtype);
    const b_dt = try dtypeCode(b.dtype);
    const facts: op_contract.Facts(GEMM_WIDEN_ARG) = .init(.{
        .a = a.facts(),
        .b = b.facts(),
        .y = y.facts(),
    });
    const v = try op_contract.validate(&gemm_nt_widen_contract, .fallback, &facts, .{ .M = M, .N = N, .K = K });
    const ticket = v.ticket();
    const pso = try getPso(dev, cache, "qs_gemm_nt_widen_fallback", order, .native);
    const params: QsGemmNtWidenParams = .{
        .M = M,
        .N = N,
        .K = K,
        .kblk = kblk,
        .a_dtype = a_dt,
        .b_dtype = b_dt,
        .swizzle_log = 0,
    };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(b, 1);
    try enc.setTensor(y, 2);
    try enc.setValue(QsGemmNtWidenParams, &params, 3);
    try enc.launchThreadgroups(ticket, .{ M, ceilDiv(N, 8), 1 }, .{ 64, 1, 1 });
}

fn gemmNtWidenWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    y: Tensor,
    M: u32,
    N: u32,
    K: u32,
    kblk: u32,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    if (M == 0 or N == 0) return;
    if (y.dtype != .float32) return Error.InvalidDType;
    const a_dt = try dtypeCode(a.dtype);
    const b_dt = try dtypeCode(b.dtype);
    const route: GemmWidenRoute = if (dev.info.supportsNax()) .nax else .fallback;
    const facts: op_contract.Facts(GEMM_WIDEN_ARG) = .init(.{
        .a = a.facts(),
        .b = b.facts(),
        .y = y.facts(),
    });
    const v = try op_contract.validate(&gemm_nt_widen_contract, route, &facts, .{ .M = M, .N = N, .K = K });
    const ticket = v.ticket();

    switch (v.route) {
        .nax => {
            const fn_name: [:0]const u8 = if (a.dtype == b.dtype) switch (a.dtype) {
                .bfloat16 => "qs_gemm_nt_widen",
                .float16 => "qs_gemm_nt_widen_f16",
                .float32 => "qs_gemm_nt_widen_f32",
                else => return Error.InvalidDType,
            } else "qs_gemm_nt_widen_mixed";
            const pso = try getPso(dev, cache, fn_name, order, caller);
            const tiles_m = ceilDiv(M, 64);
            const tiles_n = ceilDiv(N, 64);
            const swz = resolveSwizzleLog(tiles_m, tiles_n);
            const tile: u32 = @as(u32, 1) << @intCast(swz);
            const gx = if (swz > 0) (std.math.mul(u32, tiles_n, tile) catch return Error.InvalidShape) else tiles_m;
            const gy = if (swz > 0) ceilDiv(tiles_m, tile) else tiles_n;
            const params: QsGemmNtWidenParams = .{
                .M = M,
                .N = N,
                .K = K,
                .kblk = kblk,
                .a_dtype = a_dt,
                .b_dtype = b_dt,
                .swizzle_log = swz,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(a, 0);
            try enc.setTensorReadOnly(b, 1);
            try enc.setTensor(y, 2);
            try enc.setValue(QsGemmNtWidenParams, &params, 3);
            try enc.launchThreadgroups(ticket, .{ gx, gy, 1 }, .{ 128, 1, 1 });
        },
        .fallback => {
            const pso = try getPso(dev, cache, "qs_gemm_nt_widen_fallback", order, caller);
            const params: QsGemmNtWidenParams = .{
                .M = M,
                .N = N,
                .K = K,
                .kblk = kblk,
                .a_dtype = a_dt,
                .b_dtype = b_dt,
                .swizzle_log = 0,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(a, 0);
            try enc.setTensorReadOnly(b, 1);
            try enc.setTensor(y, 2);
            try enc.setValue(QsGemmNtWidenParams, &params, 3);
            try enc.launchThreadgroups(ticket, .{ M, ceilDiv(N, 8), 1 }, .{ 64, 1, 1 });
        },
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
    pub fn qmv(dev: Device, cache: *PipelineCache, enc: *Encoder, mode: Mode, x: Tensor, w: Tensor, scales: Tensor, global_scale: ?Tensor, y: Tensor, B: u32, M: u32, N: u32, K: u32, order: MathOrder) Error!void {
        return qmvWithCaller(dev, cache, enc, mode, x, w, scales, global_scale, y, B, M, N, K, order, .mlx_abi);
    }
    pub fn qmm(dev: Device, cache: *PipelineCache, enc: *Encoder, mode: Mode, x: Tensor, w: Tensor, scales: Tensor, global_scale: ?Tensor, y: Tensor, B: u32, M: u32, N: u32, K: u32, order: MathOrder) Error!void {
        return qmmWithCaller(dev, cache, enc, mode, x, w, scales, global_scale, y, B, M, N, K, order, .mlx_abi);
    }
    pub fn gatherQmm(dev: Device, cache: *PipelineCache, enc: *Encoder, mode: Mode, x: Tensor, w: Tensor, scales: Tensor, lhs_idx: ?Tensor, rhs_idx: ?Tensor, global_scale: ?Tensor, y: Tensor, params: QsMxfpGatherQmmParams, order: MathOrder) Error!void {
        return gatherQmmWithCaller(dev, cache, enc, mode, x, w, scales, lhs_idx, rhs_idx, global_scale, y, params, order, .mlx_abi);
    }
    pub fn affineQmvRowInv(dev: Device, cache: *PipelineCache, enc: *Encoder, x: Tensor, w_q: Tensor, scales: Tensor, biases: Tensor, y: Tensor, B: u32, M: u32, N: u32, K: u32, group_size: u32, order: MathOrder) Error!void {
        return affineQmvRowInvWithCaller(dev, cache, enc, x, w_q, scales, biases, y, B, M, N, K, group_size, order, .mlx_abi);
    }
    pub fn gemmNtWiden(dev: Device, cache: *PipelineCache, enc: *Encoder, a: Tensor, b: Tensor, y: Tensor, M: u32, N: u32, K: u32, kblk: u32, order: MathOrder) Error!void {
        return gemmNtWidenWithCaller(dev, cache, enc, a, b, y, M, N, K, kblk, order, .mlx_abi);
    }
};
