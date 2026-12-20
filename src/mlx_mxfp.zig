// SPDX-License-Identifier: Apache-2.0
//! Hand-written Metal 3.2 / Metal 4.0 NAX Microscaling FP (MXFP8 / MXFP4 / NVFP4),
//! Row-Invariant Affine-8 QMV, and Widening NT GEMM Dispatchers for Quicksilver.
//!
//! Zero dependency on MLX or vendored MLX `steel/` headers. All kernels live in
//! `src/metal/qs_mxfp.metal` (AOT-precompiled via `precompiled_metallibs` when Metal 4
//! is available, with transparent runtime compilation fallback) and compile with
//! `.math_mode = .precise` (`MTLMathModeSafe`) for exact IEEE RNE and bit-for-bit determinism.

const std = @import("std");
const types = @import("types.zig");
const device = @import("device.zig");
const encoder = @import("encoder.zig");

const Error = types.Error;
const DType = types.DType;
const Tensor = types.Tensor;
const Device = device.Device;
const Pipeline = device.Pipeline;
const PipelineCache = device.PipelineCache;
const Encoder = encoder.Encoder;
const KernelBundle = device.KernelBundle;

pub const SOURCE: []const u8 = @embedFile("metal/qs_mxfp.metal");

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

/// Compute unpacked inner dimension `K` from packed weight dtype (`uint32` or `uint8`)
/// and last dimension, verifying divisibility by the format's group size.
pub fn computeWeightK(mode: Mode, w_dtype: DType, last_dim: i32) Error!u32 {
    if (last_dim <= 0) return Error.InvalidShape;
    const last_u: u32 = @intCast(last_dim);
    const mult: u32 = switch (mode) {
        .mxfp8 => switch (w_dtype) {
            .uint32 => 4,
            .uint8 => 1,
            else => return Error.InvalidDType,
        },
        .mxfp4, .nvfp4 => switch (w_dtype) {
            .uint32 => 8,
            .uint8 => 2,
            else => return Error.InvalidDType,
        },
    };
    const k = std.math.mul(u32, last_u, mult) catch return Error.InvalidShape;
    if (k == 0 or k > std.math.maxInt(i32) or (k % mode.groupSize()) != 0) return Error.InvalidShape;
    return k;
}

pub const QsMxfpDequantParams = extern struct {
    rows: u32,
    K: u32,
    out_dtype: u32,
    has_global_scale: u32 = 0,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const QsMxfpQuantParams = extern struct {
    rows: u32,
    K: u32,
    in_dtype: u32,
    _pad0: u32 = 0,
};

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
    if (@sizeOf(QsMxfpDequantParams) != 24) @compileError("QsMxfpDequantParams ABI size mismatch");
    if (@sizeOf(QsMxfpQuantParams) != 16) @compileError("QsMxfpQuantParams ABI size mismatch");
    if (@sizeOf(QsMxfpQmvParams) != 48) @compileError("QsMxfpQmvParams ABI size mismatch");
    if (@sizeOf(QsMxfpQmmNaxParams) != 32) @compileError("QsMxfpQmmNaxParams ABI size mismatch");
    if (@sizeOf(QsMxfpGatherQmmParams) != 48) @compileError("QsMxfpGatherQmmParams ABI size mismatch");
    if (@sizeOf(QsGemmNtWidenParams) != 32) @compileError("QsGemmNtWidenParams ABI size mismatch");
}

inline fn ceilDiv(a: u32, b: u32) u32 {
    return if (a == 0) 0 else (a - 1) / b + 1;
}

fn getPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    const bundle: KernelBundle = .{
        .fn_name_z = fn_name_z,
        .msl_source = SOURCE,
        .math_mode = if (types.isMlxMathOrder()) .precise else .fast,
    };
    return cache.getOrCompileBundle(dev, bundle);
}

fn resolveSwizzleLog(tiles_m: u32, tiles_n: u32) u32 {
    if (tiles_m < 2 or tiles_n < 2) return 0;
    if (tiles_m >= 8 and tiles_n >= 8) return 3;
    if (tiles_m >= 4 and tiles_n >= 4) return 2;
    return 1;
}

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
) Error!void {
    if (K == 0 or (K % mode.groupSize()) != 0) return Error.InvalidShape;
    if (rows == 0) return;
    const out_dt = try dtypeCode(out.dtype);
    const fn_name: [:0]const u8 = switch (mode) {
        .mxfp8 => "qs_dequant_mxfp8",
        .mxfp4 => "qs_dequant_mxfp4",
        .nvfp4 => "qs_dequant_nvfp4",
    };
    const pso = try getPso(dev, cache, fn_name);
    const params: QsMxfpDequantParams = .{
        .rows = rows,
        .K = K,
        .out_dtype = out_dt,
        .has_global_scale = if (mode == .nvfp4 and global_scale != null) 1 else 0,
    };
    const elems_per_thread: u32 = if (mode == .mxfp8) 4 else 8;
    const gx: u32 = K / elems_per_thread;
    const gs_t = global_scale orelse w;
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(w, 0);
    try enc.setTensorReadOnly(scales, 1);
    try enc.setTensorReadOnly(gs_t, 2);
    try enc.setTensor(out, 3);
    try enc.setValue(QsMxfpDequantParams, &params, 4);
    try enc.dispatchThreads(.{ gx, rows, 1 }, .{ @min(gx, 256), 1, 1 });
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
    rows: u32,
    K: u32,
) Error!void {
    if (K == 0 or (K % mode.groupSize()) != 0) return Error.InvalidShape;
    if (rows == 0) return;
    const in_dt = try dtypeCode(x.dtype);
    const fn_name: [:0]const u8 = switch (mode) {
        .mxfp8 => "qs_quant_mxfp8",
        .mxfp4 => "qs_quant_mxfp4",
        .nvfp4 => "qs_quant_nvfp4",
    };
    const pso = try getPso(dev, cache, fn_name);
    const params: QsMxfpQuantParams = .{
        .rows = rows,
        .K = K,
        .in_dtype = in_dt,
    };
    const ng: u32 = K / mode.groupSize();
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensor(w_q, 1);
    try enc.setTensor(scales, 2);
    try enc.setValue(QsMxfpQuantParams, &params, 3);
    try enc.dispatchThreads(.{ ng, rows, 1 }, .{ @min(ng, 64), 1, 1 });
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
) Error!void {
    if (K == 0 or (K % mode.groupSize()) != 0) return Error.InvalidShape;
    if (B == 0 or M == 0 or N == 0) return;
    if (x.dtype != y.dtype) return Error.InvalidDType;
    const io_dt = try dtypeCode(x.dtype);
    var grid_m: u32 = M;
    const fn_name: [:0]const u8 = switch (mode) {
        .mxfp8 => switch (M) {
            2 => blk: { grid_m = 1; break :blk "qs_mxfp8_qmv_multi_2"; },
            3 => blk: { grid_m = 1; break :blk "qs_mxfp8_qmv_multi_3"; },
            4 => blk: { grid_m = 1; break :blk "qs_mxfp8_qmv_multi_4"; },
            5 => blk: { grid_m = 1; break :blk "qs_mxfp8_qmv_multi_5"; },
            6 => blk: { grid_m = 1; break :blk "qs_mxfp8_qmv_multi_6"; },
            7 => blk: { grid_m = 1; break :blk "qs_mxfp8_qmv_multi_7"; },
            8 => blk: { grid_m = 1; break :blk "qs_mxfp8_qmv_multi_8"; },
            9 => blk: { grid_m = 1; break :blk "qs_mxfp8_qmv_multi_9"; },
            10 => blk: { grid_m = 1; break :blk "qs_mxfp8_qmv_multi_10"; },
            else => "qs_mxfp8_qmv",
        },
        .mxfp4 => switch (M) {
            2 => blk: { grid_m = 1; break :blk "qs_mxfp4_qmv_multi_2"; },
            3 => blk: { grid_m = 1; break :blk "qs_mxfp4_qmv_multi_3"; },
            4 => blk: { grid_m = 1; break :blk "qs_mxfp4_qmv_multi_4"; },
            5 => blk: { grid_m = 1; break :blk "qs_mxfp4_qmv_multi_5"; },
            6 => blk: { grid_m = 1; break :blk "qs_mxfp4_qmv_multi_6"; },
            7 => blk: { grid_m = 1; break :blk "qs_mxfp4_qmv_multi_7"; },
            8 => blk: { grid_m = 1; break :blk "qs_mxfp4_qmv_multi_8"; },
            else => "qs_mxfp4_qmv",
        },
        .nvfp4 => "qs_nvfp4_qmv",
    };
    const pso = try getPso(dev, cache, fn_name);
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
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(gs_t, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsMxfpQmvParams, &params, 5);
    try enc.dispatchThreadgroups(.{ grid_m, ceilDiv(N, 8), B }, .{ 64, 1, 1 });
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
) Error!void {
    if (K == 0 or (K % mode.groupSize()) != 0) return Error.InvalidShape;
    if (B == 0 or M == 0 or N == 0) return;
    if (!dev.info.supportsNax() or x.dtype != .bfloat16 or y.dtype != .bfloat16) {
        return qmv(dev, cache, enc, mode, x, w, scales, global_scale, y, B, M, N, K);
    }
    var bm: u32 = 64;
    var bn: u32 = 64;
    var tg_threads: u32 = 128;
    const fn_name: [:0]const u8 = switch (mode) {
        .mxfp8 => blk: {
            if (M >= 128 and N >= 64) {
                const t128x64 = @as(u64, B) * @as(u64, ceilDiv(M, 128)) * @as(u64, ceilDiv(N, 64));
                if (t128x64 >= 240) {
                    bm = 128;
                    bn = 64;
                    if ((K % 64) == 0) {
                        tg_threads = 256;
                        break :blk "qs_mxfp8_qmm_nax_128x64_bk64_8sg";
                    }
                    tg_threads = 128;
                    break :blk "qs_mxfp8_qmm_nax_128x64";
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
    const pso = try getPso(dev, cache, fn_name);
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
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(gs_t, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsMxfpQmmNaxParams, &params, 5);
    try enc.dispatchThreadgroups(.{ gx, gy, B }, .{ tg_threads, 1, 1 });
}

/// Auto-dispatched MXFP8 / MXFP4 / NVFP4 quantized matmul:
/// - `M <= 10`: row-invariant `qs_mxfp*_qmv`
/// - `M > 10` + NAX + `bfloat16`: shape-dispatched `qs_mxfp*_qmm_nax*` (64x64, 64x128, or 128x128)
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
) Error!void {
    if (M > 10 and dev.info.supportsNax() and x.dtype == .bfloat16 and y.dtype == .bfloat16) {
        return qmmNax(dev, cache, enc, mode, x, w, scales, global_scale, y, B, M, N, K);
    }
    return qmv(dev, cache, enc, mode, x, w, scales, global_scale, y, B, M, N, K);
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
) Error!void {
    if (params.K == 0 or (params.K % mode.groupSize()) != 0) return Error.InvalidShape;
    if (params.E == 0 or params.lhs_batches == 0) return Error.InvalidShape;
    const total_m = std.math.mul(u32, params.M_batch, params.R) catch return Error.InvalidShape;
    if (total_m == 0 or params.N == 0) return;
    const fn_name: [:0]const u8 = switch (mode) {
        .mxfp4 => "qs_gather_qmm_mxfp4",
        .mxfp8 => "qs_gather_qmm_mxfp8",
        .nvfp4 => "qs_gather_qmm_nvfp4",
    };
    const pso = try getPso(dev, cache, fn_name);
    const lt = lhs_idx orelse x;
    const rt = rhs_idx orelse x;
    const gs_t = global_scale orelse w;
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(lt, 3);
    try enc.setTensorReadOnly(rt, 4);
    try enc.setTensorReadOnly(gs_t, 5);
    try enc.setTensor(y, 6);
    try enc.setValue(QsMxfpGatherQmmParams, &params, 7);
    try enc.dispatchThreadgroups(.{ total_m, ceilDiv(params.N, 8), 1 }, .{ 64, 1, 1 });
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
) Error!void {
    if (B == 0 or M == 0 or N == 0 or K == 0) return;
    if (group_size < 8 or (group_size % 8) != 0 or (K % group_size) != 0) return Error.InvalidShape;
    const pso = try getPso(dev, cache, "qs_affine_qmv_row_inv");
    const params: QsMxfpQmvParams = .{
        .B = B,
        .M = M,
        .N = N,
        .K = K,
        .io_dtype = 1,
        .group_size = group_size,
        .has_global_scale = 0,
    };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w_q, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(biases, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsMxfpQmvParams, &params, 5);
    try enc.dispatchThreadgroups(.{ M, ceilDiv(N, 8), B }, .{ 64, 1, 1 });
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
) Error!void {
    if (M == 0 or N == 0) return;
    if (y.dtype != .float32) return Error.InvalidDType;
    const a_dt = try dtypeCode(a.dtype);
    const b_dt = try dtypeCode(b.dtype);

    if (dev.info.supportsNax()) {
        const fn_name: [:0]const u8 = if (a.dtype == b.dtype) switch (a.dtype) {
            .bfloat16 => "qs_gemm_nt_widen",
            .float16 => "qs_gemm_nt_widen_f16",
            .float32 => "qs_gemm_nt_widen_f32",
            else => return Error.InvalidDType,
        } else "qs_gemm_nt_widen_mixed";
        const pso = try getPso(dev, cache, fn_name);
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
        enc.setPipeline(pso);
        try enc.setTensorReadOnly(a, 0);
        try enc.setTensorReadOnly(b, 1);
        try enc.setTensor(y, 2);
        try enc.setValue(QsGemmNtWidenParams, &params, 3);
        try enc.dispatchThreadgroups(.{ gx, gy, 1 }, .{ 128, 1, 1 });
        return;
    }

    const pso = try getPso(dev, cache, "qs_gemm_nt_widen_fallback");
    const params: QsGemmNtWidenParams = .{
        .M = M,
        .N = N,
        .K = K,
        .kblk = kblk,
        .a_dtype = a_dt,
        .b_dtype = b_dt,
        .swizzle_log = 0,
    };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(b, 1);
    try enc.setTensor(y, 2);
    try enc.setValue(QsGemmNtWidenParams, &params, 3);
    try enc.dispatchThreadgroups(.{ M, ceilDiv(N, 8), 1 }, .{ 64, 1, 1 });
}
