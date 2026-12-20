//! High-level backend-agnostic Zig wrappers over Quicksilver foundation compute kernels.
//! Dispatches through `KernelBundle` (single-owner `quickgroup-ops` on Metal; pluggable CUDA/HIP/RDNA 4).

const std = @import("std");
const op_contract = @import("op_contract");
const kg_ops = @import("quickgroup_ops");
const kg_nax = @import("quickgroup_nax");
const types = @import("types.zig");
const device = @import("device.zig");
const encoder = @import("encoder.zig");
const mlx_nax_qmm = @import("mlx_nax_qmm.zig");
const mlx_nax_gemm = @import("mlx_nax_gemm.zig");
const mlx_nax_sdpa = @import("mlx_nax_sdpa.zig");
const Error = types.Error;
const Tensor = types.Tensor;
const Device = device.Device;
const Pipeline = device.Pipeline;
const PipelineCache = device.PipelineCache;
const Encoder = encoder.Encoder;
const KernelBundle = device.KernelBundle;

pub const CUDA_RMS_NORM = @embedFile("cuda/rmsnorm.cu");
pub const NAX_OPS_MSL = kg_nax.NAX_OPS_MSL;

const QsEmbedParams = extern struct {
    M: u32,
    H: u32,
    V: u32,
    tile_copies: u32,
};

const QsTakeAxisVec16Params = extern struct {
    M: u32,
    inner_v16: u32,
    V: u32,
    idx_is_u32: u32,
};

const QsRmsNormParams = extern struct {
    M: u32,
    H: u32,
    eps: f32,
    has_weight: u32,
};

const QsGemmParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    swizzle_log: u32 = 0,
};

const QsMlxDotParams = extern struct {
    K: i32,
    _pad: i32 = 0,
};

const QsMlxGemvWideParams = extern struct {
    M: i32,
    N: i32,
    K: i32,
    mat_ld: i32,
    vec_ld: i32,
    _pad: i32 = 0,
    vec_batch_stride: i64 = 0,
    mat_batch_stride: i64 = 0,
    out_batch_stride: i64 = 0,
};

const QsMlxGemvParams = extern struct {
    in_vec_size: i32,
    out_vec_size: i32,
    mat_ld: i32,
    _pad: i32 = 0,
    vec_batch_stride: i64 = 0,
    mat_batch_stride: i64 = 0,
    out_batch_stride: i64 = 0,
};

comptime {
    if (@sizeOf(QsMlxDotParams) != 8) @compileError("QsMlxDotParams ABI size mismatch");
    if (@sizeOf(QsMlxGemvWideParams) != 48) @compileError("QsMlxGemvWideParams ABI size mismatch");
    if (@offsetOf(QsMlxGemvWideParams, "vec_batch_stride") != 24) @compileError("QsMlxGemvWideParams alignment mismatch");
    if (@sizeOf(QsMlxGemvParams) != 40) @compileError("QsMlxGemvParams ABI size mismatch");
    if (@offsetOf(QsMlxGemvParams, "vec_batch_stride") != 16) @compileError("QsMlxGemvParams alignment mismatch");
}

const QsSliceCopyParams = extern struct {
    B: u32,
    Q: u32,
    q_start: u32,
    E_d: u32,
    H: u32,
    _pad: u32 = 0,
};

const QsConcatParams = extern struct {
    outer: u32,
    a_dim: u32,
    b_dim: u32,
    inner: u32,
};

const QsElemParams = extern struct {
    count: u32,
    op: u32,
    val_f: f32,
    val_u: u32,
};

const QsTileParams = extern struct {
    outer: u32,
    inner: u32,
    reps: u32,
    _pad: u32 = 0,
};

const QsStridedCopyParams = extern struct {
    total: u32,
    ndim: u32,
    shape: [8]i32,
    strides: [8]i64,
};

const QsSdpaParams = extern struct {
    B: u32,
    HQ: u32,
    HKV: u32,
    SQ: u32,
    SK: u32,
    D: u32,
    causal_offset: u32,
    is_causal: u32,
    scale: f32,
    n_splits: u32 = 1,
    k_sb: u64 = 0,
    k_sh: u64 = 0,
    k_ss: u64 = 0,
    v_sb: u64 = 0,
    v_sh: u64 = 0,
    v_ss: u64 = 0,
};

const QsRopeParams = extern struct {
    B: u32,
    H: u32,
    S: u32,
    D: u32,
    dims: u32,
    traditional: u32,
    static_offset: i32,
    offset_stride_b: u32,
    scale: f32,
    inv_freq_scale: f32,
    log2_base: f32 = 0.0,
    _pad1: u32 = 0,
    x_sb: u64,
    x_sh: u64,
    x_ss: u64,
};

pub const ReduceOp = enum(u32) {
    sum = 0,
    mean = 1,
    max = 2,
    min = 3,
    logsumexp = 4,
};

const QsReduceParams = extern struct {
    outer: u32,
    reduce_len: u32,
    inner: u32,
    op: u32,
};

const QsSliceUpdateParams = extern struct {
    total: u32,
    ndim: u32,
    inner_len: u32,
    outer_rows: u32,
    upd_shape: [8]i32,
    starts: [8]i32,
    upd_strides: [8]i64,
    dst_strides: [8]i64,
};

const QsKvAppendParams = extern struct {
    B: u32,
    HKV: u32,
    S_new: u32,
    D: u32,
    step: u32,
    _pad: u32 = 0,
    src_sb: u64,
    src_sh: u64,
    src_ss: u64,
    dst_sb: u64,
    dst_sh: u64,
    dst_ss: u64,
};

const QsConcatPlaceParams = extern struct {
    outer: u32,
    src_dim: u32,
    dst_dim: u32,
    dst_off: u32,
    inner: u32,
    _pad: u32 = 0,
};

const QsCopyStrided2dParams = extern struct {
    rows: u32,
    cols_v4: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    src_row_stride: i64,
};

const QsTransposeTiledU16Params = extern struct {
    B: u32,
    R: u32,
    C: u32,
    _pad0: u32 = 0,
    stride_b: i64,
    stride_c: i64,
};

const QsCopyStrided2dGenParams = extern struct {
    rows: u32,
    cols: u32,
    stride0: i64,
    stride1: i64,
};

const QsCopyStrided3dGenParams = extern struct {
    d0: u32,
    d1: u32,
    d2: u32,
    _pad0: u32 = 0,
    stride0: i64,
    stride1: i64,
    stride2: i64,
};

fn getGroupOpsCopyPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    const bundle: KernelBundle = .{
        .fn_name_z = fn_name_z,
        .msl_source = kg_ops.COPY_MSL,
        .math_mode = .precise,
    };
    return cache.getOrCompileBundle(dev, bundle);
}

fn getGroupOpsLayoutPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    const bundle: KernelBundle = .{
        .fn_name_z = fn_name_z,
        .msl_source = kg_ops.LAYOUT_MSL,
        .math_mode = .precise,
    };
    return cache.getOrCompileBundle(dev, bundle);
}

fn getGroupOpsNormReducePso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    const bundle: KernelBundle = .{
        .fn_name_z = fn_name_z,
        .msl_source = kg_ops.NORM_REDUCE_MSL,
        .math_mode = .precise,
    };
    return cache.getOrCompileBundle(dev, bundle);
}

fn getGroupOpsMatmulMlxPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    const bundle: KernelBundle = .{
        .fn_name_z = fn_name_z,
        .msl_source = kg_ops.MATMUL_MLX_MSL,
        .math_mode = .precise,
    };
    return cache.getOrCompileBundle(dev, bundle);
}

fn getGroupOpsMatmulFastPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    const bundle: KernelBundle = .{
        .fn_name_z = fn_name_z,
        .msl_source = kg_ops.MATMUL_MSL,
        .math_mode = if (types.isMlxMathOrder()) .precise else .fast,
    };
    return cache.getOrCompileBundle(dev, bundle);
}

fn getGroupOpsSdpaPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    const bundle: KernelBundle = .{
        .fn_name_z = fn_name_z,
        .msl_source = kg_ops.SDPA_MSL,
        .math_mode = .precise,
    };
    return cache.getOrCompileBundle(dev, bundle);
}

fn getNaxOpPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    const bundle: KernelBundle = .{
        .fn_name_z = fn_name_z,
        .msl_source = NAX_OPS_MSL,
        .math_mode = if (types.isMlxMathOrder()) .precise else .fast,
    };
    return cache.getOrCompileBundle(dev, bundle);
}

const ceilDiv = types.ceilDiv;

/// Embedding gather (`table [V, H]`, `ids [M] i32` -> `out [M, tile_copies * H]`).
pub fn embedTakeTile(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    table: Tensor,
    ids: Tensor,
    out: Tensor,
    tile_copies: u32,
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    if (table.ndim != 2 or tile_copies == 0) return Error.InvalidShape;
    if (ids.dtype != .int32 or out.dtype != table.dtype) return Error.InvalidDType;
    const V: u32 = std.math.cast(u32, table.shape[0]) orelse return Error.InvalidShape;
    const H: u32 = std.math.cast(u32, table.shape[1]) orelse return Error.InvalidShape;
    const M: u32 = std.math.cast(u32, ids.elemCount()) orelse return Error.InvalidShape;
    if (V == 0) return Error.InvalidShape;
    if (M == 0 or H == 0) return;
    const expected_out = std.math.mul(usize, @as(usize, M), std.math.mul(usize, @as(usize, tile_copies), @as(usize, H)) catch return Error.InvalidShape) catch return Error.InvalidShape;
    if (out.elemCount() < expected_out) return Error.InvalidShape;

    const params: QsEmbedParams = .{ .M = M, .H = H, .V = V, .tile_copies = tile_copies };
    switch (table.dtype) {
        .bfloat16 => {
            if (tile_copies == 1 and H >= 16 and (H & 15) == 0 and
                table.isRowContiguous() and ids.isRowContiguous() and out.isRowContiguous() and
                table.mtl_buf != null and out.mtl_buf != null)
            {
                return takeAxisVec16Bf16(dev, cache, enc, table, ids, out);
            }
            const pso = try getGroupOpsCopyPso(dev, cache, "qs_embed_take_bf16");
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(table, 0);
            try enc.setTensorReadOnly(ids, 1);
            try enc.setTensor(out, 2);
            try enc.setValue(QsEmbedParams, &params, 3);
            const h_vecs = ceilDiv(H, 8);
            try enc.launchThreads(ticket, .{ h_vecs, M, 1 }, .{ @min(h_vecs, 256), 1, 1 });
        },
        .float32 => {
            const pso = try getGroupOpsCopyPso(dev, cache, "qs_embed_take_f32");
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(table, 0);
            try enc.setTensorReadOnly(ids, 1);
            try enc.setTensor(out, 2);
            try enc.setValue(QsEmbedParams, &params, 3);
            try enc.launchThreads(ticket, .{ H, M, 1 }, .{ @min(H, 256), 1, 1 });
        },
        else => return Error.InvalidDType,
    }
}

/// Vectorized axis-0 row gather for contiguous BF16 tables when inner row bytes is a multiple
/// of 32 bytes (16 BF16s = 2 x uint4 per thread). Supports `table.ndim >= 2` (e.g. embedding
/// `[V, 2048]` and multi-dim PLE `[V, L, D]`) and both `int32` and `uint32` indices.
pub fn takeAxisVec16Bf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    table: Tensor,
    ids: Tensor,
    out: Tensor,
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    if (table.ndim < 2) return Error.InvalidShape;
    if (table.dtype != .bfloat16 or out.dtype != .bfloat16) return Error.InvalidDType;
    if (ids.dtype != .int32 and ids.dtype != .uint32) return Error.InvalidDType;
    if (!table.isRowContiguous() or !ids.isRowContiguous() or !out.isRowContiguous()) return Error.InvalidShape;

    const V: u32 = std.math.cast(u32, table.shape[0]) orelse return Error.InvalidShape;
    if (V == 0) return Error.InvalidShape;
    var inner_elems: usize = 1;
    for (1..table.ndim) |d| {
        inner_elems = std.math.mul(usize, inner_elems, @intCast(table.shape[d])) catch return Error.InvalidShape;
    }
    if (inner_elems == 0 or (inner_elems & 15) != 0) return Error.InvalidShape;
    const inner_v16: u32 = std.math.cast(u32, inner_elems >> 4) orelse return Error.InvalidShape;
    const M: u32 = std.math.cast(u32, ids.elemCount()) orelse return Error.InvalidShape;
    if (M == 0) return;

    const expected_out = std.math.mul(usize, @as(usize, M), inner_elems) catch return Error.InvalidShape;
    if (out.elemCount() < expected_out) return Error.InvalidShape;

    const params: QsTakeAxisVec16Params = .{
        .M = M,
        .inner_v16 = inner_v16,
        .V = V,
        .idx_is_u32 = if (ids.dtype == .uint32) 1 else 0,
    };
    const pso = try getGroupOpsCopyPso(dev, cache, "qs_take_axis_vec16_bf16");
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(table, 0);
    try enc.setTensorReadOnly(ids, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsTakeAxisVec16Params, &params, 3);
    const tg_x = @min(inner_v16, 256);
    const tg_y = @min(M, 256 / tg_x);
    try enc.launchThreads(ticket, .{ inner_v16, M, 1 }, .{ tg_x, tg_y, 1 });
}

pub fn embedTake(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    table: Tensor,
    ids: Tensor,
    out: Tensor,
) Error!void {
    return embedTakeTile(dev, cache, enc, table, ids, out, 1);
}

/// Deterministic RMSNorm over last dimension (`x [..., M, H]`, optional `weight [H]` -> `out`).
pub fn rmsNorm(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    weight: ?Tensor,
    out: Tensor,
    eps: f32,
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    if (x.ndim == 0) return Error.InvalidShape;
    if (out.dtype != x.dtype) return Error.InvalidDType;
    const H: u32 = @intCast(x.shape[x.ndim - 1]);
    if (H == 0) return Error.InvalidShape;
    if (weight) |w| {
        if (w.dtype != x.dtype) return Error.InvalidDType;
        if (w.elemCount() < H) return Error.InvalidShape;
    }
    const M: u32 = @intCast(x.elemCount() / H);
    if (out.elemCount() < x.elemCount()) return Error.InvalidShape;
    if (M == 0) return;

    const params: QsRmsNormParams = .{
        .M = M,
        .H = H,
        .eps = eps,
        .has_weight = if (weight != null) 1 else 0,
    };
    const use_mlx = types.isMlxMathOrder();
    const fn_name: [:0]const u8 = switch (x.dtype) {
        .bfloat16 => if (use_mlx) "qs_rms_norm_mlx_bf16" else "qs_rms_norm_bf16",
        .float32 => if (use_mlx) "qs_rms_norm_mlx_f32" else "qs_rms_norm_f32",
        else => return Error.InvalidDType,
    };
    const cuda = dev.vt.kind == .cuda;
    const cuda_threads = if (cuda) blk: {
        comptime std.debug.assert(@sizeOf(QsRmsNormParams) == 16);
        if (use_mlx) return Error.UnsupportedOperation;
        // CUDA takes device pointers, never inline host bytes (even if pointer-sized).
        for ([_]Tensor{ x, weight orelse x, out }) |t| {
            if (t.mtl_buf == null or !t.isRowContiguous()) return Error.UnsupportedOperation;
            if (t.byte_offset % t.dtype.byteSize() != 0) return Error.InvalidShape;
        }
        const formula = if (std.c.getenv("QPK_SETTING_CUDA_RMS_THREADS")) |p| std.mem.span(p) else null;
        break :blk try @import("cuda/tuning.zig").threads(dev.info.name(), H, formula);
    } else 0;
    if (cuda and std.c.getenv("QS_TRACE_CUDA") != null) {
        std.debug.print("CUDA {s} {s} width={d} threads={d}\n", .{ dev.info.name(), fn_name, H, cuda_threads });
    }
    const pso = if (cuda) try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fn_name,
        .cuda_source = CUDA_RMS_NORM,
        .math_mode = .precise,
    }) else try getGroupOpsNormReducePso(dev, cache, fn_name);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(weight orelse x, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsRmsNormParams, &params, 3);
    const tg_x: u32 = if (cuda) cuda_threads else if (use_mlx) blk: {
        const needed = ceilDiv(H, 4);
        const simd_rounded = ceilDiv(needed, 32) * 32;
        break :blk @min(@max(simd_rounded, 32), 1024);
    } else 256;
    try enc.launchThreadgroups(ticket, .{ M, 1, 1 }, .{ tg_x, 1, 1 });
}

pub const BF16_DOT_KERNELS = [_][:0]const u8{
    "qs_bf16_mlx_dot_product_bf16",
};

pub const BF16_GEMV_WIDE_KERNELS = [_][:0]const u8{
    "qs_bf16_mlx_gemv_wide_nv2_kl32_bf16",
    "qs_bf16_mlx_gemv_wide_nv3_kl32_bf16",
    "qs_bf16_mlx_gemv_wide_nv4_kl32_bf16",
    "qs_bf16_mlx_gemv_wide_nv5_kl32_bf16",
    "qs_bf16_mlx_gemv_wide_nv3_kl16_bf16",
    "qs_bf16_mlx_gemv_wide_nv4_kl16_bf16",
    "qs_bf16_mlx_gemv_wide_nv5_kl16_bf16",
};

pub const BF16_GEMV_NO_TRANS_KERNELS = [_][:0]const u8{
    "qs_bf16_mlx_gemv_bm1_bn1_sm8_sn4_tm1_tn4",
    "qs_bf16_mlx_gemv_bm1_bn1_sm8_sn4_tm4_tn4",
    "qs_bf16_mlx_gemv_bm1_bn8_sm1_sn32_tm1_tn4",
    "qs_bf16_mlx_gemv_bm1_bn8_sm1_sn32_tm4_tn4",
    "qs_bf16_mlx_gemv_bm8_bn1_sm1_sn32_tm4_tn4",
    "qs_bf16_mlx_gemv_bm4_bn1_sm1_sn32_tm4_tn4",
};

pub const BF16_GEMV_TRANS_KERNELS = [_][:0]const u8{
    "qs_bf16_mlx_gemv_t_bm4_bn2_sm8_sn4_tm4_tn4",
    "qs_bf16_mlx_gemv_t_bm1_bn8_sm8_sn4_tm4_tn4",
    "qs_bf16_mlx_gemv_t_bm1_bn16_sm4_sn8_tm4_tn4",
    "qs_bf16_mlx_gemv_t_bm1_bn16_sm8_sn4_tm4_tn4",
    "qs_bf16_mlx_gemv_t_bm1_bn4_sm8_sn4_tm4_tn4",
    "qs_bf16_mlx_gemv_t_bm1_bn2_sm8_sn4_tm4_tn1",
    "qs_bf16_mlx_gemv_t_bm1_bn2_sm8_sn4_tm4_tn4",
};

pub const BF16_GEMM_NT_ALL_KERNELS = BF16_DOT_KERNELS ++
    BF16_GEMV_WIDE_KERNELS ++
    BF16_GEMV_NO_TRANS_KERNELS ++
    mlx_nax_gemm.THIN_AND_FUSED_KERNEL_NAMES ++
    [_][:0]const u8{
        "qs_bf16_mlx_gemv_nt_m1_bf16",
        "qs_bf16_gemm_nt_nax",
        "qs_bf16_gemm_nt_small_n_bm8",
        "qs_bf16_gemm_nt_bm8",
        "qs_bf16_gemm_nt",
    };

pub const BF16_GEMM_NN_ALL_KERNELS = BF16_DOT_KERNELS ++
    BF16_GEMV_NO_TRANS_KERNELS ++
    BF16_GEMV_TRANS_KERNELS ++
    mlx_nax_gemm.THIN_AND_FUSED_KERNEL_NAMES ++
    [_][:0]const u8{
        "qs_bf16_mlx_gemv_nn_bf16",
        "qs_bf16_gemv_n1",
        "qs_bf16_gemm_nn_nax",
        "qs_bf16_gemm_nn_tiled",
        "qs_bf16_gemm_nn_small_n_bm8",
        "qs_bf16_gemm_nn_bm8",
        "qs_bf16_gemm_nn",
    };

pub const Q4_G64_GEMM_ALL_KERNELS = mlx_nax_qmm.Q4_ALL_MLX_KERNELS ++
    [_][:0]const u8{
        "qs_q4_g64_gemm_nax_bf16",
        "qs_q4_g64_gemm_nax_smallm_bf16",
        "qs_q4_g64_gemm_bm8_bf16",
        "qs_q4_g64_gemm_bm4_bf16",
        "qs_q4_g64_gemm_bf16",
    };

fn hasUnitVecInnerStride(f: op_contract.ArgFacts) bool {
    if (f.ndim == 0) return true;
    if (f.ndim == 1) return f.shape[0] <= 1 or f.strides[0] == 1;
    if (f.shape[f.ndim - 1] > 1) return f.strides[f.ndim - 1] == 1;
    if (f.shape[f.ndim - 2] > 1) return f.strides[f.ndim - 2] == 1;
    return true;
}

fn hasUnitMatInnerStride(f: op_contract.ArgFacts) bool {
    if (f.ndim == 0) return true;
    if (f.ndim == 1) return f.shape[0] <= 1 or f.strides[0] == 1;
    if (f.shape[f.ndim - 1] <= 1 and f.shape[f.ndim - 2] <= 1) return true;
    return f.strides[f.ndim - 1] == 1 or f.strides[f.ndim - 2] == 1;
}

pub const Bf16DotArg = enum(u8) {
    a = 0,
    b = 1,
    out = 2,
};

pub const Bf16DotRoute = enum(u8) {
    metal = 0,
};

pub const Bf16DotDims = struct {
    K: u32,
};

fn bf16DotProductMlxDims(
    _: *const op_contract.Facts(Bf16DotArg),
    K: u32,
) op_contract.Error!op_contract.Need(Bf16DotArg, Bf16DotDims) {
    if (K == 0 or K > std.math.maxInt(i32)) return error.InvalidShape;
    return .{
        .dims = .{ .K = K },
        .elems = .init(.{
            .a = K,
            .b = K,
            .out = 1,
        }),
    };
}

pub const bf16_dot_product_mlx_contract: op_contract.OpContract(
    Bf16DotArg,
    Bf16DotRoute,
    u32,
    Bf16DotDims,
) = .{
    .args = .init(.{
        .a = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .b = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(Bf16DotArg.a),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(Bf16DotArg.a),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &BF16_DOT_KERNELS,
    }),
    .dims = bf16DotProductMlxDims,
};

fn bf16DotProductMlxRoute(dev: Device) Error!Bf16DotRoute {
    return switch (dev.vt.kind) {
        .metal => .metal,
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchBf16DotProductMlxMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    v: op_contract.Validated(Bf16DotRoute, Bf16DotDims),
) Error!void {
    const ticket = v.ticket();
    const pso = try getGroupOpsMatmulMlxPso(dev, cache, "qs_bf16_mlx_dot_product_bf16");
    const params: QsMlxDotParams = .{ .K = @intCast(v.dims.K) };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(b, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsMlxDotParams, &params, 3);
    try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 512, 1, 1 });
}

/// Exact Stock MLX 0.33.0 BF16 dot product (`matmul.cpp:1146-1192`, `dot.h:14-68`)
/// for `M == 1, N == 1, batch == 1` (`[1, K] @ [K, 1] -> [1, 1]`).
pub fn bf16DotProductMlx(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    K: u32,
) Error!void {
    const r = try bf16DotProductMlxRoute(dev);
    const facts: op_contract.Facts(Bf16DotArg) = .init(.{
        .a = a.facts(),
        .b = b.facts(),
        .out = out.facts(),
    });
    const v = try op_contract.validate(&bf16_dot_product_mlx_contract, r, &facts, K);
    switch (v.route) {
        .metal => try dispatchBf16DotProductMlxMetal(dev, cache, enc, a, b, out, v),
    }
}

/// Exact Stock MLX `gemv_wide_config` (`matmul.cpp:1413-1468`) eligibility predicate for BF16 NT matmuls.
pub fn canUseBf16GemvWideMlx(
    M: u32,
    N: u32,
    K: u32,
    a_byte_offset: usize,
    b_byte_offset: usize,
    a_ld: u32,
    b_ld: u32,
    a_batch_stride: i64,
    b_batch_stride: i64,
) bool {
    if (M < 2 or M > 15 or N <= 1 or K == 0 or (K % 4) != 0) return false;
    if ((a_byte_offset & 7) != 0 or (b_byte_offset & 7) != 0) return false;
    if ((a_ld & 3) != 0 or (b_ld & 3) != 0) return false;
    if (@rem(a_batch_stride, 4) != 0 or @rem(b_batch_stride, 4) != 0) return false;
    return true;
}

pub const Bf16GemvWideArg = enum(u8) {
    a = 0,
    b = 1,
    out = 2,
};

pub const Bf16GemvWideRoute = enum(u8) {
    metal = 0,
};

pub const Bf16GemvWideScalars = struct {
    batch: u32,
    M: u32,
    N: u32,
    K: u32,
    a_ld: u32,
    b_ld: u32,
    a_batch_stride: i64,
    b_batch_stride: i64,
    out_batch_stride: i64,
};

pub const Bf16GemvWideDims = struct {
    batch: u32,
    M: u32,
    N: u32,
    K: u32,
    a_ld: u32,
    b_ld: u32,
};

fn bf16GemvWideBatchedMlxDims(
    facts: *const op_contract.Facts(Bf16GemvWideArg),
    s: Bf16GemvWideScalars,
) op_contract.Error!op_contract.Need(Bf16GemvWideArg, Bf16GemvWideDims) {
    const af = facts.get(.a) orelse return error.InvalidShape;
    const bf = facts.get(.b) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    if (s.batch == 0) {
        return .{
            .dims = .{ .batch = 0, .M = s.M, .N = s.N, .K = s.K, .a_ld = s.a_ld, .b_ld = s.b_ld },
            .elems = .init(.{ .a = 0, .b = 0, .out = 0 }),
        };
    }
    if (!canUseBf16GemvWideMlx(
        s.M,
        s.N,
        s.K,
        op_contract.byteOffset(af),
        op_contract.byteOffset(bf),
        s.a_ld,
        s.b_ld,
        s.a_batch_stride,
        s.b_batch_stride,
    )) {
        return error.InvalidShape;
    }
    if (s.M > std.math.maxInt(i32) or s.N > std.math.maxInt(i32) or s.K > std.math.maxInt(i32) or
        s.a_ld > std.math.maxInt(i32) or s.b_ld > std.math.maxInt(i32))
    {
        return error.InvalidShape;
    }
    if (s.a_ld < s.K or s.b_ld < s.K) return error.InvalidShape;
    if (!hasUnitVecInnerStride(af) or !hasUnitMatInnerStride(bf) or !hasUnitVecInnerStride(of)) {
        return error.InvalidShape;
    }

    try op_contract.checkStridedAccess(af, s.batch, s.M, s.K, s.a_ld, s.a_batch_stride);
    try op_contract.checkStridedAccess(bf, s.batch, s.N, s.K, s.b_ld, s.b_batch_stride);
    try op_contract.checkStridedAccess(of, s.batch, s.M, s.N, s.N, s.out_batch_stride);

    return .{
        .dims = .{ .batch = s.batch, .M = s.M, .N = s.N, .K = s.K, .a_ld = s.a_ld, .b_ld = s.b_ld },
        .elems = .init(.{
            .a = try op_contract.checkedMulU64(s.M, s.K),
            .b = try op_contract.checkedMulU64(s.N, s.K),
            .out = try op_contract.checkedMulU64(s.M, s.N),
        }),
    };
}

pub const bf16_gemv_wide_batched_mlx_contract: op_contract.OpContract(
    Bf16GemvWideArg,
    Bf16GemvWideRoute,
    Bf16GemvWideScalars,
    Bf16GemvWideDims,
) = .{
    .args = .init(.{
        .a = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .strided }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .b = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(Bf16GemvWideArg.a),
            .layout = .init(.{ .metal = .strided }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(Bf16GemvWideArg.a),
            .layout = .init(.{ .metal = .strided }),
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &BF16_GEMV_WIDE_KERNELS,
    }),
    .dims = bf16GemvWideBatchedMlxDims,
};

fn bf16GemvWideBatchedMlxRoute(dev: Device) Error!Bf16GemvWideRoute {
    return switch (dev.vt.kind) {
        .metal => .metal,
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchBf16GemvWideBatchedMlxMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    a_batch_stride: i64,
    b_batch_stride: i64,
    out_batch_stride: i64,
    v: op_contract.Validated(Bf16GemvWideRoute, Bf16GemvWideDims),
) Error!void {
    if (v.dims.batch == 0) return;
    const M = v.dims.M;
    const N = v.dims.N;
    const K = v.dims.K;
    const passes: u32 = ceilDiv(M, 5);
    const vecs_per_tg: u32 = ceilDiv(M, passes);
    const vocab_wide = N >= 65536;
    const full_simd = (passes == 1) or (N <= 64);
    const k_lanes: u32 = if (full_simd) 32 else 16;
    const grid_x: u32 = if (vocab_wide) 1 else passes;

    const fn_name: [:0]const u8 = if (k_lanes == 32) switch (vecs_per_tg) {
        2 => "qs_bf16_mlx_gemv_wide_nv2_kl32_bf16",
        3 => "qs_bf16_mlx_gemv_wide_nv3_kl32_bf16",
        4 => "qs_bf16_mlx_gemv_wide_nv4_kl32_bf16",
        else => "qs_bf16_mlx_gemv_wide_nv5_kl32_bf16",
    } else switch (vecs_per_tg) {
        // `k_lanes == 16` requires `passes >= 2` (`M >= 6`), where `ceilDiv(M, passes) >= 3` always.
        3 => "qs_bf16_mlx_gemv_wide_nv3_kl16_bf16",
        4 => "qs_bf16_mlx_gemv_wide_nv4_kl16_bf16",
        else => "qs_bf16_mlx_gemv_wide_nv5_kl16_bf16",
    };

    const ticket = v.ticket();
    const pso = try getGroupOpsMatmulMlxPso(dev, cache, fn_name);
    const params: QsMlxGemvWideParams = .{
        .M = @intCast(M),
        .N = @intCast(N),
        .K = @intCast(K),
        .mat_ld = @intCast(v.dims.b_ld),
        .vec_ld = @intCast(v.dims.a_ld),
        .vec_batch_stride = a_batch_stride,
        .mat_batch_stride = b_batch_stride,
        .out_batch_stride = out_batch_stride,
    };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(b, 0);
    try enc.setTensorReadOnly(a, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsMlxGemvWideParams, &params, 3);
    try enc.launchThreadgroups(ticket, .{ grid_x, ceilDiv(N, 4), v.dims.batch }, .{ 32, k_lanes / 8, 1 });
}

/// Exact Stock MLX 0.33.0 BF16 `gemv_wide` (`matmul.cpp:1470-1559`, `gemv.h:782-965`)
/// with full batching support (`out[b, M, N] = a[b, M, K] @ b[b, N, K]^T`, `2 <= M <= 15, N > 1, K % 4 == 0`).
pub fn bf16GemvWideBatchedMlx(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    batch: u32,
    M: u32,
    N: u32,
    K: u32,
    a_ld: u32,
    b_ld: u32,
    a_batch_stride: i64,
    b_batch_stride: i64,
    out_batch_stride: i64,
) Error!void {
    const r = try bf16GemvWideBatchedMlxRoute(dev);
    const facts: op_contract.Facts(Bf16GemvWideArg) = .init(.{
        .a = a.facts(),
        .b = b.facts(),
        .out = out.facts(),
    });
    const scalars: Bf16GemvWideScalars = .{
        .batch = batch,
        .M = M,
        .N = N,
        .K = K,
        .a_ld = a_ld,
        .b_ld = b_ld,
        .a_batch_stride = a_batch_stride,
        .b_batch_stride = b_batch_stride,
        .out_batch_stride = out_batch_stride,
    };
    const v = try op_contract.validate(&bf16_gemv_wide_batched_mlx_contract, r, &facts, scalars);
    switch (v.route) {
        .metal => try dispatchBf16GemvWideBatchedMlxMetal(
            dev,
            cache,
            enc,
            a,
            b,
            out,
            a_batch_stride,
            b_batch_stride,
            out_batch_stride,
            v,
        ),
    }
}

pub const Bf16GemvArg = enum(u8) {
    mat = 0,
    vec = 1,
    out = 2,
};

pub const Bf16GemvRoute = enum(u8) {
    metal_no_trans = 0,
    metal_trans = 1,
};

pub const Bf16GemvScalars = struct {
    batch: u32,
    in_vec_size: u32,
    out_vec_size: u32,
    mat_ld: u32,
    vec_batch_stride: i64,
    mat_batch_stride: i64,
    out_batch_stride: i64,
    transpose_mat: bool,
};

pub const Bf16GemvDims = struct {
    batch: u32,
    in_vec_size: u32,
    out_vec_size: u32,
    mat_ld: u32,
};

fn bf16GemvMlxDims(
    facts: *const op_contract.Facts(Bf16GemvArg),
    s: Bf16GemvScalars,
) op_contract.Error!op_contract.Need(Bf16GemvArg, Bf16GemvDims) {
    const mf = facts.get(.mat) orelse return error.InvalidShape;
    const vf = facts.get(.vec) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    if (s.batch == 0 or s.out_vec_size == 0) {
        return .{
            .dims = .{ .batch = s.batch, .in_vec_size = s.in_vec_size, .out_vec_size = s.out_vec_size, .mat_ld = s.mat_ld },
            .elems = .init(.{ .mat = 0, .vec = 0, .out = 0 }),
        };
    }
    if (s.in_vec_size == 0 or s.mat_ld == 0 or
        s.in_vec_size > std.math.maxInt(i32) or s.out_vec_size > std.math.maxInt(i32) or s.mat_ld > std.math.maxInt(i32))
    {
        return error.InvalidShape;
    }

    const mat_rows: u32 = if (s.transpose_mat) s.in_vec_size else s.out_vec_size;
    const mat_cols: u32 = if (s.transpose_mat) s.out_vec_size else s.in_vec_size;
    if (mat_rows > 1 and s.mat_ld < mat_cols) return error.InvalidShape;

    if (!hasUnitMatInnerStride(mf) or !hasUnitVecInnerStride(vf) or !hasUnitVecInnerStride(of)) {
        return error.InvalidShape;
    }

    try op_contract.checkStridedAccess(mf, s.batch, mat_rows, mat_cols, s.mat_ld, s.mat_batch_stride);
    try op_contract.checkStridedAccess(vf, s.batch, 1, s.in_vec_size, s.in_vec_size, s.vec_batch_stride);
    try op_contract.checkStridedAccess(of, s.batch, 1, s.out_vec_size, s.out_vec_size, s.out_batch_stride);

    return .{
        .dims = .{
            .batch = s.batch,
            .in_vec_size = s.in_vec_size,
            .out_vec_size = s.out_vec_size,
            .mat_ld = s.mat_ld,
        },
        .elems = .init(.{
            .mat = try op_contract.checkedMulU64(mat_rows, mat_cols),
            .vec = s.in_vec_size,
            .out = s.out_vec_size,
        }),
    };
}

pub const bf16_gemv_mlx_contract: op_contract.OpContract(
    Bf16GemvArg,
    Bf16GemvRoute,
    Bf16GemvScalars,
    Bf16GemvDims,
) = .{
    .args = .init(.{
        .mat = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal_no_trans = .strided, .metal_trans = .strided }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .vec = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(Bf16GemvArg.mat),
            .layout = .init(.{ .metal_no_trans = .strided, .metal_trans = .strided }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(Bf16GemvArg.mat),
            .layout = .init(.{ .metal_no_trans = .strided, .metal_trans = .strided }),
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal_no_trans = &BF16_GEMV_NO_TRANS_KERNELS,
        .metal_trans = &BF16_GEMV_TRANS_KERNELS,
    }),
    .dims = bf16GemvMlxDims,
};

fn bf16GemvMlxRoute(dev: Device, transpose_mat: bool) Error!Bf16GemvRoute {
    return switch (dev.vt.kind) {
        .metal => if (transpose_mat) .metal_trans else .metal_no_trans,
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchBf16GemvMlxMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    mat: Tensor,
    vec: Tensor,
    out: Tensor,
    vec_batch_stride: i64,
    mat_batch_stride: i64,
    out_batch_stride: i64,
    v: op_contract.Validated(Bf16GemvRoute, Bf16GemvDims),
) Error!void {
    const batch = v.dims.batch;
    const in_vec_size = v.dims.in_vec_size;
    const out_vec_size = v.dims.out_vec_size;
    const mat_ld = v.dims.mat_ld;
    if (batch == 0 or out_vec_size == 0) return;

    var bm: u32 = 1;
    var bn: u32 = 1;
    var n_out_per_tgp: u32 = 1;
    var fn_name: [:0]const u8 = undefined;

    switch (v.route) {
        .metal_trans => {
            const tn: u32 = if (out_vec_size < 4) 1 else 4;
            const large_mat = (in_vec_size >= 8192) and (out_vec_size >= 2048);
            const sg_step: u32 = (if (large_mat) @as(u32, 8) else @as(u32, 4)) * tn;
            const n_simdgroups: u64 = @as(u64, batch) * @as(u64, ceilDiv(out_vec_size, sg_step));
            const few_simdgroups = (tn == 4) and (in_vec_size >= 256) and (n_simdgroups < 128);

            const sn: u32 = if (large_mat and !few_simdgroups) 8 else 4;
            if (few_simdgroups and out_vec_size < 1024) {
                bm = 4;
                bn = 2;
                fn_name = "qs_bf16_mlx_gemv_t_bm4_bn2_sm8_sn4_tm4_tn4";
            } else if (few_simdgroups and large_mat) {
                bm = 1;
                bn = 8;
                fn_name = "qs_bf16_mlx_gemv_t_bm1_bn8_sm8_sn4_tm4_tn4";
            } else if (out_vec_size >= 2048) {
                bm = 1;
                bn = 16;
                fn_name = if (sn == 8)
                    "qs_bf16_mlx_gemv_t_bm1_bn16_sm4_sn8_tm4_tn4"
                else
                    "qs_bf16_mlx_gemv_t_bm1_bn16_sm8_sn4_tm4_tn4";
            } else if (out_vec_size >= 512) {
                bm = 1;
                bn = 4;
                fn_name = "qs_bf16_mlx_gemv_t_bm1_bn4_sm8_sn4_tm4_tn4";
            } else {
                bm = 1;
                bn = 2;
                fn_name = if (tn == 1)
                    "qs_bf16_mlx_gemv_t_bm1_bn2_sm8_sn4_tm4_tn1"
                else
                    "qs_bf16_mlx_gemv_t_bm1_bn2_sm8_sn4_tm4_tn4";
            }
            n_out_per_tgp = bn * sn * tn;
        },
        .metal_no_trans => {
            const tm: u32 = if (out_vec_size < 4) 1 else 4;
            var sm: u32 = 1;
            if (in_vec_size <= 64) {
                bm = 1;
                bn = 1;
                sm = 8;
                fn_name = if (tm == 1)
                    "qs_bf16_mlx_gemv_bm1_bn1_sm8_sn4_tm1_tn4"
                else
                    "qs_bf16_mlx_gemv_bm1_bn1_sm8_sn4_tm4_tn4";
            } else if (@as(u64, in_vec_size) >= 16 * @as(u64, out_vec_size)) {
                bm = 1;
                bn = 8;
                sm = 1;
                fn_name = if (tm == 1)
                    "qs_bf16_mlx_gemv_bm1_bn8_sm1_sn32_tm1_tn4"
                else
                    "qs_bf16_mlx_gemv_bm1_bn8_sm1_sn32_tm4_tn4";
            } else if (out_vec_size >= 4096) {
                bm = 8;
                bn = 1;
                sm = 1;
                fn_name = "qs_bf16_mlx_gemv_bm8_bn1_sm1_sn32_tm4_tn4";
            } else {
                // Reached only when `in_vec_size > 64` and `in_vec_size < 16 * out_vec_size`, so `out_vec_size >= 5` and `tm == 4`.
                std.debug.assert(tm == 4);
                bm = 4;
                bn = 1;
                sm = 1;
                fn_name = "qs_bf16_mlx_gemv_bm4_bn1_sm1_sn32_tm4_tn4";
            }
            n_out_per_tgp = bm * sm * tm;
        },
    }

    const ticket = v.ticket();
    const pso = try getGroupOpsMatmulMlxPso(dev, cache, fn_name);
    const params: QsMlxGemvParams = .{
        .in_vec_size = @intCast(in_vec_size),
        .out_vec_size = @intCast(out_vec_size),
        .mat_ld = @intCast(mat_ld),
        .vec_batch_stride = vec_batch_stride,
        .mat_batch_stride = mat_batch_stride,
        .out_batch_stride = out_batch_stride,
    };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(mat, 0);
    try enc.setTensorReadOnly(vec, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsMlxGemvParams, &params, 3);
    try enc.launchThreadgroups(ticket, .{ ceilDiv(out_vec_size, n_out_per_tgp), 1, batch }, .{ 32, bn, bm });
}

/// Exact Stock MLX 0.33.0 BF16 `gemv` / `gemv_t` (`matmul.cpp:1218-1356`, `gemv.h:29-436`)
/// covering ALL 7 `GEMVKernel` (`transpose_mat == false`) and ALL 7 `GEMVTKernel` (`transpose_mat == true`)
/// variants, including `(M >= 2, N == 1)` (`mat = a, vec = b, transpose_mat = false`) and batched GEMV.
pub fn bf16GemvMlx(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    mat: Tensor,
    vec: Tensor,
    out: Tensor,
    batch: u32,
    in_vec_size: u32,
    out_vec_size: u32,
    mat_ld: u32,
    vec_batch_stride: i64,
    mat_batch_stride: i64,
    out_batch_stride: i64,
    transpose_mat: bool,
) Error!void {
    const r = try bf16GemvMlxRoute(dev, transpose_mat);
    const facts: op_contract.Facts(Bf16GemvArg) = .init(.{
        .mat = mat.facts(),
        .vec = vec.facts(),
        .out = out.facts(),
    });
    const scalars: Bf16GemvScalars = .{
        .batch = batch,
        .in_vec_size = in_vec_size,
        .out_vec_size = out_vec_size,
        .mat_ld = mat_ld,
        .vec_batch_stride = vec_batch_stride,
        .mat_batch_stride = mat_batch_stride,
        .out_batch_stride = out_batch_stride,
        .transpose_mat = transpose_mat,
    };
    const v = try op_contract.validate(&bf16_gemv_mlx_contract, r, &facts, scalars);
    switch (v.route) {
        .metal_no_trans, .metal_trans => try dispatchBf16GemvMlxMetal(
            dev,
            cache,
            enc,
            mat,
            vec,
            out,
            vec_batch_stride,
            mat_batch_stride,
            out_batch_stride,
            v,
        ),
    }
}

pub const Bf16GemmArg = enum(u8) {
    x = 0,
    w = 1,
    y = 2,
};

pub const Bf16GemmDims = struct {
    M: u32,
    N: u32,
    K: u32,
};

fn bf16GemmDimsImpl(
    facts: *const op_contract.Facts(Bf16GemmArg),
    transpose_b: bool,
) op_contract.Error!op_contract.Need(Bf16GemmArg, Bf16GemmDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;

    const w0 = try op_contract.checkedDimU32(wf.shape[0]);
    const w1 = try op_contract.checkedDimU32(wf.shape[1]);
    const N: u32 = if (transpose_b) w0 else w1;
    const K: u32 = if (transpose_b) w1 else w0;
    if (K == 0) return error.InvalidShape;
    if (xf.shape[xf.ndim - 1] != @as(i32, @intCast(K))) return error.InvalidShape;

    const total_x = try op_contract.checkedElemCount(xf);
    const total_w = try op_contract.checkedElemCount(wf);
    const m_u64 = total_x / @as(u64, K);
    if (m_u64 > op_contract.index_limit) return error.InvalidShape;
    const M: u32 = @intCast(m_u64);
    const expected_y = try op_contract.checkedMulU64(M, N);

    return .{
        .dims = .{ .M = M, .N = N, .K = K },
        .elems = .init(.{
            .x = total_x,
            .w = total_w,
            .y = expected_y,
        }),
    };
}

fn bf16GemmNtDims(
    facts: *const op_contract.Facts(Bf16GemmArg),
    _: void,
) op_contract.Error!op_contract.Need(Bf16GemmArg, Bf16GemmDims) {
    return bf16GemmDimsImpl(facts, true);
}

fn bf16GemmNnDims(
    facts: *const op_contract.Facts(Bf16GemmArg),
    _: void,
) op_contract.Error!op_contract.Need(Bf16GemmArg, Bf16GemmDims) {
    return bf16GemmDimsImpl(facts, false);
}

fn makeBf16GemmArgsContract(comptime Route: type) std.enums.EnumArray(Bf16GemmArg, op_contract.ArgContract(Route)) {
    const rc_all = op_contract.LayoutCap(Route).initFill(.row_contiguous);
    return .init(.{
        .x = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.range(2, op_contract.MAX_DIMS),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = rc_all,
            .extent = .exact,
            .in_place_with = null,
        },
        .w = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(2),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(Bf16GemmArg.x),
            .layout = rc_all,
            .extent = .exact,
            .in_place_with = null,
        },
        .y = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(Bf16GemmArg.x),
            .layout = rc_all,
            .extent = .at_least,
            .in_place_with = null,
        },
    });
}

fn tryExtractBf16GemmMnk(x: Tensor, w: Tensor, transpose_b: bool) ?Bf16GemmDims {
    if (x.ndim < 2 or w.ndim != 2) return null;
    const xf = x.facts();
    const wf = w.facts();
    const w0 = op_contract.checkedDimU32(wf.shape[0]) catch return null;
    const w1 = op_contract.checkedDimU32(wf.shape[1]) catch return null;
    const N: u32 = if (transpose_b) w0 else w1;
    const K: u32 = if (transpose_b) w1 else w0;
    if (K == 0 or N == 0) return null;
    if (xf.shape[xf.ndim - 1] != @as(i32, @intCast(K))) return null;
    const total_x = op_contract.checkedElemCount(xf) catch return null;
    const m_u64 = total_x / @as(u64, K);
    if (m_u64 == 0 or m_u64 > op_contract.index_limit) return null;
    return .{ .M = @intCast(m_u64), .N = N, .K = K };
}

fn areBf16GemmTensorsPrevalid(x: Tensor, w: Tensor, y: Tensor) bool {
    if (x.dtype != .bfloat16 or w.dtype != .bfloat16 or y.dtype != .bfloat16) return false;
    const lx = op_contract.layoutOf(x.facts()) catch return false;
    const lw = op_contract.layoutOf(w.facts()) catch return false;
    const ly = op_contract.layoutOf(y.facts()) catch return false;
    return lx == .row_contiguous and lw == .row_contiguous and ly == .row_contiguous;
}

pub const Bf16GemmNtRoute = enum(u8) {
    mlx_dot = 0,
    mlx_gemv_wide = 1,
    mlx_gemv_n1 = 2,
    mlx_gemv_m1 = 3,
    mlx_nax = 4,
    mlx_fallback = 5,
    fast_nax_mlx = 6,
    fast_nax = 7,
    fast_small_n_bm8 = 8,
    fast_bm8 = 9,
    fast_base = 10,
};

pub const bf16_gemm_nt_contract: op_contract.OpContract(
    Bf16GemmArg,
    Bf16GemmNtRoute,
    void,
    Bf16GemmDims,
) = .{
    .args = makeBf16GemmArgsContract(Bf16GemmNtRoute),
    .kernels = .init(.{
        .mlx_dot = &BF16_DOT_KERNELS,
        .mlx_gemv_wide = &BF16_GEMV_WIDE_KERNELS,
        .mlx_gemv_n1 = &BF16_GEMV_NO_TRANS_KERNELS,
        .mlx_gemv_m1 = &BF16_GEMV_NO_TRANS_KERNELS,
        .mlx_nax = &mlx_nax_gemm.THIN_AND_FUSED_KERNEL_NAMES,
        .mlx_fallback = &.{"qs_bf16_mlx_gemv_nt_m1_bf16"},
        .fast_nax_mlx = &mlx_nax_gemm.THIN_AND_FUSED_KERNEL_NAMES,
        .fast_nax = &.{"qs_bf16_gemm_nt_nax"},
        .fast_small_n_bm8 = &.{"qs_bf16_gemm_nt_small_n_bm8"},
        .fast_bm8 = &.{"qs_bf16_gemm_nt_bm8"},
        .fast_base = &.{"qs_bf16_gemm_nt"},
    }),
    .dims = bf16GemmNtDims,
};

fn bf16GemmNtRoute(
    dev: Device,
    cache: *PipelineCache,
    x: Tensor,
    w_nk: Tensor,
    y: Tensor,
) Error!Bf16GemmNtRoute {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    const is_mlx = types.isMlxMathOrder();
    const d = tryExtractBf16GemmMnk(x, w_nk, true) orelse {
        return if (is_mlx) .mlx_fallback else .fast_base;
    };
    const M = d.M;
    const N = d.N;
    const K = d.K;

    if (is_mlx) {
        if (M == 1 and N == 1) return .mlx_dot;
        if (M >= 2 and M <= 15 and N > 1 and
            canUseBf16GemvWideMlx(M, N, K, op_contract.byteOffset(x.facts()), op_contract.byteOffset(w_nk.facts()), K, K, 0, 0))
        {
            return .mlx_gemv_wide;
        }
        if (N == 1) return .mlx_gemv_n1;
        if (M == 1) return .mlx_gemv_m1;
        if (dev.info.supportsNax() and mlx_nax_gemm.splitKScratchElemsFor(M, N, K, true) == 0) {
            return .mlx_nax;
        }
        return .mlx_fallback;
    }

    if (dev.info.supportsNax() and M >= 16 and N > 1 and
        mlx_nax_gemm.splitKScratchElemsFor(M, N, K, true) == 0)
    {
        return .fast_nax_mlx;
    }
    if (dev.info.supportsNax() and M >= 16 and N >= 32 and K >= 32 and
        areBf16GemmTensorsPrevalid(x, w_nk, y))
    {
        if (getNaxOpPso(dev, cache, "qs_bf16_gemm_nt_nax")) |_| {
            return .fast_nax;
        } else |_| {}
    }
    if (M >= 2 and M <= 15 and N <= 1024 and (K % 8) == 0) return .fast_small_n_bm8;
    if (M >= 2 and (K % 8) == 0) return .fast_bm8;
    return .fast_base;
}

fn dispatchBf16GemmNtDirect(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_nk: Tensor,
    y: Tensor,
    v: op_contract.Validated(Bf16GemmNtRoute, Bf16GemmDims),
) Error!void {
    const M = v.dims.M;
    const N = v.dims.N;
    const K = v.dims.K;
    if (M == 0 or N == 0) return;
    const ticket = v.ticket();
    const params: QsGemmParams = .{ .M = M, .N = N, .K = K };

    const pso: Pipeline = switch (v.route) {
        .mlx_fallback => try getGroupOpsMatmulMlxPso(dev, cache, "qs_bf16_mlx_gemv_nt_m1_bf16"),
        .fast_nax => try getNaxOpPso(dev, cache, "qs_bf16_gemm_nt_nax"),
        .fast_small_n_bm8 => try getGroupOpsMatmulFastPso(dev, cache, "qs_bf16_gemm_nt_small_n_bm8"),
        .fast_bm8 => try getGroupOpsMatmulFastPso(dev, cache, "qs_bf16_gemm_nt_bm8"),
        .fast_base => try getGroupOpsMatmulFastPso(dev, cache, "qs_bf16_gemm_nt"),
        .mlx_dot, .mlx_gemv_wide, .mlx_gemv_n1, .mlx_gemv_m1, .mlx_nax, .fast_nax_mlx => unreachable,
    };
    const grid: [3]u32 = switch (v.route) {
        .mlx_fallback => .{ M, ceilDiv(N, 4), 1 },
        .fast_nax => .{ ceilDiv(M, 64), ceilDiv(N, 64), 1 },
        .fast_small_n_bm8 => .{ ceilDiv(M, 8), N, 1 },
        .fast_bm8 => .{ ceilDiv(M, 8), ceilDiv(N, 8), 1 },
        .fast_base => .{ M, ceilDiv(N, 8), 1 },
        .mlx_dot, .mlx_gemv_wide, .mlx_gemv_n1, .mlx_gemv_m1, .mlx_nax, .fast_nax_mlx => unreachable,
    };
    const tg: [3]u32 = switch (v.route) {
        .mlx_fallback, .fast_nax, .fast_bm8 => .{ 128, 1, 1 },
        .fast_small_n_bm8 => .{ 32, 1, 1 },
        .fast_base => .{ 64, 1, 1 },
        .mlx_dot, .mlx_gemv_wide, .mlx_gemv_n1, .mlx_gemv_m1, .mlx_nax, .fast_nax_mlx => unreachable,
    };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w_nk, 1);
    try enc.setTensor(y, 2);
    try enc.setValue(QsGemmParams, &params, 3);
    try enc.launchThreadgroups(ticket, grid, tg);
}

/// Deterministic BF16 matmul `Y[M, N] = X[M, K] @ W[N, K]^T`.
pub fn bf16GemmNt(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_nk: Tensor,
    y: Tensor,
) Error!void {
    const r = try bf16GemmNtRoute(dev, cache, x, w_nk, y);
    const facts: op_contract.Facts(Bf16GemmArg) = .init(.{
        .x = x.facts(),
        .w = w_nk.facts(),
        .y = y.facts(),
    });
    const v = try op_contract.validate(&bf16_gemm_nt_contract, r, &facts, {});
    switch (v.route) {
        .mlx_dot => try bf16DotProductMlx(dev, cache, enc, x, w_nk, y, v.dims.K),
        .mlx_gemv_wide => try bf16GemvWideBatchedMlx(dev, cache, enc, x, w_nk, y, 1, v.dims.M, v.dims.N, v.dims.K, v.dims.K, v.dims.K, 0, 0, 0),
        .mlx_gemv_n1 => try bf16GemvMlx(dev, cache, enc, x, w_nk, y, 1, v.dims.K, v.dims.M, v.dims.K, 0, 0, 0, false),
        .mlx_gemv_m1 => try bf16GemvMlx(dev, cache, enc, w_nk, x, y, 1, v.dims.K, v.dims.N, v.dims.K, 0, 0, 0, false),
        .mlx_nax, .fast_nax_mlx => try mlx_nax_gemm.bf16GemmMlxNax(dev, cache, enc, x, w_nk, y, null, true),
        .mlx_fallback, .fast_nax, .fast_small_n_bm8, .fast_bm8, .fast_base => try dispatchBf16GemmNtDirect(dev, cache, enc, x, w_nk, y, v),
    }
}

pub const Bf16GemmNnRoute = enum(u8) {
    mlx_dot = 0,
    mlx_gemv_n1 = 1,
    mlx_gemv_m1 = 2,
    mlx_nax = 3,
    mlx_fallback = 4,
    fast_n1 = 5,
    fast_nax_mlx = 6,
    fast_nax = 7,
    fast_tiled = 8,
    fast_small_n_bm8 = 9,
    fast_bm8 = 10,
    fast_base = 11,
};

pub const bf16_gemm_nn_contract: op_contract.OpContract(
    Bf16GemmArg,
    Bf16GemmNnRoute,
    void,
    Bf16GemmDims,
) = .{
    .args = makeBf16GemmArgsContract(Bf16GemmNnRoute),
    .kernels = .init(.{
        .mlx_dot = &BF16_DOT_KERNELS,
        .mlx_gemv_n1 = &BF16_GEMV_NO_TRANS_KERNELS,
        .mlx_gemv_m1 = &BF16_GEMV_TRANS_KERNELS,
        .mlx_nax = &mlx_nax_gemm.THIN_AND_FUSED_KERNEL_NAMES,
        .mlx_fallback = &.{"qs_bf16_mlx_gemv_nn_bf16"},
        .fast_n1 = &.{"qs_bf16_gemv_n1"},
        .fast_nax_mlx = &mlx_nax_gemm.THIN_AND_FUSED_KERNEL_NAMES,
        .fast_nax = &.{"qs_bf16_gemm_nn_nax"},
        .fast_tiled = &.{"qs_bf16_gemm_nn_tiled"},
        .fast_small_n_bm8 = &.{"qs_bf16_gemm_nn_small_n_bm8"},
        .fast_bm8 = &.{"qs_bf16_gemm_nn_bm8"},
        .fast_base = &.{"qs_bf16_gemm_nn"},
    }),
    .dims = bf16GemmNnDims,
};

fn bf16GemmNnRoute(
    dev: Device,
    cache: *PipelineCache,
    x: Tensor,
    w_kn: Tensor,
    y: Tensor,
) Error!Bf16GemmNnRoute {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    const is_mlx = types.isMlxMathOrder();
    const d = tryExtractBf16GemmMnk(x, w_kn, false) orelse {
        return if (is_mlx) .mlx_fallback else .fast_base;
    };
    const M = d.M;
    const N = d.N;
    const K = d.K;

    if (is_mlx) {
        if (M == 1 and N == 1) return .mlx_dot;
        if (N == 1) return .mlx_gemv_n1;
        if (M == 1) return .mlx_gemv_m1;
        if (dev.info.supportsNax() and mlx_nax_gemm.splitKScratchElemsFor(M, N, K, false) == 0) {
            return .mlx_nax;
        }
        return .mlx_fallback;
    }

    if (N == 1) return .fast_n1;
    if (dev.info.supportsNax() and M >= 16 and N > 1 and
        mlx_nax_gemm.splitKScratchElemsFor(M, N, K, false) == 0)
    {
        return .fast_nax_mlx;
    }
    if (dev.info.supportsNax() and M >= 16 and K >= 32 and
        areBf16GemmTensorsPrevalid(x, w_kn, y))
    {
        if (getNaxOpPso(dev, cache, "qs_bf16_gemm_nn_nax")) |_| {
            return .fast_nax;
        } else |_| {}
    }
    if (M >= 16 and N >= 16 and K >= 32) return .fast_tiled;
    if (M >= 2 and M <= 15 and N <= 1024 and (N & 3) == 0 and K >= 128) return .fast_small_n_bm8;
    if (M >= 2 and (K % 8) == 0) return .fast_bm8;
    return .fast_base;
}

fn dispatchBf16GemmNnDirect(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_kn: Tensor,
    y: Tensor,
    v: op_contract.Validated(Bf16GemmNnRoute, Bf16GemmDims),
) Error!void {
    const M = v.dims.M;
    const N = v.dims.N;
    const K = v.dims.K;
    if (M == 0 or N == 0) return;
    const ticket = v.ticket();
    const params: QsGemmParams = .{ .M = M, .N = N, .K = K };

    const pso: Pipeline = switch (v.route) {
        .mlx_fallback => try getGroupOpsMatmulMlxPso(dev, cache, "qs_bf16_mlx_gemv_nn_bf16"),
        .fast_n1 => try getGroupOpsMatmulFastPso(dev, cache, "qs_bf16_gemv_n1"),
        .fast_nax => try getNaxOpPso(dev, cache, "qs_bf16_gemm_nn_nax"),
        .fast_tiled => try getGroupOpsMatmulFastPso(dev, cache, "qs_bf16_gemm_nn_tiled"),
        .fast_small_n_bm8 => try getGroupOpsMatmulFastPso(dev, cache, "qs_bf16_gemm_nn_small_n_bm8"),
        .fast_bm8 => try getGroupOpsMatmulFastPso(dev, cache, "qs_bf16_gemm_nn_bm8"),
        .fast_base => try getGroupOpsMatmulFastPso(dev, cache, "qs_bf16_gemm_nn"),
        .mlx_dot, .mlx_gemv_n1, .mlx_gemv_m1, .mlx_nax, .fast_nax_mlx => unreachable,
    };
    const grid: [3]u32 = switch (v.route) {
        .mlx_fallback => .{ ceilDiv(M, 4), ceilDiv(N, 16), 1 },
        .fast_n1 => .{ M, 1, 1 },
        .fast_nax => .{ ceilDiv(M, 64), ceilDiv(N, 64), 1 },
        .fast_tiled => .{ ceilDiv(M, 32), ceilDiv(N, 32), 1 },
        .fast_small_n_bm8 => .{ ceilDiv(M, 4), ceilDiv(N, 4), 1 },
        .fast_bm8 => .{ ceilDiv(M, 8), ceilDiv(N, 8), 1 },
        .fast_base => .{ M, ceilDiv(N, 8), 1 },
        .mlx_dot, .mlx_gemv_n1, .mlx_gemv_m1, .mlx_nax, .fast_nax_mlx => unreachable,
    };
    const tg: [3]u32 = switch (v.route) {
        .fast_n1 => .{ 256, 1, 1 },
        .fast_base => .{ 64, 1, 1 },
        .mlx_fallback, .fast_nax, .fast_tiled, .fast_small_n_bm8, .fast_bm8 => .{ 128, 1, 1 },
        .mlx_dot, .mlx_gemv_n1, .mlx_gemv_m1, .mlx_nax, .fast_nax_mlx => unreachable,
    };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w_kn, 1);
    try enc.setTensor(y, 2);
    try enc.setValue(QsGemmParams, &params, 3);
    try enc.launchThreadgroups(ticket, grid, tg);
}

/// Deterministic BF16 matmul `Y[M, N] = X[M, K] @ W[K, N]`.
pub fn bf16GemmNn(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_kn: Tensor,
    y: Tensor,
) Error!void {
    const r = try bf16GemmNnRoute(dev, cache, x, w_kn, y);
    const facts: op_contract.Facts(Bf16GemmArg) = .init(.{
        .x = x.facts(),
        .w = w_kn.facts(),
        .y = y.facts(),
    });
    const v = try op_contract.validate(&bf16_gemm_nn_contract, r, &facts, {});
    switch (v.route) {
        .mlx_dot => try bf16DotProductMlx(dev, cache, enc, x, w_kn, y, v.dims.K),
        .mlx_gemv_n1 => try bf16GemvMlx(dev, cache, enc, x, w_kn, y, 1, v.dims.K, v.dims.M, v.dims.K, 0, 0, 0, false),
        .mlx_gemv_m1 => try bf16GemvMlx(dev, cache, enc, w_kn, x, y, 1, v.dims.K, v.dims.N, v.dims.N, 0, 0, 0, true),
        .mlx_nax, .fast_nax_mlx => try mlx_nax_gemm.bf16GemmMlxNax(dev, cache, enc, x, w_kn, y, null, false),
        .mlx_fallback, .fast_n1, .fast_nax, .fast_tiled, .fast_small_n_bm8, .fast_bm8, .fast_base => try dispatchBf16GemmNnDirect(dev, cache, enc, x, w_kn, y, v),
    }
}

/// Alias for `bf16GemmNn` (`Y[M, N] = X[M, K] @ W[K, N]`, auto-dispatches NAX NN GEMM).
pub fn matmulBf16NN(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_kn: Tensor,
    y: Tensor,
) Error!void {
    return bf16GemmNn(dev, cache, enc, x, w_kn, y);
}

/// Alias for `bf16GemmNt` (`Y[M, N] = X[M, K] @ W[N, K]^T`, auto-dispatches NAX NT GEMM).
pub fn matmulBf16NT(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_nk: Tensor,
    y: Tensor,
) Error!void {
    return bf16GemmNt(dev, cache, enc, x, w_nk, y);
}

pub const MatmulRoute = enum(u8) {
    nt = 0,
    nn = 1,
};

pub const matmul_contract: op_contract.OpContract(
    Bf16GemmArg,
    MatmulRoute,
    bool,
    Bf16GemmDims,
) = .{
    .args = makeBf16GemmArgsContract(MatmulRoute),
    .kernels = .init(.{
        .nt = &BF16_GEMM_NT_ALL_KERNELS,
        .nn = &BF16_GEMM_NN_ALL_KERNELS,
    }),
    .dims = bf16GemmDimsImpl,
};

fn matmulRoute(dev: Device, transpose_b: bool) Error!MatmulRoute {
    return switch (dev.vt.kind) {
        .metal => if (transpose_b) .nt else .nn,
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

/// Unified BF16 matmul dispatcher (`transpose_b = false` -> NAX/tiled NN; `transpose_b = true` -> NAX/tiled NT).
pub fn matmul(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    transpose_b: bool,
) Error!void {
    const r = try matmulRoute(dev, transpose_b);
    const facts: op_contract.Facts(Bf16GemmArg) = .init(.{
        .x = a.facts(),
        .w = b.facts(),
        .y = out.facts(),
    });
    const v = try op_contract.validate(&matmul_contract, r, &facts, transpose_b);
    switch (v.route) {
        .nt => try bf16GemmNt(dev, cache, enc, a, b, out),
        .nn => try bf16GemmNn(dev, cache, enc, a, b, out),
    }
}

pub const QuantGemmArg = enum(u8) {
    x = 0,
    w_q = 1,
    scales = 2,
    biases = 3,
    y = 4,
    scratch = 5,
};

pub const QuantGemmDims = struct {
    M: u32,
    N: u32,
    K: u32,
};

fn quantGemmDimsImpl(
    comptime pack_factor: u32,
    facts: *const op_contract.Facts(QuantGemmArg),
) op_contract.Error!op_contract.Need(QuantGemmArg, QuantGemmDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;

    const N = try op_contract.checkedDimU32(wf.shape[0]);
    const w_cols = try op_contract.checkedDimU32(wf.shape[1]);
    const K_u64 = try op_contract.checkedMulU64(w_cols, pack_factor);
    if (K_u64 == 0 or K_u64 > op_contract.index_limit or (K_u64 % 64) != 0) return error.InvalidShape;
    const K: u32 = @intCast(K_u64);
    if (xf.shape[xf.ndim - 1] != @as(i32, @intCast(K))) return error.InvalidShape;

    const total_x = try op_contract.checkedElemCount(xf);
    const total_w = try op_contract.checkedElemCount(wf);
    const m_u64 = total_x / @as(u64, K);
    if (m_u64 > op_contract.index_limit) return error.InvalidShape;
    const M: u32 = @intCast(m_u64);

    const ng64: u64 = @as(u64, K) / 64;
    const expected_sb = try op_contract.checkedMulU64(N, ng64);
    const expected_y = try op_contract.checkedMulU64(M, N);

    return .{
        .dims = .{ .M = M, .N = N, .K = K },
        .elems = .init(.{
            .x = total_x,
            .w_q = total_w,
            .scales = expected_sb,
            .biases = expected_sb,
            .y = expected_y,
            .scratch = 0,
        }),
    };
}

fn q4G64GemmDims(
    facts: *const op_contract.Facts(QuantGemmArg),
    _: void,
) op_contract.Error!op_contract.Need(QuantGemmArg, QuantGemmDims) {
    return quantGemmDimsImpl(8, facts);
}

fn q2G64GemmDims(
    facts: *const op_contract.Facts(QuantGemmArg),
    _: void,
) op_contract.Error!op_contract.Need(QuantGemmArg, QuantGemmDims) {
    return quantGemmDimsImpl(16, facts);
}

fn makeQuantGemmArgsContract(comptime Route: type) std.enums.EnumArray(QuantGemmArg, op_contract.ArgContract(Route)) {
    const rc_all = op_contract.LayoutCap(Route).initFill(.row_contiguous);
    return .init(.{
        .x = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.range(2, op_contract.MAX_DIMS),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = rc_all,
            .extent = .exact,
            .in_place_with = null,
        },
        .w_q = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(2),
            .dtypes = op_contract.DTypeSet.only(.uint32),
            .dtype_as = null,
            .layout = rc_all,
            .extent = .exact,
            .in_place_with = null,
        },
        .scales = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(QuantGemmArg.x),
            .layout = rc_all,
            .extent = .at_least,
            .in_place_with = null,
        },
        .biases = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(QuantGemmArg.x),
            .layout = rc_all,
            .extent = .at_least,
            .in_place_with = null,
        },
        .y = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(QuantGemmArg.x),
            .layout = rc_all,
            .extent = .at_least,
            .in_place_with = null,
        },
        .scratch = .{
            .role = .buffer_rw,
            .required = false,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.any,
            .dtype_as = null,
            .layout = rc_all,
            .extent = .at_least,
            .in_place_with = null,
        },
    });
}

fn tryExtractQuantGemmMnk(x: Tensor, w_q: Tensor, comptime pack_factor: u32) ?QuantGemmDims {
    if (x.ndim < 2 or w_q.ndim != 2) return null;
    const xf = x.facts();
    const wf = w_q.facts();
    const N = op_contract.checkedDimU32(wf.shape[0]) catch return null;
    const w_cols = op_contract.checkedDimU32(wf.shape[1]) catch return null;
    const K_u64 = op_contract.checkedMulU64(w_cols, pack_factor) catch return null;
    if (N == 0 or K_u64 == 0 or K_u64 > op_contract.index_limit or (K_u64 % 64) != 0) return null;
    const K: u32 = @intCast(K_u64);
    if (xf.shape[xf.ndim - 1] != @as(i32, @intCast(K))) return null;
    const total_x = op_contract.checkedElemCount(xf) catch return null;
    const m_u64 = total_x / @as(u64, K);
    if (m_u64 == 0 or m_u64 > op_contract.index_limit) return null;
    return .{ .M = @intCast(m_u64), .N = N, .K = K };
}

fn areQuantGemmTensorsPrevalid(x: Tensor, w_q: Tensor, scales: Tensor, biases: Tensor, y: Tensor) bool {
    if (x.dtype != .bfloat16 or w_q.dtype != .uint32 or scales.dtype != .bfloat16 or
        biases.dtype != .bfloat16 or y.dtype != .bfloat16) return false;
    const lx = op_contract.layoutOf(x.facts()) catch return false;
    const lw = op_contract.layoutOf(w_q.facts()) catch return false;
    const ls = op_contract.layoutOf(scales.facts()) catch return false;
    const lb = op_contract.layoutOf(biases.facts()) catch return false;
    const ly = op_contract.layoutOf(y.facts()) catch return false;
    return lx == .row_contiguous and lw == .row_contiguous and ls == .row_contiguous and
        lb == .row_contiguous and ly == .row_contiguous;
}

pub const Q4G64GemmRoute = enum(u8) {
    mlx_qmm = 0,
    fast_nax = 1,
    fast_nax_smallm = 2,
    fast_bm8 = 3,
    fast_bm4 = 4,
    fast_base = 5,
};

pub const q4_g64_gemm_contract: op_contract.OpContract(
    QuantGemmArg,
    Q4G64GemmRoute,
    void,
    QuantGemmDims,
) = .{
    .args = makeQuantGemmArgsContract(Q4G64GemmRoute),
    .kernels = .init(.{
        .mlx_qmm = &mlx_nax_qmm.Q4_ALL_MLX_KERNELS,
        .fast_nax = &.{"qs_q4_g64_gemm_nax_bf16"},
        .fast_nax_smallm = &.{"qs_q4_g64_gemm_nax_smallm_bf16"},
        .fast_bm8 = &.{"qs_q4_g64_gemm_bm8_bf16"},
        .fast_bm4 = &.{"qs_q4_g64_gemm_bm4_bf16"},
        .fast_base = &.{"qs_q4_g64_gemm_bf16"},
    }),
    .dims = q4G64GemmDims,
};

fn q4G64GemmRoute(
    dev: Device,
    cache: *PipelineCache,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    scratch_opt: ?Tensor,
) Error!Q4G64GemmRoute {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    const d = tryExtractQuantGemmMnk(x, w_q, 8) orelse return .fast_base;
    const M = d.M;
    const N = d.N;
    const K = d.K;

    if (types.isMlxMathOrder()) return .mlx_qmm;
    if (dev.info.supportsNax() and (M >= 16 or (N >= 512 and K >= 1024)) and
        (scratch_opt != null or mlx_nax_qmm.scratchBytesNeeded(
            dev,
            M,
            N,
            K,
            4,
            op_contract.byteOffset(x.facts()),
            op_contract.byteOffset(w_q.facts()),
            op_contract.byteOffset(scales.facts()),
        ) == 0))
    {
        return .mlx_qmm;
    }
    if (dev.info.supportsNax() and M >= 16 and N >= 32 and K >= 64 and
        areQuantGemmTensorsPrevalid(x, w_q, scales, biases, y))
    {
        if (getNaxOpPso(dev, cache, "qs_q4_g64_gemm_nax_bf16")) |_| {
            return .fast_nax;
        } else |_| {}
    }
    if (dev.info.supportsNax() and M >= 2 and M <= 15 and N >= 8192 and K >= 64 and
        areQuantGemmTensorsPrevalid(x, w_q, scales, biases, y))
    {
        if (getNaxOpPso(dev, cache, "qs_q4_g64_gemm_nax_smallm_bf16")) |_| {
            return .fast_nax_smallm;
        } else |_| {}
    }
    if (M >= 5) return .fast_bm8;
    if (M >= 2) return .fast_bm4;
    return .fast_base;
}

fn dispatchQ4G64GemmDirect(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    v: op_contract.Validated(Q4G64GemmRoute, QuantGemmDims),
) Error!void {
    const M = v.dims.M;
    const N = v.dims.N;
    const K = v.dims.K;
    if (M == 0 or N == 0) return;
    const ticket = v.ticket();
    const params: QsGemmParams = .{ .M = M, .N = N, .K = K };

    const pso: Pipeline = switch (v.route) {
        .fast_nax => try getNaxOpPso(dev, cache, "qs_q4_g64_gemm_nax_bf16"),
        .fast_nax_smallm => try getNaxOpPso(dev, cache, "qs_q4_g64_gemm_nax_smallm_bf16"),
        .fast_bm8 => try getGroupOpsMatmulFastPso(dev, cache, "qs_q4_g64_gemm_bm8_bf16"),
        .fast_bm4 => try getGroupOpsMatmulFastPso(dev, cache, "qs_q4_g64_gemm_bm4_bf16"),
        .fast_base => try getGroupOpsMatmulFastPso(dev, cache, "qs_q4_g64_gemm_bf16"),
        .mlx_qmm => unreachable,
    };
    const grid: [3]u32 = switch (v.route) {
        .fast_nax => .{ ceilDiv(M, 64), ceilDiv(N, 64), 1 },
        .fast_nax_smallm => .{ ceilDiv(M, 16), ceilDiv(N, 16), 1 },
        .fast_bm8 => .{ ceilDiv(M, 8), ceilDiv(N, 4), 1 },
        .fast_bm4 => .{ ceilDiv(M, 4), ceilDiv(N, 4), 1 },
        .fast_base => .{ M, ceilDiv(N, 8), 1 },
        .mlx_qmm => unreachable,
    };
    const tg: [3]u32 = switch (v.route) {
        .fast_nax => .{ 128, 1, 1 },
        .fast_nax_smallm, .fast_bm8, .fast_bm4 => .{ 32, 1, 1 },
        .fast_base => .{ 64, 1, 1 },
        .mlx_qmm => unreachable,
    };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w_q, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(biases, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsGemmParams, &params, 5);
    try enc.launchThreadgroups(ticket, grid, tg);
}

/// Deterministic Row-Invariant Affine Q4-G64 GEMM (`group_size=64, bits=4, transpose=true`)
/// with optional caller-allocated scratch tensor (`SlabPool` / `Arena`) for multi-stage MLX paths.
pub fn q4G64GemmWithScratch(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    scratch_opt: ?Tensor,
) Error!void {
    const r = try q4G64GemmRoute(dev, cache, x, w_q, scales, biases, y, scratch_opt);
    const facts: op_contract.Facts(QuantGemmArg) = .init(.{
        .x = x.facts(),
        .w_q = w_q.facts(),
        .scales = scales.facts(),
        .biases = biases.facts(),
        .y = y.facts(),
        .scratch = if (r == .mlx_qmm) (if (scratch_opt) |sc| sc.facts() else null) else null,
    });
    const v = try op_contract.validate(&q4_g64_gemm_contract, r, &facts, {});
    switch (v.route) {
        .mlx_qmm => try mlx_nax_qmm.q4G64Mlx(dev, cache, enc, x, w_q, scales, biases, y, v.dims.M, v.dims.N, v.dims.K, scratch_opt, mlx_nax_qmm.DEFAULT_DISPATCH_MODE),
        .fast_nax, .fast_nax_smallm, .fast_bm8, .fast_bm4, .fast_base => try dispatchQ4G64GemmDirect(dev, cache, enc, x, w_q, scales, biases, y, v),
    }
}

/// Deterministic Row-Invariant Affine Q4-G64 GEMM (`group_size=64, bits=4, transpose=true`).
/// Compatibility wrapper for single-stage callers (passes `scratch_opt = null`).
pub fn q4G64Gemm(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
) Error!void {
    return q4G64GemmWithScratch(dev, cache, enc, x, w_q, scales, biases, y, null);
}

pub const Q2G64GemmRoute = enum(u8) {
    mlx_qmm = 0,
    fast_bm4 = 1,
    fast_bm8 = 2,
};

pub const q2_g64_gemm_contract: op_contract.OpContract(
    QuantGemmArg,
    Q2G64GemmRoute,
    void,
    QuantGemmDims,
) = .{
    .args = makeQuantGemmArgsContract(Q2G64GemmRoute),
    .kernels = .init(.{
        .mlx_qmm = &mlx_nax_qmm.Q2_ALL_MLX_KERNELS,
        .fast_bm4 = &.{"qs_q2_g64_gemm_bm4_bf16"},
        .fast_bm8 = &.{"qs_q2_g64_gemm_bm8_bf16"},
    }),
    .dims = q2G64GemmDims,
};

fn q2G64GemmRoute(
    dev: Device,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    scratch_opt: ?Tensor,
) Error!Q2G64GemmRoute {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    const d = tryExtractQuantGemmMnk(x, w_q, 16) orelse return .fast_bm4;
    const M = d.M;
    const N = d.N;
    const K = d.K;

    if (types.isMlxMathOrder()) return .mlx_qmm;
    if (dev.info.supportsNax() and (M >= 16 or (N >= 512 and K >= 1024)) and
        (scratch_opt != null or mlx_nax_qmm.scratchBytesNeeded(
            dev,
            M,
            N,
            K,
            2,
            op_contract.byteOffset(x.facts()),
            op_contract.byteOffset(w_q.facts()),
            op_contract.byteOffset(scales.facts()),
        ) == 0))
    {
        return .mlx_qmm;
    }
    if (M <= 4) return .fast_bm4;
    return .fast_bm8;
}

fn dispatchQ2G64GemmDirect(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    v: op_contract.Validated(Q2G64GemmRoute, QuantGemmDims),
) Error!void {
    const M = v.dims.M;
    const N = v.dims.N;
    const K = v.dims.K;
    if (M == 0 or N == 0) return;
    const ticket = v.ticket();
    const params: QsGemmParams = .{ .M = M, .N = N, .K = K };
    const pso: Pipeline = switch (v.route) {
        .fast_bm4 => try getGroupOpsMatmulFastPso(dev, cache, "qs_q2_g64_gemm_bm4_bf16"),
        .fast_bm8 => try getGroupOpsMatmulFastPso(dev, cache, "qs_q2_g64_gemm_bm8_bf16"),
        .mlx_qmm => unreachable,
    };
    const grid: [3]u32 = switch (v.route) {
        .fast_bm4 => .{ ceilDiv(M, 4), ceilDiv(N, 32), 1 },
        .fast_bm8 => .{ ceilDiv(M, 8), ceilDiv(N, 16), 1 },
        .mlx_qmm => unreachable,
    };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w_q, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(biases, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsGemmParams, &params, 5);
    try enc.launchThreadgroups(ticket, grid, .{ 128, 1, 1 });
}

/// Deterministic Row-Invariant Affine Q2-G64 GEMM (`group_size=64, bits=2, transpose=true`)
/// with optional caller-allocated scratch tensor (`SlabPool` / `Arena`) for multi-stage MLX paths.
pub fn q2G64GemmWithScratch(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    scratch_opt: ?Tensor,
) Error!void {
    const r = try q2G64GemmRoute(dev, x, w_q, scales, scratch_opt);
    const facts: op_contract.Facts(QuantGemmArg) = .init(.{
        .x = x.facts(),
        .w_q = w_q.facts(),
        .scales = scales.facts(),
        .biases = biases.facts(),
        .y = y.facts(),
        .scratch = if (r == .mlx_qmm) (if (scratch_opt) |sc| sc.facts() else null) else null,
    });
    const v = try op_contract.validate(&q2_g64_gemm_contract, r, &facts, {});
    switch (v.route) {
        .mlx_qmm => try mlx_nax_qmm.q2G64Mlx(dev, cache, enc, x, w_q, scales, biases, y, v.dims.M, v.dims.N, v.dims.K, scratch_opt),
        .fast_bm4, .fast_bm8 => try dispatchQ2G64GemmDirect(dev, cache, enc, x, w_q, scales, biases, y, v),
    }
}

/// Deterministic Row-Invariant Affine Q2-G64 GEMM (`group_size=64, bits=2, transpose=true`).
/// Compatibility wrapper for single-stage callers (passes `scratch_opt = null`).
pub fn q2G64Gemm(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
) Error!void {
    return q2G64GemmWithScratch(dev, cache, enc, x, w_q, scales, biases, y, null);
}

/// Strided 3D slice copy `[B, Q, H]` -> `[B * E_d, H]` extracting `q_start .. q_start + E_d`.
pub fn stridedSliceCopyBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    B: u32,
    Q: u32,
    q_start: u32,
    E_d: u32,
    H: u32,
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    if (src.dtype != .bfloat16 or dst.dtype != .bfloat16) return Error.InvalidDType;
    if (q_start > Q or E_d > Q - q_start) return Error.InvalidShape;
    if (B == 0 or E_d == 0 or H == 0) return;
    const out_rows = std.math.mul(u32, B, E_d) catch return Error.InvalidShape;
    const need_src = std.math.mul(usize, @as(usize, B), std.math.mul(usize, @as(usize, Q), @as(usize, H)) catch return Error.InvalidShape) catch return Error.InvalidShape;
    const need_dst = std.math.mul(usize, @as(usize, out_rows), @as(usize, H)) catch return Error.InvalidShape;
    if (src.elemCount() < need_src or dst.elemCount() < need_dst) return Error.InvalidShape;
    const params: QsSliceCopyParams = .{ .B = B, .Q = Q, .q_start = q_start, .E_d = E_d, .H = H };
    const pso = try getGroupOpsCopyPso(dev, cache, "qs_strided_slice_copy_bf16");
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsSliceCopyParams, &params, 2);
    const h_vecs = ceilDiv(H, 8);
    try enc.launchThreads(ticket, .{ h_vecs, out_rows, 1 }, .{ @min(h_vecs, 256), 1, 1 });
}

/// Generic 2-input concatenation along any axis: `[outer, a_dim, inner]` + `[outer, b_dim, inner]`.
/// Supports 1-byte (`u8`/`i8`/`bool_`), 2-byte (`bf16`/`f16`/`u16`/`i16`), and 4-byte (`f32`/`i32`/`u32`),
/// with a 128-bit `uint4` coalesced fast path when `inner * byteSize` is 16-byte aligned.
pub fn concatAxis2(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    outer: u32,
    a_dim: u32,
    b_dim: u32,
    inner: u32,
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    if (b.dtype != a.dtype or out.dtype != a.dtype) return Error.InvalidDType;
    if (!a.isRowContiguous() or !b.isRowContiguous() or !out.isRowContiguous()) return Error.InvalidShape;
    const sum_dim = std.math.add(u32, a_dim, b_dim) catch return Error.InvalidShape;
    const total_rows = std.math.mul(u32, outer, sum_dim) catch return Error.InvalidShape;
    const total = std.math.mul(u32, total_rows, inner) catch return Error.InvalidShape;
    if (total == 0) return;
    const need_a = std.math.mul(usize, @as(usize, outer), std.math.mul(usize, @as(usize, a_dim), @as(usize, inner)) catch return Error.InvalidShape) catch return Error.InvalidShape;
    const need_b = std.math.mul(usize, @as(usize, outer), std.math.mul(usize, @as(usize, b_dim), @as(usize, inner)) catch return Error.InvalidShape) catch return Error.InvalidShape;
    if (a.elemCount() < need_a or b.elemCount() < need_b or out.elemCount() < total) return Error.InvalidShape;

    const elem_bytes = a.dtype.byteSize();
    const inner_bytes = std.math.mul(usize, @as(usize, inner), elem_bytes) catch return Error.InvalidShape;
    if (a.mtl_buf != null and b.mtl_buf != null and out.mtl_buf != null and
        (a.byte_offset & 15) == 0 and (b.byte_offset & 15) == 0 and (out.byte_offset & 15) == 0 and
        inner_bytes >= 16 and (inner_bytes & 15) == 0)
    {
        const inner_v: u32 = @intCast(inner_bytes >> 4);
        const params_v: QsConcatParams = .{ .outer = outer, .a_dim = a_dim, .b_dim = b_dim, .inner = inner_v };
        const pso_v = try getGroupOpsCopyPso(dev, cache, "qs_concat2_vec16");
        try enc.bindPipeline(ticket, pso_v);
        try enc.setTensorReadOnly(a, 0);
        try enc.setTensorReadOnly(b, 1);
        try enc.setTensor(out, 2);
        try enc.setValue(QsConcatParams, &params_v, 3);
        const tg_x = @min(inner_v, 256);
        const tg_y = @min(total_rows, 256 / tg_x);
        try enc.launchThreads(ticket, .{ inner_v, total_rows, 1 }, .{ tg_x, tg_y, 1 });
        return;
    }

    const params: QsConcatParams = .{ .outer = outer, .a_dim = a_dim, .b_dim = b_dim, .inner = inner };
    const fn_name: [:0]const u8 = switch (a.dtype) {
        .int8, .uint8, .bool_ => "qs_concat2_u8",
        .bfloat16, .float16, .uint16, .int16 => "qs_concat2_u16",
        .float32, .int32, .uint32 => "qs_concat2_u32",
        else => return Error.InvalidDType,
    };
    const pso = try getGroupOpsCopyPso(dev, cache, fn_name);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(b, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsConcatParams, &params, 3);
    try enc.launchThreads(ticket, .{ total, 1, 1 }, .{ @min(total, 256), 1, 1 });
}

/// N-way concatenation along arbitrary `axis` (`inputs.len >= 1`).
/// Supports `u8`/`i8`/`bool_`, `u16`/`i16`/`f16`/`bf16`, `u32`/`i32`/`f32`,
/// with a 128-bit `uint4` coalesced fast path when `inner * byteSize` is 16-byte aligned.
pub fn concatAxis(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    inputs: []const Tensor,
    out: Tensor,
    axis: usize,
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    if (inputs.len == 0) return Error.InvalidShape;
    const first = inputs[0];
    if (first.ndim == 0 or axis >= first.ndim) return Error.InvalidShape;
    if (out.dtype != first.dtype) return Error.InvalidDType;
    if (!out.isRowContiguous() or out.ndim != first.ndim) return Error.InvalidShape;

    var outer_u: usize = 1;
    for (0..axis) |d| {
        if (out.shape[d] != first.shape[d]) return Error.InvalidShape;
        outer_u = std.math.mul(usize, outer_u, @intCast(first.shape[d])) catch return Error.InvalidShape;
    }
    var inner_u: usize = 1;
    for (axis + 1..first.ndim) |d| {
        if (out.shape[d] != first.shape[d]) return Error.InvalidShape;
        inner_u = std.math.mul(usize, inner_u, @intCast(first.shape[d])) catch return Error.InvalidShape;
    }

    var total_axis_dim: u32 = 0;
    for (inputs) |inp| {
        if (inp.dtype != first.dtype) return Error.InvalidDType;
        if (!inp.isRowContiguous() or inp.ndim != first.ndim) return Error.InvalidShape;
        for (0..first.ndim) |d| {
            if (d != axis and inp.shape[d] != first.shape[d]) return Error.InvalidShape;
        }
        const ax_d: u32 = std.math.cast(u32, inp.shape[axis]) orelse return Error.InvalidShape;
        total_axis_dim = std.math.add(u32, total_axis_dim, ax_d) catch return Error.InvalidShape;
    }
    if (out.shape[axis] != @as(i32, @intCast(total_axis_dim))) return Error.InvalidShape;

    const outer: u32 = std.math.cast(u32, outer_u) orelse return Error.InvalidShape;
    const inner: u32 = std.math.cast(u32, inner_u) orelse return Error.InvalidShape;
    if (outer == 0 or inner == 0 or total_axis_dim == 0) return;

    // 2-input fast path in a single dispatch.
    if (inputs.len == 2) {
        return concatAxis2(
            dev,
            cache,
            enc,
            inputs[0],
            inputs[1],
            out,
            outer,
            @intCast(inputs[0].shape[axis]),
            @intCast(inputs[1].shape[axis]),
            inner,
        );
    }

    const elem_bytes = first.dtype.byteSize();
    const inner_bytes = std.math.mul(usize, @as(usize, inner), elem_bytes) catch return Error.InvalidShape;
    const out_al16 = out.mtl_buf != null and (out.byte_offset & 15) == 0 and inner_bytes >= 16 and (inner_bytes & 15) == 0;
    const scalar_fn: [:0]const u8 = switch (first.dtype) {
        .int8, .uint8, .bool_ => "qs_concat_place_u8",
        .bfloat16, .float16, .uint16, .int16 => "qs_concat_place_u16",
        .float32, .int32, .uint32 => "qs_concat_place_u32",
        else => return Error.InvalidDType,
    };

    var dst_off: u32 = 0;
    for (inputs) |inp| {
        const src_dim: u32 = @intCast(inp.shape[axis]);
        if (src_dim == 0) continue;
        const rows = std.math.mul(u32, outer, src_dim) catch return Error.InvalidShape;
        if (out_al16 and inp.mtl_buf != null and (inp.byte_offset & 15) == 0) {
            const inner_v: u32 = @intCast(inner_bytes >> 4);
            const params_v: QsConcatPlaceParams = .{
                .outer = outer,
                .src_dim = src_dim,
                .dst_dim = total_axis_dim,
                .dst_off = dst_off,
                .inner = inner_v,
            };
            const pso_v = try getGroupOpsLayoutPso(dev, cache, "qs_concat_place_vec16");
            try enc.bindPipeline(ticket, pso_v);
            try enc.setTensorReadOnly(inp, 0);
            try enc.setTensor(out, 1);
            try enc.setValue(QsConcatPlaceParams, &params_v, 2);
            const tg_x = @min(inner_v, 256);
            const tg_y = @min(rows, 256 / tg_x);
            try enc.launchThreads(ticket, .{ inner_v, rows, 1 }, .{ tg_x, tg_y, 1 });
        } else {
            const params: QsConcatPlaceParams = .{
                .outer = outer,
                .src_dim = src_dim,
                .dst_dim = total_axis_dim,
                .dst_off = dst_off,
                .inner = inner,
            };
            const pso = try getGroupOpsLayoutPso(dev, cache, scalar_fn);
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(inp, 0);
            try enc.setTensor(out, 1);
            try enc.setValue(QsConcatPlaceParams, &params, 2);
            const tg_x = @min(inner, 256);
            const tg_y = @min(rows, 256 / tg_x);
            try enc.launchThreads(ticket, .{ inner, rows, 1 }, .{ tg_x, tg_y, 1 });
        }
        dst_off += src_dim;
    }
}

pub const ElemOp = enum(u32) {
    add = 0,
    mul = 1,
    silu_mul = 2,
    sub = 3,
    div = 4,
};

const QsBcastElemParams = extern struct {
    total: u32,
    ndim: u32,
    op: u32,
    _pad: u32 = 0,
    shape: [8]i32,
    a_strides: [8]i64,
    b_strides: [8]i64,
};

pub fn elemwiseBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    op: enum(u32) { add = 0, mul = 1, silu_mul = 2 },
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    if (a.dtype != .bfloat16 or b.dtype != .bfloat16 or out.dtype != .bfloat16) return Error.InvalidDType;
    if (!a.isRowContiguous() or !b.isRowContiguous() or !out.isRowContiguous()) return Error.InvalidShape;
    const count: u32 = std.math.cast(u32, a.elemCount()) orelse return Error.InvalidShape;
    if (b.elemCount() != count or out.elemCount() != count) return Error.InvalidShape;
    if (count == 0) return;
    const params: QsElemParams = .{ .count = count, .op = @intFromEnum(op), .val_f = 0, .val_u = 0 };
    if (count >= 8 and count <= 0xFFFF_FFF8 and (a.byte_offset & 7) == 0 and (b.byte_offset & 7) == 0 and (out.byte_offset & 7) == 0) {
        const pso_v8 = try getGroupOpsLayoutPso(dev, cache, "qs_elemwise_bf16_v8");
        const n_v8: u32 = (count + 7) >> 3;
        try enc.bindPipeline(ticket, pso_v8);
        try enc.setTensorReadOnly(a, 0);
        try enc.setTensorReadOnly(b, 1);
        try enc.setTensor(out, 2);
        try enc.setValue(QsElemParams, &params, 3);
        try enc.launchThreads(ticket, .{ n_v8, 1, 1 }, .{ @min(n_v8, 256), 1, 1 });
        return;
    }
    const pso = try getGroupOpsLayoutPso(dev, cache, "qs_elemwise_bf16");
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(b, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsElemParams, &params, 3);
    try enc.launchThreads(ticket, .{ count, 1, 1 }, .{ @min(count, 256), 1, 1 });
}

/// Broadcast-aware elementwise binary op (`bf16` or `f32`, supports add/mul/silu_mul/sub/div).
pub fn elemwiseBroadcast(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    op: ElemOp,
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    if (a.dtype != b.dtype or out.dtype != a.dtype) return Error.InvalidDType;
    if (out.ndim == 0 or out.ndim > 8) return Error.InvalidShape;
    if (a.ndim > out.ndim or b.ndim > out.ndim or !out.isRowContiguous()) return Error.InvalidShape;
    const total: u32 = std.math.cast(u32, out.elemCount()) orelse return Error.InvalidShape;
    if (total == 0) return;

    // Fast path when contiguous, identical shape, bf16, and op in {add, mul, silu_mul}
    if (a.dtype == .bfloat16 and a.isRowContiguous() and b.isRowContiguous() and
        a.ndim == out.ndim and b.ndim == out.ndim and
        std.mem.eql(i32, a.shape[0..a.ndim], out.shape[0..out.ndim]) and
        std.mem.eql(i32, b.shape[0..b.ndim], out.shape[0..out.ndim]) and
        (op == .add or op == .mul or op == .silu_mul))
    {
        return elemwiseBf16(dev, cache, enc, a, b, out, switch (op) {
            .add => .add,
            .mul => .mul,
            .silu_mul => .silu_mul,
            else => unreachable,
        });
    }

    var a_st: [8]i64 = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var b_st: [8]i64 = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const out_nd: usize = out.ndim;
    for (0..out_nd) |i| {
        const od = out.shape[i];
        if (i + a.ndim >= out_nd) {
            const ai = i + a.ndim - out_nd;
            const ad = a.shape[ai];
            if (ad == od) {
                a_st[i] = a.strides[ai];
            } else if (ad == 1) {
                a_st[i] = 0;
            } else {
                return Error.InvalidShape;
            }
        }
        if (i + b.ndim >= out_nd) {
            const bi = i + b.ndim - out_nd;
            const bd = b.shape[bi];
            if (bd == od) {
                b_st[i] = b.strides[bi];
            } else if (bd == 1) {
                b_st[i] = 0;
            } else {
                return Error.InvalidShape;
            }
        }
    }
    const fn_name: [:0]const u8 = switch (a.dtype) {
        .bfloat16 => "qs_elemwise_bcast_bf16",
        .float32 => "qs_elemwise_bcast_f32",
        else => return Error.InvalidDType,
    };
    const params: QsBcastElemParams = .{
        .total = total,
        .ndim = out.ndim,
        .op = @intFromEnum(op),
        .shape = out.shape,
        .a_strides = a_st,
        .b_strides = b_st,
    };
    const pso = try getGroupOpsLayoutPso(dev, cache, fn_name);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(b, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsBcastElemParams, &params, 3);
    try enc.launchThreads(ticket, .{ total, 1, 1 }, .{ @min(total, 256), 1, 1 });
}

pub fn fillBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    out: Tensor,
    value: f32,
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    if (out.dtype != .bfloat16) return Error.InvalidDType;
    if (!out.isRowContiguous()) return Error.InvalidShape;
    const count: u32 = std.math.cast(u32, out.elemCount()) orelse return Error.InvalidShape;
    if (count == 0) return;
    const params: QsElemParams = .{ .count = count, .op = 0, .val_f = value, .val_u = 0 };
    if (out.mtl_buf != null and (out.byte_offset & 15) == 0 and count >= 8) {
        const n_vec = ceilDiv(count, 8);
        const pso = try getGroupOpsCopyPso(dev, cache, "qs_fill_bf16_vec8");
        try enc.bindPipeline(ticket, pso);
        try enc.setTensor(out, 0);
        try enc.setValue(QsElemParams, &params, 1);
        try enc.launchThreads(ticket, .{ n_vec, 1, 1 }, .{ @min(n_vec, 256), 1, 1 });
        return;
    }
    const pso = try getGroupOpsCopyPso(dev, cache, "qs_fill_bf16");
    try enc.bindPipeline(ticket, pso);
    try enc.setTensor(out, 0);
    try enc.setValue(QsElemParams, &params, 1);
    try enc.launchThreads(ticket, .{ count, 1, 1 }, .{ @min(count, 256), 1, 1 });
}

pub fn fillU32(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    out: Tensor,
    value: u32,
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    if (out.dtype != .uint32 and out.dtype != .int32) return Error.InvalidDType;
    if (!out.isRowContiguous()) return Error.InvalidShape;
    const count: u32 = std.math.cast(u32, out.elemCount()) orelse return Error.InvalidShape;
    if (count == 0) return;
    const params: QsElemParams = .{ .count = count, .op = 0, .val_f = 0, .val_u = value };
    if (out.mtl_buf != null and (out.byte_offset & 15) == 0 and count >= 64) {
        const n_vec16 = ceilDiv(count, 16);
        const pso = try getGroupOpsCopyPso(dev, cache, "qs_fill_u32_vec16");
        try enc.bindPipeline(ticket, pso);
        try enc.setTensor(out, 0);
        try enc.setValue(QsElemParams, &params, 1);
        try enc.launchThreads(ticket, .{ n_vec16, 1, 1 }, .{ @min(n_vec16, 256), 1, 1 });
        return;
    }
    if (out.mtl_buf != null and (out.byte_offset & 15) == 0 and count >= 4) {
        const n_vec = ceilDiv(count, 4);
        const pso = try getGroupOpsCopyPso(dev, cache, "qs_fill_u32_vec4");
        try enc.bindPipeline(ticket, pso);
        try enc.setTensor(out, 0);
        try enc.setValue(QsElemParams, &params, 1);
        try enc.launchThreads(ticket, .{ n_vec, 1, 1 }, .{ @min(n_vec, 256), 1, 1 });
        return;
    }
    const pso = try getGroupOpsCopyPso(dev, cache, "qs_fill_u32");
    try enc.bindPipeline(ticket, pso);
    try enc.setTensor(out, 0);
    try enc.setValue(QsElemParams, &params, 1);
    try enc.launchThreads(ticket, .{ count, 1, 1 }, .{ @min(count, 256), 1, 1 });
}

pub fn fillF32(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    out: Tensor,
    value: f32,
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    if (out.dtype != .float32) return Error.InvalidDType;
    if (!out.isRowContiguous()) return Error.InvalidShape;
    const count: u32 = std.math.cast(u32, out.elemCount()) orelse return Error.InvalidShape;
    if (count == 0) return;
    const params: QsElemParams = .{ .count = count, .op = 0, .val_f = value, .val_u = @bitCast(value) };
    if (out.mtl_buf != null and (out.byte_offset & 15) == 0 and count >= 64) {
        const n_vec16 = ceilDiv(count, 16);
        const pso = try getGroupOpsCopyPso(dev, cache, "qs_fill_u32_vec16");
        try enc.bindPipeline(ticket, pso);
        try enc.setTensor(out, 0);
        try enc.setValue(QsElemParams, &params, 1);
        try enc.launchThreads(ticket, .{ n_vec16, 1, 1 }, .{ @min(n_vec16, 256), 1, 1 });
        return;
    }
    if (out.mtl_buf != null and (out.byte_offset & 15) == 0 and count >= 4) {
        const n_vec = ceilDiv(count, 4);
        const pso = try getGroupOpsCopyPso(dev, cache, "qs_fill_f32_vec4");
        try enc.bindPipeline(ticket, pso);
        try enc.setTensor(out, 0);
        try enc.setValue(QsElemParams, &params, 1);
        try enc.launchThreads(ticket, .{ n_vec, 1, 1 }, .{ @min(n_vec, 256), 1, 1 });
        return;
    }
    const pso = try getGroupOpsCopyPso(dev, cache, "qs_fill_f32");
    try enc.bindPipeline(ticket, pso);
    try enc.setTensor(out, 0);
    try enc.setValue(QsElemParams, &params, 1);
    try enc.launchThreads(ticket, .{ count, 1, 1 }, .{ @min(count, 256), 1, 1 });
}

pub fn fillAny(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    out: Tensor,
    value: f32,
) Error!void {
    return switch (out.dtype) {
        .bfloat16 => fillBf16(dev, cache, enc, out, value),
        .float32 => fillF32(dev, cache, enc, out, value),
        .int32 => blk_i: {
            if (!std.math.isFinite(value) or value < -2147483648.0 or value > 2147483520.0) return Error.InvalidShape;
            break :blk_i fillU32(dev, cache, enc, out, @bitCast(@as(i32, @intFromFloat(value))));
        },
        .uint32 => blk_u: {
            if (!std.math.isFinite(value) or value < 0.0 or value > 4294967040.0) return Error.InvalidShape;
            break :blk_u fillU32(dev, cache, enc, out, @intFromFloat(value));
        },
        else => Error.InvalidDType,
    };
}

pub fn cast(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    if (!src.isRowContiguous() or !dst.isRowContiguous()) return Error.InvalidShape;
    const count: u32 = std.math.cast(u32, src.elemCount()) orelse return Error.InvalidShape;
    if (dst.elemCount() != count) return Error.InvalidShape;
    if (count == 0) return;
    const fn_name: [:0]const u8 = if (src.dtype == .bfloat16 and dst.dtype == .float32)
        "qs_cast_bf16_to_f32"
    else if (src.dtype == .float32 and dst.dtype == .bfloat16)
        "qs_cast_f32_to_bf16"
    else if ((src.dtype == .int32 or src.dtype == .uint32) and (dst.dtype == .int32 or dst.dtype == .uint32))
        "qs_cast_u32_to_u32"
    else if (src.dtype == .int32 and dst.dtype == .float32)
        "qs_cast_i32_to_f32"
    else if (src.dtype == .float32 and dst.dtype == .int32)
        "qs_cast_f32_to_i32"
    else if (src.dtype == .int32 and dst.dtype == .bfloat16)
        "qs_cast_i32_to_bf16"
    else if (src.dtype == .bfloat16 and dst.dtype == .int32)
        "qs_cast_bf16_to_i32"
    else
        return Error.InvalidDType;
    const params: QsElemParams = .{ .count = count, .op = 0, .val_f = 0, .val_u = 0 };
    const pso = try getGroupOpsCopyPso(dev, cache, fn_name);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsElemParams, &params, 2);
    try enc.launchThreads(ticket, .{ count, 1, 1 }, .{ @min(count, 256), 1, 1 });
}

pub fn sigmoid(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    if (src.dtype != dst.dtype) return Error.InvalidDType;
    if (!src.isRowContiguous() or !dst.isRowContiguous()) return Error.InvalidShape;
    const count: u32 = std.math.cast(u32, src.elemCount()) orelse return Error.InvalidShape;
    if (dst.elemCount() != count) return Error.InvalidShape;
    if (count == 0) return;
    const fn_name: [:0]const u8 = switch (src.dtype) {
        .bfloat16 => if (types.isMlxMathOrder()) "qs_sigmoid_mlx_bf16" else "qs_sigmoid_bf16",
        .float32 => if (types.isMlxMathOrder()) "qs_sigmoid_mlx_f32" else "qs_sigmoid_f32",
        else => return Error.InvalidDType,
    };
    const params: QsElemParams = .{ .count = count, .op = 0, .val_f = 0, .val_u = 0 };
    const pso = try getGroupOpsLayoutPso(dev, cache, fn_name);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsElemParams, &params, 2);
    try enc.launchThreads(ticket, .{ count, 1, 1 }, .{ @min(count, 256), 1, 1 });
}

pub fn tileBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    outer: u32,
    inner: u32,
    reps: u32,
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    if (src.dtype != .bfloat16 or dst.dtype != .bfloat16) return Error.InvalidDType;
    if (!src.isRowContiguous() or !dst.isRowContiguous()) return Error.InvalidShape;
    const total = std.math.mul(u32, outer, std.math.mul(u32, reps, inner) catch return Error.InvalidShape) catch return Error.InvalidShape;
    if (total == 0) return;
    const need_src = std.math.mul(usize, @as(usize, outer), @as(usize, inner)) catch return Error.InvalidShape;
    if (src.elemCount() < need_src or dst.elemCount() < total) return Error.InvalidShape;
    const params: QsTileParams = .{ .outer = outer, .inner = inner, .reps = reps };
    const pso = try getGroupOpsCopyPso(dev, cache, "qs_tile_bf16");
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsTileParams, &params, 2);
    try enc.launchThreads(ticket, .{ total, 1, 1 }, .{ @min(total, 256), 1, 1 });
}

pub fn copyStrided(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    if (src.dtype != dst.dtype) return Error.InvalidDType;
    if (src.ndim == 0 or src.ndim > 8 or !dst.isRowContiguous()) return Error.InvalidShape;
    const total: u32 = std.math.cast(u32, src.elemCount()) orelse return Error.InvalidShape;
    if (dst.elemCount() != total) return Error.InvalidShape;
    if (total == 0) return;

    // Normalize & coalesce dimensions: strip size-1 axes and merge adjacent contiguous axes
    // (`strides[d-1] == strides[d] * shape[d]`) so trailing size-1 dims and split-contig dims
    // hit vectorized 128-bit / bf16x4 / tiled-transpose / 2D/3D paths instead of scalar N-D copy.
    var c_shape: [8]i32 = @splat(1);
    var c_strides: [8]i64 = @splat(0);
    var c_ndim: usize = 0;
    for (0..src.ndim) |di| {
        const dim = src.shape[di];
        if (dim <= 1) continue;
        const st = src.strides[di];
        if (c_ndim > 0) {
            const prev_dim = c_shape[c_ndim - 1];
            const prev_st = c_strides[c_ndim - 1];
            if (std.math.mul(i64, st, @as(i64, dim))) |exp_prev| {
                if (prev_st == exp_prev) {
                    if (std.math.mul(i32, prev_dim, dim)) |merged_dim| {
                        c_shape[c_ndim - 1] = merged_dim;
                        c_strides[c_ndim - 1] = st;
                        continue;
                    } else |_| {}
                }
            } else |_| {}
        }
        c_shape[c_ndim] = dim;
        c_strides[c_ndim] = st;
        c_ndim += 1;
    }
    if (c_ndim == 0) {
        c_ndim = 1;
        c_shape[0] = 1;
        c_strides[0] = 0;
    }

    const last = c_ndim - 1;
    const cols_i = c_shape[last];
    const elem_bytes = src.dtype.byteSize();

    // Dtype-agnostic 128-bit (uint4) vectorized fast path whenever innermost dimension is
    // contiguous and row_bytes is a non-zero multiple of 16 (covers i8/u8 prequantized Q
    // slices `[1, 16, S, 256]`, bf16/f16 K/V/QKV, and f32/i32 scales at full DRAM BW!).
    if (c_strides[last] == 1 and cols_i > 0 and elem_bytes > 0) {
        const cols_u: usize = @intCast(cols_i);
        const row_bytes_opt = std.math.mul(usize, cols_u, elem_bytes) catch null;
        if (row_bytes_opt) |row_bytes| {
            if (row_bytes >= 16 and (row_bytes & 15) == 0) {
                const cols_v16_opt = std.math.cast(u32, row_bytes >> 4);
                const cols_v16_i32_opt = std.math.cast(i32, row_bytes >> 4);
                if (cols_v16_opt != null and cols_v16_i32_opt != null) {
                    const cols_v16 = cols_v16_opt.?;
                    const rows: u32 = total / @as(u32, @intCast(cols_i));

                    // Check if outer dimensions collapse to a single 2D row stride.
                    var collapsible_2d = true;
                    var row_stride_elems: i64 = @intCast(cols_i);
                    var expected_stride: ?i64 = null;
                    var d: usize = last;
                    while (d > 0) {
                        d -= 1;
                        const dim = c_shape[d];
                        if (dim <= 1) continue;
                        if (expected_stride) |exp_s| {
                            if (c_strides[d] != exp_s) {
                                collapsible_2d = false;
                                break;
                            }
                            expected_stride = std.math.mul(i64, exp_s, @as(i64, dim)) catch {
                                collapsible_2d = false;
                                break;
                            };
                        } else {
                            row_stride_elems = c_strides[d];
                            expected_stride = std.math.mul(i64, row_stride_elems, @as(i64, dim)) catch {
                                collapsible_2d = false;
                                break;
                            };
                        }
                    }

                    const eb_i64: i64 = @intCast(elem_bytes);
                    const tg_x = @min(cols_v16, 256);
                    const tg_y = @min(rows, 256 / tg_x);
                    if (collapsible_2d) {
                        if (std.math.mul(i64, row_stride_elems, eb_i64)) |row_stride_bytes| {
                            const p2d: QsCopyStrided2dParams = .{
                                .rows = rows,
                                .cols_v4 = cols_v16,
                                .src_row_stride = row_stride_bytes,
                            };
                            const pso2d = try getGroupOpsLayoutPso(dev, cache, "qs_copy_strided_2d_vec16");
                            try enc.bindPipeline(ticket, pso2d);
                            try enc.setTensorReadOnly(src, 0);
                            try enc.setTensor(dst, 1);
                            try enc.setValue(QsCopyStrided2dParams, &p2d, 2);
                            try enc.launchThreads(ticket, .{ cols_v16, rows, 1 }, .{ tg_x, tg_y, 1 });
                            return;
                        } else |_| {}
                    } else {
                        var byte_strides: [8]i64 = @splat(0);
                        var strides_ok = true;
                        for (0..last) |si| {
                            byte_strides[si] = std.math.mul(i64, c_strides[si], eb_i64) catch {
                                strides_ok = false;
                                break;
                            };
                        }
                        if (strides_ok) {
                            var shape_v16 = c_shape;
                            shape_v16[last] = cols_v16_i32_opt.?;
                            const pnd: QsStridedCopyParams = .{
                                .total = rows,
                                .ndim = @intCast(c_ndim),
                                .shape = shape_v16,
                                .strides = byte_strides,
                            };
                            const psond = try getGroupOpsLayoutPso(dev, cache, "qs_copy_strided_nd_vec16");
                            try enc.bindPipeline(ticket, psond);
                            try enc.setTensorReadOnly(src, 0);
                            try enc.setTensor(dst, 1);
                            try enc.setValue(QsStridedCopyParams, &pnd, 2);
                            try enc.launchThreads(ticket, .{ cols_v16, rows, 1 }, .{ tg_x, tg_y, 1 });
                            return;
                        }
                    }
                }
            }
        }
    }

    // Vectorized bf16x4 / u16x4 fast path whenever innermost dimension is contiguous & a multiple of 4.
    const is_u16 = switch (src.dtype) {
        .bfloat16, .float16, .uint16, .int16 => true,
        else => false,
    };
    if (is_u16 and c_strides[last] == 1 and cols_i >= 4 and (cols_i & 3) == 0) {
        const cols: u32 = @intCast(cols_i);
        const cols_v4: u32 = cols >> 2;
        const rows: u32 = total / cols;

        // Check if outer dimensions collapse to a single 2D row stride (e.g. [S, 14464] -> [S, 4096],
        // [1, S, 4096], or contiguous-outer [B, S, 4096]).
        var collapsible_2d = true;
        var row_stride: i64 = @intCast(cols);
        var expected_stride: ?i64 = null;
        var d: usize = last;
        while (d > 0) {
            d -= 1;
            const dim = c_shape[d];
            if (dim <= 1) continue;
            if (expected_stride) |exp_s| {
                if (c_strides[d] != exp_s) {
                    collapsible_2d = false;
                    break;
                }
                expected_stride = std.math.mul(i64, exp_s, @as(i64, dim)) catch {
                    collapsible_2d = false;
                    break;
                };
            } else {
                row_stride = c_strides[d];
                expected_stride = std.math.mul(i64, row_stride, @as(i64, dim)) catch {
                    collapsible_2d = false;
                    break;
                };
            }
        }

        const tg_x = @min(cols_v4, 256);
        const tg_y = @min(rows, 256 / tg_x);
        if (collapsible_2d) {
            const p2d: QsCopyStrided2dParams = .{
                .rows = rows,
                .cols_v4 = cols_v4,
                .src_row_stride = row_stride,
            };
            const pso2d = try getGroupOpsLayoutPso(dev, cache, "qs_copy_strided_2d_bf16x4");
            try enc.bindPipeline(ticket, pso2d);
            try enc.setTensorReadOnly(src, 0);
            try enc.setTensor(dst, 1);
            try enc.setValue(QsCopyStrided2dParams, &p2d, 2);
            try enc.launchThreads(ticket, .{ cols_v4, rows, 1 }, .{ tg_x, tg_y, 1 });
            return;
        }

        // General N-D inner-contiguous bf16x4 fast path (e.g. [B, H, S, 256] transposes).
        const pnd: QsStridedCopyParams = .{
            .total = rows,
            .ndim = @intCast(c_ndim),
            .shape = c_shape,
            .strides = c_strides,
        };
        const psond = try getGroupOpsLayoutPso(dev, cache, "qs_copy_strided_nd_bf16x4");
        try enc.bindPipeline(ticket, psond);
        try enc.setTensorReadOnly(src, 0);
        try enc.setTensor(dst, 1);
        try enc.setValue(QsStridedCopyParams, &pnd, 2);
        try enc.launchThreads(ticket, .{ cols_v4, rows, 1 }, .{ tg_x, tg_y, 1 });
        return;
    }

    // Fast non-unit-inner-stride paths for u16/bf16/f16:
    // 1) Coalesced 32x32 shared-memory tiled transpose for 2D / batched-2D transposes (R, C >= 8)
    // 2) Division-free 2D and 3D strided copies
    if (is_u16) {
        if (c_ndim == 2 and c_strides[0] == 1 and c_shape[0] >= 8 and c_shape[1] >= 8) {
            const r: u32 = @intCast(c_shape[0]);
            const c_len: u32 = @intCast(c_shape[1]);
            const pt: QsTransposeTiledU16Params = .{
                .B = 1,
                .R = r,
                .C = c_len,
                .stride_b = 0,
                .stride_c = c_strides[1],
            };
            const pso_t = try getGroupOpsLayoutPso(dev, cache, "qs_transpose_tiled_u16");
            try enc.bindPipeline(ticket, pso_t);
            try enc.setTensorReadOnly(src, 0);
            try enc.setTensor(dst, 1);
            try enc.setValue(QsTransposeTiledU16Params, &pt, 2);
            try enc.launchThreadgroups(ticket, .{ (r + 31) >> 5, (c_len + 31) >> 5, 1 }, .{ 32, 8, 1 });
            return;
        }
        if (c_ndim == 3 and c_strides[1] == 1 and c_shape[1] >= 8 and c_shape[2] >= 8) {
            const b: u32 = @intCast(c_shape[0]);
            const r: u32 = @intCast(c_shape[1]);
            const c_len: u32 = @intCast(c_shape[2]);
            const pt: QsTransposeTiledU16Params = .{
                .B = b,
                .R = r,
                .C = c_len,
                .stride_b = c_strides[0],
                .stride_c = c_strides[2],
            };
            const pso_t = try getGroupOpsLayoutPso(dev, cache, "qs_transpose_tiled_u16");
            try enc.bindPipeline(ticket, pso_t);
            try enc.setTensorReadOnly(src, 0);
            try enc.setTensor(dst, 1);
            try enc.setValue(QsTransposeTiledU16Params, &pt, 2);
            try enc.launchThreadgroups(ticket, .{ (r + 31) >> 5, (c_len + 31) >> 5, b }, .{ 32, 8, 1 });
            return;
        }
        if (c_ndim == 2) {
            const rows: u32 = @intCast(c_shape[0]);
            const cols: u32 = @intCast(c_shape[1]);
            const p2: QsCopyStrided2dGenParams = .{
                .rows = rows,
                .cols = cols,
                .stride0 = c_strides[0],
                .stride1 = c_strides[1],
            };
            const pso2 = try getGroupOpsLayoutPso(dev, cache, "qs_copy_strided_2d_u16");
            const tg_x: u32 = @min(cols, 256);
            const tg_y: u32 = @min(rows, @max(@as(u32, 1), 256 / tg_x));
            try enc.bindPipeline(ticket, pso2);
            try enc.setTensorReadOnly(src, 0);
            try enc.setTensor(dst, 1);
            try enc.setValue(QsCopyStrided2dGenParams, &p2, 2);
            try enc.launchThreads(ticket, .{ cols, rows, 1 }, .{ tg_x, tg_y, 1 });
            return;
        }
        if (c_ndim == 3) {
            const d0: u32 = @intCast(c_shape[0]);
            const d1: u32 = @intCast(c_shape[1]);
            const d2: u32 = @intCast(c_shape[2]);
            const p3: QsCopyStrided3dGenParams = .{
                .d0 = d0,
                .d1 = d1,
                .d2 = d2,
                .stride0 = c_strides[0],
                .stride1 = c_strides[1],
                .stride2 = c_strides[2],
            };
            const pso3 = try getGroupOpsLayoutPso(dev, cache, "qs_copy_strided_3d_u16");
            const tg_x: u32 = @min(d2, 256);
            const tg_y: u32 = @min(d1, @max(@as(u32, 1), 256 / tg_x));
            try enc.bindPipeline(ticket, pso3);
            try enc.setTensorReadOnly(src, 0);
            try enc.setTensor(dst, 1);
            try enc.setValue(QsCopyStrided3dGenParams, &p3, 2);
            try enc.launchThreads(ticket, .{ d2, d1, d0 }, .{ tg_x, tg_y, 1 });
            return;
        }
    }

    const fn_name: [:0]const u8 = switch (src.dtype) {
        .bfloat16, .float16, .uint16, .int16 => "qs_copy_strided_u16",
        .float32, .int32, .uint32 => "qs_copy_strided_u32",
        .int8, .uint8, .bool_ => "qs_copy_strided_u8",
        else => return Error.InvalidDType,
    };
    const params: QsStridedCopyParams = .{
        .total = total,
        .ndim = @intCast(c_ndim),
        .shape = c_shape,
        .strides = c_strides,
    };
    const pso = try getGroupOpsCopyPso(dev, cache, fn_name);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsStridedCopyParams, &params, 2);
    try enc.launchThreads(ticket, .{ total, 1, 1 }, .{ @min(total, 256), 1, 1 });
}

pub const SdpaArg = enum(u8) {
    q = 0,
    k = 1,
    v = 2,
    out = 3,
};

pub const SdpaMetalOnlyRoute = enum(u8) {
    metal = 0,
};

pub const SdpaValidatedDims = struct {
    sdpa: op_contract.SdpaDims,
    k_sb: u64,
    k_sh: u64,
    k_ss: u64,
    v_sb: u64,
    v_sh: u64,
    v_ss: u64,
};

fn sdpaMetalOnlyRoute(dev: Device) Error!SdpaMetalOnlyRoute {
    return switch (dev.vt.kind) {
        .metal => .metal,
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn sdpaCoreDims(
    qf: op_contract.ArgFacts,
    kf: op_contract.ArgFacts,
    vf: op_contract.ArgFacts,
    of: op_contract.ArgFacts,
) op_contract.Error!SdpaValidatedDims {
    const sd = try op_contract.sdpaDims(qf, kf, vf, of);
    if (sd.D == 0 or sd.D > 256) return error.InvalidShape;
    if (kf.strides[0] < 0 or kf.strides[1] < 0 or kf.strides[2] < 0) return error.InvalidShape;
    if (vf.strides[0] < 0 or vf.strides[1] < 0 or vf.strides[2] < 0) return error.InvalidShape;
    return .{
        .sdpa = sd,
        .k_sb = @intCast(kf.strides[0]),
        .k_sh = @intCast(kf.strides[1]),
        .k_ss = @intCast(kf.strides[2]),
        .v_sb = @intCast(vf.strides[0]),
        .v_sh = @intCast(vf.strides[1]),
        .v_ss = @intCast(vf.strides[2]),
    };
}

fn denseSdpaDims(
    facts: *const op_contract.Facts(SdpaArg),
    _: void,
) op_contract.Error!op_contract.Need(SdpaArg, SdpaValidatedDims) {
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    const dims = try sdpaCoreDims(qf, kf, vf, of);
    return .{
        .dims = dims,
        .elems = .init(.{
            .q = dims.sdpa.q_elems,
            .k = dims.sdpa.k_elems,
            .v = dims.sdpa.k_elems,
            .out = dims.sdpa.q_elems,
        }),
    };
}

pub const dense_sdpa_bf16_contract: op_contract.OpContract(
    SdpaArg,
    SdpaMetalOnlyRoute,
    void,
    SdpaValidatedDims,
) = .{
    .args = .init(.{
        .q = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .k = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(SdpaArg.q),
            .layout = .init(.{ .metal = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
        .v = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(SdpaArg.q),
            .layout = .init(.{ .metal = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(SdpaArg.q),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{"qs_dense_sdpa_mlx_bf16"},
    }),
    .dims = denseSdpaDims,
};

fn dispatchDenseSdpaKernel(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    scale: f32,
    is_causal: bool,
    causal_offset: u32,
    dims: SdpaValidatedDims,
    ticket: anytype,
) Error!void {
    const d = dims.sdpa;
    if (d.B == 0 or d.HQ == 0 or d.SQ == 0 or d.SK == 0) return;

    const params: QsSdpaParams = .{
        .B = d.B,
        .HQ = d.HQ,
        .HKV = d.HKV,
        .SQ = d.SQ,
        .SK = d.SK,
        .D = d.D,
        .causal_offset = causal_offset,
        .is_causal = if (is_causal) 1 else 0,
        .scale = scale,
        .n_splits = 1,
        .k_sb = dims.k_sb,
        .k_sh = dims.k_sh,
        .k_ss = dims.k_ss,
        .v_sb = dims.v_sb,
        .v_sh = dims.v_sh,
        .v_ss = dims.v_ss,
    };
    const pso = try getGroupOpsSdpaPso(dev, cache, "qs_dense_sdpa_mlx_bf16");
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensor(out, 3);
    try enc.setValue(QsSdpaParams, &params, 4);
    try enc.launchThreadgroups(ticket, .{ d.SQ, d.HQ, d.B }, .{ 1024, 1, 1 });
}

fn dispatchDenseSdpaMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    scale: f32,
    is_causal: bool,
    causal_offset: u32,
    val: op_contract.Validated(SdpaMetalOnlyRoute, SdpaValidatedDims),
) Error!void {
    return dispatchDenseSdpaKernel(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, val.dims, val.ticket());
}

/// Deterministic dense GQA SDPA (`Q [B, HQ, SQ, D]`, `K/V [B, HKV, SK, D]`, `D <= 256`).
pub fn denseSdpaBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    scale: f32,
    is_causal: bool,
    causal_offset: u32,
) Error!void {
    const r = try sdpaMetalOnlyRoute(dev);
    const facts: op_contract.Facts(SdpaArg) = .init(.{
        .q = q.facts(),
        .k = k.facts(),
        .v = v.facts(),
        .out = out.facts(),
    });
    const val = try op_contract.validate(&dense_sdpa_bf16_contract, r, &facts, {});
    switch (val.route) {
        .metal => try dispatchDenseSdpaMetal(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, val),
    }
}

pub const DenseSdpa2PassArg = enum(u8) {
    q = 0,
    k = 1,
    v = 2,
    partial_o = 3,
    partial_m = 4,
    partial_l = 5,
    out = 6,
};

pub const DenseSdpa2PassDims = struct {
    base: SdpaValidatedDims,
    blocks: u32,
    tg_y: u32,
    tg_z: u32,
    grid_x: u32,
    grid_y: u32,
};

fn denseSdpa2PassDims(
    facts: *const op_contract.Facts(DenseSdpa2PassArg),
    blocks: u32,
) op_contract.Error!op_contract.Need(DenseSdpa2PassArg, DenseSdpa2PassDims) {
    if (blocks == 0) return error.InvalidShape;
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    const base = try sdpaCoreDims(qf, kf, vf, of);
    const d = base.sdpa;

    const b_hq = try op_contract.checkedMulU64(d.B, d.HQ);
    const bh_sq = try op_contract.checkedMulU64(b_hq, d.SQ);
    const ml_need = try op_contract.checkedMulU64(bh_sq, blocks);
    const po_need = try op_contract.checkedMulU64(ml_need, d.D);

    const gqa = d.HQ / d.HKV;
    const tg_y: u32 = if (gqa > 0 and gqa <= 16) gqa else 1;
    const tg_z: u32 = if (d.SQ > 0 and d.SQ <= 8 and tg_y * d.SQ <= 32) d.SQ else 1;
    const grid_x = d.HKV * (gqa / tg_y);
    const grid_y = std.math.mul(u32, d.B, d.SQ / tg_z) catch return error.InvalidShape;

    return .{
        .dims = .{
            .base = base,
            .blocks = blocks,
            .tg_y = tg_y,
            .tg_z = tg_z,
            .grid_x = grid_x,
            .grid_y = grid_y,
        },
        .elems = .init(.{
            .q = d.q_elems,
            .k = d.k_elems,
            .v = d.k_elems,
            .partial_o = po_need,
            .partial_m = ml_need,
            .partial_l = ml_need,
            .out = d.q_elems,
        }),
    };
}

pub const dense_sdpa_mlx_2pass_bf16_contract: op_contract.OpContract(
    DenseSdpa2PassArg,
    SdpaMetalOnlyRoute,
    u32,
    DenseSdpa2PassDims,
) = .{
    .args = .init(.{
        .q = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .k = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(DenseSdpa2PassArg.q),
            .layout = .init(.{ .metal = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
        .v = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(DenseSdpa2PassArg.q),
            .layout = .init(.{ .metal = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
        .partial_o = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(DenseSdpa2PassArg.q),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .partial_m = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .partial_l = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(DenseSdpa2PassArg.q),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{
            "qs_dense_sdpa_mlx_2pass_1_bf16",
            "qs_dense_sdpa_mlx_2pass_2_bf16",
        },
    }),
    .dims = denseSdpa2PassDims,
};

fn dispatchDenseSdpa2PassMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    partial_o: Tensor,
    partial_m: Tensor,
    partial_l: Tensor,
    out: Tensor,
    scale: f32,
    is_causal: bool,
    causal_offset: u32,
    val: op_contract.Validated(SdpaMetalOnlyRoute, DenseSdpa2PassDims),
) Error!void {
    const d = val.dims.base.sdpa;
    if (d.B == 0 or d.HQ == 0 or d.SQ == 0 or d.SK == 0) return;

    const params: QsSdpaParams = .{
        .B = d.B,
        .HQ = d.HQ,
        .HKV = d.HKV,
        .SQ = d.SQ,
        .SK = d.SK,
        .D = d.D,
        .causal_offset = causal_offset,
        .is_causal = if (is_causal) 1 else 0,
        .scale = scale,
        .n_splits = val.dims.blocks,
        .k_sb = val.dims.base.k_sb,
        .k_sh = val.dims.base.k_sh,
        .k_ss = val.dims.base.k_ss,
        .v_sb = val.dims.base.v_sb,
        .v_sh = val.dims.base.v_sh,
        .v_ss = val.dims.base.v_ss,
    };

    const ticket = val.ticket();
    const pso1 = try getGroupOpsSdpaPso(dev, cache, "qs_dense_sdpa_mlx_2pass_1_bf16");
    try enc.bindPipeline(ticket, pso1);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensor(partial_o, 3);
    try enc.setTensor(partial_m, 4);
    try enc.setTensor(partial_l, 5);
    try enc.setValue(QsSdpaParams, &params, 6);
    try enc.launchThreadgroups(ticket, .{ val.dims.grid_x, val.dims.grid_y, val.dims.blocks }, .{ 32, val.dims.tg_y, val.dims.tg_z });
    if (enc.recorder == null) enc.memoryBarrierBuffers();

    const pso2 = try getGroupOpsSdpaPso(dev, cache, "qs_dense_sdpa_mlx_2pass_2_bf16");
    try enc.bindPipeline(ticket, pso2);
    try enc.setTensorReadOnly(partial_o, 0);
    try enc.setTensorReadOnly(partial_m, 1);
    try enc.setTensorReadOnly(partial_l, 2);
    try enc.setTensor(out, 3);
    try enc.setValue(QsSdpaParams, &params, 4);
    try enc.launchThreadgroups(ticket, .{ d.SQ, d.HQ, d.B }, .{ 1024, 1, 1 });
}

/// Exact MathOrder.mlx 2-pass GQA SDPA (`qs_dense_sdpa_mlx_2pass_1_bf16` + `qs_dense_sdpa_mlx_2pass_2_bf16`),
/// matching Stock MLX `sdpa_vector_2pass_1` + `sdpa_vector_2pass_2` (bf16 partial_o, metal::fast::exp, direct division).
pub fn denseSdpaMlx2PassBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    partial_o: Tensor, // bfloat16 [B * HQ, SQ, blocks, D]
    partial_m: Tensor, // float32  [B * HQ, SQ, blocks]
    partial_l: Tensor, // float32  [B * HQ, SQ, blocks]
    out: Tensor, // bfloat16 [B, HQ, SQ, D]
    scale: f32,
    is_causal: bool,
    causal_offset: u32,
    blocks: u32,
) Error!void {
    const r = try sdpaMetalOnlyRoute(dev);
    const facts: op_contract.Facts(DenseSdpa2PassArg) = .init(.{
        .q = q.facts(),
        .k = k.facts(),
        .v = v.facts(),
        .partial_o = partial_o.facts(),
        .partial_m = partial_m.facts(),
        .partial_l = partial_l.facts(),
        .out = out.facts(),
    });
    const val = try op_contract.validate(&dense_sdpa_mlx_2pass_bf16_contract, r, &facts, blocks);
    switch (val.route) {
        .metal => try dispatchDenseSdpa2PassMetal(dev, cache, enc, q, k, v, partial_o, partial_m, partial_l, out, scale, is_causal, causal_offset, val),
    }
}

pub const DenseSdpaSplitKArg = enum(u8) {
    q = 0,
    k = 1,
    v = 2,
    partial_m = 3,
    partial_l = 4,
    partial_o = 5,
    out = 6,
};

pub const DenseSdpaSplitKDims = struct {
    base: SdpaValidatedDims,
    n_splits: u32,
    bh: u32,
};

fn denseSdpaSplitKDims(
    facts: *const op_contract.Facts(DenseSdpaSplitKArg),
    n_splits: u32,
) op_contract.Error!op_contract.Need(DenseSdpaSplitKArg, DenseSdpaSplitKDims) {
    if (n_splits == 0) return error.InvalidShape;
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    const base = try sdpaCoreDims(qf, kf, vf, of);
    const d = base.sdpa;

    if (d.D == 256 and (((kf.strides[0] | kf.strides[1] | kf.strides[2] | vf.strides[0] | vf.strides[1] | vf.strides[2]) & 3) != 0)) {
        return error.InvalidShape;
    }

    const bh = std.math.mul(u32, d.B, d.HQ) catch return error.InvalidShape;
    const bh_sq = try op_contract.checkedMulU64(bh, d.SQ);
    const ml_need = try op_contract.checkedMulU64(bh_sq, n_splits);
    const po_need = try op_contract.checkedMulU64(ml_need, d.D);

    return .{
        .dims = .{
            .base = base,
            .n_splits = n_splits,
            .bh = bh,
        },
        .elems = .init(.{
            .q = d.q_elems,
            .k = d.k_elems,
            .v = d.k_elems,
            .partial_m = ml_need,
            .partial_l = ml_need,
            .partial_o = po_need,
            .out = d.q_elems,
        }),
    };
}

pub const dense_sdpa_splitk_bf16_contract: op_contract.OpContract(
    DenseSdpaSplitKArg,
    SdpaMetalOnlyRoute,
    u32,
    DenseSdpaSplitKDims,
) = .{
    .args = .init(.{
        .q = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .k = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(DenseSdpaSplitKArg.q),
            .layout = .init(.{ .metal = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
        .v = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(DenseSdpaSplitKArg.q),
            .layout = .init(.{ .metal = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
        .partial_m = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .partial_l = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .partial_o = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(DenseSdpaSplitKArg.q),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{
            "qs_dense_sdpa_splitk_bf16",
            "qs_dense_sdpa_merge_bf16",
        },
    }),
    .dims = denseSdpaSplitKDims,
};

fn dispatchDenseSdpaSplitKMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    partial_m: Tensor,
    partial_l: Tensor,
    partial_o: Tensor,
    out: Tensor,
    scale: f32,
    is_causal: bool,
    causal_offset: u32,
    val: op_contract.Validated(SdpaMetalOnlyRoute, DenseSdpaSplitKDims),
) Error!void {
    const d = val.dims.base.sdpa;
    if (d.B == 0 or d.HQ == 0 or d.SQ == 0 or d.SK == 0) return;

    const params: QsSdpaParams = .{
        .B = d.B,
        .HQ = d.HQ,
        .HKV = d.HKV,
        .SQ = d.SQ,
        .SK = d.SK,
        .D = d.D,
        .causal_offset = causal_offset,
        .is_causal = if (is_causal) 1 else 0,
        .scale = scale,
        .n_splits = val.dims.n_splits,
        .k_sb = val.dims.base.k_sb,
        .k_sh = val.dims.base.k_sh,
        .k_ss = val.dims.base.k_ss,
        .v_sb = val.dims.base.v_sb,
        .v_sh = val.dims.base.v_sh,
        .v_ss = val.dims.base.v_ss,
    };

    const ticket = val.ticket();
    const pso1 = try getGroupOpsSdpaPso(dev, cache, "qs_dense_sdpa_splitk_bf16");
    try enc.bindPipeline(ticket, pso1);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensor(partial_m, 3);
    try enc.setTensor(partial_l, 4);
    try enc.setTensor(partial_o, 5);
    try enc.setValue(QsSdpaParams, &params, 6);
    try enc.launchThreadgroups(ticket, .{ val.dims.n_splits, d.SQ, val.dims.bh }, .{ 32, 1, 1 });
    if (enc.recorder == null) enc.memoryBarrierBuffers();

    const pso2 = try getGroupOpsSdpaPso(dev, cache, "qs_dense_sdpa_merge_bf16");
    try enc.bindPipeline(ticket, pso2);
    try enc.setTensorReadOnly(partial_m, 0);
    try enc.setTensorReadOnly(partial_l, 1);
    try enc.setTensorReadOnly(partial_o, 2);
    try enc.setTensor(out, 3);
    try enc.setValue(QsSdpaParams, &params, 4);
    try enc.launchThreadgroups(ticket, .{ d.SQ, d.HQ, d.B }, .{ 32, 1, 1 });
}

/// 2-stage deterministic Split-K GQA Flash SDPA (`qs_dense_sdpa_splitk_bf16` + `qs_dense_sdpa_merge_bf16`).
/// Parallelizes across `n_splits` chunks of `SK` to saturate all 80 M5 Ultra GPU cores even at B=1, SQ=1.
/// Supports strided K/V directly (as long as `stride[3] == 1`) with zero contiguous copy.
pub fn denseSdpaSplitKBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    partial_m: Tensor,
    partial_l: Tensor,
    partial_o: Tensor,
    out: Tensor,
    scale: f32,
    is_causal: bool,
    causal_offset: u32,
    n_splits: u32,
) Error!void {
    if (n_splits <= 1) {
        return denseSdpaBf16(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset);
    }
    const r = try sdpaMetalOnlyRoute(dev);
    const facts: op_contract.Facts(DenseSdpaSplitKArg) = .init(.{
        .q = q.facts(),
        .k = k.facts(),
        .v = v.facts(),
        .partial_m = partial_m.facts(),
        .partial_l = partial_l.facts(),
        .partial_o = partial_o.facts(),
        .out = out.facts(),
    });
    const val = try op_contract.validate(&dense_sdpa_splitk_bf16_contract, r, &facts, n_splits);
    switch (val.route) {
        .metal => try dispatchDenseSdpaSplitKMetal(dev, cache, enc, q, k, v, partial_m, partial_l, partial_o, out, scale, is_causal, causal_offset, val),
    }
}

pub const FlashSdpaPrefillRoute = enum(u8) {
    metal_nax = 0,
    metal_portable = 1,
};

pub const FlashSdpaPrefillScalars = struct {
    route: FlashSdpaPrefillRoute,
    causal_offset: u32,
};

fn flashSdpaPrefillRoute(dev: Device, q: Tensor) Error!FlashSdpaPrefillRoute {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    if (q.ndim == 4 and q.shape[3] > 0) {
        const d: u32 = @intCast(q.shape[3]);
        if (dev.info.supportsNax() and mlx_nax_sdpa.supportsFullNax(d)) {
            return .metal_nax;
        }
    }
    return .metal_portable;
}

fn flashSdpaPrefillDims(
    facts: *const op_contract.Facts(SdpaArg),
    s: FlashSdpaPrefillScalars,
) op_contract.Error!op_contract.Need(SdpaArg, SdpaValidatedDims) {
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    const dims = try sdpaCoreDims(qf, kf, vf, of);
    if (s.route == .metal_nax) {
        _ = std.math.cast(i32, s.causal_offset) orelse return error.InvalidShape;
    }
    return .{
        .dims = dims,
        .elems = .init(.{
            .q = dims.sdpa.q_elems,
            .k = dims.sdpa.k_elems,
            .v = dims.sdpa.k_elems,
            .out = dims.sdpa.q_elems,
        }),
    };
}

pub const flash_sdpa_prefill_bf16_contract: op_contract.OpContract(
    SdpaArg,
    FlashSdpaPrefillRoute,
    FlashSdpaPrefillScalars,
    SdpaValidatedDims,
) = .{
    .args = .init(.{
        .q = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal_nax = .row_contiguous, .metal_portable = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .k = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(SdpaArg.q),
            .layout = .init(.{ .metal_nax = .inner_unit, .metal_portable = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
        .v = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(SdpaArg.q),
            .layout = .init(.{ .metal_nax = .inner_unit, .metal_portable = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(SdpaArg.q),
            .layout = .init(.{ .metal_nax = .row_contiguous, .metal_portable = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal_nax = &.{
            "qs_mlx_attn_nax_dsplit_bf16_d256",
            "qs_mlx_attn_nax_bf16_d128",
            "qs_mlx_attn_nax_bf16_d64",
        },
        .metal_portable = &.{"qs_flash_sdpa_prefill_portable_bf16"},
    }),
    .dims = flashSdpaPrefillDims,
};

fn dispatchFlashSdpaPortableKernel(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    scale: f32,
    is_causal: bool,
    causal_offset: u32,
    dims: SdpaValidatedDims,
    ticket: anytype,
) Error!void {
    const d = dims.sdpa;
    if (d.B == 0 or d.HQ == 0 or d.SQ == 0 or d.SK == 0) return;

    const params: QsSdpaParams = .{
        .B = d.B,
        .HQ = d.HQ,
        .HKV = d.HKV,
        .SQ = d.SQ,
        .SK = d.SK,
        .D = d.D,
        .causal_offset = causal_offset,
        .is_causal = if (is_causal) 1 else 0,
        .scale = scale,
        .n_splits = 1,
        .k_sb = dims.k_sb,
        .k_sh = dims.k_sh,
        .k_ss = dims.k_ss,
        .v_sb = dims.v_sb,
        .v_sh = dims.v_sh,
        .v_ss = dims.v_ss,
    };

    const pso = try getGroupOpsSdpaPso(dev, cache, "qs_flash_sdpa_prefill_portable_bf16");
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensor(out, 3);
    try enc.setValue(QsSdpaParams, &params, 4);
    try enc.launchThreadgroups(ticket, .{ ceilDiv(d.SQ, 4), d.HQ, d.B }, .{ 128, 1, 1 });
}

fn dispatchFlashSdpaPrefillNax(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    scale: f32,
    is_causal: bool,
    causal_offset: u32,
    val: op_contract.Validated(FlashSdpaPrefillRoute, SdpaValidatedDims),
) Error!void {
    const d = val.dims.sdpa;
    if (d.B == 0 or d.HQ == 0 or d.SQ == 0 or d.SK == 0) return;
    return mlx_nax_sdpa.fullSdpaMlxNaxWithOffset(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset);
}

fn dispatchFlashSdpaPrefillPortable(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    scale: f32,
    is_causal: bool,
    causal_offset: u32,
    val: op_contract.Validated(FlashSdpaPrefillRoute, SdpaValidatedDims),
) Error!void {
    return dispatchFlashSdpaPortableKernel(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, val.dims, val.ticket());
}

/// Hardware-accelerated NAX Flash SDPA Prefill (routed through single-owner
/// `mlx_nax_sdpa.fullSdpaMlxNaxWithOffset` for NAX devices with `D in {64, 128, 256}`)
/// with portable tiled fallback (`qs_flash_sdpa_prefill_portable_bf16`) for non-NAX or other `D`.
/// Causal & non-causal, GQA `HQ / HKV`, strided K/V (`stride[3] == 1`), online softmax in f32, 100% deterministic.
pub fn flashSdpaPrefillBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    scale: f32,
    is_causal: bool,
    causal_offset: u32,
) Error!void {
    const r = try flashSdpaPrefillRoute(dev, q);
    const facts: op_contract.Facts(SdpaArg) = .init(.{
        .q = q.facts(),
        .k = k.facts(),
        .v = v.facts(),
        .out = out.facts(),
    });
    const val = try op_contract.validate(&flash_sdpa_prefill_bf16_contract, r, &facts, .{ .route = r, .causal_offset = causal_offset });
    switch (val.route) {
        .metal_nax => try dispatchFlashSdpaPrefillNax(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, val),
        .metal_portable => try dispatchFlashSdpaPrefillPortable(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, val),
    }
}

pub const SdpaRoute = enum(u8) {
    metal_decode = 0,
    metal_prefill_nax = 1,
    metal_prefill_portable = 2,
};

pub const SdpaScalars = struct {
    route: SdpaRoute,
    causal_offset: u32,
};

fn sdpaRoute(dev: Device, q: Tensor) Error!SdpaRoute {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    if (q.ndim == 4 and q.shape[2] >= 16 and !types.isMlxMathOrder()) {
        if (q.shape[3] > 0) {
            const d: u32 = @intCast(q.shape[3]);
            if (dev.info.supportsNax() and mlx_nax_sdpa.supportsFullNax(d)) {
                return .metal_prefill_nax;
            }
        }
        return .metal_prefill_portable;
    }
    return .metal_decode;
}

fn sdpaContractDims(
    facts: *const op_contract.Facts(SdpaArg),
    s: SdpaScalars,
) op_contract.Error!op_contract.Need(SdpaArg, SdpaValidatedDims) {
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    const dims = try sdpaCoreDims(qf, kf, vf, of);
    if (s.route == .metal_prefill_nax) {
        _ = std.math.cast(i32, s.causal_offset) orelse return error.InvalidShape;
    }
    return .{
        .dims = dims,
        .elems = .init(.{
            .q = dims.sdpa.q_elems,
            .k = dims.sdpa.k_elems,
            .v = dims.sdpa.k_elems,
            .out = dims.sdpa.q_elems,
        }),
    };
}

pub const sdpa_contract: op_contract.OpContract(
    SdpaArg,
    SdpaRoute,
    SdpaScalars,
    SdpaValidatedDims,
) = .{
    .args = .init(.{
        .q = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal_decode = .row_contiguous, .metal_prefill_nax = .row_contiguous, .metal_prefill_portable = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .k = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(SdpaArg.q),
            .layout = .init(.{ .metal_decode = .inner_unit, .metal_prefill_nax = .inner_unit, .metal_prefill_portable = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
        .v = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(SdpaArg.q),
            .layout = .init(.{ .metal_decode = .inner_unit, .metal_prefill_nax = .inner_unit, .metal_prefill_portable = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(SdpaArg.q),
            .layout = .init(.{ .metal_decode = .row_contiguous, .metal_prefill_nax = .row_contiguous, .metal_prefill_portable = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal_decode = &.{"qs_dense_sdpa_mlx_bf16"},
        .metal_prefill_nax = &.{
            "qs_mlx_attn_nax_dsplit_bf16_d256",
            "qs_mlx_attn_nax_bf16_d128",
            "qs_mlx_attn_nax_bf16_d64",
        },
        .metal_prefill_portable = &.{"qs_flash_sdpa_prefill_portable_bf16"},
    }),
    .dims = sdpaContractDims,
};

fn dispatchSdpaDecode(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    scale: f32,
    is_causal: bool,
    causal_offset: u32,
    val: op_contract.Validated(SdpaRoute, SdpaValidatedDims),
) Error!void {
    return dispatchDenseSdpaKernel(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, val.dims, val.ticket());
}

fn dispatchSdpaPrefillNax(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    scale: f32,
    is_causal: bool,
    causal_offset: u32,
    val: op_contract.Validated(SdpaRoute, SdpaValidatedDims),
) Error!void {
    const d = val.dims.sdpa;
    if (d.B == 0 or d.HQ == 0 or d.SQ == 0 or d.SK == 0) return;
    return mlx_nax_sdpa.fullSdpaMlxNaxWithOffset(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset);
}

fn dispatchSdpaPrefillPortable(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    scale: f32,
    is_causal: bool,
    causal_offset: u32,
    val: op_contract.Validated(SdpaRoute, SdpaValidatedDims),
) Error!void {
    return dispatchFlashSdpaPortableKernel(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, val.dims, val.ticket());
}

/// Unified deterministic GQA SDPA dispatcher:
/// routes `SQ >= 16` to tiled NAX/portable Flash SDPA Prefill
/// and `SQ < 16` (or `MathOrder.mlx`) to low-latency decode SDPA.
pub fn sdpa(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    scale: f32,
    is_causal: bool,
    causal_offset: u32,
) Error!void {
    const r = try sdpaRoute(dev, q);
    const facts: op_contract.Facts(SdpaArg) = .init(.{
        .q = q.facts(),
        .k = k.facts(),
        .v = v.facts(),
        .out = out.facts(),
    });
    const val = try op_contract.validate(&sdpa_contract, r, &facts, .{ .route = r, .causal_offset = causal_offset });
    switch (val.route) {
        .metal_decode => try dispatchSdpaDecode(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, val),
        .metal_prefill_nax => try dispatchSdpaPrefillNax(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, val),
        .metal_prefill_portable => try dispatchSdpaPrefillPortable(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, val),
    }
}

const RopeLayout = struct {
    B: u32,
    H: u32,
    S: u32,
    D: u32,
    x_sb: u64,
    x_sh: u64,
    x_ss: u64,
};

fn parseRopeLayout(x: Tensor, out: Tensor, dims: u32, base: f32) Error!RopeLayout {
    if (x.dtype != .bfloat16 and x.dtype != .float32) return Error.InvalidDType;
    if (out.dtype != x.dtype) return Error.InvalidDType;
    if (!out.isRowContiguous() or out.elemCount() != x.elemCount()) return Error.InvalidShape;
    if (base <= 0.0 or !std.math.isFinite(base)) return Error.InvalidShape;
    if (x.ndim < 2 or x.ndim > 4) return Error.InvalidShape;
    if (x.strides[x.ndim - 1] != 1) return Error.InvalidShape;

    var B: u32 = 1;
    var H: u32 = 1;
    var S: u32 = 0;
    var D: u32 = 0;
    var x_sb: i64 = 0;
    var x_sh: i64 = 0;
    var x_ss: i64 = 0;
    switch (x.ndim) {
        2 => {
            S = std.math.cast(u32, x.shape[0]) orelse return Error.InvalidShape;
            D = std.math.cast(u32, x.shape[1]) orelse return Error.InvalidShape;
            x_ss = x.strides[0];
        },
        3 => {
            H = std.math.cast(u32, x.shape[0]) orelse return Error.InvalidShape;
            S = std.math.cast(u32, x.shape[1]) orelse return Error.InvalidShape;
            D = std.math.cast(u32, x.shape[2]) orelse return Error.InvalidShape;
            x_sh = x.strides[0];
            x_ss = x.strides[1];
        },
        4 => {
            B = std.math.cast(u32, x.shape[0]) orelse return Error.InvalidShape;
            H = std.math.cast(u32, x.shape[1]) orelse return Error.InvalidShape;
            S = std.math.cast(u32, x.shape[2]) orelse return Error.InvalidShape;
            D = std.math.cast(u32, x.shape[3]) orelse return Error.InvalidShape;
            x_sb = x.strides[0];
            x_sh = x.strides[1];
            x_ss = x.strides[2];
        },
        else => unreachable,
    }
    if (x_sb < 0 or x_sh < 0 or x_ss < 0) return Error.InvalidShape;
    if (dims > D or (dims & 1) != 0) return Error.InvalidShape;
    return .{
        .B = B,
        .H = H,
        .S = S,
        .D = D,
        .x_sb = @intCast(x_sb),
        .x_sh = @intCast(x_sh),
        .x_ss = @intCast(x_ss),
    };
}

/// Standalone deterministic RoPE (`bf16` or `f32`, static `i32` offset).
/// Supports `[B, H, S, D]`, `[H, S, D]`, or `[S, D]` (strided input with `stride_d == 1`),
/// `traditional` (interleaved `(2i, 2i+1)`) vs NeoX split halves `(i, i + dims/2)`,
/// pass-through for `d >= dims`, and `pos = (offset + seq_idx) * scale`.
pub fn rope(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    out: Tensor,
    dims: u32,
    traditional: bool,
    base: f32,
    scale: f32,
    offset: i32,
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    const ly = try parseRopeLayout(x, out, dims, base);
    if (ly.B == 0 or ly.H == 0 or ly.S == 0 or ly.D == 0) return;

    const inv_freq_scale: f32 = if (dims > 0)
        @floatCast(-2.0 * std.math.log2(@as(f64, base)) / @as(f64, @floatFromInt(dims)))
    else
        0.0;
    const log2_base: f32 = std.math.log2(base);
    const params: QsRopeParams = .{
        .B = ly.B,
        .H = ly.H,
        .S = ly.S,
        .D = ly.D,
        .dims = dims,
        .traditional = if (traditional) 1 else 0,
        .static_offset = offset,
        .offset_stride_b = 0,
        .scale = scale,
        .inv_freq_scale = inv_freq_scale,
        .log2_base = log2_base,
        .x_sb = ly.x_sb,
        .x_sh = ly.x_sh,
        .x_ss = ly.x_ss,
    };
    const fn_name: [:0]const u8 = switch (x.dtype) {
        .bfloat16 => if (types.isMlxMathOrder()) "qs_rope_mlx_bf16" else "qs_rope_bf16",
        .float32 => "qs_rope_f32",
        else => return Error.InvalidDType,
    };
    const pso = try getGroupOpsNormReducePso(dev, cache, fn_name);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensor(out, 1);
    try enc.setValue(QsRopeParams, &params, 2);

    const n_quads = ceilDiv(ly.D, 4);
    const total_bh = std.math.mul(u32, ly.B, ly.H) catch return Error.InvalidShape;
    const tg_x: u32 = @min(n_quads, 64);
    const tg_y: u32 = @min(ly.S, 256 / tg_x);
    try enc.launchThreads(ticket, .{ n_quads, ly.S, total_bh }, .{ tg_x, tg_y, 1 });
}

/// Standalone deterministic RoPE with device `i32` offset buffer (`offsets` of length `1` or `B`).
pub fn ropeDynamic(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    offsets: Tensor,
    out: Tensor,
    dims: u32,
    traditional: bool,
    base: f32,
    scale: f32,
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    if (offsets.dtype != .int32) return Error.InvalidDType;
    if (!offsets.isRowContiguous()) return Error.InvalidShape;
    const ly = try parseRopeLayout(x, out, dims, base);
    const off_cnt = offsets.elemCount();
    if (off_cnt != 1 and off_cnt != ly.B) return Error.InvalidShape;
    if (ly.B == 0 or ly.H == 0 or ly.S == 0 or ly.D == 0) return;

    const inv_freq_scale: f32 = if (dims > 0)
        @floatCast(-2.0 * std.math.log2(@as(f64, base)) / @as(f64, @floatFromInt(dims)))
    else
        0.0;
    const log2_base: f32 = std.math.log2(base);
    const params: QsRopeParams = .{
        .B = ly.B,
        .H = ly.H,
        .S = ly.S,
        .D = ly.D,
        .dims = dims,
        .traditional = if (traditional) 1 else 0,
        .static_offset = 0,
        .offset_stride_b = if (off_cnt == ly.B and ly.B > 1) 1 else 0,
        .scale = scale,
        .inv_freq_scale = inv_freq_scale,
        .log2_base = log2_base,
        .x_sb = ly.x_sb,
        .x_sh = ly.x_sh,
        .x_ss = ly.x_ss,
    };
    const fn_name: [:0]const u8 = switch (x.dtype) {
        .bfloat16 => if (types.isMlxMathOrder()) "qs_rope_dynamic_mlx_bf16" else "qs_rope_dynamic_bf16",
        .float32 => "qs_rope_dynamic_f32",
        else => return Error.InvalidDType,
    };
    const pso = try getGroupOpsNormReducePso(dev, cache, fn_name);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(offsets, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsRopeParams, &params, 3);

    const n_quads = ceilDiv(ly.D, 4);
    const total_bh = std.math.mul(u32, ly.B, ly.H) catch return Error.InvalidShape;
    const tg_x: u32 = @min(n_quads, 64);
    const tg_y: u32 = @min(ly.S, 256 / tg_x);
    try enc.launchThreads(ticket, .{ n_quads, ly.S, total_bh }, .{ tg_x, tg_y, 1 });
}

/// Deterministic reduction (`sum`, `mean`, `max`, `min`, `logsumexp`) along arbitrary `axis`.
/// Supports `bf16 -> bf16`, `bf16 -> f32`, `f32 -> f32`, and `i32 -> i32` (except `logsumexp`).
/// Uses 1-thread serial unrolled fast path for `reduce_len <= 32` (e.g. QSA pooling `dim=4`)
/// and 256-thread 8-simdgroup tree reduction (zero atomics) for `reduce_len > 32`.
pub fn reduceAxis(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    axis: usize,
    op: ReduceOp,
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    if (src.ndim == 0 or axis >= src.ndim) return Error.InvalidShape;
    if (!src.isRowContiguous() or !dst.isRowContiguous()) return Error.InvalidShape;

    var outer_u: usize = 1;
    for (0..axis) |d| {
        outer_u = std.math.mul(usize, outer_u, @intCast(src.shape[d])) catch return Error.InvalidShape;
    }
    const reduce_len: u32 = std.math.cast(u32, src.shape[axis]) orelse return Error.InvalidShape;
    var inner_u: usize = 1;
    for (axis + 1..src.ndim) |d| {
        inner_u = std.math.mul(usize, inner_u, @intCast(src.shape[d])) catch return Error.InvalidShape;
    }
    if (reduce_len == 0) return Error.InvalidShape;
    const outer: u32 = std.math.cast(u32, outer_u) orelse return Error.InvalidShape;
    const inner: u32 = std.math.cast(u32, inner_u) orelse return Error.InvalidShape;
    const expected_dst = std.math.mul(usize, outer_u, inner_u) catch return Error.InvalidShape;
    if (dst.elemCount() < expected_dst) return Error.InvalidShape;
    if (outer == 0 or inner == 0) return;

    const params: QsReduceParams = .{
        .outer = outer,
        .reduce_len = reduce_len,
        .inner = inner,
        .op = @intFromEnum(op),
    };

    // Exact MathOrder.mlx BF16 Sum/Mean: accumulate strictly in `bfloat16_t` (matching Stock MLX
    // `Sum<bfloat16_t>` + `multiply(sum, bf16(1/R))` for Mean) for 0-ULP parity on tapHidden/HC/etc.
    if (types.isMlxMathOrder() and src.dtype == .bfloat16 and dst.dtype == .bfloat16 and (op == .sum or op == .mean)) {
        if (inner > 1 or reduce_len <= 32) {
            const pso = try getGroupOpsNormReducePso(dev, cache, "qs_reduce_axis_mlx_small_bf16");
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(src, 0);
            try enc.setTensor(dst, 1);
            try enc.setValue(QsReduceParams, &params, 2);
            const tg_x = @min(inner, 256);
            const tg_y = @min(outer, 256 / tg_x);
            try enc.launchThreads(ticket, .{ inner, outer, 1 }, .{ tg_x, tg_y, 1 });
            return;
        }
        const pso = try getGroupOpsNormReducePso(dev, cache, "qs_reduce_axis_mlx_row_bf16");
        try enc.bindPipeline(ticket, pso);
        try enc.setTensorReadOnly(src, 0);
        try enc.setTensor(dst, 1);
        try enc.setValue(QsReduceParams, &params, 2);
        const reads = ceilDiv(reduce_len, 4);
        const tg_x: u32 = @min(@as(u32, 1024), @max(@as(u32, 32), ceilDiv(reads, 32) * 32));
        try enc.launchThreadgroups(ticket, .{ 1, outer, 1 }, .{ tg_x, 1, 1 });
        return;
    }

    const small = (reduce_len <= 32);
    const fn_name: [:0]const u8 = if (src.dtype == .bfloat16 and dst.dtype == .bfloat16)
        (if (small) "qs_reduce_axis_small_bf16" else "qs_reduce_axis_bf16")
    else if (src.dtype == .bfloat16 and dst.dtype == .float32)
        (if (small) "qs_reduce_axis_small_bf16_to_f32" else "qs_reduce_axis_bf16_to_f32")
    else if (src.dtype == .float32 and dst.dtype == .float32)
        (if (small) "qs_reduce_axis_small_f32" else "qs_reduce_axis_f32")
    else if (src.dtype == .int32 and dst.dtype == .int32 and op != .logsumexp)
        (if (small) "qs_reduce_axis_small_i32" else "qs_reduce_axis_i32")
    else
        return Error.InvalidDType;

    const pso = try getGroupOpsNormReducePso(dev, cache, fn_name);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsReduceParams, &params, 2);

    if (small) {
        const tg_x = @min(inner, 256);
        const tg_y = @min(outer, 256 / tg_x);
        try enc.launchThreads(ticket, .{ inner, outer, 1 }, .{ tg_x, tg_y, 1 });
    } else {
        try enc.launchThreadgroups(ticket, .{ inner, outer, 1 }, .{ 256, 1, 1 });
    }
}

/// Deterministic numerically stable softmax along arbitrary `axis` (`bf16 -> bf16`, `bf16 -> f32`, `f32 -> f32`),
/// with explicit `precise` flag matching Stock MLX (`precise = true` accumulates in f32; `precise = false` accumulates
/// in `bfloat16_t` when `types.isMlxMathOrder()` and `inner == 1`).
pub fn softmaxAxisPrecise(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    axis: usize,
    precise: bool,
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    if (src.ndim == 0 or axis >= src.ndim) return Error.InvalidShape;
    if (!src.isRowContiguous() or !dst.isRowContiguous()) return Error.InvalidShape;
    if (dst.elemCount() != src.elemCount()) return Error.InvalidShape;

    var outer_u: usize = 1;
    for (0..axis) |d| {
        outer_u = std.math.mul(usize, outer_u, @intCast(src.shape[d])) catch return Error.InvalidShape;
    }
    const reduce_len: u32 = std.math.cast(u32, src.shape[axis]) orelse return Error.InvalidShape;
    var inner_u: usize = 1;
    for (axis + 1..src.ndim) |d| {
        inner_u = std.math.mul(usize, inner_u, @intCast(src.shape[d])) catch return Error.InvalidShape;
    }
    if (reduce_len == 0) return Error.InvalidShape;
    const outer: u32 = std.math.cast(u32, outer_u) orelse return Error.InvalidShape;
    const inner: u32 = std.math.cast(u32, inner_u) orelse return Error.InvalidShape;
    if (outer == 0 or inner == 0) return;

    const params: QsReduceParams = .{
        .outer = outer,
        .reduce_len = reduce_len,
        .inner = inner,
        .op = 0,
    };
    if (types.isMlxMathOrder() and inner == 1 and src.dtype == dst.dtype and (src.dtype == .bfloat16 or src.dtype == .float32)) {
        const pso_mlx = try getGroupOpsNormReducePso(
            dev,
            cache,
            if (src.dtype == .float32) "qs_softmax_mlx_precise_f32" else if (precise) "qs_softmax_mlx_precise_bf16" else "qs_softmax_mlx_bf16",
        );
        try enc.bindPipeline(ticket, pso_mlx);
        try enc.setTensorReadOnly(src, 0);
        try enc.setTensor(dst, 1);
        try enc.setValue(QsReduceParams, &params, 2);
        const tg_x: u32 = if (reduce_len <= 4096) blk: {
            const needed = ceilDiv(reduce_len, 4);
            const simd_rounded = ceilDiv(needed, 32) * 32;
            break :blk @min(@max(simd_rounded, 32), 1024);
        } else 1024;
        try enc.launchThreadgroups(ticket, .{ outer, 1, 1 }, .{ tg_x, 1, 1 });
        return;
    }

    const small = (reduce_len <= 32);
    const fn_name: [:0]const u8 = if (src.dtype == .bfloat16 and dst.dtype == .bfloat16)
        (if (small) "qs_softmax_axis_small_bf16" else "qs_softmax_axis_bf16")
    else if (src.dtype == .bfloat16 and dst.dtype == .float32)
        (if (small) "qs_softmax_axis_small_bf16_to_f32" else "qs_softmax_axis_bf16_to_f32")
    else if (src.dtype == .float32 and dst.dtype == .float32)
        (if (small) "qs_softmax_axis_small_f32" else "qs_softmax_axis_f32")
    else
        return Error.InvalidDType;

    const pso = try getGroupOpsNormReducePso(dev, cache, fn_name);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsReduceParams, &params, 2);

    if (small) {
        const tg_x = @min(inner, 256);
        const tg_y = @min(outer, 256 / tg_x);
        try enc.launchThreads(ticket, .{ inner, outer, 1 }, .{ tg_x, tg_y, 1 });
    } else {
        try enc.launchThreadgroups(ticket, .{ inner, outer, 1 }, .{ 256, 1, 1 });
    }
}

/// Deterministic numerically stable softmax along arbitrary `axis` (`bf16 -> bf16`, `bf16 -> f32`, `f32 -> f32`).
pub fn softmaxAxis(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    axis: usize,
) Error!void {
    return softmaxAxisPrecise(dev, cache, enc, src, dst, axis, true);
}

/// In-place slice update: writes contiguous or strided `update` into `dst` at `starts[0..ndim]`.
/// Supports 1/2/4-byte dtypes with a 128-bit `uint4` coalesced fast path when inner bytes are 16B-aligned.
pub fn sliceUpdate(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    dst: Tensor,
    update: Tensor,
    starts: []const i32,
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    if (dst.dtype != update.dtype) return Error.InvalidDType;
    if (dst.ndim == 0 or dst.ndim > 8 or update.ndim != dst.ndim or starts.len != dst.ndim) {
        return Error.InvalidShape;
    }
    const nd: usize = dst.ndim;
    var starts_arr: [8]i32 = @splat(0);
    for (0..nd) |d| {
        if (starts[d] < 0 or update.shape[d] < 0) return Error.InvalidShape;
        const end_d = std.math.add(i64, @as(i64, starts[d]), @as(i64, update.shape[d])) catch return Error.InvalidShape;
        if (end_d > @as(i64, dst.shape[d])) return Error.InvalidShape;
        starts_arr[d] = starts[d];
    }
    const total: u32 = std.math.cast(u32, update.elemCount()) orelse return Error.InvalidShape;
    if (total == 0) return;

    const elem_bytes = dst.dtype.byteSize();
    if (elem_bytes != 1 and elem_bytes != 2 and elem_bytes != 4) return Error.InvalidDType;

    const last = nd - 1;
    const inner_elems: usize = @intCast(update.shape[last]);
    const inner_bytes = std.math.mul(usize, inner_elems, elem_bytes) catch return Error.InvalidShape;
    const start_last_bytes = std.math.mul(usize, @intCast(starts_arr[last]), elem_bytes) catch return Error.InvalidShape;

    var can_vec16 = dst.mtl_buf != null and update.mtl_buf != null and
        (dst.byte_offset & 15) == 0 and (update.byte_offset & 15) == 0 and
        update.strides[last] == 1 and dst.strides[last] == 1 and
        inner_bytes >= 16 and (inner_bytes & 15) == 0 and
        (start_last_bytes & 15) == 0;

    var upd_st_v: [8]i64 = @splat(0);
    var dst_st_v: [8]i64 = @splat(0);
    if (can_vec16) {
        for (0..last) |d| {
            const us = update.strides[d];
            const ds = dst.strides[d];
            if (us < 0 or ds < 0) {
                can_vec16 = false;
                break;
            }
            const usb = std.math.mul(i64, us, @as(i64, @intCast(elem_bytes))) catch {
                can_vec16 = false;
                break;
            };
            const dsb = std.math.mul(i64, ds, @as(i64, @intCast(elem_bytes))) catch {
                can_vec16 = false;
                break;
            };
            if ((usb & 15) != 0 or (dsb & 15) != 0) {
                can_vec16 = false;
                break;
            }
            upd_st_v[d] = @divExact(usb, 16);
            dst_st_v[d] = @divExact(dsb, 16);
        }
    }

    if (can_vec16) {
        const inner_v: u32 = @intCast(inner_bytes >> 4);
        const outer_rows: u32 = @intCast(update.elemCount() / inner_elems);
        var starts_v = starts_arr;
        starts_v[last] = @intCast(start_last_bytes >> 4);
        const params_v: QsSliceUpdateParams = .{
            .total = total,
            .ndim = dst.ndim,
            .inner_len = inner_v,
            .outer_rows = outer_rows,
            .upd_shape = update.shape,
            .starts = starts_v,
            .upd_strides = upd_st_v,
            .dst_strides = dst_st_v,
        };
        const pso_v = try getGroupOpsLayoutPso(dev, cache, "qs_slice_update_vec16");
        try enc.bindPipeline(ticket, pso_v);
        try enc.setTensorReadOnly(update, 0);
        try enc.setTensor(dst, 1);
        try enc.setValue(QsSliceUpdateParams, &params_v, 2);
        const tg_x = @min(inner_v, 256);
        const tg_y = @min(outer_rows, 256 / tg_x);
        try enc.launchThreads(ticket, .{ inner_v, outer_rows, 1 }, .{ tg_x, tg_y, 1 });
        return;
    }

    const fn_name: [:0]const u8 = switch (elem_bytes) {
        1 => "qs_slice_update_u8",
        2 => "qs_slice_update_u16",
        4 => "qs_slice_update_u32",
        else => return Error.InvalidDType,
    };
    const params: QsSliceUpdateParams = .{
        .total = total,
        .ndim = dst.ndim,
        .inner_len = 0,
        .outer_rows = 0,
        .upd_shape = update.shape,
        .starts = starts_arr,
        .upd_strides = update.strides,
        .dst_strides = dst.strides,
    };
    const pso = try getGroupOpsLayoutPso(dev, cache, fn_name);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(update, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsSliceUpdateParams, &params, 2);
    try enc.launchThreads(ticket, .{ total, 1, 1 }, .{ @min(total, 256), 1, 1 });
}

/// Fast in-place slice update writing ONLY `update.elemCount()` elements into `dst` at `starts[0..ndim]`.
/// Fast-paths 4D axis-2 BF16 KV cache appends (`[B, HKV, S_new, D] -> [B, HKV, Cap, D]`) through
/// `kvAppendBf16` (zero div/mod) and all other 1/2/4-byte slices through `sliceUpdate` (`qs_slice_update_vec16`).
pub fn sliceUpdateInplace(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    dst: Tensor,
    update: Tensor,
    starts: []const i32,
) Error!void {
    if (dst.dtype == .bfloat16 and update.dtype == .bfloat16 and
        dst.ndim == 4 and update.ndim == 4 and starts.len == 4 and
        starts[0] == 0 and starts[1] == 0 and starts[2] >= 0 and starts[3] == 0 and
        dst.shape[0] == update.shape[0] and dst.shape[1] == update.shape[1] and dst.shape[3] == update.shape[3] and
        dst.strides[3] == 1 and update.strides[3] == 1 and
        dst.strides[0] >= 0 and dst.strides[1] >= 0 and dst.strides[2] >= 0 and
        update.strides[0] >= 0 and update.strides[1] >= 0 and update.strides[2] >= 0)
    {
        return kvAppendBf16(dev, cache, enc, update, dst, @intCast(starts[2]));
    }
    return sliceUpdate(dev, cache, enc, dst, update, starts);
}

/// Shape-optimized in-place KV append: `[B, H_kv, S_new, D]` -> `[B, H_kv, Cap, D]` at `step` offset.
/// Uses 128-bit `uint4` (`bf16x8`) coalesced copies (~750+ GB/s on M5 Ultra at D=256); supports strided src/dst (`stride[3] == 1`).
pub fn kvAppendBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    step: u32,
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    if (src.dtype != .bfloat16 or dst.dtype != .bfloat16) return Error.InvalidDType;
    if (src.ndim != 4 or dst.ndim != 4) return Error.InvalidShape;
    const B: u32 = std.math.cast(u32, src.shape[0]) orelse return Error.InvalidShape;
    const HKV: u32 = std.math.cast(u32, src.shape[1]) orelse return Error.InvalidShape;
    const S_new: u32 = std.math.cast(u32, src.shape[2]) orelse return Error.InvalidShape;
    const D: u32 = std.math.cast(u32, src.shape[3]) orelse return Error.InvalidShape;
    const Cap: u32 = std.math.cast(u32, dst.shape[2]) orelse return Error.InvalidShape;
    if (dst.shape[0] != src.shape[0] or dst.shape[1] != src.shape[1] or dst.shape[3] != src.shape[3]) {
        return Error.InvalidShape;
    }
    if (step > Cap or S_new > Cap - step) return Error.InvalidShape;
    if (src.strides[3] != 1 or dst.strides[3] != 1) return Error.InvalidShape;
    if (src.strides[0] < 0 or src.strides[1] < 0 or src.strides[2] < 0) return Error.InvalidShape;
    if (dst.strides[0] < 0 or dst.strides[1] < 0 or dst.strides[2] < 0) return Error.InvalidShape;
    if (B == 0 or HKV == 0 or S_new == 0 or D == 0) return;

    const bh_total = std.math.mul(u32, B, HKV) catch return Error.InvalidShape;
    _ = std.math.mul(u32, bh_total, S_new) catch return Error.InvalidShape;
    const params: QsKvAppendParams = .{
        .B = B,
        .HKV = HKV,
        .S_new = S_new,
        .D = D,
        .step = step,
        .src_sb = @intCast(src.strides[0]),
        .src_sh = @intCast(src.strides[1]),
        .src_ss = @intCast(src.strides[2]),
        .dst_sb = @intCast(dst.strides[0]),
        .dst_sh = @intCast(dst.strides[1]),
        .dst_ss = @intCast(dst.strides[2]),
    };
    const pso = try getGroupOpsLayoutPso(dev, cache, "qs_kv_append_bf16");
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsKvAppendParams, &params, 2);

    const d_vecs = ceilDiv(D, 8);
    const tg_x = @min(d_vecs, 256);
    const tg_y = @min(S_new, 256 / tg_x);
    try enc.launchThreads(ticket, .{ d_vecs, S_new, bh_total }, .{ tg_x, tg_y, 1 });
}

/// Fused 1-launch in-place K+V append when K and V share identical shapes and strides.
pub fn kvAppendPairBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    k_src: Tensor,
    v_src: Tensor,
    k_dst: Tensor,
    v_dst: Tensor,
    step: u32,
) Error!void {
    const ticket = op_contract.mintUnmigratedOpTicket();
    if (k_src.ndim == 4 and v_src.ndim == 4 and k_dst.ndim == 4 and v_dst.ndim == 4 and
        k_src.dtype == .bfloat16 and v_src.dtype == .bfloat16 and
        k_dst.dtype == .bfloat16 and v_dst.dtype == .bfloat16 and
        std.mem.eql(i32, k_src.shape[0..4], v_src.shape[0..4]) and
        std.mem.eql(i32, k_dst.shape[0..4], v_dst.shape[0..4]) and
        std.mem.eql(i64, k_src.strides[0..4], v_src.strides[0..4]) and
        std.mem.eql(i64, k_dst.strides[0..4], v_dst.strides[0..4]))
    {
        const B: u32 = std.math.cast(u32, k_src.shape[0]) orelse return Error.InvalidShape;
        const HKV: u32 = std.math.cast(u32, k_src.shape[1]) orelse return Error.InvalidShape;
        const S_new: u32 = std.math.cast(u32, k_src.shape[2]) orelse return Error.InvalidShape;
        const D: u32 = std.math.cast(u32, k_src.shape[3]) orelse return Error.InvalidShape;
        const Cap: u32 = std.math.cast(u32, k_dst.shape[2]) orelse return Error.InvalidShape;
        if (k_dst.shape[0] != k_src.shape[0] or k_dst.shape[1] != k_src.shape[1] or k_dst.shape[3] != k_src.shape[3]) {
            return Error.InvalidShape;
        }
        if (step > Cap or S_new > Cap - step) return Error.InvalidShape;
        if (k_src.strides[3] != 1 or k_dst.strides[3] != 1) return Error.InvalidShape;
        if (k_src.strides[0] < 0 or k_src.strides[1] < 0 or k_src.strides[2] < 0) return Error.InvalidShape;
        if (k_dst.strides[0] < 0 or k_dst.strides[1] < 0 or k_dst.strides[2] < 0) return Error.InvalidShape;
        if (B == 0 or HKV == 0 or S_new == 0 or D == 0) return;

        const total_rows = std.math.mul(u32, std.math.mul(u32, B, HKV) catch return Error.InvalidShape, S_new) catch return Error.InvalidShape;
        const params: QsKvAppendParams = .{
            .B = B,
            .HKV = HKV,
            .S_new = S_new,
            .D = D,
            .step = step,
            .src_sb = @intCast(k_src.strides[0]),
            .src_sh = @intCast(k_src.strides[1]),
            .src_ss = @intCast(k_src.strides[2]),
            .dst_sb = @intCast(k_dst.strides[0]),
            .dst_sh = @intCast(k_dst.strides[1]),
            .dst_ss = @intCast(k_dst.strides[2]),
        };
        const pso = try getGroupOpsLayoutPso(dev, cache, "qs_kv_append_pair_bf16");
        try enc.bindPipeline(ticket, pso);
        try enc.setTensorReadOnly(k_src, 0);
        try enc.setTensorReadOnly(v_src, 1);
        try enc.setTensor(k_dst, 2);
        try enc.setTensor(v_dst, 3);
        try enc.setValue(QsKvAppendParams, &params, 4);

        const d_vecs = ceilDiv(D, 8);
        const tg_x = @min(d_vecs, 256);
        const tg_y = @min(total_rows, 256 / tg_x);
        try enc.launchThreads(ticket, .{ d_vecs, total_rows, 1 }, .{ tg_x, tg_y, 1 });
        return;
    }
    try kvAppendBf16(dev, cache, enc, k_src, k_dst, step);
    try kvAppendBf16(dev, cache, enc, v_src, v_dst, step);
}

test "ops: every dispatched kernel literal matches quickgroup-ops or quickgroup-nax entries" {
    const src: [:0]const u8 = @embedFile("ops.zig");
    var known = std.StringHashMap(void).init(std.testing.allocator);
    defer known.deinit();
    const ops_tables = [_][]const [:0]const u8{
        &kg_ops.COPY_ENTRIES,
        &kg_ops.LAYOUT_ENTRIES,
        &kg_ops.NORM_REDUCE_ENTRIES,
        &kg_ops.MATMUL_MLX_ENTRIES,
        &kg_ops.MATMUL_ENTRIES,
        &kg_ops.SDPA_ENTRIES,
    };
    for (ops_tables) |tbl| {
        for (tbl) |e| try known.put(e, {});
    }
    for (kg_nax.NAX_OPS_ENTRIES) |e| try known.put(e, {});
    for (kg_nax.SDPA_ENTRIES) |e| try known.put(e, {});

    var dispatched = std.StringHashMap(void).init(std.testing.allocator);
    defer dispatched.deinit();
    const prefix = "qs" ++ "_";
    var tok = std.zig.Tokenizer.init(src);
    while (true) {
        const t = tok.next();
        if (t.tag == .eof) break;
        if (t.tag != .string_literal) continue;
        const raw = src[t.loc.start..t.loc.end];
        if (raw.len < 2 + prefix.len) continue;
        const inner = raw[1 .. raw.len - 1];
        if (!std.mem.startsWith(u8, inner, prefix)) continue;
        if (!known.contains(inner)) {
            std.debug.print("ops.zig: unknown kernel literal '{s}'\n", .{inner});
            return error.UnknownKernelLiteral;
        }
        try dispatched.put(inner, {});
    }
    for (ops_tables) |tbl| {
        for (tbl) |e| {
            if (!dispatched.contains(e)) {
                std.debug.print("ops.zig: unused quickgroup-ops entry '{s}'\n", .{e});
                return error.UnusedKernelEntry;
            }
        }
    }
}
