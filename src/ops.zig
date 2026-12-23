//! High-level backend-agnostic Zig wrappers over Quicksilver foundation compute kernels.
//! Dispatches through `KernelBundle` (single-owner `quickgroup-ops` on Metal; pluggable CUDA/HIP/RDNA 4).

const std = @import("std");
const op_contract = @import("op_contract");
const kg_ops = @import("quickgroup_ops");
const types = @import("types.zig");
const device = @import("device.zig");
const encoder = @import("encoder.zig");
const mlx_nax_qmm = @import("mlx_nax_qmm.zig");
const mlx_nax_gemm = @import("mlx_nax_gemm.zig");
const mlx_nax_sdpa = @import("mlx_nax_sdpa.zig");
const Error = types.Error;
const Tensor = types.Tensor;
const Device = device.Device;
const MathOrder = types.MathOrder;
const MathCaller = types.MathCaller;
const Pipeline = device.Pipeline;
const PipelineCache = device.PipelineCache;
const Encoder = encoder.Encoder;
const KernelBundle = device.KernelBundle;
const metal_units = @import("metal_units");

pub const CUDA_RMS_NORM = @embedFile("cuda/rmsnorm.cu");
pub const NAX_OPS_MSL = metal_units.get(.qs_nax_ops).source;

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
    _pad: u32,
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
    inv_freq_scale_lo: f32 = 0.0,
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
    all = 5,
    any = 6,
};

const QsReduceParams = extern struct {
    outer: u32,
    reduce_len: u32,
    inner: u32,
    op: u32,
};

const QsMlxReduceParams = extern struct {
    outer: u32,
    reduce_len: u32,
    inner: u32,
    op: u32,
    plan_kind: u32,
    outer_blocks: u32,
    chunk_len: u32,
    blocks: u32,
    extra: u32,
    tg2: u32,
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

fn unitPrimaryMathMode(id: metal_units.UnitId) types.MathMode {
    return metal_units.primaryMode(id);
}

pub fn groupOpsCopyBundle(fn_name_z: [:0]const u8, caller: MathCaller) KernelBundle {
    const native = unitPrimaryMathMode(.kg_ops_copy);
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = kg_ops.COPY_MSL,
        .math_mode = types.resolveMode(caller, .fast_lossless, native, native),
    };
}

fn getGroupOpsCopyPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, caller: MathCaller) Error!Pipeline {
    return cache.getOrCompileBundle(dev, groupOpsCopyBundle(fn_name_z, caller));
}

pub fn groupOpsLayoutBundle(fn_name_z: [:0]const u8, caller: MathCaller) KernelBundle {
    const native = unitPrimaryMathMode(.kg_ops_layout);
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = kg_ops.LAYOUT_MSL,
        .math_mode = types.resolveMode(caller, .fast_lossless, native, native),
    };
}

fn getGroupOpsLayoutPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, caller: MathCaller) Error!Pipeline {
    return cache.getOrCompileBundle(dev, groupOpsLayoutBundle(fn_name_z, caller));
}

pub fn groupOpsNormReduceBundle(fn_name_z: [:0]const u8, caller: MathCaller) KernelBundle {
    const native = unitPrimaryMathMode(.kg_ops_norm_reduce);
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = kg_ops.NORM_REDUCE_MSL,
        .math_mode = types.resolveMode(caller, .fast_lossless, native, native),
    };
}

fn getGroupOpsNormReducePso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, caller: MathCaller) Error!Pipeline {
    return cache.getOrCompileBundle(dev, groupOpsNormReduceBundle(fn_name_z, caller));
}

pub fn groupOpsSoftmaxMlxBundle(fn_name_z: [:0]const u8, caller: MathCaller) KernelBundle {
    _ = caller;
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = metal_units.get(.kg_ops_softmax_mlx).source,
        .math_mode = .mlx_stock,
    };
}

fn getGroupOpsSoftmaxMlxPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, caller: MathCaller) Error!Pipeline {
    return cache.getOrCompileBundle(dev, groupOpsSoftmaxMlxBundle(fn_name_z, caller));
}

pub fn groupOpsArgReduceMlxBundle(fn_name_z: [:0]const u8, caller: MathCaller) KernelBundle {
    _ = caller;
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = metal_units.get(.kg_ops_arg_reduce_mlx).source,
        .math_mode = .mlx_stock,
    };
}

fn getGroupOpsArgReduceMlxPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, caller: MathCaller) Error!Pipeline {
    return cache.getOrCompileBundle(dev, groupOpsArgReduceMlxBundle(fn_name_z, caller));
}

pub fn groupOpsMatmulMlxBundle(fn_name_z: [:0]const u8, caller: MathCaller) KernelBundle {
    const native = unitPrimaryMathMode(.kg_ops_matmul_mlx);
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = kg_ops.MATMUL_MLX_MSL,
        .math_mode = types.resolveMode(caller, .fast_lossless, native, native),
    };
}

fn getGroupOpsMatmulMlxPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, caller: MathCaller) Error!Pipeline {
    return cache.getOrCompileBundle(dev, groupOpsMatmulMlxBundle(fn_name_z, caller));
}

/// Site 1 (#520 MM-2b): compiles `kg_ops_matmul` in its declared `primaryMode` (`.precise`,
/// M5 Max ABBA: `bf16_base_m1` 0.999x, `bf16_bm8_m8` 1.004x) for native callers and `.mlx_stock` for `mlx_abi`.
pub fn groupOpsMatmulFastBundle(fn_name_z: [:0]const u8, order: MathOrder, caller: MathCaller) KernelBundle {
    _ = order;
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = kg_ops.MATMUL_MSL,
        .math_mode = types.resolvePrimaryMode(caller, unitPrimaryMathMode(.kg_ops_matmul)),
    };
}

fn getGroupOpsMatmulFastPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, order: MathOrder, caller: MathCaller) Error!Pipeline {
    return cache.getOrCompileBundle(dev, groupOpsMatmulFastBundle(fn_name_z, order, caller));
}

pub fn getGroupOpsMatmulFastPsoForTest(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, order: MathOrder) Error!Pipeline {
    if (comptime !@import("builtin").is_test) @compileError("getGroupOpsMatmulFastPsoForTest is test-only");
    return getGroupOpsMatmulFastPso(dev, cache, fn_name_z, order, .native);
}

pub fn groupOpsSdpaBundle(fn_name_z: [:0]const u8, caller: MathCaller) KernelBundle {
    const native = unitPrimaryMathMode(.kg_ops_sdpa);
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = kg_ops.SDPA_MSL,
        .math_mode = types.resolveMode(caller, .fast_lossless, native, native),
    };
}

pub fn groupOpsSdpaBundleForTest(fn_name_z: [:0]const u8) KernelBundle {
    if (comptime !@import("builtin").is_test) @compileError("groupOpsSdpaBundleForTest is test-only");
    return groupOpsSdpaBundle(fn_name_z, .native);
}

fn getGroupOpsSdpaPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, caller: MathCaller) Error!Pipeline {
    return cache.getOrCompileBundle(dev, groupOpsSdpaBundle(fn_name_z, caller));
}

fn getStockSdpaVectorBf16Pso(
    dev: Device,
    cache: *PipelineCache,
    fn_name_z: [:0]const u8,
    caller: MathCaller,
    fc: *const device.FnConstants,
) Error!Pipeline {
    const mm = types.resolvePrimaryMode(caller, unitPrimaryMathMode(.kg_ops_sdpa_vector_bf16));
    return cache.getOrCompileStaticFc(dev, .msl, metal_units.get(.kg_ops_sdpa_vector_bf16).source, fn_name_z, mm, fc);
}

const STOCK_SDPA_VECTOR_1PASS_BF16_KERNELS = [_][:0]const u8{
    "sdpa_vector_bfloat16_t_64_64",
    "sdpa_vector_bfloat16_t_96_96",
    "sdpa_vector_bfloat16_t_128_128",
    "sdpa_vector_bfloat16_t_256_256",
};

const STOCK_SDPA_VECTOR_2PASS_BF16_KERNELS = [_][:0]const u8{
    "sdpa_vector_2pass_1_bfloat16_t_64_64",
    "sdpa_vector_2pass_1_bfloat16_t_96_96",
    "sdpa_vector_2pass_1_bfloat16_t_128_128",
    "sdpa_vector_2pass_1_bfloat16_t_256_256",
    "sdpa_vector_2pass_1_bfloat16_t_256_256_tk1",
    "sdpa_vector_2pass_1_gqa_8_bfloat16_t_64_64",
    "sdpa_vector_2pass_1_gqa_8_bfloat16_t_128_128",
    "sdpa_vector_2pass_1_gqa_12_bfloat16_t_128_128",
    "sdpa_vector_2pass_1_gqa_16_bfloat16_t_128_128",
    "sdpa_vector_2pass_2_bfloat16_t_64",
    "sdpa_vector_2pass_2_bfloat16_t_96",
    "sdpa_vector_2pass_2_bfloat16_t_128",
    "sdpa_vector_2pass_2_bfloat16_t_256",
};

fn stockSdpaVector1PassNameBf16(D: u32) ?[:0]const u8 {
    return switch (D) {
        64 => "sdpa_vector_bfloat16_t_64_64",
        96 => "sdpa_vector_bfloat16_t_96_96",
        128 => "sdpa_vector_bfloat16_t_128_128",
        256 => "sdpa_vector_bfloat16_t_256_256",
        else => null,
    };
}

fn stockSdpaVector2Pass1NameBf16(D: u32) ?[:0]const u8 {
    return switch (D) {
        64 => "sdpa_vector_2pass_1_bfloat16_t_64_64",
        96 => "sdpa_vector_2pass_1_bfloat16_t_96_96",
        128 => "sdpa_vector_2pass_1_bfloat16_t_128_128",
        256 => "sdpa_vector_2pass_1_bfloat16_t_256_256",
        else => null,
    };
}

fn stockSdpaVector2Pass1GqaNameBf16(gqa: u32, D: u32) ?[:0]const u8 {
    return switch (gqa) {
        8 => switch (D) {
            64 => "sdpa_vector_2pass_1_gqa_8_bfloat16_t_64_64",
            128 => "sdpa_vector_2pass_1_gqa_8_bfloat16_t_128_128",
            else => null,
        },
        12 => if (D == 128) "sdpa_vector_2pass_1_gqa_12_bfloat16_t_128_128" else null,
        16 => if (D == 128) "sdpa_vector_2pass_1_gqa_16_bfloat16_t_128_128" else null,
        else => null,
    };
}

fn stockSdpaVector2Pass2NameBf16(D: u32) ?[:0]const u8 {
    return switch (D) {
        64 => "sdpa_vector_2pass_2_bfloat16_t_64",
        96 => "sdpa_vector_2pass_2_bfloat16_t_96",
        128 => "sdpa_vector_2pass_2_bfloat16_t_128",
        256 => "sdpa_vector_2pass_2_bfloat16_t_256",
        else => null,
    };
}

fn stockSdpaVectorKvStridesOk(d: op_contract.SdpaDims, dims: SdpaValidatedDims) bool {
    if (d.B == 1) return true;
    const hkv_u64: u64 = d.HKV;
    const k_expected = std.math.mul(u64, hkv_u64, dims.k_sh) catch return false;
    const v_expected = std.math.mul(u64, hkv_u64, dims.v_sh) catch return false;
    return dims.k_sb == k_expected and dims.v_sb == v_expected;
}

/// 1:1 port of Stock MLX 0.33.0 vector attention shape gate (`scaled_dot_product_attention.cpp:1300-1312, 1950`):
/// `sdpa_vector` / `sdpa_vector_2pass` only run when `SQ <= 8`, `SQ <= SK`, and `SQ * gqa <= 32`.
pub fn stockSdpaVectorShapeOk(HQ: u32, HKV: u32, SQ: u32, SK: u32) bool {
    if (HKV == 0 or (HQ % HKV) != 0) return false;
    if (SQ == 0 or SQ > 8 or SQ > SK) return false;
    return @as(u64, HQ / HKV) * @as(u64, SQ) <= 32;
}

pub fn supportsStockSdpaVectorBf16(D: u32) bool {
    return stockSdpaVector1PassNameBf16(D) != null;
}

fn canUseStockSdpaVectorUnmasked(
    d: op_contract.SdpaDims,
    dims: SdpaValidatedDims,
    is_causal: bool,
    causal_offset: u32,
) bool {
    if (!stockSdpaVectorShapeOk(d.HQ, d.HKV, d.SQ, d.SK)) return false;
    if (stockSdpaVector1PassNameBf16(d.D) == null) return false;
    if (!stockSdpaVectorKvStridesOk(d, dims)) return false;
    if (is_causal and causal_offset != d.SK - d.SQ) return false;
    if (d.SK > std.math.maxInt(i32) or d.HQ > std.math.maxInt(i32)) return false;
    return true;
}

/// Site 2 (#520 MM-2b): compiles `qs_nax_ops` in its declared `primaryMode` (`.mlx_safe`,
/// M5 Max ABBA: `ops_nax_bf16_m32_k8k` 0.996x) for native callers and `.mlx_stock` for `mlx_abi`.
pub fn naxOpBundle(fn_name_z: [:0]const u8, order: MathOrder, caller: MathCaller) KernelBundle {
    _ = order;
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = NAX_OPS_MSL,
        .math_mode = types.resolvePrimaryMode(caller, unitPrimaryMathMode(.qs_nax_ops)),
    };
}

fn getNaxOpPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, order: MathOrder, caller: MathCaller) Error!Pipeline {
    return cache.getOrCompileBundle(dev, naxOpBundle(fn_name_z, order, caller));
}

pub fn getNaxOpPsoForTest(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, order: MathOrder) Error!Pipeline {
    if (comptime !@import("builtin").is_test) @compileError("getNaxOpPsoForTest is test-only");
    return getNaxOpPso(dev, cache, fn_name_z, order, .native);
}

const ceilDiv = types.ceilDiv;

pub const OpsMetalRoute = enum(u8) {
    metal = 0,
};

fn opsMetalRoute(dev: Device) Error!OpsMetalRoute {
    return switch (dev.vt.kind) {
        .metal => .metal,
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

const DTYPE_124_BYTES = op_contract.DTypeSet.fromSlice(&.{
    .bool_,
    .uint8,
    .int8,
    .uint16,
    .int16,
    .float16,
    .bfloat16,
    .uint32,
    .int32,
    .float32,
});

pub const EmbedTakeTileArg = enum(u8) {
    table = 0,
    ids = 1,
    out = 2,
};

pub const EmbedTakeTileRoute = enum(u8) {
    vec16_bf16 = 0,
    scalar_bf16 = 1,
    scalar_f32 = 2,
};

pub const EmbedTakeTileDims = struct {
    M: u32,
    H: u32,
    V: u32,
    tile_copies: u32,
};

fn embedTakeTileDims(
    facts: *const op_contract.Facts(EmbedTakeTileArg),
    tile_copies: u32,
) op_contract.Error!op_contract.Need(EmbedTakeTileArg, EmbedTakeTileDims) {
    if (tile_copies == 0) return error.InvalidShape;
    const tf = facts.get(.table) orelse return error.InvalidShape;
    const idf = facts.get(.ids) orelse return error.InvalidShape;
    const V = try op_contract.checkedPosDimU32(tf.shape[0]);
    const H = try op_contract.checkedDimU32(tf.shape[1]);
    const M_u64 = try op_contract.checkedElemCount(idf);
    const tc_h = try op_contract.checkedMulU64(tile_copies, H);
    const need_out = try op_contract.checkedMulU64(M_u64, tc_h);
    return .{
        .dims = .{
            .M = @intCast(M_u64),
            .H = H,
            .V = V,
            .tile_copies = tile_copies,
        },
        .elems = .init(.{
            .table = try op_contract.checkedElemCount(tf),
            .ids = M_u64,
            .out = need_out,
        }),
    };
}

pub const embed_take_tile_contract: op_contract.OpContract(
    EmbedTakeTileArg,
    EmbedTakeTileRoute,
    u32,
    EmbedTakeTileDims,
) = .{
    .args = .init(.{
        .table = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(2),
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
            .dtype_as = null,
            .layout = .init(.{
                .vec16_bf16 = .row_contiguous,
                .scalar_bf16 = .row_contiguous,
                .scalar_f32 = .row_contiguous,
            }),
            .extent = .exact,
            .in_place_with = null,
        },
        .ids = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.int32),
            .dtype_as = null,
            .layout = .init(.{
                .vec16_bf16 = .row_contiguous,
                .scalar_bf16 = .row_contiguous,
                .scalar_f32 = .row_contiguous,
            }),
            .extent = .exact,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
            .dtype_as = @intFromEnum(EmbedTakeTileArg.table),
            .layout = .init(.{
                .vec16_bf16 = .row_contiguous,
                .scalar_bf16 = .row_contiguous,
                .scalar_f32 = .row_contiguous,
            }),
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .vec16_bf16 = &.{"qs_take_axis_vec16_bf16"},
        .scalar_bf16 = &.{"qs_embed_take_bf16"},
        .scalar_f32 = &.{"qs_embed_take_f32"},
    }),
    .dims = embedTakeTileDims,
};

fn embedTakeTileRoute(dev: Device, table: Tensor, out: Tensor, tile_copies: u32) Error!EmbedTakeTileRoute {
    return switch (dev.vt.kind) {
        .metal => switch (table.dtype) {
            .bfloat16 => if (tile_copies == 1 and table.ndim == 2 and table.shape[1] >= 16 and
                (table.shape[1] & 15) == 0 and table.mtlBuf() != null and out.mtlBuf() != null)
                .vec16_bf16
            else
                .scalar_bf16,
            .float32 => .scalar_f32,
            else => Error.InvalidDType,
        },
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchEmbedTakeTileVec16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    table: Tensor,
    ids: Tensor,
    out: Tensor,
    v: op_contract.Validated(EmbedTakeTileRoute, EmbedTakeTileDims),
    caller: MathCaller,
) Error!void {
    if (v.dims.M == 0 or v.dims.H == 0) return;
    const inner_v16: u32 = v.dims.H >> 4;
    const params: QsTakeAxisVec16Params = .{
        .M = v.dims.M,
        .inner_v16 = inner_v16,
        .V = v.dims.V,
        .idx_is_u32 = 0,
    };
    const pso = try getGroupOpsCopyPso(dev, cache, "qs_take_axis_vec16_bf16", caller);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(table, 0);
    try enc.setTensorReadOnly(ids, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsTakeAxisVec16Params, &params, 3);
    const tg_x = @min(inner_v16, 256);
    const tg_y = @min(v.dims.M, 256 / tg_x);
    try enc.launchThreads(ticket, .{ inner_v16, v.dims.M, 1 }, .{ tg_x, tg_y, 1 });
}

fn dispatchEmbedTakeTileScalar(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    table: Tensor,
    ids: Tensor,
    out: Tensor,
    v: op_contract.Validated(EmbedTakeTileRoute, EmbedTakeTileDims),
    caller: MathCaller,
) Error!void {
    if (v.dims.M == 0 or v.dims.H == 0) return;
    const params: QsEmbedParams = .{
        .M = v.dims.M,
        .H = v.dims.H,
        .V = v.dims.V,
        .tile_copies = v.dims.tile_copies,
    };
    const fn_name = embed_take_tile_contract.kernels.get(v.route)[0];
    const pso = try getGroupOpsCopyPso(dev, cache, fn_name, caller);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(table, 0);
    try enc.setTensorReadOnly(ids, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsEmbedParams, &params, 3);
    if (v.route == .scalar_bf16) {
        const h_vecs = ceilDiv(v.dims.H, 8);
        try enc.launchThreads(ticket, .{ h_vecs, v.dims.M, 1 }, .{ @min(h_vecs, 256), 1, 1 });
    } else {
        try enc.launchThreads(ticket, .{ v.dims.H, v.dims.M, 1 }, .{ @min(v.dims.H, 256), 1, 1 });
    }
}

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
    return embedTakeTileWithCaller(dev, cache, enc, table, ids, out, tile_copies, .native);
}

fn embedTakeTileWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    table: Tensor,
    ids: Tensor,
    out: Tensor,
    tile_copies: u32,
    caller: MathCaller,
) Error!void {
    const r = try embedTakeTileRoute(dev, table, out, tile_copies);
    const facts: op_contract.Facts(EmbedTakeTileArg) = .init(.{
        .table = table.facts(),
        .ids = ids.facts(),
        .out = out.facts(),
    });
    const v = try op_contract.validate(&embed_take_tile_contract, r, &facts, tile_copies);
    switch (v.route) {
        .vec16_bf16 => try dispatchEmbedTakeTileVec16(dev, cache, enc, table, ids, out, v, caller),
        .scalar_bf16, .scalar_f32 => try dispatchEmbedTakeTileScalar(dev, cache, enc, table, ids, out, v, caller),
    }
}

pub const TakeAxisVec16Arg = enum(u8) {
    table = 0,
    ids = 1,
    out = 2,
};

pub const TakeAxisVec16Dims = struct {
    M: u32,
    inner_v16: u32,
    V: u32,
    idx_is_u32: u32,
};

fn takeAxisVec16Dims(
    facts: *const op_contract.Facts(TakeAxisVec16Arg),
    _: void,
) op_contract.Error!op_contract.Need(TakeAxisVec16Arg, TakeAxisVec16Dims) {
    const tf = facts.get(.table) orelse return error.InvalidShape;
    const idf = facts.get(.ids) orelse return error.InvalidShape;
    const V = try op_contract.checkedPosDimU32(tf.shape[0]);
    var inner_elems: u64 = 1;
    for (1..tf.ndim) |d| {
        const dim_u = try op_contract.checkedDimU32(tf.shape[d]);
        inner_elems = try op_contract.checkedMulU64(inner_elems, dim_u);
    }
    if (inner_elems == 0 or (inner_elems & 15) != 0) return error.InvalidShape;
    const inner_v16_u64 = inner_elems >> 4;
    if (inner_v16_u64 > op_contract.index_limit) return error.InvalidShape;
    const M_u64 = try op_contract.checkedElemCount(idf);
    const expected_out = try op_contract.checkedMulU64(M_u64, inner_elems);
    return .{
        .dims = .{
            .M = @intCast(M_u64),
            .inner_v16 = @intCast(inner_v16_u64),
            .V = V,
            .idx_is_u32 = if (idf.dtype == .uint32) 1 else 0,
        },
        .elems = .init(.{
            .table = try op_contract.checkedElemCount(tf),
            .ids = M_u64,
            .out = expected_out,
        }),
    };
}

pub const take_axis_vec16_contract: op_contract.OpContract(
    TakeAxisVec16Arg,
    OpsMetalRoute,
    void,
    TakeAxisVec16Dims,
) = .{
    .args = .init(.{
        .table = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.range(2, op_contract.MAX_DIMS),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .ids = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .int32, .uint32 }),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(TakeAxisVec16Arg.table),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{"qs_take_axis_vec16_bf16"},
    }),
    .dims = takeAxisVec16Dims,
};

fn dispatchTakeAxisVec16Metal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    table: Tensor,
    ids: Tensor,
    out: Tensor,
    v: op_contract.Validated(OpsMetalRoute, TakeAxisVec16Dims),
    caller: MathCaller,
) Error!void {
    if (v.dims.M == 0) return;
    const params: QsTakeAxisVec16Params = .{
        .M = v.dims.M,
        .inner_v16 = v.dims.inner_v16,
        .V = v.dims.V,
        .idx_is_u32 = v.dims.idx_is_u32,
    };
    const pso = try getGroupOpsCopyPso(dev, cache, take_axis_vec16_contract.kernels.get(v.route)[0], caller);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(table, 0);
    try enc.setTensorReadOnly(ids, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsTakeAxisVec16Params, &params, 3);
    const tg_x = @min(v.dims.inner_v16, 256);
    const tg_y = @min(v.dims.M, 256 / tg_x);
    try enc.launchThreads(ticket, .{ v.dims.inner_v16, v.dims.M, 1 }, .{ tg_x, tg_y, 1 });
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
    return takeAxisVec16Bf16WithCaller(dev, cache, enc, table, ids, out, .native);
}

fn takeAxisVec16Bf16WithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    table: Tensor,
    ids: Tensor,
    out: Tensor,
    caller: MathCaller,
) Error!void {
    const r = try opsMetalRoute(dev);
    const facts: op_contract.Facts(TakeAxisVec16Arg) = .init(.{
        .table = table.facts(),
        .ids = ids.facts(),
        .out = out.facts(),
    });
    const v = try op_contract.validate(&take_axis_vec16_contract, r, &facts, {});
    switch (v.route) {
        .metal => try dispatchTakeAxisVec16Metal(dev, cache, enc, table, ids, out, v, caller),
    }
}

pub fn embedTake(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    table: Tensor,
    ids: Tensor,
    out: Tensor,
) Error!void {
    return embedTakeWithCaller(dev, cache, enc, table, ids, out, .native);
}

fn embedTakeWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    table: Tensor,
    ids: Tensor,
    out: Tensor,
    caller: MathCaller,
) Error!void {
    return embedTakeTileWithCaller(dev, cache, enc, table, ids, out, 1, caller);
}

pub const RmsNormArg = enum(u8) {
    x = 0,
    weight = 1,
    out = 2,
};

pub const RmsNormRoute = enum(u8) {
    metal_fast = 0,
    metal_mlx = 1,
    cuda = 2,
};

pub const RmsNormDims = struct {
    M: u32,
    H: u32,
};

fn rmsNormDims(
    facts: *const op_contract.Facts(RmsNormArg),
    route: RmsNormRoute,
) op_contract.Error!op_contract.Need(RmsNormArg, RmsNormDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    const H = try op_contract.checkedPosDimU32(xf.shape[xf.ndim - 1]);
    const total = try op_contract.checkedElemCount(xf);
    const M_u64 = total / H;
    if (M_u64 > op_contract.index_limit) return error.InvalidShape;
    if (route == .cuda) {
        const align_bytes = xf.dtype.byteSize();
        if (!op_contract.isByteOffsetAligned(xf, align_bytes) or !op_contract.isByteOffsetAligned(of, align_bytes)) {
            return error.InvalidShape;
        }
        if (facts.get(.weight)) |wf| {
            if (!op_contract.isByteOffsetAligned(wf, align_bytes)) return error.InvalidShape;
        }
    }
    return .{
        .dims = .{ .M = @intCast(M_u64), .H = H },
        .elems = .init(.{
            .x = total,
            .weight = H,
            .out = total,
        }),
    };
}

pub const rms_norm_contract: op_contract.OpContract(
    RmsNormArg,
    RmsNormRoute,
    RmsNormRoute,
    RmsNormDims,
) = .{
    .args = .init(.{
        .x = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.at_least_1,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16, .float32 }),
            .dtype_as = null,
            .layout = .init(.{
                .metal_fast = .row_contiguous,
                .metal_mlx = .row_contiguous,
                .cuda = .row_contiguous,
            }),
            .extent = .exact,
            .in_place_with = null,
        },
        .weight = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.exact(1),
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16, .float32 }),
            .dtype_as = @intFromEnum(RmsNormArg.x),
            .layout = .init(.{
                .metal_fast = .row_contiguous,
                .metal_mlx = .row_contiguous,
                .cuda = .row_contiguous,
            }),
            .extent = .exact,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16, .float32 }),
            .dtype_as = @intFromEnum(RmsNormArg.x),
            .layout = .init(.{
                .metal_fast = .row_contiguous,
                .metal_mlx = .row_contiguous,
                .cuda = .row_contiguous,
            }),
            .extent = .at_least,
            .in_place_with = @intFromEnum(RmsNormArg.x),
        },
    }),
    .kernels = .init(.{
        .metal_fast = &.{ "qs_rms_norm_bf16", "qs_rms_norm_f16", "qs_rms_norm_f32" },
        .metal_mlx = &.{ "qs_rms_norm_mlx_bf16", "qs_rms_norm_mlx_f16", "qs_rms_norm_mlx_f32" },
        .cuda = &.{ "qs_rms_norm_bf16", "qs_rms_norm_f32" },
    }),
    .dims = rmsNormDims,
};

fn rmsNormRoute(dev: Device, x: Tensor, order: MathOrder) Error!RmsNormRoute {
    return switch (dev.vt.kind) {
        .metal => if (order == .mlx) .metal_mlx else .metal_fast,
        .cuda => if (order == .mlx) Error.UnsupportedOperation else if (x.dtype == .float16) Error.InvalidDType else .cuda,
        .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

/// Fixed threadgroup shared-memory array capacity (`32` simdgroups × `32` lanes) for MLX-order
/// block/looped reduction kernels (`local_sums[32]`, `local_max[32]`, `local_normalizer[32]`).
pub const MLX_LOCAL_REDUCE_MAX_THREADS: u32 = 32 * 32;

/// Fixed threadgroup size (`BN = 32` simdgroups × `32` lanes) required by MLX-order SDPA kernels.
pub const SDPA_MLX_THREADS: u32 = 32 * 32;

/// Single owner for fixed-threadgroup MLX-order launches (e.g. `BN = 32` SDPA kernels that cannot
/// clamp below `required` without dropping K/V blocks): fails closed with `ThreadgroupSizeExceeded`
/// if the pipeline's hardware limit is below `required`.
pub fn mlxRequiredThreadgroupThreads(pso: Pipeline, required: u32) Error!u32 {
    if (required == 0 or required > pso.maxTotalThreadsPerThreadgroup()) {
        return Error.ThreadgroupSizeExceeded;
    }
    return required;
}

/// Single owner of MLX-order 1-D threadgroup sizing (`N_READS`-element-per-thread block vs looped
/// kernels, matching Stock MLX `normalization.cpp`, `softmax.cpp`, and `logsumexp.cpp`).
/// Rounds to SIMD groups, never exceeds `pso_max_threads`, and never exceeds
/// `kernel_array_max_threads` so a larger PSO maximum cannot overrun fixed threadgroup arrays.
pub fn mlxThreadgroupThreadsWithMax(
    pso_max_threads: u32,
    axis_len: u32,
    n_reads: u32,
    looped_limit: u32,
    simd_width: u32,
    kernel_array_max_threads: u32,
) u32 {
    const sw: u32 = @max(simd_width, 1);
    const array_cap: u32 = @max((kernel_array_max_threads / sw) * sw, sw);
    const pso_cap: u32 = @max((pso_max_threads / sw) * sw, sw);
    const cap: u32 = @min(pso_cap, array_cap);
    if (axis_len > looped_limit) return cap;
    const needed = ceilDiv(axis_len, @max(n_reads, 1));
    const simd_rounded = @max(ceilDiv(needed, sw) * sw, sw);
    return @min(simd_rounded, cap);
}

/// Pipeline-bound convenience wrapper over `mlxThreadgroupThreadsWithMax`.
pub fn mlxThreadgroupThreads(
    pso: Pipeline,
    axis_len: u32,
    n_reads: u32,
    looped_limit: u32,
    simd_width: u32,
    kernel_array_max_threads: u32,
) u32 {
    return mlxThreadgroupThreadsWithMax(
        pso.maxTotalThreadsPerThreadgroup(),
        axis_len,
        n_reads,
        looped_limit,
        simd_width,
        kernel_array_max_threads,
    );
}

fn dispatchRmsNormMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    weight: ?Tensor,
    out: Tensor,
    eps: f32,
    v: op_contract.Validated(RmsNormRoute, RmsNormDims),
) Error!void {
    if (v.dims.M == 0) return;
    const params: QsRmsNormParams = .{
        .M = v.dims.M,
        .H = v.dims.H,
        .eps = eps,
        .has_weight = if (weight != null) 1 else 0,
    };
    const is_mlx = v.route == .metal_mlx;
    const fn_name: [:0]const u8 = switch (x.dtype) {
        .bfloat16 => if (is_mlx) "qs_rms_norm_mlx_bf16" else "qs_rms_norm_bf16",
        .float16 => if (is_mlx) "qs_rms_norm_mlx_f16" else "qs_rms_norm_f16",
        .float32 => if (is_mlx) "qs_rms_norm_mlx_f32" else "qs_rms_norm_f32",
        else => unreachable,
    };
    const pso = try getGroupOpsNormReducePso(dev, cache, fn_name, .native);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(weight orelse x, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsRmsNormParams, &params, 3);
    const tg_x: u32 = if (is_mlx)
        mlxThreadgroupThreads(pso, v.dims.H, 4, 4096, 32, MLX_LOCAL_REDUCE_MAX_THREADS)
    else
        256;
    try enc.launchThreadgroups(ticket, .{ v.dims.M, 1, 1 }, .{ tg_x, 1, 1 });
}

fn dispatchRmsNormCuda(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    weight: ?Tensor,
    out: Tensor,
    eps: f32,
    v: op_contract.Validated(RmsNormRoute, RmsNormDims),
) Error!void {
    comptime std.debug.assert(@sizeOf(QsRmsNormParams) == 16);
    if (v.dims.M == 0) return;
    // CUDA takes device pointers, never inline host bytes (even if pointer-sized).
    if (x.mtlBuf() == null or out.mtlBuf() == null) return Error.UnsupportedOperation;
    if (weight) |w| {
        if (w.mtlBuf() == null) return Error.UnsupportedOperation;
    }
    const fn_name: [:0]const u8 = switch (x.dtype) {
        .bfloat16 => "qs_rms_norm_bf16",
        .float32 => "qs_rms_norm_f32",
        else => unreachable,
    };
    const cuda_threads = dev.env.cuda_rms_formula.select(dev.info.name(), v.dims.H);
    if (dev.env.trace_cuda) {
        std.debug.print("CUDA {s} {s} width={d} threads={d}\n", .{ dev.info.name(), fn_name, v.dims.H, cuda_threads });
    }
    const params: QsRmsNormParams = .{
        .M = v.dims.M,
        .H = v.dims.H,
        .eps = eps,
        .has_weight = if (weight != null) 1 else 0,
    };
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fn_name,
        .cuda_source = CUDA_RMS_NORM,
        .math_mode = .precise,
    });
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(weight orelse x, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsRmsNormParams, &params, 3);
    try enc.launchThreadgroups(ticket, .{ v.dims.M, 1, 1 }, .{ cuda_threads, 1, 1 });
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
    order: MathOrder,
) Error!void {
    const r = try rmsNormRoute(dev, x, order);
    const facts: op_contract.Facts(RmsNormArg) = .init(.{
        .x = x.facts(),
        .weight = if (weight) |w| w.facts() else null,
        .out = out.facts(),
    });
    const v = try op_contract.validate(&rms_norm_contract, r, &facts, r);
    switch (v.route) {
        .metal_fast, .metal_mlx => try dispatchRmsNormMetal(dev, cache, enc, x, weight, out, eps, v),
        .cuda => try dispatchRmsNormCuda(dev, cache, enc, x, weight, out, eps, v),
    }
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

const F32_GEMV_WIDE_KERNELS = [_][:0]const u8{
    "qs_f32_mlx_gemv_wide_nv2_kl32_f32",
    "qs_f32_mlx_gemv_wide_nv3_kl32_f32",
    "qs_f32_mlx_gemv_wide_nv4_kl32_f32",
    "qs_f32_mlx_gemv_wide_nv3_kl16_f32",
    "qs_f32_mlx_gemv_wide_nv4_kl16_f32",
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
    caller: MathCaller,
) Error!void {
    const ticket = v.ticket();
    const pso = try getGroupOpsMatmulMlxPso(dev, cache, "qs_bf16_mlx_dot_product_bf16", caller);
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
    return bf16DotProductMlxWithCaller(dev, cache, enc, a, b, out, K, .native);
}

fn bf16DotProductMlxWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    K: u32,
    caller: MathCaller,
) Error!void {
    const r = try bf16DotProductMlxRoute(dev);
    const facts: op_contract.Facts(Bf16DotArg) = .init(.{
        .a = a.facts(),
        .b = b.facts(),
        .out = out.facts(),
    });
    const v = try op_contract.validate(&bf16_dot_product_mlx_contract, r, &facts, K);
    switch (v.route) {
        .metal => try dispatchBf16DotProductMlxMetal(dev, cache, enc, a, b, out, v, caller),
    }
}

/// Vectors one register tile holds in stock's `gemv_wide_config`: 5 for bf16, 4 for f32.
fn gemvWideTileCap(dtype: types.DType) u32 {
    return if (dtype == .float32) 4 else 5;
}

/// Exact Stock MLX `gemv_wide_config` (`matmul.cpp:1472-1533`) eligibility predicate for bf16 and f32 NT matmuls,
/// without its GPU generation check.
pub fn canUseGemvWideMlx(
    dtype: types.DType,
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
    if (dtype != .bfloat16 and dtype != .float32) return false;
    if (M < 2 or M > 3 * gemvWideTileCap(dtype) or N <= 1 or K == 0 or (K % 4) != 0) return false;
    const vec4_bytes = 4 * dtype.byteSize();
    if (a_byte_offset % vec4_bytes != 0 or b_byte_offset % vec4_bytes != 0) return false;
    if ((a_ld & 3) != 0 or (b_ld & 3) != 0) return false;
    if (@rem(a_batch_stride, 4) != 0 or @rem(b_batch_stride, 4) != 0) return false;
    return true;
}

pub const GemvWideArg = enum(u8) {
    a = 0,
    b = 1,
    out = 2,
};

pub const GemvWideRoute = enum(u8) {
    metal = 0,
};

pub const GemvWideScalars = struct {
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

pub const GemvWideDims = struct {
    batch: u32,
    M: u32,
    N: u32,
    K: u32,
    a_ld: u32,
    b_ld: u32,
};

fn gemvWideBatchedMlxDims(
    facts: *const op_contract.Facts(GemvWideArg),
    s: GemvWideScalars,
) op_contract.Error!op_contract.Need(GemvWideArg, GemvWideDims) {
    const af = facts.get(.a) orelse return error.InvalidShape;
    const bf = facts.get(.b) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    if (s.batch == 0) {
        return .{
            .dims = .{ .batch = 0, .M = s.M, .N = s.N, .K = s.K, .a_ld = s.a_ld, .b_ld = s.b_ld },
            .elems = .init(.{ .a = 0, .b = 0, .out = 0 }),
        };
    }
    if (!canUseGemvWideMlx(
        af.dtype,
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

pub const gemv_wide_batched_mlx_contract: op_contract.OpContract(
    GemvWideArg,
    GemvWideRoute,
    GemvWideScalars,
    GemvWideDims,
) = .{
    .args = .init(.{
        .a = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
            .dtype_as = null,
            .layout = .init(.{ .metal = .strided }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .b = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
            .dtype_as = @intFromEnum(GemvWideArg.a),
            .layout = .init(.{ .metal = .strided }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
            .dtype_as = @intFromEnum(GemvWideArg.a),
            .layout = .init(.{ .metal = .strided }),
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &(BF16_GEMV_WIDE_KERNELS ++ F32_GEMV_WIDE_KERNELS),
    }),
    .dims = gemvWideBatchedMlxDims,
};

fn gemvWideBatchedMlxRoute(dev: Device) Error!GemvWideRoute {
    return switch (dev.vt.kind) {
        .metal => .metal,
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchGemvWideBatchedMlxMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    a_batch_stride: i64,
    b_batch_stride: i64,
    out_batch_stride: i64,
    v: op_contract.Validated(GemvWideRoute, GemvWideDims),
    caller: MathCaller,
) Error!void {
    if (v.dims.batch == 0) return;
    const M = v.dims.M;
    const N = v.dims.N;
    const K = v.dims.K;
    const f32_in = a.dtype == .float32;
    const passes: u32 = ceilDiv(M, gemvWideTileCap(a.dtype));
    const vecs_per_tg: u32 = ceilDiv(M, passes);
    const vocab_wide = N >= 65536;
    const full_simd = (passes == 1) or (N <= 64);
    const k_lanes: u32 = if (full_simd) 32 else 16;
    const grid_x: u32 = if (vocab_wide) 1 else passes;

    // `k_lanes == 16` requires two passes or more, where `ceilDiv(M, passes) >= 3` always.
    const fn_name: [:0]const u8 = if (f32_in) (if (k_lanes == 32) switch (vecs_per_tg) {
        2 => "qs_f32_mlx_gemv_wide_nv2_kl32_f32",
        3 => "qs_f32_mlx_gemv_wide_nv3_kl32_f32",
        else => "qs_f32_mlx_gemv_wide_nv4_kl32_f32",
    } else switch (vecs_per_tg) {
        3 => "qs_f32_mlx_gemv_wide_nv3_kl16_f32",
        else => "qs_f32_mlx_gemv_wide_nv4_kl16_f32",
    }) else if (k_lanes == 32) switch (vecs_per_tg) {
        2 => "qs_bf16_mlx_gemv_wide_nv2_kl32_bf16",
        3 => "qs_bf16_mlx_gemv_wide_nv3_kl32_bf16",
        4 => "qs_bf16_mlx_gemv_wide_nv4_kl32_bf16",
        else => "qs_bf16_mlx_gemv_wide_nv5_kl32_bf16",
    } else switch (vecs_per_tg) {
        3 => "qs_bf16_mlx_gemv_wide_nv3_kl16_bf16",
        4 => "qs_bf16_mlx_gemv_wide_nv4_kl16_bf16",
        else => "qs_bf16_mlx_gemv_wide_nv5_kl16_bf16",
    };

    const ticket = v.ticket();
    const pso = try getGroupOpsMatmulMlxPso(dev, cache, fn_name, caller);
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

/// Exact Stock MLX 0.33.0 `gemv_wide` for bf16 and f32 (`matmul.cpp:1535-1625`, `gemv.h:782-965`)
/// with full batching support (`out[b, M, N] = a[b, M, K] @ b[b, N, K]^T`, `2 <= M <= 15` for bf16 and 12 for f32, `N > 1, K % 4 == 0`).
pub fn gemvWideBatchedMlx(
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
    return gemvWideBatchedMlxWithCaller(dev, cache, enc, a, b, out, batch, M, N, K, a_ld, b_ld, a_batch_stride, b_batch_stride, out_batch_stride, .native);
}

fn gemvWideBatchedMlxWithCaller(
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
    caller: MathCaller,
) Error!void {
    const r = try gemvWideBatchedMlxRoute(dev);
    const facts: op_contract.Facts(GemvWideArg) = .init(.{
        .a = a.facts(),
        .b = b.facts(),
        .out = out.facts(),
    });
    const scalars: GemvWideScalars = .{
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
    const v = try op_contract.validate(&gemv_wide_batched_mlx_contract, r, &facts, scalars);
    switch (v.route) {
        .metal => try dispatchGemvWideBatchedMlxMetal(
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
            caller,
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
    caller: MathCaller,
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
    const pso = try getGroupOpsMatmulMlxPso(dev, cache, fn_name, caller);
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
    return bf16GemvMlxWithCaller(dev, cache, enc, mat, vec, out, batch, in_vec_size, out_vec_size, mat_ld, vec_batch_stride, mat_batch_stride, out_batch_stride, transpose_mat, .native);
}

fn bf16GemvMlxWithCaller(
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
    caller: MathCaller,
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
            caller,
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
    order: MathOrder,
    caller: MathCaller,
) Error!Bf16GemmNtRoute {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    const is_mlx = order == .mlx;
    const d = tryExtractBf16GemmMnk(x, w_nk, true) orelse {
        return if (is_mlx) .mlx_fallback else .fast_base;
    };
    const M = d.M;
    const N = d.N;
    const K = d.K;

    if (is_mlx) {
        if (M == 1 and N == 1) return .mlx_dot;
        if (M >= 2 and M <= 15 and N > 1 and
            canUseGemvWideMlx(.bfloat16, M, N, K, op_contract.byteOffset(x.facts()), op_contract.byteOffset(w_nk.facts()), K, K, 0, 0))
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
        if (getNaxOpPso(dev, cache, "qs_bf16_gemm_nt_nax", order, caller)) |_| {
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
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const M = v.dims.M;
    const N = v.dims.N;
    const K = v.dims.K;
    if (M == 0 or N == 0) return;
    const ticket = v.ticket();
    const params: QsGemmParams = .{ .M = M, .N = N, .K = K };

    const pso: Pipeline = switch (v.route) {
        .mlx_fallback => try getGroupOpsMatmulMlxPso(dev, cache, "qs_bf16_mlx_gemv_nt_m1_bf16", caller),
        .fast_nax => try getNaxOpPso(dev, cache, "qs_bf16_gemm_nt_nax", order, caller),
        .fast_small_n_bm8 => try getGroupOpsMatmulFastPso(dev, cache, "qs_bf16_gemm_nt_small_n_bm8", order, caller),
        .fast_bm8 => try getGroupOpsMatmulFastPso(dev, cache, "qs_bf16_gemm_nt_bm8", order, caller),
        .fast_base => try getGroupOpsMatmulFastPso(dev, cache, "qs_bf16_gemm_nt", order, caller),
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
    order: MathOrder,
) Error!void {
    return bf16GemmNtWithCaller(dev, cache, enc, x, w_nk, y, order, .native);
}

fn bf16GemmNtWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_nk: Tensor,
    y: Tensor,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const r = try bf16GemmNtRoute(dev, cache, x, w_nk, y, order, caller);
    const facts: op_contract.Facts(Bf16GemmArg) = .init(.{
        .x = x.facts(),
        .w = w_nk.facts(),
        .y = y.facts(),
    });
    const v = try op_contract.validate(&bf16_gemm_nt_contract, r, &facts, {});
    switch (v.route) {
        .mlx_dot => try bf16DotProductMlxWithCaller(dev, cache, enc, x, w_nk, y, v.dims.K, caller),
        .mlx_gemv_wide => try gemvWideBatchedMlxWithCaller(dev, cache, enc, x, w_nk, y, 1, v.dims.M, v.dims.N, v.dims.K, v.dims.K, v.dims.K, 0, 0, 0, caller),
        .mlx_gemv_n1 => try bf16GemvMlxWithCaller(dev, cache, enc, x, w_nk, y, 1, v.dims.K, v.dims.M, v.dims.K, 0, 0, 0, false, caller),
        .mlx_gemv_m1 => try bf16GemvMlxWithCaller(dev, cache, enc, w_nk, x, y, 1, v.dims.K, v.dims.N, v.dims.K, 0, 0, 0, false, caller),
        .mlx_nax, .fast_nax_mlx => try mlx_nax_gemm.bf16GemmMlxNaxWithCaller(dev, cache, enc, x, w_nk, y, null, true, order, caller),
        .mlx_fallback, .fast_nax, .fast_small_n_bm8, .fast_bm8, .fast_base => try dispatchBf16GemmNtDirect(dev, cache, enc, x, w_nk, y, v, order, caller),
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
    order: MathOrder,
    caller: MathCaller,
) Error!Bf16GemmNnRoute {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    const is_mlx = order == .mlx;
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
        if (getNaxOpPso(dev, cache, "qs_bf16_gemm_nn_nax", order, caller)) |_| {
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
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const M = v.dims.M;
    const N = v.dims.N;
    const K = v.dims.K;
    if (M == 0 or N == 0) return;
    const ticket = v.ticket();
    const params: QsGemmParams = .{ .M = M, .N = N, .K = K };

    const pso: Pipeline = switch (v.route) {
        .mlx_fallback => try getGroupOpsMatmulMlxPso(dev, cache, "qs_bf16_mlx_gemv_nn_bf16", caller),
        .fast_n1 => try getGroupOpsMatmulFastPso(dev, cache, "qs_bf16_gemv_n1", order, caller),
        .fast_nax => try getNaxOpPso(dev, cache, "qs_bf16_gemm_nn_nax", order, caller),
        .fast_tiled => try getGroupOpsMatmulFastPso(dev, cache, "qs_bf16_gemm_nn_tiled", order, caller),
        .fast_small_n_bm8 => try getGroupOpsMatmulFastPso(dev, cache, "qs_bf16_gemm_nn_small_n_bm8", order, caller),
        .fast_bm8 => try getGroupOpsMatmulFastPso(dev, cache, "qs_bf16_gemm_nn_bm8", order, caller),
        .fast_base => try getGroupOpsMatmulFastPso(dev, cache, "qs_bf16_gemm_nn", order, caller),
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
    order: MathOrder,
) Error!void {
    return bf16GemmNnWithCaller(dev, cache, enc, x, w_kn, y, order, .native);
}

fn bf16GemmNnWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_kn: Tensor,
    y: Tensor,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const r = try bf16GemmNnRoute(dev, cache, x, w_kn, y, order, caller);
    const facts: op_contract.Facts(Bf16GemmArg) = .init(.{
        .x = x.facts(),
        .w = w_kn.facts(),
        .y = y.facts(),
    });
    const v = try op_contract.validate(&bf16_gemm_nn_contract, r, &facts, {});
    switch (v.route) {
        .mlx_dot => try bf16DotProductMlxWithCaller(dev, cache, enc, x, w_kn, y, v.dims.K, caller),
        .mlx_gemv_n1 => try bf16GemvMlxWithCaller(dev, cache, enc, x, w_kn, y, 1, v.dims.K, v.dims.M, v.dims.K, 0, 0, 0, false, caller),
        .mlx_gemv_m1 => try bf16GemvMlxWithCaller(dev, cache, enc, w_kn, x, y, 1, v.dims.K, v.dims.N, v.dims.N, 0, 0, 0, true, caller),
        .mlx_nax, .fast_nax_mlx => try mlx_nax_gemm.bf16GemmMlxNaxWithCaller(dev, cache, enc, x, w_kn, y, null, false, order, caller),
        .mlx_fallback, .fast_n1, .fast_nax, .fast_tiled, .fast_small_n_bm8, .fast_bm8, .fast_base => try dispatchBf16GemmNnDirect(dev, cache, enc, x, w_kn, y, v, order, caller),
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
    order: MathOrder,
) Error!void {
    return bf16GemmNn(dev, cache, enc, x, w_kn, y, order);
}

/// Alias for `bf16GemmNt` (`Y[M, N] = X[M, K] @ W[N, K]^T`, auto-dispatches NAX NT GEMM).
pub fn matmulBf16NT(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_nk: Tensor,
    y: Tensor,
    order: MathOrder,
) Error!void {
    return bf16GemmNt(dev, cache, enc, x, w_nk, y, order);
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
    order: MathOrder,
) Error!void {
    return matmulWithCaller(dev, cache, enc, a, b, out, transpose_b, order, .native);
}

fn matmulWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    transpose_b: bool,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const r = try matmulRoute(dev, transpose_b);
    const facts: op_contract.Facts(Bf16GemmArg) = .init(.{
        .x = a.facts(),
        .w = b.facts(),
        .y = out.facts(),
    });
    const v = try op_contract.validate(&matmul_contract, r, &facts, transpose_b);
    switch (v.route) {
        .nt => try bf16GemmNtWithCaller(dev, cache, enc, a, b, out, order, caller),
        .nn => try bf16GemmNnWithCaller(dev, cache, enc, a, b, out, order, caller),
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
    order: MathOrder,
    caller: MathCaller,
) Error!Q4G64GemmRoute {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    const d = tryExtractQuantGemmMnk(x, w_q, 8) orelse return .fast_base;
    const M = d.M;
    const N = d.N;
    const K = d.K;

    if (order == .mlx) return .mlx_qmm;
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
        if (getNaxOpPso(dev, cache, "qs_q4_g64_gemm_nax_bf16", order, caller)) |_| {
            return .fast_nax;
        } else |_| {}
    }
    if (dev.info.supportsNax() and M >= 2 and M <= 15 and N >= 8192 and K >= 64 and
        areQuantGemmTensorsPrevalid(x, w_q, scales, biases, y))
    {
        if (getNaxOpPso(dev, cache, "qs_q4_g64_gemm_nax_smallm_bf16", order, caller)) |_| {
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
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const M = v.dims.M;
    const N = v.dims.N;
    const K = v.dims.K;
    if (M == 0 or N == 0) return;
    const ticket = v.ticket();
    const params: QsGemmParams = .{ .M = M, .N = N, .K = K };

    const pso: Pipeline = switch (v.route) {
        .fast_nax => try getNaxOpPso(dev, cache, "qs_q4_g64_gemm_nax_bf16", order, caller),
        .fast_nax_smallm => try getNaxOpPso(dev, cache, "qs_q4_g64_gemm_nax_smallm_bf16", order, caller),
        .fast_bm8 => try getGroupOpsMatmulFastPso(dev, cache, "qs_q4_g64_gemm_bm8_bf16", order, caller),
        .fast_bm4 => try getGroupOpsMatmulFastPso(dev, cache, "qs_q4_g64_gemm_bm4_bf16", order, caller),
        .fast_base => try getGroupOpsMatmulFastPso(dev, cache, "qs_q4_g64_gemm_bf16", order, caller),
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
    order: MathOrder,
) Error!void {
    return q4G64GemmWithScratchWithCaller(dev, cache, enc, x, w_q, scales, biases, y, scratch_opt, order, .native);
}

fn q4G64GemmWithScratchWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    scratch_opt: ?Tensor,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const r = try q4G64GemmRoute(dev, cache, x, w_q, scales, biases, y, scratch_opt, order, caller);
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
        .mlx_qmm => try mlx_nax_qmm.q4G64MlxWithCaller(dev, cache, enc, x, w_q, scales, biases, y, v.dims.M, v.dims.N, v.dims.K, scratch_opt, mlx_nax_qmm.DEFAULT_DISPATCH_MODE, order, caller),
        .fast_nax, .fast_nax_smallm, .fast_bm8, .fast_bm4, .fast_base => try dispatchQ4G64GemmDirect(dev, cache, enc, x, w_q, scales, biases, y, v, order, caller),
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
    order: MathOrder,
) Error!void {
    return q4G64GemmWithScratch(dev, cache, enc, x, w_q, scales, biases, y, null, order);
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
    order: MathOrder,
) Error!Q2G64GemmRoute {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    const d = tryExtractQuantGemmMnk(x, w_q, 16) orelse return .fast_bm4;
    const M = d.M;
    const N = d.N;
    const K = d.K;

    if (order == .mlx) return .mlx_qmm;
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
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const M = v.dims.M;
    const N = v.dims.N;
    const K = v.dims.K;
    if (M == 0 or N == 0) return;
    const ticket = v.ticket();
    const params: QsGemmParams = .{ .M = M, .N = N, .K = K };
    const pso: Pipeline = switch (v.route) {
        .fast_bm4 => try getGroupOpsMatmulFastPso(dev, cache, "qs_q2_g64_gemm_bm4_bf16", order, caller),
        .fast_bm8 => try getGroupOpsMatmulFastPso(dev, cache, "qs_q2_g64_gemm_bm8_bf16", order, caller),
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
    order: MathOrder,
) Error!void {
    return q2G64GemmWithScratchWithCaller(dev, cache, enc, x, w_q, scales, biases, y, scratch_opt, order, .native);
}

fn q2G64GemmWithScratchWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    scratch_opt: ?Tensor,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const r = try q2G64GemmRoute(dev, x, w_q, scales, scratch_opt, order);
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
        .mlx_qmm => try mlx_nax_qmm.q2G64MlxWithCaller(dev, cache, enc, x, w_q, scales, biases, y, v.dims.M, v.dims.N, v.dims.K, scratch_opt, order, caller),
        .fast_bm4, .fast_bm8 => try dispatchQ2G64GemmDirect(dev, cache, enc, x, w_q, scales, biases, y, v, order, caller),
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
    order: MathOrder,
) Error!void {
    return q2G64GemmWithScratch(dev, cache, enc, x, w_q, scales, biases, y, null, order);
}

/// Strided 3D slice copy `[B, Q, H]` -> `[B * E_d, H]` extracting `q_start .. q_start + E_d`.
pub const StridedSliceCopyArg = enum(u8) {
    src = 0,
    dst = 1,
};

pub const StridedSliceCopyScalars = struct {
    B: u32,
    Q: u32,
    q_start: u32,
    E_d: u32,
    H: u32,
};

pub const StridedSliceCopyDims = struct {
    B: u32,
    Q: u32,
    q_start: u32,
    E_d: u32,
    H: u32,
    out_rows: u32,
};

fn stridedSliceCopyDims(
    _: *const op_contract.Facts(StridedSliceCopyArg),
    s: StridedSliceCopyScalars,
) op_contract.Error!op_contract.Need(StridedSliceCopyArg, StridedSliceCopyDims) {
    if (s.q_start > s.Q or s.E_d > s.Q - s.q_start) return error.InvalidShape;
    if (s.B == 0 or s.E_d == 0 or s.H == 0) {
        return .{
            .dims = .{ .B = s.B, .Q = s.Q, .q_start = s.q_start, .E_d = s.E_d, .H = s.H, .out_rows = 0 },
            .elems = .init(.{ .src = 0, .dst = 0 }),
        };
    }
    const out_rows_u64 = try op_contract.checkedMulU64(s.B, s.E_d);
    if (out_rows_u64 > op_contract.index_limit) return error.InvalidShape;
    const qh = try op_contract.checkedMulU64(s.Q, s.H);
    const need_src = try op_contract.checkedMulU64(s.B, qh);
    const need_dst = try op_contract.checkedMulU64(out_rows_u64, s.H);
    if (need_src > op_contract.index_limit or need_dst > op_contract.index_limit) return error.InvalidShape;
    return .{
        .dims = .{
            .B = s.B,
            .Q = s.Q,
            .q_start = s.q_start,
            .E_d = s.E_d,
            .H = s.H,
            .out_rows = @intCast(out_rows_u64),
        },
        .elems = .init(.{ .src = need_src, .dst = need_dst }),
    };
}

pub const strided_slice_copy_bf16_contract: op_contract.OpContract(
    StridedSliceCopyArg,
    OpsMetalRoute,
    StridedSliceCopyScalars,
    StridedSliceCopyDims,
) = .{
    .args = .init(.{
        .src = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .dst = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(StridedSliceCopyArg.src),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{"qs_strided_slice_copy_bf16"},
    }),
    .dims = stridedSliceCopyDims,
};

fn dispatchStridedSliceCopyMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    v: op_contract.Validated(OpsMetalRoute, StridedSliceCopyDims),
) Error!void {
    if (v.dims.out_rows == 0 or v.dims.H == 0) return;
    const params: QsSliceCopyParams = .{
        .B = v.dims.B,
        .Q = v.dims.Q,
        .q_start = v.dims.q_start,
        .E_d = v.dims.E_d,
        .H = v.dims.H,
    };
    const pso = try getGroupOpsCopyPso(dev, cache, strided_slice_copy_bf16_contract.kernels.get(v.route)[0], .native);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsSliceCopyParams, &params, 2);
    const h_vecs = ceilDiv(v.dims.H, 8);
    try enc.launchThreads(ticket, .{ h_vecs, v.dims.out_rows, 1 }, .{ @min(h_vecs, 256), 1, 1 });
}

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
    const r = try opsMetalRoute(dev);
    const facts: op_contract.Facts(StridedSliceCopyArg) = .init(.{
        .src = src.facts(),
        .dst = dst.facts(),
    });
    const scalars: StridedSliceCopyScalars = .{
        .B = B,
        .Q = Q,
        .q_start = q_start,
        .E_d = E_d,
        .H = H,
    };
    const v = try op_contract.validate(&strided_slice_copy_bf16_contract, r, &facts, scalars);
    switch (v.route) {
        .metal => try dispatchStridedSliceCopyMetal(dev, cache, enc, src, dst, v),
    }
}

pub const ConcatAxis2Arg = enum(u8) {
    a = 0,
    b = 1,
    out = 2,
};

pub const ConcatAxis2Route = enum(u8) {
    vec16 = 0,
    scalar = 1,
};

pub const ConcatAxis2Scalars = struct {
    outer: u32,
    a_dim: u32,
    b_dim: u32,
    inner: u32,
};

pub const ConcatAxis2Dims = struct {
    outer: u32,
    a_dim: u32,
    b_dim: u32,
    inner: u32,
    inner_v: u32,
    total_rows: u32,
    total: u32,
};

fn concatAxis2Dims(
    facts: *const op_contract.Facts(ConcatAxis2Arg),
    s: ConcatAxis2Scalars,
) op_contract.Error!op_contract.Need(ConcatAxis2Arg, ConcatAxis2Dims) {
    const af = facts.get(.a) orelse return error.InvalidShape;
    const sum_dim = try op_contract.checkedAddU64(s.a_dim, s.b_dim);
    if (sum_dim > op_contract.index_limit) return error.InvalidShape;
    const total_rows = try op_contract.checkedMulU64(s.outer, sum_dim);
    if (total_rows > op_contract.index_limit) return error.InvalidShape;
    const total = try op_contract.checkedMulU64(total_rows, s.inner);
    if (total > op_contract.index_limit) return error.InvalidShape;
    const inner_bytes = try op_contract.checkedMulU64(s.inner, af.dtype.byteSize());
    const inner_v_u64 = inner_bytes >> 4;
    if (inner_v_u64 > op_contract.index_limit) return error.InvalidShape;
    if (total == 0) {
        return .{
            .dims = .{
                .outer = s.outer,
                .a_dim = s.a_dim,
                .b_dim = s.b_dim,
                .inner = s.inner,
                .inner_v = @intCast(inner_v_u64),
                .total_rows = @intCast(total_rows),
                .total = 0,
            },
            .elems = .init(.{ .a = 0, .b = 0, .out = 0 }),
        };
    }
    const need_a = try op_contract.checkedMulU64(s.outer, try op_contract.checkedMulU64(s.a_dim, s.inner));
    const need_b = try op_contract.checkedMulU64(s.outer, try op_contract.checkedMulU64(s.b_dim, s.inner));
    return .{
        .dims = .{
            .outer = s.outer,
            .a_dim = s.a_dim,
            .b_dim = s.b_dim,
            .inner = s.inner,
            .inner_v = @intCast(inner_v_u64),
            .total_rows = @intCast(total_rows),
            .total = @intCast(total),
        },
        .elems = .init(.{ .a = need_a, .b = need_b, .out = total }),
    };
}

pub const concat_axis2_contract: op_contract.OpContract(
    ConcatAxis2Arg,
    ConcatAxis2Route,
    ConcatAxis2Scalars,
    ConcatAxis2Dims,
) = .{
    .args = .init(.{
        .a = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = DTYPE_124_BYTES,
            .dtype_as = null,
            .layout = .init(.{ .vec16 = .row_contiguous, .scalar = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .b = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = DTYPE_124_BYTES,
            .dtype_as = @intFromEnum(ConcatAxis2Arg.a),
            .layout = .init(.{ .vec16 = .row_contiguous, .scalar = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = DTYPE_124_BYTES,
            .dtype_as = @intFromEnum(ConcatAxis2Arg.a),
            .layout = .init(.{ .vec16 = .row_contiguous, .scalar = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .vec16 = &.{"qs_concat2_vec16"},
        .scalar = &.{ "qs_concat2_u8", "qs_concat2_u16", "qs_concat2_u32" },
    }),
    .dims = concatAxis2Dims,
};

fn concatAxis2Route(dev: Device, a: Tensor, b: Tensor, out: Tensor, inner: u32) Error!ConcatAxis2Route {
    return switch (dev.vt.kind) {
        .metal => blk: {
            if (!DTYPE_124_BYTES.contains(a.dtype)) return Error.InvalidDType;
            const elem_bytes = a.dtype.byteSize();
            const inner_bytes = op_contract.checkedMulU64(inner, elem_bytes) catch return Error.InvalidShape;
            if (a.mtlBuf() != null and b.mtlBuf() != null and out.mtlBuf() != null and
                op_contract.isByteOffsetAligned(a.facts(), 16) and
                op_contract.isByteOffsetAligned(b.facts(), 16) and
                op_contract.isByteOffsetAligned(out.facts(), 16) and
                inner_bytes >= 16 and (inner_bytes & 15) == 0)
            {
                break :blk .vec16;
            }
            break :blk .scalar;
        },
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchConcatAxis2Vec16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    v: op_contract.Validated(ConcatAxis2Route, ConcatAxis2Dims),
    caller: MathCaller,
) Error!void {
    if (v.dims.total == 0) return;
    const params_v: QsConcatParams = .{
        .outer = v.dims.outer,
        .a_dim = v.dims.a_dim,
        .b_dim = v.dims.b_dim,
        .inner = v.dims.inner_v,
    };
    const pso_v = try getGroupOpsCopyPso(dev, cache, "qs_concat2_vec16", caller);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso_v);
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(b, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsConcatParams, &params_v, 3);
    const tg_x = @min(v.dims.inner_v, 256);
    const tg_y = @min(v.dims.total_rows, 256 / tg_x);
    try enc.launchThreads(ticket, .{ v.dims.inner_v, v.dims.total_rows, 1 }, .{ tg_x, tg_y, 1 });
}

fn dispatchConcatAxis2Scalar(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    v: op_contract.Validated(ConcatAxis2Route, ConcatAxis2Dims),
    caller: MathCaller,
) Error!void {
    if (v.dims.total == 0) return;
    const params: QsConcatParams = .{
        .outer = v.dims.outer,
        .a_dim = v.dims.a_dim,
        .b_dim = v.dims.b_dim,
        .inner = v.dims.inner,
    };
    const fn_name: [:0]const u8 = switch (a.dtype) {
        .int8, .uint8, .bool_ => "qs_concat2_u8",
        .bfloat16, .float16, .uint16, .int16 => "qs_concat2_u16",
        .float32, .int32, .uint32 => "qs_concat2_u32",
        else => unreachable,
    };
    const pso = try getGroupOpsCopyPso(dev, cache, fn_name, caller);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(b, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsConcatParams, &params, 3);
    try enc.launchThreads(ticket, .{ v.dims.total, 1, 1 }, .{ @min(v.dims.total, 256), 1, 1 });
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
    return concatAxis2WithCaller(dev, cache, enc, a, b, out, outer, a_dim, b_dim, inner, .native);
}

fn concatAxis2WithCaller(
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
    caller: MathCaller,
) Error!void {
    const r = try concatAxis2Route(dev, a, b, out, inner);
    const facts: op_contract.Facts(ConcatAxis2Arg) = .init(.{
        .a = a.facts(),
        .b = b.facts(),
        .out = out.facts(),
    });
    const scalars: ConcatAxis2Scalars = .{
        .outer = outer,
        .a_dim = a_dim,
        .b_dim = b_dim,
        .inner = inner,
    };
    const v = try op_contract.validate(&concat_axis2_contract, r, &facts, scalars);
    switch (v.route) {
        .vec16 => try dispatchConcatAxis2Vec16(dev, cache, enc, a, b, out, v, caller),
        .scalar => try dispatchConcatAxis2Scalar(dev, cache, enc, a, b, out, v, caller),
    }
}

pub const ConcatAxisArg = enum(u8) {
    out = 0,
};

pub const ConcatAxisRoute = enum(u8) {
    pair = 0,
    place = 1,
};

pub const ConcatAxisScalars = struct {
    inputs: []const Tensor,
    axis: usize,
};

pub const ConcatAxisDims = struct {
    outer: u32,
    inner: u32,
    inner_bytes: u64,
    total_axis_dim: u32,
    a_dim_if_pair: u32,
    b_dim_if_pair: u32,
};

fn concatAxisDims(
    facts: *const op_contract.Facts(ConcatAxisArg),
    s: ConcatAxisScalars,
) op_contract.Error!op_contract.Need(ConcatAxisArg, ConcatAxisDims) {
    if (s.inputs.len == 0) return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    if (of.ndim == 0 or s.axis >= of.ndim) return error.InvalidShape;

    const first = s.inputs[0].facts();
    if (first.dtype != of.dtype) return error.InvalidDType;
    if (first.ndim != of.ndim) return error.InvalidShape;

    var outer_u: u64 = 1;
    for (0..s.axis) |d| {
        if (of.shape[d] != first.shape[d]) return error.InvalidShape;
        const dim_u = try op_contract.checkedDimU32(first.shape[d]);
        outer_u = try op_contract.checkedMulU64(outer_u, dim_u);
    }
    var inner_u: u64 = 1;
    for (s.axis + 1..of.ndim) |d| {
        if (of.shape[d] != first.shape[d]) return error.InvalidShape;
        const dim_u = try op_contract.checkedDimU32(first.shape[d]);
        inner_u = try op_contract.checkedMulU64(inner_u, dim_u);
    }
    if (outer_u > op_contract.index_limit or inner_u > op_contract.index_limit) return error.InvalidShape;

    var total_axis_dim: u64 = 0;
    for (s.inputs) |inp| {
        const inf = inp.facts();
        if (inf.dtype != of.dtype) return error.InvalidDType;
        if (inf.ndim != of.ndim) return error.InvalidShape;
        if ((try op_contract.layoutOf(inf)) != .row_contiguous) return error.InvalidShape;
        _ = try op_contract.computeSpan(inf);
        if (try op_contract.overlaps(inf, of)) return error.InvalidShape;
        for (0..of.ndim) |d| {
            if (d != s.axis and inf.shape[d] != first.shape[d]) return error.InvalidShape;
        }
        const ax_d = try op_contract.checkedDimU32(inf.shape[s.axis]);
        total_axis_dim = try op_contract.checkedAddU64(total_axis_dim, ax_d);
        if (total_axis_dim > op_contract.index_limit) return error.InvalidShape;
    }
    if (of.shape[s.axis] < 0 or @as(u64, @intCast(of.shape[s.axis])) != total_axis_dim) return error.InvalidShape;
    const total_out = try op_contract.checkedMulU64(try op_contract.checkedMulU64(outer_u, total_axis_dim), inner_u);
    if (total_out > op_contract.index_limit) return error.InvalidShape;
    const inner_bytes = try op_contract.checkedMulU64(inner_u, of.dtype.byteSize());
    const a_dim: u32 = if (s.inputs.len == 2) @intCast(s.inputs[0].shape[s.axis]) else 0;
    const b_dim: u32 = if (s.inputs.len == 2) @intCast(s.inputs[1].shape[s.axis]) else 0;
    return .{
        .dims = .{
            .outer = @intCast(outer_u),
            .inner = @intCast(inner_u),
            .inner_bytes = inner_bytes,
            .total_axis_dim = @intCast(total_axis_dim),
            .a_dim_if_pair = a_dim,
            .b_dim_if_pair = b_dim,
        },
        .elems = .init(.{ .out = total_out }),
    };
}

pub const concat_axis_contract: op_contract.OpContract(
    ConcatAxisArg,
    ConcatAxisRoute,
    ConcatAxisScalars,
    ConcatAxisDims,
) = .{
    .args = .init(.{
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.at_least_1,
            .dtypes = DTYPE_124_BYTES,
            .dtype_as = null,
            .layout = .init(.{ .pair = .row_contiguous, .place = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .pair = &.{ "qs_concat2_vec16", "qs_concat2_u8", "qs_concat2_u16", "qs_concat2_u32" },
        .place = &.{ "qs_concat_place_vec16", "qs_concat_place_u8", "qs_concat_place_u16", "qs_concat_place_u32" },
    }),
    .dims = concatAxisDims,
};

fn concatAxisRoute(dev: Device, inputs: []const Tensor) Error!ConcatAxisRoute {
    return switch (dev.vt.kind) {
        .metal => if (inputs.len == 2) .pair else .place,
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchConcatAxisPair(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    inputs: []const Tensor,
    out: Tensor,
    v: op_contract.Validated(ConcatAxisRoute, ConcatAxisDims),
    caller: MathCaller,
) Error!void {
    if (v.dims.outer == 0 or v.dims.inner == 0 or v.dims.total_axis_dim == 0) return;
    return concatAxis2WithCaller(
        dev,
        cache,
        enc,
        inputs[0],
        inputs[1],
        out,
        v.dims.outer,
        v.dims.a_dim_if_pair,
        v.dims.b_dim_if_pair,
        v.dims.inner,
        caller,
    );
}

fn dispatchConcatAxisPlace(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    inputs: []const Tensor,
    out: Tensor,
    axis: usize,
    v: op_contract.Validated(ConcatAxisRoute, ConcatAxisDims),
    caller: MathCaller,
) Error!void {
    if (v.dims.outer == 0 or v.dims.inner == 0 or v.dims.total_axis_dim == 0) return;
    const out_al16 = out.mtlBuf() != null and op_contract.isByteOffsetAligned(out.facts(), 16) and
        v.dims.inner_bytes >= 16 and (v.dims.inner_bytes & 15) == 0;
    const scalar_fn: [:0]const u8 = switch (out.dtype) {
        .int8, .uint8, .bool_ => "qs_concat_place_u8",
        .bfloat16, .float16, .uint16, .int16 => "qs_concat_place_u16",
        .float32, .int32, .uint32 => "qs_concat_place_u32",
        else => unreachable,
    };
    const ticket = v.ticket();
    var dst_off: u32 = 0;
    for (inputs) |inp| {
        const src_dim: u32 = @intCast(inp.shape[axis]);
        if (src_dim == 0) continue;
        const rows = std.math.mul(u32, v.dims.outer, src_dim) catch return Error.InvalidShape;
        if (out_al16 and inp.mtlBuf() != null and op_contract.isByteOffsetAligned(inp.facts(), 16)) {
            const inner_v: u32 = @intCast(v.dims.inner_bytes >> 4);
            const params_v: QsConcatPlaceParams = .{
                .outer = v.dims.outer,
                .src_dim = src_dim,
                .dst_dim = v.dims.total_axis_dim,
                .dst_off = dst_off,
                .inner = inner_v,
            };
            const pso_v = try getGroupOpsLayoutPso(dev, cache, "qs_concat_place_vec16", caller);
            try enc.bindPipeline(ticket, pso_v);
            try enc.setTensorReadOnly(inp, 0);
            try enc.setTensor(out, 1);
            try enc.setValue(QsConcatPlaceParams, &params_v, 2);
            const tg_x = @min(inner_v, 256);
            const tg_y = @min(rows, 256 / tg_x);
            try enc.launchThreads(ticket, .{ inner_v, rows, 1 }, .{ tg_x, tg_y, 1 });
        } else {
            const params: QsConcatPlaceParams = .{
                .outer = v.dims.outer,
                .src_dim = src_dim,
                .dst_dim = v.dims.total_axis_dim,
                .dst_off = dst_off,
                .inner = v.dims.inner,
            };
            const pso = try getGroupOpsLayoutPso(dev, cache, scalar_fn, caller);
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(inp, 0);
            try enc.setTensor(out, 1);
            try enc.setValue(QsConcatPlaceParams, &params, 2);
            const tg_x = @min(v.dims.inner, 256);
            const tg_y = @min(rows, 256 / tg_x);
            try enc.launchThreads(ticket, .{ v.dims.inner, rows, 1 }, .{ tg_x, tg_y, 1 });
        }
        dst_off += src_dim;
    }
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
    return concatAxisWithCaller(dev, cache, enc, inputs, out, axis, .native);
}

fn concatAxisWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    inputs: []const Tensor,
    out: Tensor,
    axis: usize,
    caller: MathCaller,
) Error!void {
    const r = try concatAxisRoute(dev, inputs);
    const facts: op_contract.Facts(ConcatAxisArg) = .init(.{
        .out = out.facts(),
    });
    const scalars: ConcatAxisScalars = .{
        .inputs = inputs,
        .axis = axis,
    };
    const v = try op_contract.validate(&concat_axis_contract, r, &facts, scalars);
    switch (v.route) {
        .pair => try dispatchConcatAxisPair(dev, cache, enc, inputs, out, v, caller),
        .place => try dispatchConcatAxisPlace(dev, cache, enc, inputs, out, axis, v, caller),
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
    _pad: u32,
    shape: [8]i32,
    a_strides: [8]i64,
    b_strides: [8]i64,
};

pub const ElemwiseBf16Arg = enum(u8) {
    a = 0,
    b = 1,
    out = 2,
};

pub const ElemwiseBf16Route = enum(u8) {
    metal_v8 = 0,
    metal_scalar = 1,
};

pub const ElemwiseBf16Dims = struct {
    count: u32,
};

fn elemwiseBf16Dims(
    facts: *const op_contract.Facts(ElemwiseBf16Arg),
    _: void,
) op_contract.Error!op_contract.Need(ElemwiseBf16Arg, ElemwiseBf16Dims) {
    const af = facts.get(.a) orelse return error.InvalidShape;
    const count = try op_contract.checkedElemCount(af);
    return .{
        .dims = .{ .count = @intCast(count) },
        .elems = .init(.{ .a = count, .b = count, .out = count }),
    };
}

pub const elemwise_bf16_contract: op_contract.OpContract(
    ElemwiseBf16Arg,
    ElemwiseBf16Route,
    void,
    ElemwiseBf16Dims,
) = .{
    .args = .init(.{
        .a = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal_v8 = .row_contiguous, .metal_scalar = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .b = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(ElemwiseBf16Arg.a),
            .layout = .init(.{ .metal_v8 = .row_contiguous, .metal_scalar = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(ElemwiseBf16Arg.a),
            .layout = .init(.{ .metal_v8 = .row_contiguous, .metal_scalar = .row_contiguous }),
            .extent = .exact,
            .in_place_with = @intFromEnum(ElemwiseBf16Arg.a),
        },
    }),
    .kernels = .init(.{
        .metal_v8 = &.{ "qs_elemwise_bf16_v8", "qs_elemwise_gate_mul_bf16_v8" },
        .metal_scalar = &.{ "qs_elemwise_bf16", "qs_elemwise_gate_mul_bf16" },
    }),
    .dims = elemwiseBf16Dims,
};

fn elemwiseBf16Route(dev: Device, a: Tensor, b: Tensor, out: Tensor) Error!ElemwiseBf16Route {
    return switch (dev.vt.kind) {
        .metal => blk: {
            const af = a.facts();
            const count = op_contract.checkedElemCount(af) catch break :blk .metal_scalar;
            if (count >= 8 and count <= 0xFFFF_FFF8 and
                op_contract.isByteOffsetAligned(af, 8) and
                op_contract.isByteOffsetAligned(b.facts(), 8) and
                op_contract.isByteOffsetAligned(out.facts(), 8))
            {
                break :blk .metal_v8;
            }
            break :blk .metal_scalar;
        },
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchElemwiseBf16Metal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    op_code: u32,
    v: op_contract.Validated(ElemwiseBf16Route, ElemwiseBf16Dims),
    caller: MathCaller,
) Error!void {
    if (v.dims.count == 0) return;
    const params: QsElemParams = .{ .count = v.dims.count, .op = op_code, .val_f = 0, .val_u = 0 };
    const ks = elemwise_bf16_contract.kernels.get(v.route);
    const fn_name = if (op_code == 2) ks[1] else ks[0];
    const pso = try getGroupOpsLayoutPso(dev, cache, fn_name, caller);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(b, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsElemParams, &params, 3);
    if (v.route == .metal_v8) {
        const n_v8: u32 = (v.dims.count + 7) >> 3;
        try enc.launchThreads(ticket, .{ n_v8, 1, 1 }, .{ @min(n_v8, 256), 1, 1 });
    } else {
        try enc.launchThreads(ticket, .{ v.dims.count, 1, 1 }, .{ @min(v.dims.count, 256), 1, 1 });
    }
}

pub const ElemwiseBf16Op = enum(u32) { add = 0, mul = 1, silu_mul = 2 };

pub fn elemwiseBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    op: ElemwiseBf16Op,
) Error!void {
    return elemwiseBf16WithCaller(dev, cache, enc, a, b, out, op, .native);
}

fn elemwiseBf16WithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    op: ElemwiseBf16Op,
    caller: MathCaller,
) Error!void {
    const r = try elemwiseBf16Route(dev, a, b, out);
    const facts: op_contract.Facts(ElemwiseBf16Arg) = .init(.{
        .a = a.facts(),
        .b = b.facts(),
        .out = out.facts(),
    });
    const v = try op_contract.validate(&elemwise_bf16_contract, r, &facts, {});
    switch (v.route) {
        .metal_v8, .metal_scalar => try dispatchElemwiseBf16Metal(dev, cache, enc, a, b, out, @intFromEnum(op), v, caller),
    }
}

pub const ElemwiseBroadcastArg = enum(u8) {
    a = 0,
    b = 1,
    out = 2,
};

pub const ElemwiseBroadcastRoute = enum(u8) {
    fast_bf16 = 0,
    bcast_bf16 = 1,
    bcast_f32 = 2,
};

pub const ElemwiseBroadcastDims = struct {
    total: u32,
    ndim: u32,
    shape: [8]i32,
    a_strides: [8]i64,
    b_strides: [8]i64,
};

fn elemwiseBroadcastDims(
    facts: *const op_contract.Facts(ElemwiseBroadcastArg),
    _: void,
) op_contract.Error!op_contract.Need(ElemwiseBroadcastArg, ElemwiseBroadcastDims) {
    const af = facts.get(.a) orelse return error.InvalidShape;
    const bf = facts.get(.b) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    if (af.ndim > of.ndim or bf.ndim > of.ndim) return error.InvalidShape;
    const total = try op_contract.checkedElemCount(of);
    var a_st: [8]i64 = @splat(0);
    var b_st: [8]i64 = @splat(0);
    const out_nd: usize = of.ndim;
    for (0..out_nd) |i| {
        const od = of.shape[i];
        if (i + af.ndim >= out_nd) {
            const ai = i + af.ndim - out_nd;
            const ad = af.shape[ai];
            if (ad == od) {
                a_st[i] = af.strides[ai];
            } else if (ad == 1) {
                a_st[i] = 0;
            } else {
                return error.InvalidShape;
            }
        }
        if (i + bf.ndim >= out_nd) {
            const bi = i + bf.ndim - out_nd;
            const bd = bf.shape[bi];
            if (bd == od) {
                b_st[i] = bf.strides[bi];
            } else if (bd == 1) {
                b_st[i] = 0;
            } else {
                return error.InvalidShape;
            }
        }
    }
    return .{
        .dims = .{
            .total = @intCast(total),
            .ndim = of.ndim,
            .shape = of.shape,
            .a_strides = a_st,
            .b_strides = b_st,
        },
        .elems = .init(.{
            .a = try op_contract.checkedElemCount(af),
            .b = try op_contract.checkedElemCount(bf),
            .out = total,
        }),
    };
}

pub const elemwise_broadcast_contract: op_contract.OpContract(
    ElemwiseBroadcastArg,
    ElemwiseBroadcastRoute,
    void,
    ElemwiseBroadcastDims,
) = .{
    .args = .init(.{
        .a = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
            .dtype_as = null,
            .layout = .init(.{
                .fast_bf16 = .row_contiguous,
                .bcast_bf16 = .strided,
                .bcast_f32 = .strided,
            }),
            .extent = .exact,
            .in_place_with = null,
        },
        .b = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
            .dtype_as = @intFromEnum(ElemwiseBroadcastArg.a),
            .layout = .init(.{
                .fast_bf16 = .row_contiguous,
                .bcast_bf16 = .strided,
                .bcast_f32 = .strided,
            }),
            .extent = .exact,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.range(1, op_contract.MAX_DIMS),
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
            .dtype_as = @intFromEnum(ElemwiseBroadcastArg.a),
            .layout = .init(.{
                .fast_bf16 = .row_contiguous,
                .bcast_bf16 = .row_contiguous,
                .bcast_f32 = .row_contiguous,
            }),
            .extent = .exact,
            .in_place_with = @intFromEnum(ElemwiseBroadcastArg.a),
        },
    }),
    .kernels = .init(.{
        .fast_bf16 = &.{ "qs_elemwise_bf16_v8", "qs_elemwise_bf16", "qs_elemwise_gate_mul_bf16_v8", "qs_elemwise_gate_mul_bf16" },
        .bcast_bf16 = &.{ "qs_elemwise_bcast_bf16", "qs_elemwise_bcast_gate_mul_bf16" },
        .bcast_f32 = &.{"qs_elemwise_bcast_f32"},
    }),
    .dims = elemwiseBroadcastDims,
};

fn elemwiseBroadcastRoute(dev: Device, a: Tensor, b: Tensor, out: Tensor, op: ElemOp) Error!ElemwiseBroadcastRoute {
    return switch (dev.vt.kind) {
        .metal => switch (a.dtype) {
            .bfloat16 => blk: {
                const a_rc = (op_contract.layoutOf(a.facts()) catch .strided) == .row_contiguous;
                const b_rc = (op_contract.layoutOf(b.facts()) catch .strided) == .row_contiguous;
                if (a_rc and b_rc and a.ndim == out.ndim and b.ndim == out.ndim and
                    a.ndim <= op_contract.MAX_DIMS and
                    std.mem.eql(i32, a.shape[0..a.ndim], out.shape[0..out.ndim]) and
                    std.mem.eql(i32, b.shape[0..b.ndim], out.shape[0..out.ndim]) and
                    (op == .add or op == .mul or op == .silu_mul))
                {
                    break :blk .fast_bf16;
                }
                break :blk .bcast_bf16;
            },
            .float32 => .bcast_f32,
            else => Error.InvalidDType,
        },
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchElemwiseBroadcastFastBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    op: ElemOp,
    v: op_contract.Validated(ElemwiseBroadcastRoute, ElemwiseBroadcastDims),
) Error!void {
    if (v.dims.total == 0) return;
    return elemwiseBf16(dev, cache, enc, a, b, out, switch (op) {
        .add => .add,
        .mul => .mul,
        .silu_mul => .silu_mul,
        else => unreachable,
    });
}

fn dispatchElemwiseBroadcastMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    op: ElemOp,
    v: op_contract.Validated(ElemwiseBroadcastRoute, ElemwiseBroadcastDims),
) Error!void {
    if (v.dims.total == 0) return;
    const params: QsBcastElemParams = .{
        .total = v.dims.total,
        .ndim = v.dims.ndim,
        .op = @intFromEnum(op),
        ._pad = 0,
        .shape = v.dims.shape,
        .a_strides = v.dims.a_strides,
        .b_strides = v.dims.b_strides,
    };
    const ks = elemwise_broadcast_contract.kernels.get(v.route);
    const fn_name = if (v.route == .bcast_bf16 and op == .silu_mul) ks[1] else ks[0];
    const pso = try getGroupOpsLayoutPso(dev, cache, fn_name, .native);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(b, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsBcastElemParams, &params, 3);
    try enc.launchThreads(ticket, .{ v.dims.total, 1, 1 }, .{ @min(v.dims.total, 256), 1, 1 });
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
    const r = try elemwiseBroadcastRoute(dev, a, b, out, op);
    const facts: op_contract.Facts(ElemwiseBroadcastArg) = .init(.{
        .a = a.facts(),
        .b = b.facts(),
        .out = out.facts(),
    });
    const v = try op_contract.validate(&elemwise_broadcast_contract, r, &facts, {});
    switch (v.route) {
        .fast_bf16 => try dispatchElemwiseBroadcastFastBf16(dev, cache, enc, a, b, out, op, v),
        .bcast_bf16, .bcast_f32 => try dispatchElemwiseBroadcastMetal(dev, cache, enc, a, b, out, op, v),
    }
}

pub const FillArg = enum(u8) {
    out = 0,
};

pub const FillDims = struct {
    count: u32,
};

fn fillDims(
    facts: *const op_contract.Facts(FillArg),
    _: void,
) op_contract.Error!op_contract.Need(FillArg, FillDims) {
    const of = facts.get(.out) orelse return error.InvalidShape;
    const count = try op_contract.checkedElemCount(of);
    return .{
        .dims = .{ .count = @intCast(count) },
        .elems = .init(.{ .out = count }),
    };
}

pub const FillBf16Route = enum(u8) {
    vec8 = 0,
    scalar = 1,
};

pub const fill_bf16_contract: op_contract.OpContract(
    FillArg,
    FillBf16Route,
    void,
    FillDims,
) = .{
    .args = .init(.{
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .vec8 = .row_contiguous, .scalar = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .vec8 = &.{"qs_fill_bf16_vec8"},
        .scalar = &.{"qs_fill_bf16"},
    }),
    .dims = fillDims,
};

fn fillBf16Route(dev: Device, out: Tensor) Error!FillBf16Route {
    return switch (dev.vt.kind) {
        .metal => blk: {
            const f = out.facts();
            const count = op_contract.checkedElemCount(f) catch break :blk .scalar;
            if (out.mtlBuf() != null and op_contract.isByteOffsetAligned(f, 16) and count >= 8) {
                break :blk .vec8;
            }
            break :blk .scalar;
        },
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchFillBf16Metal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    out: Tensor,
    value: f32,
    v: op_contract.Validated(FillBf16Route, FillDims),
    caller: MathCaller,
) Error!void {
    if (v.dims.count == 0) return;
    const params: QsElemParams = .{ .count = v.dims.count, .op = 0, .val_f = value, .val_u = 0 };
    const pso = try getGroupOpsCopyPso(dev, cache, fill_bf16_contract.kernels.get(v.route)[0], caller);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensor(out, 0);
    try enc.setValue(QsElemParams, &params, 1);
    const n_threads: u32 = if (v.route == .vec8) ceilDiv(v.dims.count, 8) else v.dims.count;
    try enc.launchThreads(ticket, .{ n_threads, 1, 1 }, .{ @min(n_threads, 256), 1, 1 });
}

pub fn fillBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    out: Tensor,
    value: f32,
) Error!void {
    return fillBf16WithCaller(dev, cache, enc, out, value, .native);
}

fn fillBf16WithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    out: Tensor,
    value: f32,
    caller: MathCaller,
) Error!void {
    const r = try fillBf16Route(dev, out);
    const facts: op_contract.Facts(FillArg) = .init(.{ .out = out.facts() });
    const v = try op_contract.validate(&fill_bf16_contract, r, &facts, {});
    switch (v.route) {
        .vec8, .scalar => try dispatchFillBf16Metal(dev, cache, enc, out, value, v, caller),
    }
}

pub const Fill32Route = enum(u8) {
    vec16 = 0,
    vec4 = 1,
    scalar = 2,
};

pub const fill_u32_contract: op_contract.OpContract(
    FillArg,
    Fill32Route,
    void,
    FillDims,
) = .{
    .args = .init(.{
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .uint32, .int32 }),
            .dtype_as = null,
            .layout = .init(.{ .vec16 = .row_contiguous, .vec4 = .row_contiguous, .scalar = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .vec16 = &.{"qs_fill_u32_vec16"},
        .vec4 = &.{"qs_fill_u32_vec4"},
        .scalar = &.{"qs_fill_u32"},
    }),
    .dims = fillDims,
};

fn fill32Route(dev: Device, out: Tensor) Error!Fill32Route {
    return switch (dev.vt.kind) {
        .metal => blk: {
            const f = out.facts();
            const count = op_contract.checkedElemCount(f) catch break :blk .scalar;
            if (out.mtlBuf() != null and op_contract.isByteOffsetAligned(f, 16)) {
                if (count >= 64) break :blk .vec16;
                if (count >= 4) break :blk .vec4;
            }
            break :blk .scalar;
        },
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchFillU32Metal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    out: Tensor,
    value: u32,
    v: op_contract.Validated(Fill32Route, FillDims),
    caller: MathCaller,
) Error!void {
    if (v.dims.count == 0) return;
    const params: QsElemParams = .{ .count = v.dims.count, .op = 0, .val_f = 0, .val_u = value };
    const pso = try getGroupOpsCopyPso(dev, cache, fill_u32_contract.kernels.get(v.route)[0], caller);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensor(out, 0);
    try enc.setValue(QsElemParams, &params, 1);
    const n_threads: u32 = switch (v.route) {
        .vec16 => ceilDiv(v.dims.count, 16),
        .vec4 => ceilDiv(v.dims.count, 4),
        .scalar => v.dims.count,
    };
    try enc.launchThreads(ticket, .{ n_threads, 1, 1 }, .{ @min(n_threads, 256), 1, 1 });
}

pub fn fillU32(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    out: Tensor,
    value: u32,
) Error!void {
    return fillU32WithCaller(dev, cache, enc, out, value, .native);
}

fn fillU32WithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    out: Tensor,
    value: u32,
    caller: MathCaller,
) Error!void {
    const r = try fill32Route(dev, out);
    const facts: op_contract.Facts(FillArg) = .init(.{ .out = out.facts() });
    const v = try op_contract.validate(&fill_u32_contract, r, &facts, {});
    switch (v.route) {
        .vec16, .vec4, .scalar => try dispatchFillU32Metal(dev, cache, enc, out, value, v, caller),
    }
}

pub const fill_f32_contract: op_contract.OpContract(
    FillArg,
    Fill32Route,
    void,
    FillDims,
) = .{
    .args = .init(.{
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{ .vec16 = .row_contiguous, .vec4 = .row_contiguous, .scalar = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .vec16 = &.{"qs_fill_u32_vec16"},
        .vec4 = &.{"qs_fill_f32_vec4"},
        .scalar = &.{"qs_fill_f32"},
    }),
    .dims = fillDims,
};

fn dispatchFillF32Metal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    out: Tensor,
    value: f32,
    v: op_contract.Validated(Fill32Route, FillDims),
    caller: MathCaller,
) Error!void {
    if (v.dims.count == 0) return;
    const params: QsElemParams = .{ .count = v.dims.count, .op = 0, .val_f = value, .val_u = @bitCast(value) };
    const pso = try getGroupOpsCopyPso(dev, cache, fill_f32_contract.kernels.get(v.route)[0], caller);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensor(out, 0);
    try enc.setValue(QsElemParams, &params, 1);
    const n_threads: u32 = switch (v.route) {
        .vec16 => ceilDiv(v.dims.count, 16),
        .vec4 => ceilDiv(v.dims.count, 4),
        .scalar => v.dims.count,
    };
    try enc.launchThreads(ticket, .{ n_threads, 1, 1 }, .{ @min(n_threads, 256), 1, 1 });
}

pub fn fillF32(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    out: Tensor,
    value: f32,
) Error!void {
    return fillF32WithCaller(dev, cache, enc, out, value, .native);
}

fn fillF32WithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    out: Tensor,
    value: f32,
    caller: MathCaller,
) Error!void {
    const r = try fill32Route(dev, out);
    const facts: op_contract.Facts(FillArg) = .init(.{ .out = out.facts() });
    const v = try op_contract.validate(&fill_f32_contract, r, &facts, {});
    switch (v.route) {
        .vec16, .vec4, .scalar => try dispatchFillF32Metal(dev, cache, enc, out, value, v, caller),
    }
}

pub const FillAnyRoute = enum(u8) {
    bf16 = 0,
    f32 = 1,
    i32 = 2,
    u32 = 3,
};

pub const FillAnyDims = struct {
    count: u32,
    u32_bits: u32,
};

fn fillAnyDims(
    facts: *const op_contract.Facts(FillArg),
    value: f32,
) op_contract.Error!op_contract.Need(FillArg, FillAnyDims) {
    const of = facts.get(.out) orelse return error.InvalidShape;
    const count = try op_contract.checkedElemCount(of);
    const u32_bits: u32 = switch (of.dtype) {
        .bfloat16, .float32 => @bitCast(value),
        .int32 => blk_i: {
            if (!std.math.isFinite(value) or value < -2147483648.0 or value > 2147483520.0) return error.InvalidShape;
            break :blk_i @bitCast(@as(i32, @intFromFloat(value)));
        },
        .uint32 => blk_u: {
            if (!std.math.isFinite(value) or value < 0.0 or value > 4294967040.0) return error.InvalidShape;
            break :blk_u @intFromFloat(value);
        },
        else => return error.InvalidDType,
    };
    return .{
        .dims = .{ .count = @intCast(count), .u32_bits = u32_bits },
        .elems = .init(.{ .out = count }),
    };
}

pub const fill_any_contract: op_contract.OpContract(
    FillArg,
    FillAnyRoute,
    f32,
    FillAnyDims,
) = .{
    .args = .init(.{
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32, .int32, .uint32 }),
            .dtype_as = null,
            .layout = .init(.{
                .bf16 = .row_contiguous,
                .f32 = .row_contiguous,
                .i32 = .row_contiguous,
                .u32 = .row_contiguous,
            }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .bf16 = &.{ "qs_fill_bf16_vec8", "qs_fill_bf16" },
        .f32 = &.{ "qs_fill_u32_vec16", "qs_fill_f32_vec4", "qs_fill_f32" },
        .i32 = &.{ "qs_fill_u32_vec16", "qs_fill_u32_vec4", "qs_fill_u32" },
        .u32 = &.{ "qs_fill_u32_vec16", "qs_fill_u32_vec4", "qs_fill_u32" },
    }),
    .dims = fillAnyDims,
};

fn fillAnyRoute(dev: Device, out: Tensor) Error!FillAnyRoute {
    return switch (dev.vt.kind) {
        .metal => switch (out.dtype) {
            .bfloat16 => .bf16,
            .float32 => .f32,
            .int32 => .i32,
            .uint32 => .u32,
            else => Error.InvalidDType,
        },
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchFillAny(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    out: Tensor,
    value: f32,
    v: op_contract.Validated(FillAnyRoute, FillAnyDims),
    caller: MathCaller,
) Error!void {
    return switch (v.route) {
        .bf16 => fillBf16WithCaller(dev, cache, enc, out, value, caller),
        .f32 => fillF32WithCaller(dev, cache, enc, out, value, caller),
        .i32, .u32 => fillU32WithCaller(dev, cache, enc, out, v.dims.u32_bits, caller),
    };
}

pub fn fillAny(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    out: Tensor,
    value: f32,
) Error!void {
    return fillAnyWithCaller(dev, cache, enc, out, value, .native);
}

fn fillAnyWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    out: Tensor,
    value: f32,
    caller: MathCaller,
) Error!void {
    const r = try fillAnyRoute(dev, out);
    const facts: op_contract.Facts(FillArg) = .init(.{ .out = out.facts() });
    const v = try op_contract.validate(&fill_any_contract, r, &facts, value);
    switch (v.route) {
        .bf16, .f32, .i32, .u32 => try dispatchFillAny(dev, cache, enc, out, value, v, caller),
    }
}

pub const CastArg = enum(u8) {
    src = 0,
    dst = 1,
};

pub const CastRoute = enum(u8) {
    bf16_to_f32 = 0,
    f32_to_bf16 = 1,
    u32_to_u32 = 2,
    i32_to_f32 = 3,
    f32_to_i32 = 4,
    i32_to_bf16 = 5,
    bf16_to_i32 = 6,
};

pub const CastDims = struct {
    count: u32,
};

fn castDims(
    facts: *const op_contract.Facts(CastArg),
    _: void,
) op_contract.Error!op_contract.Need(CastArg, CastDims) {
    const sf = facts.get(.src) orelse return error.InvalidShape;
    const count = try op_contract.checkedElemCount(sf);
    return .{
        .dims = .{ .count = @intCast(count) },
        .elems = .init(.{ .src = count, .dst = count }),
    };
}

const CAST_LAYOUT_RC = op_contract.LayoutCap(CastRoute).init(.{
    .bf16_to_f32 = .row_contiguous,
    .f32_to_bf16 = .row_contiguous,
    .u32_to_u32 = .row_contiguous,
    .i32_to_f32 = .row_contiguous,
    .f32_to_i32 = .row_contiguous,
    .i32_to_bf16 = .row_contiguous,
    .bf16_to_i32 = .row_contiguous,
});

pub const cast_contract: op_contract.OpContract(
    CastArg,
    CastRoute,
    void,
    CastDims,
) = .{
    .args = .init(.{
        .src = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32, .int32, .uint32 }),
            .dtype_as = null,
            .layout = CAST_LAYOUT_RC,
            .extent = .exact,
            .in_place_with = null,
        },
        .dst = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32, .int32, .uint32 }),
            .dtype_as = null,
            .layout = CAST_LAYOUT_RC,
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .bf16_to_f32 = &.{"qs_cast_bf16_to_f32"},
        .f32_to_bf16 = &.{"qs_cast_f32_to_bf16"},
        .u32_to_u32 = &.{"qs_cast_u32_to_u32"},
        .i32_to_f32 = &.{"qs_cast_i32_to_f32"},
        .f32_to_i32 = &.{"qs_cast_f32_to_i32"},
        .i32_to_bf16 = &.{"qs_cast_i32_to_bf16"},
        .bf16_to_i32 = &.{"qs_cast_bf16_to_i32"},
    }),
    .dims = castDims,
};

fn castRoute(dev: Device, src: Tensor, dst: Tensor) Error!CastRoute {
    return switch (dev.vt.kind) {
        .metal => blk: {
            if (src.dtype == .bfloat16 and dst.dtype == .float32) break :blk .bf16_to_f32;
            if (src.dtype == .float32 and dst.dtype == .bfloat16) break :blk .f32_to_bf16;
            if ((src.dtype == .int32 or src.dtype == .uint32) and (dst.dtype == .int32 or dst.dtype == .uint32)) break :blk .u32_to_u32;
            if (src.dtype == .int32 and dst.dtype == .float32) break :blk .i32_to_f32;
            if (src.dtype == .float32 and dst.dtype == .int32) break :blk .f32_to_i32;
            if (src.dtype == .int32 and dst.dtype == .bfloat16) break :blk .i32_to_bf16;
            if (src.dtype == .bfloat16 and dst.dtype == .int32) break :blk .bf16_to_i32;
            return Error.InvalidDType;
        },
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchCastMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    v: op_contract.Validated(CastRoute, CastDims),
    caller: MathCaller,
) Error!void {
    if (v.dims.count == 0) return;
    const params: QsElemParams = .{ .count = v.dims.count, .op = 0, .val_f = 0, .val_u = 0 };
    const pso = try getGroupOpsCopyPso(dev, cache, cast_contract.kernels.get(v.route)[0], caller);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsElemParams, &params, 2);
    try enc.launchThreads(ticket, .{ v.dims.count, 1, 1 }, .{ @min(v.dims.count, 256), 1, 1 });
}

pub fn cast(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
) Error!void {
    return castWithCaller(dev, cache, enc, src, dst, .native);
}

fn castWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    caller: MathCaller,
) Error!void {
    const r = try castRoute(dev, src, dst);
    const facts: op_contract.Facts(CastArg) = .init(.{
        .src = src.facts(),
        .dst = dst.facts(),
    });
    const v = try op_contract.validate(&cast_contract, r, &facts, {});
    switch (v.route) {
        .bf16_to_f32, .f32_to_bf16, .u32_to_u32, .i32_to_f32, .f32_to_i32, .i32_to_bf16, .bf16_to_i32 => try dispatchCastMetal(dev, cache, enc, src, dst, v, caller),
    }
}

pub const SigmoidArg = enum(u8) {
    src = 0,
    dst = 1,
};

pub const SigmoidRoute = enum(u8) {
    metal_fast_bf16 = 0,
    metal_mlx_bf16 = 1,
    metal_fast_f32 = 2,
    metal_mlx_f32 = 3,
};

pub const SigmoidDims = struct {
    count: u32,
};

fn sigmoidDims(
    facts: *const op_contract.Facts(SigmoidArg),
    _: void,
) op_contract.Error!op_contract.Need(SigmoidArg, SigmoidDims) {
    const sf = facts.get(.src) orelse return error.InvalidShape;
    const count = try op_contract.checkedElemCount(sf);
    return .{
        .dims = .{ .count = @intCast(count) },
        .elems = .init(.{ .src = count, .dst = count }),
    };
}

const SIGMOID_LAYOUT_RC = op_contract.LayoutCap(SigmoidRoute).init(.{
    .metal_fast_bf16 = .row_contiguous,
    .metal_mlx_bf16 = .row_contiguous,
    .metal_fast_f32 = .row_contiguous,
    .metal_mlx_f32 = .row_contiguous,
});

pub const sigmoid_contract: op_contract.OpContract(
    SigmoidArg,
    SigmoidRoute,
    void,
    SigmoidDims,
) = .{
    .args = .init(.{
        .src = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
            .dtype_as = null,
            .layout = SIGMOID_LAYOUT_RC,
            .extent = .exact,
            .in_place_with = null,
        },
        .dst = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
            .dtype_as = @intFromEnum(SigmoidArg.src),
            .layout = SIGMOID_LAYOUT_RC,
            .extent = .exact,
            .in_place_with = @intFromEnum(SigmoidArg.src),
        },
    }),
    .kernels = .init(.{
        .metal_fast_bf16 = &.{"qs_sigmoid_bf16"},
        .metal_mlx_bf16 = &.{"qs_sigmoid_mlx_bf16"},
        .metal_fast_f32 = &.{"qs_ops_sigmoid_f32"},
        .metal_mlx_f32 = &.{"qs_sigmoid_mlx_f32"},
    }),
    .dims = sigmoidDims,
};

fn sigmoidRoute(dev: Device, src: Tensor, order: MathOrder) Error!SigmoidRoute {
    return switch (dev.vt.kind) {
        .metal => blk: {
            const use_mlx = order == .mlx;
            break :blk switch (src.dtype) {
                .bfloat16 => if (use_mlx) .metal_mlx_bf16 else .metal_fast_bf16,
                .float32 => if (use_mlx) .metal_mlx_f32 else .metal_fast_f32,
                else => Error.InvalidDType,
            };
        },
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchSigmoidMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    v: op_contract.Validated(SigmoidRoute, SigmoidDims),
    caller: MathCaller,
) Error!void {
    if (v.dims.count == 0) return;
    const params: QsElemParams = .{ .count = v.dims.count, .op = 0, .val_f = 0, .val_u = 0 };
    const pso = try getGroupOpsLayoutPso(dev, cache, sigmoid_contract.kernels.get(v.route)[0], caller);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsElemParams, &params, 2);
    try enc.launchThreads(ticket, .{ v.dims.count, 1, 1 }, .{ @min(v.dims.count, 256), 1, 1 });
}

pub fn sigmoid(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    order: MathOrder,
) Error!void {
    return sigmoidWithCaller(dev, cache, enc, src, dst, order, .native);
}

fn sigmoidWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const r = try sigmoidRoute(dev, src, order);
    const facts: op_contract.Facts(SigmoidArg) = .init(.{
        .src = src.facts(),
        .dst = dst.facts(),
    });
    const v = try op_contract.validate(&sigmoid_contract, r, &facts, {});
    switch (v.route) {
        .metal_fast_bf16, .metal_mlx_bf16, .metal_fast_f32, .metal_mlx_f32 => try dispatchSigmoidMetal(dev, cache, enc, src, dst, v, caller),
    }
}

pub const TileBf16Arg = enum(u8) {
    src = 0,
    dst = 1,
};

pub const TileBf16Scalars = struct {
    outer: u32,
    inner: u32,
    reps: u32,
};

pub const TileBf16Dims = struct {
    outer: u32,
    inner: u32,
    reps: u32,
    total: u32,
};

fn tileBf16Dims(
    _: *const op_contract.Facts(TileBf16Arg),
    s: TileBf16Scalars,
) op_contract.Error!op_contract.Need(TileBf16Arg, TileBf16Dims) {
    const rep_inner = try op_contract.checkedMulU64(s.reps, s.inner);
    const total = try op_contract.checkedMulU64(s.outer, rep_inner);
    if (total > op_contract.index_limit) return error.InvalidShape;
    if (total == 0) {
        return .{
            .dims = .{ .outer = s.outer, .inner = s.inner, .reps = s.reps, .total = 0 },
            .elems = .init(.{ .src = 0, .dst = 0 }),
        };
    }
    const need_src = try op_contract.checkedMulU64(s.outer, s.inner);
    return .{
        .dims = .{ .outer = s.outer, .inner = s.inner, .reps = s.reps, .total = @intCast(total) },
        .elems = .init(.{ .src = need_src, .dst = total }),
    };
}

pub const tile_bf16_contract: op_contract.OpContract(
    TileBf16Arg,
    OpsMetalRoute,
    TileBf16Scalars,
    TileBf16Dims,
) = .{
    .args = .init(.{
        .src = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .dst = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(TileBf16Arg.src),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{"qs_tile_bf16"},
    }),
    .dims = tileBf16Dims,
};

fn dispatchTileBf16Metal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    v: op_contract.Validated(OpsMetalRoute, TileBf16Dims),
) Error!void {
    if (v.dims.total == 0) return;
    const params: QsTileParams = .{ .outer = v.dims.outer, .inner = v.dims.inner, .reps = v.dims.reps, ._pad = 0 };
    const pso = try getGroupOpsCopyPso(dev, cache, tile_bf16_contract.kernels.get(v.route)[0], .native);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsTileParams, &params, 2);
    try enc.launchThreads(ticket, .{ v.dims.total, 1, 1 }, .{ @min(v.dims.total, 256), 1, 1 });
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
    const r = try opsMetalRoute(dev);
    const facts: op_contract.Facts(TileBf16Arg) = .init(.{
        .src = src.facts(),
        .dst = dst.facts(),
    });
    const scalars: TileBf16Scalars = .{ .outer = outer, .inner = inner, .reps = reps };
    const v = try op_contract.validate(&tile_bf16_contract, r, &facts, scalars);
    switch (v.route) {
        .metal => try dispatchTileBf16Metal(dev, cache, enc, src, dst, v),
    }
}

pub const CopyStridedArg = enum(u8) {
    src = 0,
    dst = 1,
};

pub const CopyStridedRoute = enum(u8) {
    vec16_2d = 0,
    vec16_nd = 1,
    bf16x4_2d = 2,
    bf16x4_nd = 3,
    transpose_tiled_u16 = 4,
    gen_2d_u16 = 5,
    gen_3d_u16 = 6,
    generic_nd = 7,
};

pub const CopyStridedDims = struct {
    total: u32,
    c_ndim: u32,
    c_shape: [8]i32,
    c_strides: [8]i64,
    rows: u32,
    cols_vec: u32,
    row_stride: i64,
    byte_strides: [8]i64,
    shape_v16: [8]i32,
    trans_b: u32,
    trans_r: u32,
    trans_c: u32,
    trans_sb: i64,
    trans_sc: i64,
};

const CopyStridedPlan = struct {
    route: CopyStridedRoute,
    dims: CopyStridedDims,
};

fn planCopyStrided(sf: op_contract.ArgFacts) op_contract.Error!CopyStridedPlan {
    if (sf.ndim == 0 or sf.ndim > op_contract.MAX_DIMS) return error.InvalidShape;
    const total_u64 = try op_contract.checkedElemCount(sf);
    const total: u32 = @intCast(total_u64);

    var c_shape: [8]i32 = @splat(1);
    var c_strides: [8]i64 = @splat(0);
    var c_ndim: usize = 0;

    if (total == 0) {
        return .{
            .route = .generic_nd,
            .dims = .{
                .total = 0,
                .c_ndim = 1,
                .c_shape = c_shape,
                .c_strides = c_strides,
                .rows = 0,
                .cols_vec = 0,
                .row_stride = 0,
                .byte_strides = @splat(0),
                .shape_v16 = c_shape,
                .trans_b = 0,
                .trans_r = 0,
                .trans_c = 0,
                .trans_sb = 0,
                .trans_sc = 0,
            },
        };
    }

    for (0..sf.ndim) |di| {
        const dim = sf.shape[di];
        if (dim <= 1) continue;
        const st = sf.strides[di];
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

    const base_dims: CopyStridedDims = .{
        .total = total,
        .c_ndim = @intCast(c_ndim),
        .c_shape = c_shape,
        .c_strides = c_strides,
        .rows = 0,
        .cols_vec = 0,
        .row_stride = 0,
        .byte_strides = @splat(0),
        .shape_v16 = c_shape,
        .trans_b = 0,
        .trans_r = 0,
        .trans_c = 0,
        .trans_sb = 0,
        .trans_sc = 0,
    };

    const last = c_ndim - 1;
    const cols_i = c_shape[last];
    const elem_bytes = sf.dtype.byteSize();

    // 1. Dtype-agnostic 128-bit (uint4) vectorized fast path when innermost dim is contiguous
    //    and row_bytes is a non-zero multiple of 16.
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
                    if (collapsible_2d) {
                        if (std.math.mul(i64, row_stride_elems, eb_i64)) |row_stride_bytes| {
                            var dims = base_dims;
                            dims.rows = rows;
                            dims.cols_vec = cols_v16;
                            dims.row_stride = row_stride_bytes;
                            return .{ .route = .vec16_2d, .dims = dims };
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
                            var dims = base_dims;
                            dims.rows = rows;
                            dims.cols_vec = cols_v16;
                            dims.byte_strides = byte_strides;
                            dims.shape_v16 = shape_v16;
                            return .{ .route = .vec16_nd, .dims = dims };
                        }
                    }
                }
            }
        }
    }

    // 2. Vectorized bf16x4 / u16x4 fast path when innermost dim is contiguous & multiple of 4.
    const is_u16 = switch (sf.dtype) {
        .bfloat16, .float16, .uint16, .int16 => true,
        else => false,
    };
    if (is_u16 and c_strides[last] == 1 and cols_i >= 4 and (cols_i & 3) == 0) {
        const cols: u32 = @intCast(cols_i);
        const cols_v4: u32 = cols >> 2;
        const rows: u32 = total / cols;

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

        var dims = base_dims;
        dims.rows = rows;
        dims.cols_vec = cols_v4;
        dims.row_stride = row_stride;
        return .{ .route = if (collapsible_2d) .bf16x4_2d else .bf16x4_nd, .dims = dims };
    }

    // 3. Fast non-unit-inner-stride paths for u16/bf16/f16:
    //    tiled transpose (2D / batched-2D) and division-free 2D/3D strided copies.
    if (is_u16) {
        if (c_ndim == 2 and c_strides[0] == 1 and c_shape[0] >= 8 and c_shape[1] >= 8) {
            var dims = base_dims;
            dims.trans_b = 1;
            dims.trans_r = @intCast(c_shape[0]);
            dims.trans_c = @intCast(c_shape[1]);
            dims.trans_sb = 0;
            dims.trans_sc = c_strides[1];
            return .{ .route = .transpose_tiled_u16, .dims = dims };
        }
        if (c_ndim == 3 and c_strides[1] == 1 and c_shape[1] >= 8 and c_shape[2] >= 8) {
            var dims = base_dims;
            dims.trans_b = @intCast(c_shape[0]);
            dims.trans_r = @intCast(c_shape[1]);
            dims.trans_c = @intCast(c_shape[2]);
            dims.trans_sb = c_strides[0];
            dims.trans_sc = c_strides[2];
            return .{ .route = .transpose_tiled_u16, .dims = dims };
        }
        if (c_ndim == 2) {
            return .{ .route = .gen_2d_u16, .dims = base_dims };
        }
        if (c_ndim == 3) {
            return .{ .route = .gen_3d_u16, .dims = base_dims };
        }
    }

    return .{ .route = .generic_nd, .dims = base_dims };
}

fn copyStridedDims(
    facts: *const op_contract.Facts(CopyStridedArg),
    _: void,
) op_contract.Error!op_contract.Need(CopyStridedArg, CopyStridedDims) {
    const sf = facts.get(.src) orelse return error.InvalidShape;
    const plan = try planCopyStrided(sf);
    return .{
        .dims = plan.dims,
        .elems = .init(.{ .src = plan.dims.total, .dst = plan.dims.total }),
    };
}

const COPY_STRIDED_SRC_LAYOUT = op_contract.LayoutCap(CopyStridedRoute).init(.{
    .vec16_2d = .strided,
    .vec16_nd = .strided,
    .bf16x4_2d = .strided,
    .bf16x4_nd = .strided,
    .transpose_tiled_u16 = .strided,
    .gen_2d_u16 = .strided,
    .gen_3d_u16 = .strided,
    .generic_nd = .strided,
});

const COPY_STRIDED_DST_LAYOUT = op_contract.LayoutCap(CopyStridedRoute).init(.{
    .vec16_2d = .row_contiguous,
    .vec16_nd = .row_contiguous,
    .bf16x4_2d = .row_contiguous,
    .bf16x4_nd = .row_contiguous,
    .transpose_tiled_u16 = .row_contiguous,
    .gen_2d_u16 = .row_contiguous,
    .gen_3d_u16 = .row_contiguous,
    .generic_nd = .row_contiguous,
});

pub const copy_strided_contract: op_contract.OpContract(
    CopyStridedArg,
    CopyStridedRoute,
    void,
    CopyStridedDims,
) = .{
    .args = .init(.{
        .src = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.range(1, op_contract.MAX_DIMS),
            .dtypes = DTYPE_124_BYTES,
            .dtype_as = null,
            .layout = COPY_STRIDED_SRC_LAYOUT,
            .extent = .exact,
            .in_place_with = null,
        },
        .dst = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = DTYPE_124_BYTES,
            .dtype_as = @intFromEnum(CopyStridedArg.src),
            .layout = COPY_STRIDED_DST_LAYOUT,
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .vec16_2d = &.{"qs_copy_strided_2d_vec16"},
        .vec16_nd = &.{"qs_copy_strided_nd_vec16"},
        .bf16x4_2d = &.{"qs_copy_strided_2d_bf16x4"},
        .bf16x4_nd = &.{"qs_copy_strided_nd_bf16x4"},
        .transpose_tiled_u16 = &.{"qs_transpose_tiled_u16"},
        .gen_2d_u16 = &.{"qs_copy_strided_2d_u16"},
        .gen_3d_u16 = &.{"qs_copy_strided_3d_u16"},
        .generic_nd = &.{ "qs_copy_strided_u8", "qs_copy_strided_u16", "qs_copy_strided_u32" },
    }),
    .dims = copyStridedDims,
};

fn copyStridedRoute(dev: Device, src: Tensor) Error!CopyStridedRoute {
    return switch (dev.vt.kind) {
        .metal => blk: {
            if (!DTYPE_124_BYTES.contains(src.dtype)) return Error.InvalidDType;
            const plan = planCopyStrided(src.facts()) catch break :blk .generic_nd;
            break :blk plan.route;
        },
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchCopyStridedMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    v: op_contract.Validated(CopyStridedRoute, CopyStridedDims),
    caller: MathCaller,
) Error!void {
    if (v.dims.total == 0) return;
    const ticket = v.ticket();
    switch (v.route) {
        .vec16_2d => {
            const p2d: QsCopyStrided2dParams = .{
                .rows = v.dims.rows,
                .cols_v4 = v.dims.cols_vec,
                .src_row_stride = v.dims.row_stride,
            };
            const pso2d = try getGroupOpsLayoutPso(dev, cache, "qs_copy_strided_2d_vec16", caller);
            try enc.bindPipeline(ticket, pso2d);
            try enc.setTensorReadOnly(src, 0);
            try enc.setTensor(dst, 1);
            try enc.setValue(QsCopyStrided2dParams, &p2d, 2);
            const tg_x = @min(v.dims.cols_vec, 256);
            const tg_y = @min(v.dims.rows, 256 / tg_x);
            try enc.launchThreads(ticket, .{ v.dims.cols_vec, v.dims.rows, 1 }, .{ tg_x, tg_y, 1 });
        },
        .vec16_nd => {
            const pnd: QsStridedCopyParams = .{
                .total = v.dims.rows,
                .ndim = v.dims.c_ndim,
                .shape = v.dims.shape_v16,
                .strides = v.dims.byte_strides,
            };
            const psond = try getGroupOpsLayoutPso(dev, cache, "qs_copy_strided_nd_vec16", caller);
            try enc.bindPipeline(ticket, psond);
            try enc.setTensorReadOnly(src, 0);
            try enc.setTensor(dst, 1);
            try enc.setValue(QsStridedCopyParams, &pnd, 2);
            const tg_x = @min(v.dims.cols_vec, 256);
            const tg_y = @min(v.dims.rows, 256 / tg_x);
            try enc.launchThreads(ticket, .{ v.dims.cols_vec, v.dims.rows, 1 }, .{ tg_x, tg_y, 1 });
        },
        .bf16x4_2d => {
            const p2d: QsCopyStrided2dParams = .{
                .rows = v.dims.rows,
                .cols_v4 = v.dims.cols_vec,
                .src_row_stride = v.dims.row_stride,
            };
            const pso2d = try getGroupOpsLayoutPso(dev, cache, "qs_copy_strided_2d_bf16x4", caller);
            try enc.bindPipeline(ticket, pso2d);
            try enc.setTensorReadOnly(src, 0);
            try enc.setTensor(dst, 1);
            try enc.setValue(QsCopyStrided2dParams, &p2d, 2);
            const tg_x = @min(v.dims.cols_vec, 256);
            const tg_y = @min(v.dims.rows, 256 / tg_x);
            try enc.launchThreads(ticket, .{ v.dims.cols_vec, v.dims.rows, 1 }, .{ tg_x, tg_y, 1 });
        },
        .bf16x4_nd => {
            const pnd: QsStridedCopyParams = .{
                .total = v.dims.rows,
                .ndim = v.dims.c_ndim,
                .shape = v.dims.c_shape,
                .strides = v.dims.c_strides,
            };
            const psond = try getGroupOpsLayoutPso(dev, cache, "qs_copy_strided_nd_bf16x4", caller);
            try enc.bindPipeline(ticket, psond);
            try enc.setTensorReadOnly(src, 0);
            try enc.setTensor(dst, 1);
            try enc.setValue(QsStridedCopyParams, &pnd, 2);
            const tg_x = @min(v.dims.cols_vec, 256);
            const tg_y = @min(v.dims.rows, 256 / tg_x);
            try enc.launchThreads(ticket, .{ v.dims.cols_vec, v.dims.rows, 1 }, .{ tg_x, tg_y, 1 });
        },
        .transpose_tiled_u16 => {
            const pt: QsTransposeTiledU16Params = .{
                .B = v.dims.trans_b,
                .R = v.dims.trans_r,
                .C = v.dims.trans_c,
                .stride_b = v.dims.trans_sb,
                .stride_c = v.dims.trans_sc,
            };
            const pso_t = try getGroupOpsLayoutPso(dev, cache, "qs_transpose_tiled_u16", caller);
            try enc.bindPipeline(ticket, pso_t);
            try enc.setTensorReadOnly(src, 0);
            try enc.setTensor(dst, 1);
            try enc.setValue(QsTransposeTiledU16Params, &pt, 2);
            try enc.launchThreadgroups(
                ticket,
                .{ (v.dims.trans_r + 31) >> 5, (v.dims.trans_c + 31) >> 5, v.dims.trans_b },
                .{ 32, 8, 1 },
            );
        },
        .gen_2d_u16 => {
            const rows: u32 = @intCast(v.dims.c_shape[0]);
            const cols: u32 = @intCast(v.dims.c_shape[1]);
            const p2: QsCopyStrided2dGenParams = .{
                .rows = rows,
                .cols = cols,
                .stride0 = v.dims.c_strides[0],
                .stride1 = v.dims.c_strides[1],
            };
            const pso2 = try getGroupOpsLayoutPso(dev, cache, "qs_copy_strided_2d_u16", caller);
            const tg_x: u32 = @min(cols, 256);
            const tg_y: u32 = @min(rows, @max(@as(u32, 1), 256 / tg_x));
            try enc.bindPipeline(ticket, pso2);
            try enc.setTensorReadOnly(src, 0);
            try enc.setTensor(dst, 1);
            try enc.setValue(QsCopyStrided2dGenParams, &p2, 2);
            try enc.launchThreads(ticket, .{ cols, rows, 1 }, .{ tg_x, tg_y, 1 });
        },
        .gen_3d_u16 => {
            const d0: u32 = @intCast(v.dims.c_shape[0]);
            const d1: u32 = @intCast(v.dims.c_shape[1]);
            const d2: u32 = @intCast(v.dims.c_shape[2]);
            const p3: QsCopyStrided3dGenParams = .{
                .d0 = d0,
                .d1 = d1,
                .d2 = d2,
                .stride0 = v.dims.c_strides[0],
                .stride1 = v.dims.c_strides[1],
                .stride2 = v.dims.c_strides[2],
            };
            const pso3 = try getGroupOpsLayoutPso(dev, cache, "qs_copy_strided_3d_u16", caller);
            const tg_x: u32 = @min(d2, 256);
            const tg_y: u32 = @min(d1, @max(@as(u32, 1), 256 / tg_x));
            try enc.bindPipeline(ticket, pso3);
            try enc.setTensorReadOnly(src, 0);
            try enc.setTensor(dst, 1);
            try enc.setValue(QsCopyStrided3dGenParams, &p3, 2);
            try enc.launchThreads(ticket, .{ d2, d1, d0 }, .{ tg_x, tg_y, 1 });
        },
        .generic_nd => {
            const fn_name: [:0]const u8 = switch (src.dtype) {
                .bfloat16, .float16, .uint16, .int16 => "qs_copy_strided_u16",
                .float32, .int32, .uint32 => "qs_copy_strided_u32",
                .int8, .uint8, .bool_ => "qs_copy_strided_u8",
                else => unreachable,
            };
            const params: QsStridedCopyParams = .{
                .total = v.dims.total,
                .ndim = v.dims.c_ndim,
                .shape = v.dims.c_shape,
                .strides = v.dims.c_strides,
            };
            const pso = try getGroupOpsCopyPso(dev, cache, fn_name, caller);
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(src, 0);
            try enc.setTensor(dst, 1);
            try enc.setValue(QsStridedCopyParams, &params, 2);
            try enc.launchThreads(ticket, .{ v.dims.total, 1, 1 }, .{ @min(v.dims.total, 256), 1, 1 });
        },
    }
}

pub fn copyStrided(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
) Error!void {
    return copyStridedWithCaller(dev, cache, enc, src, dst, .native);
}

fn copyStridedWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    caller: MathCaller,
) Error!void {
    const r = try copyStridedRoute(dev, src);
    const facts: op_contract.Facts(CopyStridedArg) = .init(.{
        .src = src.facts(),
        .dst = dst.facts(),
    });
    const v = try op_contract.validate(&copy_strided_contract, r, &facts, {});
    switch (v.route) {
        .vec16_2d, .vec16_nd, .bf16x4_2d, .bf16x4_nd, .transpose_tiled_u16, .gen_2d_u16, .gen_3d_u16, .generic_nd => try dispatchCopyStridedMetal(dev, cache, enc, src, dst, v, caller),
    }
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
    caller: MathCaller,
) Error!void {
    const d = dims.sdpa;
    if (d.B == 0 or d.HQ == 0 or d.SQ == 0 or d.SK == 0) return;

    if (caller == .mlx_abi and canUseStockSdpaVectorUnmasked(d, dims, is_causal, causal_offset)) {
        const fn_name_z = stockSdpaVector1PassNameBf16(d.D).?;
        var fc: device.FnConstants = .{};
        fc.putBool(20, false) catch unreachable; // has_mask
        fc.putBool(21, false) catch unreachable; // query_transposed
        // Stock MLX `scaled_dot_product_attention.cpp:2017`: `bool csl = do_causal_ && q.shape(2) > 1;`
        // Single-token decode clears `do_causal` so the unrolled TK=4 loop drops per-key causal branches.
        fc.putBool(22, is_causal and d.SQ > 1) catch unreachable; // do_causal
        fc.putBool(23, false) catch unreachable; // bool_mask
        fc.putBool(24, false) catch unreachable; // float_mask
        fc.putBool(25, false) catch unreachable; // has_sinks
        fc.putInt32(27, -1) catch unreachable; // window_size

        const pso = try getStockSdpaVectorBf16Pso(dev, cache, fn_name_z, caller, &fc);
        const tg_total = try mlxRequiredThreadgroupThreads(pso, SDPA_MLX_THREADS);
        _ = tg_total;
        const gqa_i32: i32 = @intCast(d.HQ / d.HKV);
        const sk_i32: i32 = @intCast(d.SK);
        const k_sh_u64: u64 = dims.k_sh;
        const k_ss_u64: u64 = dims.k_ss;
        const v_sh_u64: u64 = dims.v_sh;
        const v_ss_u64: u64 = dims.v_ss;
        const bh: u32 = std.math.mul(u32, d.B, d.HQ) catch return Error.InvalidShape;

        try enc.bindPipeline(ticket, pso);
        try enc.setTensorReadOnly(q, 0);
        try enc.setTensorReadOnly(k, 1);
        try enc.setTensorReadOnly(v, 2);
        try enc.setTensor(out, 3);
        try enc.setValue(i32, &gqa_i32, 4);
        try enc.setValue(i32, &sk_i32, 5);
        try enc.setValue(u64, &k_sh_u64, 6);
        try enc.setValue(u64, &k_ss_u64, 7);
        try enc.setValue(u64, &v_sh_u64, 8);
        try enc.setValue(u64, &v_ss_u64, 9);
        try enc.setValue(f32, &scale, 10);
        try enc.launchThreadgroups(ticket, .{ bh, d.SQ, 1 }, .{ 32, 32, 1 });
        return;
    }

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
    const pso = try getGroupOpsSdpaPso(dev, cache, "qs_dense_sdpa_mlx_bf16", caller);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensor(out, 3);
    try enc.setValue(QsSdpaParams, &params, 4);
    const tg_x = try mlxRequiredThreadgroupThreads(pso, SDPA_MLX_THREADS);
    try enc.launchThreadgroups(ticket, .{ d.SQ, d.HQ, d.B }, .{ tg_x, 1, 1 });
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
    caller: MathCaller,
) Error!void {
    return dispatchDenseSdpaKernel(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, val.dims, val.ticket(), caller);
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
    return denseSdpaBf16WithCaller(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, .native);
}

fn denseSdpaBf16WithCaller(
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
    caller: MathCaller,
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
        .metal => try dispatchDenseSdpaMetal(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, val, caller),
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
        .metal = &(.{
            "qs_dense_sdpa_mlx_2pass_1_bf16",
            "qs_dense_sdpa_mlx_2pass_2_bf16",
        } ++ STOCK_SDPA_VECTOR_2PASS_BF16_KERNELS),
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
    caller: MathCaller,
) Error!void {
    const d = val.dims.base.sdpa;
    if (d.B == 0 or d.HQ == 0 or d.SQ == 0 or d.SK == 0) return;

    const ticket = val.ticket();
    const gqa: u32 = d.HQ / d.HKV;
    const blocks: u32 = val.dims.blocks;
    const gqa_sq: u64 = @as(u64, gqa) * @as(u64, d.SQ);

    if (caller == .mlx_abi and
        canUseStockSdpaVectorUnmasked(d, val.dims.base, is_causal, causal_offset) and
        (blocks % 32) == 0 and
        blocks <= std.math.maxInt(i32) and
        gqa_sq <= 32)
    {
        const sk_i32: i32 = @intCast(d.SK);
        const blocks_i32: i32 = @intCast(blocks);
        const k_sh_u64: u64 = val.dims.base.k_sh;
        const k_ss_u64: u64 = val.dims.base.k_ss;
        const v_sh_u64: u64 = val.dims.base.v_sh;
        const v_ss_u64: u64 = val.dims.base.v_ss;
        const bh: u32 = std.math.mul(u32, d.B, d.HQ) catch return Error.InvalidShape;
        const p2_name = stockSdpaVector2Pass2NameBf16(d.D).?;

        // Stock MLX `sdpa_vector_2pass_1_gqa`: single-token unmasked/no-sinks/no-window decode
        // with SK >= 8192 and (G == 8 && D in {64, 128}) || (G in {12, 16} && D == 128).
        const use_gqa_p1 = (d.SQ == 1 and d.SK >= 8192 and stockSdpaVector2Pass1GqaNameBf16(gqa, d.D) != null);
        if (use_gqa_p1) {
            const gqa_name = stockSdpaVector2Pass1GqaNameBf16(gqa, d.D).?;
            const pso1 = try getStockSdpaVectorBf16Pso(dev, cache, gqa_name, caller, &.none);
            const pso2 = try getStockSdpaVectorBf16Pso(dev, cache, p2_name, caller, &.none);
            _ = try mlxRequiredThreadgroupThreads(pso2, SDPA_MLX_THREADS);

            try enc.bindPipeline(ticket, pso1);
            try enc.setTensorReadOnly(q, 0);
            try enc.setTensorReadOnly(k, 1);
            try enc.setTensorReadOnly(v, 2);
            try enc.setTensor(partial_o, 3);
            try enc.setTensor(partial_l, 4); // sums
            try enc.setTensor(partial_m, 5); // maxs
            try enc.setValue(i32, &sk_i32, 7);
            try enc.setValue(u64, &k_sh_u64, 8);
            try enc.setValue(u64, &k_ss_u64, 9);
            try enc.setValue(u64, &v_sh_u64, 10);
            try enc.setValue(u64, &v_ss_u64, 11);
            try enc.setValue(f32, &scale, 12);
            try enc.launchThreadgroups(ticket, .{ d.HKV, d.B, blocks }, .{ 32, gqa, 1 });
            if (enc.recorder == null) enc.memoryBarrierBuffers();

            try enc.bindPipeline(ticket, pso2);
            try enc.setTensorReadOnly(partial_o, 0);
            try enc.setTensorReadOnly(partial_l, 1); // sums
            try enc.setTensorReadOnly(partial_m, 2); // maxs
            try enc.setTensor(out, 3);
            try enc.setValue(i32, &blocks_i32, 4);
            try enc.launchThreadgroups(ticket, .{ bh, d.SQ, 1 }, .{ 32, 32, 1 });
            return;
        }

        var fc: device.FnConstants = .{};
        fc.putBool(20, false) catch unreachable; // has_mask
        fc.putBool(21, false) catch unreachable; // query_transposed
        // Stock MLX `scaled_dot_product_attention.cpp:2017`: `bool csl = do_causal_ && q.shape(2) > 1;`
        // Single-token decode clears `do_causal` so the unrolled TK=4 loop drops per-key causal branches.
        fc.putBool(22, is_causal and d.SQ > 1) catch unreachable; // do_causal
        fc.putBool(23, false) catch unreachable; // bool_mask
        fc.putBool(24, false) catch unreachable; // float_mask
        fc.putBool(25, false) catch unreachable; // has_sinks
        fc.putInt32(26, blocks_i32) catch unreachable; // blocks
        fc.putInt32(27, -1) catch unreachable; // window_size

        const req_threads: u32 = @intCast(32 * gqa_sq);
        const p1_name = stockSdpaVector2Pass1NameBf16(d.D).?;
        var pso1 = try getStockSdpaVectorBf16Pso(dev, cache, p1_name, caller, &fc);
        if (d.D == 256 and req_threads > pso1.max_tg_threads) {
            pso1 = try getStockSdpaVectorBf16Pso(dev, cache, "sdpa_vector_2pass_1_bfloat16_t_256_256_tk1", caller, &fc);
        }
        if (req_threads <= pso1.max_tg_threads) {
            const pso2 = try getStockSdpaVectorBf16Pso(dev, cache, p2_name, caller, &.none);
            _ = try mlxRequiredThreadgroupThreads(pso2, SDPA_MLX_THREADS);

            try enc.bindPipeline(ticket, pso1);
            try enc.setTensorReadOnly(q, 0);
            try enc.setTensorReadOnly(k, 1);
            try enc.setTensorReadOnly(v, 2);
            try enc.setTensor(partial_o, 3);
            try enc.setTensor(partial_l, 4); // sums
            try enc.setTensor(partial_m, 5); // maxs
            try enc.setValue(i32, &sk_i32, 7);
            try enc.setValue(u64, &k_sh_u64, 8);
            try enc.setValue(u64, &k_ss_u64, 9);
            try enc.setValue(u64, &v_sh_u64, 10);
            try enc.setValue(u64, &v_ss_u64, 11);
            try enc.setValue(f32, &scale, 12);
            try enc.launchThreadgroups(ticket, .{ d.HKV, d.B, blocks }, .{ 32, gqa, d.SQ });
            if (enc.recorder == null) enc.memoryBarrierBuffers();

            try enc.bindPipeline(ticket, pso2);
            try enc.setTensorReadOnly(partial_o, 0);
            try enc.setTensorReadOnly(partial_l, 1); // sums
            try enc.setTensorReadOnly(partial_m, 2); // maxs
            try enc.setTensor(out, 3);
            try enc.setValue(i32, &blocks_i32, 4);
            try enc.launchThreadgroups(ticket, .{ bh, d.SQ, 1 }, .{ 32, 32, 1 });
            return;
        }
    }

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

    const pso1 = try getGroupOpsSdpaPso(dev, cache, "qs_dense_sdpa_mlx_2pass_1_bf16", caller);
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

    const pso2 = try getGroupOpsSdpaPso(dev, cache, "qs_dense_sdpa_mlx_2pass_2_bf16", caller);
    try enc.bindPipeline(ticket, pso2);
    try enc.setTensorReadOnly(partial_o, 0);
    try enc.setTensorReadOnly(partial_m, 1);
    try enc.setTensorReadOnly(partial_l, 2);
    try enc.setTensor(out, 3);
    try enc.setValue(QsSdpaParams, &params, 4);
    const tg_x2 = try mlxRequiredThreadgroupThreads(pso2, SDPA_MLX_THREADS);
    try enc.launchThreadgroups(ticket, .{ d.SQ, d.HQ, d.B }, .{ tg_x2, 1, 1 });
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
    return denseSdpaMlx2PassBf16WithCaller(dev, cache, enc, q, k, v, partial_o, partial_m, partial_l, out, scale, is_causal, causal_offset, blocks, .native);
}

fn denseSdpaMlx2PassBf16WithCaller(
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
    caller: MathCaller,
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
        .metal => try dispatchDenseSdpa2PassMetal(dev, cache, enc, q, k, v, partial_o, partial_m, partial_l, out, scale, is_causal, causal_offset, val, caller),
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
    caller: MathCaller,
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

    const pso = try getGroupOpsSdpaPso(dev, cache, "qs_flash_sdpa_prefill_portable_bf16", caller);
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
    order: MathOrder,
) Error!void {
    const d = val.dims.sdpa;
    if (d.B == 0 or d.HQ == 0 or d.SQ == 0 or d.SK == 0) return;
    return mlx_nax_sdpa.fullSdpaMlxNaxWithOffset(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, order);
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
    return dispatchFlashSdpaPortableKernel(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, val.dims, val.ticket(), .native);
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
    order: MathOrder,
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
        .metal_nax => try dispatchFlashSdpaPrefillNax(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, val, order),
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

fn sdpaRoute(dev: Device, q: Tensor, order: MathOrder) Error!SdpaRoute {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    if (q.ndim == 4 and q.shape[2] >= 16 and order != .mlx) {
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
        .metal_decode = &(.{"qs_dense_sdpa_mlx_bf16"} ++ STOCK_SDPA_VECTOR_1PASS_BF16_KERNELS),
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
    caller: MathCaller,
) Error!void {
    return dispatchDenseSdpaKernel(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, val.dims, val.ticket(), caller);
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
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const d = val.dims.sdpa;
    if (d.B == 0 or d.HQ == 0 or d.SQ == 0 or d.SK == 0) return;
    return mlx_nax_sdpa.fullSdpaMlxNaxWithOffsetCaller(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, order, caller);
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
    caller: MathCaller,
) Error!void {
    return dispatchFlashSdpaPortableKernel(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, val.dims, val.ticket(), caller);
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
    order: MathOrder,
) Error!void {
    return sdpaWithCaller(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, order, .native);
}

fn sdpaWithCaller(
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
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const r = try sdpaRoute(dev, q, order);
    const facts: op_contract.Facts(SdpaArg) = .init(.{
        .q = q.facts(),
        .k = k.facts(),
        .v = v.facts(),
        .out = out.facts(),
    });
    const val = try op_contract.validate(&sdpa_contract, r, &facts, .{ .route = r, .causal_offset = causal_offset });
    switch (val.route) {
        .metal_decode => try dispatchSdpaDecode(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, val, caller),
        .metal_prefill_nax => try dispatchSdpaPrefillNax(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, val, order, caller),
        .metal_prefill_portable => try dispatchSdpaPrefillPortable(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, val, caller),
    }
}

/// The single choice `mlx_fast_scaled_dot_product_attention` (bf16, non-windowed, no sinks)
/// and code standing in for it make (#562, #1302, #1358).
pub const SdpaMlxBf16Kernel = union(enum) {
    unfused,
    split_nax: mlx_nax_sdpa.SplitNaxBlocks,
    two_pass: u32,
    vector,
    full_nax,
    full_nax_stock,
    generic,
};

/// Pure Stock MLX v0.33.0 SDPA shape/dtype input for the 1-to-1 decision functions
/// (`mlx/backend/metal/scaled_dot_product_attention.cpp`).
pub const StockSdpaShape = struct {
    B: u32,
    H: u32,
    kvH: u32,
    qL: u32,
    kL: u32,
    D: u32,
    V_D: u32,
    dtype: types.DType,
};

/// Pure Stock MLX v0.33.0 kernel choice (independent of which kernels Quicksilver has vendored).
pub const StockSdpaChoice = enum(u8) {
    unfused = 0,
    split_nax = 1,
    split_metal = 2,
    vector_2pass = 3,
    vector = 4,
    full_nax = 5,
    full_steel = 6,
    full_blocked_d512 = 7,
    full_nax_pad96 = 8,

    pub fn unavailableMessage(self: StockSdpaChoice) []const u8 {
        return switch (self) {
            .unfused => "MLX chose unfused, not available",
            .split_nax => "MLX chose split_nax, not available",
            .split_metal => "MLX chose split_metal, not available",
            .vector_2pass => "MLX chose vector_2pass, not available",
            .vector => "MLX chose vector, not available",
            .full_nax => "MLX chose full_nax, not available",
            .full_steel => "MLX chose full_steel, not available",
            .full_blocked_d512 => "MLX chose full_blocked_d512, not available",
            .full_nax_pad96 => "MLX chose full_nax_pad96, not available",
        };
    }
};

/// 1-to-1 port of Stock MLX v0.33.0 `use_blocked_d512`
/// (`mlx/backend/metal/scaled_dot_product_attention.cpp:21-36`).
pub fn use_blocked_d512(
    info: device.DeviceInfo,
    shape: StockSdpaShape,
    has_arr_mask: bool,
    do_causal: bool,
    has_sinks: bool,
    window_size: i32,
    output_logsumexp: bool,
) bool {
    return info.backend == .metal and !info.supportsNax() and
        window_size <= 0 and (shape.dtype == .float16 or shape.dtype == .bfloat16) and
        shape.D == 512 and shape.V_D == 512 and shape.qL >= 1024 and
        shape.qL <= shape.kL and do_causal and !has_arr_mask and !has_sinks and
        !output_logsumexp;
}

/// 1-to-1 port of Stock MLX v0.33.0 `use_nax_split`
/// (`mlx/backend/metal/scaled_dot_product_attention.cpp:38-41`).
pub fn use_nax_split(info: device.DeviceInfo, D: u32, dtype: types.DType, enable_tf32: bool) bool {
    return info.supportsNax() and (D % 32 == 0) and (enable_tf32 or dtype != .float32);
}

/// 1-to-1 port of Stock MLX v0.33.0 `use_split`
/// (`mlx/backend/metal/scaled_dot_product_attention.cpp:45-68`, verified against
/// pinned `mlx-metal==0.33.0` binary `0xe3cb34..0xe3cd10` including the
/// `max_vector_rows = (arch_gen < 15) ? 8 : 32` branch).
/// Has zero knowledge of which split kernels Quicksilver has vendored.
pub fn use_split(
    info: device.DeviceInfo,
    shape: StockSdpaShape,
    has_arr_mask: bool,
    has_sinks: bool,
    window_size: i32,
    output_logsumexp: bool,
    enable_tf32: bool,
) bool {
    if (info.backend != .metal) return false;
    if (shape.kvH == 0 or (shape.H % shape.kvH) != 0) return false;
    const D = shape.D;
    const supported_head_dim = shape.V_D == D and
        (D == 64 or D == 72 or D == 80 or D == 96 or D == 128 or D == 192 or D == 256);
    const max_vector_rows: u64 = if (info.gpuArchGen() < 15) 8 else 32;
    const rows: u64 = @as(u64, shape.qL) * @as(u64, shape.H / shape.kvH);
    return supported_head_dim and shape.qL <= 8 and rows > max_vector_rows and rows <= 128 and
        (use_nax_split(info, D, shape.dtype, enable_tf32) or shape.kvH > 1) and
        shape.kL >= 128 and !has_arr_mask and !has_sinks and window_size <= 0 and !output_logsumexp;
}

/// 1-to-1 port of Stock MLX v0.33.0 `has_fused_kernel`
/// (`mlx/backend/metal/scaled_dot_product_attention.cpp:1173-1305`).
/// Has zero knowledge of which kernels Quicksilver has vendored.
pub fn has_fused_kernel(
    info: device.DeviceInfo,
    shape: StockSdpaShape,
    has_mask: bool,
    has_arr_mask: bool,
    do_causal: bool,
    has_sinks: bool,
    window_size: i32,
    output_logsumexp: bool,
    enable_tf32: bool,
) bool {
    if (info.backend != .metal) return false;
    if (shape.kvH == 0 or (shape.H % shape.kvH) != 0) return false;

    if (window_size > 0 and shape.qL > 8 and shape.qL > shape.kL) return false;
    if (output_logsumexp and window_size > 0) return false;
    if (output_logsumexp and has_arr_mask) return false;

    const value_head_dim = shape.V_D;
    const query_head_dim = shape.D;
    const query_sequence_length = shape.qL;
    const key_sequence_length = shape.kL;
    const gqa_factor: u64 = @as(u64, shape.H / shape.kvH);

    if (query_sequence_length > 8) {
        const supports_d512 = info.supportsNax() and (enable_tf32 or shape.dtype != .float32);
        const asymmetric = query_head_dim == 96 and value_head_dim == 64;
        const supported_head_dim = asymmetric or
            (query_head_dim == value_head_dim and
                (query_head_dim == 64 or query_head_dim == 72 or
                    query_head_dim == 80 or query_head_dim == 96 or
                    query_head_dim == 128 or query_head_dim == 192 or
                    query_head_dim == 256 or (query_head_dim == 512 and supports_d512)));
        if (!supported_head_dim) return false;
        if (has_mask and !has_arr_mask and !(query_sequence_length <= key_sequence_length and do_causal)) {
            return false;
        }
    } else {
        const supported_head_dim =
            (query_head_dim == value_head_dim and
                (query_head_dim == 64 or query_head_dim == 96 or
                    query_head_dim == 128 or query_head_dim == 192 or
                    query_head_dim == 256 or query_head_dim == 512)) or
            (query_head_dim == 192 and value_head_dim == 128) or
            (query_head_dim == 96 and value_head_dim == 64);
        if (!supported_head_dim) return false;
        if (query_sequence_length > key_sequence_length) return false;
        const has_split_kernel = use_split(
            info,
            shape,
            has_arr_mask,
            has_sinks,
            window_size,
            output_logsumexp,
            enable_tf32,
        );
        if (!has_split_kernel and @as(u64, query_sequence_length) * gqa_factor > 32) {
            return false;
        }
        if (query_head_dim == 512) {
            const min_key_sequence_length: u32 = 1024;
            if (query_sequence_length != 1) return false;
            if (gqa_factor != 8) return false;
            if (has_arr_mask) return false;
            if (key_sequence_length < min_key_sequence_length) return false;
        }
    }
    return true;
}

/// 1-to-1 port of Stock MLX v0.33.0 `ScaledDotProductAttention::use_fallback`
/// (`mlx/backend/metal/scaled_dot_product_attention.cpp:1674-1776`).
/// Has zero knowledge of which kernels Quicksilver has vendored.
pub fn use_fallback(
    info: device.DeviceInfo,
    shape: StockSdpaShape,
    has_mask: bool,
    has_arr_mask: bool,
    do_causal: bool,
    has_sinks: bool,
    window_size: i32,
    is_training: bool,
    output_logsumexp: bool,
    force_fused: bool,
    enable_tf32: bool,
) bool {
    _ = is_training;
    const has_fused = has_fused_kernel(
        info,
        shape,
        has_mask,
        has_arr_mask,
        do_causal,
        has_sinks,
        window_size,
        output_logsumexp,
        enable_tf32,
    );
    if (force_fused) {
        return false;
    }
    if (use_blocked_d512(info, shape, has_arr_mask, do_causal, has_sinks, window_size, output_logsumexp)) {
        return false;
    }
    if (!has_fused) {
        return true;
    }
    if (output_logsumexp) {
        return false;
    }

    const nax = info.supportsNax();
    const query_sequence_length = shape.qL;
    const query_head_dim = shape.D;
    const value_head_dim = shape.V_D;
    const bh: u64 = @as(u64, shape.B) * @as(u64, shape.H);

    // Use headdim-split kernel when NAX is enabled and there are enough query blocks.
    if (nax and (enable_tf32 or shape.dtype != .float32) and
        (query_head_dim == 256 or query_head_dim == 512) and
        (do_causal or has_arr_mask))
    {
        if (query_head_dim == 256 and query_sequence_length >= 1024) {
            return false;
        }
        if (query_head_dim == 256 and
            (shape.dtype == .float16 or shape.dtype == .bfloat16) and
            query_sequence_length >= 512 and bh >= 8)
        {
            return false;
        }
        const query_blocks: u64 = bh * @as(u64, ceilDiv(query_sequence_length, 32));
        if (query_head_dim == 512 and query_sequence_length >= 1024 and query_blocks >= 1024) {
            return false;
        }
    }

    if (!nax and (shape.dtype == .float16 or shape.dtype == .bfloat16) and do_causal and
        query_head_dim == 256 and query_sequence_length >= 2048 and
        query_sequence_length == shape.kL)
    {
        return false;
    }

    // Full attention:
    if (query_sequence_length > 8) {
        return query_head_dim == 192 or query_head_dim == 256 or query_head_dim == 512;
    }
    // Split attention:
    const rows: u64 = @as(u64, query_sequence_length) * @as(u64, shape.H / shape.kvH);
    if (rows > 32 and rows <= 128) {
        return false;
    }
    // Vector attention:
    return query_head_dim == value_head_dim and query_head_dim == 192;
}

/// Pure Stock MLX v0.33.0 kernel choice (`scaled_dot_product_attention.cpp:1674-1975`).
/// Never inspects Quicksilver's vendored kernel set.
pub fn stockSdpaChoice(
    info: device.DeviceInfo,
    shape: StockSdpaShape,
    has_mask: bool,
    has_arr_mask: bool,
    do_causal: bool,
    has_sinks: bool,
    window_size: i32,
    output_logsumexp: bool,
    force_fused: bool,
    enable_tf32: bool,
) StockSdpaChoice {
    const bh: u64 = @as(u64, shape.B) * @as(u64, shape.H);
    const sq_sk: u64 = @as(u64, shape.qL) * @as(u64, shape.kL);
    const scores_elems_fits = blk: {
        const total = std.math.mul(u64, bh, sq_sk) catch break :blk false;
        break :blk total <= std.math.maxInt(u32);
    };
    if (!force_fused and scores_elems_fits and use_fallback(
        info,
        shape,
        has_mask,
        has_arr_mask,
        do_causal,
        has_sinks,
        window_size,
        false,
        output_logsumexp,
        false,
        enable_tf32,
    )) {
        return .unfused;
    }
    if (use_split(info, shape, has_arr_mask, has_sinks, window_size, output_logsumexp, enable_tf32)) {
        return if (use_nax_split(info, shape.D, shape.dtype, enable_tf32)) .split_nax else .split_metal;
    }
    if (shape.qL <= 8) {
        const devc = mlx_nax_sdpa.stockArchChar(info);
        if (mlx_nax_sdpa.stockShouldUseSdpa2Pass(devc, shape.H, shape.kvH, shape.qL, shape.kL, window_size, do_causal)) {
            return .vector_2pass;
        }
        return .vector;
    }
    if (use_blocked_d512(info, shape, has_arr_mask, do_causal, has_sinks, window_size, output_logsumexp)) {
        return .full_blocked_d512;
    }
    if (info.supportsNax() and
        (shape.D == 64 or shape.D == 96 or shape.D == 128 or shape.D == 256 or shape.D == 512) and
        (enable_tf32 or shape.dtype != .float32))
    {
        return .full_nax;
    }
    // Stock MLX `sdpa_full_self_attention_metal` D=72/80 NAX pad-to-96 branch
    // (`scaled_dot_product_attention.cpp:474-477`, default `MLX_SDPA_PAD_HEAD_DIM`).
    const pad_default = shape.qL >= 512 and shape.kL >= 512 and !do_causal and !has_arr_mask and !has_sinks;
    if ((shape.D == 72 or shape.D == 80) and !output_logsumexp and info.supportsNax() and
        (shape.dtype == .float16 or shape.dtype == .bfloat16) and pad_default)
    {
        return .full_nax_pad96;
    }
    return .full_steel;
}

/// Outcome of mapping Stock MLX v0.33.0's pure `StockSdpaChoice` to Quicksilver's
/// currently vendored/available BF16 SDPA kernels. When MLX chose a kernel that is not
/// yet vendored, `.unavailable` preserves `mlx_choice` verbatim (never rewriting it to
/// `.unfused`) and supplies the caller's fallback route (`fallback`).
pub const SdpaMlxBf16MapResult = union(enum) {
    available: SdpaMlxBf16Kernel,
    unavailable: Unavailable,

    pub const Unavailable = struct {
        mlx_choice: StockSdpaChoice,
        fallback: ?SdpaMlxBf16Kernel,

        pub fn message(self: Unavailable) []const u8 {
            return self.mlx_choice.unavailableMessage();
        }
    };
};

var g_sdpa_stock_unavailable_counts: [@typeInfo(StockSdpaChoice).@"enum".field_names.len]std.atomic.Value(u64) =
    @splat(std.atomic.Value(u64).init(0));

/// Number of times `sdpaMlxBf16Map` observed MLX choosing `choice` when that kernel was not available.
pub fn sdpaStockUnavailableCount(choice: StockSdpaChoice) u64 {
    return g_sdpa_stock_unavailable_counts[@intFromEnum(choice)].load(.monotonic);
}

/// Resets unavailable choice counters (intended for unit/contract tests).
pub fn resetSdpaStockUnavailableCounts() void {
    for (&g_sdpa_stock_unavailable_counts) |*c| c.store(0, .monotonic);
}

fn recordUnavailableSdpaChoice(choice: StockSdpaChoice, fallback: ?SdpaMlxBf16Kernel) SdpaMlxBf16MapResult {
    _ = g_sdpa_stock_unavailable_counts[@intFromEnum(choice)].fetchAdd(1, .monotonic);
    return .{ .unavailable = .{ .mlx_choice = choice, .fallback = fallback } };
}

/// Maps Stock MLX v0.33.0's pure decision (`stockSdpaChoice`) to Quicksilver's available
/// BF16 SDPA kernels without altering MLX's recorded choice (#562, #1302, #1358, #1345).
pub fn sdpaMlxBf16MapWithOpts(
    info: device.DeviceInfo,
    B: u32,
    HQ: u32,
    HKV: u32,
    SQ: u32,
    SK: u32,
    D: u32,
    is_causal: bool,
    has_mask_arr: bool,
    has_sinks: bool,
    window_size: i32,
    force_fused: bool,
) ?SdpaMlxBf16MapResult {
    if (B == 0 or HQ == 0 or HKV == 0 or SQ == 0 or SK == 0 or D == 0 or (HQ % HKV) != 0) return null;

    const shape: StockSdpaShape = .{
        .B = B,
        .H = HQ,
        .kvH = HKV,
        .qL = SQ,
        .kL = SK,
        .D = D,
        .V_D = D,
        .dtype = .bfloat16,
    };
    const has_mask = is_causal or has_mask_arr;
    const has_extra = has_mask_arr or has_sinks or window_size > 0;
    const choice = stockSdpaChoice(info, shape, has_mask, has_mask_arr, is_causal, has_sinks, window_size, false, force_fused, false);
    if (info.backend != .metal and choice != .unfused) return null;
    const gqa_factor: u32 = HQ / HKV;
    const devc = mlx_nax_sdpa.stockArchChar(info);
    const vector_fallback: SdpaMlxBf16Kernel = if (mlx_nax_sdpa.stockShouldUseSdpa2Pass(devc, HQ, HKV, SQ, SK, window_size, is_causal))
        .{ .two_pass = mlx_nax_sdpa.stockSdpa2PassBlocks(devc, gqa_factor, SQ, SK, window_size, is_causal) }
    else
        .vector;
    const split_fallback: SdpaMlxBf16Kernel = if (force_fused or @as(u64, SQ) * @as(u64, gqa_factor) <= 32)
        vector_fallback
    else
        .unfused;
    const vec_extra_ok = (D <= 256 and !has_extra) or (supportsStockSdpaVectorBf16(D) and stockSdpaVectorShapeOk(HQ, HKV, SQ, SK));
    const wide_fallback: ?SdpaMlxBf16Kernel = if (D > 256) .unfused else if (has_extra) null else .generic;

    return switch (choice) {
        .unfused => .{ .available = .unfused },
        .split_nax => if (mlx_nax_sdpa.supportsSplitNax(D))
            .{ .available = .{ .split_nax = mlx_nax_sdpa.splitNaxBlocksForInfo(info, B, HQ, HKV, SQ, SK) } }
        else
            recordUnavailableSdpaChoice(.split_nax, if (D > 256) .unfused else split_fallback),
        .split_metal => recordUnavailableSdpaChoice(.split_metal, if (D > 256) .unfused else split_fallback),
        .vector_2pass => if (vec_extra_ok)
            .{ .available = .{ .two_pass = mlx_nax_sdpa.stockSdpa2PassBlocks(devc, gqa_factor, SQ, SK, window_size, is_causal) } }
        else
            recordUnavailableSdpaChoice(.vector_2pass, if (D > 256) .unfused else null),
        .vector => if (vec_extra_ok)
            .{ .available = .vector }
        else
            recordUnavailableSdpaChoice(.vector, if (D > 256) .unfused else null),
        .full_nax => blk_fn: {
            if (is_causal and !has_mask_arr and SQ > SK) {
                break :blk_fn recordUnavailableSdpaChoice(.full_nax, wide_fallback);
            }
            if (mlx_nax_sdpa.supportsFullNaxMlx(D)) {
                break :blk_fn .{ .available = .full_nax_stock };
            }
            break :blk_fn recordUnavailableSdpaChoice(.full_nax, wide_fallback);
        },
        .full_nax_pad96 => recordUnavailableSdpaChoice(.full_nax_pad96, wide_fallback),
        .full_steel => recordUnavailableSdpaChoice(.full_steel, wide_fallback),
        .full_blocked_d512 => recordUnavailableSdpaChoice(.full_blocked_d512, .unfused),
    };
}

/// Maps Stock MLX v0.33.0's pure decision (`stockSdpaChoice`) for non-windowed, no-sinks BF16 SDPA.
pub fn sdpaMlxBf16Map(
    info: device.DeviceInfo,
    B: u32,
    HQ: u32,
    HKV: u32,
    SQ: u32,
    SK: u32,
    D: u32,
    is_causal: bool,
    has_mask_arr: bool,
    force_fused: bool,
) ?SdpaMlxBf16MapResult {
    return sdpaMlxBf16MapWithOpts(info, B, HQ, HKV, SQ, SK, D, is_causal, has_mask_arr, false, -1, force_fused);
}

/// Single owner of bf16 `mlx_fast_scaled_dot_product_attention` kernel choice (including sinks and sliding window).
pub fn sdpaMlxBf16KernelWithOpts(
    info: device.DeviceInfo,
    B: u32,
    HQ: u32,
    HKV: u32,
    SQ: u32,
    SK: u32,
    D: u32,
    is_causal: bool,
    has_mask_arr: bool,
    has_sinks: bool,
    window_size: i32,
    force_fused: bool,
) ?SdpaMlxBf16Kernel {
    const mapped = sdpaMlxBf16MapWithOpts(info, B, HQ, HKV, SQ, SK, D, is_causal, has_mask_arr, has_sinks, window_size, force_fused) orelse return null;
    return switch (mapped) {
        .available => |k| k,
        .unavailable => |u| u.fallback,
    };
}

/// Single owner of bf16 `mlx_fast_scaled_dot_product_attention` kernel choice (non-windowed, no sinks).
/// Delegates to `sdpaMlxBf16Map` (which runs MLX v0.33.0's 1-to-1 `use_split` / `has_fused_kernel` /
/// `use_fallback` decision first and maps to available kernels as a separate step).
pub fn sdpaMlxBf16Kernel(
    info: device.DeviceInfo,
    B: u32,
    HQ: u32,
    HKV: u32,
    SQ: u32,
    SK: u32,
    D: u32,
    is_causal: bool,
    has_mask_arr: bool,
    force_fused: bool,
) ?SdpaMlxBf16Kernel {
    return sdpaMlxBf16KernelWithOpts(info, B, HQ, HKV, SQ, SK, D, is_causal, has_mask_arr, false, -1, force_fused);
}

/// A scratch tensor `sdpaMlxBf16` needs, row-contiguous.
pub const SdpaMlxBf16ScratchSpec = struct {
    dims: [5]i32 = @splat(0),
    ndim: u8 = 0,
    dtype: types.DType = .float32,

    pub fn shape(self: *const SdpaMlxBf16ScratchSpec) []const i32 {
        return self.dims[0..self.ndim];
    }
};

/// Single owner of the scratch tensors `sdpaMlxBf16` needs for `kernel`, in `sdpaMlxBf16`'s
/// argument order; `null` for `.vector`, `.full_nax`, `.generic`, and `.unfused`.
pub fn sdpaMlxBf16Scratch(kernel: SdpaMlxBf16Kernel, B: u32, HQ: u32, SQ: u32, D: u32) Error!?[3]SdpaMlxBf16ScratchSpec {
    const b = std.math.cast(i32, B) orelse return Error.InvalidShape;
    const hq = std.math.cast(i32, HQ) orelse return Error.InvalidShape;
    const sq = std.math.cast(i32, SQ) orelse return Error.InvalidShape;
    const d = std.math.cast(i32, D) orelse return Error.InvalidShape;
    return switch (kernel) {
        .split_nax => |sb| blk: {
            const n = std.math.cast(i32, sb.blocks) orelse return Error.InvalidShape;
            const stats: SdpaMlxBf16ScratchSpec = .{ .dims = .{ b, hq, sq, n, 0 }, .ndim = 4 };
            break :blk .{ .{ .dims = .{ b, hq, sq, n, d }, .ndim = 5 }, stats, stats };
        },
        .two_pass => |blocks| blk: {
            const bh = std.math.mul(i32, b, hq) catch return Error.InvalidShape;
            const n = std.math.cast(i32, blocks) orelse return Error.InvalidShape;
            const stats: SdpaMlxBf16ScratchSpec = .{ .dims = .{ bh, sq, n, 0, 0 }, .ndim = 3 };
            break :blk .{ .{ .dims = .{ bh, sq, n, d, 0 }, .ndim = 4, .dtype = .bfloat16 }, stats, stats };
        },
        .vector, .full_nax, .full_nax_stock, .generic, .unfused => null,
    };
}

pub const SdpaMlxBf16Route = enum(u8) {
    metal_split_nax = 0,
    metal_two_pass = 1,
    metal_vector = 2,
    metal_full_nax = 3,
    metal_full_nax_stock = 4,
    metal_generic = 5,
};

fn sdpaMlxBf16Route(dev: Device, kernel: SdpaMlxBf16Kernel) Error!SdpaMlxBf16Route {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    return switch (kernel) {
        .unfused => Error.UnsupportedOperation,
        .split_nax => .metal_split_nax,
        .two_pass => .metal_two_pass,
        .vector => .metal_vector,
        .full_nax => .metal_full_nax,
        .full_nax_stock => .metal_full_nax_stock,
        .generic => .metal_generic,
    };
}

fn sdpaMlxBf16Dims(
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

pub const sdpa_mlx_bf16_contract: op_contract.OpContract(
    SdpaArg,
    SdpaMlxBf16Route,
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
            .layout = .init(.{
                .metal_split_nax = .row_contiguous,
                .metal_two_pass = .row_contiguous,
                .metal_vector = .row_contiguous,
                .metal_full_nax = .row_contiguous,
                .metal_full_nax_stock = .row_contiguous,
                .metal_generic = .row_contiguous,
            }),
            .extent = .exact,
            .in_place_with = null,
        },
        .k = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(SdpaArg.q),
            .layout = .init(.{
                .metal_split_nax = .inner_unit,
                .metal_two_pass = .inner_unit,
                .metal_vector = .inner_unit,
                .metal_full_nax = .inner_unit,
                .metal_full_nax_stock = .inner_unit,
                .metal_generic = .inner_unit,
            }),
            .extent = .exact,
            .in_place_with = null,
        },
        .v = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(SdpaArg.q),
            .layout = .init(.{
                .metal_split_nax = .inner_unit,
                .metal_two_pass = .inner_unit,
                .metal_vector = .inner_unit,
                .metal_full_nax = .inner_unit,
                .metal_full_nax_stock = .inner_unit,
                .metal_generic = .inner_unit,
            }),
            .extent = .exact,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(SdpaArg.q),
            .layout = .init(.{
                .metal_split_nax = .row_contiguous,
                .metal_two_pass = .row_contiguous,
                .metal_vector = .row_contiguous,
                .metal_full_nax = .row_contiguous,
                .metal_full_nax_stock = .row_contiguous,
                .metal_generic = .row_contiguous,
            }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal_split_nax = &.{
            "qs_mlx_attn_split_nax_bf16_d256",
            "qs_mlx_attn_split_nax_bf16_d128",
            "qs_mlx_attn_split_nax_bf16_d64",
            "qs_mlx_sdpa_split_reduce_bf16_d256",
            "qs_mlx_sdpa_split_reduce_bf16_d128",
            "qs_mlx_sdpa_split_reduce_bf16_d64",
        },
        .metal_two_pass = &(.{
            "qs_dense_sdpa_mlx_2pass_1_bf16",
            "qs_dense_sdpa_mlx_2pass_2_bf16",
        } ++ STOCK_SDPA_VECTOR_2PASS_BF16_KERNELS),
        .metal_vector = &(.{"qs_dense_sdpa_mlx_bf16"} ++ STOCK_SDPA_VECTOR_1PASS_BF16_KERNELS),
        .metal_full_nax = &.{
            "qs_mlx_attn_nax_dsplit_bf16_d256",
            "qs_mlx_attn_nax_bf16_d128",
            "qs_mlx_attn_nax_bf16_d64",
        },
        .metal_full_nax_stock = &.{
            "steel_attention_nax_bfloat16_bq64_bk32_bd64_wm4_wn1_maskbool",
            "steel_attention_nax_bfloat16_bq64_bk32_bd64_wm4_wn1_maskbfloat16",
            "steel_attention_nax_bfloat16_bq64_bk32_bd96_wm4_wn1_maskbool",
            "steel_attention_nax_bfloat16_bq64_bk32_bd96_wm4_wn1_maskbfloat16",
            "steel_attention_nax_bfloat16_bq64_bk32_bd128_wm4_wn1_maskbool",
            "steel_attention_nax_bfloat16_bq64_bk32_bd128_wm4_wn1_maskbfloat16",
            "steel_attention_dsplit_bfloat16_bq64_bk32_bd256_wm4_wn2_maskbool",
            "steel_attention_dsplit_bfloat16_bq64_bk32_bd256_wm4_wn2_maskbfloat16",
        },
        .metal_generic = &.{"qs_dense_sdpa_mlx_bf16"},
    }),
    .dims = sdpaMlxBf16Dims,
};

/// Runs a fused bf16 SDPA kernel in MLX's order using the kernel `sdpaMlxBf16Kernel` chose and
/// the scratch `sdpaMlxBf16Scratch` sized for it (ignored for `.vector`, `.full_nax`, `.generic`).
/// Refuses `.unfused` with `Error.UnsupportedOperation`; the single unfused implementation lives
/// in `mlx.zig`. Both `mlx_fast_scaled_dot_product_attention` and stand-in hooks call here (#562, #1302).
pub fn sdpaMlxBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    kernel: SdpaMlxBf16Kernel,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    scratch: [3]?Tensor,
    out: Tensor,
    scale: f32,
    is_causal: bool,
    order: MathOrder,
) Error!void {
    return sdpaMlxBf16WithCaller(dev, cache, enc, kernel, q, k, v, scratch, out, null, .{ 0, 0, 0 }, null, scale, is_causal, -1, 0, 0, order, .native);
}

pub fn sdpaMlxBf16Masked(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    kernel: SdpaMlxBf16Kernel,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    scratch: [3]?Tensor,
    out: Tensor,
    mask: Tensor,
    mask_strides: [3]i64,
    scale: f32,
    is_causal: bool,
    order: MathOrder,
) Error!void {
    return sdpaMlxBf16WithCaller(dev, cache, enc, kernel, q, k, v, scratch, out, mask, mask_strides, null, scale, is_causal, -1, 0, 0, order, .native);
}

fn sdpaMlxBf16WithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    kernel: SdpaMlxBf16Kernel,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    scratch: [3]?Tensor,
    out: Tensor,
    mask_opt: ?Tensor,
    mask_strides: [3]i64,
    sinks_opt: ?Tensor,
    scale: f32,
    is_causal: bool,
    window_size: i32,
    k_avail_bytes: u64,
    v_avail_bytes: u64,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const r = try sdpaMlxBf16Route(dev, kernel);
    const facts: op_contract.Facts(SdpaArg) = .init(.{
        .q = q.facts(),
        .k = k.facts(),
        .v = v.facts(),
        .out = out.facts(),
    });
    const val = try op_contract.validate(&sdpa_mlx_bf16_contract, r, &facts, {});
    const sd = val.dims.sdpa;
    const causal_offset: u32 = if (is_causal and sd.SK >= sd.SQ) sd.SK - sd.SQ else 0;
    if ((mask_opt != null or sinks_opt != null or window_size > 0) and val.route != .metal_full_nax_stock) {
        return Error.UnsupportedOperation;
    }
    switch (val.route) {
        .metal_split_nax => try mlx_nax_sdpa.splitSdpaMlxNaxWithCaller(dev, cache, enc, q, k, v, scratch[0] orelse return Error.InvalidShape, scratch[1] orelse return Error.InvalidShape, scratch[2] orelse return Error.InvalidShape, out, scale, is_causal, order, caller),
        .metal_two_pass => try denseSdpaMlx2PassBf16WithCaller(dev, cache, enc, q, k, v, scratch[0] orelse return Error.InvalidShape, scratch[1] orelse return Error.InvalidShape, scratch[2] orelse return Error.InvalidShape, out, scale, is_causal, causal_offset, kernel.two_pass, caller),
        .metal_vector, .metal_generic => try sdpaWithCaller(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, order, caller),
        .metal_full_nax => {
            if (caller == .mlx_abi) {
                try mlx_nax_sdpa.mlx_abi.fullSdpaMlxNax(dev, cache, enc, q, k, v, out, scale, is_causal, order);
            } else {
                try mlx_nax_sdpa.fullSdpaMlxNax(dev, cache, enc, q, k, v, out, scale, is_causal, order);
            }
        },
        .metal_full_nax_stock => {
            if (caller == .mlx_abi) {
                try mlx_nax_sdpa.mlx_abi.fullSdpaMlxNaxStockWithOpts(dev, cache, enc, q, k, v, out, mask_opt, mask_strides, sinks_opt, scale, is_causal, window_size, k_avail_bytes, v_avail_bytes);
            } else {
                try mlx_nax_sdpa.fullSdpaMlxNaxStockWithOptsCaller(dev, cache, enc, q, k, v, out, mask_opt, mask_strides, sinks_opt, scale, is_causal, window_size, k_avail_bytes, v_avail_bytes, .native);
            }
        },
    }
}

pub const SdpaVectorMaskParams = struct {
    is_causal: bool = false,
    window_size: i32 = -1,
    m_sk: i32 = 0,
    m_sq: i32 = 0,
    m_sh: i32 = 0,
};

pub const SdpaVectorMaskedArg = enum(u8) {
    q = 0,
    k = 1,
    v = 2,
    mask = 3,
    sinks = 4,
    out = 5,
};

fn sdpaVectorMaskedDims(
    facts: *const op_contract.Facts(SdpaVectorMaskedArg),
    _: void,
) op_contract.Error!op_contract.Need(SdpaVectorMaskedArg, SdpaValidatedDims) {
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    const dims = try sdpaCoreDims(qf, kf, vf, of);
    if (!supportsStockSdpaVectorBf16(dims.sdpa.D)) return error.InvalidShape;
    if (!stockSdpaVectorKvStridesOk(dims.sdpa, dims)) return error.InvalidShape;
    const mask_elems: u64 = if (facts.get(.mask)) |mf| try op_contract.checkedElemCount(mf) else 0;
    const sinks_elems: u64 = if (facts.get(.sinks)) |sf| blk: {
        if (sf.ndim != 1 or sf.shape[0] != @as(i32, @intCast(dims.sdpa.HQ))) return error.InvalidShape;
        break :blk dims.sdpa.HQ;
    } else 0;
    return .{
        .dims = dims,
        .elems = .init(.{
            .q = dims.sdpa.q_elems,
            .k = dims.sdpa.k_elems,
            .v = dims.sdpa.k_elems,
            .mask = mask_elems,
            .sinks = sinks_elems,
            .out = dims.sdpa.q_elems,
        }),
    };
}

pub const sdpa_vector_masked_bf16_contract: op_contract.OpContract(
    SdpaVectorMaskedArg,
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
            .dtype_as = @intFromEnum(SdpaVectorMaskedArg.q),
            .layout = .init(.{ .metal = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
        .v = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(SdpaVectorMaskedArg.q),
            .layout = .init(.{ .metal = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
        .mask = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bool_, .bfloat16 }),
            .dtype_as = null,
            .layout = .init(.{ .metal = .strided }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .sinks = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.exact(1),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(SdpaVectorMaskedArg.q),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &STOCK_SDPA_VECTOR_1PASS_BF16_KERNELS,
    }),
    .dims = sdpaVectorMaskedDims,
};

fn sdpaVectorMaskedBf16WithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask_opt: ?Tensor,
    sinks_opt: ?Tensor,
    out: Tensor,
    scale: f32,
    mp: SdpaVectorMaskParams,
    caller: MathCaller,
) Error!void {
    const r = try sdpaMetalOnlyRoute(dev);
    const facts: op_contract.Facts(SdpaVectorMaskedArg) = .init(.{
        .q = q.facts(),
        .k = k.facts(),
        .v = v.facts(),
        .mask = if (mask_opt) |m| m.facts() else null,
        .sinks = if (sinks_opt) |sb| sb.facts() else null,
        .out = out.facts(),
    });
    const val = try op_contract.validate(&sdpa_vector_masked_bf16_contract, r, &facts, {});
    const d = val.dims.sdpa;
    if (d.B == 0 or d.HQ == 0 or d.SQ == 0 or d.SK == 0) return;

    const has_mask = (mask_opt != null);
    const bool_mask = if (mask_opt) |m| (m.dtype == .bool_) else false;
    const float_mask = has_mask and !bool_mask;
    const has_sinks = (sinks_opt != null);

    var fc: device.FnConstants = .{};
    fc.putBool(20, has_mask) catch unreachable;
    fc.putBool(21, false) catch unreachable; // query_transposed
    fc.putBool(22, mp.is_causal and d.SQ > 1) catch unreachable;
    fc.putBool(23, bool_mask) catch unreachable;
    fc.putBool(24, float_mask) catch unreachable;
    fc.putBool(25, has_sinks) catch unreachable;
    fc.putInt32(27, mp.window_size) catch unreachable;

    const fn_name_z = stockSdpaVector1PassNameBf16(d.D).?;
    const pso = try getStockSdpaVectorBf16Pso(dev, cache, fn_name_z, caller, &fc);
    _ = try mlxRequiredThreadgroupThreads(pso, SDPA_MLX_THREADS);

    const gqa_i32: i32 = @intCast(d.HQ / d.HKV);
    const sk_i32: i32 = std.math.cast(i32, d.SK) orelse return Error.InvalidShape;
    const hq_i32: i32 = std.math.cast(i32, d.HQ) orelse return Error.InvalidShape;
    const bh: u32 = std.math.mul(u32, d.B, d.HQ) catch return Error.InvalidShape;
    const ticket = val.ticket();

    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensor(out, 3);
    try enc.setValue(i32, &gqa_i32, 4);
    try enc.setValue(i32, &sk_i32, 5);
    try enc.setValue(u64, &val.dims.k_sh, 6);
    try enc.setValue(u64, &val.dims.k_ss, 7);
    try enc.setValue(u64, &val.dims.v_sh, 8);
    try enc.setValue(u64, &val.dims.v_ss, 9);
    try enc.setValue(f32, &scale, 10);
    if (mask_opt) |m| {
        if (bool_mask) {
            try enc.setTensorReadOnly(m, 11);
        } else {
            try enc.setTensorReadOnly(m, 12);
        }
        try enc.setValue(i32, &mp.m_sk, 13);
        try enc.setValue(i32, &mp.m_sq, 14);
        try enc.setValue(i32, &mp.m_sh, 15);
    }
    if (sinks_opt) |sb| {
        try enc.setTensorReadOnly(sb, 16);
        try enc.setValue(i32, &hq_i32, 17);
    }
    try enc.launchThreadgroups(ticket, .{ bh, d.SQ, 1 }, .{ 32, 32, 1 });
}

pub const SdpaVectorMasked2PassArg = enum(u8) {
    q = 0,
    k = 1,
    v = 2,
    mask = 3,
    sinks = 4,
    partial_o = 5,
    partial_m = 6,
    partial_l = 7,
    out = 8,
};

fn sdpaVectorMasked2PassDims(
    facts: *const op_contract.Facts(SdpaVectorMasked2PassArg),
    blocks: u32,
) op_contract.Error!op_contract.Need(SdpaVectorMasked2PassArg, DenseSdpa2PassDims) {
    if (blocks == 0 or (blocks % 32) != 0) return error.InvalidShape;
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    const base = try sdpaCoreDims(qf, kf, vf, of);
    const d = base.sdpa;
    if (!supportsStockSdpaVectorBf16(d.D)) return error.InvalidShape;
    if (!stockSdpaVectorKvStridesOk(d, base)) return error.InvalidShape;

    const gqa = d.HQ / d.HKV;
    if (@as(u64, gqa) * @as(u64, d.SQ) > 32) return error.InvalidShape;

    const b_hq = try op_contract.checkedMulU64(d.B, d.HQ);
    const bh_sq = try op_contract.checkedMulU64(b_hq, d.SQ);
    const ml_need = try op_contract.checkedMulU64(bh_sq, blocks);
    const po_need = try op_contract.checkedMulU64(ml_need, d.D);
    const mask_elems: u64 = if (facts.get(.mask)) |mf| try op_contract.checkedElemCount(mf) else 0;
    const sinks_elems: u64 = if (facts.get(.sinks)) |sf| blk: {
        if (sf.ndim != 1 or sf.shape[0] != @as(i32, @intCast(d.HQ))) return error.InvalidShape;
        break :blk d.HQ;
    } else 0;

    return .{
        .dims = .{
            .base = base,
            .blocks = blocks,
            .tg_y = gqa,
            .tg_z = d.SQ,
            .grid_x = d.HKV,
            .grid_y = d.B,
        },
        .elems = .init(.{
            .q = d.q_elems,
            .k = d.k_elems,
            .v = d.k_elems,
            .mask = mask_elems,
            .sinks = sinks_elems,
            .partial_o = po_need,
            .partial_m = ml_need,
            .partial_l = ml_need,
            .out = d.q_elems,
        }),
    };
}

pub const sdpa_vector_masked_2pass_bf16_contract: op_contract.OpContract(
    SdpaVectorMasked2PassArg,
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
            .dtype_as = @intFromEnum(SdpaVectorMasked2PassArg.q),
            .layout = .init(.{ .metal = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
        .v = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(SdpaVectorMasked2PassArg.q),
            .layout = .init(.{ .metal = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
        .mask = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bool_, .bfloat16 }),
            .dtype_as = null,
            .layout = .init(.{ .metal = .strided }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .sinks = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.exact(1),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .partial_o = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(SdpaVectorMasked2PassArg.q),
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
            .dtype_as = @intFromEnum(SdpaVectorMasked2PassArg.q),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &STOCK_SDPA_VECTOR_2PASS_BF16_KERNELS,
    }),
    .dims = sdpaVectorMasked2PassDims,
};

fn sdpaVectorMasked2PassBf16WithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask_opt: ?Tensor,
    sinks_opt: ?Tensor,
    partial_o: Tensor,
    partial_m: Tensor,
    partial_l: Tensor,
    out: Tensor,
    scale: f32,
    blocks: u32,
    mp: SdpaVectorMaskParams,
    caller: MathCaller,
) Error!void {
    const r = try sdpaMetalOnlyRoute(dev);
    const facts: op_contract.Facts(SdpaVectorMasked2PassArg) = .init(.{
        .q = q.facts(),
        .k = k.facts(),
        .v = v.facts(),
        .mask = if (mask_opt) |m| m.facts() else null,
        .sinks = if (sinks_opt) |sb| sb.facts() else null,
        .partial_o = partial_o.facts(),
        .partial_m = partial_m.facts(),
        .partial_l = partial_l.facts(),
        .out = out.facts(),
    });
    const val = try op_contract.validate(&sdpa_vector_masked_2pass_bf16_contract, r, &facts, blocks);
    const d = val.dims.base.sdpa;
    if (d.B == 0 or d.HQ == 0 or d.SQ == 0 or d.SK == 0) return;

    const has_mask = (mask_opt != null);
    const bool_mask = if (mask_opt) |m| (m.dtype == .bool_) else false;
    const float_mask = has_mask and !bool_mask;
    const has_sinks = (sinks_opt != null);
    const blocks_i32: i32 = std.math.cast(i32, blocks) orelse return Error.InvalidShape;
    const sk_i32: i32 = std.math.cast(i32, d.SK) orelse return Error.InvalidShape;
    const bh: u32 = std.math.mul(u32, d.B, d.HQ) catch return Error.InvalidShape;
    const gqa: u32 = d.HQ / d.HKV;

    var fc: device.FnConstants = .{};
    fc.putBool(20, has_mask) catch unreachable;
    fc.putBool(21, false) catch unreachable;
    fc.putBool(22, mp.is_causal and d.SQ > 1) catch unreachable;
    fc.putBool(23, bool_mask) catch unreachable;
    fc.putBool(24, float_mask) catch unreachable;
    fc.putBool(25, has_sinks) catch unreachable;
    fc.putInt32(26, blocks_i32) catch unreachable;
    fc.putInt32(27, mp.window_size) catch unreachable;

    const req_threads: u32 = 32 * gqa * d.SQ;
    const p1_name = stockSdpaVector2Pass1NameBf16(d.D).?;
    var pso1 = try getStockSdpaVectorBf16Pso(dev, cache, p1_name, caller, &fc);
    if (d.D == 256 and req_threads > pso1.max_tg_threads) {
        pso1 = try getStockSdpaVectorBf16Pso(dev, cache, "sdpa_vector_2pass_1_bfloat16_t_256_256_tk1", caller, &fc);
    }
    if (req_threads > pso1.max_tg_threads) return Error.UnsupportedOperation;

    const p2_name = stockSdpaVector2Pass2NameBf16(d.D).?;
    const pso2 = try getStockSdpaVectorBf16Pso(dev, cache, p2_name, caller, &.none);
    _ = try mlxRequiredThreadgroupThreads(pso2, SDPA_MLX_THREADS);

    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso1);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensor(partial_o, 3);
    try enc.setTensor(partial_l, 4); // sums
    try enc.setTensor(partial_m, 5); // maxs
    try enc.setValue(i32, &sk_i32, 7);
    try enc.setValue(u64, &val.dims.base.k_sh, 8);
    try enc.setValue(u64, &val.dims.base.k_ss, 9);
    try enc.setValue(u64, &val.dims.base.v_sh, 10);
    try enc.setValue(u64, &val.dims.base.v_ss, 11);
    try enc.setValue(f32, &scale, 12);
    if (mask_opt) |m| {
        if (bool_mask) {
            try enc.setTensorReadOnly(m, 13);
        } else {
            try enc.setTensorReadOnly(m, 14);
        }
        try enc.setValue(i32, &mp.m_sk, 15);
        try enc.setValue(i32, &mp.m_sq, 16);
        try enc.setValue(i32, &mp.m_sh, 17);
    }
    if (sinks_opt) |sb| {
        try enc.setTensorReadOnly(sb, 18);
    }
    try enc.launchThreadgroups(ticket, .{ d.HKV, d.B, blocks }, .{ 32, gqa, d.SQ });
    if (enc.recorder == null) enc.memoryBarrierBuffers();

    try enc.bindPipeline(ticket, pso2);
    try enc.setTensorReadOnly(partial_o, 0);
    try enc.setTensorReadOnly(partial_l, 1); // sums
    try enc.setTensorReadOnly(partial_m, 2); // maxs
    try enc.setTensor(out, 3);
    try enc.setValue(i32, &blocks_i32, 4);
    try enc.launchThreadgroups(ticket, .{ bh, d.SQ, 1 }, .{ 32, 32, 1 });
}

pub const RopeArg = enum(u8) {
    x = 0,
    out = 1,
};

pub const RopeDynamicArg = enum(u8) {
    x = 0,
    offsets = 1,
    out = 2,
};

pub const RopeRoute = enum(u8) {
    metal_fast_bf16 = 0,
    metal_mlx_bf16 = 1,
    metal_f32 = 2,
    metal_mlx_f32 = 3,
};

pub const RopeScalars = struct {
    dims: u32,
    base: f32,
};

pub const RopeDims = struct {
    B: u32,
    H: u32,
    S: u32,
    D: u32,
    x_sb: u64,
    x_sh: u64,
    x_ss: u64,
    total_bh: u32,
};

pub const RopeDynamicDims = struct {
    B: u32,
    H: u32,
    S: u32,
    D: u32,
    x_sb: u64,
    x_sh: u64,
    x_ss: u64,
    total_bh: u32,
    offset_stride_b: u32,
};

fn computeRopeDims(xf: op_contract.ArgFacts, dims: u32, base: f32) op_contract.Error!RopeDims {
    if (base <= 0.0 or !std.math.isFinite(base)) return error.InvalidShape;
    var B: u32 = 1;
    var H: u32 = 1;
    var S: u32 = 0;
    var D: u32 = 0;
    var x_sb: i64 = 0;
    var x_sh: i64 = 0;
    var x_ss: i64 = 0;
    switch (xf.ndim) {
        2 => {
            S = try op_contract.checkedDimU32(xf.shape[0]);
            D = try op_contract.checkedDimU32(xf.shape[1]);
            x_ss = xf.strides[0];
        },
        3 => {
            H = try op_contract.checkedDimU32(xf.shape[0]);
            S = try op_contract.checkedDimU32(xf.shape[1]);
            D = try op_contract.checkedDimU32(xf.shape[2]);
            x_sh = xf.strides[0];
            x_ss = xf.strides[1];
        },
        4 => {
            B = try op_contract.checkedDimU32(xf.shape[0]);
            H = try op_contract.checkedDimU32(xf.shape[1]);
            S = try op_contract.checkedDimU32(xf.shape[2]);
            D = try op_contract.checkedDimU32(xf.shape[3]);
            x_sb = xf.strides[0];
            x_sh = xf.strides[1];
            x_ss = xf.strides[2];
        },
        else => return error.InvalidShape,
    }
    if (x_sb < 0 or x_sh < 0 or x_ss < 0) return error.InvalidShape;
    if (dims > D or (dims & 1) != 0) return error.InvalidShape;
    const total_bh = try op_contract.checkedMulU64(B, H);
    if (total_bh > op_contract.index_limit) return error.InvalidShape;
    return .{
        .B = B,
        .H = H,
        .S = S,
        .D = D,
        .x_sb = @intCast(x_sb),
        .x_sh = @intCast(x_sh),
        .x_ss = @intCast(x_ss),
        .total_bh = @intCast(total_bh),
    };
}

fn ropeDims(
    facts: *const op_contract.Facts(RopeArg),
    s: RopeScalars,
) op_contract.Error!op_contract.Need(RopeArg, RopeDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const ly = try computeRopeDims(xf, s.dims, s.base);
    const total = try op_contract.checkedElemCount(xf);
    return .{
        .dims = ly,
        .elems = .init(.{ .x = total, .out = total }),
    };
}

fn ropeDynamicDims(
    facts: *const op_contract.Facts(RopeDynamicArg),
    s: RopeScalars,
) op_contract.Error!op_contract.Need(RopeDynamicArg, RopeDynamicDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const of = facts.get(.offsets) orelse return error.InvalidShape;
    const ly = try computeRopeDims(xf, s.dims, s.base);
    const total = try op_contract.checkedElemCount(xf);
    const off_cnt = try op_contract.checkedElemCount(of);
    if (off_cnt != 1 and off_cnt != ly.B) return error.InvalidShape;
    return .{
        .dims = .{
            .B = ly.B,
            .H = ly.H,
            .S = ly.S,
            .D = ly.D,
            .x_sb = ly.x_sb,
            .x_sh = ly.x_sh,
            .x_ss = ly.x_ss,
            .total_bh = ly.total_bh,
            .offset_stride_b = if (off_cnt == ly.B and ly.B > 1) 1 else 0,
        },
        .elems = .init(.{ .x = total, .offsets = off_cnt, .out = total }),
    };
}

const ROPE_INNER_UNIT = op_contract.LayoutCap(RopeRoute).init(.{
    .metal_fast_bf16 = .inner_unit,
    .metal_mlx_bf16 = .inner_unit,
    .metal_f32 = .inner_unit,
    .metal_mlx_f32 = .inner_unit,
});

const ROPE_ROW_CONTIG = op_contract.LayoutCap(RopeRoute).init(.{
    .metal_fast_bf16 = .row_contiguous,
    .metal_mlx_bf16 = .row_contiguous,
    .metal_f32 = .row_contiguous,
    .metal_mlx_f32 = .row_contiguous,
});

pub const rope_contract: op_contract.OpContract(
    RopeArg,
    RopeRoute,
    RopeScalars,
    RopeDims,
) = .{
    .args = .init(.{
        .x = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.range(2, 4),
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
            .dtype_as = null,
            .layout = ROPE_INNER_UNIT,
            .extent = .exact,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
            .dtype_as = @intFromEnum(RopeArg.x),
            .layout = ROPE_ROW_CONTIG,
            .extent = .exact,
            .in_place_with = @intFromEnum(RopeArg.x),
        },
    }),
    .kernels = .init(.{
        .metal_fast_bf16 = &.{"qs_rope_bf16"},
        .metal_mlx_bf16 = &.{"qs_rope_mlx_bf16"},
        .metal_f32 = &.{"qs_rope_f32"},
        .metal_mlx_f32 = &.{"qs_rope_mlx_f32"},
    }),
    .dims = ropeDims,
};

pub const rope_dynamic_contract: op_contract.OpContract(
    RopeDynamicArg,
    RopeRoute,
    RopeScalars,
    RopeDynamicDims,
) = .{
    .args = .init(.{
        .x = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.range(2, 4),
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
            .dtype_as = null,
            .layout = ROPE_INNER_UNIT,
            .extent = .exact,
            .in_place_with = null,
        },
        .offsets = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.int32),
            .dtype_as = null,
            .layout = ROPE_ROW_CONTIG,
            .extent = .exact,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
            .dtype_as = @intFromEnum(RopeDynamicArg.x),
            .layout = ROPE_ROW_CONTIG,
            .extent = .exact,
            .in_place_with = @intFromEnum(RopeDynamicArg.x),
        },
    }),
    .kernels = .init(.{
        .metal_fast_bf16 = &.{"qs_rope_dynamic_bf16"},
        .metal_mlx_bf16 = &.{"qs_rope_dynamic_mlx_bf16"},
        .metal_f32 = &.{"qs_rope_dynamic_f32"},
        .metal_mlx_f32 = &.{"qs_rope_dynamic_mlx_f32"},
    }),
    .dims = ropeDynamicDims,
};

fn ropeRoute(dev: Device, x: Tensor, order: MathOrder) Error!RopeRoute {
    return switch (dev.vt.kind) {
        .metal => switch (x.dtype) {
            .bfloat16 => if (order == .mlx) .metal_mlx_bf16 else .metal_fast_bf16,
            .float32 => if (order == .mlx) .metal_mlx_f32 else .metal_f32,
            else => Error.InvalidDType,
        },
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchRopeMetal(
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
    v: op_contract.Validated(RopeRoute, RopeDims),
    caller: MathCaller,
) Error!void {
    if (v.dims.B == 0 or v.dims.H == 0 or v.dims.S == 0 or v.dims.D == 0) return;
    const inv_freq_scale_f64: f64 = if (dims > 0)
        -2.0 * std.math.log2(@as(f64, base)) / @as(f64, @floatFromInt(dims))
    else
        0.0;
    const inv_freq_scale: f32 = @floatCast(inv_freq_scale_f64);
    const inv_freq_scale_lo: f32 = @floatCast(inv_freq_scale_f64 - @as(f64, inv_freq_scale));
    const log2_base: f32 = std.math.log2(base);
    const params: QsRopeParams = .{
        .B = v.dims.B,
        .H = v.dims.H,
        .S = v.dims.S,
        .D = v.dims.D,
        .dims = dims,
        .traditional = if (traditional) 1 else 0,
        .static_offset = offset,
        .offset_stride_b = 0,
        .scale = scale,
        .inv_freq_scale = inv_freq_scale,
        .log2_base = log2_base,
        .inv_freq_scale_lo = inv_freq_scale_lo,
        .x_sb = v.dims.x_sb,
        .x_sh = v.dims.x_sh,
        .x_ss = v.dims.x_ss,
    };
    const pso = try getGroupOpsNormReducePso(dev, cache, rope_contract.kernels.get(v.route)[0], caller);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensor(out, 1);
    try enc.setValue(QsRopeParams, &params, 2);

    switch (v.route) {
        .metal_fast_bf16, .metal_f32 => {
            const total_x = (dims >> 1) + ceilDiv(v.dims.D - dims, 2);
            const h_tile: u32 = if (v.dims.S <= 4) 1 else @min(v.dims.H, 8);
            const h_chunks = ceilDiv(v.dims.H, h_tile);
            const tg_x: u32 = @min(total_x, 64);
            const tg_y: u32 = @min(v.dims.S, 256 / tg_x);
            try enc.launchThreads(ticket, .{ total_x, v.dims.S, v.dims.B * h_chunks }, .{ tg_x, tg_y, 1 });
        },
        .metal_mlx_bf16, .metal_mlx_f32 => {
            const n_quads = ceilDiv(v.dims.D, 4);
            const tg_x: u32 = @min(n_quads, 64);
            const tg_y: u32 = @min(v.dims.S, 256 / tg_x);
            try enc.launchThreads(ticket, .{ n_quads, v.dims.S, v.dims.total_bh }, .{ tg_x, tg_y, 1 });
        },
    }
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
    order: MathOrder,
) Error!void {
    return ropeWithCaller(dev, cache, enc, x, out, dims, traditional, base, scale, offset, order, .native);
}

fn ropeWithCaller(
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
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const r = try ropeRoute(dev, x, order);
    const facts: op_contract.Facts(RopeArg) = .init(.{
        .x = x.facts(),
        .out = out.facts(),
    });
    const scalars: RopeScalars = .{ .dims = dims, .base = base };
    const v = try op_contract.validate(&rope_contract, r, &facts, scalars);
    switch (v.route) {
        .metal_fast_bf16, .metal_mlx_bf16, .metal_f32, .metal_mlx_f32 => try dispatchRopeMetal(dev, cache, enc, x, out, dims, traditional, base, scale, offset, v, caller),
    }
}

fn dispatchRopeDynamicMetal(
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
    v: op_contract.Validated(RopeRoute, RopeDynamicDims),
    caller: MathCaller,
) Error!void {
    if (v.dims.B == 0 or v.dims.H == 0 or v.dims.S == 0 or v.dims.D == 0) return;
    const inv_freq_scale_f64: f64 = if (dims > 0)
        -2.0 * std.math.log2(@as(f64, base)) / @as(f64, @floatFromInt(dims))
    else
        0.0;
    const inv_freq_scale: f32 = @floatCast(inv_freq_scale_f64);
    const inv_freq_scale_lo: f32 = @floatCast(inv_freq_scale_f64 - @as(f64, inv_freq_scale));
    const log2_base: f32 = std.math.log2(base);
    const params: QsRopeParams = .{
        .B = v.dims.B,
        .H = v.dims.H,
        .S = v.dims.S,
        .D = v.dims.D,
        .dims = dims,
        .traditional = if (traditional) 1 else 0,
        .static_offset = 0,
        .offset_stride_b = v.dims.offset_stride_b,
        .scale = scale,
        .inv_freq_scale = inv_freq_scale,
        .log2_base = log2_base,
        .inv_freq_scale_lo = inv_freq_scale_lo,
        .x_sb = v.dims.x_sb,
        .x_sh = v.dims.x_sh,
        .x_ss = v.dims.x_ss,
    };
    const pso = try getGroupOpsNormReducePso(dev, cache, rope_dynamic_contract.kernels.get(v.route)[0], caller);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(offsets, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsRopeParams, &params, 3);

    switch (v.route) {
        .metal_fast_bf16, .metal_f32 => {
            const total_x = (dims >> 1) + ceilDiv(v.dims.D - dims, 2);
            const h_tile: u32 = if (v.dims.S <= 4) 1 else @min(v.dims.H, 8);
            const h_chunks = ceilDiv(v.dims.H, h_tile);
            const tg_x: u32 = @min(total_x, 64);
            const tg_y: u32 = @min(v.dims.S, 256 / tg_x);
            try enc.launchThreads(ticket, .{ total_x, v.dims.S, v.dims.B * h_chunks }, .{ tg_x, tg_y, 1 });
        },
        .metal_mlx_bf16, .metal_mlx_f32 => {
            const n_quads = ceilDiv(v.dims.D, 4);
            const tg_x: u32 = @min(n_quads, 64);
            const tg_y: u32 = @min(v.dims.S, 256 / tg_x);
            try enc.launchThreads(ticket, .{ n_quads, v.dims.S, v.dims.total_bh }, .{ tg_x, tg_y, 1 });
        },
    }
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
    order: MathOrder,
) Error!void {
    return ropeDynamicWithCaller(dev, cache, enc, x, offsets, out, dims, traditional, base, scale, order, .native);
}

fn ropeDynamicWithCaller(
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
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const r = try ropeRoute(dev, x, order);
    const facts: op_contract.Facts(RopeDynamicArg) = .init(.{
        .x = x.facts(),
        .offsets = offsets.facts(),
        .out = out.facts(),
    });
    const scalars: RopeScalars = .{ .dims = dims, .base = base };
    const v = try op_contract.validate(&rope_dynamic_contract, r, &facts, scalars);
    switch (v.route) {
        .metal_fast_bf16, .metal_mlx_bf16, .metal_f32, .metal_mlx_f32 => try dispatchRopeDynamicMetal(dev, cache, enc, x, offsets, out, dims, traditional, base, scale, v, caller),
    }
}

pub const ReduceAxisArg = enum(u8) {
    src = 0,
    dst = 1,
    scratch = 2,
};

pub const ReduceAxisRoute = enum(u8) {
    mlx_small_bf16 = 0,
    mlx_row_bf16 = 1,
    small = 2,
    tree = 3,
    mlx_col_bf16 = 4,
    mlx_small_f32 = 5,
    mlx_col_f32 = 6,
    mlx_row_f32 = 7,
    bool_row = 8,
    bool_col = 9,
};

pub const ReduceAxisScalars = struct {
    axis: usize,
    op: ReduceOp,
    uses_stock_plan: bool = false,
};

pub const ReduceAxisDims = struct {
    outer: u32,
    reduce_len: u32,
    inner: u32,
    all_reduce: bool,
};

fn isReduceDTypePairSupported(src_dt: types.DType, dst_dt: types.DType, op: ReduceOp) bool {
    if (op == .all or op == .any) return src_dt == .bool_ and dst_dt == .bool_;
    if (src_dt == .bfloat16 and dst_dt == .bfloat16) return true;
    if (src_dt == .bfloat16 and dst_dt == .float32) return true;
    if (src_dt == .float32 and dst_dt == .float32) return true;
    if (src_dt == .int32 and dst_dt == .int32 and op != .logsumexp) return true;
    return false;
}

fn reduceElemBytes(dt: types.DType) u32 {
    return switch (dt) {
        .bool_ => 1,
        .bfloat16 => 2,
        else => 4,
    };
}

fn reduceAxisDims(
    facts: *const op_contract.Facts(ReduceAxisArg),
    s: ReduceAxisScalars,
) op_contract.Error!op_contract.Need(ReduceAxisArg, ReduceAxisDims) {
    const sf = facts.get(.src) orelse return error.InvalidShape;
    const df = facts.get(.dst) orelse return error.InvalidShape;
    if (!isReduceDTypePairSupported(sf.dtype, df.dtype, s.op)) return error.InvalidDType;
    if (sf.ndim == 0 or s.axis >= sf.ndim) return error.InvalidShape;
    var outer_u: u64 = 1;
    for (0..s.axis) |d| {
        outer_u = try op_contract.checkedMulU64(outer_u, try op_contract.checkedDimU32(sf.shape[d]));
    }
    const reduce_len = try op_contract.checkedPosDimU32(sf.shape[s.axis]);
    var inner_u: u64 = 1;
    for (s.axis + 1..sf.ndim) |d| {
        inner_u = try op_contract.checkedMulU64(inner_u, try op_contract.checkedDimU32(sf.shape[d]));
    }
    if (outer_u > op_contract.index_limit or inner_u > op_contract.index_limit) return error.InvalidShape;
    const expected_dst = try op_contract.checkedMulU64(outer_u, inner_u);
    if (expected_dst > op_contract.index_limit) return error.InvalidShape;
    const dims: ReduceAxisDims = .{
        .outer = @intCast(outer_u),
        .reduce_len = reduce_len,
        .inner = @intCast(inner_u),
        .all_reduce = sf.ndim == 1,
    };
    const need_scratch: u32 = if (s.uses_stock_plan)
        stockMlxReducePlan(dims, reduceElemBytes(sf.dtype)).scratchElems(dims)
    else
        0;
    if (need_scratch > 0 and facts.get(.scratch) == null) return error.InvalidShape;
    return .{
        .dims = dims,
        .elems = .init(.{
            .src = try op_contract.checkedElemCount(sf),
            .dst = expected_dst,
            .scratch = need_scratch,
        }),
    };
}

const REDUCE_LAYOUT_RC = op_contract.LayoutCap(ReduceAxisRoute).init(.{
    .mlx_small_bf16 = .row_contiguous,
    .mlx_row_bf16 = .row_contiguous,
    .small = .row_contiguous,
    .tree = .row_contiguous,
    .mlx_col_bf16 = .row_contiguous,
    .mlx_small_f32 = .row_contiguous,
    .mlx_col_f32 = .row_contiguous,
    .mlx_row_f32 = .row_contiguous,
    .bool_row = .row_contiguous,
    .bool_col = .row_contiguous,
});

pub const reduce_axis_contract: op_contract.OpContract(
    ReduceAxisArg,
    ReduceAxisRoute,
    ReduceAxisScalars,
    ReduceAxisDims,
) = .{
    .args = .init(.{
        .src = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.at_least_1,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32, .int32, .bool_ }),
            .dtype_as = null,
            .layout = REDUCE_LAYOUT_RC,
            .extent = .exact,
            .in_place_with = null,
        },
        .dst = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32, .int32, .bool_ }),
            .dtype_as = null,
            .layout = REDUCE_LAYOUT_RC,
            .extent = .at_least,
            .in_place_with = null,
        },
        .scratch = .{
            .role = .buffer_rw,
            .required = false,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32, .bool_ }),
            .dtype_as = @intFromEnum(ReduceAxisArg.src),
            .layout = REDUCE_LAYOUT_RC,
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .mlx_small_bf16 = &.{"qs_reduce_axis_mlx_small_bf16"},
        .mlx_row_bf16 = &.{"qs_reduce_axis_mlx_row_bf16"},
        .small = &.{ "qs_reduce_axis_small_bf16", "qs_reduce_axis_small_minmax_bf16", "qs_reduce_axis_small_bf16_to_f32", "qs_reduce_axis_small_f32", "qs_reduce_axis_small_i32" },
        .tree = &.{ "qs_reduce_axis_bf16", "qs_reduce_axis_minmax_bf16", "qs_reduce_axis_bf16_to_f32", "qs_reduce_axis_f32", "qs_reduce_axis_i32" },
        .mlx_col_bf16 = &.{"qs_reduce_axis_mlx_col_bf16"},
        .mlx_small_f32 = &.{"qs_reduce_axis_mlx_small_f32"},
        .mlx_col_f32 = &.{"qs_reduce_axis_mlx_col_f32"},
        .mlx_row_f32 = &.{"qs_reduce_axis_mlx_row_f32"},
        .bool_row = &.{"qs_reduce_axis_bool_row"},
        .bool_col = &.{"qs_reduce_axis_bool_col"},
    }),
    .dims = reduceAxisDims,
};

pub const StockMlxReduceKind = enum(u32) {
    identity_r1 = 0,
    row_small = 1,
    col_small = 2,
    col_looped = 3,
    col_2pass = 4,
    col_longcolumn = 5,
    row_chunk = 6,
    all_1pass = 7,
    all_2pass = 8,
    row_looped_nr = 9,
};

pub const StockMlxReducePlan = struct {
    kind: StockMlxReduceKind,
    tg_x: u32,
    outer_blocks: u32,
    chunk_len: u32,
    blocks: u32,
    extra: u32,
    tg2: u32,

    pub fn route(self: StockMlxReducePlan, is_bf16: bool) ReduceAxisRoute {
        return switch (self.kind) {
            .identity_r1, .row_small, .col_small => if (is_bf16) .mlx_small_bf16 else .mlx_small_f32,
            .col_looped, .col_2pass, .col_longcolumn => if (is_bf16) .mlx_col_bf16 else .mlx_col_f32,
            .row_chunk, .all_1pass, .all_2pass, .row_looped_nr => if (is_bf16) .mlx_row_bf16 else .mlx_row_f32,
        };
    }

    pub fn boolRoute(self: StockMlxReducePlan, dims: ReduceAxisDims) ReduceAxisRoute {
        return switch (self.kind) {
            .identity_r1 => if (dims.inner > 1) .bool_col else .bool_row,
            .col_small, .col_looped, .col_2pass, .col_longcolumn => .bool_col,
            .row_small, .row_chunk, .all_1pass, .all_2pass, .row_looped_nr => .bool_row,
        };
    }

    pub fn scratchElems(self: StockMlxReducePlan, dims: ReduceAxisDims) u32 {
        return switch (self.kind) {
            .all_2pass => self.outer_blocks,
            .col_2pass => dims.outer * self.outer_blocks * dims.inner,
            else => 0,
        };
    }

    pub fn toParams(self: StockMlxReducePlan, dims: ReduceAxisDims, op: ReduceOp) QsMlxReduceParams {
        return .{
            .outer = dims.outer,
            .reduce_len = dims.reduce_len,
            .inner = dims.inner,
            .op = @intFromEnum(op),
            .plan_kind = @intFromEnum(self.kind),
            .outer_blocks = self.outer_blocks,
            .chunk_len = self.chunk_len,
            .blocks = self.blocks,
            .extra = self.extra,
            .tg2 = self.tg2,
        };
    }

    pub fn pass2Params(self: StockMlxReducePlan, orig_reduce_len: u32, op: ReduceOp) QsMlxReduceParams {
        const stride: u32 = self.tg2 * 4;
        const p2_blocks: u32 = if (stride > 0) self.outer_blocks / stride else 0;
        const p2_extra: u32 = self.outer_blocks - p2_blocks * stride;
        return .{
            .outer = 1,
            .reduce_len = self.outer_blocks,
            .inner = 1,
            .op = @intFromEnum(op),
            .plan_kind = @intFromEnum(StockMlxReduceKind.all_1pass),
            .outer_blocks = 1,
            .chunk_len = orig_reduce_len,
            .blocks = p2_blocks,
            .extra = p2_extra,
            .tg2 = 0,
        };
    }

    pub fn colPass2Params(self: StockMlxReducePlan, dims: ReduceAxisDims, op: ReduceOp) QsMlxReduceParams {
        return .{
            .outer = dims.outer,
            .reduce_len = self.outer_blocks,
            .inner = dims.inner,
            .op = @intFromEnum(op),
            .plan_kind = @intFromEnum(StockMlxReduceKind.col_looped),
            .outer_blocks = 1,
            .chunk_len = dims.reduce_len,
            .blocks = 0,
            .extra = self.outer_blocks,
            .tg2 = 0,
        };
    }
};

/// Single owner of Stock MLX 0.33.0 reduction dispatch (`mlx/backend/metal/reduce.cpp`):
/// computes the exact reduction kernel kind, threadgroup width (`tg_x`), outer block split,
/// and per-chunk `(blocks, extra)` parameters for row, column, and 1D all-reduce plans,
/// bounded by `pso_max_threads` for scalable 1D/row plans.
/// Both `reduceAxisRoute` and `dispatchReduceAxisMetal` query this owner; the Metal kernels
/// consume the plan verbatim and never re-decide Stock MLX thresholds.
pub fn stockMlxReducePlanWithLimit(dims: ReduceAxisDims, elem_bytes: u32, pso_max_threads: u32) StockMlxReducePlan {
    const r = dims.reduce_len;
    if (r == 1) {
        return .{
            .kind = .identity_r1,
            .tg_x = @min(dims.inner, 256),
            .outer_blocks = 1,
            .chunk_len = 1,
            .blocks = 0,
            .extra = 1,
            .tg2 = 0,
        };
    }
    if (dims.inner > 1) {
        if (r < 32) {
            return .{
                .kind = .col_small,
                .tg_x = @min(dims.inner, 256),
                .outer_blocks = @min(@as(u32, 8), r),
                .chunk_len = r,
                .blocks = 0,
                .extra = r,
                .tg2 = 0,
            };
        }
        const out_size: u64 = @as(u64, dims.outer) * @as(u64, dims.inner);
        if (dims.inner < 32 and r >= 1024) {
            return .{
                .kind = .col_longcolumn,
                .tg_x = 256,
                .outer_blocks = if (r >= 32768) 128 else 32,
                .chunk_len = r,
                .blocks = 0,
                .extra = r,
                .tg2 = 0,
            };
        }
        if (r > 256 and (out_size / 32) < 1024) {
            return .{
                .kind = .col_2pass,
                .tg_x = MLX_LOCAL_REDUCE_MAX_THREADS,
                .outer_blocks = 32,
                .chunk_len = r,
                .blocks = 0,
                .extra = r,
                .tg2 = 0,
            };
        }
        return .{
            .kind = .col_looped,
            .tg_x = MLX_LOCAL_REDUCE_MAX_THREADS,
            .outer_blocks = 1,
            .chunk_len = r,
            .blocks = 0,
            .extra = r,
            .tg2 = 0,
        };
    }

    if (dims.all_reduce) {
        if (r <= 4096) {
            const tg_x: u32 = mlxThreadgroupThreadsWithMax(pso_max_threads, r, 4, std.math.maxInt(u32), 32, MLX_LOCAL_REDUCE_MAX_THREADS);
            const stride: u32 = tg_x * 4;
            const blocks: u32 = r / stride;
            return .{
                .kind = .all_1pass,
                .tg_x = tg_x,
                .outer_blocks = 1,
                .chunk_len = r,
                .blocks = blocks,
                .extra = r - blocks * stride,
                .tg2 = 0,
            };
        }
        const n_rows: u32 = if (@as(u64, r) * @as(u64, elem_bytes) <= (@as(u64, 1) << 26)) 128 else 4096;
        const row_size = ceilDiv(r, n_rows);
        const tg_x: u32 = mlxThreadgroupThreadsWithMax(pso_max_threads, row_size, 4, std.math.maxInt(u32), 32, MLX_LOCAL_REDUCE_MAX_THREADS);
        const stride: u32 = tg_x * 4;
        const blocks: u32 = row_size / stride;
        const tg2: u32 = mlxThreadgroupThreadsWithMax(pso_max_threads, n_rows, 4, std.math.maxInt(u32), 32, MLX_LOCAL_REDUCE_MAX_THREADS);
        return .{
            .kind = .all_2pass,
            .tg_x = tg_x,
            .outer_blocks = n_rows,
            .chunk_len = row_size,
            .blocks = blocks,
            .extra = row_size - blocks * stride,
            .tg2 = tg2,
        };
    }

    if (r <= 64) {
        return .{
            .kind = .row_small,
            .tg_x = 1,
            .outer_blocks = 1,
            .chunk_len = r,
            .blocks = 0,
            .extra = r,
            .tg2 = 0,
        };
    }

    const tg_x: u32 = if (r <= 512)
        32
    else if (r <= 1024)
        mlxThreadgroupThreadsWithMax(pso_max_threads, 512, 4, std.math.maxInt(u32), 32, 128)
    else
        mlxThreadgroupThreadsWithMax(pso_max_threads, r, 4, std.math.maxInt(u32), 32, MLX_LOCAL_REDUCE_MAX_THREADS);
    const stride: u32 = tg_x * 4;
    const blocks: u32 = r / stride;
    return .{
        .kind = .row_chunk,
        .tg_x = tg_x,
        .outer_blocks = 1,
        .chunk_len = r,
        .blocks = blocks,
        .extra = r - blocks * stride,
        .tg2 = 0,
    };
}

/// Route-level and test wrapper for `stockMlxReducePlanWithLimit` at the default 1024-thread cap.
pub fn stockMlxReducePlan(dims: ReduceAxisDims, elem_bytes: u32) StockMlxReducePlan {
    return stockMlxReducePlanWithLimit(dims, elem_bytes, MLX_LOCAL_REDUCE_MAX_THREADS);
}

fn reduceAxisRoute(dev: Device, src: Tensor, dst: Tensor, axis: usize, op: ReduceOp, order: MathOrder) Error!ReduceAxisRoute {
    return switch (dev.vt.kind) {
        .metal => blk: {
            if (!isReduceDTypePairSupported(src.dtype, dst.dtype, op)) return Error.InvalidDType;
            if (src.ndim == 0 or src.ndim > op_contract.MAX_DIMS or axis >= src.ndim) break :blk .tree;
            const reduce_len = op_contract.checkedPosDimU32(src.shape[axis]) catch break :blk .tree;
            var outer_u: u64 = 1;
            for (0..axis) |d| {
                const dim_u = op_contract.checkedDimU32(src.shape[d]) catch break :blk .tree;
                outer_u = op_contract.checkedMulU64(outer_u, dim_u) catch break :blk .tree;
            }
            var inner_u: u64 = 1;
            for (axis + 1..src.ndim) |d| {
                const dim_u = op_contract.checkedDimU32(src.shape[d]) catch break :blk .tree;
                inner_u = op_contract.checkedMulU64(inner_u, dim_u) catch break :blk .tree;
            }
            if (src.dtype == .bool_ and dst.dtype == .bool_ and (op == .all or op == .any)) {
                if (outer_u > op_contract.index_limit or inner_u > op_contract.index_limit) break :blk .bool_row;
                const dims: ReduceAxisDims = .{
                    .outer = @intCast(outer_u),
                    .reduce_len = reduce_len,
                    .inner = @intCast(inner_u),
                    .all_reduce = src.ndim == 1,
                };
                break :blk stockMlxReducePlan(dims, 1).boolRoute(dims);
            }
            if (order == .mlx and src.dtype == dst.dtype and (src.dtype == .bfloat16 or src.dtype == .float32) and (op == .sum or op == .mean)) {
                if (outer_u > op_contract.index_limit or inner_u > op_contract.index_limit) break :blk .tree;
                const is_bf16 = src.dtype == .bfloat16;
                const plan = stockMlxReducePlan(.{
                    .outer = @intCast(outer_u),
                    .reduce_len = reduce_len,
                    .inner = @intCast(inner_u),
                    .all_reduce = src.ndim == 1,
                }, if (is_bf16) 2 else 4);
                break :blk plan.route(is_bf16);
            }
            if (reduce_len <= 32) break :blk .small;
            break :blk .tree;
        },
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchReduceAxisMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    op: ReduceOp,
    scratch_opt: ?Tensor,
    v: op_contract.Validated(ReduceAxisRoute, ReduceAxisDims),
    caller: MathCaller,
) Error!void {
    if (v.dims.outer == 0 or v.dims.inner == 0) return;
    const params: QsReduceParams = .{
        .outer = v.dims.outer,
        .reduce_len = v.dims.reduce_len,
        .inner = v.dims.inner,
        .op = @intFromEnum(op),
    };
    const ticket = v.ticket();
    switch (v.route) {
        .mlx_small_bf16, .mlx_small_f32 => {
            const is_bf16 = v.route == .mlx_small_bf16;
            const plan = stockMlxReducePlan(v.dims, if (is_bf16) 2 else 4);
            const mlx_params = plan.toParams(v.dims, op);
            const fn_name: [:0]const u8 = if (is_bf16) "qs_reduce_axis_mlx_small_bf16" else "qs_reduce_axis_mlx_small_f32";
            const pso = try getGroupOpsNormReducePso(dev, cache, fn_name, caller);
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(src, 0);
            try enc.setTensor(dst, 1);
            try enc.setValue(QsMlxReduceParams, &mlx_params, 2);
            const tg_x = plan.tg_x;
            const tg_y = @min(v.dims.outer, 256 / tg_x);
            try enc.launchThreads(ticket, .{ v.dims.inner, v.dims.outer, 1 }, .{ tg_x, tg_y, 1 });
        },
        .mlx_col_bf16, .mlx_col_f32 => {
            const is_bf16 = v.route == .mlx_col_bf16;
            const fn_name: [:0]const u8 = if (is_bf16) "qs_reduce_axis_mlx_col_bf16" else "qs_reduce_axis_mlx_col_f32";
            const pso = try getGroupOpsNormReducePso(dev, cache, fn_name, caller);
            const plan = stockMlxReducePlanWithLimit(v.dims, if (is_bf16) 2 else 4, pso.maxTotalThreadsPerThreadgroup());
            if (plan.kind == .col_2pass) {
                const sc = scratch_opt orelse return Error.InvalidShape;
                const col_tg = try mlxRequiredThreadgroupThreads(pso, plan.tg_x);
                const p1 = plan.toParams(v.dims, .sum);
                const col_tiles = ceilDiv(v.dims.inner, 32);
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(src, 0);
                try enc.setTensor(sc, 1);
                try enc.setValue(QsMlxReduceParams, &p1, 2);
                try enc.launchThreadgroups(ticket, .{ col_tiles, v.dims.outer, plan.outer_blocks }, .{ col_tg, 1, 1 });
                if (enc.recorder == null) enc.memoryBarrierBuffers();

                const p2 = plan.colPass2Params(v.dims, op);
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(sc, 0);
                try enc.setTensor(dst, 1);
                try enc.setValue(QsMlxReduceParams, &p2, 2);
                try enc.launchThreadgroups(ticket, .{ col_tiles, v.dims.outer, 1 }, .{ col_tg, 1, 1 });
            } else if (plan.kind == .col_looped) {
                const col_tg = try mlxRequiredThreadgroupThreads(pso, plan.tg_x);
                const mlx_params = plan.toParams(v.dims, op);
                const col_tiles = ceilDiv(v.dims.inner, 32);
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(src, 0);
                try enc.setTensor(dst, 1);
                try enc.setValue(QsMlxReduceParams, &mlx_params, 2);
                try enc.launchThreadgroups(ticket, .{ col_tiles, v.dims.outer, 1 }, .{ col_tg, 1, 1 });
            } else {
                const mlx_params = plan.toParams(v.dims, op);
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(src, 0);
                try enc.setTensor(dst, 1);
                try enc.setValue(QsMlxReduceParams, &mlx_params, 2);
                try enc.launchThreadgroups(ticket, .{ v.dims.inner, v.dims.outer, 1 }, .{ plan.tg_x, 1, 1 });
            }
        },
        .mlx_row_bf16, .mlx_row_f32 => {
            const is_bf16 = v.route == .mlx_row_bf16;
            const fn_name: [:0]const u8 = if (is_bf16) "qs_reduce_axis_mlx_row_bf16" else "qs_reduce_axis_mlx_row_f32";
            const pso = try getGroupOpsNormReducePso(dev, cache, fn_name, caller);
            const plan = stockMlxReducePlanWithLimit(v.dims, if (is_bf16) 2 else 4, pso.maxTotalThreadsPerThreadgroup());
            if (plan.kind == .all_2pass) {
                const sc = scratch_opt orelse return Error.InvalidShape;
                const p1 = plan.toParams(v.dims, .sum);
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(src, 0);
                try enc.setTensor(sc, 1);
                try enc.setValue(QsMlxReduceParams, &p1, 2);
                try enc.launchThreadgroups(ticket, .{ 1, plan.outer_blocks, 1 }, .{ plan.tg_x, 1, 1 });
                if (enc.recorder == null) enc.memoryBarrierBuffers();

                const p2 = plan.pass2Params(v.dims.reduce_len, op);
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(sc, 0);
                try enc.setTensor(dst, 1);
                try enc.setValue(QsMlxReduceParams, &p2, 2);
                try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ plan.tg2, 1, 1 });
            } else {
                const mlx_params = plan.toParams(v.dims, op);
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(src, 0);
                try enc.setTensor(dst, 1);
                try enc.setValue(QsMlxReduceParams, &mlx_params, 2);
                try enc.launchThreadgroups(ticket, .{ 1, v.dims.outer, 1 }, .{ plan.tg_x, 1, 1 });
            }
        },
        .bool_row => {
            const pso = try getGroupOpsNormReducePso(dev, cache, "qs_reduce_axis_bool_row", caller);
            const plan = stockMlxReducePlanWithLimit(v.dims, 1, pso.maxTotalThreadsPerThreadgroup());
            if (plan.kind == .all_2pass) {
                const sc = scratch_opt orelse return Error.InvalidShape;
                const p1 = plan.toParams(v.dims, op);
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(src, 0);
                try enc.setTensor(sc, 1);
                try enc.setValue(QsMlxReduceParams, &p1, 2);
                try enc.launchThreadgroups(ticket, .{ 1, plan.outer_blocks, 1 }, .{ plan.tg_x, 1, 1 });
                if (enc.recorder == null) enc.memoryBarrierBuffers();

                const p2 = plan.pass2Params(v.dims.reduce_len, op);
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(sc, 0);
                try enc.setTensor(dst, 1);
                try enc.setValue(QsMlxReduceParams, &p2, 2);
                try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ plan.tg2, 1, 1 });
            } else {
                const mlx_params = plan.toParams(v.dims, op);
                const tg_x: u32 = if (plan.kind == .identity_r1 or plan.kind == .row_small) 1 else plan.tg_x;
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(src, 0);
                try enc.setTensor(dst, 1);
                try enc.setValue(QsMlxReduceParams, &mlx_params, 2);
                try enc.launchThreadgroups(ticket, .{ 1, v.dims.outer, 1 }, .{ tg_x, 1, 1 });
            }
        },
        .bool_col => {
            const pso = try getGroupOpsNormReducePso(dev, cache, "qs_reduce_axis_bool_col", caller);
            const plan = stockMlxReducePlanWithLimit(v.dims, 1, pso.maxTotalThreadsPerThreadgroup());
            if (plan.kind == .col_2pass) {
                const sc = scratch_opt orelse return Error.InvalidShape;
                const col_tg = try mlxRequiredThreadgroupThreads(pso, plan.tg_x);
                const p1 = plan.toParams(v.dims, op);
                const col_tiles = ceilDiv(v.dims.inner, 32);
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(src, 0);
                try enc.setTensor(sc, 1);
                try enc.setValue(QsMlxReduceParams, &p1, 2);
                try enc.launchThreadgroups(ticket, .{ col_tiles, v.dims.outer, plan.outer_blocks }, .{ col_tg, 1, 1 });
                if (enc.recorder == null) enc.memoryBarrierBuffers();

                const p2 = plan.colPass2Params(v.dims, op);
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(sc, 0);
                try enc.setTensor(dst, 1);
                try enc.setValue(QsMlxReduceParams, &p2, 2);
                try enc.launchThreadgroups(ticket, .{ col_tiles, v.dims.outer, 1 }, .{ col_tg, 1, 1 });
            } else if (plan.kind == .col_looped) {
                const col_tg = try mlxRequiredThreadgroupThreads(pso, plan.tg_x);
                const mlx_params = plan.toParams(v.dims, op);
                const col_tiles = ceilDiv(v.dims.inner, 32);
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(src, 0);
                try enc.setTensor(dst, 1);
                try enc.setValue(QsMlxReduceParams, &mlx_params, 2);
                try enc.launchThreadgroups(ticket, .{ col_tiles, v.dims.outer, 1 }, .{ col_tg, 1, 1 });
            } else if (plan.kind == .col_longcolumn) {
                const mlx_params = plan.toParams(v.dims, op);
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(src, 0);
                try enc.setTensor(dst, 1);
                try enc.setValue(QsMlxReduceParams, &mlx_params, 2);
                try enc.launchThreadgroups(ticket, .{ v.dims.inner, v.dims.outer, 1 }, .{ 256, 1, 1 });
            } else {
                const mlx_params = plan.toParams(v.dims, op);
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(src, 0);
                try enc.setTensor(dst, 1);
                try enc.setValue(QsMlxReduceParams, &mlx_params, 2);
                const tg_x = plan.tg_x;
                const tg_y = @min(v.dims.outer, 256 / tg_x);
                try enc.launchThreads(ticket, .{ v.dims.inner, v.dims.outer, 1 }, .{ tg_x, tg_y, 1 });
            }
        },
        .small, .tree => {
            const small = v.route == .small;
            const is_minmax = (op == .max or op == .min);
            const fn_name: [:0]const u8 = if (src.dtype == .bfloat16 and dst.dtype == .bfloat16)
                (if (is_minmax)
                    (if (small) "qs_reduce_axis_small_minmax_bf16" else "qs_reduce_axis_minmax_bf16")
                else
                    (if (small) "qs_reduce_axis_small_bf16" else "qs_reduce_axis_bf16"))
            else if (src.dtype == .bfloat16 and dst.dtype == .float32)
                (if (small) "qs_reduce_axis_small_bf16_to_f32" else "qs_reduce_axis_bf16_to_f32")
            else if (src.dtype == .float32 and dst.dtype == .float32)
                (if (small) "qs_reduce_axis_small_f32" else "qs_reduce_axis_f32")
            else
                (if (small) "qs_reduce_axis_small_i32" else "qs_reduce_axis_i32");
            const pso = try getGroupOpsNormReducePso(dev, cache, fn_name, caller);
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(src, 0);
            try enc.setTensor(dst, 1);
            try enc.setValue(QsReduceParams, &params, 2);
            if (small) {
                const tg_x = @min(v.dims.inner, 256);
                const tg_y = @min(v.dims.outer, 256 / tg_x);
                try enc.launchThreads(ticket, .{ v.dims.inner, v.dims.outer, 1 }, .{ tg_x, tg_y, 1 });
            } else {
                try enc.launchThreadgroups(ticket, .{ v.dims.inner, v.dims.outer, 1 }, .{ 256, 1, 1 });
            }
        },
    }
}

/// Single owner for the scratch element count (in `src.dtype` elements) required by
/// `reduceAxisWithScratch`: returns `128`/`4096` for 1D `all_2pass`, `outer * 32 * inner` for
/// `col_2pass`, and `0` for all single-pass routes.
pub fn reduceAxisScratchElems(
    dev: Device,
    src: Tensor,
    dst: Tensor,
    axis: usize,
    op: ReduceOp,
    order: MathOrder,
) Error!u32 {
    const r = try reduceAxisRoute(dev, src, dst, axis, op, order);
    const uses_stock_plan = switch (r) {
        .mlx_small_bf16, .mlx_col_bf16, .mlx_row_bf16, .mlx_small_f32, .mlx_col_f32, .mlx_row_f32, .bool_row, .bool_col => true,
        .small, .tree => false,
    };
    if (!uses_stock_plan) return 0;
    if (src.ndim == 0 or src.ndim > op_contract.MAX_DIMS or axis >= src.ndim) return 0;
    const reduce_len = op_contract.checkedPosDimU32(src.shape[axis]) catch return 0;
    var outer_u: u64 = 1;
    for (0..axis) |d| {
        const dim_u = op_contract.checkedDimU32(src.shape[d]) catch return 0;
        outer_u = op_contract.checkedMulU64(outer_u, dim_u) catch return 0;
    }
    var inner_u: u64 = 1;
    for (axis + 1..src.ndim) |d| {
        const dim_u = op_contract.checkedDimU32(src.shape[d]) catch return 0;
        inner_u = op_contract.checkedMulU64(inner_u, dim_u) catch return 0;
    }
    if (outer_u > op_contract.index_limit or inner_u > op_contract.index_limit) return 0;
    const dims: ReduceAxisDims = .{
        .outer = @intCast(outer_u),
        .reduce_len = reduce_len,
        .inner = @intCast(inner_u),
        .all_reduce = src.ndim == 1,
    };
    return stockMlxReducePlan(dims, reduceElemBytes(src.dtype)).scratchElems(dims);
}

/// Deterministic reduction (`sum`, `mean`, `max`, `min`, `logsumexp`, `all`, `any`) along arbitrary
/// `axis` with optional scratch tensor for multi-threadgroup 2-pass (`all_2pass` / `col_2pass`)
/// reductions (`reduceAxisScratchElems` gives the required element count in `src.dtype`).
pub fn reduceAxisWithScratch(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    axis: usize,
    op: ReduceOp,
    scratch_opt: ?Tensor,
    order: MathOrder,
) Error!void {
    return reduceAxisWithScratchWithCaller(dev, cache, enc, src, dst, axis, op, scratch_opt, order, .native);
}

fn reduceAxisWithScratchWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    axis: usize,
    op: ReduceOp,
    scratch_opt: ?Tensor,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const r = try reduceAxisRoute(dev, src, dst, axis, op, order);
    const uses_stock_plan = switch (r) {
        .mlx_small_bf16, .mlx_col_bf16, .mlx_row_bf16, .mlx_small_f32, .mlx_col_f32, .mlx_row_f32, .bool_row, .bool_col => true,
        .small, .tree => false,
    };
    const facts: op_contract.Facts(ReduceAxisArg) = .init(.{
        .src = src.facts(),
        .dst = dst.facts(),
        .scratch = if (scratch_opt) |sc| sc.facts() else null,
    });
    const scalars: ReduceAxisScalars = .{ .axis = axis, .op = op, .uses_stock_plan = uses_stock_plan };
    const v = try op_contract.validate(&reduce_axis_contract, r, &facts, scalars);
    switch (v.route) {
        .mlx_small_bf16, .mlx_col_bf16, .mlx_row_bf16, .mlx_small_f32, .mlx_col_f32, .mlx_row_f32, .bool_row, .bool_col, .small, .tree => try dispatchReduceAxisMetal(dev, cache, enc, src, dst, op, scratch_opt, v, caller),
    }
}

/// Deterministic reduction (`sum`, `mean`, `max`, `min`, `logsumexp`, `all`, `any`) along arbitrary
/// `axis`. Compatibility wrapper for single-pass reductions (`scratch_opt = null`). Callers whose
/// shape can select `all_2pass` or `col_2pass` must pass scratch via `reduceAxisWithScratch`.
pub fn reduceAxis(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    axis: usize,
    op: ReduceOp,
    order: MathOrder,
) Error!void {
    return reduceAxisWithScratch(dev, cache, enc, src, dst, axis, op, null, order);
}

pub const ArgmaxAxisArg = enum(u8) {
    src = 0,
    dst = 1,
};

pub const ArgmaxAxisRoute = enum(u8) {
    mlx_stock = 0,
};

pub const ArgmaxAxisScalars = struct {
    axis: usize,
};

pub const ArgmaxAxisDims = struct {
    outer: u32,
    reduce_len: u32,
    inner: u32,
    total_out: u32,
};

const ARG_REDUCE_DTYPES = op_contract.DTypeSet.fromSlice(&.{
    .bool_,
    .uint8,
    .uint16,
    .uint32,
    .uint64,
    .int8,
    .int16,
    .int32,
    .int64,
    .float16,
    .float32,
    .bfloat16,
});

fn isArgReduceDTypeSupported(dt: types.DType) bool {
    return switch (dt) {
        .bool_,
        .uint8,
        .uint16,
        .uint32,
        .uint64,
        .int8,
        .int16,
        .int32,
        .int64,
        .float16,
        .float32,
        .bfloat16,
        => true,
    };
}

fn stockArgReduceKernelName(dt: types.DType, is_max: bool) [:0]const u8 {
    return if (is_max) switch (dt) {
        .bool_ => "argmax_bool_",
        .uint8 => "argmax_uint8",
        .uint16 => "argmax_uint16",
        .uint32 => "argmax_uint32",
        .uint64 => "argmax_uint64",
        .int8 => "argmax_int8",
        .int16 => "argmax_int16",
        .int32 => "argmax_int32",
        .int64 => "argmax_int64",
        .float16 => "argmax_float16",
        .float32 => "argmax_float32",
        .bfloat16 => "argmax_bfloat16",
    } else switch (dt) {
        .bool_ => "argmin_bool_",
        .uint8 => "argmin_uint8",
        .uint16 => "argmin_uint16",
        .uint32 => "argmin_uint32",
        .uint64 => "argmin_uint64",
        .int8 => "argmin_int8",
        .int16 => "argmin_int16",
        .int32 => "argmin_int32",
        .int64 => "argmin_int64",
        .float16 => "argmin_float16",
        .float32 => "argmin_float32",
        .bfloat16 => "argmin_bfloat16",
    };
}

fn argmaxAxisDims(
    facts: *const op_contract.Facts(ArgmaxAxisArg),
    s: ArgmaxAxisScalars,
) op_contract.Error!op_contract.Need(ArgmaxAxisArg, ArgmaxAxisDims) {
    const sf = facts.get(.src) orelse return error.InvalidShape;
    if (sf.ndim == 0 or s.axis >= sf.ndim) return error.InvalidShape;
    var outer_u: u64 = 1;
    for (0..s.axis) |d| {
        outer_u = try op_contract.checkedMulU64(outer_u, try op_contract.checkedDimU32(sf.shape[d]));
    }
    const reduce_len = try op_contract.checkedPosDimU32(sf.shape[s.axis]);
    var inner_u: u64 = 1;
    for (s.axis + 1..sf.ndim) |d| {
        inner_u = try op_contract.checkedMulU64(inner_u, try op_contract.checkedDimU32(sf.shape[d]));
    }
    if (outer_u > op_contract.index_limit or inner_u > op_contract.index_limit) return error.InvalidShape;
    const expected_dst = try op_contract.checkedMulU64(outer_u, inner_u);
    if (expected_dst > op_contract.index_limit) return error.InvalidShape;
    return .{
        .dims = .{
            .outer = @intCast(outer_u),
            .reduce_len = reduce_len,
            .inner = @intCast(inner_u),
            .total_out = @intCast(expected_dst),
        },
        .elems = .init(.{
            .src = try op_contract.checkedElemCount(sf),
            .dst = expected_dst,
        }),
    };
}

pub const argmax_axis_contract: op_contract.OpContract(
    ArgmaxAxisArg,
    ArgmaxAxisRoute,
    ArgmaxAxisScalars,
    ArgmaxAxisDims,
) = .{
    .args = .init(.{
        .src = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.at_least_1,
            .dtypes = ARG_REDUCE_DTYPES,
            .dtype_as = null,
            .layout = op_contract.LayoutCap(ArgmaxAxisRoute).init(.{ .mlx_stock = .strided }),
            .extent = .exact,
            .in_place_with = null,
        },
        .dst = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{.uint32}),
            .dtype_as = null,
            .layout = op_contract.LayoutCap(ArgmaxAxisRoute).init(.{ .mlx_stock = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .mlx_stock = &.{
            "argmax_bool_",
            "argmax_uint8",
            "argmax_uint16",
            "argmax_uint32",
            "argmax_uint64",
            "argmax_int8",
            "argmax_int16",
            "argmax_int32",
            "argmax_int64",
            "argmax_float16",
            "argmax_float32",
            "argmax_bfloat16",
            "argmin_bool_",
            "argmin_uint8",
            "argmin_uint16",
            "argmin_uint32",
            "argmin_uint64",
            "argmin_int8",
            "argmin_int16",
            "argmin_int32",
            "argmin_int64",
            "argmin_float16",
            "argmin_float32",
            "argmin_bfloat16",
        },
    }),
    .dims = argmaxAxisDims,
};

fn argmaxAxisRoute(dev: Device, src: Tensor, axis: usize) Error!ArgmaxAxisRoute {
    _ = axis;
    return switch (dev.vt.kind) {
        .metal => if (isArgReduceDTypeSupported(src.dtype)) .mlx_stock else Error.InvalidDType,
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

/// Stock MLX `arg_reduce.metal` is a single-pass strided kernel requiring zero scratch.
pub fn argmaxAxisScratchElems(dev: Device, src: Tensor, axis: usize) Error!u32 {
    _ = try argmaxAxisRoute(dev, src, axis);
    return 0;
}

/// Deterministic lowest-index-wins ArgMax along arbitrary `axis` (all 12 Stock MLX dtypes
/// -> `uint32`, verbatim `arg_reduce.metal`, zero scratch).
pub fn argmaxAxisWithScratch(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    axis: usize,
    scratch_opt: ?Tensor,
) Error!void {
    _ = scratch_opt;
    return argReduceAxisWithCaller(dev, cache, enc, src, dst, axis, true, .native);
}

fn argReduceAxisWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    axis: usize,
    is_max: bool,
    caller: MathCaller,
) Error!void {
    const r = try argmaxAxisRoute(dev, src, axis);
    const facts: op_contract.Facts(ArgmaxAxisArg) = .init(.{
        .src = src.facts(),
        .dst = dst.facts(),
    });
    const scalars: ArgmaxAxisScalars = .{ .axis = axis };
    const v = try op_contract.validate(&argmax_axis_contract, r, &facts, scalars);
    if (v.dims.total_out == 0) return;

    const pso = try getGroupOpsArgReduceMlxPso(dev, cache, stockArgReduceKernelName(src.dtype, is_max), caller);
    const tg_x: u32 = mlxThreadgroupThreads(
        pso,
        v.dims.reduce_len,
        4,
        std.math.maxInt(u32),
        32,
        MLX_LOCAL_REDUCE_MAX_THREADS,
    );

    const out_ndim: usize = src.ndim - 1;
    var shape_no_ax: [op_contract.MAX_DIMS]i32 = @splat(0);
    var in_strides_no_ax: [op_contract.MAX_DIMS]i64 = @splat(0);
    var out_strides_no_ax: [op_contract.MAX_DIMS]i64 = @splat(0);
    var pos: usize = 0;
    for (0..src.ndim) |d| {
        if (d == axis) continue;
        shape_no_ax[pos] = src.shape[d];
        in_strides_no_ax[pos] = src.strides[d];
        pos += 1;
    }
    if (out_ndim > 0) {
        var st_acc: i64 = 1;
        var k: usize = out_ndim;
        while (k > 0) {
            k -= 1;
            out_strides_no_ax[k] = st_acc;
            st_acc *= shape_no_ax[k];
        }
    }
    const axis_stride: i64 = src.strides[axis];
    const axis_size: usize = @intCast(v.dims.reduce_len);
    const zero_i32: i32 = 0;
    const zero_i64: i64 = 0;

    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    if (out_ndim == 0) {
        try enc.setValue(i32, &zero_i32, 2);
        try enc.setValue(i64, &zero_i64, 3);
        try enc.setValue(i64, &zero_i64, 4);
    } else {
        try enc.setBytes(std.mem.sliceAsBytes(shape_no_ax[0..out_ndim]).ptr, out_ndim * @sizeOf(i32), 2);
        try enc.setBytes(std.mem.sliceAsBytes(in_strides_no_ax[0..out_ndim]).ptr, out_ndim * @sizeOf(i64), 3);
        try enc.setBytes(std.mem.sliceAsBytes(out_strides_no_ax[0..out_ndim]).ptr, out_ndim * @sizeOf(i64), 4);
    }
    try enc.setValue(usize, &out_ndim, 5);
    try enc.setValue(i64, &axis_stride, 6);
    try enc.setValue(usize, &axis_size, 7);
    try enc.launchThreads(ticket, .{ tg_x, v.dims.total_out, 1 }, .{ tg_x, 1, 1 });
}

/// Deterministic single-pass ArgMax along arbitrary `axis` (`arg_reduce.metal`, all 12 dtypes).
pub fn argmaxAxis(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    axis: usize,
) Error!void {
    return argReduceAxisWithCaller(dev, cache, enc, src, dst, axis, true, .native);
}

/// Deterministic single-pass ArgMin along arbitrary `axis` (`arg_reduce.metal`, all 12 dtypes).
pub fn argminAxis(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    axis: usize,
) Error!void {
    return argReduceAxisWithCaller(dev, cache, enc, src, dst, axis, false, .native);
}

pub const ReduceRowLooped3dArg = enum(u8) {
    src = 0,
    dst = 1,
};

pub const ReduceRowLooped3dRoute = enum(u8) {
    bf16 = 0,
    f32 = 1,
};

pub const ReduceRowLooped3dDims = struct {
    non_row: u32,
    kept: u32,
    row_len: u32,
    row_stride: u32,
};

fn reduceRowLooped3dDims(
    facts: *const op_contract.Facts(ReduceRowLooped3dArg),
    _: void,
) op_contract.Error!op_contract.Need(ReduceRowLooped3dArg, ReduceRowLooped3dDims) {
    const sf = facts.get(.src) orelse return error.InvalidShape;
    if (sf.ndim != 3) return error.InvalidShape;
    const non_row = try op_contract.checkedPosDimU32(sf.shape[0]);
    const kept = try op_contract.checkedPosDimU32(sf.shape[1]);
    const row_len = try op_contract.checkedPosDimU32(sf.shape[2]);
    if (row_len <= 64) return error.InvalidShape;
    const row_stride_u = try op_contract.checkedMulU64(kept, row_len);
    if (row_stride_u > op_contract.index_limit) return error.InvalidShape;
    return .{
        .dims = .{
            .non_row = non_row,
            .kept = kept,
            .row_len = row_len,
            .row_stride = @intCast(row_stride_u),
        },
        .elems = .init(.{
            .src = try op_contract.checkedElemCount(sf),
            .dst = kept,
        }),
    };
}

const REDUCE_ROW_LOOPED_3D_LAYOUT = op_contract.LayoutCap(ReduceRowLooped3dRoute).init(.{
    .bf16 = .row_contiguous,
    .f32 = .row_contiguous,
});

pub const reduce_row_looped_3d_contract: op_contract.OpContract(
    ReduceRowLooped3dArg,
    ReduceRowLooped3dRoute,
    void,
    ReduceRowLooped3dDims,
) = .{
    .args = .init(.{
        .src = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(3),
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
            .dtype_as = null,
            .layout = REDUCE_ROW_LOOPED_3D_LAYOUT,
            .extent = .exact,
            .in_place_with = null,
        },
        .dst = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
            .dtype_as = @intFromEnum(ReduceRowLooped3dArg.src),
            .layout = REDUCE_ROW_LOOPED_3D_LAYOUT,
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .bf16 = &.{"qs_reduce_axis_mlx_row_bf16"},
        .f32 = &.{"qs_reduce_axis_mlx_row_f32"},
    }),
    .dims = reduceRowLooped3dDims,
};

/// Exact Stock MLX 0.33.0 `row_reduce_looped` sum over axes `{0, 2}` of a row-contiguous 3D tensor
/// `[non_row, kept, row_len]` with `row_len > 64` (no transpose, single dispatch, 0-ULP bit-exact).
pub fn reduceRowLooped3d(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
) Error!void {
    return reduceRowLooped3dWithCaller(dev, cache, enc, src, dst, .native);
}

fn reduceRowLooped3dWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    caller: MathCaller,
) Error!void {
    const r: ReduceRowLooped3dRoute = switch (dev.vt.kind) {
        .metal => switch (src.dtype) {
            .bfloat16 => .bf16,
            .float32 => .f32,
            else => return Error.InvalidDType,
        },
        .cuda, .hip, .rdna4_hsa => return Error.UnsupportedOperation,
    };
    const facts: op_contract.Facts(ReduceRowLooped3dArg) = .init(.{
        .src = src.facts(),
        .dst = dst.facts(),
    });
    const v = try op_contract.validate(&reduce_row_looped_3d_contract, r, &facts, {});
    const is_bf16 = v.route == .bf16;
    const fn_name: [:0]const u8 = if (is_bf16) "qs_reduce_axis_mlx_row_bf16" else "qs_reduce_axis_mlx_row_f32";
    const pso = try getGroupOpsNormReducePso(dev, cache, fn_name, caller);
    const plan = stockMlxReducePlanWithLimit(.{
        .outer = v.dims.kept,
        .reduce_len = v.dims.row_len,
        .inner = 1,
        .all_reduce = false,
    }, if (is_bf16) 2 else 4, pso.maxTotalThreadsPerThreadgroup());
    const mlx_params: QsMlxReduceParams = .{
        .outer = v.dims.kept,
        .reduce_len = v.dims.row_len,
        .inner = 1,
        .op = 0,
        .plan_kind = @intFromEnum(StockMlxReduceKind.row_looped_nr),
        .outer_blocks = v.dims.non_row,
        .chunk_len = v.dims.row_stride,
        .blocks = plan.blocks,
        .extra = plan.extra,
        .tg2 = 0,
    };
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsMlxReduceParams, &mlx_params, 2);
    try enc.launchThreadgroups(ticket, .{ 1, v.dims.kept, 1 }, .{ plan.tg_x, 1, 1 });
}

pub const LOGSUMEXP_LOOPED_LIMIT: u32 = 4096;

pub const LogsumexpLastDimArg = enum(u8) {
    src = 0,
    dst = 1,
};

pub const LogsumexpLastDimRoute = enum(u8) {
    block_f32 = 0,
    block_bf16 = 1,
    block_f16 = 2,
    looped_f32 = 3,
    looped_bf16 = 4,
    looped_f16 = 5,
};

pub const LogsumexpLastDimDims = struct {
    n_rows: u32,
    axis_size: u32,
};

fn logsumexpLastDimDims(
    facts: *const op_contract.Facts(LogsumexpLastDimArg),
    _: void,
) op_contract.Error!op_contract.Need(LogsumexpLastDimArg, LogsumexpLastDimDims) {
    const sf = facts.get(.src) orelse return error.InvalidShape;
    const df = facts.get(.dst) orelse return error.InvalidShape;
    if (sf.dtype != df.dtype) return error.InvalidDType;
    if (sf.ndim == 0) return error.InvalidShape;
    const axis_size = try op_contract.checkedPosDimU32(sf.shape[sf.ndim - 1]);
    var n_rows_u64: u64 = 1;
    for (0..sf.ndim - 1) |d| {
        n_rows_u64 = try op_contract.checkedMulU64(n_rows_u64, try op_contract.checkedDimU32(sf.shape[d]));
    }
    if (n_rows_u64 > op_contract.index_limit) return error.InvalidShape;
    const total = try op_contract.checkedElemCount(sf);
    return .{
        .dims = .{ .n_rows = @intCast(n_rows_u64), .axis_size = axis_size },
        .elems = .init(.{ .src = total, .dst = n_rows_u64 }),
    };
}

pub const logsumexp_last_dim_contract: op_contract.OpContract(LogsumexpLastDimArg, LogsumexpLastDimRoute, void, LogsumexpLastDimDims) = .{
    .args = .init(.{
        .src = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.at_least_1,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .float32, .bfloat16, .float16 }),
            .dtype_as = null,
            .layout = .init(.{
                .block_f32 = .row_contiguous,
                .block_bf16 = .row_contiguous,
                .block_f16 = .row_contiguous,
                .looped_f32 = .row_contiguous,
                .looped_bf16 = .row_contiguous,
                .looped_f16 = .row_contiguous,
            }),
            .extent = .exact,
            .in_place_with = null,
        },
        .dst = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .float32, .bfloat16, .float16 }),
            .dtype_as = @intFromEnum(LogsumexpLastDimArg.src),
            .layout = .init(.{
                .block_f32 = .row_contiguous,
                .block_bf16 = .row_contiguous,
                .block_f16 = .row_contiguous,
                .looped_f32 = .row_contiguous,
                .looped_bf16 = .row_contiguous,
                .looped_f16 = .row_contiguous,
            }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .block_f32 = &.{"qs_logsumexp_block_f32"},
        .block_bf16 = &.{"qs_logsumexp_block_bf16"},
        .block_f16 = &.{"qs_logsumexp_block_f16"},
        .looped_f32 = &.{"qs_logsumexp_looped_f32"},
        .looped_bf16 = &.{"qs_logsumexp_looped_bf16"},
        .looped_f16 = &.{"qs_logsumexp_looped_f16"},
    }),
    .dims = logsumexpLastDimDims,
};

fn logsumexpLastDimRoute(dev: Device, src: Tensor, dst: Tensor) Error!LogsumexpLastDimRoute {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    if (src.ndim == 0) return Error.InvalidShape;
    const axis_i = src.shape[src.ndim - 1];
    if (axis_i <= 0) return Error.InvalidShape;
    if (dst.dtype != src.dtype) return Error.InvalidDType;
    const looped = @as(u32, @intCast(axis_i)) > LOGSUMEXP_LOOPED_LIMIT;
    return switch (src.dtype) {
        .float32 => if (looped) .looped_f32 else .block_f32,
        .bfloat16 => if (looped) .looped_bf16 else .block_bf16,
        .float16 => if (looped) .looped_f16 else .block_f16,
        else => Error.InvalidDType,
    };
}

/// Stock-MLX-matched last-dimension `logsumexp` (`block_logsumexp` for `axis_size <= 4096`,
/// single-pass online `looped_logsumexp` with `N_READS = 4` for `axis_size > 4096` or when a lower
/// PSO maximum cannot cover `axis_size` in one block pass).
pub fn logsumexpLastDim(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
) Error!void {
    return logsumexpLastDimWithCaller(dev, cache, enc, src, dst, .native);
}

fn logsumexpLastDimWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    caller: MathCaller,
) Error!void {
    const r = try logsumexpLastDimRoute(dev, src, dst);
    const facts: op_contract.Facts(LogsumexpLastDimArg) = .init(.{
        .src = src.facts(),
        .dst = dst.facts(),
    });
    var active_v = try op_contract.validate(&logsumexp_last_dim_contract, r, &facts, {});
    if (active_v.dims.n_rows == 0) return;

    const fn_name: [:0]const u8 = switch (active_v.route) {
        .block_f32 => "qs_logsumexp_block_f32",
        .block_bf16 => "qs_logsumexp_block_bf16",
        .block_f16 => "qs_logsumexp_block_f16",
        .looped_f32 => "qs_logsumexp_looped_f32",
        .looped_bf16 => "qs_logsumexp_looped_bf16",
        .looped_f16 => "qs_logsumexp_looped_f16",
    };
    var pso = try getGroupOpsNormReducePso(dev, cache, fn_name, caller);
    var tg_x: u32 = mlxThreadgroupThreads(pso, active_v.dims.axis_size, 4, LOGSUMEXP_LOOPED_LIMIT, 32, MLX_LOCAL_REDUCE_MAX_THREADS);
    if (active_v.dims.axis_size > tg_x * 4) {
        const looped_route: LogsumexpLastDimRoute = switch (active_v.route) {
            .block_f32, .looped_f32 => .looped_f32,
            .block_bf16, .looped_bf16 => .looped_bf16,
            .block_f16, .looped_f16 => .looped_f16,
        };
        if (looped_route != active_v.route) {
            active_v = try op_contract.validate(&logsumexp_last_dim_contract, looped_route, &facts, {});
            const looped_fn: [:0]const u8 = switch (looped_route) {
                .looped_f32 => "qs_logsumexp_looped_f32",
                .looped_bf16 => "qs_logsumexp_looped_bf16",
                .looped_f16 => "qs_logsumexp_looped_f16",
                else => unreachable,
            };
            pso = try getGroupOpsNormReducePso(dev, cache, looped_fn, caller);
            tg_x = mlxThreadgroupThreads(pso, active_v.dims.axis_size, 4, 0, 32, MLX_LOCAL_REDUCE_MAX_THREADS);
        }
    }
    const params: QsReduceParams = .{
        .outer = active_v.dims.n_rows,
        .reduce_len = active_v.dims.axis_size,
        .inner = 1,
        .op = 4,
    };
    const ticket = active_v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsReduceParams, &params, 2);
    try enc.launchThreadgroups(ticket, .{ active_v.dims.n_rows, 1, 1 }, .{ tg_x, 1, 1 });
}

pub const SoftmaxAxisArg = enum(u8) {
    src = 0,
    dst = 1,
};

pub const SoftmaxAxisRoute = enum(u8) {
    mlx_row = 0,
    small = 1,
    tree = 2,
};

pub const SoftmaxAxisDims = struct {
    outer: u32,
    reduce_len: u32,
    inner: u32,
};

fn isSoftmaxDTypePairSupported(src_dt: types.DType, dst_dt: types.DType) bool {
    if (src_dt == .bfloat16 and (dst_dt == .bfloat16 or dst_dt == .float32)) return true;
    if (src_dt == .float16 and dst_dt == .float16) return true;
    if (src_dt == .float32 and dst_dt == .float32) return true;
    return false;
}

fn softmaxAxisDims(
    facts: *const op_contract.Facts(SoftmaxAxisArg),
    axis: usize,
) op_contract.Error!op_contract.Need(SoftmaxAxisArg, SoftmaxAxisDims) {
    const sf = facts.get(.src) orelse return error.InvalidShape;
    const df = facts.get(.dst) orelse return error.InvalidShape;
    if (!isSoftmaxDTypePairSupported(sf.dtype, df.dtype)) return error.InvalidDType;
    if (sf.ndim == 0 or axis >= sf.ndim) return error.InvalidShape;
    var outer_u: u64 = 1;
    for (0..axis) |d| {
        outer_u = try op_contract.checkedMulU64(outer_u, try op_contract.checkedDimU32(sf.shape[d]));
    }
    const reduce_len = try op_contract.checkedPosDimU32(sf.shape[axis]);
    var inner_u: u64 = 1;
    for (axis + 1..sf.ndim) |d| {
        inner_u = try op_contract.checkedMulU64(inner_u, try op_contract.checkedDimU32(sf.shape[d]));
    }
    if (outer_u > op_contract.index_limit or inner_u > op_contract.index_limit) return error.InvalidShape;
    const total = try op_contract.checkedElemCount(sf);
    return .{
        .dims = .{
            .outer = @intCast(outer_u),
            .reduce_len = reduce_len,
            .inner = @intCast(inner_u),
        },
        .elems = .init(.{ .src = total, .dst = total }),
    };
}

const SOFTMAX_LAYOUT_RC = op_contract.LayoutCap(SoftmaxAxisRoute).init(.{
    .mlx_row = .row_contiguous,
    .small = .row_contiguous,
    .tree = .row_contiguous,
});

pub const softmax_axis_contract: op_contract.OpContract(
    SoftmaxAxisArg,
    SoftmaxAxisRoute,
    usize,
    SoftmaxAxisDims,
) = .{
    .args = .init(.{
        .src = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.at_least_1,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16, .float32 }),
            .dtype_as = null,
            .layout = SOFTMAX_LAYOUT_RC,
            .extent = .exact,
            .in_place_with = null,
        },
        .dst = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16, .float32 }),
            .dtype_as = null,
            .layout = SOFTMAX_LAYOUT_RC,
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .mlx_row = &.{
            "block_softmax_float32",
            "looped_softmax_float32",
            "block_softmax_float16",
            "looped_softmax_float16",
            "block_softmax_bfloat16",
            "looped_softmax_bfloat16",
            "block_softmax_precise_float16",
            "looped_softmax_precise_float16",
            "block_softmax_precise_bfloat16",
            "looped_softmax_precise_bfloat16",
        },
        .small = &.{ "qs_softmax_axis_small_bf16", "qs_softmax_axis_small_bf16_to_f32", "qs_softmax_axis_small_f32" },
        .tree = &.{ "qs_softmax_axis_bf16", "qs_softmax_axis_bf16_to_f32", "qs_softmax_axis_f32" },
    }),
    .dims = softmaxAxisDims,
};

fn stockSoftmaxKernelName(dt: types.DType, precise: bool, looped: bool) [:0]const u8 {
    return switch (dt) {
        .float32 => if (looped) "looped_softmax_float32" else "block_softmax_float32",
        .float16 => if (precise)
            (if (looped) "looped_softmax_precise_float16" else "block_softmax_precise_float16")
        else
            (if (looped) "looped_softmax_float16" else "block_softmax_float16"),
        .bfloat16 => if (precise)
            (if (looped) "looped_softmax_precise_bfloat16" else "block_softmax_precise_bfloat16")
        else
            (if (looped) "looped_softmax_bfloat16" else "block_softmax_bfloat16"),
        else => unreachable,
    };
}

fn softmaxAxisRoute(dev: Device, src: Tensor, dst: Tensor, axis: usize, order: MathOrder) Error!SoftmaxAxisRoute {
    return switch (dev.vt.kind) {
        .metal => blk: {
            if (!isSoftmaxDTypePairSupported(src.dtype, dst.dtype)) return Error.InvalidDType;
            if (src.ndim == 0 or src.ndim > op_contract.MAX_DIMS or axis >= src.ndim) break :blk .tree;
            const reduce_len = op_contract.checkedPosDimU32(src.shape[axis]) catch break :blk .tree;
            var inner_u: u64 = 1;
            for (axis + 1..src.ndim) |d| {
                const dim_u = op_contract.checkedDimU32(src.shape[d]) catch break :blk .tree;
                inner_u = op_contract.checkedMulU64(inner_u, dim_u) catch break :blk .tree;
            }
            if (order == .mlx and inner_u == 1 and src.dtype == dst.dtype and
                (src.dtype == .bfloat16 or src.dtype == .float16 or src.dtype == .float32))
            {
                break :blk .mlx_row;
            }
            if (src.dtype == .float16 or dst.dtype == .float16) return Error.InvalidDType;
            if (reduce_len <= 32) break :blk .small;
            break :blk .tree;
        },
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchSoftmaxAxisMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    precise: bool,
    v: op_contract.Validated(SoftmaxAxisRoute, SoftmaxAxisDims),
    caller: MathCaller,
) Error!void {
    if (v.dims.outer == 0 or v.dims.inner == 0) return;
    const params: QsReduceParams = .{
        .outer = v.dims.outer,
        .reduce_len = v.dims.reduce_len,
        .inner = v.dims.inner,
        .op = 0,
    };
    const ticket = v.ticket();
    switch (v.route) {
        .mlx_row => {
            // Verbatim Stock MLX 0.33.0 softmax dispatch (`mlx/backend/metal/softmax.cpp`):
            // `axis_size <= 4096` -> `block_softmax_*` (fallback to `looped_softmax_*` if a
            // device caps `max_tg_threads` so `4 * tg_x < axis_size`); `axis_size > 4096` ->
            // `looped_softmax_*` with `tg_x = min(pso.max_tg_threads, 1024)`.
            const SOFTMAX_LOOPED_LIMIT: u32 = 4096;
            const axis_size_i32: i32 = @intCast(v.dims.reduce_len);
            var looped: bool = v.dims.reduce_len > SOFTMAX_LOOPED_LIMIT;
            var pso = try getGroupOpsSoftmaxMlxPso(
                dev,
                cache,
                stockSoftmaxKernelName(src.dtype, precise, looped),
                caller,
            );
            var tg_x: u32 = mlxThreadgroupThreads(
                pso,
                v.dims.reduce_len,
                4,
                if (looped) 0 else SOFTMAX_LOOPED_LIMIT,
                32,
                MLX_LOCAL_REDUCE_MAX_THREADS,
            );
            if (!looped and v.dims.reduce_len > tg_x * 4) {
                looped = true;
                pso = try getGroupOpsSoftmaxMlxPso(
                    dev,
                    cache,
                    stockSoftmaxKernelName(src.dtype, precise, true),
                    caller,
                );
                tg_x = mlxThreadgroupThreads(
                    pso,
                    v.dims.reduce_len,
                    4,
                    0,
                    32,
                    MLX_LOCAL_REDUCE_MAX_THREADS,
                );
            }
            // Stock MLX `softmax_looped` (`softmax.h:113-163`) writes `local_max[simd_group_id]`
            // and reduces across all 32 simd lanes without pre-zeroing `local_max[0..31]`, so it
            // requires a full 32-simdgroup (1024-thread) threadgroup. Fail closed if a device caps
            // `max_tg_threads < 1024` rather than reading uninitialized threadgroup memory.
            if (looped and tg_x < MLX_LOCAL_REDUCE_MAX_THREADS) {
                return Error.ThreadgroupSizeExceeded;
            }
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(src, 0);
            try enc.setTensor(dst, 1);
            try enc.setValue(i32, &axis_size_i32, 2);
            try enc.launchThreadgroups(ticket, .{ v.dims.outer, 1, 1 }, .{ tg_x, 1, 1 });
        },
        .small, .tree => {
            const small = v.route == .small;
            const fn_name: [:0]const u8 = if (src.dtype == .bfloat16 and dst.dtype == .bfloat16)
                (if (small) "qs_softmax_axis_small_bf16" else "qs_softmax_axis_bf16")
            else if (src.dtype == .bfloat16 and dst.dtype == .float32)
                (if (small) "qs_softmax_axis_small_bf16_to_f32" else "qs_softmax_axis_bf16_to_f32")
            else
                (if (small) "qs_softmax_axis_small_f32" else "qs_softmax_axis_f32");
            const pso = try getGroupOpsNormReducePso(dev, cache, fn_name, caller);
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(src, 0);
            try enc.setTensor(dst, 1);
            try enc.setValue(QsReduceParams, &params, 2);
            if (small) {
                const tg_x = @min(v.dims.inner, 256);
                const tg_y = @min(v.dims.outer, 256 / tg_x);
                try enc.launchThreads(ticket, .{ v.dims.inner, v.dims.outer, 1 }, .{ tg_x, tg_y, 1 });
            } else {
                try enc.launchThreadgroups(ticket, .{ v.dims.inner, v.dims.outer, 1 }, .{ 256, 1, 1 });
            }
        },
    }
}

/// Deterministic numerically stable softmax along arbitrary `axis` (`bf16 -> bf16`, `bf16 -> f32`, `f32 -> f32`),
/// with explicit `precise` flag matching Stock MLX (`precise = true` accumulates in f32; `precise = false` accumulates
/// in `bfloat16_t` when `order == .mlx` and `inner == 1`).
pub fn softmaxAxisPrecise(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    axis: usize,
    precise: bool,
    order: MathOrder,
) Error!void {
    return softmaxAxisPreciseWithCaller(dev, cache, enc, src, dst, axis, precise, order, .native);
}

fn softmaxAxisPreciseWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    axis: usize,
    precise: bool,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const r = try softmaxAxisRoute(dev, src, dst, axis, order);
    const facts: op_contract.Facts(SoftmaxAxisArg) = .init(.{
        .src = src.facts(),
        .dst = dst.facts(),
    });
    const v = try op_contract.validate(&softmax_axis_contract, r, &facts, axis);
    switch (v.route) {
        .mlx_row, .small, .tree => try dispatchSoftmaxAxisMetal(dev, cache, enc, src, dst, precise, v, caller),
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
    order: MathOrder,
) Error!void {
    return softmaxAxisPrecise(dev, cache, enc, src, dst, axis, true, order);
}

pub const SliceUpdateArg = enum(u8) {
    dst = 0,
    update = 1,
};

pub const SliceUpdateRoute = enum(u8) {
    vec16 = 0,
    scalar = 1,
};

pub const SliceUpdateScalars = struct {
    starts: []const i32,
    route: SliceUpdateRoute,
};

pub const SliceUpdateDims = struct {
    total: u32,
    ndim: u32,
    inner_v: u32,
    outer_rows: u32,
    starts_arr: [8]i32,
    starts_v: [8]i32,
    upd_st_v: [8]i64,
    dst_st_v: [8]i64,
};

fn sliceUpdateDims(
    facts: *const op_contract.Facts(SliceUpdateArg),
    s: SliceUpdateScalars,
) op_contract.Error!op_contract.Need(SliceUpdateArg, SliceUpdateDims) {
    const df = facts.get(.dst) orelse return error.InvalidShape;
    const uf = facts.get(.update) orelse return error.InvalidShape;
    if (uf.ndim != df.ndim or s.starts.len != df.ndim) return error.InvalidShape;
    const nd: usize = df.ndim;
    var starts_arr: [8]i32 = @splat(0);
    for (0..nd) |d| {
        if (s.starts[d] < 0 or uf.shape[d] < 0) return error.InvalidShape;
        const end_d = std.math.add(i64, @as(i64, s.starts[d]), @as(i64, uf.shape[d])) catch return error.InvalidShape;
        if (end_d > @as(i64, df.shape[d])) return error.InvalidShape;
        starts_arr[d] = s.starts[d];
    }
    const total_u64 = try op_contract.checkedElemCount(uf);
    const dst_elems = try op_contract.checkedElemCount(df);

    var inner_v: u32 = 0;
    var outer_rows: u32 = 0;
    var starts_v: [8]i32 = starts_arr;
    var upd_st_v: [8]i64 = @splat(0);
    var dst_st_v: [8]i64 = @splat(0);

    if (s.route == .vec16 and total_u64 > 0) {
        const last = nd - 1;
        const elem_bytes = df.dtype.byteSize();
        const inner_elems: u64 = @intCast(uf.shape[last]);
        const inner_bytes = try op_contract.checkedMulU64(inner_elems, elem_bytes);
        const start_last_bytes = try op_contract.checkedMulU64(@intCast(starts_arr[last]), elem_bytes);
        if (inner_bytes < 16 or (inner_bytes & 15) != 0 or (start_last_bytes & 15) != 0) return error.InvalidShape;
        const iv_u64 = inner_bytes >> 4;
        const or_u64 = total_u64 / inner_elems;
        if (iv_u64 > op_contract.index_limit or or_u64 > op_contract.index_limit) return error.InvalidShape;
        inner_v = @intCast(iv_u64);
        outer_rows = @intCast(or_u64);
        starts_v[last] = std.math.cast(i32, start_last_bytes >> 4) orelse return error.InvalidShape;
        for (0..last) |d| {
            const us = uf.strides[d];
            const ds = df.strides[d];
            if (us < 0 or ds < 0) return error.InvalidShape;
            const usb = std.math.mul(i64, us, @as(i64, @intCast(elem_bytes))) catch return error.InvalidShape;
            const dsb = std.math.mul(i64, ds, @as(i64, @intCast(elem_bytes))) catch return error.InvalidShape;
            if ((usb & 15) != 0 or (dsb & 15) != 0) return error.InvalidShape;
            upd_st_v[d] = @divExact(usb, 16);
            dst_st_v[d] = @divExact(dsb, 16);
        }
    }

    return .{
        .dims = .{
            .total = @intCast(total_u64),
            .ndim = df.ndim,
            .inner_v = inner_v,
            .outer_rows = outer_rows,
            .starts_arr = starts_arr,
            .starts_v = starts_v,
            .upd_st_v = upd_st_v,
            .dst_st_v = dst_st_v,
        },
        .elems = .init(.{ .dst = dst_elems, .update = total_u64 }),
    };
}

pub const slice_update_contract: op_contract.OpContract(
    SliceUpdateArg,
    SliceUpdateRoute,
    SliceUpdateScalars,
    SliceUpdateDims,
) = .{
    .args = .init(.{
        .dst = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.range(1, op_contract.MAX_DIMS),
            .dtypes = DTYPE_124_BYTES,
            .dtype_as = null,
            .layout = .init(.{ .vec16 = .inner_unit, .scalar = .strided }),
            .extent = .exact,
            .in_place_with = null,
        },
        .update = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.range(1, op_contract.MAX_DIMS),
            .dtypes = DTYPE_124_BYTES,
            .dtype_as = @intFromEnum(SliceUpdateArg.dst),
            .layout = .init(.{ .vec16 = .inner_unit, .scalar = .strided }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .vec16 = &.{"qs_slice_update_vec16"},
        .scalar = &.{ "qs_slice_update_u8", "qs_slice_update_u16", "qs_slice_update_u32" },
    }),
    .dims = sliceUpdateDims,
};

fn sliceUpdateRoute(dev: Device, dst: Tensor, update: Tensor, starts: []const i32) Error!SliceUpdateRoute {
    return switch (dev.vt.kind) {
        .metal => blk: {
            if (!DTYPE_124_BYTES.contains(dst.dtype)) return Error.InvalidDType;
            const df = dst.facts();
            const uf = update.facts();
            if (df.ndim == 0 or df.ndim > op_contract.MAX_DIMS or uf.ndim != df.ndim or starts.len != df.ndim) {
                break :blk .scalar;
            }
            const dl = op_contract.layoutOf(df) catch break :blk .scalar;
            const ul = op_contract.layoutOf(uf) catch break :blk .scalar;
            if (!dl.satisfies(.inner_unit) or !ul.satisfies(.inner_unit)) break :blk .scalar;
            if (dst.mtlBuf() == null or update.mtlBuf() == null) break :blk .scalar;
            if (!op_contract.isByteOffsetAligned(df, 16) or !op_contract.isByteOffsetAligned(uf, 16)) break :blk .scalar;
            const last: usize = df.ndim - 1;
            const elem_bytes = df.dtype.byteSize();
            if (uf.shape[last] <= 0 or starts[last] < 0) break :blk .scalar;
            const inner_bytes = op_contract.checkedMulU64(@intCast(uf.shape[last]), elem_bytes) catch break :blk .scalar;
            const start_last_bytes = op_contract.checkedMulU64(@intCast(starts[last]), elem_bytes) catch break :blk .scalar;
            if (inner_bytes < 16 or (inner_bytes & 15) != 0 or (start_last_bytes & 15) != 0) break :blk .scalar;
            if (std.math.cast(i32, start_last_bytes >> 4) == null) break :blk .scalar;
            for (0..last) |d| {
                const us = uf.strides[d];
                const ds = df.strides[d];
                if (us < 0 or ds < 0) break :blk .scalar;
                const usb = std.math.mul(i64, us, @as(i64, @intCast(elem_bytes))) catch break :blk .scalar;
                const dsb = std.math.mul(i64, ds, @as(i64, @intCast(elem_bytes))) catch break :blk .scalar;
                if ((usb & 15) != 0 or (dsb & 15) != 0) break :blk .scalar;
            }
            break :blk .vec16;
        },
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchSliceUpdateMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    dst: Tensor,
    update: Tensor,
    v: op_contract.Validated(SliceUpdateRoute, SliceUpdateDims),
    caller: MathCaller,
) Error!void {
    if (v.dims.total == 0) return;
    const ticket = v.ticket();
    switch (v.route) {
        .vec16 => {
            const params_v: QsSliceUpdateParams = .{
                .total = v.dims.total,
                .ndim = v.dims.ndim,
                .inner_len = v.dims.inner_v,
                .outer_rows = v.dims.outer_rows,
                .upd_shape = update.shape,
                .starts = v.dims.starts_v,
                .upd_strides = v.dims.upd_st_v,
                .dst_strides = v.dims.dst_st_v,
            };
            const pso_v = try getGroupOpsLayoutPso(dev, cache, "qs_slice_update_vec16", caller);
            try enc.bindPipeline(ticket, pso_v);
            try enc.setTensorReadOnly(update, 0);
            try enc.setTensor(dst, 1);
            try enc.setValue(QsSliceUpdateParams, &params_v, 2);
            const tg_x = @min(v.dims.inner_v, 256);
            const tg_y = @min(v.dims.outer_rows, 256 / tg_x);
            try enc.launchThreads(ticket, .{ v.dims.inner_v, v.dims.outer_rows, 1 }, .{ tg_x, tg_y, 1 });
        },
        .scalar => {
            const fn_name: [:0]const u8 = switch (dst.dtype.byteSize()) {
                1 => "qs_slice_update_u8",
                2 => "qs_slice_update_u16",
                4 => "qs_slice_update_u32",
                else => unreachable,
            };
            const params: QsSliceUpdateParams = .{
                .total = v.dims.total,
                .ndim = v.dims.ndim,
                .inner_len = 0,
                .outer_rows = 0,
                .upd_shape = update.shape,
                .starts = v.dims.starts_arr,
                .upd_strides = update.strides,
                .dst_strides = dst.strides,
            };
            const pso = try getGroupOpsLayoutPso(dev, cache, fn_name, caller);
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(update, 0);
            try enc.setTensor(dst, 1);
            try enc.setValue(QsSliceUpdateParams, &params, 2);
            try enc.launchThreads(ticket, .{ v.dims.total, 1, 1 }, .{ @min(v.dims.total, 256), 1, 1 });
        },
    }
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
    return sliceUpdateWithCaller(dev, cache, enc, dst, update, starts, .native);
}

fn sliceUpdateWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    dst: Tensor,
    update: Tensor,
    starts: []const i32,
    caller: MathCaller,
) Error!void {
    const r = try sliceUpdateRoute(dev, dst, update, starts);
    const facts: op_contract.Facts(SliceUpdateArg) = .init(.{
        .dst = dst.facts(),
        .update = update.facts(),
    });
    const scalars: SliceUpdateScalars = .{ .starts = starts, .route = r };
    const v = try op_contract.validate(&slice_update_contract, r, &facts, scalars);
    switch (v.route) {
        .vec16, .scalar => try dispatchSliceUpdateMetal(dev, cache, enc, dst, update, v, caller),
    }
}

pub const SliceUpdateInplaceRoute = enum(u8) {
    kv_append = 0,
    generic = 1,
};

pub const SliceUpdateInplaceDims = struct {
    step: u32,
};

fn sliceUpdateInplaceDims(
    facts: *const op_contract.Facts(SliceUpdateArg),
    starts: []const i32,
) op_contract.Error!op_contract.Need(SliceUpdateArg, SliceUpdateInplaceDims) {
    const df = facts.get(.dst) orelse return error.InvalidShape;
    const uf = facts.get(.update) orelse return error.InvalidShape;
    if (uf.ndim != df.ndim or starts.len != df.ndim) return error.InvalidShape;
    for (0..df.ndim) |d| {
        if (starts[d] < 0 or uf.shape[d] < 0) return error.InvalidShape;
        const end_d = std.math.add(i64, @as(i64, starts[d]), @as(i64, uf.shape[d])) catch return error.InvalidShape;
        if (end_d > @as(i64, df.shape[d])) return error.InvalidShape;
    }
    const step: u32 = if (starts.len == 4) @intCast(starts[2]) else 0;
    return .{
        .dims = .{ .step = step },
        .elems = .init(.{
            .dst = try op_contract.checkedElemCount(df),
            .update = try op_contract.checkedElemCount(uf),
        }),
    };
}

pub const slice_update_inplace_contract: op_contract.OpContract(
    SliceUpdateArg,
    SliceUpdateInplaceRoute,
    []const i32,
    SliceUpdateInplaceDims,
) = .{
    .args = .init(.{
        .dst = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.range(1, op_contract.MAX_DIMS),
            .dtypes = DTYPE_124_BYTES,
            .dtype_as = null,
            .layout = .init(.{ .kv_append = .inner_unit, .generic = .strided }),
            .extent = .exact,
            .in_place_with = null,
        },
        .update = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.range(1, op_contract.MAX_DIMS),
            .dtypes = DTYPE_124_BYTES,
            .dtype_as = @intFromEnum(SliceUpdateArg.dst),
            .layout = .init(.{ .kv_append = .inner_unit, .generic = .strided }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .kv_append = &.{"qs_kv_append_bf16"},
        .generic = &.{ "qs_slice_update_vec16", "qs_slice_update_u8", "qs_slice_update_u16", "qs_slice_update_u32" },
    }),
    .dims = sliceUpdateInplaceDims,
};

fn sliceUpdateInplaceRoute(dev: Device, dst: Tensor, update: Tensor, starts: []const i32) Error!SliceUpdateInplaceRoute {
    return switch (dev.vt.kind) {
        .metal => blk: {
            if (!DTYPE_124_BYTES.contains(dst.dtype)) return Error.InvalidDType;
            const df = dst.facts();
            const uf = update.facts();
            const dl = op_contract.layoutOf(df) catch break :blk .generic;
            const ul = op_contract.layoutOf(uf) catch break :blk .generic;
            if (dst.dtype == .bfloat16 and update.dtype == .bfloat16 and
                dst.ndim == 4 and update.ndim == 4 and starts.len == 4 and
                starts[0] == 0 and starts[1] == 0 and starts[2] >= 0 and starts[3] == 0 and
                dst.shape[0] == update.shape[0] and dst.shape[1] == update.shape[1] and dst.shape[3] == update.shape[3] and
                dl.satisfies(.inner_unit) and ul.satisfies(.inner_unit))
            {
                break :blk .kv_append;
            }
            break :blk .generic;
        },
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchSliceUpdateInplaceKv(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    dst: Tensor,
    update: Tensor,
    v: op_contract.Validated(SliceUpdateInplaceRoute, SliceUpdateInplaceDims),
    caller: MathCaller,
) Error!void {
    return kvAppendBf16WithCaller(dev, cache, enc, update, dst, v.dims.step, caller);
}

fn dispatchSliceUpdateInplaceGeneric(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    dst: Tensor,
    update: Tensor,
    starts: []const i32,
    _: op_contract.Validated(SliceUpdateInplaceRoute, SliceUpdateInplaceDims),
    caller: MathCaller,
) Error!void {
    return sliceUpdateWithCaller(dev, cache, enc, dst, update, starts, caller);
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
    return sliceUpdateInplaceWithCaller(dev, cache, enc, dst, update, starts, .native);
}

fn sliceUpdateInplaceWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    dst: Tensor,
    update: Tensor,
    starts: []const i32,
    caller: MathCaller,
) Error!void {
    const r = try sliceUpdateInplaceRoute(dev, dst, update, starts);
    const facts: op_contract.Facts(SliceUpdateArg) = .init(.{
        .dst = dst.facts(),
        .update = update.facts(),
    });
    const v = try op_contract.validate(&slice_update_inplace_contract, r, &facts, starts);
    switch (v.route) {
        .kv_append => try dispatchSliceUpdateInplaceKv(dev, cache, enc, dst, update, v, caller),
        .generic => try dispatchSliceUpdateInplaceGeneric(dev, cache, enc, dst, update, starts, v, caller),
    }
}

pub const KvAppendArg = enum(u8) {
    src = 0,
    dst = 1,
};

pub const KvAppendDims = struct {
    B: u32,
    HKV: u32,
    S_new: u32,
    D: u32,
    step: u32,
    bh_total: u32,
    total_rows: u32,
    src_sb: u64,
    src_sh: u64,
    src_ss: u64,
    dst_sb: u64,
    dst_sh: u64,
    dst_ss: u64,
};

fn computeKvAppendSingleDims(sf: op_contract.ArgFacts, df: op_contract.ArgFacts, step: u32) op_contract.Error!KvAppendDims {
    const B = try op_contract.checkedDimU32(sf.shape[0]);
    const HKV = try op_contract.checkedDimU32(sf.shape[1]);
    const S_new = try op_contract.checkedDimU32(sf.shape[2]);
    const D = try op_contract.checkedDimU32(sf.shape[3]);
    const Cap = try op_contract.checkedDimU32(df.shape[2]);
    if (df.shape[0] != sf.shape[0] or df.shape[1] != sf.shape[1] or df.shape[3] != sf.shape[3]) {
        return error.InvalidShape;
    }
    if (step > Cap or S_new > Cap - step) return error.InvalidShape;
    const bh_total = try op_contract.checkedMulU64(B, HKV);
    if (bh_total > op_contract.index_limit) return error.InvalidShape;
    const total_rows = try op_contract.checkedMulU64(bh_total, S_new);
    if (total_rows > op_contract.index_limit) return error.InvalidShape;
    return .{
        .B = B,
        .HKV = HKV,
        .S_new = S_new,
        .D = D,
        .step = step,
        .bh_total = @intCast(bh_total),
        .total_rows = @intCast(total_rows),
        .src_sb = @intCast(sf.strides[0]),
        .src_sh = @intCast(sf.strides[1]),
        .src_ss = @intCast(sf.strides[2]),
        .dst_sb = @intCast(df.strides[0]),
        .dst_sh = @intCast(df.strides[1]),
        .dst_ss = @intCast(df.strides[2]),
    };
}

fn kvAppendDims(
    facts: *const op_contract.Facts(KvAppendArg),
    step: u32,
) op_contract.Error!op_contract.Need(KvAppendArg, KvAppendDims) {
    const sf = facts.get(.src) orelse return error.InvalidShape;
    const df = facts.get(.dst) orelse return error.InvalidShape;
    const d = try computeKvAppendSingleDims(sf, df, step);
    return .{
        .dims = d,
        .elems = .init(.{
            .src = try op_contract.checkedElemCount(sf),
            .dst = try op_contract.checkedElemCount(df),
        }),
    };
}

pub const kv_append_bf16_contract: op_contract.OpContract(
    KvAppendArg,
    OpsMetalRoute,
    u32,
    KvAppendDims,
) = .{
    .args = .init(.{
        .src = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
        .dst = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(KvAppendArg.src),
            .layout = .init(.{ .metal = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{"qs_kv_append_bf16"},
    }),
    .dims = kvAppendDims,
};

fn dispatchKvAppendMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    v: op_contract.Validated(OpsMetalRoute, KvAppendDims),
    caller: MathCaller,
) Error!void {
    if (v.dims.B == 0 or v.dims.HKV == 0 or v.dims.S_new == 0 or v.dims.D == 0) return;
    const params: QsKvAppendParams = .{
        .B = v.dims.B,
        .HKV = v.dims.HKV,
        .S_new = v.dims.S_new,
        .D = v.dims.D,
        .step = v.dims.step,
        .src_sb = v.dims.src_sb,
        .src_sh = v.dims.src_sh,
        .src_ss = v.dims.src_ss,
        .dst_sb = v.dims.dst_sb,
        .dst_sh = v.dims.dst_sh,
        .dst_ss = v.dims.dst_ss,
    };
    const pso = try getGroupOpsLayoutPso(dev, cache, kv_append_bf16_contract.kernels.get(v.route)[0], caller);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsKvAppendParams, &params, 2);

    const d_vecs = ceilDiv(v.dims.D, 8);
    const tg_x = @min(d_vecs, 256);
    const tg_y = @min(v.dims.S_new, 256 / tg_x);
    try enc.launchThreads(ticket, .{ d_vecs, v.dims.S_new, v.dims.bh_total }, .{ tg_x, tg_y, 1 });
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
    return kvAppendBf16WithCaller(dev, cache, enc, src, dst, step, .native);
}

fn kvAppendBf16WithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    step: u32,
    caller: MathCaller,
) Error!void {
    const r = try opsMetalRoute(dev);
    const facts: op_contract.Facts(KvAppendArg) = .init(.{
        .src = src.facts(),
        .dst = dst.facts(),
    });
    const v = try op_contract.validate(&kv_append_bf16_contract, r, &facts, step);
    switch (v.route) {
        .metal => try dispatchKvAppendMetal(dev, cache, enc, src, dst, v, caller),
    }
}

pub const KvAppendPairArg = enum(u8) {
    k_src = 0,
    v_src = 1,
    k_dst = 2,
    v_dst = 3,
};

pub const KvAppendPairRoute = enum(u8) {
    fused = 0,
    split = 1,
};

pub const KvAppendPairDims = struct {
    k: KvAppendDims,
    v: KvAppendDims,
};

fn kvAppendPairDims(
    facts: *const op_contract.Facts(KvAppendPairArg),
    step: u32,
) op_contract.Error!op_contract.Need(KvAppendPairArg, KvAppendPairDims) {
    const ks = facts.get(.k_src) orelse return error.InvalidShape;
    const vs = facts.get(.v_src) orelse return error.InvalidShape;
    const kd = facts.get(.k_dst) orelse return error.InvalidShape;
    const vd = facts.get(.v_dst) orelse return error.InvalidShape;
    const k_dims = try computeKvAppendSingleDims(ks, kd, step);
    const v_dims = try computeKvAppendSingleDims(vs, vd, step);
    return .{
        .dims = .{ .k = k_dims, .v = v_dims },
        .elems = .init(.{
            .k_src = try op_contract.checkedElemCount(ks),
            .v_src = try op_contract.checkedElemCount(vs),
            .k_dst = try op_contract.checkedElemCount(kd),
            .v_dst = try op_contract.checkedElemCount(vd),
        }),
    };
}

const KV_PAIR_INNER_UNIT = op_contract.LayoutCap(KvAppendPairRoute).init(.{
    .fused = .inner_unit,
    .split = .inner_unit,
});

pub const kv_append_pair_contract: op_contract.OpContract(
    KvAppendPairArg,
    KvAppendPairRoute,
    u32,
    KvAppendPairDims,
) = .{
    .args = .init(.{
        .k_src = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = KV_PAIR_INNER_UNIT,
            .extent = .exact,
            .in_place_with = null,
        },
        .v_src = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(KvAppendPairArg.k_src),
            .layout = KV_PAIR_INNER_UNIT,
            .extent = .exact,
            .in_place_with = null,
        },
        .k_dst = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(KvAppendPairArg.k_src),
            .layout = KV_PAIR_INNER_UNIT,
            .extent = .exact,
            .in_place_with = null,
        },
        .v_dst = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(KvAppendPairArg.k_src),
            .layout = KV_PAIR_INNER_UNIT,
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .fused = &.{"qs_kv_append_pair_bf16"},
        .split = &.{"qs_kv_append_bf16"},
    }),
    .dims = kvAppendPairDims,
};

fn kvAppendPairRoute(dev: Device, k_src: Tensor, v_src: Tensor, k_dst: Tensor, v_dst: Tensor) Error!KvAppendPairRoute {
    return switch (dev.vt.kind) {
        .metal => blk: {
            if (k_src.ndim == 4 and v_src.ndim == 4 and k_dst.ndim == 4 and v_dst.ndim == 4 and
                std.mem.eql(i32, k_src.shape[0..4], v_src.shape[0..4]) and
                std.mem.eql(i32, k_dst.shape[0..4], v_dst.shape[0..4]) and
                std.mem.eql(i64, k_src.strides[0..4], v_src.strides[0..4]) and
                std.mem.eql(i64, k_dst.strides[0..4], v_dst.strides[0..4]))
            {
                break :blk .fused;
            }
            break :blk .split;
        },
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchKvAppendPairFused(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    k_src: Tensor,
    v_src: Tensor,
    k_dst: Tensor,
    v_dst: Tensor,
    v: op_contract.Validated(KvAppendPairRoute, KvAppendPairDims),
) Error!void {
    const kd = v.dims.k;
    if (kd.B == 0 or kd.HKV == 0 or kd.S_new == 0 or kd.D == 0) return;
    const params: QsKvAppendParams = .{
        .B = kd.B,
        .HKV = kd.HKV,
        .S_new = kd.S_new,
        .D = kd.D,
        .step = kd.step,
        .src_sb = kd.src_sb,
        .src_sh = kd.src_sh,
        .src_ss = kd.src_ss,
        .dst_sb = kd.dst_sb,
        .dst_sh = kd.dst_sh,
        .dst_ss = kd.dst_ss,
    };
    const pso = try getGroupOpsLayoutPso(dev, cache, "qs_kv_append_pair_bf16", .native);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(k_src, 0);
    try enc.setTensorReadOnly(v_src, 1);
    try enc.setTensor(k_dst, 2);
    try enc.setTensor(v_dst, 3);
    try enc.setValue(QsKvAppendParams, &params, 4);

    const d_vecs = ceilDiv(kd.D, 8);
    const tg_x = @min(d_vecs, 256);
    const tg_y = @min(kd.total_rows, 256 / tg_x);
    try enc.launchThreads(ticket, .{ d_vecs, kd.total_rows, 1 }, .{ tg_x, tg_y, 1 });
}

fn dispatchKvAppendPairSplit(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    k_src: Tensor,
    v_src: Tensor,
    k_dst: Tensor,
    v_dst: Tensor,
    v: op_contract.Validated(KvAppendPairRoute, KvAppendPairDims),
) Error!void {
    const ticket = v.ticket();
    const pairs = .{
        .{ k_src, k_dst, v.dims.k },
        .{ v_src, v_dst, v.dims.v },
    };
    inline for (pairs) |pair| {
        const src_t = pair[0];
        const dst_t = pair[1];
        const d = pair[2];
        if (d.B > 0 and d.HKV > 0 and d.S_new > 0 and d.D > 0) {
            const params: QsKvAppendParams = .{
                .B = d.B,
                .HKV = d.HKV,
                .S_new = d.S_new,
                .D = d.D,
                .step = d.step,
                .src_sb = d.src_sb,
                .src_sh = d.src_sh,
                .src_ss = d.src_ss,
                .dst_sb = d.dst_sb,
                .dst_sh = d.dst_sh,
                .dst_ss = d.dst_ss,
            };
            const pso = try getGroupOpsLayoutPso(dev, cache, "qs_kv_append_bf16", .native);
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(src_t, 0);
            try enc.setTensor(dst_t, 1);
            try enc.setValue(QsKvAppendParams, &params, 2);
            const d_vecs = ceilDiv(d.D, 8);
            const tg_x = @min(d_vecs, 256);
            const tg_y = @min(d.S_new, 256 / tg_x);
            try enc.launchThreads(ticket, .{ d_vecs, d.S_new, d.bh_total }, .{ tg_x, tg_y, 1 });
        }
    }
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
    const r = try kvAppendPairRoute(dev, k_src, v_src, k_dst, v_dst);
    const facts: op_contract.Facts(KvAppendPairArg) = .init(.{
        .k_src = k_src.facts(),
        .v_src = v_src.facts(),
        .k_dst = k_dst.facts(),
        .v_dst = v_dst.facts(),
    });
    const v = try op_contract.validate(&kv_append_pair_contract, r, &facts, step);
    switch (v.route) {
        .fused => try dispatchKvAppendPairFused(dev, cache, enc, k_src, v_src, k_dst, v_dst, v),
        .split => try dispatchKvAppendPairSplit(dev, cache, enc, k_src, v_src, k_dst, v_dst, v),
    }
}

test "ops: every dispatched kernel literal matches quickgroup-ops or quickgroup-nax entries" {
    const kg_nax = @import("quickgroup_nax");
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

/// `mlx_*` ABI entrypoints (#919): identical validation and routing to the native `ops.*`
/// functions above, binding Metal pipelines with `caller = .mlx_abi` (`.mlx_stock` via
/// `types.resolveMode`). Native `ops.*` callers stay on `.native`.
pub const mlx_abi = struct {
    pub fn embedTakeTile(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        table: Tensor,
        ids: Tensor,
        out: Tensor,
        tile_copies: u32,
    ) Error!void {
        return embedTakeTileWithCaller(dev, cache, enc, table, ids, out, tile_copies, .mlx_abi);
    }
    pub fn takeAxisVec16Bf16(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        table: Tensor,
        ids: Tensor,
        out: Tensor,
    ) Error!void {
        return takeAxisVec16Bf16WithCaller(dev, cache, enc, table, ids, out, .mlx_abi);
    }
    pub fn embedTake(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        table: Tensor,
        ids: Tensor,
        out: Tensor,
    ) Error!void {
        return embedTakeWithCaller(dev, cache, enc, table, ids, out, .mlx_abi);
    }
    pub fn bf16DotProductMlx(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        a: Tensor,
        b: Tensor,
        out: Tensor,
        K: u32,
    ) Error!void {
        return bf16DotProductMlxWithCaller(dev, cache, enc, a, b, out, K, .mlx_abi);
    }
    pub fn gemvWideBatchedMlx(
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
        return gemvWideBatchedMlxWithCaller(dev, cache, enc, a, b, out, batch, M, N, K, a_ld, b_ld, a_batch_stride, b_batch_stride, out_batch_stride, .mlx_abi);
    }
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
        return bf16GemvMlxWithCaller(dev, cache, enc, mat, vec, out, batch, in_vec_size, out_vec_size, mat_ld, vec_batch_stride, mat_batch_stride, out_batch_stride, transpose_mat, .mlx_abi);
    }
    pub fn matmul(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        a: Tensor,
        b: Tensor,
        out: Tensor,
        transpose_b: bool,
        order: MathOrder,
    ) Error!void {
        return matmulWithCaller(dev, cache, enc, a, b, out, transpose_b, order, .mlx_abi);
    }
    pub fn concatAxis(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        inputs: []const Tensor,
        out: Tensor,
        axis: usize,
    ) Error!void {
        return concatAxisWithCaller(dev, cache, enc, inputs, out, axis, .mlx_abi);
    }
    pub fn elemwiseBf16(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        a: Tensor,
        b: Tensor,
        out: Tensor,
        op: ElemwiseBf16Op,
    ) Error!void {
        return elemwiseBf16WithCaller(dev, cache, enc, a, b, out, op, .mlx_abi);
    }
    pub fn fillU32(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        out: Tensor,
        value: u32,
    ) Error!void {
        return fillU32WithCaller(dev, cache, enc, out, value, .mlx_abi);
    }
    pub fn fillAny(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        out: Tensor,
        value: f32,
    ) Error!void {
        return fillAnyWithCaller(dev, cache, enc, out, value, .mlx_abi);
    }
    pub fn cast(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        src: Tensor,
        dst: Tensor,
    ) Error!void {
        return castWithCaller(dev, cache, enc, src, dst, .mlx_abi);
    }
    pub fn copyStrided(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        src: Tensor,
        dst: Tensor,
    ) Error!void {
        return copyStridedWithCaller(dev, cache, enc, src, dst, .mlx_abi);
    }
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
        order: MathOrder,
    ) Error!void {
        return sdpaWithCaller(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset, order, .mlx_abi);
    }
    pub fn sdpaMlxBf16(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        kernel: SdpaMlxBf16Kernel,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        scratch: [3]?Tensor,
        out: Tensor,
        scale: f32,
        is_causal: bool,
        order: MathOrder,
    ) Error!void {
        return sdpaMlxBf16WithCaller(dev, cache, enc, kernel, q, k, v, scratch, out, null, .{ 0, 0, 0 }, null, scale, is_causal, -1, 0, 0, order, .mlx_abi);
    }
    pub fn sdpaMlxBf16Masked(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        kernel: SdpaMlxBf16Kernel,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        scratch: [3]?Tensor,
        out: Tensor,
        mask: Tensor,
        mask_strides: [3]i64,
        scale: f32,
        is_causal: bool,
        order: MathOrder,
    ) Error!void {
        return sdpaMlxBf16WithCaller(dev, cache, enc, kernel, q, k, v, scratch, out, mask, mask_strides, null, scale, is_causal, -1, 0, 0, order, .mlx_abi);
    }
    pub fn sdpaMlxBf16FullNaxStock(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        out: Tensor,
        mask_opt: ?Tensor,
        mask_strides: [3]i64,
        sinks_opt: ?Tensor,
        scale: f32,
        is_causal: bool,
        window_size: i32,
    ) Error!void {
        return sdpaMlxBf16WithCaller(dev, cache, enc, .full_nax_stock, q, k, v, .{ null, null, null }, out, mask_opt, mask_strides, sinks_opt, scale, is_causal, window_size, 0, 0, .mlx, .mlx_abi);
    }
    pub fn sdpaMlxBf16FullNaxStockWithBacking(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        out: Tensor,
        mask_opt: ?Tensor,
        mask_strides: [3]i64,
        sinks_opt: ?Tensor,
        scale: f32,
        is_causal: bool,
        window_size: i32,
        k_avail_bytes: u64,
        v_avail_bytes: u64,
    ) Error!void {
        return sdpaMlxBf16WithCaller(dev, cache, enc, .full_nax_stock, q, k, v, .{ null, null, null }, out, mask_opt, mask_strides, sinks_opt, scale, is_causal, window_size, k_avail_bytes, v_avail_bytes, .mlx, .mlx_abi);
    }
    pub fn sdpaVectorMaskedBf16(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        mask_opt: ?Tensor,
        sinks_opt: ?Tensor,
        out: Tensor,
        scale: f32,
        mp: SdpaVectorMaskParams,
    ) Error!void {
        return sdpaVectorMaskedBf16WithCaller(dev, cache, enc, q, k, v, mask_opt, sinks_opt, out, scale, mp, .mlx_abi);
    }
    pub fn sdpaVectorMasked2PassBf16(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        mask_opt: ?Tensor,
        sinks_opt: ?Tensor,
        partial_o: Tensor,
        partial_m: Tensor,
        partial_l: Tensor,
        out: Tensor,
        scale: f32,
        blocks: u32,
        mp: SdpaVectorMaskParams,
    ) Error!void {
        return sdpaVectorMasked2PassBf16WithCaller(dev, cache, enc, q, k, v, mask_opt, sinks_opt, partial_o, partial_m, partial_l, out, scale, blocks, mp, .mlx_abi);
    }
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
        order: MathOrder,
    ) Error!void {
        return ropeWithCaller(dev, cache, enc, x, out, dims, traditional, base, scale, offset, order, .mlx_abi);
    }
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
        order: MathOrder,
    ) Error!void {
        return ropeDynamicWithCaller(dev, cache, enc, x, offsets, out, dims, traditional, base, scale, order, .mlx_abi);
    }
    pub fn reduceAxisWithScratch(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        src: Tensor,
        dst: Tensor,
        axis: usize,
        op: ReduceOp,
        scratch_opt: ?Tensor,
        order: MathOrder,
    ) Error!void {
        return reduceAxisWithScratchWithCaller(dev, cache, enc, src, dst, axis, op, scratch_opt, order, .mlx_abi);
    }
    pub fn logsumexpLastDim(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        src: Tensor,
        dst: Tensor,
    ) Error!void {
        return logsumexpLastDimWithCaller(dev, cache, enc, src, dst, .mlx_abi);
    }
    pub fn reduceRowLooped3d(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        src: Tensor,
        dst: Tensor,
    ) Error!void {
        return reduceRowLooped3dWithCaller(dev, cache, enc, src, dst, .mlx_abi);
    }
    pub fn argmaxAxisWithScratch(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        src: Tensor,
        dst: Tensor,
        axis: usize,
        scratch_opt: ?Tensor,
    ) Error!void {
        _ = scratch_opt;
        return argReduceAxisWithCaller(dev, cache, enc, src, dst, axis, true, .mlx_abi);
    }
    pub fn argmaxAxis(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        src: Tensor,
        dst: Tensor,
        axis: usize,
    ) Error!void {
        return argReduceAxisWithCaller(dev, cache, enc, src, dst, axis, true, .mlx_abi);
    }
    pub fn argminAxis(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        src: Tensor,
        dst: Tensor,
        axis: usize,
    ) Error!void {
        return argReduceAxisWithCaller(dev, cache, enc, src, dst, axis, false, .mlx_abi);
    }
    pub fn softmaxAxisPrecise(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        src: Tensor,
        dst: Tensor,
        axis: usize,
        precise: bool,
        order: MathOrder,
    ) Error!void {
        return softmaxAxisPreciseWithCaller(dev, cache, enc, src, dst, axis, precise, order, .mlx_abi);
    }
    pub fn sliceUpdate(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        dst: Tensor,
        update: Tensor,
        starts: []const i32,
    ) Error!void {
        return sliceUpdateWithCaller(dev, cache, enc, dst, update, starts, .mlx_abi);
    }
    pub fn sliceUpdateInplace(
        dev: Device,
        cache: *PipelineCache,
        enc: *Encoder,
        dst: Tensor,
        update: Tensor,
        starts: []const i32,
    ) Error!void {
        return sliceUpdateInplaceWithCaller(dev, cache, enc, dst, update, starts, .mlx_abi);
    }
    pub fn getNaxOpPsoForTest(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, order: MathOrder) Error!Pipeline {
        if (comptime !@import("builtin").is_test) @compileError("getNaxOpPsoForTest is test-only");
        return getNaxOpPso(dev, cache, fn_name_z, order, .mlx_abi);
    }
};
