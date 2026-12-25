// SPDX-License-Identifier: Apache-2.0
//! Single-owner Zig launch ABI leaf for `quickgroup-ops` (`#519` KA-2 / D1).
//!
//! Owns all 22 `quickgroup-ops` parameter `extern struct`s (plus re-exports cross-group
//! `QsGemmParams` from `quickgroup_common_header.shared_abi`), `ReduceOp`, `ElemOp`,
//! `TG_WIDTH` (256), and `SwigluOaiParams` for `qs_mlx_compiled_extra.metal`.

const common_header = @import("quickgroup_common_header");
const kernel_abi = common_header.kernel_abi;

/// Shared exact-256 threadgroup width for `qs_ops_norm_reduce` and `qs_ops_matmul`.
pub const TG_WIDTH: u32 = 256;

/// Single-owner cross-group GEMM params shared with `quickgroup-nax` (`qs_nax_ops.metal`).
pub const QsGemmParams = common_header.shared_abi.QsGemmParams;

pub const ReduceOp = enum(u32) {
    sum = 0,
    mean = 1,
    max = 2,
    min = 3,
    logsumexp = 4,
    all = 5,
    any = 6,
};

pub const ElemOp = enum(u32) {
    add = 0,
    mul = 1,
    silu_mul = 2,
    sub = 3,
    div = 4,
};

pub const QsEmbedParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    M: u32,
    H: u32,
    V: u32,
    tile_copies: u32,
};

pub const QsTakeAxisVec16Params = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    M: u32,
    inner_v16: u32,
    V: u32,
    idx_is_u32: u32,
};

pub const QsRmsNormParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    M: u32,
    H: u32,
    eps: f32,
    has_weight: u32,
};

pub const QsMlxDotParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    K: i32,
    _pad: i32 = 0,
};

pub const QsMlxGemvWideParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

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

pub const QsMlxGemvParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    in_vec_size: i32,
    out_vec_size: i32,
    mat_ld: i32,
    _pad: i32 = 0,
    vec_batch_stride: i64 = 0,
    mat_batch_stride: i64 = 0,
    out_batch_stride: i64 = 0,
};

pub const QsSliceCopyParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    B: u32,
    Q: u32,
    q_start: u32,
    E_d: u32,
    H: u32,
    _pad: u32 = 0,
};

pub const QsConcatParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    outer: u32,
    a_dim: u32,
    b_dim: u32,
    inner: u32,
};

pub const QsElemParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    count: u32,
    op: u32,
    val_f: f32,
    val_u: u32,
};

pub const QsTileParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    outer: u32,
    inner: u32,
    reps: u32,
    _pad: u32,
};

pub const QsStridedCopyParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    total: u32,
    ndim: u32,
    shape: [8]i32,
    strides: [8]i64,
};

pub const QsSdpaParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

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

pub const QsRopeParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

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

pub const QsReduceParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    outer: u32,
    reduce_len: u32,
    inner: u32,
    op: u32,
};

pub const QsSliceUpdateParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    total: u32,
    ndim: u32,
    inner_len: u32,
    outer_rows: u32,
    upd_shape: [8]i32,
    starts: [8]i32,
    upd_strides: [8]i64,
    dst_strides: [8]i64,
};

pub const QsKvAppendParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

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

pub const QsConcatPlaceParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    outer: u32,
    src_dim: u32,
    dst_dim: u32,
    dst_off: u32,
    inner: u32,
    _pad: u32 = 0,
};

pub const QsCopyStrided2dParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    rows: u32,
    cols_v4: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    src_row_stride: i64,
};

pub const QsTransposeTiledU16Params = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    B: u32,
    R: u32,
    C: u32,
    _pad0: u32 = 0,
    stride_b: i64,
    stride_c: i64,
};

pub const QsCopyStrided2dGenParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    rows: u32,
    cols: u32,
    stride0: i64,
    stride1: i64,
};

pub const QsCopyStrided3dGenParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    d0: u32,
    d1: u32,
    d2: u32,
    _pad0: u32 = 0,
    stride0: i64,
    stride1: i64,
    stride2: i64,
};

pub const QsBcastElemParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    total: u32,
    ndim: u32,
    op: u32,
    _pad: u32,
    shape: [8]i32,
    a_strides: [8]i64,
    b_strides: [8]i64,
};

/// Single-owner inline scalar parameter block for `qs_mlx_compiled_extra.metal` (`SwigluOaiParams`).
pub const SwigluOaiParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    alpha_bits: u32 = 0,
    limit_bits: u32 = 0,
    neg_limit_bits: u32 = 0,
};

pub const PARAMS_TYPES = .{
    QsGemmParams,
    QsEmbedParams,
    QsTakeAxisVec16Params,
    QsRmsNormParams,
    QsMlxDotParams,
    QsMlxGemvWideParams,
    QsMlxGemvParams,
    QsSliceCopyParams,
    QsConcatParams,
    QsElemParams,
    QsTileParams,
    QsStridedCopyParams,
    QsSdpaParams,
    QsRopeParams,
    QsReduceParams,
    QsSliceUpdateParams,
    QsKvAppendParams,
    QsConcatPlaceParams,
    QsCopyStrided2dParams,
    QsTransposeTiledU16Params,
    QsCopyStrided2dGenParams,
    QsCopyStrided3dGenParams,
    QsBcastElemParams,
    SwigluOaiParams,
};

pub const HEADER_PATH: []const u8 = "packages/groups/ops/kernels/qs_ops_abi.h";
pub const HEADER_MARKER: []const u8 = "#include \"qs_ops_abi.h\"";

pub const PORTABLE_HEADER: []const u8 =
    "// SPDX-License-Identifier: Apache-2.0\n" ++
    "// Generated from packages/groups/ops/qs_ops_abi.zig (#519 D1). Do not edit by hand.\n" ++
    "#ifndef QS_OPS_ABI_H\n#define QS_OPS_ABI_H\n\n" ++
    kernel_abi.portableConst("QS_OPS_TG_WIDTH", TG_WIDTH) ++ "\n" ++
    kernel_abi.portableEnum("REDUCE_OP", ReduceOp) ++ "\n" ++
    kernel_abi.portableEnum("ELEM_OP", ElemOp) ++ "\n" ++
    kernel_abi.portableStruct(QsGemmParams) ++ "\n" ++
    kernel_abi.portableStruct(QsEmbedParams) ++ "\n" ++
    kernel_abi.portableStruct(QsTakeAxisVec16Params) ++ "\n" ++
    kernel_abi.portableStruct(QsRmsNormParams) ++ "\n" ++
    kernel_abi.portableStruct(QsMlxDotParams) ++ "\n" ++
    kernel_abi.portableStruct(QsMlxGemvWideParams) ++ "\n" ++
    kernel_abi.portableStruct(QsMlxGemvParams) ++ "\n" ++
    kernel_abi.portableStruct(QsSliceCopyParams) ++ "\n" ++
    kernel_abi.portableStruct(QsConcatParams) ++ "\n" ++
    kernel_abi.portableStruct(QsElemParams) ++ "\n" ++
    kernel_abi.portableStruct(QsTileParams) ++ "\n" ++
    kernel_abi.portableStruct(QsStridedCopyParams) ++ "\n" ++
    kernel_abi.portableStruct(QsSdpaParams) ++ "\n" ++
    kernel_abi.portableStruct(QsRopeParams) ++ "\n" ++
    kernel_abi.portableStruct(QsReduceParams) ++ "\n" ++
    kernel_abi.portableStruct(QsSliceUpdateParams) ++ "\n" ++
    kernel_abi.portableStruct(QsKvAppendParams) ++ "\n" ++
    kernel_abi.portableStruct(QsConcatPlaceParams) ++ "\n" ++
    kernel_abi.portableStruct(QsCopyStrided2dParams) ++ "\n" ++
    kernel_abi.portableStruct(QsTransposeTiledU16Params) ++ "\n" ++
    kernel_abi.portableStruct(QsCopyStrided2dGenParams) ++ "\n" ++
    kernel_abi.portableStruct(QsCopyStrided3dGenParams) ++ "\n" ++
    kernel_abi.portableStruct(QsBcastElemParams) ++
    "\n#endif\n";

pub const SWIGLU_OAI_MSL_HEADER: []const u8 =
    "// Generated from packages/groups/ops/qs_ops_abi.zig (#519 D1)\n" ++
    kernel_abi.mslStruct(SwigluOaiParams);

pub const SWIGLU_OAI_MARKER: []const u8 =
    "// Captured target-dtype scalar bits for parameterized compiled binary chains.";

pub fn spliceSwigluOaiMsl(comptime flattened: []const u8) []const u8 {
    return common_header.insertAfterMarker(flattened, SWIGLU_OAI_MARKER, SWIGLU_OAI_MSL_HEADER);
}
