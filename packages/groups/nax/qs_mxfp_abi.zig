// SPDX-License-Identifier: Apache-2.0
//! Single-owner Zig launch ABI leaf for `packages/groups/nax/kernels/qs_mxfp.metal` (`#519` D1).
//!
//! Owns the dtype code enum and all four parameter `extern struct`s shared between
//! `src/mlx_mxfp.zig` and `packages/groups/nax/kernels/qs_mxfp.metal`. The MSL struct
//! definitions (`static_assert(sizeof(...))`) and `QS_MXFP_DTYPE_*` constants are
//! generated directly from these Zig definitions and spliced into `MXFP_MSL`.

const kernel_abi = @import("quickgroup_common_header").kernel_abi;

/// Single-owner float I/O dtype code shared by `src/mlx_mxfp.zig` and `qs_mxfp.metal`.
pub const QsMxfpDtype = enum(u32) {
    f32 = 0,
    bf16 = 1,
    f16 = 2,
};

pub const QsMxfpQmvParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    B: u32,
    M: u32,
    N: u32,
    K: u32,
    io_dtype: QsMxfpDtype,
    group_size: u32,
    has_global_scale: u32 = 0,
    _pad0: u32 = 0,
    x_batch_stride: u32 = 0,
    x_row_stride: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const QsMxfpQmmNaxParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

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
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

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
    io_dtype: QsMxfpDtype,
    has_global_scale: u32 = 0,
};

pub const QsGemmNtWidenParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    M: u32,
    N: u32,
    K: u32,
    kblk: u32 = 0,
    a_dtype: QsMxfpDtype,
    b_dtype: QsMxfpDtype,
    swizzle_log: u32 = 0,
    _pad0: u32 = 0,
};

/// Explicit params-struct manifest for this leaf (`#519` D1 / N3).
pub const PARAMS_TYPES = .{
    QsMxfpQmvParams,
    QsMxfpQmmNaxParams,
    QsMxfpGatherQmmParams,
    QsGemmNtWidenParams,
};

/// Generated MSL header spliced into `packages/groups/nax/kernels/qs_mxfp.metal`.
pub const MSL_HEADER: []const u8 =
    "// Generated from packages/groups/nax/qs_mxfp_abi.zig (#519 D1)\n" ++
    kernel_abi.mslEnum("MXFP_DTYPE", QsMxfpDtype) ++ "\n" ++
    kernel_abi.mslStruct(QsMxfpQmvParams) ++ "\n" ++
    kernel_abi.mslStruct(QsMxfpQmmNaxParams) ++ "\n" ++
    kernel_abi.mslStruct(QsMxfpGatherQmmParams) ++ "\n" ++
    kernel_abi.mslStruct(QsGemmNtWidenParams);
