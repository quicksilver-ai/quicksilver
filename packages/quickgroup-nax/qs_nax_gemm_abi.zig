// SPDX-License-Identifier: Apache-2.0
//! Single-owner host/device launch ABI for `quickgroup-nax` BF16 GEMM kernels
//! (`qs_mlx_nax_gemm.metal`, `qs_mlx_nax_gemm_thin.metal`, `qs_mlx_nax_splitk_accum.metal`, #519 D1).

const kernel_abi = @import("quickgroup_common_header").kernel_abi;
const op_contract = @import("op_contract");

pub const QsMlxGemmParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    M: i32,
    N: i32,
    K: i32,

    lda: i32,
    ldb: i32,
    ldd: i32,

    tiles_n: i32,
    tiles_m: i32,

    batch_stride_a: i64 = 0,
    batch_stride_b: i64 = 0,
    batch_stride_d: i64 = 0,

    swizzle_log: i32,
    gemm_k_iterations_aligned: i32,

    batch_ndim: i32 = 0,
    _pad: i32 = 0,
};

pub const QsMlxSplitKParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    M: i32,
    N: i32,
    K: i32,

    lda: i32,
    ldb: i32,
    ldc: i32,

    tiles_n: i32,
    tiles_m: i32,

    split_k_partitions: i32,
    split_k_partition_stride: i32,
    split_k_partition_size: i32,

    swizzle_log: i32,
    gemm_k_iterations_aligned: i32,
    _pad: i32 = 0,
};

pub const QsMlxSplitKAccumParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    k_partitions: i32,
    partition_stride: i32,
    ldd: i32,
    M: i32,
};

pub const PARAMS_TYPES = .{
    QsMlxGemmParams,
    QsMlxSplitKParams,
    QsMlxSplitKAccumParams,
};

/// Generated MSL inside `namespace qs_mlx_steel` (`qs_mlx_nax_gemm.metal`).
pub const COMMON_MSL_HEADER: []const u8 =
    "// Generated from packages/quickgroup-nax/qs_nax_gemm_abi.zig (#519 D1)\n" ++
    kernel_abi.mslStruct(QsMlxGemmParams) ++ "\n" ++
    kernel_abi.mslStruct(QsMlxSplitKParams);

/// Generated MSL at global scope for `qs_mlx_nax_gemm_thin.metal`.
pub const THIN_MSL_HEADER: []const u8 =
    "// Generated from packages/quickgroup-nax/qs_nax_gemm_abi.zig (#519 D1)\n" ++
    kernel_abi.mslStruct(QsMlxGemmParams);

/// Generated MSL for `qs_mlx_nax_splitk_accum.metal`.
pub const SPLITK_ACCUM_MSL_HEADER: []const u8 =
    "// Generated from packages/quickgroup-nax/qs_nax_gemm_abi.zig (#519 D1)\n" ++
    kernel_abi.mslStruct(QsMlxSplitKAccumParams);
