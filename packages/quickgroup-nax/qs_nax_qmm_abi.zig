// SPDX-License-Identifier: Apache-2.0
//! Single-owner host/device launch ABI for `quickgroup-nax` QMM/QMV kernels
//! (`packages/quickgroup-nax/kernels/qs_mlx_nax_qmm.metal`, #519 D1).

const kernel_abi = @import("quickgroup_common_header").kernel_abi;
const op_contract = @import("op_contract");

pub const QsMlxQmmParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    K: i32,
    N: i32,
    M: i32,
    k_partition_size: i32 = 0,
    split_k_partition_stride: i64 = 0,
    swizzle_log: i32 = 0,
    tiles_n: i32 = 0,
};

pub const QsMlxQmmSplitKAccumParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    k_partitions: i32,
    ldd: i32,
    M: i32,
    _pad: i32 = 0,
    partition_stride: i64,
};

pub const QsMlxQuantizeRowsParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    K: i32,
    M: i32,
};

pub const QsMlxQmvParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    M: u32,
    N: u32,
    K: u32,
    vecs_per_tg: u32 = 0,
};

pub const QsMlxCopyParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    count: u64,
};

pub const PARAMS_TYPES = .{
    QsMlxQmmParams,
    QsMlxQmmSplitKAccumParams,
    QsMlxQuantizeRowsParams,
    QsMlxQmvParams,
    QsMlxCopyParams,
};

pub const MSL_HEADER: []const u8 =
    "// Generated from packages/quickgroup-nax/qs_nax_qmm_abi.zig (#519 D1)\n" ++
    kernel_abi.mslStruct(QsMlxQmmParams) ++ "\n" ++
    kernel_abi.mslStruct(QsMlxQmmSplitKAccumParams) ++ "\n" ++
    kernel_abi.mslStruct(QsMlxQuantizeRowsParams) ++ "\n" ++
    kernel_abi.mslStruct(QsMlxQmvParams) ++ "\n" ++
    kernel_abi.mslStruct(QsMlxCopyParams);
