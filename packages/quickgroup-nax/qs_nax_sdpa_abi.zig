// SPDX-License-Identifier: Apache-2.0
//! Single-owner host/device launch ABI for `quickgroup-nax` SDPA kernels
//! (`packages/quickgroup-nax/kernels/qs_mlx_nax_sdpa.metal`, #519 D1).

const kernel_abi = @import("quickgroup_common_header").kernel_abi;
const op_contract = @import("op_contract");

pub const QsMlxAttnParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: i32,
    H: i32,
    D: i32,

    qL: i32,
    kL: i32,

    gqa_factor: i32,
    scale: f32,

    NQ: i32,
    NK: i32,

    NQ_aligned: i32,
    NK_aligned: i32,

    qL_rem: i32,
    kL_rem: i32,
    qL_off: i32,

    align_Q: u32,
    align_K: u32,
    do_causal: u32,
    split_blocks: i32,

    Q_strides: [3]i64,
    K_strides: [3]i64,
    V_strides: [3]i64,
    O_strides: [3]i64,
};

pub const QsMlxSplitReduceParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    blocks: i32,
    _pad: i32 = 0,
    out_strides: [3]i64,
};

pub const PARAMS_TYPES = .{
    QsMlxAttnParams,
    QsMlxSplitReduceParams,
};

/// Generated MSL inside `namespace qs_mlx_attn` (`qs_mlx_nax_sdpa.metal`).
pub const MSL_HEADER: []const u8 =
    "// Generated from packages/quickgroup-nax/qs_nax_sdpa_abi.zig (#519 D1)\n" ++
    kernel_abi.mslStruct(QsMlxAttnParams) ++ "\n" ++
    kernel_abi.mslStruct(QsMlxSplitReduceParams);
