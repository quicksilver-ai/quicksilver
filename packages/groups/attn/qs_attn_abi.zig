// SPDX-License-Identifier: Apache-2.0
//! Single-owner host/device launch ABI for the 3 retained `#1590` standalone Metal kernels
//! in `quickgroup-attn` (`#519 D1`). All KGDAG attention kernels derive their launch ABI
//! directly from `packages/groups/attn/src/graphs.zig`.

const kernel_abi = @import("quickgroup_common_header").kernel_abi;

pub const QsAttnDenseNaxParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    B: i32,
    H: i32,
    DK: i32,
    DV: i32,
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
    kb_begin: i32,
    kb_end: i32,
    window: i32,
    flags: u32,
    _pad: i32 = 0,
    q_str: [3]i64,
    k_str: [3]i64,
    v_str: [3]i64,
    o_str: [3]i64,
};

pub const QsAttnLanePartialParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    L: i32,
    nch: i32,
    nq: i32,
    sga: i32,
    gqa: i32,
    sg: i32,
    scale: f32,
    _pad: i32 = 0,
    k_sh: i64,
    k_ss: i64,
    v_sh: i64,
    v_ss: i64,
};

pub const PARAMS_TYPES = .{
    QsAttnDenseNaxParams,
    QsAttnLanePartialParams,
};

/// Metal-only generated headers spliced into the retained `#1590` standalone units.
pub const DENSE_NAX_MSL_HEADER: []const u8 =
    "// Generated from packages/groups/attn/qs_attn_abi.zig (#519 D1)\n" ++
    kernel_abi.mslStruct(QsAttnDenseNaxParams);

pub const LANE_MSL_HEADER: []const u8 =
    "// Generated from packages/groups/attn/qs_attn_abi.zig (#519 D1)\n" ++
    kernel_abi.mslStruct(QsAttnLanePartialParams);
