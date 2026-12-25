// SPDX-License-Identifier: Apache-2.0
//! Single-owner host/device launch ABI for `quickgroup-attn` (#519 D1).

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

pub const QsAttnLaneTailParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    P: i32,
    PT: i32,
    W: i32,
    ncb: i32,
    ca: i32,
    rpa: i32,
    gqa: i32,
    maxd: i32,
    tsg: i32,
    scale: f32,
    k_sh: i64,
    k_ss: i64,
    v_sh: i64,
    v_ss: i64,
};

pub const QsAttnLaneMergeParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    gqa: i32,
    ck: i32,
    pt: i32,
    w: i32,
    ncb: i32,
    ca: i32,
    rpa: i32,
    hkv: i32,
};

pub const QsAttnQkvPackedParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    hkv: i32,
    gqa: i32,
    tq: i32,
    tk: i32,
    nsplit: i32,
    scale: f32,
    kq_sh: i64,
    kq_ss: i64,
    ks_sh: i64,
    ks_ss: i64,
    vq_sh: i64,
    vq_ss: i64,
    vs_sh: i64,
    vs_ss: i64,
};

pub const QsAttnSplitMergeParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    hkv: i32,
    m_pad: i32,
    gqa: i32,
    tq: i32,
    nsplit: i32,
    head_dim: i32,
    _pad0: i32 = 0,
    _pad1: i32 = 0,
};

pub const PARAMS_TYPES = .{
    QsAttnDenseNaxParams,
    QsAttnLanePartialParams,
    QsAttnLaneTailParams,
    QsAttnLaneMergeParams,
    QsAttnQkvPackedParams,
    QsAttnSplitMergeParams,
};

pub const HEADER_PATH: []const u8 = "packages/groups/attn/kernels/shared/qs_attn_abi.h";
pub const HEADER_MARKER: []const u8 = "#include \"qs_attn_abi.h\"";

/// Portable C++14/Metal/CUDA/HIP header for `attn_merge.qk.hpp`.
pub const PORTABLE_HEADER: []const u8 =
    "// SPDX-License-Identifier: Apache-2.0\n" ++
    "// Generated from packages/groups/attn/qs_attn_abi.zig (#519 D1). Do not edit by hand.\n" ++
    "#ifndef QS_ATTN_ABI_H\n#define QS_ATTN_ABI_H\n\n" ++
    kernel_abi.portableStruct(QsAttnLaneMergeParams) ++ "\n" ++
    kernel_abi.portableStruct(QsAttnSplitMergeParams) ++
    "\n#endif\n";

/// Metal-only generated headers spliced into `attn_*_bf16.metal`.
pub const DENSE_NAX_MSL_HEADER: []const u8 =
    "// Generated from packages/groups/attn/qs_attn_abi.zig (#519 D1)\n" ++
    kernel_abi.mslStruct(QsAttnDenseNaxParams);

pub const LANE_MSL_HEADER: []const u8 =
    "// Generated from packages/groups/attn/qs_attn_abi.zig (#519 D1)\n" ++
    kernel_abi.mslStruct(QsAttnLanePartialParams) ++ "\n" ++
    kernel_abi.mslStruct(QsAttnLaneTailParams);

pub const QKV_PACKED_MSL_HEADER: []const u8 =
    "// Generated from packages/groups/attn/qs_attn_abi.zig (#519 D1)\n" ++
    kernel_abi.mslStruct(QsAttnQkvPackedParams);
