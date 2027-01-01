// SPDX-License-Identifier: Apache-2.0
//! Single-owner Zig launch ABI leaf for `quickgroup-llm` (`#519` KA-1 / D1).
//!
//! Owns all 12 parameter `extern struct`s and the shared `TG_WIDTH` (256) constant for
//! `llm_core.qkh.hpp`, `qs_llm_argmax_partials.qk.hpp`, and `llm_transcendental_core.qkh.hpp`.

const kernel_abi = @import("quickgroup_common_header").kernel_abi;
const op_contract = @import("op_contract");

/// Shared exact-256 threadgroup width for `qs_llm_greedy_argmax_*`,
/// `qs_llm_argmax_partials_f32`, and `qs_llm_rmsnorm_residual_bf16`.
pub const TG_WIDTH: u32 = 256;

pub const ArgmaxParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    V: u32,
};

pub const ArgmaxPartialsParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    N: u32,
};

pub const GdnStepParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    H: u32,
    DK: u32,
    DV: u32,
};

pub const PagedAppendParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    M: u32,
    HKV: u32,
    D: u32,
    total_slots: u32,
};

pub const KvCowCopyParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    src_page: u32,
    dst_page: u32,
    copy_tokens: u32,
    page_size: u32,
    HKV: u32,
    D: u32,
    num_pages: u32,
    _pad: u32,
};

pub const RmsResParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    M: u32,
    H: u32,
    eps: f32,
    has_weight: u32,
};

pub const GateUpParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    M: u32,
    I: u32,
    mode: u32,
    _pad: u32,
};

pub const MoeRouteParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    M: u32,
    E: u32,
    K: u32,
    use_sigmoid: u32,
    has_bias: u32,
    renorm: u32,
    route_scale: f32,
    _pad: u32,
};

pub const RopeKvParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    M: u32,
    HQ: u32,
    HKV: u32,
    D: u32,
    rope_dims: u32,
    traditional: u32,
    has_qk_norm: u32,
    total_slots: u32,
    eps: f32,
    inv_freq_scale: f32,
    pos_scale: f32,
    inv_freq_scale_lo: f32,
};

pub const RopePositionsParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    H: u32,
    S: u32,
    D: u32,
    dims: u32,
    traditional: u32,
    scale: f32,
    inv_freq_scale: f32,
    x_sb: u64,
    x_sh: u64,
    x_ss: u64,
    o_sb: u64,
    o_sh: u64,
    o_ss: u64,
    pos_sb: u64,
    inv_freq_scale_lo: f32,
    _pad: u32,
};

pub const PagedAttnParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    SQ: u32,
    HQ: u32,
    HKV: u32,
    D: u32,
    page_size: u32,
    max_pages: u32,
    is_causal: u32,
    window_size: u32,
    scale: f32,
    softcap: f32,
    num_pages: u32,
};

pub const DenseAttnParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    HQ: u32,
    HKV: u32,
    SQ: u32,
    SK: u32,
    D: u32,
    causal_offset: u32,
    is_causal: u32,
    window_size: u32,
    scale: f32,
    softcap: f32,
    _pad: u32,
    k_sb: u64,
    k_sh: u64,
    k_ss: u64,
    v_sb: u64,
    v_sh: u64,
    v_ss: u64,
};

pub const PARAMS_TYPES = .{
    ArgmaxParams,
    ArgmaxPartialsParams,
    GdnStepParams,
    PagedAppendParams,
    KvCowCopyParams,
    RmsResParams,
    GateUpParams,
    MoeRouteParams,
    RopeKvParams,
    RopePositionsParams,
    PagedAttnParams,
    DenseAttnParams,
};

pub const HEADER_PATH: []const u8 = "packages/quickgroup-llm/kernels/qs_llm_abi.h";
pub const HEADER_MARKER: []const u8 = "#include \"qs_llm_abi.h\"";

pub const PORTABLE_HEADER: []const u8 =
    "// SPDX-License-Identifier: Apache-2.0\n" ++
    "// Generated from packages/quickgroup-llm/qs_llm_abi.zig (#519 D1). Do not edit by hand.\n" ++
    "#ifndef QS_LLM_ABI_H\n#define QS_LLM_ABI_H\n\n" ++
    kernel_abi.portableConst("QS_LLM_TG_WIDTH", TG_WIDTH) ++ "\n" ++
    kernel_abi.portableStructNamed(ArgmaxParams, "QsArgmaxParams") ++ "\n" ++
    kernel_abi.portableStructNamed(ArgmaxPartialsParams, "QsArgmaxPartialsParams") ++ "\n" ++
    kernel_abi.portableStructNamed(GdnStepParams, "QsGdnStepParams") ++ "\n" ++
    kernel_abi.portableStructNamed(PagedAppendParams, "QsPagedAppendParams") ++ "\n" ++
    kernel_abi.portableStructNamed(KvCowCopyParams, "QsKvCowCopyParams") ++ "\n" ++
    kernel_abi.portableStructNamed(RmsResParams, "QsRmsResParams") ++ "\n" ++
    kernel_abi.portableStructNamed(GateUpParams, "QsGateUpParams") ++ "\n" ++
    kernel_abi.portableStructNamed(MoeRouteParams, "QsMoeRouteParams") ++ "\n" ++
    kernel_abi.portableStructNamed(RopeKvParams, "QsRopeKvParams") ++ "\n" ++
    kernel_abi.portableStructNamed(RopePositionsParams, "QsRopePositionsParams") ++ "\n" ++
    kernel_abi.portableStructNamed(PagedAttnParams, "QsPagedAttnParams") ++ "\n" ++
    kernel_abi.portableStructNamed(DenseAttnParams, "QsDenseAttnParams") ++
    "\n#endif\n";
